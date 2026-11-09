#!/usr/bin/env bash
# Prepare NIST SRE dataset manifests for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
data_dir=data/sre
log_dir=exp/sre/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare SRE16, SRE18, SRE19 AV/CTS, SRE21, SRE24, and SRE CTS Superset.
SRE16 prepares eval/train only; all supported splits are prepared for the other datasets.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --data-dir DIR            Output root (default: data/sre)
  --log-dir DIR             Log root (default: exp/sre/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  failed=0

  # SRE16: prepare only the eval training partition, as used by the recipe.
  if [[ -f $data_dir/sre16_eval_train/.done ]]; then
    echo "[sre][2016] Already prepared sre16_eval_train"
  else
    echo "[sre][2016] Submitting sre16_eval_train"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/sre16_eval_train.log" -- \
      hyperion-prepare-data sre16 --corpus-dir "$sre16_root" --subset eval \
      --partition train --output-dir "$data_dir/sre16_eval_train" &
    pids+=("$!")
    job_names+=(sre16_eval_train)
  fi
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[sre][2016] Completed ${job_names[$i]}"
    else
      echo "[sre][2016] Failed ${job_names[$i]}" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi

  # SRE18: the unlabeled partition exists only for cmn2-dev.
  pids=()
  job_names=()
  failed=0
  for spec in \
    "cmn2-dev $sre18_dev_root unlabeled" \
    "cmn2-dev $sre18_dev_root enrollment" \
    "cmn2-dev $sre18_dev_root test" \
    "cmn2-eval $sre18_eval_root enrollment" \
    "cmn2-eval $sre18_eval_root test" \
    "vast-eval $sre18_eval_root enrollment" \
    "vast-eval $sre18_eval_root test"; do
    read -r subset corpus_dir partition <<< "$spec"
    output_name=sre18_${subset}_${partition}
    if [[ -f $data_dir/$output_name/.done ]]; then
      echo "[sre][2018] Already prepared $output_name"
      continue
    fi
    echo "[sre][2018] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/${output_name}.log" -- \
      hyperion-prepare-data sre18 --corpus-dir "$corpus_dir" --subset "$subset" \
      --partition "$partition" --output-dir "$data_dir/$output_name" &
    pids+=("$!")
    job_names+=("$output_name")
  done
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[sre][2018] Completed ${job_names[$i]}"
    else
      echo "[sre][2018] Failed ${job_names[$i]}" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi

  # SRE19 Audio-Visual: prepare every modality, subset, and partition.
  pids=()
  job_names=()
  failed=0
  for subset in dev eval; do
    for modality in audio visual audio-visual; do
      for partition in enrollment test; do
        output_name=sre19_av_${modality}_${subset}_${partition}
        if [[ -f $data_dir/$output_name/.done ]]; then
          echo "[sre][2019] Already prepared $output_name"
          continue
        fi
        echo "[sre][2019] Submitting $output_name"
        $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/${output_name}.log" -- \
          hyperion-prepare-data sre19_av --corpus-dir "$sre19_av_root" \
          --modality "$modality" --subset "$subset" --partition "$partition" \
          --output-dir "$data_dir/$output_name" &
        pids+=("$!")
        job_names+=("$output_name")
      done
    done
  done

  # SRE19 CTS contains enrollment and test partitions, but no unlabeled split.
  for partition in enrollment test; do
    output_name=sre19_cts_${partition}
    if [[ -f $data_dir/$output_name/.done ]]; then
      echo "[sre][2019] Already prepared $output_name"
      continue
    fi
    echo "[sre][2019] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/${output_name}.log" -- \
      hyperion-prepare-data sre19_cts --corpus-dir "$sre19_cts_root" \
      --partition "$partition" --output-dir "$data_dir/$output_name" &
    pids+=("$!")
    job_names+=("$output_name")
  done
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[sre][2019] Completed ${job_names[$i]}"
    else
      echo "[sre][2019] Failed ${job_names[$i]}" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi

  # SRE21: prepare available modality/subset/partition combinations. Combined
  # audio-visual enrollment is represented by the separate audio and visual
  # enrollment manifests; the class would otherwise read audio files as video.
  pids=()
  job_names=()
  failed=0
  for subset in dev eval; do
    if [[ $subset == dev ]]; then corpus_dir=$sre21_dev_root; else corpus_dir=$sre21_eval_root; fi
    for modality in audio visual audio-visual; do
      for partition in enrollment test; do
        if [[ $modality == audio-visual && $partition == enrollment ]]; then
          echo "[sre][2021] Skipping audio-visual ${subset} enrollment; use audio and visual enrollment manifests"
          continue
        fi
        output_name=sre21_${modality}_${subset}_${partition}
        if [[ -f $data_dir/$output_name/.done ]]; then
          echo "[sre][2021] Already prepared $output_name"
          continue
        fi
        echo "[sre][2021] Submitting $output_name"
        $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/${output_name}.log" -- \
          hyperion-prepare-data sre21 --corpus-dir "$corpus_dir" \
          --modality "$modality" --subset "$subset" --partition "$partition" \
          --use-ldc-langs --output-dir "$data_dir/$output_name" &
        pids+=("$!")
        job_names+=("$output_name")
      done
    done
  done

  # The CTS Superset is a single full-corpus preparation associated with SRE21.
  if [[ -f $data_dir/sre_cts_superset/.done ]]; then
    echo "[sre][2021] Already prepared sre_cts_superset"
  else
    echo "[sre][2021] Submitting sre_cts_superset"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/sre_cts_superset.log" -- \
      hyperion-prepare-data sre_cts_superset --corpus-dir "$sre_superset_root" \
      --output-dir "$data_dir/sre_cts_superset" &
    pids+=("$!")
    job_names+=(sre_cts_superset)
  fi
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[sre][2021] Completed ${job_names[$i]}"
    else
      echo "[sre][2021] Failed ${job_names[$i]}" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi

  # SRE24: prepare available modality/subset/partition combinations. Combined
  # audio-visual enrollment is represented by the separate audio and visual
  # enrollment manifests. Keep the separately distributed dev documentation
  # directory paired with its audio.
  pids=()
  job_names=()
  failed=0
  for subset in dev eval; do
    if [[ $subset == dev ]]; then
      corpus_dir=$sre24_dev_root
      corpus_docs_dir=$sre24_dev_docs_root
    else
      corpus_dir=$sre24_eval_root
      corpus_docs_dir=$sre24_eval_root
    fi
    for modality in audio visual audio-visual; do
      for partition in enrollment test; do
        if [[ $modality == audio-visual && $partition == enrollment ]]; then
          echo "[sre][2024] Skipping audio-visual ${subset} enrollment; use audio and visual enrollment manifests"
          continue
        fi
        output_name=sre24_${modality}_${subset}_${partition}
        if [[ -f $data_dir/$output_name/.done ]]; then
          echo "[sre][2024] Already prepared $output_name"
          continue
        fi
        echo "[sre][2024] Submitting $output_name"
        $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/${output_name}.log" -- \
          hyperion-prepare-data sre24 --corpus-dir "$corpus_dir" \
          --corpus-docs-dir "$corpus_docs_dir" --modality "$modality" \
          --subset "$subset" --partition "$partition" --use-ldc-langs \
          --output-dir "$data_dir/$output_name" &
        pids+=("$!")
        job_names+=("$output_name")
      done
    done
  done
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[sre][2024] Completed ${job_names[$i]}"
    else
      echo "[sre][2024] Failed ${job_names[$i]}" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
