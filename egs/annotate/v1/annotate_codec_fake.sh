#!/usr/bin/env bash
# Prepare the CodecFake Wu and Xie datasets for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
wu_hf_data_path=$codec_fake_wu_hf_root
wu_corpus_dir=$codec_fake_wu_root
xie_v1_root=$codec_fake_xie_v1_root
xie_v2_root=$codec_fake_xie_v2_root
xie_subsets="train dev eval eval_resynth eval_tts"
plus_root=$codec_fake_plus_root
plus_subsets="train dev eval"
data_dir=data/codec_fake
log_dir=exp/codec_fake/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare CodecFake Wu, the selected Xie v1/v2 subsets, and CodecFakePlus splits
as parallel jobs. By default, prepare the Wu corpus; Xie v1
dev/eval/eval_resynth/eval_tts; Xie v2 train/dev/eval/eval_resynth/eval_tts;
and CodecFakePlus train/dev/eval.
Options:
  --stage N --stop-stage N   Stage range (default: 1..1)
  --wu-hf-data-path DIR       Wu Hugging Face data root (default: $codec_fake_wu_hf_root)
  --wu-corpus-dir DIR         Extracted Wu corpus root (default: $codec_fake_wu_root)
  --xie-v1-root DIR           CodecFake Xie v1 root (default: $codec_fake_xie_v1_root)
  --xie-v2-root DIR           CodecFake Xie v2 root (default: $codec_fake_xie_v2_root)
  --xie-subsets LIST          Space-separated selections (default: $xie_subsets)
  --plus-root DIR             CodecFakePlus root (default: $codec_fake_plus_root)
  --plus-subsets LIST         Space-separated selections (default: $plus_subsets)
  --data-dir DIR              Output root (default: data/codec_fake)
  --log-dir DIR               Log root (default: exp/codec_fake/log)
  --num-threads N             CPUs/preparation threads (default: 10)
  --mem SIZE                  Memory per preparation job (default: 16G)
  --cmd COMMAND               Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $wu_hf_data_path || -z $wu_corpus_dir || -z $xie_v1_root || -z $xie_v2_root || -z $xie_subsets || -z $plus_root || -z $plus_subsets || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi
for subset in $xie_subsets; do
  case $subset in
    train|dev|eval|eval_resynth|eval_tts) ;;
    *) echo "$0: unsupported Xie subset: $subset" >&2; exit 1 ;;
  esac
done
for subset in $plus_subsets; do
  case $subset in
    train|dev|eval) ;;
    *) echo "$0: unsupported CodecFakePlus subset: $subset" >&2; exit 1 ;;
  esac
done

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()

  output_dir=$data_dir/codec_fake_wu
  log_file=$log_dir/codec_fake_wu.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[codec_fake][stage1] Already prepared CodecFake Wu"
  else
    echo "[codec_fake][stage1] Submitting CodecFake Wu"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data codec_fake_wu --hf-data-path "$wu_hf_data_path" \
      --corpus-dir "$wu_corpus_dir" --subset all --num-threads "$num_threads" \
      --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=(codec_fake_wu)
    job_logs+=("$log_file")
  fi

  for subset in $plus_subsets; do
    output_name=codec_fake_plus_$subset
    output_dir=$data_dir/$output_name
    log_file=$log_dir/${output_name}.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[codec_fake][stage1] Already prepared $output_name"
      continue
    fi

    echo "[codec_fake][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data codec_fake_plus --corpus-dir "$plus_root" \
      --subset "$subset" --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=("$output_name")
    job_logs+=("$log_file")
  done

  for version in v1 v2; do
    if [[ $version == v1 ]]; then corpus_dir=$xie_v1_root; else corpus_dir=$xie_v2_root; fi
    for subset in $xie_subsets; do
      if [[ $version == v1 && $subset == train ]]; then
        continue
      fi
      output_name=codec_fake_xie_${version}_${subset}
      output_dir=$data_dir/$output_name
      log_file=$log_dir/${output_name}.log
      if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
        echo "[codec_fake][stage1] Already prepared $output_name"
        continue
      fi

      echo "[codec_fake][stage1] Submitting $output_name"
      $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
        hyperion-prepare-data codec_fake_xie --corpus-dir "$corpus_dir" \
        --subset "$subset" --num-threads "$num_threads" --output-dir "$output_dir" &
      pids+=("$!")
      job_names+=("$output_name")
      job_logs+=("$log_file")
    done
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[codec_fake][stage1] Completed ${job_names[$i]}"
    else
      echo "[codec_fake][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
