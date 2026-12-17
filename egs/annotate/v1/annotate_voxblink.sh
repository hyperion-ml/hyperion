#!/usr/bin/env bash
# Prepare VoxBlink1 clean and VoxBlink2 training data for annotation.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
voxblink1_corpus_dir=${voxblink1_root:-}
voxblink2_corpus_dir=${voxblink2_root:-}
data_dir=data/voxblink
log_dir=exp/voxblink/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare VoxBlink1 clean and VoxBlink2 with and without video concatenation.
Canonicalize duplicate speakers in VoxBlink1 concatenated and both VoxBlink2
outputs; exclude VoxBlink1 speakers from VoxBlink2.
Options:
  --stage N --stop-stage N   Stage range (default: 1..1)
  --voxblink1-corpus-dir DIR VoxBlink1 root (default: ${voxblink1_root:-unset})
  --voxblink2-corpus-dir DIR VoxBlink2 root (default: ${voxblink2_root:-unset})
  --data-dir DIR             Output root (default: data/voxblink)
  --log-dir DIR              Log root (default: exp/voxblink/log)
  --num-threads N            CPUs/preparation threads (default: 10)
  --mem SIZE                 Memory per preparation job (default: 16G)
  --cmd COMMAND              Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $voxblink1_corpus_dir || -z $voxblink2_corpus_dir || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()
  job_options=()

  output_name=voxblink1_clean
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[voxblink][stage1] Already prepared $output_name"
  else
    echo "[voxblink][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data voxblink1 --corpus-dir "$voxblink1_corpus_dir" \
      --subset clean --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file"); job_options+=("")
  fi

  output_name=voxblink1cat_clean
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]] && [[ $(cat "$output_dir/.annotation_options" 2>/dev/null) == merge-duplicated-speakers ]]; then
    echo "[voxblink][stage1] Already prepared $output_name"
  else
    echo "[voxblink][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data voxblink1 --corpus-dir "$voxblink1_corpus_dir" \
      --subset clean --cat-videos --merge-duplicated-speakers \
      --num-threads "$num_threads" \
      --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file"); job_options+=("merge-duplicated-speakers")
  fi

  output_name=voxblink2_train
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]] && [[ $(cat "$output_dir/.annotation_options" 2>/dev/null) == merge-duplicated-speakers,remove-vb1-speakers ]]; then
    echo "[voxblink][stage1] Already prepared $output_name"
  else
    echo "[voxblink][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data voxblink2 --corpus-dir "$voxblink2_corpus_dir" \
      --merge-duplicated-speakers --remove-vb1-speakers \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file"); job_options+=("merge-duplicated-speakers,remove-vb1-speakers")
  fi

  output_name=voxblink2cat_train
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]] && [[ $(cat "$output_dir/.annotation_options" 2>/dev/null) == merge-duplicated-speakers,remove-vb1-speakers ]]; then
    echo "[voxblink][stage1] Already prepared $output_name"
  else
    echo "[voxblink][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data voxblink2 --corpus-dir "$voxblink2_corpus_dir" \
      --cat-videos --merge-duplicated-speakers --remove-vb1-speakers \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file"); job_options+=("merge-duplicated-speakers,remove-vb1-speakers")
  fi

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      if [[ -n ${job_options[$i]} ]]; then
        printf '%s\n' "${job_options[$i]}" > "$data_dir/${job_names[$i]}/.annotation_options"
      fi
      echo "[voxblink][stage1] Completed ${job_names[$i]}"
    else
      echo "[voxblink][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
