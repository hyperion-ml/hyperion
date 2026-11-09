#!/usr/bin/env bash
# Prepare and merge LibriTTS-R manifests.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=2
corpus_dir=$libritts_r_root
subsets="train-clean-100 train-clean-360 dev-clean test-clean"
data_dir=data/libritts_r
log_dir=exp/libritts_r/log
num_threads=10
mem=16G
merge_mem=48G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare all supported LibriTTS-R subsets and merge the training splits.
Options:
  --stage N --stop-stage N  Stage range (default: 1..2)
  --corpus-dir DIR          Corpus root (default: $libritts_r_root)
  --subsets LIST            Space-separated subsets (default: all four)
  --data-dir DIR            Output root (default: data/libritts_r)
  --log-dir DIR             Log root (default: exp/libritts_r/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --merge-mem SIZE          Memory for the training merge (default: 48G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $subsets || -z $data_dir || -z $cmd || -z $mem || -z $merge_mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  [[ -d $corpus_dir ]] || { echo "$0: missing LibriTTS-R corpus root: $corpus_dir" >&2; exit 1; }
  pids=()
  job_names=()
  job_logs=()
  for subset in $subsets; do
    case $subset in train-clean-100|train-clean-360|dev-clean|test-clean) ;; *) echo "$0: unsupported LibriTTS-R subset: $subset" >&2; exit 1 ;; esac
    output_dir=$data_dir/libritts-r-$subset
    log_file=$log_dir/prepare_$subset.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[libritts-r][stage1] Already prepared libritts-r-$subset"
      continue
    fi
    echo "[libritts-r][stage1] Preparing libritts-r-$subset"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data libritts-r --corpus-dir "$corpus_dir" --subset "$subset" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=("$subset")
    job_logs+=("$log_file")
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[libritts-r][stage1] Completed ${job_names[$i]}"
    else
      echo "[libritts-r][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi

if (( stage <= 2 && stop_stage >= 2 )); then
  inputs=("$data_dir/libritts-r-train-clean-100" "$data_dir/libritts-r-train-clean-360")
  for input_dir in "${inputs[@]}"; do
    [[ -f $input_dir/.done && -s $input_dir/dataset.yaml && -s $input_dir/segments.csv && -s $input_dir/recordings.csv ]] || { echo "$0: required training input is not prepared: $input_dir" >&2; exit 1; }
  done
  output_dir=$data_dir/libritts-r-train-clean
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[libritts-r][stage2] Already merged libritts-r-train-clean"
  else
    echo "[libritts-r][stage2] Merging libritts-r-train-clean"
    $cmd --num-threads 1 --mem "$merge_mem" --output-file "$log_dir/merge_train_clean.log" -- \
      hyperion-dataset merge --dataset "$output_dir" --input-datasets "${inputs[@]}"
    if [[ ! -s $output_dir/dataset.yaml || ! -s $output_dir/segments.csv || ! -s $output_dir/recordings.csv ]]; then
      echo "$0: merge did not produce a complete dataset: $output_dir" >&2
      exit 1
    fi
    touch "$output_dir/.done"
    echo "[libritts-r][stage2] Completed libritts-r-train-clean"
  fi
fi
