#!/usr/bin/env bash
# Prepare Speakers in the Wild partitions for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=${sitw_root:-}
subsets="dev eval"
partitions="enroll-core enroll-assist test-core test-multi"
data_dir=data/sitw
log_dir=exp/sitw/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare each of the four SITW protocol partitions for dev and eval as parallel jobs.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          SITW root (default: ${sitw_root:-unset})
  --subsets LIST            Subsets to prepare (default: dev eval)
  --partitions LIST         Protocol partitions (default: $partitions)
  --data-dir DIR            Output root (default: data/sitw)
  --log-dir DIR             Log root (default: exp/sitw/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $subsets || -z $partitions || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi
for subset in $subsets; do
  case $subset in
    dev|eval) ;;
    *) echo "$0: unsupported SITW subset: $subset (choose dev or eval)" >&2; exit 1 ;;
  esac
done
for partition in $partitions; do
  case $partition in
    enroll-core|enroll-assist|test-core|test-multi) ;;
    *) echo "$0: unsupported SITW partition: $partition" >&2; exit 1 ;;
  esac
done

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()
  for subset in $subsets; do
    for partition in $partitions; do
      partition_name=${partition//-/_}
      output_name=sitw_${subset}_${partition_name}
      output_dir=$data_dir/$output_name
      log_file=$log_dir/prepare_${subset}_${partition}.log
      if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
        echo "[sitw][stage1] Already prepared $output_name"
        continue
      fi
      echo "[sitw][stage1] Submitting $output_name"
      $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
        hyperion-prepare-data sitw --corpus-dir "$corpus_dir" --subset "$subset" \
        --partition "$partition" --num-threads "$num_threads" \
        --output-dir "$output_dir" &
      pids+=("$!")
      job_names+=("$output_name")
      job_logs+=("$log_file")
    done
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[sitw][stage1] Completed ${job_names[$i]}"
    else
      echo "[sitw][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
