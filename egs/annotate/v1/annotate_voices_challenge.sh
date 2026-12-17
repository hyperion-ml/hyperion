#!/usr/bin/env bash
# Prepare VOiCES Challenge speaker-recognition partitions.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=${voices_challenge_root:-}
subsets="dev eval"
partitions="enrollment test"
data_dir=data/voices_challenge
log_dir=exp/voices_challenge/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare VOiCES Challenge enrollment and test partitions for dev and eval in parallel.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          VOiCES Challenge root (default: ${voices_challenge_root:-unset})
  --subsets LIST            Space-separated subsets (default: dev eval)
  --partitions LIST         Space-separated partitions (default: enrollment test)
  --data-dir DIR            Output root (default: data/voices_challenge)
  --log-dir DIR             Log root (default: exp/voices_challenge/log)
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
    *) echo "$0: unsupported VOiCES Challenge subset: $subset (choose dev or eval)" >&2; exit 1 ;;
  esac
done
for partition in $partitions; do
  case $partition in
    enrollment|test) ;;
    *) echo "$0: unsupported VOiCES Challenge partition: $partition (choose enrollment or test)" >&2; exit 1 ;;
  esac
done

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()
  for subset in $subsets; do
    for partition in $partitions; do
      output_name=voices_challenge_${subset}_${partition}
      output_dir=$data_dir/$output_name
      log_file=$log_dir/prepare_${subset}_${partition}.log
      if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
        echo "[voices_challenge][stage1] Already prepared $output_name"
        continue
      fi
      echo "[voices_challenge][stage1] Submitting $output_name"
      $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
        hyperion-prepare-data voices_challenge --corpus-dir "$corpus_dir" \
        --subset "$subset" --partition "$partition" \
        --num-threads "$num_threads" --output-dir "$output_dir" &
      pids+=("$!")
      job_names+=("$output_name")
      job_logs+=("$log_file")
    done
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[voices_challenge][stage1] Completed ${job_names[$i]}"
    else
      echo "[voices_challenge][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
