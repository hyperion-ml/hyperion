#!/usr/bin/env bash
# Prepare the ADD 2022 and ADD 2023 partitions for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
add2022_corpus_dir=${add2022_root:-}
add2023_corpus_dir=${add2023_root:-}
add2022_subsets="train dev eval_t1 eval_t3r1 eval_t3r2"
add2023_subsets="train dev eval_t1r1 eval_t1r2"
data_dir=data/add
log_dir=exp/add/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare the official ADD 2022 and ADD 2023 partitions as parallel jobs.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --add2022-corpus-dir DIR  ADD 2022 root (default: ${add2022_root:-unset})
  --add2023-corpus-dir DIR  ADD 2023 root (default: ${add2023_root:-unset})
  --add2022-subsets LIST    ADD 2022 selections (default: $add2022_subsets)
  --add2023-subsets LIST    ADD 2023 selections (default: $add2023_subsets)
  --data-dir DIR            Output root (default: data/add)
  --log-dir DIR             Log root (default: exp/add/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $add2022_corpus_dir || -z $add2023_corpus_dir || -z $add2022_subsets || -z $add2023_subsets || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi
for subset in $add2022_subsets; do
  case $subset in
    train|dev|eval_t1|eval_t3r1|eval_t3r2|eval_arena|eval|all) ;;
    *) echo "$0: unsupported ADD 2022 subset: $subset" >&2; exit 1 ;;
  esac
done
for subset in $add2023_subsets; do
  case $subset in
    train|dev|eval_t1r1|eval_t1r2|eval_arena|eval|all) ;;
    *) echo "$0: unsupported ADD 2023 subset: $subset" >&2; exit 1 ;;
  esac
done

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()
  for dataset in add2022 add2023; do
    if [[ $dataset == add2022 ]]; then
      corpus_dir=$add2022_corpus_dir
      subsets=$add2022_subsets
    else
      corpus_dir=$add2023_corpus_dir
      subsets=$add2023_subsets
    fi
    for subset in $subsets; do
      output_name=${dataset}_${subset}
      output_dir=$data_dir/$output_name
      log_file=$log_dir/prepare_${output_name}.log
      if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
        echo "[add][stage1] Already prepared $output_name"
        continue
      fi
      echo "[add][stage1] Submitting $output_name"
      $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
        hyperion-prepare-data "$dataset" --corpus-dir "$corpus_dir" \
        --subset "$subset" --num-threads "$num_threads" --output-dir "$output_dir" &
      pids+=("$!")
      job_names+=("$output_name")
      job_logs+=("$log_file")
    done
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[add][stage1] Completed ${job_names[$i]}"
    else
      echo "[add][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
