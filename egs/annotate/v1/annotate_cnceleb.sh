#!/usr/bin/env bash
# Prepare CN-Celeb1 protocol partitions and CN-Celeb2 training data.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
cnceleb1_corpus_dir=${cnceleb1_root:-}
cnceleb2_corpus_dir=${cnceleb2_root:-}
data_dir=data/cnceleb
log_dir=exp/cnceleb/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare CN-Celeb1 dev with and without session concatenation, eval enrollment
and test, and all CN-Celeb2 training data with and without session
concatenation as parallel jobs.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --cnceleb1-corpus-dir DIR CN-Celeb1 root (default: ${cnceleb1_root:-unset})
  --cnceleb2-corpus-dir DIR CN-Celeb2 root (default: ${cnceleb2_root:-unset})
  --data-dir DIR            Output root (default: data/cnceleb)
  --log-dir DIR             Log root (default: exp/cnceleb/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $cnceleb1_corpus_dir || -z $cnceleb2_corpus_dir || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()

  output_name=cnceleb1_dev
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[cnceleb][stage1] Already prepared $output_name"
  else
    echo "[cnceleb][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data cnceleb1 --corpus-dir "$cnceleb1_corpus_dir" \
      --subset dev --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file")
  fi

  output_name=cnceleb1_dev_cat
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[cnceleb][stage1] Already prepared $output_name"
  else
    echo "[cnceleb][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data cnceleb1 --corpus-dir "$cnceleb1_corpus_dir" \
      --subset dev --cat-sessions --num-threads "$num_threads" \
      --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file")
  fi

  for partition in enrollment test; do
    output_name=cnceleb1_eval_$partition
    output_dir=$data_dir/$output_name
    log_file=$log_dir/prepare_${output_name}.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[cnceleb][stage1] Already prepared $output_name"
      continue
    fi
    echo "[cnceleb][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data cnceleb1 --corpus-dir "$cnceleb1_corpus_dir" \
      --subset eval --partition "$partition" --num-threads "$num_threads" \
      --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file")
  done

  output_name=cnceleb2_train
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[cnceleb][stage1] Already prepared $output_name"
  else
    echo "[cnceleb][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data cnceleb2 --corpus-dir "$cnceleb2_corpus_dir" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file")
  fi

  output_name=cnceleb2_train_cat
  output_dir=$data_dir/$output_name
  log_file=$log_dir/prepare_${output_name}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[cnceleb][stage1] Already prepared $output_name"
  else
    echo "[cnceleb][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data cnceleb2 --corpus-dir "$cnceleb2_corpus_dir" \
      --cat-sessions --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!"); job_names+=("$output_name"); job_logs+=("$log_file")
  fi

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[cnceleb][stage1] Completed ${job_names[$i]}"
    else
      echo "[cnceleb][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
