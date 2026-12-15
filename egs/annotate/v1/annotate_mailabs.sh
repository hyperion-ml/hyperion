#!/usr/bin/env bash
# Prepare the M-AILABS and MLAAD corpora for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
mailabs_corpus_dir=${mailabs_root:-}
mlaad_corpus_dir=${mlaad_root:-}
data_dir=data/mailabs
log_dir=exp/mailabs/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare the complete M-AILABS and MLAAD datasets as parallel jobs.
Options:
  --stage N --stop-stage N    Stage range (default: 1..1)
  --mailabs-corpus-dir DIR    M-AILABS root (default: ${mailabs_root:-unset})
  --mlaad-corpus-dir DIR      MLAAD root (default: ${mlaad_root:-unset})
  --data-dir DIR              Output root (default: data/mailabs; outputs: mailabs, mlaad)
  --log-dir DIR               Log root (default: exp/mailabs/log)
  --num-threads N             CPUs/preparation threads (default: 10)
  --mem SIZE                  Memory per preparation job (default: 16G)
  --cmd COMMAND               Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if [[ -z $mailabs_corpus_dir || -z $mlaad_corpus_dir ]]; then
  echo "$0: define mailabs_root and mlaad_root in datapath.sh or pass corpus directory options" >&2
  exit 1
fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()

  output_dir=$data_dir/mailabs
  log_file=$log_dir/prepare_mailabs.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[mailabs][stage1] Already prepared mailabs"
  else
    echo "[mailabs][stage1] Submitting mailabs"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data mailabs --corpus-dir "$mailabs_corpus_dir" \
      --subset all --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=(mailabs)
    job_logs+=("$log_file")
  fi

  output_dir=$data_dir/mlaad
  log_file=$log_dir/prepare_mlaad.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[mailabs][stage1] Already prepared mlaad"
  else
    echo "[mailabs][stage1] Submitting mlaad"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data mlaad --corpus-dir "$mlaad_corpus_dir" \
      --subset all --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=(mlaad)
    job_logs+=("$log_file")
  fi

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[mailabs][stage1] Completed ${job_names[$i]}"
    else
      echo "[mailabs][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
