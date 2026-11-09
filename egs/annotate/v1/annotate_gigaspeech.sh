#!/usr/bin/env bash
# Prepare GigaSpeech XL, dev, and test manifests.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=$gigaspeech_root
subsets="XL dev test"
data_dir=data/gigaspeech
log_dir=exp/gigaspeech/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare GigaSpeech XL, dev, and test manifests.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          Corpus root (default: $gigaspeech_root)
  --subsets LIST            Space-separated subsets (default: XL dev test)
  --data-dir DIR            Output root (default: data/gigaspeech)
  --log-dir DIR             Log root (default: exp/gigaspeech/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $subsets || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  [[ -d $corpus_dir ]] || { echo "$0: missing GigaSpeech corpus root: $corpus_dir" >&2; exit 1; }
  pids=()
  job_names=()
  job_logs=()
  for subset in $subsets; do
    case $subset in XL|L|M|S|XS|dev|test) ;; *) echo "$0: unsupported GigaSpeech subset: $subset" >&2; exit 1 ;; esac
    output_dir=$data_dir/gigaspeech_$subset
    log_file=$log_dir/prepare_$subset.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[gigaspeech][stage1] Already prepared gigaspeech_$subset"
      continue
    fi
    echo "[gigaspeech][stage1] Preparing gigaspeech_$subset"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data gigaspeech --corpus-dir "$corpus_dir" --subset "$subset" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=("$subset")
    job_logs+=("$log_file")
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[gigaspeech][stage1] Completed ${job_names[$i]}"
    else
      echo "[gigaspeech][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
