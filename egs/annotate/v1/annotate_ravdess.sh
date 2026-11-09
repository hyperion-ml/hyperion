#!/usr/bin/env bash
# Prepare the RAVDESS manifest for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=$ravdess_root
data_dir=data/ravdess
log_dir=exp/ravdess/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare the full RAVDESS corpus.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          Corpus root (default: $ravdess_root)
  --data-dir DIR            Output root (default: data/ravdess)
  --log-dir DIR             Log root (default: exp/ravdess/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  [[ -d $corpus_dir ]] || { echo "$0: missing RAVDESS corpus root: $corpus_dir" >&2; exit 1; }
  output_dir=$data_dir/ravdess
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[ravdess][stage1] Already prepared ravdess"
  else
    echo "[ravdess][stage1] Preparing ravdess"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/prepare.log" -- \
      hyperion-prepare-data ravdess --corpus-dir "$corpus_dir" \
      --num-threads "$num_threads" --output-dir "$output_dir"
    echo "[ravdess][stage1] Completed ravdess"
  fi
fi
