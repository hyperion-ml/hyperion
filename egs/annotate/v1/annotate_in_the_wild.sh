#!/usr/bin/env bash
# Prepare the In-The-Wild corpus for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=${in_the_wild_root:-}
data_dir=data/in_the_wild
output_dir=$data_dir/in_the_wild_eval
log_dir=exp/in_the_wild/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare the In-The-Wild evaluation set.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          In-The-Wild corpus root (default: ${in_the_wild_root:-unset})
  --data-dir DIR            Output root (default: data/in_the_wild)
  --log-dir DIR             Log root (default: exp/in_the_wild/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory for the preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
output_dir=$data_dir/in_the_wild_eval
if [[ -z $corpus_dir || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage or empty required option" >&2
  exit 1
fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]]; then
  echo "$0: invalid stage or thread count" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  log_file=$log_dir/prepare_eval.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[in_the_wild][stage1] Already prepared in_the_wild_eval"
  else
    echo "[in_the_wild][stage1] Submitting in_the_wild_eval"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data in_the_wild --corpus-dir "$corpus_dir" \
      --subset eval --num-threads "$num_threads" --output-dir "$output_dir"
    echo "[in_the_wild][stage1] Completed in_the_wild_eval"
  fi
fi
