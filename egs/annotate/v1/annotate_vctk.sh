#!/usr/bin/env bash
# Prepare VCTK and create the recipe's train/eval/validation partitions.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=3
corpus_dir=$vctk_root
data_dir=data/vctk
log_dir=exp/vctk/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare VCTK and split it into train, eval, and validation datasets.
Options:
  --stage N --stop-stage N  Stage range (default: 1..3)
  --corpus-dir DIR          Corpus root (default: $vctk_root)
  --data-dir DIR            Output root (default: data/vctk)
  --log-dir DIR             Log root (default: exp/vctk/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage || stop_stage > 3 )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  [[ -d $corpus_dir ]] || { echo "$0: missing VCTK corpus root: $corpus_dir" >&2; exit 1; }
  output_dir=$data_dir/vctk
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[vctk][stage1] Already prepared vctk"
  else
    echo "[vctk][stage1] Preparing vctk"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/prepare.log" -- \
      hyperion-prepare-data vctk --corpus-dir "$corpus_dir" \
      --num-threads "$num_threads" --output-dir "$output_dir"
    echo "[vctk][stage1] Completed vctk"
  fi
fi

if (( stage <= 2 && stop_stage >= 2 )); then
  [[ -f $data_dir/vctk/.done && -s $data_dir/vctk/dataset.yaml && -s $data_dir/vctk/segments.csv && -s $data_dir/vctk/recordings.csv ]] || { echo "$0: required input is not prepared: $data_dir/vctk" >&2; exit 1; }
  if [[ -f $data_dir/vctk_train/.done && -s $data_dir/vctk_train/dataset.yaml && -s $data_dir/vctk_train/segments.csv && -s $data_dir/vctk_train/recordings.csv && -f $data_dir/vctk_val_eval/.done && -s $data_dir/vctk_val_eval/dataset.yaml && -s $data_dir/vctk_val_eval/segments.csv && -s $data_dir/vctk_val_eval/recordings.csv ]]; then
    echo "[vctk][stage2] Already split vctk into train and val_eval"
  else
    echo "[vctk][stage2] Splitting vctk into train and val_eval"
    hyperion-dataset split_train_val --dataset "$data_dir/vctk" --joint-classes speaker \
      --val-prob 0.0294 --train-dataset "$data_dir/vctk_train" \
      --val-dataset "$data_dir/vctk_val_eval"
    if [[ ! -s $data_dir/vctk_train/dataset.yaml || ! -s $data_dir/vctk_train/segments.csv || ! -s $data_dir/vctk_train/recordings.csv || ! -s $data_dir/vctk_val_eval/dataset.yaml || ! -s $data_dir/vctk_val_eval/segments.csv || ! -s $data_dir/vctk_val_eval/recordings.csv ]]; then
      echo "$0: VCTK train/val_eval split did not produce complete datasets" >&2
      exit 1
    fi
    touch "$data_dir/vctk_train/.done" "$data_dir/vctk_val_eval/.done"
    echo "[vctk][stage2] Completed train and val_eval splits"
  fi
fi

if (( stage <= 3 && stop_stage >= 3 )); then
  [[ -f $data_dir/vctk_val_eval/.done && -s $data_dir/vctk_val_eval/dataset.yaml && -s $data_dir/vctk_val_eval/segments.csv && -s $data_dir/vctk_val_eval/recordings.csv ]] || { echo "$0: required input is not prepared: $data_dir/vctk_val_eval" >&2; exit 1; }
  if [[ -f $data_dir/vctk_eval/.done && -s $data_dir/vctk_eval/dataset.yaml && -s $data_dir/vctk_eval/segments.csv && -s $data_dir/vctk_eval/recordings.csv && -f $data_dir/vctk_val/.done && -s $data_dir/vctk_val/dataset.yaml && -s $data_dir/vctk_val/segments.csv && -s $data_dir/vctk_val/recordings.csv ]]; then
    echo "[vctk][stage3] Already split val_eval into eval and val"
  else
    echo "[vctk][stage3] Splitting val_eval into eval and val"
    hyperion-dataset split_train_val --dataset "$data_dir/vctk_val_eval" --joint-classes speaker \
      --val-prob 0.1667 --train-dataset "$data_dir/vctk_eval" \
      --val-dataset "$data_dir/vctk_val"
    if [[ ! -s $data_dir/vctk_eval/dataset.yaml || ! -s $data_dir/vctk_eval/segments.csv || ! -s $data_dir/vctk_eval/recordings.csv || ! -s $data_dir/vctk_val/dataset.yaml || ! -s $data_dir/vctk_val/segments.csv || ! -s $data_dir/vctk_val/recordings.csv ]]; then
      echo "$0: VCTK eval/val split did not produce complete datasets" >&2
      exit 1
    fi
    touch "$data_dir/vctk_eval/.done" "$data_dir/vctk_val/.done"
    echo "[vctk][stage3] Completed eval and val splits"
  fi
fi
