#!/usr/bin/env bash
# Prepare SpoofCeleb manifests for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=$spoofceleb_root
subsets="train train-cat dev eval"
data_dir=data/spoofceleb
log_dir=exp/spoofceleb/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare SpoofCeleb train, concatenated train, dev, and eval manifests.
The corpus root must contain metadata/ and flac/.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          SpoofCeleb corpus root (default: $spoofceleb_root)
  --subsets LIST            Space-separated selections (default: train train-cat dev eval)
  --data-dir DIR            Output root (default: data/spoofceleb)
  --log-dir DIR             Log root (default: exp/spoofceleb/log)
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
  [[ -d $corpus_dir ]] || { echo "$0: missing SpoofCeleb corpus root: $corpus_dir" >&2; exit 1; }
  pids=()
  job_names=()
  job_logs=()
  for selection in $subsets; do
    case $selection in
      train) subset=train; cat_videos= ;;
      train-cat) subset=train; cat_videos=--cat-videos ;;
      dev|eval) subset=$selection; cat_videos= ;;
      *) echo "$0: unsupported SpoofCeleb selection: $selection" >&2; exit 1 ;;
    esac
    output_dir=$data_dir/spoofceleb_$selection
    log_file=$log_dir/prepare_$selection.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[spoofceleb][stage1] Already prepared spoofceleb_$selection"
      continue
    fi
    echo "[spoofceleb][stage1] Preparing spoofceleb_$selection"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data spoofceleb --corpus-dir "$corpus_dir" --subset "$subset" \
      $cat_videos --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=("$selection")
    job_logs+=("$log_file")
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[spoofceleb][stage1] Completed ${job_names[$i]}"
    else
      echo "[spoofceleb][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
