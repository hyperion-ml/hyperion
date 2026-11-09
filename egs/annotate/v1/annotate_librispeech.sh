#!/usr/bin/env bash
# Prepare all standard LibriSpeech manifests for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

recipe_name=librispeech
stage=1
stop_stage=1
data_dir=data/librispeech
log_dir=exp/librispeech/log
corpus_dir=$librispeech_root
subsets="train-clean-100 train-clean-360 train-other-500 dev-clean dev-other test-clean test-other"
num_threads=10
mem=16G
cmd=$train_cmd
help_message="Usage: $0 [options]
Prepare standard LibriSpeech subsets independently.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR         Corpus root (default: $librispeech_root)
  --subsets LIST           Space-separated splits (default: all seven)
  --data-dir DIR           Output root (default: data/librispeech)
  --log-dir DIR            Log root (default: exp/librispeech/log)
  --num-threads N          CPUs/preparation threads (default: 10)
  --mem SIZE               Memory per job (default: 16G)
  --cmd COMMAND            Submit command (default: $train_cmd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "$help_message"; exit 0; fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $subsets || -z $corpus_dir || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, subset list, or empty required option" >&2; exit 1
fi
if (( stage <= 1 && stop_stage >= 1 )); then
  [[ -d $corpus_dir ]] || { echo "$0: corpus directory does not exist: $corpus_dir" >&2; exit 1; }
  docs_dir=$corpus_dir
  [[ -d $corpus_dir/docs ]] && docs_dir=$corpus_dir/docs
  [[ -f $docs_dir/SPEAKERS.TXT && -f $docs_dir/BOOKS.TXT && -f $docs_dir/CHAPTERS.TXT ]] || { echo "$0: expected SPEAKERS.TXT, BOOKS.TXT, and CHAPTERS.TXT under $docs_dir" >&2; exit 1; }
  for subset in $subsets; do
    case "$subset" in train-clean-100|train-clean-360|train-other-500|dev-clean|dev-other|test-clean|test-other) ;; *) echo "$0: unsupported subset: $subset" >&2; exit 1 ;; esac
    output_dir="$data_dir/librispeech-$subset"
    if [[ ! -f $output_dir/.done || ! -s $output_dir/dataset.yaml || ! -s $output_dir/segments.csv || ! -s $output_dir/recordings.csv ]]; then
      source_subset=$subset
      [[ $subset == train-other ]] && source_subset=train-other-500
      [[ -d $corpus_dir/$source_subset ]] || { echo "$0: missing subset directory: $corpus_dir/$source_subset" >&2; exit 1; }
      find -L "$corpus_dir/$source_subset" -type f -name '*.flac' -print -quit | grep -q . || { echo "$0: no FLAC files found under $corpus_dir/$source_subset" >&2; exit 1; }
      find -L "$corpus_dir/$source_subset" -type f -name '*.trans.txt' -print -quit | grep -q . || { echo "$0: no transcript files found under $corpus_dir/$source_subset" >&2; exit 1; }
    fi
  done
  job_pids=(); job_names=(); job_logs=()
  for subset in $subsets; do
    name="librispeech-$subset"
    output_dir="$data_dir/$name"
    log_file="$log_dir/prepare_$subset.log"
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[librispeech][stage1] Already prepared $name"
      continue
    fi
    echo "[librispeech][stage1] Preparing $name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data librispeech --corpus-dir "$corpus_dir" --subset "$subset" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    job_pids+=("$!"); job_names+=("$name"); job_logs+=("$log_file")
  done

  failed=0
  for i in "${!job_pids[@]}"; do
    if wait "${job_pids[$i]}"; then
      echo "[librispeech] Completed ${job_names[$i]}"
    else
      echo "[librispeech] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
