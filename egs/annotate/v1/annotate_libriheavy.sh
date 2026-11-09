#!/usr/bin/env bash
# Prepare LibriHeavy training manifests and merge the three subsets to 50k.
set -e
. ./cmd.sh
. ./path.sh
. ./datapath.sh
recipe_name=libriheavy
stage=1
stop_stage=2
data_dir=data/libriheavy
log_dir=exp/libriheavy/log
corpus_dir=$libriheavy_root
librilight_corpus_dir=$librilight_root
num_threads=10
mem=16G
merge_mem=48G
cmd=$train_cmd
help_message="Usage: $0 [options]
Prepare LibriHeavy small/medium/large and merge the training subsets to 50k.
Options:
  --stage N --stop-stage N          Stage range (default: 1..2)
  --corpus-dir DIR                 LibriHeavy manifests root (default: $libriheavy_root)
  --librilight-corpus-dir DIR      Original LibriLight audio root (default: $librilight_root)
  --data-dir DIR                   Output root (default: data/libriheavy)
  --log-dir DIR                    Log root (default: exp/libriheavy/log)
  --num-threads N                  CPUs/preparation threads (default: 10)
  --mem SIZE                       Memory per preparation job (default: 16G)
  --merge-mem SIZE                 Memory for the 50k merge (default: 48G)
  --cmd COMMAND                    Submit command (default: $train_cmd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "$help_message"; exit 0; fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $librilight_corpus_dir || -z $data_dir || -z $cmd || -z $mem || -z $merge_mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2; exit 1
fi
if (( stage <= 1 && stop_stage >= 1 )); then
  for subset in small medium large; do
    output_dir="$data_dir/libriheavy-$subset"
    if [[ ! -f $output_dir/.done || ! -s $output_dir/dataset.yaml || ! -s $output_dir/segments.csv || ! -s $output_dir/recordings.csv ]]; then
      metadata_dir=$corpus_dir/cases_and_punc/kaldi/$subset
      audio_dir=$librilight_corpus_dir/$subset
      [[ -s $metadata_dir/segments && -s $metadata_dir/text && -s $corpus_dir/upper_no_punc/kaldi/$subset/text ]] || { echo "$0: missing LibriHeavy metadata for $subset under $corpus_dir" >&2; exit 1; }
      [[ -d $audio_dir ]] || { echo "$0: missing original LibriLight audio directory: $audio_dir" >&2; exit 1; }
    fi
  done
  job_pids=(); job_names=(); job_logs=()
  for subset in small medium large; do
    output_dir="$data_dir/libriheavy-$subset"
    log_file="$log_dir/prepare_$subset.log"
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[libriheavy][stage1] Already prepared libriheavy-$subset"
      continue
    fi
    echo "[libriheavy][stage1] Preparing libriheavy-$subset"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data libriheavy --corpus-dir "$corpus_dir" --subset "$subset" \
      --librilight-corpus-dir "$librilight_corpus_dir" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    job_pids+=("$!"); job_names+=("libriheavy-$subset"); job_logs+=("$log_file")
  done

  failed=0
  for i in "${!job_pids[@]}"; do
    if wait "${job_pids[$i]}"; then
      echo "[libriheavy] Completed ${job_names[$i]}"
    else
      echo "[libriheavy] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
if (( stage <= 2 && stop_stage >= 2 )); then
  inputs=("$data_dir/libriheavy-small" "$data_dir/libriheavy-medium" "$data_dir/libriheavy-large")
  for input_dir in "${inputs[@]}"; do
    if [[ ! -f $input_dir/.done || ! -s $input_dir/dataset.yaml || ! -s $input_dir/segments.csv || ! -s $input_dir/recordings.csv ]]; then
      echo "[libriheavy][stage2] Required input is missing or incomplete: $input_dir" >&2
      exit 1
    fi
  done

  output_dir="$data_dir/libriheavy_50k"
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[libriheavy][stage2] Already merged libriheavy_50k"
  else
    mkdir -p "$data_dir"
    rm -f "$output_dir/.done"
    echo "[libriheavy][stage2] Merging libriheavy_50k"
    if $cmd --num-threads 1 --mem "$merge_mem" --output-file "$log_dir/merge_50k.log" -- \
      hyperion-dataset merge --dataset "$output_dir" --input-datasets "${inputs[@]}"; then
      if [[ -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
        touch "$output_dir/.done"
        echo "[libriheavy][stage2] Completed libriheavy_50k"
      else
        echo "$0: merge did not produce a valid dataset: $output_dir" >&2
        exit 1
      fi
    else
      echo "$0: merge failed (see $log_dir/merge_50k.log)" >&2
      exit 1
    fi
  fi
fi
