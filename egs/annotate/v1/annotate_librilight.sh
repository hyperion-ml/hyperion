#!/usr/bin/env bash
# Prepare LibriLight manifests and merge the three processed subsets.
set -e
. ./cmd.sh
. ./path.sh
. ./datapath.sh
recipe_name=librilight
stage=1
stop_stage=2
data_dir=data/librilight
log_dir=exp/librilight/log
corpus_dir=$librilight_root
num_threads=10
mem=16G
merge_mem=48G
cmd=$train_cmd
help_message="Usage: $0 [options]
Prepare processed small/medium/large LibriLight subsets and merge to 53k.
Options:
  --stage N --stop-stage N  Stage range (default: 1..2)
  --corpus-dir DIR         Corpus root (default: $librilight_root)
  --data-dir DIR           Output root (default: data/librilight)
  --log-dir DIR            Log root (default: exp/librilight/log)
  --num-threads N          CPUs/preparation threads (default: 10)
  --mem SIZE               Memory per preparation job (default: 16G)
  --merge-mem SIZE         Memory for the 53k merge (default: 48G)
  --cmd COMMAND            Submit command (default: $train_cmd)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then echo "$help_message"; exit 0; fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $data_dir || -z $cmd || -z $mem || -z $merge_mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2; exit 1
fi
if (( stage <= 1 && stop_stage >= 1 )); then
  for subset in small_processed medium_processed large_processed; do
    name=${subset%_processed}
    output_dir="$data_dir/librilight-$name"
    if [[ ! -f $output_dir/.done || ! -s $output_dir/dataset.yaml || ! -s $output_dir/segments.csv || ! -s $output_dir/recordings.csv ]]; then
      [[ -d $corpus_dir/$subset ]] || { echo "$0: missing subset directory: $corpus_dir/$subset" >&2; exit 1; }
    fi
  done
  job_pids=(); job_names=(); job_logs=()
  for subset in small_processed medium_processed large_processed; do
    name=${subset%_processed}
    output_dir="$data_dir/librilight-$name"
    log_file="$log_dir/prepare_$name.log"
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[librilight][stage1] Already prepared librilight-$name"
      continue
    fi
    echo "[librilight][stage1] Preparing librilight-$name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data librilight --corpus-dir "$corpus_dir" --subset "$subset" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    job_pids+=("$!"); job_names+=("librilight-$name"); job_logs+=("$log_file")
  done

  failed=0
  for i in "${!job_pids[@]}"; do
    if wait "${job_pids[$i]}"; then
      echo "[librilight] Completed ${job_names[$i]}"
    else
      echo "[librilight] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
if (( stage <= 2 && stop_stage >= 2 )); then
  inputs=("$data_dir/librilight-small" "$data_dir/librilight-medium" "$data_dir/librilight-large")
  for input_dir in "${inputs[@]}"; do
    if [[ ! -f $input_dir/.done || ! -s $input_dir/dataset.yaml || ! -s $input_dir/segments.csv || ! -s $input_dir/recordings.csv ]]; then
      echo "[librilight][stage2] Required input is missing or incomplete: $input_dir" >&2
      exit 1
    fi
  done

  output_dir="$data_dir/librilight_53k"
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[librilight][stage2] Already merged librilight_53k"
  else
    mkdir -p "$data_dir"
    rm -f "$output_dir/.done"
    echo "[librilight][stage2] Merging librilight_53k"
    if $cmd --num-threads 1 --mem "$merge_mem" --output-file "$log_dir/merge_53k.log" -- \
      hyperion-dataset merge --dataset "$output_dir" --input-datasets "${inputs[@]}"; then
      if [[ -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
        touch "$output_dir/.done"
        echo "[librilight][stage2] Completed librilight_53k"
      else
        echo "$0: merge did not produce a valid dataset: $output_dir" >&2
        exit 1
      fi
    else
      echo "$0: merge failed (see $log_dir/merge_53k.log)" >&2
      exit 1
    fi
  fi
fi
