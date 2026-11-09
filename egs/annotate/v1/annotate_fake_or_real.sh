#!/usr/bin/env bash
# Prepare the Fake-or-Real corpus for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=${fake_or_real_root:-}
subsets="train dev eval"
data_dir=data/fake_or_real
log_dir=exp/fake_or_real/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare train, dev, and eval as separate parallel jobs by default.
The corpus root must contain training/, validation/, and testing/, each with fake/ and real/.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          Fake-or-Real corpus root (default: ${fake_or_real_root:-unset})
  --subsets LIST            Space-separated splits to prepare (default: train dev eval)
  --data-dir DIR            Output root (default: data/fake_or_real; outputs are named train, dev, eval)
  --log-dir DIR             Log root (default: exp/fake_or_real/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if [[ -z $corpus_dir ]]; then
  echo "$0: set --corpus-dir or define fake_or_real_root in datapath.sh" >&2
  exit 1
fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $subsets || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi
for subset in $subsets; do
  case $subset in
    train|dev|eval) ;;
    *) echo "$0: unsupported split: $subset (choose train, dev, or eval)" >&2; exit 1 ;;
  esac
done

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()
  for subset in $subsets; do
    output_dir=$data_dir/$subset
    log_file=$log_dir/prepare_$subset.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[fake_or_real][stage1] Already prepared $subset"
      continue
    fi
    echo "[fake_or_real][stage1] Submitting $subset"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data fake_or_real --corpus-dir "$corpus_dir" \
      --subset "$subset" --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=("$subset")
    job_logs+=("$log_file")
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[fake_or_real][stage1] Completed ${job_names[$i]}"
    else
      echo "[fake_or_real][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
