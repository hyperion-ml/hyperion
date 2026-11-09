#!/usr/bin/env bash
# Prepare SONAR selections for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=${sonar_root:-}
subsets="eval eval_speech"
data_dir=data/sonar
log_dir=exp/sonar/log
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare the SONAR eval and eval_speech selections as parallel jobs by default.
The eval selection includes AudioGen examples; eval_speech excludes them.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          SONAR corpus root (default: ${sonar_root:-unset})
  --subsets LIST            Space-separated selections (default: eval eval_speech)
  --data-dir DIR            Output root (default: data/sonar)
  --log-dir DIR             Log root (default: exp/sonar/log)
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
  echo "$0: set --corpus-dir or define sonar_root in datapath.sh" >&2
  exit 1
fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $subsets || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi
for subset in $subsets; do
  case $subset in
    eval|eval_speech) ;;
    *) echo "$0: unsupported SONAR subset: $subset (choose eval or eval_speech)" >&2; exit 1 ;;
  esac
done

if (( stage <= 1 && stop_stage >= 1 )); then
  pids=()
  job_names=()
  job_logs=()
  for subset in $subsets; do
    output_name=sonar_$subset
    output_dir=$data_dir/$output_name
    log_file=$log_dir/prepare_$subset.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[sonar][stage1] Already prepared $output_name"
      continue
    fi
    echo "[sonar][stage1] Submitting $output_name"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data sonar --corpus-dir "$corpus_dir" --subset "$subset" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=("$output_name")
    job_logs+=("$log_file")
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[sonar][stage1] Completed ${job_names[$i]}"
    else
      echo "[sonar][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
