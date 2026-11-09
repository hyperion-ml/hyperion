#!/usr/bin/env bash
# Prepare MLS manifests for every language and standard split.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=1
corpus_dir=$mls_root
languages="dutch english french german italian polish portuguese spanish"
subsets="train dev test"
data_dir=data/mls
log_dir=exp/mls/log
num_threads=10
mem=16G
mem_english=48G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare MLS train/dev/test manifests for all eight languages.
Options:
  --stage N --stop-stage N  Stage range (default: 1..1)
  --corpus-dir DIR          MLS root (default: $mls_root)
  --languages LIST          Space-separated languages (default: all eight)
  --subsets LIST            Space-separated splits (default: train dev test)
  --data-dir DIR            Output root (default: data/mls)
  --log-dir DIR             Log root (default: exp/mls/log)
  --num-threads N           CPUs/preparation threads (default: 10)
  --mem SIZE                Memory per preparation job (default: 16G)
  --mem-english SIZE        Memory per English preparation job (default: 48G)
  --cmd COMMAND             Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $corpus_dir || -z $languages || -z $subsets || -z $data_dir || -z $cmd || -z $mem || -z $mem_english ]]; then
  echo "$0: invalid stage, thread count, or empty required option" >&2
  exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  [[ -d $corpus_dir ]] || { echo "$0: missing MLS corpus root: $corpus_dir" >&2; exit 1; }
  pids=()
  job_names=()
  job_logs=()
  for language in $languages; do
    case $language in
      dutch) code=nld ;;
      english) code=eng ;;
      french) code=fra ;;
      german) code=deu ;;
      italian) code=ita ;;
      polish) code=pol ;;
      portuguese) code=por ;;
      spanish) code=spa ;;
      *) echo "$0: unsupported MLS language: $language" >&2; exit 1 ;;
    esac
    for subset in $subsets; do
      case $subset in train|dev|test) ;; *) echo "$0: unsupported MLS split: $subset" >&2; exit 1 ;; esac
      output_dir=$data_dir/mls_${code}_${subset}
      log_file=$log_dir/prepare_${code}_${subset}.log
      if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
        echo "[mls][stage1] Already prepared mls_${code}_${subset}"
        continue
      fi
      echo "[mls][stage1] Preparing language=$language split=$subset"
      job_mem=$mem
      if [[ $language == english ]]; then
        job_mem=$mem_english
      fi
      $cmd --num-threads "$num_threads" --mem "$job_mem" --output-file "$log_file" -- \
        hyperion-prepare-data mls --corpus-dir "$corpus_dir" --language "$language" \
        --subset "$subset" --num-threads "$num_threads" --output-dir "$output_dir" &
      pids+=("$!")
      job_names+=("${code}_${subset}")
      job_logs+=("$log_file")
    done
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[mls][stage1] Completed ${job_names[$i]}"
    else
      echo "[mls][stage1] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
