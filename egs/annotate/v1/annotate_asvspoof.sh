#!/usr/bin/env bash
# Prepare manifests for the ASVspoof 2015, 2017, 2019, 2021, and 2024 corpora.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=5
data_dir=data/asvspoof
log_dir=exp/asvspoof/log
asvspoof2015_corpus_dir=$asvspoof2015_root
asvspoof2017_corpus_dir=$asvspoof2017_root
asvspoof2019_corpus_dir=$asvspoof2019_root
asvspoof2021_corpus_dir=$asvspoof2021_root
asvspoof2024_corpus_dir=$asvspoof2024_root
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare all supported ASVspoof subsets from 2015 through 2024.
Stages: 1=2015, 2=2017, 3=2019, 4=2021, 5=2024.
Options:
  --stage N --stop-stage N            Stage range (default: 1..5)
  --data-dir DIR                      Output root (default: data/asvspoof)
  --log-dir DIR                       Log root (default: exp/asvspoof/log)
  --asvspoof2015-corpus-dir DIR       ASVspoof 2015 root (default: $asvspoof2015_root)
  --asvspoof2017-corpus-dir DIR       ASVspoof 2017 root (default: $asvspoof2017_root)
  --asvspoof2019-corpus-dir DIR       ASVspoof 2019 root (default: $asvspoof2019_root)
  --asvspoof2021-corpus-dir DIR       ASVspoof 2021 root (default: $asvspoof2021_root)
  --asvspoof2024-corpus-dir DIR       ASVspoof 2024 root (default: $asvspoof2024_root)
  --num-threads N                     CPUs/preparation threads (default: 10)
  --mem SIZE                          Memory per preparation job (default: 16G)
  --cmd COMMAND                       Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage || stop_stage > 5 )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]] || [[ -z $data_dir || -z $log_dir || -z $cmd || -z $mem || -z $asvspoof2015_corpus_dir || -z $asvspoof2017_corpus_dir || -z $asvspoof2019_corpus_dir || -z $asvspoof2021_corpus_dir || -z $asvspoof2024_corpus_dir ]]; then
  echo "$0: invalid stage range, thread count, or empty required option" >&2
  exit 1
fi

job_specs="
1 asvspoof2015 train
1 asvspoof2015 dev
1 asvspoof2015 eval
2 asvspoof2017 train
2 asvspoof2017 dev
2 asvspoof2017 eval
3 asvspoof2019 la_train
3 asvspoof2019 la_dev
3 asvspoof2019 la_eval
3 asvspoof2019 la_dev_enroll
3 asvspoof2019 la_eval_enroll
3 asvspoof2019 pa_train
3 asvspoof2019 pa_dev
3 asvspoof2019 pa_eval
3 asvspoof2019 pa_dev_enroll
3 asvspoof2019 pa_eval_enroll
4 asvspoof2021 la_eval
4 asvspoof2021 pa_eval
4 asvspoof2021 df_eval
5 asvspoof2024 train
5 asvspoof2024 dev
5 asvspoof2024 dev_enroll
5 asvspoof2024 progress
5 asvspoof2024 progress_enroll
5 asvspoof2024 eval
5 asvspoof2024 eval_enroll"

while read -r job_stage dataset subset; do
  [[ -n $job_stage ]] || continue
  if (( job_stage < stage || job_stage > stop_stage )); then
    continue
  fi

  case $dataset in
    asvspoof2015) corpus_dir=$asvspoof2015_corpus_dir ;;
    asvspoof2017) corpus_dir=$asvspoof2017_corpus_dir ;;
    asvspoof2019) corpus_dir=$asvspoof2019_corpus_dir ;;
    asvspoof2021) corpus_dir=$asvspoof2021_corpus_dir ;;
    asvspoof2024) corpus_dir=$asvspoof2024_corpus_dir ;;
  esac

  output_dir=$data_dir/${dataset}_${subset}
  log_file=$log_dir/prepare_${dataset}_${subset}.log
  if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
    echo "[$dataset][stage$job_stage] Already prepared ${dataset}_${subset}"
    continue
  fi
  [[ -d $corpus_dir ]] || { echo "$0: missing $dataset corpus root: $corpus_dir" >&2; exit 1; }
done <<< "$job_specs"

for (( current_stage = stage; current_stage <= stop_stage; current_stage++ )); do
  pids=()
  job_names=()
  job_logs=()
  while read -r job_stage dataset subset; do
    [[ $job_stage == "$current_stage" ]] || continue
    case $dataset in
      asvspoof2015) corpus_dir=$asvspoof2015_corpus_dir ;;
      asvspoof2017) corpus_dir=$asvspoof2017_corpus_dir ;;
      asvspoof2019) corpus_dir=$asvspoof2019_corpus_dir ;;
      asvspoof2021) corpus_dir=$asvspoof2021_corpus_dir ;;
      asvspoof2024) corpus_dir=$asvspoof2024_corpus_dir ;;
    esac
    output_dir=$data_dir/${dataset}_${subset}
    log_file=$log_dir/prepare_${dataset}_${subset}.log
    if [[ -f $output_dir/.done && -s $output_dir/dataset.yaml && -s $output_dir/segments.csv && -s $output_dir/recordings.csv ]]; then
      echo "[$dataset][stage$current_stage] Already prepared ${dataset}_${subset}"
      continue
    fi
    echo "[$dataset][stage$current_stage] Preparing ${dataset}_${subset}"
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_file" -- \
      hyperion-prepare-data "$dataset" --corpus-dir "$corpus_dir" --subset "$subset" \
      --num-threads "$num_threads" --output-dir "$output_dir" &
    pids+=("$!")
    job_names+=("${dataset}_${subset}")
    job_logs+=("$log_file")
  done <<< "$job_specs"

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[asvspoof] Completed ${job_names[$i]}"
    else
      echo "[asvspoof] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
done
