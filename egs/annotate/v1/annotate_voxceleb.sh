#!/usr/bin/env bash
# Prepare VoxCeleb manifests for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

recipe_name=voxceleb
stage=1
stop_stage=1
data_dir=data/voxceleb
log_dir=exp/voxceleb/log
voxceleb1_corpus_dir=$voxceleb1_root
voxceleb2_corpus_dir=$voxceleb2_root
num_threads=10
mem=16G
cmd=$train_cmd

help_message="Usage: $0 [options]
Prepare VoxCeleb1 test data and VoxCeleb2 training data.
VoxCeleb2 preparation includes the optional age/gender enrichment metadata.
Options:
  --stage N --stop-stage N      Stage range (default: 1..1)
  --data-dir DIR                Output root (default: data/voxceleb)
  --log-dir DIR                 Log root (default: exp/voxceleb/log)
  --voxceleb1-corpus-dir DIR    VoxCeleb1 root (default: $voxceleb1_root)
  --voxceleb2-corpus-dir DIR    VoxCeleb2 root (default: $voxceleb2_root)
  --num-threads N               CPUs/preparation threads (default: 10)
  --mem SIZE                    Memory per preparation job (default: 16G)
  --cmd COMMAND                 Submit command (default: $train_cmd)"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "$help_message"
  exit 0
fi
. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if (( $# )); then echo "$help_message" >&2; exit 1; fi
if (( stage < 1 || stop_stage < stage )) || ! [[ $num_threads =~ ^[1-9][0-9]*$ ]]; then
  echo "$0: invalid stage range or --num-threads" >&2; exit 1
fi
if [[ -z $voxceleb1_corpus_dir || -z $voxceleb2_corpus_dir || -z $data_dir || -z $cmd || -z $mem ]]; then
  echo "$0: corpus roots, --data-dir, --mem, and --cmd must be nonempty" >&2; exit 1
fi

if (( stage <= 1 && stop_stage >= 1 )); then
  if [[ ! -f $data_dir/voxceleb1_test/.done || ! -s $data_dir/voxceleb1_test/dataset.yaml || ! -s $data_dir/voxceleb1_test/segments.csv || ! -s $data_dir/voxceleb1_test/recordings.csv ]]; then
    [[ -d $voxceleb1_corpus_dir ]] || { echo "$0: missing VoxCeleb1 root: $voxceleb1_corpus_dir" >&2; exit 1; }
    for file in vox1_meta.csv lang_vox1_final.csv veri_test2.txt list_test_hard2.txt list_test_all2.txt; do
      [[ -s $voxceleb1_corpus_dir/$file ]] || { echo "$0: required VoxCeleb1 metadata/trials missing: $voxceleb1_corpus_dir/$file" >&2; exit 1; }
    done
  fi
  if [[ ! -f $data_dir/voxceleb2_train/.done || ! -s $data_dir/voxceleb2_train/dataset.yaml || ! -s $data_dir/voxceleb2_train/segments.csv || ! -s $data_dir/voxceleb2_train/recordings.csv || ! -f $data_dir/voxceleb2cat_train/.done || ! -s $data_dir/voxceleb2cat_train/dataset.yaml || ! -s $data_dir/voxceleb2cat_train/segments.csv || ! -s $data_dir/voxceleb2cat_train/recordings.csv ]]; then
    [[ -d $voxceleb2_corpus_dir/dev ]] || { echo "$0: expected VoxCeleb2 dev directory under $voxceleb2_corpus_dir" >&2; exit 1; }
    for file in vox2_meta.csv lang_vox2_final.csv; do
      [[ -s $voxceleb2_corpus_dir/$file ]] || { echo "$0: required VoxCeleb2 metadata missing: $voxceleb2_corpus_dir/$file" >&2; exit 1; }
    done
  fi
  job_pids=(); job_names=(); job_logs=()
  if [[ -f $data_dir/voxceleb1_test/.done && -s $data_dir/voxceleb1_test/dataset.yaml && -s $data_dir/voxceleb1_test/segments.csv && -s $data_dir/voxceleb1_test/recordings.csv ]]; then
    echo "[voxceleb][stage1] Already prepared voxceleb1_test"
  else
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/prepare_voxceleb1_test.log" -- \
      hyperion-prepare-data voxceleb1 --corpus-dir "$voxceleb1_corpus_dir" --task test --use-kaldi-ids \
      --num-threads "$num_threads" --output-dir "$data_dir/voxceleb1_test" &
    job_pids+=("$!"); job_names+=(voxceleb1_test); job_logs+=("$log_dir/prepare_voxceleb1_test.log")
  fi
  if [[ -f $data_dir/voxceleb2_train/.done && -s $data_dir/voxceleb2_train/dataset.yaml && -s $data_dir/voxceleb2_train/segments.csv && -s $data_dir/voxceleb2_train/recordings.csv ]] && grep -q '^id,.*speaker_age' "$data_dir/voxceleb2_train/segments.csv"; then
    echo "[voxceleb][stage1] Already prepared voxceleb2_train"
  else
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/prepare_voxceleb2_train.log" -- \
      hyperion-prepare-data voxceleb2 --corpus-dir "$voxceleb2_corpus_dir" --subset dev --use-kaldi-ids --enrichment-metadata \
      --num-threads "$num_threads" --output-dir "$data_dir/voxceleb2_train" &
    job_pids+=("$!"); job_names+=(voxceleb2_train); job_logs+=("$log_dir/prepare_voxceleb2_train.log")
  fi
  if [[ -f $data_dir/voxceleb2cat_train/.done && -s $data_dir/voxceleb2cat_train/dataset.yaml && -s $data_dir/voxceleb2cat_train/segments.csv && -s $data_dir/voxceleb2cat_train/recordings.csv ]] && grep -q '^id,.*speaker_age' "$data_dir/voxceleb2cat_train/segments.csv"; then
    echo "[voxceleb][stage1] Already prepared voxceleb2cat_train"
  else
    $cmd --num-threads "$num_threads" --mem "$mem" --output-file "$log_dir/prepare_voxceleb2cat_train.log" -- \
      hyperion-prepare-data voxceleb2 --corpus-dir "$voxceleb2_corpus_dir" --subset dev --cat-videos --use-kaldi-ids --enrichment-metadata \
      --num-threads "$num_threads" --output-dir "$data_dir/voxceleb2cat_train" &
    job_pids+=("$!"); job_names+=(voxceleb2cat_train); job_logs+=("$log_dir/prepare_voxceleb2cat_train.log")
  fi
  failed=0
  for i in "${!job_pids[@]}"; do
    if wait "${job_pids[$i]}"; then
      echo "[voxceleb] Completed ${job_names[$i]}"
    else
      echo "[voxceleb] Failed ${job_names[$i]} (see ${job_logs[$i]})" >&2
      failed=1
    fi
  done
  if (( failed )); then exit 1; fi
fi
