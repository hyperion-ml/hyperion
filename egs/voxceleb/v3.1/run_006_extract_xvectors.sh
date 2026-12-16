#!/bin/bash
set -e
. ./cmd.sh
. ./path.sh

stage=1
nnet_stage=2
config_file=default_config.sh
use_gpu=false
checkpoint=
. parse_options.sh
. "$config_file"

case "$nnet_stage" in
    1)
        nnet_name=$nnet_s1_name
        checkpoint=${checkpoint:-$(find_checkpoint "$nnet_s1_dir" "$nnet_s1_checkpoint_prefix")}
        ;;
    2)
        nnet_name=$nnet_s2_name
        checkpoint=${checkpoint:-$(find_checkpoint "$nnet_s2_dir" "$nnet_s2_checkpoint_prefix")}
        ;;
    *)
        echo "--nnet-stage must be 1 or 2" >&2
        exit 1
        ;;
esac
if [[ ! -f "$checkpoint" ]]; then
    echo "Checkpoint does not exist: $checkpoint" >&2
    exit 1
fi

infer_args=()
if [[ "$use_gpu" == true ]]; then
    xvec_cmd="$cuda_eval_cmd --num-gpus 1 --mem 6G"
    infer_args+=(--use-gpu)
else
    xvec_cmd="$train_cmd --mem 12G"
fi

extract() {
    local dataset=$1 nj=$2
    shift 2
    local output_dir=exp/xvectors/$nnet_name/$dataset
    local vad_args=()
    if [[ -n "$vad_config" ]]; then
        vad_args=(--vad-file "csv:data/$dataset/vad.csv")
    fi
    mkdir -p "$output_dir/log"
    $xvec_cmd --array "JOB=1:$nj" --output-file "$output_dir/log/extract_xvectors.JOB.log" -- \
        hyperion-infer-xvectorps "${infer_args[@]}" "${vad_args[@]}" "$@" \
        --part-idx JOB --num-parts "$nj" \
        --recordings-file "data/$dataset/recordings.csv" \
        --model-path "$checkpoint" \
        --xvector-path "ark,csv:$output_dir/xvector.JOB.ark,$output_dir/xvector.JOB.csv"
    hyperion-tables cat --table-type features \
        --output-file "$output_dir/xvector.csv" --num-tables "$nj"
}

if [[ $stage -le 1 && ( "$do_plda" == true || "$do_snorm" == true || "$do_qmf" == true ) ]]; then
    echo "[run006][stage1] Extracting training x-vectors for $nnet_data"
    extract "$nnet_data" 100 --random-utt-length --min-utt-length 2 --max-utt-length 30
fi
if (( stage <= 2 )); then
    datasets=(voxceleb1_test)
    if [[ "$do_voxsrc22" == true ]]; then
        datasets+=(voxsrc22_dev)
    fi
    for dataset in "${datasets[@]}"; do
        num_segs=$(awk 'END { print NR-1 }' "data/$dataset/segments.csv")
        nj=$((num_segs < 100 ? num_segs : 100))
        echo "[run006][stage2] Extracting evaluation x-vectors for $dataset (nj=$nj)"
        extract "$dataset" "$nj"
    done
fi
