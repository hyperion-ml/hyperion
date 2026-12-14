#!/bin/bash
set -e
. ./cmd.sh
. ./path.sh

stage=1
stop_stage=2
ngpu=4
config_file=default_config.sh
interactive=false
num_workers=""
use_tb=false
use_wandb=false
s1_checkpoint=""

. parse_options.sh
. "$config_file"

if [[ "$interactive" == true ]]; then
    cuda_cmd="hyperion-submit local"
fi

common_args=(
    --data.train.dataset.dataset-path "data/${nnet_data}_xvector_train"
    --data.val.dataset.dataset-path "data/${nnet_data}_xvector_val"
    --num-gpus "$ngpu"
)
if [[ -n "$num_workers" ]]; then
    common_args+=(
        --data.train.data_loader.num-workers "$num_workers"
        --data.val.data_loader.num-workers "$num_workers"
    )
fi
if [[ "$use_tb" == true ]]; then
    common_args+=(--trainer.use-tensorboard)
fi
if [[ "$use_wandb" == true ]]; then
    common_args+=(--trainer.use-wandb --trainer.wandb.project voxceleb-v3.1)
fi

train() {
    local command=$1 cfg=$2 exp_dir=$3
    shift 3
    mkdir -p "$exp_dir/log"
    $cuda_cmd --num-gpus "$ngpu" --output-file "$exp_dir/log/train.log" -- \
        "$command" "$nnet_type" --cfg "$cfg" \
        --trainer.exp-path "$exp_dir" "${common_args[@]}" "$@"
}

if (( stage <= 1 && stop_stage >= 1 )); then
    train hyperion-train-xvectorp "$nnet_s1_base_cfg" "$nnet_s1_dir"
fi
if (( stage <= 2 && stop_stage >= 2 )); then
    if [[ -z "$s1_checkpoint" ]]; then
        s1_checkpoint=$(find_checkpoint "$nnet_s1_dir" "$nnet_s1_checkpoint_prefix")
    fi
    train hyperion-finetune-xvectorp "$nnet_s2_base_cfg" "$nnet_s2_dir" \
        --in-model-file "$s1_checkpoint"
fi
