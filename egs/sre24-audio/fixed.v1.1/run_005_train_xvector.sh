#!/bin/bash
# Copyright
#                2019   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
#
set -e
. ./path.sh
. ./cmd.sh

stage=1
ngpu=4
config_file=default_config.sh
interactive=false

. parse_options.sh || exit 1
. "$config_file"
. datapath.sh

train_data_dir=data/${nnet_data}_train
val_data_dir=data/${nnet_data}_val

if [ "$interactive" == "true" ];then
    cuda_cmd=(hyperion-submit local)
    recipe_log "Interactive mode using local submission"
fi
recipe_log "Starting at stage $stage with config $config_file (backend: ${cuda_cmd[1]})"

# Network Training
if [ $stage -le 1 ]; then
  recipe_stage=1
  recipe_log "Train base x-vector model in $nnet_s1_dir using $nnet_s1_base_cfg ($ngpu GPUs)"
  if [[ ! -r "$nnet_s1_base_cfg" ]]; then
    recipe_log "Missing training config: $nnet_s1_base_cfg" >&2
    exit 1
  fi
  mkdir -p $nnet_s1_dir/log
  submit_recipe_job "${cuda_cmd[@]}" \
    --num-gpus "$ngpu" --output-file "$nnet_s1_dir/log/train.log" -- \
    hyperion-train-wav2xvector $nnet_type --cfg $nnet_s1_base_cfg \
    --data.train.dataset.recordings-file $train_data_dir/recordings.csv \
    --data.train.dataset.segments-file $train_data_dir/segments.csv \
    --data.train.dataset.class-files $train_data_dir/speaker.csv \
    --data.val.dataset.recordings-file $val_data_dir/recordings.csv \
    --data.val.dataset.segments-file $val_data_dir/segments.csv \
    --trainer.exp-path $nnet_s1_dir \
    --num-gpus $ngpu
fi


# Large Margin Fine-tuning
if [ $stage -le 2 ]; then
  recipe_stage=2
  recipe_log "Fine-tune x-vector model in $nnet_s2_dir using $nnet_s2_base_cfg ($ngpu GPUs)"
  if [[ ! -r "$nnet_s2_base_cfg" ]]; then
    recipe_log "Missing training config: $nnet_s2_base_cfg" >&2
    exit 1
  fi
  mkdir -p $nnet_s2_dir/log
  submit_recipe_job "${cuda_cmd[@]}" \
    --num-gpus "$ngpu" --output-file "$nnet_s2_dir/log/train.log" -- \
    hyperion-finetune-wav2xvector $nnet_type --cfg $nnet_s2_base_cfg \
    --data.train.dataset.recordings-file $train_data_dir/recordings.csv \
    --data.train.dataset.segments-file $train_data_dir/segments.csv \
    --data.train.dataset.class-files $train_data_dir/speaker.csv \
    --data.val.dataset.recordings-file $val_data_dir/recordings.csv \
    --data.val.dataset.segments-file $val_data_dir/segments.csv \
    --in-model-file $nnet_s1 \
    --trainer.exp-path $nnet_s2_dir \
    --num-gpus $ngpu
fi
