#!/bin/bash
# Copyright
#                2019   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
#
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
. ./path.sh
. ./cmd.sh

stage=1
ngpu=4
config_file=default_config.sh
interactive=false

. ./hyp_utils/parse_options.sh
. "$config_file"

if [[ ! $ngpu =~ ^0*[1-9][0-9]*$ ]]; then
  recipe_log "Training requires at least one GPU. Set --ngpu to a positive integer (received '$ngpu')." >&2
  exit 1
fi

if [[ ! $stage =~ ^[1-2]$ ]]; then
  recipe_log "Supported training stages: 1 and 2" >&2
  exit 1
fi

train_data_dir=data/${nnet_train_data}
val_data_dir=data/${nnet_val_data}

if [ "$interactive" == "true" ];then
    cuda_cmd=(hyperion-submit local)
    submit_mem_option=--mem
fi

# Network Training
if [ $stage -le 1 ]; then
  recipe_stage=1
  recipe_log "Train $nnet_s1_name with $ngpu GPU(s) on $train_data_dir"
  submit_recipe_job "${cuda_cmd[@]}" "$submit_mem_option" 20G --num-gpus "$ngpu" \
    --output-file "$nnet_s1_dir/log/train.log" -- \
    hyperion-train-wav2vec2xvector "$nnet_type" --cfg "$nnet_s1_base_cfg" $nnet_s1_args $extra_args \
    --data.train.dataset.recordings-file "$train_data_dir/recordings.csv" \
    --data.train.dataset.segments-file "$train_data_dir/segments.csv" \
    --data.train.dataset.class-files "$train_data_dir/spoof_det.csv" \
    --data.val.dataset.recordings-file "$val_data_dir/recordings.csv" \
    --data.val.dataset.segments-file "$val_data_dir/segments.csv" \
    --trainer.exp-path "$nnet_s1_dir" \
    --num-gpus "$ngpu"
fi

# Finetune full model
if [ $stage -le 2 ]; then
  recipe_stage=2
  if [[ ! -r "$nnet_s1" ]]; then
    recipe_log "Stage 2 requires the stage 1 checkpoint $nnet_s1" >&2
    exit 1
  fi
  recipe_log "Fine-tune $nnet_s2_name with $ngpu GPU(s) on $train_data_dir"
  submit_recipe_job "${cuda_cmd[@]}" "$submit_mem_option" 20G --num-gpus "$ngpu" \
    --output-file "$nnet_s2_dir/log/train.log" -- \
    hyperion-finetune-wav2vec2xvector "$nnet_type" --cfg "$nnet_s2_base_cfg" $nnet_s2_args $extra_args \
    --data.train.dataset.recordings-file "$train_data_dir/recordings.csv" \
    --data.train.dataset.segments-file "$train_data_dir/segments.csv" \
    --data.train.dataset.class-files "$train_data_dir/spoof_det.csv" \
    --data.val.dataset.recordings-file "$val_data_dir/recordings.csv" \
    --data.val.dataset.segments-file "$val_data_dir/segments.csv" \
    --in-model-file "$nnet_s1" \
    --trainer.exp-path "$nnet_s2_dir" \
    --num-gpus "$ngpu"
fi
