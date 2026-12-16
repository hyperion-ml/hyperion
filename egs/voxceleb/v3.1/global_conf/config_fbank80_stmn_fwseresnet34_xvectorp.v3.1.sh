# Inherit the FwSE-ResNet34 frontend, data, and scoring settings.
. ../v1.3/global_conf/config_fbank80_stmn_fwseresnet34.v3.1.sh

nnet_name=${feat_type}_fwseresnet34_xvectorp.v3.1
nnet_s1_base_cfg=conf/train_fwseresnet34_xvectorp_stage1_v3.1.yaml
nnet_s1_name=$nnet_name.s1
nnet_s1_dir=exp/xvectorp_nnets/$nnet_s1_name
nnet_s1_checkpoint_prefix=model_ep0035_step

nnet_s2_base_cfg=conf/train_fwseresnet34_xvectorp_stage2_v3.1.yaml
nnet_s2_name=$nnet_name.s2
nnet_s2_dir=exp/xvectorp_nnets/$nnet_s2_name
nnet_s2_checkpoint_prefix=swa_model_ep0016_

# Checkpoint filenames include the optimizer step. Select the last checkpoint
# of the configured final epoch, or accept an explicit checkpoint override.
find_checkpoint() {
    local checkpoints=("$1/$2"*.pth)
    local checkpoint=${checkpoints[${#checkpoints[@]}-1]}
    if [[ ! -f "$checkpoint" ]]; then
        echo "No checkpoint matching $1/$2*.pth" >&2
        return 1
    fi
    printf '%s\n' "$checkpoint"
}
