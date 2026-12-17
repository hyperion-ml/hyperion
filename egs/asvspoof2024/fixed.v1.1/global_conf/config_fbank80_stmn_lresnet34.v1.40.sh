# ConvNext2d Atto size

# acoustic features
feat_type=fbank80_stmn

#vad
#vad_config=conf/vad_16k.yaml
# we do

# x-vector training
nnet_train_data=asvspoof2024_train
nnet_val_data=asvspoof2024_dev

# x-vector cfg
nnet_type=resnet
nnet_name=${feat_type}_lresnet34.v1.40

nnet_s1_base_cfg=conf/train_lresnet34_xvec_stage1_v1.40.yaml
nnet_s1_name=$nnet_name.s1
nnet_s1_dir=exp/xvector_nnets/$nnet_s1_name
nnet_s1=$nnet_s1_dir/model_ep0002.pth
# nnet_s1=$nnet_s1_dir/model_ep0003.pth
# nnet_s1=$nnet_s1_dir/model_ep0005.pth
# nnet_s1=$nnet_s1_dir/model_ep0009.pth
