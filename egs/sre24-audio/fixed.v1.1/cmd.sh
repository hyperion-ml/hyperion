# Configure CPU jobs, GPU training, and GPU evaluation for the fixed track.
clsp_train_cfg=conf/submit_clsp.yaml
clsp_train_resources=(20G)
. ./local/submit.sh
