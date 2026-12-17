# The open track uses the CLSP A100 partition for GPU training.
clsp_train_cfg=conf/submit_clsp_a100.yaml
clsp_train_resources=(10G --num-threads 10)
. ./local/submit.sh
