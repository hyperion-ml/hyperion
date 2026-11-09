# Slurm is the default backend for annotation jobs. Site-specific partitions,
# accounts, and other scheduler policy belong in conf/submit_slurm.yaml.
export train_cmd="hyperion-submit slurm --cfg conf/submit_slurm.yaml"
export cuda_cmd="$train_cmd"
export cuda_eval_cmd="$cuda_cmd"
