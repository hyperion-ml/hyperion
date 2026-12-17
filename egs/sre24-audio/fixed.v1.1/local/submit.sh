# Sourced by cmd.sh in both SRE24 Audio V1.1 tracks.
if [[ -n ${SRE24_SUBMIT_BACKEND:-} ]]; then
  submit_backend=$SRE24_SUBMIT_BACKEND
elif [[ $(hostname -d) == grid.cluster || $(hostname -f) == *.clsp.jhu.edu ]]; then
  submit_backend=slurm
else
  submit_backend=local
fi

submit_mem_option=--mem
case "$submit_backend" in
  local)
    train_cmd=(hyperion-submit local)
    cuda_cmd=(hyperion-submit local)
    cuda_eval_cmd=(hyperion-submit local)
    ;;
  slurm)
    if [[ $(hostname -d) == grid.cluster ]]; then
      cpu_cfg=conf/submit_coe_v100.yaml
      gpu_train_cfg=$cpu_cfg
      gpu_train_resources=(40G)
    else
      cpu_cfg=conf/submit_clsp.yaml
      gpu_train_cfg=$clsp_train_cfg
      gpu_train_resources=("${clsp_train_resources[@]}")
      # The original CLSP profiles allocated memory per CPU.
      submit_mem_option=--mem-per-cpu
    fi
    cpu_cfg=${SRE24_SUBMIT_CFG:-$cpu_cfg}
    gpu_train_cfg=${SRE24_SUBMIT_TRAIN_CFG:-${SRE24_SUBMIT_CFG:-$gpu_train_cfg}}
    submit_mem_option=${SRE24_SUBMIT_MEM_OPTION:-$submit_mem_option}
    train_cmd=(hyperion-submit slurm --cfg "$cpu_cfg" "$submit_mem_option" 4G)
    cuda_cmd=(hyperion-submit slurm --cfg "$gpu_train_cfg" "$submit_mem_option" "${gpu_train_resources[@]}")
    cuda_eval_cmd=("${train_cmd[@]}")
    ;;
  *)
    printf 'Invalid SRE24_SUBMIT_BACKEND %s (expected local or slurm)\n' "$submit_backend" >&2
    return 1
    ;;
esac

export TORCH_DISTRIBUTED_DEBUG=${TORCH_DISTRIBUTED_DEBUG:-DETAIL}

recipe_log() {
  local script=${0##*/}
  local prefix="[run${script:4:3}]"
  if [[ -n ${recipe_stage:-} ]]; then
    prefix+="[stage$recipe_stage]"
  fi
  printf '%s %s\n' "$prefix" "$*"
}

submit_recipe_job() {
  local -a command=("$@")
  local i log array
  for ((i = 0; i < ${#command[@]}; i++)); do
    case "${command[i]}" in
      --array) array=${command[i+1]} ;;
      --output-file) log=${command[i+1]} ;;
      --) break ;;
    esac
  done
  recipe_log "Launching ${command[i+1]}${array:+ ($array)}. Log: $log"
  if "${command[@]}"; then
    return 0
  else
    local status=$?
    recipe_log "Job failed with exit status $status. Log: $log" >&2
    return "$status"
  fi
}

wait_for_jobs() {
  local pid status=0
  for pid in "${job_pids[@]}"; do
    wait "$pid" || status=$?
  done
  job_pids=()
  return "$status"
}
