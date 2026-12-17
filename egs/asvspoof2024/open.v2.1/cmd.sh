# Set ASVSPOOF_SUBMIT_BACKEND to local or slurm to override site detection.
submit_backend=${ASVSPOOF_SUBMIT_BACKEND:-}
if [[ -z "$submit_backend" ]]; then
  if [[ $(hostname -y 2>/dev/null) == clsp || $(hostname -f) == *.clsp.jhu.edu ]]; then
    submit_backend=slurm
  else
    submit_backend=local
  fi
fi

case "$submit_backend" in
  local)
    train_cmd=(hyperion-submit local)
    cuda_cmd=(hyperion-submit local)
    submit_mem_option=--mem
    ;;
  slurm)
    submit_cfg=${ASVSPOOF_SUBMIT_CFG:-conf/submit_clsp.yaml}
    train_submit_cfg=${ASVSPOOF_SUBMIT_TRAIN_CFG:-${ASVSPOOF_SUBMIT_CFG:-conf/submit_clsp_a100.yaml}}
    submit_mem_option=${ASVSPOOF_SUBMIT_MEM_OPTION:---mem-per-cpu}
    train_cmd=(hyperion-submit slurm --cfg "$submit_cfg")
    cuda_cmd=(hyperion-submit slurm --cfg "$train_submit_cfg")
    ;;
  *)
    printf 'Invalid ASVSPOOF_SUBMIT_BACKEND %s (expected local or slurm)\n' "$submit_backend" >&2
    return 1
    ;;
esac

recipe_log() {
  printf '[%s][%s]%s %s\n' "${PWD##*/}" "${0##*/}" "${recipe_stage:+[stage $recipe_stage]}" "$*"
}

submit_recipe_job() {
  local -a command=("$@")
  local i job_log array status
  for ((i = 0; i < ${#command[@]}; i++)); do
    case "${command[i]}" in
      --array) array=${command[i+1]} ;;
      --output-file) job_log=${command[i+1]} ;;
      --) break ;;
    esac
  done
  recipe_log "Run ${command[i+1]}${array:+ ($array)}. Log: $job_log"
  if "${command[@]}"; then
    return 0
  else
    status=$?
    recipe_log "Job failed with status $status. Log: $job_log" >&2
    return "$status"
  fi
}
