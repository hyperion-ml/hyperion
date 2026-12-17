# SRE24 evaluation trials use the language annotations written by the LID stage.
calibration_trials_file() {
  local trial_dir=data/$1
  case "$1" in
    sre24_audio_eval_test|sre24_audio-visual_eval_test)
      if [[ ! -r "$trial_dir/trials_lid.tsv" ||
            "$trial_dir/trials.tsv" -nt "$trial_dir/trials_lid.tsv" ]]; then
        printf 'Run LID stage 4 to generate current annotations in %s/trials_lid.tsv.\n' "$trial_dir" >&2
        return 1
      fi
      printf '%s/trials_lid.tsv\n' "$trial_dir"
      ;;
    *)
      printf '%s/trials.tsv\n' "$trial_dir"
      ;;
  esac
}
