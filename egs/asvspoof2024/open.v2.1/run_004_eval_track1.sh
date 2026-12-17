#!/bin/bash
# Copyright
#                2024   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
#
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
. ./path.sh
. ./cmd.sh

stage=1
nnet_stage=1
config_file=default_config.sh
use_gpu=false
nj=10
xvec_chunk_length=120.0
. ./hyp_utils/parse_options.sh
. "$config_file"

case "$nnet_stage" in
  1) nnet=$nnet_s1; nnet_name=$nnet_s1_name ;;
  2) nnet=$nnet_s2; nnet_name=$nnet_s2_name ;;
  *)
    recipe_log "Supported model stages: 1 or 2" >&2
    exit 1
    ;;
esac

xvec_args=()
num_gpus=0
memory=12G
if [[ "$use_gpu" == true ]]; then
  xvec_args=(--use-gpu --chunk-length "$xvec_chunk_length")
  num_gpus=1
  memory=6G
fi

logit_dir=exp/cm_scores/$nnet_name

if [[ $stage -le 2 ]]; then
  recipe_stage=2
  if [[ ! -r "$nnet" ]]; then
    recipe_log "Missing model checkpoint $nnet. Run the training stage first." >&2
    exit 1
  fi
  for name in asvspoof2024_dev asvspoof2024_eval; do
    recordings="data/$name/recordings.csv"
    num_recordings=$(awk 'END { print NR - 1 }' "$recordings")
    num_parts=$((num_recordings < nj ? num_recordings : nj))
    if ((num_parts < 1)); then
      recipe_log "No extraction tasks for $name. Check $recordings and --nj." >&2
      exit 1
    fi
    vad_args=()
    if [[ -n ${vad_config:-} ]]; then
      vad_args=(--vad-file "csv:data/$name/vad.csv")
    fi
    output_dir=$logit_dir/$name
    recipe_log "Extract logits for $name into $output_dir"
    submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" "$memory" --num-gpus "$num_gpus" \
      --array "JOB=1:$num_parts" --output-file "$output_dir/log/extract_logits.JOB.log" -- \
      hyperion-eval-wav2vec2xvector-logits "${xvec_args[@]}" "${vad_args[@]}" \
      --part-idx JOB --num-parts "$num_parts" --recordings-file "$recordings" \
      --model-path "$nnet" \
      --output-spec "ark,csv:$output_dir/logits.JOB.ark,$output_dir/logits.JOB.csv"
    hyperion-tables cat --table-type features \
      --output-file "$output_dir/logits.csv" --num-tables "$num_parts"
    python local/spoof_logits_to_trial_scores.py \
      --segments-file "data/$name/segments.csv" \
      --logits-spec "csv:$output_dir/logits.csv" \
      --score-file "$output_dir/scores.tsv"
  done
fi

prior=0.655
if [[ $stage -le 3 ]]; then
  recipe_stage=3
  recipe_log "Fit Track 1 calibration on dev"
  # Fit on dev with the effective prior for p_spoof=0.05, c_miss=1, c_fa=10.
  hyperion-train-verification-calibration \
    --key-files data/asvspoof2024_dev/trials_track1.csv \
    --score-files "$logit_dir/asvspoof2024_dev/scores.tsv" \
    --prior "$prior" \
    --model-file "$logit_dir/asvspoof2024_dev/cal_p$prior.h5"

  for name in asvspoof2024_dev asvspoof2024_eval; do
    recipe_log "Calibrate and evaluate Track 1 scores on $name"
    hyperion-eval-verification-calibration \
      --ndx-file "data/$name/trials_track1.csv" \
      --in-score-file "$logit_dir/$name/scores.tsv" \
      --out-score-file "$logit_dir/$name/scores_cal_p$prior.tsv" \
      --model-file "$logit_dir/asvspoof2024_dev/cal_p$prior.h5"

    hyperion-eval-verification-metrics \
      --key-files "data/$name/trials_track1.csv" \
      --score-files "$logit_dir/$name/scores_cal_p$prior.tsv" \
      --key-names all \
      --score-names all \
      --p-tar 0.95 --c-miss 1 --c-fa 10 \
      --output-file "$logit_dir/$name/results.tsv"
  done
fi

if [[ $stage -le 4 ]]; then
  recipe_stage=4
  for name in asvspoof2024_dev asvspoof2024_eval; do
    recipe_log "Run official Track 1 metrics on $name"
    python local/cm_scores_to_asvspoof5_format.py \
      --ndx-file "data/$name/trials_track1.csv" \
      --in-score-file "$logit_dir/$name/scores_cal_p$prior.tsv" \
      --out-score-file "$logit_dir/$name/official/score.tsv"

    python asvspoof5/evaluation-package/evaluation.py \
      --m t1 \
      --cm "$logit_dir/$name/official/score.tsv" \
      --cm_key "data/$name/trials_track1_official.tsv" \
      | tee "$logit_dir/$name/official/results.txt"
  done
fi
