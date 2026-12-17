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
spk_nnet=${spk_nnet:-}
spk_nnet_name=${spk_nnet_name:-}
. ./hyp_utils/parse_options.sh
. "$config_file"

case "$nnet_stage" in
  1) nnet_name=$nnet_s1_name ;;
  *)
    recipe_log "Supported model stages: 1" >&2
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

if [[ -z "$spk_nnet_name" ]]; then
  recipe_log "Set --spk-nnet-name to the speaker model experiment name." >&2
  exit 1
fi

cm_score_dir=exp/cm_scores/$nnet_name
xvector_dir=exp/xvectors/$spk_nnet_name
asv_score_dir=exp/asv_scores/$spk_nnet_name
asv_score_cosine_dir=$asv_score_dir/cosine
asv_score_cosine_cal_dir=$asv_score_dir/cosine_cal
asvspoof_score_dir=exp/asvspoof_scores/${spk_nnet_name}_cosine/$nnet_name

if [[ $stage -le 2 ]]; then
  recipe_stage=2
  if [[ ! -r "$spk_nnet" ]]; then
    recipe_log "Set --spk-nnet to a readable speaker checkpoint." >&2
    exit 1
  fi
  for name in asvspoof2024_dev_enroll asvspoof2024_dev asvspoof2024_eval_enroll asvspoof2024_eval; do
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
    output_dir=$xvector_dir/$name
    recipe_log "Extract xvectors for $name into $output_dir"
    submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" "$memory" --num-gpus "$num_gpus" \
      --array "JOB=1:$num_parts" --output-file "$output_dir/log/extract_xvectors.JOB.log" -- \
      hyperion-extract-wav2xvectors "${xvec_args[@]}" "${vad_args[@]}" \
      --part-idx JOB --num-parts "$num_parts" --recordings-file "$recordings" \
      --model-path "$spk_nnet" \
      --output-spec "ark,csv:$output_dir/xvector.JOB.ark,$output_dir/xvector.JOB.csv"
    hyperion-tables cat --table-type features \
      --output-file "$output_dir/xvector.csv" --num-tables "$num_parts"
  done
fi

if [[ $stage -le 3 ]]; then
  recipe_stage=3
  for name in asvspoof2024_dev asvspoof2024_eval; do
    recipe_log "Evaluate speaker verification on $name"
    submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 4G \
      --output-file "$asv_score_cosine_dir/log/$name.log" -- \
      hyperion-eval-cosine-scoring-backend \
      --enroll-feats-file "csv:$xvector_dir/${name}_enroll/xvector.csv" \
      --feats-file "csv:$xvector_dir/$name/xvector.csv" \
      --ndx-file "data/$name/trials_track2.csv" \
      --enroll-map-file "data/${name}_enroll/enroll.csv" \
      --score-file "$asv_score_cosine_dir/${name}_scores.csv"
  done
fi

if [[ $stage -le 4 ]]; then
  recipe_stage=4
  recipe_log "Fit ASV calibration on dev"
  # Fit ASV calibration on bonafide dev trials at the effective prior.
  hyperion-train-verification-calibration \
    --key-files data/asvspoof2024_dev/trials_track2.csv \
    --score-files "$asv_score_cosine_dir/asvspoof2024_dev_scores.csv" \
    --prior 0.90 \
    --model-file "$asv_score_cosine_cal_dir/cal.h5"

  for name in asvspoof2024_dev asvspoof2024_eval; do
    recipe_log "Calibrate and evaluate ASV scores on $name"
    hyperion-eval-verification-calibration \
      --ndx-file "data/$name/trials_track2.csv" \
      --in-score-file "$asv_score_cosine_dir/${name}_scores.csv" \
      --out-score-file "$asv_score_cosine_cal_dir/${name}_scores.csv" \
      --model-file "$asv_score_cosine_cal_dir/cal.h5"

    hyperion-eval-verification-metrics \
      --key-files "data/$name/trials_track2.csv" \
      --score-files "$asv_score_cosine_cal_dir/${name}_scores.csv" \
      --key-names all \
      --score-names all \
      --p-tar 0.99 --c-miss 1 --c-fa 10 \
      --output-file "$asv_score_cosine_cal_dir/${name}_results.tsv"
  done
fi

if [[ $stage -le 5 ]]; then
  recipe_stage=5
  for name in asvspoof2024_dev asvspoof2024_eval; do
    recipe_log "Combine ASV and countermeasure scores on $name"
    python local/combine_asv_cm_scores.py \
      --asv-score-file "$asv_score_cosine_cal_dir/${name}_scores.csv" \
      --cm-score-file "$cm_score_dir/$name/scores_cal_p0.655.tsv" \
      --out-score-file "$asvspoof_score_dir/${name}_scores.tsv" \
      --p-tar 0.9405 --p-spoof 0.05 --c-miss 1 --c-fa 10 --c-fa-spoof 10
  done
fi

if [[ $stage -le 6 ]]; then
  recipe_stage=6
  for name in asvspoof2024_dev asvspoof2024_eval; do
    recipe_log "Run official Track 2 metrics on $name"
    python local/asvspoof_scores_to_asvspoof5_format.py \
      --ndx-file "data/$name/trials_track2.csv" \
      --asv-score-file "$asv_score_cosine_cal_dir/${name}_scores.csv" \
      --cm-score-file "$cm_score_dir/$name/scores_cal_p0.655.tsv" \
      --asvspoof-score-file "$asvspoof_score_dir/${name}_scores.tsv" \
      --out-score-file "$asvspoof_score_dir/official/$name/score.tsv"

    python asvspoof5/evaluation-package/evaluation.py \
      --m t2_tandem \
      --sasv "$asvspoof_score_dir/official/$name/score.tsv" \
      --sasv_key "data/$name/trials_track2_official.tsv" \
      | tee "$asvspoof_score_dir/official/$name/results.txt"
  done
fi
