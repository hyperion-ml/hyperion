#!/bin/bash
# Copyright
#                2020   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
#
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
. ./path.sh
. ./cmd.sh

stage=1
prior=0.655
system_names=""
system_dirs=""
output_dir=exp/cm_scores/fusion
fus_idx=""
. ./hyp_utils/parse_options.sh

if [[ $stage -le 1 ]]; then
  recipe_stage=1
  read -r -a names <<< "$system_names"
  read -r -a dirs <<< "$system_dirs"
  num_systems=${#dirs[@]}
  if ((num_systems < 2 || num_systems != ${#names[@]})); then
    recipe_log "Pass matching space-separated --system-names and --system-dirs for at least two systems." >&2
    exit 1
  fi
  max_systems=10
  fitted_systems=$((num_systems < max_systems ? num_systems : max_systems))
  fus_idx=${fus_idx:-$((fitted_systems - 1))}
  score_files_dev=()
  score_files_eval=()
  for system_dir in "${dirs[@]}"; do
    for subset in dev eval; do
      score_file="$system_dir/asvspoof2024_$subset/scores.tsv"
      if [[ ! -r "$score_file" ]]; then
        recipe_log "Missing fusion input $score_file" >&2
        exit 1
      fi
    done
    score_files_dev+=("$system_dir/asvspoof2024_dev/scores.tsv")
    score_files_eval+=("$system_dir/asvspoof2024_eval/scores.tsv")
  done
  recipe_log "Fit fusion on dev for $system_names and write outputs under $output_dir"
  hyperion-train-verification-greedy-fusion \
    --key-files data/asvspoof2024_dev/trials_track1.csv \
    --system-names "${names[@]}" \
    --score-files "${score_files_dev[@]}" \
    --model-file "$output_dir/fus.h5" \
    --prior "$prior" --lambda-reg 1e-3 --max-systems "$max_systems"

  for subset in dev eval; do
    name=asvspoof2024_$subset
    if [ "$subset" = dev ]; then
      score_files=("${score_files_dev[@]}")
    else
      score_files=("${score_files_eval[@]}")
    fi
    recipe_log "Fuse and evaluate scores for $name"
    hyperion-eval-verification-greedy-fusion \
      --ndx-file "data/$name/trials_track1.csv" \
      --in-score-files "${score_files[@]}" \
      --out-score-file "$output_dir/$name/scores.tsv" \
      --model-file "$output_dir/fus.h5" --fus-idx "$fus_idx"

    hyperion-eval-verification-metrics \
      --key-files "data/$name/trials_track1.csv" \
      --score-files "$output_dir/$name/scores.tsv" \
      --key-names all \
      --score-names all \
      --p-tar 0.95 --c-miss 1 --c-fa 10 \
      --output-file "$output_dir/$name/results.tsv"
  done
fi

if [[ $stage -le 2 ]]; then
  recipe_stage=2
  for name in asvspoof2024_dev asvspoof2024_eval; do
    recipe_log "Run official Track 1 fusion metrics on $name"
    python local/cm_scores_to_asvspoof5_format.py \
      --ndx-file "data/$name/trials_track1.csv" \
      --in-score-file "$output_dir/$name/scores.tsv" \
      --out-score-file "$output_dir/$name/official/score.tsv"

    python asvspoof5/evaluation-package/evaluation.py \
      --m t1 \
      --cm "$output_dir/$name/official/score.tsv" \
      --cm_key "data/$name/trials_track1_official.tsv" \
      | tee "$output_dir/$name/official/results.txt"
  done
fi
