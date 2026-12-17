#!/bin/bash
# Copyright
#                2018   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
#
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
. ./path.sh
. ./cmd.sh

stage=1

. ./hyp_utils/parse_options.sh
. ./datapath.sh


if [[ $stage -le 1 ]]; then
  recipe_stage=1
  recipe_log "Prepare ASVspoof 2024 train dataset"
  hyperion-prepare-data asvspoof2024 \
			--subset train \
			--corpus-dir "${asvspoof2024_root:?Set asvspoof2024_root in your environment}" \
			--output-dir data/asvspoof2024_train

  recipe_log "Prepare ASVspoof 2024 dev-enroll dataset"
  hyperion-prepare-data asvspoof2024 \
			--subset dev_enroll \
			--corpus-dir "${asvspoof2024_root:?Set asvspoof2024_root in your environment}" \
			--output-dir data/asvspoof2024_dev_enroll

  recipe_log "Prepare ASVspoof 2024 dev-test dataset"
  hyperion-prepare-data asvspoof2024 \
			--subset dev \
			--corpus-dir "${asvspoof2024_root:?Set asvspoof2024_root in your environment}" \
			--output-dir data/asvspoof2024_dev

fi

if [[ $stage -le 3 ]]; then
  recipe_stage=3
  recipe_log "Prepare ASVspoof 2024 eval dataset"
  hyperion-prepare-data asvspoof2024 \
			--subset eval \
			--corpus-dir "${asvspoof2024_root:?Set asvspoof2024_root in your environment}" \
			--output-dir data/asvspoof2024_eval

  recipe_log "Prepare ASVspoof 2024 eval-enroll dataset"
  hyperion-prepare-data asvspoof2024 \
			--subset eval_enroll \
			--corpus-dir "${asvspoof2024_root:?Set asvspoof2024_root in your environment}" \
			--output-dir data/asvspoof2024_eval_enroll


fi

if [[ $stage -le 4 ]]; then
  recipe_stage=4
  if [ ! -d ./asvspoof5 ];then
    recipe_log "Clone the official ASVspoof5 scorer into $PWD/asvspoof5"
    git clone https://github.com/asvspoof-challenge/asvspoof5.git asvspoof5
  fi
  recipe_log "Write official Track 1 and Track 2 keys for dev and eval"
  bash local/prepare_official_keys.sh
fi
