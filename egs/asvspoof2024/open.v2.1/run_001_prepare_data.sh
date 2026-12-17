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
  recipe_log "Prepare ASVspoof 2015 subsets"
  hyperion-prepare-data asvspoof2015 \
    --subset train \
    --corpus-dir "${asvspoof2015_root:?Set asvspoof2015_root in your environment}" \
    --use-kaldi-ids \
    --output-dir data/asvspoof2015_train
  hyperion-prepare-data asvspoof2015 \
    --subset dev \
    --corpus-dir "${asvspoof2015_root:?Set asvspoof2015_root in your environment}" \
    --use-kaldi-ids \
    --output-dir data/asvspoof2015_dev
  hyperion-prepare-data asvspoof2015 \
    --subset eval \
    --corpus-dir "${asvspoof2015_root:?Set asvspoof2015_root in your environment}" \
    --use-kaldi-ids \
    --output-dir data/asvspoof2015_eval

fi

if [[ $stage -le 2 ]]; then
  recipe_stage=2
  recipe_log "Prepare ASVspoof 2017 subsets"
  hyperion-prepare-data asvspoof2017 \
    --subset train \
    --corpus-dir "${asvspoof2017_root:?Set asvspoof2017_root in your environment}" \
    --use-kaldi-ids \
    --output-dir data/asvspoof2017_train
  hyperion-prepare-data asvspoof2017 \
    --subset dev \
    --corpus-dir "${asvspoof2017_root:?Set asvspoof2017_root in your environment}" \
    --use-kaldi-ids \
    --output-dir data/asvspoof2017_dev
  hyperion-prepare-data asvspoof2017 \
    --subset eval \
    --corpus-dir "${asvspoof2017_root:?Set asvspoof2017_root in your environment}" \
    --use-kaldi-ids \
    --output-dir data/asvspoof2017_eval

fi

if [[ $stage -le 3 ]]; then
  recipe_stage=3
  recipe_log "Prepare ASVspoof 2019 LA dataset"
  hyperion-prepare-data asvspoof2019 \
    --subset la_train \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_la_train
  hyperion-prepare-data asvspoof2019 \
    --subset la_dev \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_la_dev
  hyperion-prepare-data asvspoof2019 \
    --subset la_eval \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_la_eval
  hyperion-prepare-data asvspoof2019 \
    --subset la_dev_enroll \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_la_dev_enroll
  hyperion-prepare-data asvspoof2019 \
    --subset la_eval_enroll \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_la_eval_enroll

  recipe_log "Prepare ASVspoof 2019 PA dataset"
  hyperion-prepare-data asvspoof2019 \
    --subset pa_train \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_pa_train
  hyperion-prepare-data asvspoof2019 \
    --subset pa_dev \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_pa_dev
  hyperion-prepare-data asvspoof2019 \
    --subset pa_eval \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_pa_eval
  hyperion-prepare-data asvspoof2019 \
    --subset pa_dev_enroll \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_pa_dev_enroll
  hyperion-prepare-data asvspoof2019 \
    --subset pa_eval_enroll \
    --corpus-dir "${asvspoof2019_root:?Set asvspoof2019_root in your environment}" \
    --output-dir data/asvspoof2019_pa_eval_enroll

fi

if [[ $stage -le 4 ]]; then
  recipe_stage=4
  recipe_log "Prepare ASVspoof 2021 LA dataset"
  hyperion-prepare-data asvspoof2021 \
    --subset la_eval \
    --corpus-dir "${asvspoof2021_root:?Set asvspoof2021_root in your environment}" \
    --output-dir data/asvspoof2021_la_eval

  recipe_log "Prepare ASVspoof 2021 DF dataset"
  hyperion-prepare-data asvspoof2021 \
    --subset df_eval \
    --corpus-dir "${asvspoof2021_root:?Set asvspoof2021_root in your environment}" \
    --output-dir data/asvspoof2021_df_eval

  recipe_log "Prepare ASVspoof 2021 PA dataset"
  hyperion-prepare-data asvspoof2021 \
    --subset pa_eval \
    --corpus-dir "${asvspoof2021_root:?Set asvspoof2021_root in your environment}" \
    --output-dir data/asvspoof2021_pa_eval

fi

if [[ $stage -le 5 ]]; then
  recipe_stage=5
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

if [[ $stage -le 6 ]]; then
  recipe_stage=6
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

if [[ $stage -le 7 ]]; then
  recipe_stage=7
  if [ ! -d ./asvspoof5 ];then
    recipe_log "Clone the official ASVspoof5 scorer into $PWD/asvspoof5"
    git clone https://github.com/asvspoof-challenge/asvspoof5.git asvspoof5
  fi
  recipe_log "Write official Track 1 and Track 2 keys for dev and eval"
  bash local/prepare_official_keys.sh
fi

if [[ $stage -le 8 ]]; then
  recipe_stage=8
  recipe_log "Build data/train_open_la"
  hyperion-dataset merge \
    --dataset data/train_open_la \
    --input-datasets data/asvspoof2015_{train,dev,eval} \
		   data/asvspoof2019_la_{train,dev,dev_enroll,eval,eval_enroll} \
		   data/asvspoof2021_{df,la}_eval \
		   data/asvspoof2024_train
fi
