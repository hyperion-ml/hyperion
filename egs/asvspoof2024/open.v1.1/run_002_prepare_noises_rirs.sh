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
nj=10
. ./hyp_utils/parse_options.sh
. ./datapath.sh

# We prepare the noise files and RIR for online speech augmentation
if [[ $stage -le 1 ]]; then
  recipe_stage=1
  for name in noise music speech
  do
    recipe_log "Prepare MUSAN $name"
    hyperion-prepare-data musan \
			  --corpus-dir "${musan_root:?Set musan_root in your environment}" \
			  --subset $name \
			  --output-dir data/musan_$name
  done
fi

if [[ $stage -le 2 ]]; then
  recipe_stage=2
  for name in musan_noise musan_music
  do
    input_data_dir=data/$name
    output_data_dir=data/${name}_proc_audio
    output_dir=exp/proc_audio/$name
    submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 4G \
      --array "JOB=1:$nj" --output-file "$output_dir/log/preproc_audios.JOB.log" -- \
	       hyperion-preprocess-audio-files \
	       --audio-format flac  \
	       --part-idx JOB --num-parts $nj \
	       --recordings-file $input_data_dir/recordings.csv \
	       --output-path $output_dir \
	       --output-recordings-file $output_dir/recordings.JOB.csv

    hyperion-tables cat \
		    --table-type recordings \
		    --output-file $output_dir/recordings.csv --num-tables $nj
    hyperion-dataset set_recordings \
		     --dataset $input_data_dir \
		     --recordings-file $output_dir/recordings.csv \
		     --output-dataset $output_data_dir


  done
fi

if [[ $stage -le 3 ]]; then
  recipe_stage=3
  # Create Babble noise from MUSAN speech files
  for name in musan_speech
  do
    input_data_dir=data/$name
    output_data_dir=data/${name}_babble
    output_dir=exp/proc_audio/${name}_babble
    mkdir -p "$output_data_dir"
    submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 4G \
      --output-file "$output_dir/log/make_babble_noise.log" -- \
	       hyperion-make-babble-noise-audio-files \
	       --audio-format flac \
	       --min-spks 3 --max-spks 10 --num-reuses 5 \
	       --recordings-file $input_data_dir/recordings.csv \
	       --output-path $output_dir \
	       --output-recordings-file $output_data_dir/recordings.csv
    hyperion-dataset make_from_recordings \
		     --dataset $output_data_dir \
		     --recordings-file $output_data_dir/recordings.csv
  done
fi

if [[ $stage -le 4 ]]; then
  recipe_stage=4
  recipe_log "Prepare the simulated and real room impulse responses"
  if [[ ! -d RIRS_NOISES ]]; then
    (
      # Keep the download and extraction private until the entire archive is ready.
      rir_tmp=$(mktemp -d .rir-extract.XXXXXX)
      trap 'rm -rf -- "$rir_tmp"' EXIT
      trap 'exit 1' HUP INT TERM
      recipe_log "Download and extract the OpenSLR RIR archive"
      wget -O "$rir_tmp/rirs_noises.zip" https://www.openslr.org/resources/28/rirs_noises.zip
      unzip -q "$rir_tmp/rirs_noises.zip" -d "$rir_tmp"
      if [[ ! -d "$rir_tmp/RIRS_NOISES/simulated_rirs/smallroom" ||
            ! -d "$rir_tmp/RIRS_NOISES/simulated_rirs/mediumroom" ||
            ! -d "$rir_tmp/RIRS_NOISES/real_rirs_isotropic_noises" ]]; then
        recipe_log "The OpenSLR archive is missing required RIR directories" >&2
        exit 1
      fi
      mv -T -- "$rir_tmp/RIRS_NOISES" RIRS_NOISES
    )
  fi
  hyperion-prepare-data rirs --corpus-dir RIRS_NOISES/simulated_rirs/smallroom --output-dir data/rirs_smallroom
  hyperion-prepare-data rirs --corpus-dir RIRS_NOISES/simulated_rirs/mediumroom --output-dir data/rirs_mediumroom
  hyperion-prepare-data rirs --corpus-dir RIRS_NOISES/real_rirs_isotropic_noises --output-dir data/rirs_real
  for rirs in rirs_smallroom rirs_mediumroom rirs_real
  do
    output_dir=exp/rirs/$rirs
    data_dir=data/$rirs
    submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 4G \
      --output-file "$output_dir/log/pack_rirs.log" -- \
	       hyperion-pack-wav-rirs --input $data_dir/recordings.csv \
	       --output h5,csv:$output_dir/rirs.h5,$output_dir/rirs.csv
    hyperion-dataset add_features --dataset $data_dir \
		     --features-name rirs --features-file $output_dir/rirs.csv

  done
fi
