#!/bin/bash
# Copyright
#                2020   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
#
set -e
. ./path.sh
. ./cmd.sh

stage=1
nj=10
config_file=default_config.sh
. parse_options.sh || exit 1
. "$config_file"
recipe_log "Starting at stage $stage with config $config_file (backend: $submit_backend)"
. datapath.sh

# We prepare the noise files and RIR for online speech augmentation
if [ $stage -le 1 ]; then
  recipe_stage=1
  for name in noise music speech
  do
    hyperion-prepare-data musan \
			  --corpus-dir $musan_root \
			  --subset $name \
			  --output-dir data/musan_$name
  done
fi

if [ $stage -le 2 ]; then
  recipe_stage=2
  # # Prepare to distribute data over multiple machines
  # # This only does something at CLSP grid

  for name in musan_noise musan_music
  do
    input_data_dir=data/$name
    output_data_dir=data/${name}_proc_audio
    output_dir=exp/proc_audio/$name
    submit_recipe_job "${train_cmd[@]}" --array "JOB=1:$nj" --output-file "$output_dir/log/preproc_audios_${name}.JOB.log" -- \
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

if [ $stage -le 3 ]; then
  recipe_stage=3
  # Create Babble noise from MUSAN speech files
  for name in musan_speech
  do
    input_data_dir=data/$name
    output_data_dir=data/${name}_babble
    output_dir=exp/proc_audio/${name}_babble
    submit_recipe_job "${train_cmd[@]}" --output-file "$output_dir/log/make_babble_noise_${name}.log" -- \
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

if [ $stage -le 4 ]; then
  recipe_stage=4
  if [ ! -d "RIRS_NOISES" ]; then
    # Download the package that includes the real RIRs, simulated RIRs, isotropic noises and point-source noises
    wget --no-check-certificate http://www.openslr.org/resources/28/rirs_noises.zip
    unzip rirs_noises.zip
  fi
  hyperion-prepare-data rirs --corpus-dir RIRS_NOISES/simulated_rirs/smallroom --output-dir data/rirs_smallroom
  hyperion-prepare-data rirs --corpus-dir RIRS_NOISES/simulated_rirs/mediumroom --output-dir data/rirs_mediumroom
  hyperion-prepare-data rirs --corpus-dir RIRS_NOISES/real_rirs_isotropic_noises --output-dir data/rirs_real
  for rirs in rirs_smallroom rirs_mediumroom rirs_real
  do
    output_dir=exp/rirs/$rirs
    data_dir=data/$rirs
    submit_recipe_job "${train_cmd[@]}" --output-file "$output_dir/log/pack_rirs_${rirs}.log" -- \
	       hyperion-pack-wav-rirs ${args} --input $data_dir/recordings.csv \
	       --output h5,csv:$output_dir/rirs.h5,$output_dir/rirs.csv || exit 1;
    hyperion-dataset add_features --dataset $data_dir \
		     --features-name rirs --features-file $output_dir/rirs.csv

  done
fi
