#!/bin/bash
# Copyright       2018   Johns Hopkins University (Author: Jesus Villalba)
#
# Apache 2.0.
#
set -e
. ./path.sh
. ./local/calibration_trials.sh
. ./cmd.sh
job_pids=()

stage=1
nnet_stage=""
config_file=default_config.sh
do_snorm=false
ncoh=250
# pca_var_r=0.95
# r_mu=100
# r_s=300
# plda_type=splda
# plda_y_dim=90
# w_mu=0.75
# w_B=0.0
# w_W=0.25

. parse_options.sh || exit 1
. "$config_file"
recipe_log "Starting at stage $stage with config $config_file (backend: $submit_backend)"
. datapath.sh

if [ -z "$nnet_stage" ];then
  nnet_stage=$max_nnet_stage
fi

if [ $nnet_stage -eq 1 ];then
  nnet=$nnet_s1
  nnet_name=$nnet_s1_name
elif [ $nnet_stage -eq 2 ];then
  nnet=$nnet_s2
  nnet_name=$nnet_s2_name
elif [ $nnet_stage -eq 3 ];then
  nnet=$nnet_s3
  nnet_name=$nnet_s3_name
fi

# pca_label=pca${pca_var_r}_rmu${r_mu}_rs${r_s}
# plda_label=${plda_type}y${plda_y_dim}_adapt_wmu${w_mu}_wb${w_B}_ww${w_W}
# be_name=${pca_label}_${plda_label}_v2
# be_sre24_name=$be_name

xvector_dir=exp/xvectors/$nnet_name
be_dir=exp/be/$nnet_name
be_sre21_dir=$be_dir/$be_sre21_name
be_sre24_dir=$be_dir/$be_sre24_name
score_dir=exp/scores/$nnet_name
score_plda_dir=$score_dir/${be_sre21_name}/plda
score_cosine_dir=$score_dir/cosine
score_cosine_snorm_dir=$score_dir/cosine_snorm
score_cosine_qmf_dir=$score_dir/cosine_qmf

score_plda_sre21_dir=$score_plda_dir
score_plda_dir=$score_dir/${be_sre24_name}/plda_${diar_label}

if [ $stage -le 1 ];then
  recipe_stage=1
  recipe_log "Eval PLDA Adapted to SRE24 dev by folds"
  for fold in 0 1
  do

    (
      job_pids=()
      fold_be_sre24_dir=$be_sre24_dir/folds/$fold
      fold_score_plda_dir=$score_plda_dir/folds/$fold

      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test

	recipe_log "Eval $data with adapted PLDA in $fold_score_plda_dir"
	(
	  submit_recipe_job "${train_cmd[@]}" --output-file "$fold_score_plda_dir/log/$data.log" -- \
		     python local/eval_plda_multispk_test_source_lang_adapted_backend.py \
		     --enroll-segments-file data/$fold_data_enroll/segments.csv \
		     --test-segments-file data/$fold_data_test/segments.csv \
		     --enroll-feats-file csv:$xvector_dir/$data_enroll/xvector.csv \
		     --feats-file csv:$xvector_dir/${diar_label}/$data_test/xvector.csv \
		     --ndx-file data/$fold_data_test/trials.csv \
		     --enroll-map-file data/$fold_data_enroll/enrollment.csv  \
		     --preproc-file $fold_be_sre24_dir/preproc_adapt.pkl \
		     --plda-file $fold_be_sre24_dir/plda_adapt.h5 \
		     --score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --source-types cts afv \
		     --langs ENG ARA FRA

	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_dir/${data}_results.tsv
	) &
	job_pids+=("$!")

      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-merge-scores --input-files $score_plda_dir/folds/{0,1}/${data}_scores.tsv \
			    --output-file $score_plda_dir/folds/0+1/${data}_scores.tsv
      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$score_plda_dir/folds/0+1/log/score_${data}.log" -- \
		 hyperion-eval-verification-metrics \
		 --cfg conf/folds/0+1/metrics_${data}.yaml \
		 --score-files $score_plda_dir/folds/0+1/${data}_scores.tsv \
		 --score-names $data \
		 --output-file $score_plda_dir/folds/0+1/${data}_results.tsv
      recipe_log "Results $data merged folds: $score_plda_dir/folds/0+1/${data}_results.tsv"
      grep -e eer -e equalized $score_plda_dir/folds/0+1/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

if [ $stage -le 2 ];then
  recipe_stage=2

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test

    recipe_log "Eval $data with adapted PLDA in $score_plda_dir"
    submit_recipe_job "${train_cmd[@]}" --output-file "$score_plda_dir/log/$data.log" -- \
	       python local/eval_plda_multispk_test_source_lang_adapted_backend.py \
	       --enroll-segments-file data/$data_enroll/segments.csv \
	       --test-segments-file data/$data_test/segments.csv \
	       --enroll-feats-file csv:$xvector_dir/$data_enroll/xvector.csv \
	       --feats-file csv:$xvector_dir/${diar_label}/$data_test/xvector.csv \
	       --ndx-file data/$data_test/trials.tsv \
	       --enroll-map-file data/$data_enroll/enrollment.csv  \
	       --preproc-file $be_sre24_dir/preproc_adapt.pkl \
	       --plda-file $be_sre24_dir/plda_adapt.h5 \
	       --score-file $score_plda_dir/${data}_scores.tsv \
	       --source-types cts afv \
	       --langs ENG ARA FRA

    submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$score_plda_dir/log/score_${data}.log" -- \
	       hyperion-eval-verification-metrics \
	       --cfg conf/metrics_${data}.yaml \
	       --score-files $score_plda_dir/${data}_scores.tsv \
	       --score-names $data \
	       --output-file $score_plda_dir/${data}_results.tsv

    recipe_log "Results $data: $score_plda_dir/${data}_results.tsv"
    grep -e eer -e equalized $score_plda_dir/${data}_results.tsv
  done
fi

if [ $stage -le 3 ];then
  recipe_stage=3
  recipe_log "Train calibration V1 for SRE24 on folds scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v1_folds
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.log" -- \
	     hyperion-train-verification-calibration \
	     --score-files $score_plda_dir/folds/0+1/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0+1/test/trials.csv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 5

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V1 folds for $data in ${score_plda_dir}_cal_v1"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		 hyperion-eval-verification-calibration \
		 --ndx-file data/$data_test/trials.csv \
		 --in-score-file $score_plda_dir/${data}_scores.tsv \
		 --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		 --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		 hyperion-eval-verification-metrics \
		 --cfg conf/metrics_${data}.yaml \
		 --score-files $score_plda_cal_dir/${data}_scores.tsv \
		 --score-names $data \
		 --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      grep -e eer -e equalized $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  fold_score_plda_dir=$score_plda_dir/folds/0+1
  fold_score_plda_cal_dir=$score_plda_cal_dir/folds/0+1
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    fold_data_enroll=$data_enroll/folds/0+1/test
    fold_data_test=$data_test/folds/0+1/test
    (
      recipe_log "Eval calibration V1 for $data in ${fold_score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		 hyperion-eval-verification-calibration \
		 --ndx-file data/$fold_data_test/trials.tsv \
		 --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		 --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		 --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$score_plda_cal_dir/folds/0+1/log/score_${data}.log" -- \
		 hyperion-eval-verification-metrics \
		 --cfg conf/folds/0+1/metrics_${data}.yaml \
		 --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		 --score-names $data \
		 --output-file $fold_score_plda_cal_dir/${data}_results.tsv
      recipe_log "Results $data merged $fold_score_plda_cal_dir/${data}_results.tsv"
      grep -e eer -e equalized $fold_score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs


fi

if [ $stage -le 4 ];then
  recipe_stage=4
  recipe_log "Train calibration V2 for SRE24 on folds scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v2_folds
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.log" -- \
	     local/train_verification_calibration_v2.py \
	     --score-files $score_plda_dir/folds/0+1/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0+1/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    ndx_file=$(calibration_trials_file "$data_test") || exit 1
    (
      recipe_log "Eval calibration V2 folds for $data in ${score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file "$ndx_file" \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/metrics_${data}.yaml \
		     --score-files $score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      grep -e eer -e equalized $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  fold_score_plda_dir=$score_plda_dir/folds/0+1
  fold_score_plda_cal_dir=$score_plda_cal_dir/folds/0+1
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    fold_data_enroll=$data_enroll/folds/0+1/test
    fold_data_test=$data_test/folds/0+1/test
    (
      recipe_log "Eval calibration V2 for $data in ${fold_score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		 local/eval_verification_calibration_v2.py \
		 --ndx-file data/$fold_data_test/trials.tsv \
		 --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		 --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		 --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$score_plda_cal_dir/folds/0+1/log/score_${data}.log" -- \
		 hyperion-eval-verification-metrics \
		 --cfg conf/folds/0+1/metrics_${data}.yaml \
		 --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		 --score-names $data \
		 --output-file $fold_score_plda_cal_dir/${data}_results.tsv
      recipe_log "Results $data merged $fold_score_plda_cal_dir/${data}_results.tsv"
      grep -e eer -e equalized $fold_score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

exit


if [ $stage -le -5 ];then
  recipe_stage=-5
  recipe_log "Train calibration V1 for SRE24 on folds scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v1_folds
  #train_fold_score_plda_dir=$score_plda_dir/folds/$train_fold
  #fold_score_plda_dir=$score_plda_dir/folds/$fold
  #fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.log" -- \
	     hyperion-train-verification-calibration \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 10 10 --aug-std 5

  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V1 folds for $data in ${score_plda_dir}_cal_v1"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     hyperion-eval-verification-calibration \
		     --ndx-file data/$data_test/trials.csv \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/metrics_${data}.yaml \
		     --score-files $score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      cat $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

if [ $stage -le -6 ];then
  recipe_stage=-6
  recipe_log "Train calibration V1 for SRE24 cheating on folds+cheating scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v1_cheat
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.log" -- \
	     hyperion-train-verification-calibration \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     $score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 3 3 3 3 10 10 --aug-std 5

  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V1 cheat for $data in ${score_plda_dir}_cal_v1"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     hyperion-eval-verification-calibration \
		     --ndx-file data/$data_test/trials.tsv \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/metrics_${data}.yaml \
		     --score-files $score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      cat $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for fold in 0 1
  do
    (
      job_pids=()
      fold_score_plda_dir=$score_plda_dir/folds/$fold
      fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test
	(
	  recipe_log "Eval calibration V2 for $data in ${score_plda_cal_dir}"
	  submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file data/$fold_data_test/trials.tsv \
		     --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_cal_dir/${data}_results.tsv

	) &
	job_pids+=("$!")
      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-tables average_results \
		      --input-files $score_plda_cal_dir/folds/{0,1}/${data}_results.tsv \
		      --output-file $score_plda_cal_dir/folds/avg/${data}_results.tsv
      recipe_log "Results $data avg folds in $score_plda_cal_dir/folds/avg/${data}_results.tsv"
      cat $score_plda_cal_dir/folds/avg/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs

fi

if [ $stage -le -7 ];then
  recipe_stage=-7
  recipe_log "Train calibration V2 for SRE24 cheating on folds scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v2_folds
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.log" -- \
	     local/train_verification_calibration_v2.py \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 10 10 --aug-std 0.5

  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V2 folds for $data in ${score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file data/$data_test/trials.tsv \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/metrics_${data}.yaml \
		     --score-files $score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      cat $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

if [ $stage -le -8 ];then
  recipe_stage=-8
  recipe_log "Train calibration V2 for SRE24 folds+cheating cheating on folds+cheating scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v2_cheat
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.log" -- \
	     local/train_verification_calibration_v2.py \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     $score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 3 3 3 3 10 10 --aug-std 0.5

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    ndx_file=$(calibration_trials_file "$data_test") || exit 1
    (
      recipe_log "Eval calibration V2 cheating for $data in ${score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file "$ndx_file" \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5
      if [[ "$data" =~ "dev" ]];then
	submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		   hyperion-eval-verification-metrics \
		   --cfg conf/metrics_${data}.yaml \
		   --score-files $score_plda_cal_dir/${data}_scores.tsv \
		   --score-names $data \
		   --output-file $score_plda_cal_dir/${data}_results.tsv

	recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
	cat $score_plda_cal_dir/${data}_results.tsv | grep -e average -e eer
      fi
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for fold in 0 1
  do
    (
      job_pids=()
      fold_score_plda_dir=$score_plda_dir/folds/$fold
      fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test
	(
	  recipe_log "Eval calibration V2 for $data in ${score_plda_cal_dir}"
	  submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file data/$fold_data_test/trials.tsv \
		     --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_cal_dir/${data}_results.tsv

	) &
	job_pids+=("$!")
      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-tables average_results \
		      --input-files $score_plda_cal_dir/folds/{0,1}/${data}_results.tsv \
		      --output-file $score_plda_cal_dir/folds/avg/${data}_results.tsv
      recipe_log "Results $data avg folds in $score_plda_cal_dir/folds/avg/${data}_results.tsv"
      cat $score_plda_cal_dir/folds/avg/${data}_results.tsv | grep -e average -e eer
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs

fi

if [ $stage -le 9 ];then
  recipe_stage=9
  recipe_log "Train calibration V1.1 for SRE24 folds+cheating on folds+cheating scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v1.1
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.1_fold0.log" -- \
	     local/train_verification_calibration_v1.1.py \
	     --score-files $score_plda_dir/folds/0/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration_fold0.h5 \
	     --gmm-file ${score_plda_cal_dir}/gmm_fold0.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5 &
	     job_pids+=("$!")

  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.1_fold1.log" -- \
	     local/train_verification_calibration_v1.1.py \
	     --score-files $score_plda_dir/folds/1/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration_fold1.h5 \
	     --gmm-file ${score_plda_cal_dir}/gmm_fold1.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5 &
	     job_pids+=("$!")

  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.1_cheat.log" -- \
	     local/train_verification_calibration_v1.1.py \
	     --score-files $score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration_cheat.h5 \
	     --gmm-file ${score_plda_cal_dir}/gmm_cheat.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5 &
	     job_pids+=("$!")
  wait_for_jobs

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V1.1 for $data in ${score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v1.1.py \
		     --ndx-file data/$data_test/trials.tsv \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-files ${score_plda_cal_dir}/calibration_{fold0,fold1,cheat}.h5 \
		     --gmm-files ${score_plda_cal_dir}/gmm_{fold0,fold1,cheat}.h5 \

      if [[ "$data" =~ "dev" ]];then
	submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		   hyperion-eval-verification-metrics \
		   --cfg conf/metrics_${data}.yaml \
		   --score-files $score_plda_cal_dir/${data}_scores.tsv \
		   --score-names $data \
		   --output-file $score_plda_cal_dir/${data}_results.tsv

	recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
	cat $score_plda_cal_dir/${data}_results.tsv | grep -e average -e eer
      fi
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for fold in 0 1
  do
    (
      job_pids=()
      fold_score_plda_dir=$score_plda_dir/folds/$fold
      fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test
	(
	  recipe_log "Eval calibration V1.1 for $data in ${score_plda_cal_dir} fold $fold"
	  submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v1.1.py \
		     --ndx-file data/$fold_data_test/trials.tsv \
		     --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		     --model-files ${score_plda_cal_dir}/calibration_{fold0,fold1,cheat}.h5 \
		     --gmm-files ${score_plda_cal_dir}/gmm_{fold0,fold1,cheat}.h5 \

	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_cal_dir/${data}_results.tsv

	) &
	job_pids+=("$!")
      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-tables average_results \
		      --input-files $score_plda_cal_dir/folds/{0,1}/${data}_results.tsv \
		      --output-file $score_plda_cal_dir/folds/avg/${data}_results.tsv
      recipe_log "Results $data avg folds in $score_plda_cal_dir/folds/avg/${data}_results.tsv"
      cat $score_plda_cal_dir/folds/avg/${data}_results.tsv | grep -e average -e eer
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs

fi

if [ $stage -le 10 ];then
  recipe_stage=10
  recipe_log "Train calibration V2.1 for SRE24 folds+cheating cheating on folds+cheating scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v2.1
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.1_fold0.log" -- \
	     local/train_verification_calibration_v2.1.py \
	     --score-files $score_plda_dir/folds/0/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration_fold0.h5 \
	     --gmm-file ${score_plda_cal_dir}/gmm_fold0.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5 &
	     job_pids+=("$!")

  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.1_fold1.log" -- \
	     local/train_verification_calibration_v2.1.py \
	     --score-files $score_plda_dir/folds/1/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration_fold1.h5 \
	     --gmm-file ${score_plda_cal_dir}/gmm_fold1.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5 &
	     job_pids+=("$!")

  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.1_cheat.log" -- \
	     local/train_verification_calibration_v2.1.py \
	     --score-files $score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration_cheat.h5 \
	     --gmm-file ${score_plda_cal_dir}/gmm_cheat.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5 &
	     job_pids+=("$!")
  wait_for_jobs

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    ndx_file=$(calibration_trials_file "$data_test") || exit 1
    (
      recipe_log "Eval calibration V2.1 for $data in ${score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.1.py \
		     --ndx-file "$ndx_file" \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-files ${score_plda_cal_dir}/calibration_{fold0,fold1,cheat}.h5 \
		     --gmm-files ${score_plda_cal_dir}/gmm_{fold0,fold1,cheat}.h5 \

      if [[ "$data" =~ "dev" ]];then
	submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		   hyperion-eval-verification-metrics \
		   --cfg conf/metrics_${data}.yaml \
		   --score-files $score_plda_cal_dir/${data}_scores.tsv \
		   --score-names $data \
		   --output-file $score_plda_cal_dir/${data}_results.tsv

	recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
	cat $score_plda_cal_dir/${data}_results.tsv | grep -e average -e eer
      fi
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for fold in 0 1
  do
    (
      job_pids=()
      fold_score_plda_dir=$score_plda_dir/folds/$fold
      fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test
	(
	  recipe_log "Eval calibration V2.1 for $data in ${score_plda_cal_dir} fold $fold"
	  submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.1.py \
		     --ndx-file data/$fold_data_test/trials.tsv \
		     --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		     --model-files ${score_plda_cal_dir}/calibration_{fold0,fold1,cheat}.h5 \
		     --gmm-files ${score_plda_cal_dir}/gmm_{fold0,fold1,cheat}.h5 \

	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_cal_dir/${data}_results.tsv

	) &
	job_pids+=("$!")
      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-tables average_results \
		      --input-files $score_plda_cal_dir/folds/{0,1}/${data}_results.tsv \
		      --output-file $score_plda_cal_dir/folds/avg/${data}_results.tsv
      recipe_log "Results $data avg folds in $score_plda_cal_dir/folds/avg/${data}_results.tsv"
      cat $score_plda_cal_dir/folds/avg/${data}_results.tsv | grep -e average -e eer
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs

fi


if [ "$do_snorm" == "false" ];then
  exit
fi

score_plda_dir=$score_dir/${be_sre24_name}/plda_${diar_label}_snorm_ncoh${ncoh}

if [ $stage -le 11 ];then
  recipe_stage=11
  recipe_log "Eval PLDA Adapted to SRE24 dev by folds"
  for fold in 0 1
  do

    (
      job_pids=()
      fold_be_sre24_dir=$be_sre24_dir/folds/$fold
      fold_score_plda_dir=$score_plda_dir/folds/$fold

      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test

	recipe_log "Eval $data with adapted PLDA in $fold_score_plda_dir"
	(
	  submit_recipe_job "${train_cmd[@]}" --output-file "$fold_score_plda_dir/log/$data.log" -- \
		     python local/eval_plda_multispk_test_source_lang_adapted_backend.py \
		     --enroll-segments-file data/$fold_data_enroll/segments.csv \
		     --test-segments-file data/$fold_data_test/segments.csv \
		     --enroll-feats-file csv:$xvector_dir/$data_enroll/xvector.csv \
		     --feats-file csv:$xvector_dir/${diar_label}/$data_test/xvector.csv \
		     --ndx-file data/$fold_data_test/trials.csv \
		     --enroll-map-file data/$fold_data_enroll/enrollment.csv  \
		     --preproc-file $fold_be_sre24_dir/preproc_adapt.pkl \
		     --plda-file $fold_be_sre24_dir/plda_adapt.h5 \
		     --score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --source-types cts afv \
		     --langs ENG ARA FRA \
		     --cohort-segments-files data/{sre_cts_superset,sre21_audio_eval_enroll,sre24_audio_dev_enroll}/segments.csv \
		     --cohort-feats-files csv:$xvector_dir/{sre_cts_superset,sre21_audio_eval_enroll,sre24_audio_dev_enroll}/xvector.csv \
		     --cohort-nbest $ncoh --avg-cohort-by speaker


	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_dir/${data}_results.tsv
	) &
	job_pids+=("$!")

      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-tables average_results \
		      --input-files $score_plda_dir/folds/{0,1}/${data}_results.tsv \
		      --output-file $score_plda_dir/folds/avg/${data}_results.tsv
      recipe_log "Results $data avg folds:"
      cat $score_plda_dir/folds/avg/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs

fi

if [ $stage -le 12 ];then
  recipe_stage=12
  recipe_log "Train/Eval calibration V1 for SRE24 folds"
  score_plda_cal_dir=${score_plda_dir}_cal_v1_folds
  for fold in 0 1
  do
    (
      job_pids=()
      if [ $fold -eq 0 ];then
	train_fold=1
      else
	train_fold=0
      fi
      #train_fold=$fold
      train_fold_score_plda_dir=$score_plda_dir/folds/$train_fold
      fold_score_plda_dir=$score_plda_dir/folds/$fold
      fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
      recipe_log "Train Calibration V1 for SRE24 fold $fold on $train_fold_score_plda_dir"
      submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/train_calibration_v1.log" -- \
	   hyperion-train-verification-calibration \
	   --score-files $train_fold_score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
	   --key-files data/sre24_{audio,audio-visual}_dev_test/folds/$train_fold/test/trials.csv \
	   --model-file ${fold_score_plda_cal_dir}/calibration.h5 \
	   --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 5

      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test

	(
	  recipe_log "Eval calibration V1 for $data in ${score_plda_dir}_cal_v1"
	  submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		     hyperion-eval-verification-calibration \
		     --ndx-file data/$fold_data_test/trials.csv \
		     --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${fold_score_plda_cal_dir}/calibration.h5

	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_cal_dir/${data}_results.tsv
	) &
	job_pids+=("$!")
      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-tables average_results \
		      --input-files $score_plda_cal_dir/folds/{0,1}/${data}_results.tsv \
		      --output-file $score_plda_cal_dir/folds/avg/${data}_results.tsv
      recipe_log "Results $data avg folds in $score_plda_cal_dir/folds/avg/${data}_results.tsv"
      cat $score_plda_cal_dir/folds/avg/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

if [ $stage -le 13 ];then
  recipe_stage=13
  recipe_log "Train/Eval calibration V2 for SRE24 folds"
  score_plda_cal_dir=${score_plda_dir}_cal_v2_folds
  for fold in 0 1
  do
    (
      job_pids=()
      if [ $fold -eq 0 ];then
	train_fold=1
      else
	train_fold=0
      fi
      #train_fold=$fold
      train_fold_score_plda_dir=$score_plda_dir/folds/$train_fold
      fold_score_plda_dir=$score_plda_dir/folds/$fold
      fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
      recipe_log "Train Calibration V1 for SRE24 fold $fold on $train_fold_score_plda_dir"
      submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/train_calibration_v2.log" -- \
		 local/train_verification_calibration_v2.py \
		 --score-files $train_fold_score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
		 --key-files data/sre24_{audio,audio-visual}_dev_test/folds/$train_fold/test/trials.tsv \
		 --model-file ${fold_score_plda_cal_dir}/calibration.h5 \
		 --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 --aug-std 0.5


      for data in sre24_audio_dev sre24_audio-visual_dev
      do
	data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
	data_test=${data}_test
	fold_data_enroll=$data_enroll/folds/$fold/test
	fold_data_test=$data_test/folds/$fold/test

	(
	  recipe_log "Eval calibration V2 for $data in ${score_plda_cal_dir}"
	  submit_recipe_job "${train_cmd[@]}" --output-file "${fold_score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file data/$fold_data_test/trials.tsv \
		     --in-score-file $fold_score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${fold_score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${fold_score_plda_cal_dir}/calibration.h5

	  submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$fold_score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/folds/$fold/metrics_${data}.yaml \
		     --score-files $fold_score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $fold_score_plda_cal_dir/${data}_results.tsv

	) &
	job_pids+=("$!")
      done
      wait_for_jobs
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    (
      hyperion-tables average_results \
		      --input-files $score_plda_cal_dir/folds/{0,1}/${data}_results.tsv \
		      --output-file $score_plda_cal_dir/folds/avg/${data}_results.tsv
      recipe_log "Results $data avg folds in $score_plda_cal_dir/folds/avg/${data}_results.tsv"
      cat $score_plda_cal_dir/folds/avg/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi


if [ $stage -le 14 ];then
  recipe_stage=14

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test

    recipe_log "Eval $data with adapted PLDA in $score_plda_dir"
    submit_recipe_job "${train_cmd[@]}" --output-file "$score_plda_dir/log/$data.log" -- \
	       python local/eval_plda_multispk_test_source_lang_adapted_backend.py \
	       --enroll-segments-file data/$data_enroll/segments.csv \
	       --test-segments-file data/$data_test/segments.csv \
	       --enroll-feats-file csv:$xvector_dir/$data_enroll/xvector.csv \
	       --feats-file csv:$xvector_dir/${diar_label}/$data_test/xvector.csv \
	       --ndx-file data/$data_test/trials.tsv \
	       --enroll-map-file data/$data_enroll/enrollment.csv  \
	       --preproc-file $be_sre24_dir/preproc_adapt.pkl \
	       --plda-file $be_sre24_dir/plda_adapt.h5 \
	       --score-file $score_plda_dir/${data}_scores.tsv \
	       --source-types cts afv \
	       --langs ENG ARA FRA \
	       --cohort-segments-files data/{sre_cts_superset,sre21_audio_eval_enroll,sre24_audio_dev_enroll}/segments.csv \
	       --cohort-feats-files csv:$xvector_dir/{sre_cts_superset,sre21_audio_eval_enroll,sre24_audio_dev_enroll}/xvector.csv \
	       --cohort-nbest $ncoh --avg-cohort-by speaker

    if [[ "$data" =~ "dev" ]];then
      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 6 --output-file "$score_plda_dir/log/score_${data}.log" -- \
		 hyperion-eval-verification-metrics \
		 --cfg conf/metrics_${data}.yaml \
		 --score-files $score_plda_dir/${data}_scores.tsv \
		 --score-names $data \
		 --output-file $score_plda_dir/${data}_results.tsv

      recipe_log "Results $data:"
      cat $score_plda_dir/${data}_results.tsv
    fi
  done
fi


if [ $stage -le 15 ];then
  recipe_stage=15
  recipe_log "Train calibration V1 for SRE24 cheating on folds scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v1_folds
  #train_fold_score_plda_dir=$score_plda_dir/folds/$train_fold
  #fold_score_plda_dir=$score_plda_dir/folds/$fold
  #fold_score_plda_cal_dir=$score_plda_cal_dir/folds/$fold
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.log" -- \
	     hyperion-train-verification-calibration \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 10 10 --aug-std 5

  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V1 folds for $data in ${score_plda_dir}_cal_v1"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     hyperion-eval-verification-calibration \
		     --ndx-file data/$data_test/trials.csv \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/metrics_${data}.yaml \
		     --score-files $score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      cat $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

if [ $stage -le 16 ];then
  recipe_stage=16
  recipe_log "Train calibration V1 for SRE24 cheating on folds+cheating scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v1_cheat
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v1.log" -- \
	     hyperion-train-verification-calibration \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     $score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 3 3 3 3 10 10 --aug-std 5

  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V1 cheat for $data in ${score_plda_dir}_cal_v1"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     hyperion-eval-verification-calibration \
		     --ndx-file data/$data_test/trials.tsv \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/metrics_${data}.yaml \
		     --score-files $score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      cat $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

if [ $stage -le 17 ];then
  recipe_stage=17
  recipe_log "Train calibration V2 for SRE24 cheating on folds scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v2_folds
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.log" -- \
	     local/train_verification_calibration_v2.py \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 10 10 10 10 --aug-std 0.5

  for data in sre24_audio_dev sre24_audio-visual_dev
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    (
      recipe_log "Eval calibration V2 folds for $data in ${score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file data/$data_test/trials.tsv \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5

      submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		     hyperion-eval-verification-metrics \
		     --cfg conf/metrics_${data}.yaml \
		     --score-files $score_plda_cal_dir/${data}_scores.tsv \
		     --score-names $data \
		     --output-file $score_plda_cal_dir/${data}_results.tsv

      recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
      cat $score_plda_cal_dir/${data}_results.tsv
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi

if [ $stage -le 18 ];then
  recipe_stage=18
  recipe_log "Train calibration V2 for SRE24 cheating on folds+cheating scores"
  score_plda_cal_dir=${score_plda_dir}_cal_v2_cheat
  submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/train_calibration_sre24_v2.log" -- \
	     local/train_verification_calibration_v2.py \
	     --score-files $score_plda_dir/folds/{0,1}/sre24_{audio,audio-visual}_dev_scores.tsv \
	     $score_plda_dir/sre24_{audio,audio-visual}_dev_scores.tsv \
	     --key-files data/sre24_{audio,audio-visual}_dev_test/folds/0/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/folds/1/test/trials.tsv \
	     data/sre24_{audio,audio-visual}_dev_test/trials.tsv \
	     --model-file ${score_plda_cal_dir}/calibration.h5 \
	     --lambda-reg 1e-5 --prior 0.01 --num-augs 3 3 3 3 10 10 --aug-std 0.5

  for data in sre24_audio_dev sre24_audio-visual_dev sre24_audio_eval sre24_audio-visual_eval
  do
    data_enroll=$(echo ${data}_enroll | sed 's@audio-visual@audio@')
    data_test=${data}_test
    ndx_file=$(calibration_trials_file "$data_test") || exit 1
    (
      recipe_log "Eval calibration V2 cheating for $data in ${score_plda_cal_dir}"
      submit_recipe_job "${train_cmd[@]}" --output-file "${score_plda_cal_dir}/log/$data.log" -- \
		     local/eval_verification_calibration_v2.py \
		     --ndx-file "$ndx_file" \
		     --in-score-file $score_plda_dir/${data}_scores.tsv \
		     --out-score-file ${score_plda_cal_dir}/${data}_scores.tsv \
		     --model-file ${score_plda_cal_dir}/calibration.h5
      if [[ "$data" =~ "dev" ]];then
	submit_recipe_job "${train_cmd[@]}" "$submit_mem_option" 12G --num-threads 3 --output-file "$score_plda_cal_dir/log/score_${data}.log" -- \
		   hyperion-eval-verification-metrics \
		   --cfg conf/metrics_${data}.yaml \
		   --score-files $score_plda_cal_dir/${data}_scores.tsv \
		   --score-names $data \
		   --output-file $score_plda_cal_dir/${data}_results.tsv

	recipe_log "Results $data: $score_plda_cal_dir/${data}_results.tsv"
	cat $score_plda_cal_dir/${data}_results.tsv
      fi
    ) &
    job_pids+=("$!")
  done
  wait_for_jobs
fi
