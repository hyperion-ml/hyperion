#!/usr/bin/env bash
# Prepare Common Voice manifests for the annotation pipeline.
set -e

. ./cmd.sh
. ./path.sh
. ./datapath.sh

stage=1
stop_stage=3
corpus_dir="$common_voice_root"
languages=""
subsets="train dev test"
data_dir=data/mozilla_common_voice
speech_quality_data_dir=data/mozilla_common_voice_speech_quality
log_dir=exp/mozilla_common_voice/log
speech_quality_log_dir=exp/mozilla_common_voice_speech_quality
num_threads=10
mem=16G
merge_mem_train=48G
merge_mem_dev=16G
merge_mem_test=16G
speech_quality_parts=60
speech_quality_parts_train=400
speech_quality_mem=16G
speech_quality_post_mem_train=48G
speech_quality_post_mem_dev=16G
speech_quality_post_mem_test=16G
cmd="$train_cmd"

help_message="Usage: $0 [options]
The corpus root must contain one directory (or directory link) per locale.
Options:
  --corpus-dir DIR   Corpus root (default: common_voice_root from datapath.sh)
  --stage N          First stage to run (default: 1)
  --stop-stage N     Last stage to run (default: 3)
  --languages LIST   Space-separated locale codes (default: all locales under corpus root)
  --subsets LIST     Space-separated TSV subsets (default: 'train dev test')
  --data-dir DIR     Prepared dataset root (default: data/mozilla_common_voice)
  --speech-quality-data-dir DIR  Output root for quality-annotated datasets
  --speech-quality-log-dir DIR   Speech-quality work root (default: exp/mozilla_common_voice_speech_quality)
  --speech-quality-parts N       Maximum shards per dev/test language (default: 60)
  --speech-quality-parts-train N Maximum shards per train language (default: 400)
  --speech-quality-mem SIZE      Memory per metric job (default: 16G)
  --speech-quality-post-mem-train SIZE  Memory for training dataset copy/join (default: 48G)
  --speech-quality-post-mem-dev SIZE    Memory for dev dataset copy/join (default: 16G)
  --speech-quality-post-mem-test SIZE   Memory for test dataset copy/join (default: 16G)
  --log-dir DIR      Job log root (default: exp/mozilla_common_voice/log)
  --num-threads N    CPUs and data preparation threads (default: 10)
  --mem SIZE         Memory per job (default: 16G)
  --merge-mem-train SIZE  Memory for the training merge (default: 48G)
  --merge-mem-dev SIZE    Memory for the dev merge (default: 16G)
  --merge-mem-test SIZE   Memory for the test merge (default: 16G)
  --cmd COMMAND      Submit command (default: hyperion-submit slurm --cfg conf/submit_slurm.yaml)"

. "$HYP_ROOT/hyp_utils/parse_options.sh" || exit 1
if [ "$#" -ne 0 ]; then
  echo "$help_message" >&2
  exit 1
fi

# Discover locale directories at runtime so new Common Voice languages are
# included automatically. Include both real directories and symlinks whose
# targets are directories; ignore broken links and links to files.
if [ -z "$languages" ]; then
  if [ ! -d "$corpus_dir" ]; then
    echo "$0: Common Voice corpus directory does not exist: $corpus_dir" >&2
    exit 1
  fi
  for locale_dir in "$corpus_dir"/*; do
    if [ -L "$locale_dir" ]; then
      [ -d "$locale_dir" ] || continue
    elif [ ! -d "$locale_dir" ]; then
      continue
    fi
    languages+=" ${locale_dir##*/}"
  done
  languages="${languages# }"
fi

if [ "$stage" -le 1 ] && [ "$stop_stage" -ge 1 ]; then
  if [ -z "$corpus_dir" ] || [ -z "$languages" ] || [ -z "$subsets" ]; then
    echo "$0: --corpus-dir and nonempty --languages and --subsets lists are required" >&2
    exit 1
  fi
  # Check all inputs before submitting the first job.
  for lang in $languages; do
    for subset in $subsets; do
      if [ -f "$data_dir/cv_${lang}_${subset}/.done" ]; then
        continue
      fi
      if [ ! -f "$corpus_dir/$lang/$subset.tsv" ] || [ ! -d "$corpus_dir/$lang/clips" ]; then
        echo "$0: expected $corpus_dir/$lang/$subset.tsv and $corpus_dir/$lang/clips/" >&2
        exit 1
      fi
    done
  done
  mkdir -p "$log_dir"
  pids=()
  job_names=()
  for lang in $languages; do
    for subset in $subsets; do
      if [ -f "$data_dir/cv_${lang}_${subset}/.done" ]; then
        echo "[commonvoice][stage1] Already prepared language=$lang subset=$subset"
        continue
      fi
      echo "[commonvoice][stage1] Preparing language=$lang subset=$subset"
      $cmd --num-threads "$num_threads" --mem "$mem" \
        --output-file "$log_dir/prepare_${lang}_${subset}.log" -- \
        hyperion-prepare-data commonvoice \
        --corpus-dir "$corpus_dir" --language "$lang" --subset "$subset" \
        --num-threads "$num_threads" \
        --output-dir "$data_dir/cv_${lang}_${subset}" &
      pids+=("$!")
      job_names+=("${lang}_${subset}")
    done
  done

  failed=0
  for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
      echo "[commonvoice][stage1] Completed ${job_names[$i]}"
    else
      echo "[commonvoice][stage1] Failed ${job_names[$i]} (see $log_dir/prepare_${job_names[$i]}.log)" >&2
      failed=1
    fi
  done
  if [ "$failed" -ne 0 ]; then
    exit 1
  fi
fi

if [ "$stage" -le 2 ] && [ "$stop_stage" -ge 2 ]; then
  mkdir -p "$log_dir"
  merge_pids=()
  merge_subsets=()
  merge_dirs=()
  for subset in $subsets; do
    output_dir="$data_dir/cv_${subset}"
    if [ -f "$output_dir/.done" ]; then
      if [ -f "$output_dir/dataset.yaml" ] && [ -s "$output_dir/segments.csv" ]; then
        echo "[commonvoice][stage2] Already merged subset=$subset"
        continue
      fi
      rm -f "$output_dir/.done"
    fi

    input_datasets=()
    for lang in $languages; do
      input_dir="$data_dir/cv_${lang}_${subset}"
      # Empty input TSVs are marked .done by stage 1 without a dataset manifest.
      if [ -f "$input_dir/dataset.yaml" ] && [ -s "$input_dir/segments.csv" ]; then
        input_datasets+=("$input_dir")
      else
        echo "[commonvoice][stage2] Skipping empty or missing dataset: $input_dir"
      fi
    done

    if [ "${#input_datasets[@]}" -eq 0 ]; then
      echo "[commonvoice][stage2] No nonempty $subset datasets to merge; skipping"
      continue
    fi

    case "$subset" in
      train) merge_mem="$merge_mem_train" ;;
      dev) merge_mem="$merge_mem_dev" ;;
      test) merge_mem="$merge_mem_test" ;;
      *) merge_mem=16G ;;
    esac
    echo "[commonvoice][stage2] Submitting $subset merge (${#input_datasets[@]} datasets, $merge_mem)"
    $cmd --num-threads 1 --mem "$merge_mem" \
      --output-file "$log_dir/merge_${subset}.log" -- \
      hyperion-dataset merge \
      --dataset "$output_dir" \
      --input-datasets "${input_datasets[@]}" &
    merge_pids+=("$!")
    merge_subsets+=("$subset")
    merge_dirs+=("$output_dir")
  done

  failed=0
  for i in "${!merge_pids[@]}"; do
    if wait "${merge_pids[$i]}"; then
      output_dir="${merge_dirs[$i]}"
      if [ -f "$output_dir/dataset.yaml" ] && [ -s "$output_dir/segments.csv" ]; then
        touch "$output_dir/.done"
        echo "[commonvoice][stage2] Completed ${merge_subsets[$i]} merge"
      else
        echo "[commonvoice][stage2] ${merge_subsets[$i]} merge completed without a valid dataset manifest in $output_dir" >&2
        failed=1
      fi
    else
      echo "[commonvoice][stage2] Failed ${merge_subsets[$i]} merge (see $log_dir/merge_${merge_subsets[$i]}.log)" >&2
      failed=1
    fi
  done
  if [ "$failed" -ne 0 ]; then
    exit 1
  fi
fi

if [ "$stage" -le 3 ] && [ "$stop_stage" -ge 3 ]; then
  if [ "$speech_quality_parts" -lt 1 ] || [ "$speech_quality_parts_train" -lt 1 ]; then
    echo "$0: speech-quality part counts must be at least 1" >&2
    exit 1
  fi
  mkdir -p "$speech_quality_log_dir"
  for lang in $languages; do
    for subset in $subsets; do
      name="${lang}_${subset}"
      input_dir="$data_dir/cv_${name}"
      output_dir="$speech_quality_data_dir/cv_${name}"
      metrics_dir="$speech_quality_log_dir/$name"
      metrics_log_dir="$metrics_dir/log"

      case "$subset" in
        train) post_mem="$speech_quality_post_mem_train" ;;
        dev) post_mem="$speech_quality_post_mem_dev" ;;
        test) post_mem="$speech_quality_post_mem_test" ;;
        *) post_mem=16G ;;
      esac

      if [ -f "$output_dir/.done" ] && [ -f "$output_dir/dataset.yaml" ] && [ -s "$output_dir/segments.csv" ]; then
        echo "[commonvoice][stage3] Already annotated language=$lang subset=$subset"
        continue
      fi
      if [ ! -f "$input_dir/dataset.yaml" ] || [ ! -s "$input_dir/segments.csv" ] || [ ! -s "$input_dir/recordings.csv" ]; then
        echo "[commonvoice][stage3] Skipping empty or missing dataset: $input_dir"
        continue
      fi

      num_recordings=$(awk 'END { print NR - 1 }' "$input_dir/recordings.csv")
      if [ "$num_recordings" -lt 1 ]; then
        echo "[commonvoice][stage3] Skipping dataset with no recordings: $input_dir"
        continue
      fi
      if [ "$subset" = train ]; then
        quality_parts=$speech_quality_parts_train
      else
        quality_parts=$speech_quality_parts
      fi
      if [ "$quality_parts" -gt "$num_recordings" ]; then
        quality_parts=$num_recordings
        echo "[commonvoice][stage3] Reducing shard count to $quality_parts for $name (recordings=$num_recordings)"
      fi

      mkdir -p "$metrics_log_dir"
      parts_marker="$metrics_dir/.num_parts"
      if [ ! -f "$parts_marker" ] || [ "$(cat "$parts_marker")" != "$quality_parts" ]; then
        # Shard outputs depend on the partition count; discard stale metrics but
        # keep the per-job logs when the count changes.
        rm -f "$metrics_dir"/segments.*.csv "$metrics_dir"/global_metrics.*.csv \
          "$metrics_dir/segments.csv" "$metrics_dir/global_metrics.csv"
        printf '%s\n' "$quality_parts" > "$parts_marker"
      fi
      echo "[commonvoice][stage3] Submitting speech-quality jobs for $name ($quality_parts parts)"
      quality_pids=()
      for ((part_idx = 1; part_idx <= quality_parts; part_idx++)); do
        segment_metrics="$metrics_dir/segments.${part_idx}.csv"
        global_metrics="$metrics_dir/global_metrics.${part_idx}.csv"
        if [ -s "$segment_metrics" ] && [ -s "$global_metrics" ]; then
          echo "[commonvoice][stage3] Reusing completed $name part=$part_idx"
          continue
        fi
        rm -f "$segment_metrics" "$global_metrics"
        $cmd --num-gpus 1 --num-threads 1 --mem "$speech_quality_mem" \
          --output-file "$metrics_log_dir/${part_idx}.log" -- \
          hyperion-eval-speech-quality-metrics \
          --dataset "$input_dir" \
          --no_use-whisper --use-utmos --use-dnsmos \
          --global-metrics-file "$global_metrics" \
          --segments-metrics-file "$segment_metrics" \
          --part-idx "$part_idx" --num-parts "$quality_parts" &
        quality_pids+=("$!")
        sleep 2s
      done

      failed=0
      for pid in "${quality_pids[@]}"; do
        if ! wait "$pid"; then
          failed=1
        fi
      done
      if [ "$failed" -ne 0 ]; then
        echo "$0: One or more $name metric jobs failed; see $metrics_log_dir/*.log" >&2
        exit 1
      fi

      $cmd --num-threads 1 --mem "$post_mem" \
        --output-file "$metrics_log_dir/cat.log" -- \
        hyperion-tables cat --table-type segments \
        --output-file "$metrics_dir/segments.csv" \
        --num-tables "$quality_parts" --skip-missing
      hyperion-accum-speech-quality-metrics \
        --output-file "$metrics_dir/global_metrics.csv" \
        --num-parts "$quality_parts"

      $cmd --num-threads 1 --mem "$post_mem" \
        --output-file "$metrics_log_dir/copy.log" -- \
        hyperion-dataset copy --dataset "$input_dir" --output-dataset "$output_dir"
      $cmd --num-threads 1 --mem "$post_mem" \
        --output-file "$metrics_log_dir/join.log" -- \
        hyperion-tables add_columns --table-type segments \
        --input-file "$output_dir/segments.csv" \
        --right-table-file "$metrics_dir/segments.csv" \
        --ignore-overlapping \
        --output-file "$output_dir/segments_with_quality.csv"
      mv "$output_dir/segments_with_quality.csv" "$output_dir/segments.csv"

      if [ -f "$output_dir/dataset.yaml" ] && [ -s "$output_dir/segments.csv" ]; then
        touch "$output_dir/.done"
        echo "[commonvoice][stage3] Completed speech-quality annotation for $name"
      else
        echo "$0: Annotation did not produce a valid dataset: $output_dir" >&2
        exit 1
      fi
    done
  done
fi
