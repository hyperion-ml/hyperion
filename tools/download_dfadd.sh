#!/usr/bin/env bash

# Download the corrected DFADD release from its pinned Hugging Face revision.
# Archives are kept separate from the currently extracted corpus so this script
# does not overwrite or mix the existing files.

set -euo pipefail

CORPUS_DIR=${1:-/export/fs05/corpora7/DFADD}
REVISION=dfc1eea
DOWNLOAD_DIR="$CORPUS_DIR/downloads/$REVISION"
BASE_URL="https://huggingface.co/datasets/isjwdu/DFADD/resolve/$REVISION"

mkdir -p "$DOWNLOAD_DIR"

download_file() {
  local filename=$1
  local verify_zip=$2
  local destination="$DOWNLOAD_DIR/$filename"
  local partial="$destination.part"
  local url="$BASE_URL/$filename?download=true"

  if [[ -s "$destination" ]]; then
    if [[ "$verify_zip" != true ]] || unzip -tq "$destination" >/dev/null; then
      printf 'Already downloaded: %s\n' "$destination"
      return
    fi
    printf 'Existing archive is invalid; preserving it and downloading a fresh copy: %s\n' "$destination" >&2
    mv "$destination" "$destination.corrupt"
    : > "$partial"
  fi

  printf 'Downloading/resuming %s\n' "$filename"
  curl --fail --location --show-error --retry 8 --retry-delay 3 \
    --retry-all-errors --continue-at - --output "$partial" "$url"

  if [[ "$verify_zip" == true ]]; then
    if ! unzip -tq "$partial" >/dev/null; then
      printf 'Downloaded archive failed ZIP integrity check: %s\n' "$partial" >&2
      return 1
    fi
  fi

  mv "$partial" "$destination"
  printf 'Saved %s\n' "$destination"
}

for archive in \
  DATASET_GradTTS.zip \
  DATASET_MatchaTTS.zip \
  DATASET_NaturalSpeech2.zip \
  DATASET_PflowTTS.zip \
  DATASET_StyleTTS2.zip \
  DATASET_VCTK_BONAFIDE.zip; do
  download_file "$archive" true
done

download_file README.md false

printf 'DFADD release %s downloaded under %s\n' "$REVISION" "$DOWNLOAD_DIR"
