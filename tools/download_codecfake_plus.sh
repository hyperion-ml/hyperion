#!/usr/bin/env bash

# Download the CodecFake+ archives, label files, and README from Hugging Face.
# Interrupted files are resumed by wget when this script is run again.

set -euo pipefail

DATA_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
BASE_URL="https://huggingface.co/datasets/CodecFake/CodecFake_Plus_Dataset/resolve/main"
WGET="${WGET:-wget}"

if ! command -v "$WGET" >/dev/null 2>&1; then
  printf 'Required command not found: %s\n' "$WGET" >&2
  exit 1
fi

download_file() {
  local filename=$1
  local destination="$DATA_DIR/$filename"
  local url="$BASE_URL/$filename?download=true"

  printf '\nDownloading/resuming %s\n' "$filename"
  "$WGET" --continue --tries=5 --timeout=120 --waitretry=3 \
    --progress=dot:giga --output-document="$destination" "$url"
}

for filename in \
  Codecfake_plus_CoRS.part0 \
  Codecfake_plus_CoRS.part1 \
  Codecfake_plus_CoRS.part2 \
  Codecfake_plus_CoRS.part3 \
  CodecFake_plus_CoSG.tar.xz \
  CoRS_labels.txt \
  CoSG_labels.txt \
  README.md; do
  download_file "$filename"
done

printf '\nCodecFake+ downloads are in %s\n' "$DATA_DIR"
