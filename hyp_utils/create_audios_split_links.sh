#!/bin/bash
# Copyright
#                2023   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
# Creates audio links in a split storage directory on the CLSP grid.

if [ $# -ne 3 ]; then
  echo "Usage: $0 <output-dir> <recordings-file> <audio-format>" >&2
  exit 1
fi
output_dir=$1
rec_file=$2
file_format=$3

if [[ $(hostname -f) != *.clsp.jhu.edu || ! -d "$output_dir/storage" ]]; then
  exit 0
fi

echo "$0 $*"
recording_ids=$(awk -F ',' '$1 != "" && $1 != "id" { print $1 }' "$rec_file") || exit 1
while IFS= read -r recording_id; do
  [[ -n "$recording_id" ]] || continue
  output_file=$output_dir/$recording_id.$file_format
  if [[ ! -e "$output_file" && ! -L "$output_file" ]]; then
    hyp_utils/create_data_link.pl --no-overwrite "$output_file" || exit 1
  fi
done <<< "$recording_ids"



