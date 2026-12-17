#!/bin/bash
# Copyright
#                2023   Johns Hopkins University (Author: Jesus Villalba)
# Apache 2.0.
# Creates links for numbered archives in a split storage directory.

if [ $# -ne 2 ]; then
  echo "Usage: $0 <output-file-pattern> <num-jobs> (e.g. exp/vad_dir/vad.JOB.ark 40)" >&2
  exit 1
fi
output_file_pattern=$1
nj=$2

output_dir=$(dirname -- "$output_file_pattern")
archive_pattern=${output_file_pattern##*/}
if [[ $archive_pattern != *.JOB.* || ! $nj =~ ^[1-9][0-9]*$ ]]; then
  echo "$0: expected an archive pattern containing .JOB. and a positive job count" >&2
  exit 1
fi
[[ -d "$output_dir/storage" ]] || exit 0

echo "$0 $*"
for ((n = 1; n <= nj; n++)); do
  output_file=$output_dir/${archive_pattern/.JOB./.$n.}
  # Keep existing archives and links when resuming a stage.
  if [[ ! -e "$output_file" && ! -L "$output_file" ]]; then
    hyp_utils/create_data_link.pl "$output_file" || exit 1
  fi
done

