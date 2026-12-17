#!/bin/bash
# Convert the labeled dev and eval trial keys to the ASVspoof5 scorer format.
set -e

for subset in dev eval; do
  data_dir=data/asvspoof2024_$subset
  awk -F, 'BEGIN { OFS="\t"; print "filename", "cm-label" }
    NR > 1 { print $2, ($3 == "target" ? "bonafide" : "spoof") }' \
    "$data_dir/trials_track1.csv" > "$data_dir/trials_track1_official.tsv"

  awk -F, 'BEGIN { OFS="\t"; print "spk", "filename", "cm-label", "asv-label" }
    NR > 1 { print $1, $2, ($3 == "spoof" ? "spoof" : "bonafide"), $3 }' \
    "$data_dir/trials_track2.csv" > "$data_dir/trials_track2_official.tsv"
done
