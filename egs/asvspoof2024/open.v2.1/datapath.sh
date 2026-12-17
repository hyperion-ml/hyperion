# Set corpus roots in the environment before data preparation on other sites.
if [[ $(hostname -y 2>/dev/null) == clsp || $(hostname -f) == *.clsp.jhu.edu ]]; then
  asvspoof_root=${asvspoof_root:-/export/fs06/corpora8/asvspoof}
  musan_root=${musan_root:-/export/corpora5/JHU/musan}
fi

if [[ -n ${asvspoof_root:-} ]]; then
  asvspoof2015_root=${asvspoof2015_root:-$asvspoof_root/2015}
  asvspoof2017_root=${asvspoof2017_root:-$asvspoof_root/2017}
  asvspoof2019_root=${asvspoof2019_root:-$asvspoof_root/2019}
  asvspoof2021_root=${asvspoof2021_root:-$asvspoof_root/2021}
  asvspoof2024_root=${asvspoof2024_root:-$asvspoof_root/2024}
fi
