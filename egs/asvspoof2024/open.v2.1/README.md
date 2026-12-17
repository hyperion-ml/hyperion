# ASVspoof 2024 open track v2.1

Train a pretrained WavLM Base or Wav2Vec2 Base model with an ECAPA-TDNN
countermeasure on `train_open_la`. Evaluate Track 1 on labeled ASVspoof 2024
dev and eval. The training mix includes ASVspoof 2015, 2019 LA, 2021 DF/LA,
and 2024 train. The default is the WavLM Base A100 configuration.

## Prerequisites

- Install Hyperion and configure its environment in the repository's
  `tools/path.sh`.
- Make the ASVspoof 2015, 2017, 2019, 2021, and 2024 corpora available for
  data preparation, including the labeled ASVspoof 2024 eval release. On CLSP
  the recipe uses `/export/fs06/corpora8/asvspoof` as the parent of the yearly
  directories. On other sites set `asvspoof_root` or set individual roots
  such as `asvspoof2019_root` and `asvspoof2024_root`.
- Set `musan_root` to MUSAN if you are outside CLSP. Data preparation clones
  the official ASVspoof5 scorer into this recipe's `asvspoof5/` directory.
  The noise script downloads OpenSLR RIRs. You can also provide a local
  `asvspoof5/` checkout and extracted `RIRS_NOISES/` ahead of time.
- Make the pretrained Hugging Face weights available through the configured
  model IDs and cache. The supplied training configs target A100 GPUs.

## Submit jobs

`hyperion-submit` selects Slurm on CLSP and local execution elsewhere. Set
`ASVSPOOF_SUBMIT_BACKEND=slurm` or `ASVSPOOF_SUBMIT_BACKEND=local` to override
detection. The default Slurm policy for preparation and extraction is
`conf/submit_clsp.yaml`. Set `ASVSPOOF_SUBMIT_CFG` to replace the site policy
or `ASVSPOOF_SUBMIT_TRAIN_CFG` to override training only.
Set `ASVSPOOF_SUBMIT_MEM_OPTION=--mem` for a Slurm site that requests total
memory instead of CLSP's per-CPU memory.
Training defaults to `conf/submit_clsp_a100.yaml` on Slurm.

## Stages

From this recipe directory, run the scripts in order.

| Script | Stages and outputs |
| --- | --- |
| `run_001_prepare_data.sh` | 1–4 prepare previous ASVspoof releases; 5–6 prepare ASVspoof 2024 train, dev, eval and enrollment; 7 prepares the scorer and official keys; 8 builds `data/train_open_la`. |
| `run_002_prepare_noises_rirs.sh` | 1 prepares MUSAN; 2 converts noise and music to FLAC; 3 creates babble; 4 prepares and packs RIRs. |
| `run_003_train_xvector.sh` | 1 trains from pretrained weights; 2 fine-tunes from the configured stage 1 checkpoint. Use `--ngpu 4` to set GPU count, or `--interactive true` for local training. Stage 3 is disabled. |
| `run_004_eval_track1.sh` | 2 extracts logits; 3 fits calibration on dev and scores both splits; 4 runs the official scorer on both splits. Use `--use-gpu true` for GPU extraction or `--nj 10` to change the maximum extraction array size. |

`--stage N` resumes at stage N and continues through the remaining stages in
that script. Submitted jobs print their log paths. Checkpoints and
`log/train.log` go to `exp/xvector_nnets/<model>/`. Track 1 scores,
`results.tsv`, and `official/results.txt` are grouped by split under
`exp/cm_scores/<model>/`.

Use the same `--config-file` in training and evaluation for the Wav2Vec2
alternatives under `global_conf/`. Evaluation defaults to the stage 1
checkpoint. Pass `--nnet-stage 2` to evaluate the fine-tuned checkpoint on
both splits.

This recipe creates its own `data/`, `exp/`, augmentation files, and scorer
checkout. Its scoring helpers and configs are included here.
