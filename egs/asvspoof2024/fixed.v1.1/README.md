# ASVspoof 2024 fixed track v1.1

Train a spoofing countermeasure on ASVspoof 2024 and score the labeled dev and
eval sets. The default model is an 80-bin log-Mel LResNet34. A ConvNeXt2D Atto
configuration is also available in `global_conf/`. The recipe includes Track 1
countermeasure evaluation and Track 2 speaker-verification and spoofing
evaluation.

## Prerequisites

- Install Hyperion and configure its environment in the repository's
  `tools/path.sh`.
- Make the ASVspoof 2024 train, dev, and labeled eval releases available,
  including the dev and eval enrollment metadata. On CLSP, the recipe uses
  `/export/fs06/corpora8/asvspoof/2024` by default. Elsewhere set
  `asvspoof2024_root` to the corpus directory.
- Set `musan_root` to MUSAN if you are outside CLSP. Data preparation clones the
  official ASVspoof5 scorer into this recipe's `asvspoof5/` directory. The noise
  script downloads OpenSLR RIRs into this recipe. You can also provide a local
  `asvspoof5/` checkout and extracted `RIRS_NOISES/` ahead of time.
- For Track 2, provide a speaker embedding checkpoint compatible with
  `hyperion-extract-wav2xvectors` and the fixed-track data rules. This recipe
  trains the countermeasure.

## Submit jobs

`hyperion-submit` selects Slurm on CLSP and local execution elsewhere. Set
`ASVSPOOF_SUBMIT_BACKEND=slurm` or `ASVSPOOF_SUBMIT_BACKEND=local` to override
detection. The Slurm defaults are in `conf/submit_clsp.yaml`.
`ASVSPOOF_SUBMIT_CFG` replaces that policy, and
`ASVSPOOF_SUBMIT_TRAIN_CFG` can set a separate training policy.
Set `ASVSPOOF_SUBMIT_MEM_OPTION=--mem` for a Slurm site that requests total
memory instead of CLSP's per-CPU memory.

## Stages

From this recipe directory, run the scripts in order.

| Script | Stages and outputs |
| --- | --- |
| `run_001_prepare_data.sh` | 1 prepares train, dev and dev enrollment; 3 prepares labeled eval and eval enrollment; 4 prepares the scorer and official keys. Manifests go to `data/`. |
| `run_002_prepare_noises_rirs.sh` | 1 prepares MUSAN noise and music; 2 converts them to FLAC; 3 prepares and packs RIRs. |
| `run_003_train_xvector.sh` | 1 trains the countermeasure. Use `--ngpu 4` to set GPU count, or `--interactive true` for local training. Checkpoints and `log/train.log` go to `exp/xvector_nnets/<model>/`. |
| `run_004_eval_track1.sh` | 2 extracts logits; 3 fits calibration on dev and scores both splits; 4 runs the official scorer on both splits. Use `--use-gpu true` for GPU extraction or `--nj 10` to change the maximum extraction array size. |
| `run_005_eval_track2.sh` | 2 extracts speaker embeddings; 3 scores cosine trials; 4 calibrates on dev and scores both splits; 5 combines ASV and Track 1 scores; 6 runs official Track 2 metrics. |
| `run_006_fusion_track1.sh` | 1 fits fusion on dev and applies it to both splits; 2 runs official metrics. Supply matching space-separated `--system-names` and `--system-dirs` for at least two systems with raw Track 1 scores on both splits. |

`--stage N` resumes at stage N and continues through the remaining stages in
that script. Use the same `--config-file` for training and evaluation when
choosing a model other than the default.

For Track 2, run Track 1 first and provide the speaker model:

```bash
./run_005_eval_track2.sh --spk-nnet /path/to/speaker-model.pth --spk-nnet-name speaker-model
```

Each submitted job prints its log path. Track 1 outputs go to
`exp/cm_scores/<model>/asvspoof2024_{dev,eval}/`. Track 2 outputs go to
`exp/asv_scores/<speaker-model>/` and
`exp/asvspoof_scores/<speaker-model>_cosine/<model>/`. Official metrics are
saved as `results.txt` in the corresponding `official/` directories. Fusion
defaults to `exp/cm_scores/fusion/` and accepts `--output-dir`.

This recipe creates its own `data/`, `exp/`, augmentation files, and scorer
checkout. Its scoring helpers and configs are included here.
