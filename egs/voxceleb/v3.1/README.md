# VoxCeleb v3.1 XVectorP

This recipe uses the FwSE-ResNet34 preset from [VoxCeleb v1.3](../v1.3/README.md).
It trains with one reverb/noise augmentation per waveform and runs the
classification objective with prototype code rate, prototype SIGReg, and
embedding SIGReg all disabled. Both training YAMLs explicitly set their
weights to zero.

Run from this directory with Hyperion installed in the active environment.
Use the prepared v1.3 `data/` directory or run steps 001–004 here after
configuring the corpus paths. The training steps read the train and
validation `dataset.yaml` manifests produced by step 004.

```bash
./run_005_train_xvectorp.sh
./run_006_extract_xvectors.sh
./run_007_eval_be.sh
```

Training runs the 35-epoch base stage and the 15-epoch large-margin
fine-tuning stage. Stage 2 uses `hyperion-finetune-xvectorp` to load the
Stage 1 weights, apply the supported model overrides, and start a new
optimizer. It selects hard prototypes from the initial classifier and
averages weights starting at optimizer step 33,150 and every 3,315 steps
after that. Extraction defaults to the final Stage 2 SWA checkpoint and
uses whole utterances.

Use `--stop-stage 1` to train only Stage 1 or `--stage 2` to start at
fine-tuning. Use `--s1-checkpoint` to select a specific initialization
checkpoint. Pass `--nnet-stage 1` to both extraction and scoring to evaluate
Stage 1. Training checkpoints live under `exp/xvectorp_nnets`. The
embedding and score directories are named for the XVectorP experiment.

Compare cosine EER and minDCF on VoxCeleb1-O/E/H with the v1.3
`fwseresnet34` preset. The reference uses four augmented variants in
Stage 1. XVectorP uses its native bias-free projection followed by batch
normalization and ramps the Stage 1 margin to `0.2` over 75,000 optimizer
steps. A modest metric difference is expected for this sanity check.
