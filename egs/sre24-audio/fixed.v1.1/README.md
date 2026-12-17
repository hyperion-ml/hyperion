# SRE24 Audio V1.1 Fixed

Speaker verification for the NIST SRE24 Audio fixed condition. The
pipeline trains x-vector models and scores audio and audio-visual trials using
the audio channel. It runs at 16 kHz, with upsampling for telephone audio.

## Citing

   This recipe is based on these works
```
@inproceedings{Villalba2022,
author = {Jes\'us Villalba and Bengt J Borgstrom and Saurabh Kataria and Magdalena Rybicka and Carlos D Castillo and Jaejin Cho and L. Paola García-Perera and Pedro A. Torres-Carrasquillo and Najim Dehak},
city = {ISCA},
doi = {10.21437/Odyssey.2022-30},
issue = {July},
journal = {The Speaker and Language Recognition Workshop (Odyssey 2022)},
month = {6},
pages = {213-220},
publisher = {ISCA},
title = {Advances in Cross-Lingual and Cross-Source Audio-Visual Speaker Recognition: The JHU-MIT System for NIST SRE21},
url = {https://www.isca-speech.org/archive/odyssey_2022/villalba22b_odyssey.html},
year = {2022},
}

@inproceedings{Villalba2020,
address = {Tokyo, Japan},
author = {Villalba, Jes{\'{u}}s and Garcia-Romero, Daniel and Chen, Nanxin and Sell, Gregory and Borgstrom, Jonas and McCree, Alan and {Garcia Perera}, Leibny Paola and Kataria, Saurabh and Nidadavolu, Phani Sankar and Torres-Carrasquiilo, Pedro and Dehak, Najim},
booktitle = {Odyssey 2020 The Speaker and Language Recognition Workshop},
doi = {10.21437/Odyssey.2020-39},
month = {nov},
pages = {273--280},
title = {{Advances in Speaker Recognition for Telephone and Audio-Visual Data: the JHU-MIT Submission for NIST SRE19}},
url = {http://www.isca-speech.org/archive/Odyssey{\_}2020/abstracts/88.html},
year = {2020}
}
@article{Villalba2019a,
author = {Villalba, Jes{\'{u}}s and Chen, Nanxin and Snyder, David and Garcia-Romero, Daniel and McCree, Alan and Sell, Gregory and Borgstrom, Jonas and Garc{\'{i}}a-Perera, Leibny Paola and Richardson, Fred and Dehak, R{\'{e}}da and Torres-Carrasquillo, Pedro A. and Dehak, Najim},
doi = {10.1016/j.csl.2019.101026},
issn = {08852308},
journal = {Computer Speech {\&} Language},
month = {mar},
pages = {101026},
title = {{State-of-the-art speaker recognition with neural network embeddings in NIST SRE18 and Speakers in the Wild evaluations}},
volume = {60},
year = {2020}
}
```

## Training Data
   - x-Vector networks and PLDA are trained on
     - SRE CTS Superset
     - SRE16 Eval
     - SRE21 Eval
     with augmentations:
     - MUSAN noise
     - RIR reverberation
     - Telephone Codecs

## Adaptation Data
   - PLDA is adapted on SRE24 Dev
     - Using 2 fold cross-validation to Evaluate on SRE24 Dev
     - Full SRE24 Dev to Evaluate on SRE24 Eval

## Test data

   We evaluate:
     - SRE24 Dev 2 Fold cross-val
     - SRE24 Dev Full adapted on itself (cheating)
     - SRE24 Eval

## Setup

Run commands from this recipe directory. Configure the Hyperion environment
in `../../../tools/path.sh` and the corpus paths in `datapath.sh`. The
submission host and compute nodes need access to the same checkout,
environment, corpora, and output paths. Stage 003 uses MUSAN and prepares
OpenSLR RIRS_NOISES. Official scoring in back-end stage 1 requires the NIST
scorer and validator in `./sre24_scorer` or `SRE24_SCORER_DIR`.

`run_006_train_lid.sh` trains the fixed-track language-ID model from
the tables created by `run_004_prepare_xvec_train_data.sh`.
`run_007_eval_lid.sh` uses that checkpoint.

Each track can start with empty `data/` and `exp/` directories. CLSP split
storage uses a track-specific V1.1 path.

## Job submission

`cmd.sh` selects `hyperion-submit slurm` on the configured CLSP and
`grid.cluster` hosts and `hyperion-submit local` elsewhere. Set
`SRE24_SUBMIT_BACKEND` to choose the backend explicitly. CPU jobs and GPU
evaluation use `conf/submit_clsp.yaml` at CLSP. GPU training uses the same CLSP profile with 20 GB per CPU.
On `grid.cluster`, both job types use the V100 profile in
`conf/submit_coe_v100.yaml`.

Set `SRE24_SUBMIT_CFG` to select a site's YAML profile and
`SRE24_SUBMIT_TRAIN_CFG` to override the GPU training profile independently.
Use `SRE24_SUBMIT_MEM_OPTION=--mem` with a custom Slurm profile that requests
memory per node. See the [job submission guide](../../../docs/how-to/submit-jobs.rst)
for YAML fields and array options.

Both backends wait for submitted jobs to finish. Local arrays run sequentially.
For local GPU jobs, set `CUDA_VISIBLE_DEVICES` to the devices to use.
Slurm sets it for GPU allocations. Multi-GPU training uses `torchrun` through
`hyperion-submit`.

## Usage

Run the numbered scripts in order. The default model is configured in
`global_conf/config_fbank80_stmn_idrnd_resnet100.v3.1.sh`. Use the
same `--config-file` when selecting another model across preparation,
training, extraction, and scoring. Within a script, `--stage` resumes at the
requested stage and continues with later stages.

```bash
./run_001_prepare_data.sh
./run_002_compute_evad.sh --nj 40

# Resume fine-tuning after the stage-1 checkpoint is available.
SRE24_SUBMIT_BACKEND=slurm ./run_005_train_xvector.sh --stage 2 --ngpu 4

# Extract embeddings locally on CPU after training.
SRE24_SUBMIT_BACKEND=local ./run_008_extract_xvectors.sh --use-gpu false
```

Back-end evaluation starts with PLDA by default. Use
`./run_009_eval_be_v1.sh --stage 1` to include cosine and official
scoring. Run ordinary back-end evaluation before diarization extraction so
its PLDA and calibration artifacts are available. The fusion example needs
scores for every system it lists.

Each submitted job reports its log path. Array logs substitute a task index
for `JOB`. Slurm fallback logs are in the adjacent `q/` directory.
Check `exp/xvector_nnets/` for checkpoints, `exp/scores/` for verification
scores and metrics, `exp/lid_scores/` for language-ID scores, and
`exp/fusion/` for fused scores.

## Recipe Steps

   - `run_001_prepare_data.sh`
     - Data preparation script to generate Hyperion style data directories for
       - SRE Superset
       - SRE16 Eval
       - SRE21 Dev/Eval
       - SRE24 Dev/Eval

   - `run_002_compute_evad.sh`
      - Computes Energy VAD for all datasets

   - `run_003_prepare_noises_rirs.sh`
      - Prepares MUSAN noises, music to be used by SpeechAugment class.
      - Creates Babble noise from MUSAN speech to be used by SpeechAugment class.
      - Prepares RIRs by compacting then into HDF5 files, to be used by SpeechAugment class.

   - `run_004_prepare_xvec_train_data.sh`
      - Transforms all the audios that we are going to use to train the x-vector into a common format, e.g., .flac.
      - Removes silence from the audios
      - Filters short utterances and speakers with too few utterances.
      - Creates training and validation lists for x-vector training

   - `run_005_train_xvector.sh`
      - Trains the x-vector network on 4sec chunks
      - Fine-tune x-vector network on 10-15 secs utts

   - `run_006_train_lid.sh`
      - Train LID network

   - `run_007_eval_lid.sh`
      - Evaluates LID on:
        - SRE24 Eval

   - `run_008_extract_xvectors.sh`
      - Computes x-vectors for all datasets

   - `run_009_eval_be_v1.sh`
      - Train/Evals back-end: Centering + PCA + LNorm + PLDA, Centering adapted to source and language, global PLDA adapted to SRE-Vox-CHN

   - `run_010_extract_xvectors_diarization.sh`
      - Compute x-vectors for SRE24 Dev/Eval test with diarization

   - `run_011_eval_be_v1_diarization.sh`
      - Evals back-end on SRE24 Dev/Eval using the diarized x-vectors

   - `run_012_fusion_example_v1.sh`
      - Fusion example
      - You need the scores of all systems for this to work

## Baseline results

These tables report the original recipe results.

| Model | SRE24 Dev Folds | | | SRE24 Dev Full (Cheat) | | | SRE24 Eval | | |
| ----  | :-----: | :-----: | :-----: | :-----: | :-----: | :-----: | :-----: | :-----: | :-----: |
| | EER(%) | Min Cp | Act Cp | EER(%) | Min Cp | Max Cp | EER(%) | Min Cp | Max Cp |
| fbank80_stmn_ecapatdnn2048x4_sre21setup.v1.s2 | 7.46 | 0.512 | 0.524 | 4.73 | 0.434 | 0.671 | 6.51 | 0.552 | 0.553 |
| fbank80_stmn_res2net50w26s8_sre21setup_retrained.v1.s2 | 5.73 | 0.428 | 0.442 | 3.01 | 0.357 | 0.629 | 5.04 | 0.445 | 0.446 |
| fbank80_stmn_res2net50w26s8_sre21setup.v1.s2 | 5.42 | 0.442 | 0.452 | 3.00 | 0.348 | 0.626 | 5.10 | 0.452 | 0.453 |
| fbank80_stmn_fwseres2net50w26s8.v3.2.s2 | 6.46 | 0.471 | 0.485 | 2.86 | 0.352 | 0.624 | 5.22 | 0.485 | 0.487 |
| fbank80_stmn_idrnd_resnet100.v3.2.s2 | 6.17 | 0.425 | 0.442 | 2.53 | 0.310 | 0.601 | 4.88 | 0.444 | 0.446 |
| wav2vec2xlsr300m_ecapatdnn1024x3_v2.0.s3 | 5.03 | 0.327 | 0.333 | 2.59 | 0.264 | 0.416 | 4.31 | 0.374 | 0.395 |
| v1_pfus0.01_l21e-3 | 4.17 | 0.260 | 0.265 | 1.50 | 0.187 | 0.418 | 3.38 | 0.308 | 0.331 |
