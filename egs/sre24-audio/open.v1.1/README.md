# SRE24 Audio V1.1 Open

Speaker verification for the NIST SRE24 Audio open condition. The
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
     - SRE18 CMN2
     - SRE19 CTS
     - Voxceleb 1+2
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

Set the SRE18, SRE19, and VoxCeleb paths in `datapath.sh` as well.
For language ID, obtain `model_ep0012.pth` from stage-1 training in
[the LRE22 Open recipe](../../lre22/open.v1.8k/README.md). Pass the checkpoint
to `run_006_eval_lid.sh --lid-model` or place it at
`exp/lid_nnets/fbank64_stmn_fwseres2net50s8_v1.0.s1/model_ep0012.pth`.

The open track shares helper code and fold metric configurations with
`fixed.v1.1`. It prepares its own data and VAD and trains its own speaker
models. SRE21-setup configurations with empty training-config fields expect
independently supplied checkpoints at the paths under `global_conf/`.

Each track can start with empty `data/` and `exp/` directories. CLSP split
storage uses a track-specific V1.1 path.

## Job submission

`cmd.sh` selects `hyperion-submit slurm` on the configured CLSP and
`grid.cluster` hosts and `hyperion-submit local` elsewhere. Set
`SRE24_SUBMIT_BACKEND` to choose the backend explicitly. CPU jobs and GPU
evaluation use `conf/submit_clsp.yaml` at CLSP. GPU training uses `conf/submit_clsp_a100.yaml` with 10 CPU threads
and 10 GB per CPU.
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
`global_conf/config_fbank80_stmn_idrnd_resnet100.v3.2.sh`. Use the
same `--config-file` when selecting another model across preparation,
training, extraction, and scoring. Within a script, `--stage` resumes at the
requested stage and continues with later stages.

```bash
./run_001_prepare_data.sh
./run_002_compute_evad.sh --nj 40

# Resume fine-tuning after the stage-1 checkpoint is available.
SRE24_SUBMIT_BACKEND=slurm ./run_005_train_xvector.sh --stage 2 --ngpu 4

# Extract embeddings locally on CPU after training.
SRE24_SUBMIT_BACKEND=local ./run_007_extract_xvectors.sh --use-gpu false
```

Back-end evaluation starts with PLDA by default. Use
`./run_008_eval_be_v1.sh --stage 1` to include cosine and official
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

   - `run_006_eval_lid.sh`
      - Evaluates language ID using the LRE22 Open FWSE-Res2Net checkpoint on:
        - SRE24 Eval

   - `run_007_extract_xvectors.sh`
      - Computes x-vectors for all datasets

   - `run_008_eval_be_v1.sh`
      - Train/Evals back-end: Centering + PCA + LNorm + PLDA, Centering adapted to source and language, global PLDA adapted to SRE-Vox-CHN

   - `run_009_extract_xvectors_diarization.sh`
      - Compute x-vectors for SRE24 Dev/Eval test with diarization

   - `run_010_eval_be_v1_diarization.sh`
      - Evals back-end on SRE24 Dev/Eval using the diarized x-vectors

   - `run_011_fusion_example_v1.sh`
      - Fusion example
      - You need the scores of all systems for this to work

## Baseline results

These tables report the original recipe results.
