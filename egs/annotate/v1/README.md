# Database annotation recipe

This recipe uses one `annotate_<database>.sh` script per database. Its first
three stages prepare Mozilla Common Voice, merge prepared subsets by split, and
calculate speech-quality metrics. Later stages can run VoxProfile and VoxLect.

Run from `egs/annotate/v1` with the Hyperion environment activated. `path.sh`
uses this worktree's `.venv` when present and loads `tools/path.sh` when available.
Set your cluster's partition/account policy in `conf/submit_slurm.yaml` first;
the supplied configuration uses the cluster's default partition.

```bash
./annotate_mozilla_common_voice.sh
```

`datapath.sh` defines and exports `common_voice_root`, pointing to Common Voice
26.0 on the grid at
`/export/fs07/corpora9/mozilla-data-collective/cv-corpus-26.0-2026-06-12`.
The annotation script sources it and uses it as the default corpus root;
`--corpus-dir` can override this location.

By default, the script discovers every locale directory or directory link
under the corpus root and processes `train`, `dev`, and `test`. Each selected
locale must contain the corresponding TSV files and a `clips/` directory.
Stage 1 submits one CPU job per language and subset using
`hyperion-submit slurm`. All submitters run in the background concurrently. The
recipe waits for every job to finish and exits with an error if any job fails,
reporting the affected language/subset and log path.

Stage 2 makes three separate merges by default: all nonempty training datasets
into `data/mozilla_common_voice/cv_train`, all nonempty dev datasets into
`data/mozilla_common_voice/cv_dev`, and all nonempty test datasets into
`data/mozilla_common_voice/cv_test`. A locale/subset is included only when its
prepared directory has both `dataset.yaml` and a nonempty `segments.csv`; this
excludes subsets whose source TSV contained only a header. If a split has no
nonempty datasets, its merge is skipped. Each merge is submitted to Slurm as a
separate one-CPU job, with default memory requests of 48 GiB for train and 16
GiB for dev and test. The prepared train CSVs total about 3.33 GiB, while
dev/test total about 0.30 GiB each; completed dev/test merges peaked at about
1.2 GiB RSS. The 48 GiB train request provides headroom and fits the standard
GPU nodes. Requests can be overridden with
`--merge-mem-train`, `--merge-mem-dev`, and `--merge-mem-test`. Per-locale
datasets go to
`data/mozilla_common_voice/cv_<locale>_<subset>`, with separate logs under
`exp/mozilla_common_voice/log`. Stage 1 requests 10 CPU threads per Slurm job
and uses 10 threads for data preparation; merge jobs request one CPU thread.
Each successful merged split receives a `.done` marker; stage 2 skips splits
that already have a marker and valid dataset manifests. Remove the marker to
rebuild a merged split.

Stage 3 evaluates each language and split separately, using inputs such as
`data/mozilla_common_voice/cv_en_train`. It submits up to 400 shard jobs for
training and up to 60 for dev/test through `hyperion-submit`, capped at the
number of recordings in each dataset. Each metric job requests one GPU. It calculates UTMOSv2 and
DNSMOS and disables Whisper because
Whisper does not cover all Common Voice languages. The per-shard segment
metrics are combined and joined to a copy of each input dataset under
`data/mozilla_common_voice_speech_quality/cv_<locale>_<split>`. Per-shard and
aggregate global metrics, logs, and intermediate tables are stored under
`exp/mozilla_common_voice_speech_quality/<locale>_<split>/`. A successful
output dataset gets a `.done` marker. Dataset copy and metric-column join also
run through `hyperion-submit`, with default memory requests of 48 GiB for train
and 16 GiB for dev/test. The submit configuration requests GPUs with Slurm's
`--gpus` option; add site-specific partition or account settings there if
needed. Histograms for UTMOSv2 and DNSMOS metrics are saved in each output
dataset's `hists/` directory. Use `--languages` to select locales, including when
annotating a newly prepared language; training datasets are split into up to 400
shards by default, while dev/test use up to 60. Use `--speech-quality-parts-train`
or `--speech-quality-parts` to change those limits. When the selected shard
count changes, stale shard and aggregate metric tables are cleared before jobs
are submitted. `--speech-quality-mem` and `--speech-quality-post-mem-*` adjust
job settings.
Stage 3 skips empty or missing per-language inputs.

## Other dataset preparation scripts

The following scripts add the initial preparation stages for VoxCeleb,
LibriSpeech, LibriLight, and LibriHeavy. They follow the same submission
configuration in `conf/submit_slurm.yaml`; each accepts `--cmd "hyperion-submit
local"` for local debugging. Preparation defaults to 10 CPU threads and 16G
per job. LibriLight and LibriHeavy merge jobs default to 48G. Use `--stage` and
`--stop-stage` to select preparation and merge stages. Dataset outputs and logs
are stored in separate roots per corpus, and each script accepts `--data-dir`
and `--log-dir` overrides.

`datapath.sh` defines these corpus roots: VoxCeleb1 at
`/export/corpora5/VoxCeleb1_v2`, VoxCeleb2 at
`/export/corpora5/VoxCeleb2`, LibriSpeech at
`/export/corpora5/LibriSpeech`, LibriLight at
`/export/corpora7/LibriLight`, and LibriHeavy at
`/export/fs05/corpora7/libriheavy`. Each can be overridden using the script's
corpus-directory option.

`annotate_voxceleb.sh` prepares standard VoxCeleb1 test data at
`data/voxceleb/voxceleb1_test`, including the complete standard trials, with no
XS filtering. The VoxCeleb metadata, language estimates, and standard trial
lists must already be present under their corpus roots; the script checks them
before submitting jobs. It also prepares VoxCeleb2's `dev` source subset (the training
set) both without concatenation at `voxceleb2_train` and with video
concatenation at `voxceleb2cat_train`, plus the non-concatenated VoxCeleb2 test
subset at `voxceleb2_test`. Separate `--voxceleb1-corpus-dir` and
`--voxceleb2-corpus-dir` options override the source roots.

`annotate_librispeech.sh` prepares all seven standard splits separately under
`data/librispeech/librispeech-<split>`: `train-clean-100`, `train-clean-360`,
`train-other-500`, `dev-clean`, `dev-other`, `test-clean`, and `test-other`.
The package preparer accepts the old `train-other` name for compatibility and
maps it to the standard `train-other-500` directory and metadata label.
`--subsets` accepts a space-separated selection. LibriSpeech does not merge
these outputs.

`annotate_librilight.sh` prepares `small_processed`, `medium_processed`, and
`large_processed` into `data/librilight/librilight-{small,medium,large}` and
merges those three datasets into `data/librilight/librilight_53k`. It does not
create a 5k merge.

`annotate_libriheavy.sh` prepares the `small`, `medium`, and `large` subsets
into `data/libriheavy/libriheavy-{small,medium,large}` and merges them into
`data/libriheavy/libriheavy_50k`. Its manifests come from the LibriHeavy root;
audio is read from the original LibriLight `small`, `medium`, and `large`
directories (not the `_processed` directories). It does not create a 5k merge
or prepare LibriHeavy dev/test; those evaluation sets are outside this initial
scope.

`annotate_cnceleb.sh` prepares CN-Celeb1 dev with and without session
concatenation, CN-Celeb1 eval enrollment and test, and all CN-Celeb2 training
data with and without session concatenation. The five outputs are stored under
`data/cnceleb` as `cnceleb1_dev`, `cnceleb1_dev_cat`,
`cnceleb1_eval_enrollment`, `cnceleb1_eval_test`, `cnceleb2_train`, and
`cnceleb2_train_cat`. `datapath.sh` defines separate CN-Celeb1 and CN-Celeb2
roots; `--cnceleb1-corpus-dir` and `--cnceleb2-corpus-dir` override them.

Successful preparation requires a completion marker and the dataset manifest
files. Completed outputs are skipped, incomplete outputs are retried, and a
failed preparation prevents the corresponding merge. Merges require all three
complete input datasets and receive a `.done` marker only after validation.
To run a merge alone, use `--stage 2 --stop-stage 2`; to debug without Slurm,
use `--cmd "hyperion-submit local"`. For example:

```bash
./annotate_voxceleb.sh --voxceleb2-corpus-dir /data/vox2
./annotate_librispeech.sh --subsets "dev-clean test-clean"
./annotate_librilight.sh --stage 2 --stop-stage 2
./annotate_libriheavy.sh --cmd "hyperion-submit local"
```

Successful preparation writes `.done` in each language/subset output directory.
An empty source TSV creates no dataset but is still marked `.done`, so it is not
submitted again on subsequent runs. The recipe skips completed outputs. Remove
the marker to prepare an output again, including after changing source data or
options.

English accent labels are mapped from the packaged toolkit file
`hyperion/data_prep/mozilla_common_voice/dialect_map_en.csv`; the Common Voice
preparer loads it automatically for English. The recipe does not need to pass a
mapping path. The prepared segment table contains both `dialect` and
`dialect_detail`. Labels absent from the packaged map use the standard dialect
inference; rows present with empty mapping fields intentionally remain unmapped.
Failed preparation leaves no completion marker.

Options follow the other recipes' `--name value` convention; use `--help` for
details. For example:

```bash
./annotate_mozilla_common_voice.sh \
  --corpus-dir /path/to/commonvoice \
  --languages "en es" --subsets "train dev test" --num-threads 8 --mem 32G
```

`--stage` and `--stop-stage` select the stages to run. To run locally for debugging,
pass `--cmd "hyperion-submit local"`.
