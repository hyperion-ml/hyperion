# AGENTS.md

This directory contains dataset preparation classes. Their job is to convert dataset-specific metadata and media layouts into the Hyperion metadata format used by `HyperDataset`, `InfoTable` subclasses, CLIs, recipes, and training/evaluation code.

Use this file together with the repository-level `AGENTS.md`. The most relevant docs are:

- `docs/hyper_dataset.rst`
- `docs/info_tables.rst`
- `docs/data_prep.rst`

Keep general preparation contracts here. Keep dataset-specific layouts, attack/model mappings, exceptions, and paper references in `docs/data_prep.rst` and the corresponding dataset module. Student scripts and previously prepared tables are useful evidence, but must be checked against the actual release and its documentation.

## Purpose

Each data prep class should:

1. Parse one external speech dataset layout.
2. Build Hyperion metadata tables such as `RecordingSet`, `SegmentSet`, `ClassInfo`, `EnrollmentMap`, `TrialKey`, `TrialNdx`, or `ProbeKey`.
3. Save a `HyperDataset` bundle under `output_dir`.
4. Register itself as a `hyperion-prepare-data` subcommand through `DataPrep.registry`.

The typical final call is:

```python
dataset = HyperDataset(
    segments=segments,
    recordings=recordings,
    classes=classes,
    enrollments=enrollments,
    trials=trials,
    probes=probes,
    sparse_trials=False,
)
dataset.save(self.output_dir)
```

## Hyperion Metadata Directory Format

A prepared dataset directory is a saved `HyperDataset` bundle. It normally contains a `dataset.yaml` file plus one file per manifest table.

Typical layout:

```text
data/my_dataset/
  dataset.yaml
  segments.csv
  recordings.csv
  speaker.csv
  gender.csv
  language.csv
  enrollment.csv
  trials.csv
  probes.csv
```

Typical `dataset.yaml`:

```yaml
segments: segments.csv
recordings: recordings.csv
classes:
  speaker: speaker.csv
  gender: gender.csv
  language: language.csv
enrollments:
  enrollment: enrollment.csv
trials:
  trials: trials.csv
probes:
  probes: probes.csv
```

Only `segments` is conceptually required by `HyperDataset`. In data prep classes for speech corpora, `recordings` is almost always produced too. `classes`, `enrollments`, `trials`, and `probes` are optional and task-dependent.

## Core Table Semantics

`InfoTable` subclasses are backed by pandas `DataFrame`s with an `id` column used as the index. Segment and recording IDs must be unique. Enrollment maps may repeat model IDs to map one model to several segments; trial containers represent model/segment pairs and follow their own schemas.

### `SegmentSet`

`SegmentSet` is the anchor table. Every row is one utterance, clip, or speech segment.

Required column:

- `id`: unique segment ID. Write it as the first column in `segments.csv`.

Common columns:

- `recording`: id of the source recording when a segment is a slice of a longer recording.
- `start`: segment start time in seconds within `recording`.
- `duration`: segment duration in seconds.
- `speaker`: compatible real speaker identity; see the speaker semantics below.
- `gender`: gender class id.
- `genre`: released recording genre, when available.
- `language`: language class id, preferably ISO 639-3 alpha-3 such as `eng`.
- `language_est`: automatically estimated spoken language, preferably ISO 639-3 alpha-3. Document whether the estimate applies to the utterance, video, or speaker.
- `transcript`: original transcript text when available.
- `corpusid`: broad corpus/source identifier.
- `dataset`: dataset prep identifier, usually `self.dataset_name()`.
- `source_type`: modality/source code such as `cts`, `afv`, or `intv`.
- `original_bandwidth`: original audio bandwidth in Hz; required for audio modalities, with unknown values empty.

Two valid patterns are common:

- Standalone clip: `segments.id` also identifies the audio file; no `recording` or `start` is needed.
- Slice of a longer recording: `segments.recording` points to `recordings.id`, and `start`/`duration` identify the time span.

When parsing free-text metadata, remove any source line terminator captured as part of a field. Keep meaningful punctuation and let the CSV writer quote it.

### `RecordingSet`

`RecordingSet` describes physical audio storage.

Required columns:

- `id`: unique recording id.
- `storage_path`: file path or pipe command accepted by Hyperion audio readers.

Common columns:

- `duration`: recording duration in seconds.
- `sample_freq`: detected sampling frequency.
- `target_sample_freq`: optional desired resampling target.

If each segment is stored as one audio file, `recordings.id` usually matches `segments.id`. If segments are slices, `segments.recording` points to `recordings.id`.

When offering concatenated audio, group clips using the release's source boundaries, such as speaker and video or speaker, genre, and session. Preserve the source order, sorting numeric clip indices numerically when they encode that order. For relative concat-list paths in `storage_path` pipes, document the working directory used for both preparation and playback and verify playback from it. See `_cnceleb.py` and `voxblink2.py`.

Use `RecordingSet(...).sort()` and compute durations with either `recs.get_durations(self.num_threads)` or `self.get_recording_duration(recs)`, depending on the local pattern.

Inspect native audio headers for duration and sampling frequency when reliable metadata is unavailable or copied source metadata may describe different audio. Prefer concurrent inspection for large corpora. Exclude documented corrupt/empty files before inspection, and log the exclusions. Missing-file behavior must follow the dataset's documented policy; do not silently drop unexpected failures. Errors should identify the affected file and recording ID.

For audio segments, prefer a documented source/channel/codec bandwidth over the stored file's Nyquist frequency: upsampling telephone audio does not restore lost bandwidth. Use native `sample_freq / 2` as the nominal bandwidth when no narrower source bandwidth is established. `target_sample_freq` must not change `original_bandwidth`. Do not add an audio bandwidth column to image-only or other non-audio modalities.

### `ClassInfo`

`ClassInfo` stores class vocabularies. A `ClassInfo` table row is a class label, not a segment.

The class table name should match the segment column it describes:

- `segments["speaker"]` -> `classes["speaker"]` saved as `speaker.csv`.
- `segments["gender"]` -> `classes["gender"]` saved as `gender.csv`.
- `segments["genre"]` -> `classes["genre"]` saved as `genre.csv` when the corpus supplies genre labels.
- `segments["language"]` -> `classes["language"]` saved as `language.csv`.
- `segments["language_est"]` -> `classes["language_est"]` saved as `language_est.csv` when a class vocabulary is useful.

Required column:

- `id`: class id used in the corresponding `SegmentSet` column.

Common columns:

- `class_idx`: contiguous integer index when needed by training code.
- `weights`: class weights.
- dataset-specific metadata such as speaker gender, nationality, book title, or accent.

Create `ClassInfo` only for labels that are useful downstream. Do not create class tables for every incidental provenance column.

Class labels must be valid, nonempty IDs consistent with the segment column. Omit missing labels and do not create an empty class table for an entirely unknown field. Fixed protocol vocabularies are appropriate when intentional and documented. Entirely empty optional segment columns can generally be removed before saving; merging tables restores missing columns as needed. Preserve columns explicitly required by the output contract, including both component-use flags described below, even when all their values are unknown.

### `EnrollmentMap`

`EnrollmentMap` maps speaker verification model ids to enrollment segment ids.

On disk, the common NIST-compatible column names are:

- `modelid`
- `segmentid`

In memory, `EnrollmentMap` normalizes `modelid` to its `id` column.

Use `EnrollmentMap(df)` when constructing enrollment metadata in memory. Some older prep scripts save enrollment CSV paths directly and pass them to `HyperDataset`; both patterns exist.

### `TrialKey` and `TrialNdx`

Use `TrialKey` when target/non-target labels are known. Use `TrialNdx` when only the trial pairs are known, as in eval/progress sets without labels.

For CSV-style trial files, common columns are:

- `modelid`
- `segmentid`
- `targettype`, with values such as `target` and `nontarget` when labels are available.

For spoofing or one-vs-many tasks, some prep scripts create `TrialKey` directly and save it.

Preserve exactly the official listed pairs and labels: unlisted pairs are not automatically nontargets. Validate enrollment membership and trial references after final ID conversion, including `use_kaldi_ids`. When enrollment audio is in a separate output bundle, document which bundle supplies it and ensure its model IDs match the trial keys. Keep official verification protocols separate from additional spoof-detection keys or keys based on reinterpreted labels.

Use `--subset` for release splits and `--partition` for enrollment and test bundles within a split. For a single evaluation condition, prefer `enrollment` and `test` as CLI values. When the release has several named conditions, use values that identify the condition as well as the side. In partitioned output, write the enrollment map with enrollment audio and the trial keys with test audio.

### `ProbeKey`

For open-set identification with an implicit gallery-by-probe score matrix, save the gallery as an `EnrollmentMap` under `enrollments` and the probe ground truth as a `ProbeKey` under `probes`. The probe CSV has `modelid,segmentid` columns, with one row per probe segment. A known probe's `modelid` identifies its model in the paired gallery. Leave `modelid` empty for unknown probes.

Give paired gallery and probe manifests distinct filenames. Validate their segment references, model membership, and any released completeness constraints before saving. Preserve the released protocol assignments when applying optional speaker alias mappings to training labels.

### Other Table Families

The `HyperDataset` format also supports:

- `FeatureSet`: per-segment feature storage.
- `VADSet`: per-segment VAD storage.
- `DiarizationSet`: per-segment diarization metadata.
- `ImageSet` and `VideoSet`: media manifests for multimodal datasets.

Most classes in this directory focus on audio metadata and do not create those tables unless the source dataset requires them.

## DataPrep Class Pattern

New prep classes should derive from `DataPrep`.

Required methods:

- `dataset_name() -> str`: returns the subcommand name used by `hyperion-prepare-data`.
- `add_class_args(parser: ArgumentParser) -> None`: adds common and dataset-specific CLI arguments.
- `_prepare(self) -> None`: implements the conversion and saves the dataset.

Inherit `prepare()` from `DataPrep`. It removes a stale `output_dir/.done` marker, calls `_prepare()`, and creates the marker only after success. Do not override it or manage the marker independently in new dataset classes. Calling `prepare()` reruns preparation; recipe-level `.done` checks may skip that call.

Constructor pattern:

```python
class MyCorpusDataPrep(DataPrep):
    def __init__(
        self,
        corpus_dir: PathLike,
        subset: str,
        output_dir: PathLike,
        use_kaldi_ids: bool = False,
        target_sample_freq: Optional[int] = None,
        num_threads: int = 10,
    ) -> None:
        super().__init__(
            corpus_dir,
            output_dir,
            use_kaldi_ids,
            target_sample_freq,
            num_threads,
        )
        self.subset = subset

    def _prepare(self) -> None:
        # Parse this corpus, build its tables, and save a HyperDataset here.
        ...
```

Argument pattern:

```python
@staticmethod
def add_class_args(parser: ArgumentParser) -> None:
    DataPrep.add_class_args(parser)
    parser.add_argument("--subset", required=True, choices=[...])
```

Registration requirements:

- `DataPrep.__init_subclass__` registers subclasses by `dataset_name()`.
- The module must be imported from `hyperion/data_prep/__init__.py`; otherwise `hyperion-prepare-data` will not see the class.
- The CLI subcommand is the returned dataset name, for example `dataset_name() == "voxceleb1"` gives `hyperion-prepare-data voxceleb1 ...`.

## Implementation Workflow

A typical `_prepare()` implementation should follow this order:

1. Resolve corpus paths and subset-specific directories.
2. Load source metadata with pandas or source-specific parsers.
3. Discover audio files using `Path.glob`, `Path.rglob`, or `glob.iglob` fallback for symlink-heavy corpora.
4. Apply documented exclusions and validate audio membership against the metadata.
5. Build stable recording/segment ids.
6. Build a `RecordingSet` with `id` and `storage_path`.
7. Sort recordings and compute `duration`/`sample_freq`.
8. Add `target_sample_freq` when requested.
9. Build a `SegmentSet` with `id`, normalized labels, provenance, duration, and audio bandwidth.
10. Build relevant `ClassInfo` tables from segment labels and metadata.
11. Build `EnrollmentMap`, `TrialKey`, `TrialNdx`, or `ProbeKey` for evaluation subsets.
12. Construct `HyperDataset` and call `dataset.save(self.output_dir)`.
13. Log useful counts such as number of segments, recordings, speakers, trials, and excluded files. Return normally so inherited `prepare()` can mark completion.

For corpora with millions of recordings, prefer bounded batches and incremental writing of large manifests. Pass the completed manifest paths to `HyperDataset` so registration can keep the tables on disk. See `voxblink2.py` for an example.

## ID Conventions

IDs must be stable, unique, and reproducible from source metadata.

Use prefixes when needed to avoid collisions across corpora:

- LibriSpeech uses ids such as `librispeech-...`.
- Libri-derived speaker IDs use compatible identities such as `libri-123`.
- VCTK speaker IDs use `vctk-p225`, preserving the `p`.
- Use existing VoxCeleb speaker conventions when identities are verified to match that corpus.

Qualify dataset-specific attack, codec, codec-configuration, and generation-condition IDs to prevent collisions when merging corpora. For example, identical raw attack codes from different challenges do not establish identical attacks. Reuse an originating dataset's qualified ID across releases only when the attack/configuration definitions are verified to be compatible. Keep segment IDs stable across overlapping subset/condition selections; a different trial list must not rename the same recording.

When `use_kaldi_ids` is enabled, segment ids often include the speaker id prefix:

```python
rec_ids = [f"{speaker}-{recording_id}" for recording_id, speaker in zip(rec_ids, speakers)]
```

Keep enrollment, trial, and probe references aligned with the final segment IDs. Preserve leading zeros in released IDs, including numeric-looking model and session IDs when loading CSVs. A confirmed speaker alias can change the `speaker` label and class table while recording and segment IDs continue to identify the original audio.

## Language, Gender, and Common Label Conventions

Use consistent normalized labels:

- Languages should usually be ISO 639-3 alpha-3 codes such as `eng`. Use `DataPrep._language_to_alpha3(...)` when converting language names. Put model-inferred labels in `language_est` and document how estimates are aggregated and how ties or missing predictions are handled.
- Gender labels are usually lowercase `m` and `f` when the source supports binary labels.
- Spoof labels commonly use `bonafide` and `spoof`.
- Store unknown/inapplicable categorical values as missing values, not literal strings such as `"None"`, `"N/A"`, or `"unknown"` that would become classifier classes. Preserve a released raw label separately when needed for provenance.

For ARTS-style age buckets, use `DataPrep._age_to_arts_age_group(...)`.

### Speaker and target identity semantics

- `speaker` refers to a real identity compatible with other preparations of the same source corpus. For original speech, use the real speaker. For VC, use the known input/source speaker; leave it empty when the source identity is unknown.
- For TTS, leave `speaker` empty. A compatible intended output identity belongs in `tts_vc_target_speaker`. For VC, that column identifies the compatible output/target speaker, separately from the source.
- Do not copy an opaque challenge speaker ID into either shared identity column. Retain challenge-specific columns such as `asvspoof_speaker`; populate shared columns only through verified mappings. Likewise, preserve dataset-specific names when mapping them to a compatible identity.
- Do not invent target IDs for artificial or randomly assigned pseudo-speakers when the release does not identify them. For mixed pipelines with unknown per-recording branches, leave ambiguous shared speaker fields empty and preserve known source identity separately.
- A source speaker's gender does not necessarily describe a synthesized/converted output voice. Preserve source gender separately, for example as `source_gender`, when output gender cannot be established.

### Spoofing and deepfake detection semantics

- `spoof_det` follows the Hyperion interpretation, using `bonafide` and `spoof`. Confirmed pure vocoder or neural-codec reconstruction without TTS or VC is `bonafide`; identity-changing synthesis/conversion remains `spoof`. Do not infer pure reconstruction merely from the presence of a vocoder or codec.
- Preserve released detection labels in `original_spoof_det` when they exist, normalized to the same label vocabulary. Do not invent dataset-authored spoof labels for corpora that do not supply them. Retain other useful released labels in a clearly named provenance column.
- When generation details cannot establish whether a released spoof is pure reconstruction, retain the released detection label provisionally and document that uncertainty. Unknown is not evidence for relabeling it as bonafide.
- `spoof_method` identifies the established method, such as `TTS`, `VC`, `TTS_VC`, `replay`, or `TTA`. Replay must be labeled `replay`. `TTS_VC` denotes a combined TTS/VC pipeline, not an unknown choice between alternative methods. Leave unknown methods empty.
- `acoustic_system` identifies the normalized architecture/model family (or an established provider label when architecture is undisclosed). `deepfake_model` identifies a specific released model/checkpoint when established. `spoof_system` identifies the dataset-qualified attack/generation condition. Do not substitute these columns for one another.
- `vocoder` and `neural_codec_type` identify established component models/families. Unknown or inapplicable values are empty; human/bona-fide speech is not a vocoder class. Keep signal-processing codecs such as MP3 in `codec`, distinct from `neural_codec_type`.
- Reuse existing normalized labels before introducing new ones. Preserve raw distinctions separately when useful. Cite metadata, papers, or official implementations for inferred mappings, and distinguish confirmed facts from documented assumptions. Per-recording/attack evidence takes precedence over a generic architecture default.

### Vocoder and neural-codec usage

All spoofing/deepfake preparations must produce `vocoder_used` and `neural_codec_used` in `SegmentSet`. Use `Y` for established use, `N` for established absence, and missing values for unknown. Both columns remain present even when entirely unknown; class tables contain only known labels.

- Scope these flags to each recording's generation and subsequent processing, including integrated vocoders and later codec processing. Do not assign solely by `acoustic_system` when recordings can follow different paths.
- A known component name establishes corresponding use. `vocoder_resynth=Y` implies `vocoder_used=Y`; `neural_codec_resynth=Y` implies `neural_codec_used=Y`.
- Negative resynthesis flags do not imply absence: a TTS/VC pipeline can use a component without being pure reconstruction. A bonafide label alone also does not imply absence. Verified unprocessed original recordings have `N/N`.
- Both use flags can be `Y`. Conversely, codec presence alone does not establish an additional vocoder: GAN losses or semantic/ASR vector quantization alone do not prove a separate vocoder or neural audio codec.
- Use `spoof_components.add_component_usage(...)` for normalization, evidence precedence, conflict checks, and usage class tables. Pass source-specific original masks and justified recording/attack defaults; do not blanket-fill unknowns with `N`. Contradictions must identify affected recordings rather than being silently overwritten.

## Style and Quality Rules

- Keep source-specific parsing in private helpers such as `_get_metadata`, `_get_transcripts`, or `_get_spks_metadata`.
- Keep `_prepare()` readable by using helpers for metadata parsing, enrollment creation, and trial creation.
- Prefer `Path` operations over string path concatenation.
- Prefer `logging` over `print`.
- Use `assert` or explicit exceptions for required source files and empty audio matches.
- Sort output tables before saving when stable ordering matters.
- Do not download remote resources unless that pattern already exists for the dataset family or is explicitly needed.
- Preserve original source metadata columns when they are useful downstream, but keep the core Hyperion columns clear and consistently named.
- Preserve source utterance names/IDs when needed to match originating corpora. Avoid duplicating storage paths in `segments.csv` when `recordings.csv` already provides them.
- Do not mutate unrelated files outside `output_dir`.

## Adding a New Data Prep Script

Checklist:

1. Create `hyperion/data_prep/<dataset_name>.py`.
2. Define `<DatasetName>DataPrep(DataPrep)`.
3. Implement `dataset_name()`, `add_class_args(...)`, and `_prepare()`; inherit `prepare()`.
4. Import the new class in `hyperion/data_prep/__init__.py`.
5. Run `hyperion-prepare-data <dataset-name> --help` or `python -m hyperion.bin.prepare_data <dataset-name> --help` after installation/import setup.
6. Add and run targeted synthetic preparation tests, including saving and reloading with `HyperDataset.load(output_dir, lazy=False)`. Follow the repository's Python environment and formatting instructions.
7. Document public selections, metadata semantics, evidence sources, and any overlap between alternative conditions in `docs/data_prep.rst`.

### Validation scope

Test the saved outputs, not only private row parsers. Cover applicable subset/system selections, stable IDs across overlapping selections, unique IDs within unions, recording/segment alignment, class vocabularies, and enrollment, trial, and probe references. Where applicable, verify that speaker merges preserve audio IDs, exclusions remove all associated rows, and unknown probes reload with a missing model ID. For spoofing datasets, also check source/target speaker semantics, missing component names, component-use/resynthesis implications, and preservation of source detection labels. Include meaningful missing/corrupt-input and protocol-consistency cases, and verify that failed preparation does not leave a success marker.

Use small fixtures and honor `num_threads` for audio inspection. Read-only checks of actual release metadata can verify layouts and published counts without preparing the corpus. Full corpus preparation, extraction, or corpus-wide audio inspection is a separate action: do not run it implicitly as a test of an implementation. Honor any user instruction to leave that execution to them.

Useful validation snippet:

```python
from hyperion.utils import HyperDataset

ds = HyperDataset.load("data/my_dataset", lazy=False)
print(ds.describe()["msg"])
```

## Common Failure Modes

- The new class is not imported in `hyperion/data_prep/__init__.py`, so no CLI subcommand appears.
- Segment ids do not match recording ids or the `recording` column.
- Trial, enrollment, or probe `segmentid` values use raw corpus IDs instead of final Hyperion segment IDs.
- A `ClassInfo` table contains labels that do not match the corresponding segment column.
- Durations are missing for corpora where downstream samplers expect `segments.duration`.
- Source metadata contains duplicate ids and the prep script does not resolve them deterministically.
- Eval sets without labels are saved as `TrialKey` instead of `TrialNdx`.

When in doubt, compare against a nearby prep class for the same family:

- Directory of independent audio files: `audio_dir.py`.
- Speaker recognition with enrollment/trials: `voxceleb1.py`, `sitw.py`, `sre16.py`.
- Open-set identification with a gallery and probe key: `voxblink1.py`.
- ASVspoof/spoofing tasks: `asvspoof2024.py`.
- Read-speech corpora with transcripts/books/chapters: `librispeech.py`, `libritts.py`, `libriheavy.py`.
