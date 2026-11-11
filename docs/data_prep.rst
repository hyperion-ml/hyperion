Data Preparation API
====================

``hyperion.data_prep`` converts supported corpora into Hyperion recording,
segment, class, and dataset-manifest tables. Each corpus preparer is registered
under a dataset name and exposed through ``hyperion-prepare-data``.

Base extension point
--------------------

.. autoclass:: hyperion.data_prep.data_prep.DataPrep
   :no-index:
   :members: prepare, dataset_name, add_class_args, get_recording_duration

All preparers share ``corpus_dir`` and ``output_dir`` inputs and can optionally
set a target sample frequency. Corpus-specific subclasses add only the inputs
needed to locate that corpus's audio and annotations.

Call ``prepare()`` to run preparation. It removes any previous
``output_dir/.done`` marker, calls the corpus-specific implementation, and writes
the marker only after successful completion. Exceptions leave the marker absent.
The marker covers the complete invocation, including all outputs when a preparer
writes multiple dataset directories beneath ``output_dir``.

``prepare()`` always runs when called. Recipes can skip completed outputs by
checking for ``.done`` first. Remove the marker to force recipe preparation again;
it does not detect changes to input data or preparation options and does not act
as a lock against concurrent preparation of the same output directory.

Use a registered preparer
-------------------------

Discover names and their version-specific requirements from the CLI:

.. code-block:: bash

   hyperion-prepare-data --help
   hyperion-prepare-data voxceleb1 --help

The output should be inspected as CSV manifests before training: recording and
segment ids, storage paths, speaker labels, durations, and sample rates must
align. See :doc:`how-to/prepare-data-and-vad` for the operational workflow.

Common Voice dialect mappings
------------------------------

The Common Voice preparer loads a packaged language mapping from
``hyperion/data_prep/mozilla_common_voice/dialect_map_<language>.csv`` when that
file is available. The CSV uses ``accents``, ``dialect``, and
``dialect_detail`` columns. Explicit rows are matched case-insensitively after
whitespace normalization. A row with an empty dialect suppresses inference from
that accent description; the locale default below is still used when available.
Labels absent from the file continue through standard dialect inference. The
resulting segment table includes both ``dialect`` and ``dialect_detail``.

Directory-specific language and locale-dialect overrides are stored in
``hyperion/data_prep/mozilla_common_voice/language_map.csv``. Directories not
listed there use ``language_to_alpha3`` inference. A mapped locale dialect is
used as the fallback when the speaker's accent label has no explicit mapping or
does not identify a more specific dialect. This supports locale defaults such
as ``cmn-chn`` for Common Voice ``zh-CN`` while keeping the output language
code (``cmn``) separate from its locale dialect.

Shared dialect codes
--------------------

Dialect codes use ``<language_alpha3>-<region_alpha3>``. For example,
``eng-usa`` identifies English associated with the United States. A more
specific variety appends a detail slug, as in ``eng-usa-new-york``. The
language and region components use ISO 639-3 and ISO 3166-1 alpha-3 codes,
respectively; detail slugs are canonical names rather than ISO codes.

The shared detail-name table is
``hyperion/utils/dialect_mappings/dialect_detail_mapping.csv``. It maps each
detail slug to its display name. Add a slug there before using it in a new
mapping table. Common Voice's per-locale accent mappings belong in
``hyperion/data_prep/mozilla_common_voice/dialect_map_<language>.csv``; the
shared detail table should contain reusable names, not locale-specific accent
descriptions.

The ``hyperion.utils.langcodes`` helpers convert between codes and names.
``dialect_to_alpha3(language, dialect, dialect_detail=None)`` creates a code
from names. ``alpha3_to_dialect(code)`` decodes a two-part code to the language
and region names, and ``alpha3_to_dialect_detail(code)`` decodes a detailed
code to the language, region, and detail names. For example,
``eng-usa-new-york`` decodes to ``("english", "united states", "new york")``.

ADD 2022 and ADD 2023
--------------------

The ``add2022`` and ``add2023`` preparers read the released label protocols
and reference audio from the extracted corpus directories. ADD 2022 supports
``train``, ``dev``, ``eval_t1``, ``eval_t3r1``, and ``eval_t3r2``. ADD 2023
supports Track 1.2 ``train``, ``dev``, ``eval_t1r1``, and ``eval_t1r2``.
Both also support ``eval_arena``, ``eval``, and ``all`` selections. ``eval``
contains every local evaluation condition; ``eval_arena`` selects the
conditions reported by Speech DF Arena. The conditions remain identified in
the segment table and receive separate trial keys.

For ADD 2022, ``eval_arena`` selects Track 1 and Track 3.2 round 2. Round 1
remains available as ``eval_t3r1`` even though Arena does not report it as a
separate condition. Track 3 round 1 and round 2 reuse filenames, so generated
IDs include the condition. ADD 2023 selects both Track 1.2 evaluation rounds
for ``eval_arena``. Evaluation rounds may contain overlapping source material.
ADD 2023 Track 1.2 also reuses ADD 2022 training and development material;
those releases should not be treated as independent training data.

The released binary label is preserved as ``original_spoof_det``. ``spoof_det``
uses the Hyperion interpretation that confirmed pure vocoder reconstruction
without TTS or voice conversion is bonafide. When a released fake entry's
generation process is unresolved, its released spoof label is retained
provisionally, and ``vocoder_resynth`` remains empty. A vocoder name alone does
not establish whether speech was resynthesized from original features or
generated from TTS-predicted features. ADD 2023 evaluation ``log.txt`` mappings
are retained in ``source_utterance`` and can identify some waveform models,
but do not necessarily identify the acoustic model or generation process.

Both outputs use Mandarin language code ``cmn``, measure sample rate and
duration from audio, and set ``original_bandwidth`` to half the native sample
rate. The ``target_sample_freq`` option does not change that value. The classes
do not infer speaker identities from utterance IDs.

For example, prepare ADD 2022 Track 3 round 1 or its Arena conditions with:

.. code-block:: bash

   hyperion-prepare-data add2022 --corpus-dir /export/fs05/corpora7/ADD_2022 \
     --subset eval_t3r1 --output-dir data/add2022_t3r1
   hyperion-prepare-data add2022 --corpus-dir /export/fs05/corpora7/ADD_2022 \
     --subset eval_arena --output-dir data/add2022_arena

Prepare ADD 2023 Track 1.2 round 1 or both Arena rounds with:

.. code-block:: bash

   hyperion-prepare-data add2023 --corpus-dir /export/fs05/corpora7/ADD_2023 \
     --subset eval_t1r1 --output-dir data/add2023_t1r1
   hyperion-prepare-data add2023 --corpus-dir /export/fs05/corpora7/ADD_2023 \
     --subset eval_arena --output-dir data/add2023_arena

SpoofCeleb
----------

The SpoofCeleb preparer reads ``metadata/{train,development,evaluation}.csv``
and audio from ``flac/<subset>/<attack>/<speaker>/``. Select the Hyperion
subset names ``train``, ``dev``, or ``eval``. Standard preparation keeps one
segment per SpoofCeleb clip. For example:

.. code-block:: bash

   hyperion-prepare-data spoofceleb --corpus-dir /data/spoofceleb \
     --subset train --output-dir data/spoofceleb_train
   hyperion-prepare-data spoofceleb --corpus-dir /data/spoofceleb \
     --subset train --cat-videos --output-dir data/spoofceleb_train_cat
   hyperion-prepare-data spoofceleb --corpus-dir /data/spoofceleb \
     --subset dev --output-dir data/spoofceleb_dev
   hyperion-prepare-data spoofceleb --corpus-dir /data/spoofceleb \
     --subset eval --output-dir data/spoofceleb_eval

Concatenation is available only for training. It groups clips by speaker,
YouTube video, and attack system, so a video's bona fide audio is never joined
to spoofed audio. Its output is a distinct representation and should be stored
in a separate directory. ``segment_membership.csv`` maps each concatenated
segment to its source clip, source filename, original VoxCeleb1 utterance, and
position in the concatenation.

Segment and recording IDs start with ``spoofceleb-``. The ``speaker`` and
``video_id`` fields retain their original VoxCeleb values. In standard mode,
``voxceleb_segment_id`` stores the VoxCeleb1 utterance key (speaker, video, and
utterance number); the full source path is available from ``recordings.csv``.
Segments include ``original_bandwidth=8000``, ``spoof_method=TTS`` for spoofed
clips, and ``acoustic_system`` and ``vocoder`` values from the corresponding
columns in the SpoofCeleb attack table. ``spoofceleb-a00`` is bona fide and has
no acoustic system, vocoder, or spoof method;
attack rows with ``N/A`` in the table retain that value. Spoof system IDs are
prefixed with ``spoofceleb-`` to avoid collisions with attack IDs from other
corpora. The broad ``corpusid`` is
``voxceleb`` and ``dataset`` is ``spoofceleb``. Enabling ``--use-kaldi-ids``
places the speaker ID before the attack ID in generated recording/segment IDs.
In concatenated mode an output segment represents multiple VoxCeleb utterances,
so use ``segment_membership.csv`` for that mapping.

Development and evaluation each produce one HyperDataset bundle containing
both official protocol lists: ``trials_sdd`` and ``trials_sasv``. The SASV
enrollment map is named ``enrollment_sasv``. SASV keys retain the three labels
``target``, ``nontarget``, and ``spoof``. Load these potentially large trial
tables with sparse handling enabled, for example:

.. code-block:: python

   from hyperion.utils import HyperDataset

   dataset = HyperDataset.load("data/spoofceleb_eval", lazy=False, sparse_trials=True)

MLAAD
-----

The ``mlaad`` preparer reads the pipe-delimited ``meta.csv`` files under
``fake/<language>/<system>/`` and references the matching WAV files in place.
Transcript quotation marks are treated as literal text while parsing. The
released inventory does not define train/dev/eval partitions, so the default
``--subset all`` marks all rows ``unsplit``. An optional custom split groups
all rows sharing the M-AILABS ``original_file`` source utterance; it is not an
official MLAAD protocol and does not guarantee speaker-disjoint partitions.

TTS is labeled ``spoof_det=spoof`` with ``spoof_method=TTS`` and
``spoof_access=LA``. Griffin-Lim reconstruction is labeled
``spoof_det=bonafide`` and identified by ``component=griffin_lim``,
``vocoder=griffin_lim``, and ``vocoder_resynth=Y``. The source release's label
is retained in ``dataset_spoof_det``. M-AILABS originals are prepared by a
separate class; ``source_utterance_id`` links MLAAD output to the source path.
Generated speaker identity is left unknown unless released reference metadata
establishes it. Griffin-Lim speaker IDs are derived from the M-AILABS source
speaker path.

For example, prepare the full unsplit corpus with:

.. code-block:: bash

   hyperion-prepare-data mlaad --corpus-dir /data/MLAAD \
     --output-dir data/mlaad

To create the documented custom source-utterance partitions, select the split
strategy and one subset, for example:

.. code-block:: bash

   hyperion-prepare-data mlaad --corpus-dir /data/MLAAD \
     --split-strategy source_utterance --subset train \
     --output-dir data/mlaad_train

M-AILABS
--------

The ``mailabs`` preparer reads each book's headerless, pipe-delimited
``metadata.csv`` and its corresponding ``wavs/<filename>.wav`` files. It
supports both the usual ``<locale>/by_book/<gender>/<speaker>/<book>/`` layout
and the French ``<locale>/<gender>/<speaker>/<book>/`` layout. The original
and released normalized transcripts are retained as ``transcript`` and
``transcript_normalized``. Missing WAVs listed in the metadata are logged and
skipped before audio inspection.

The default ``--subset all`` prepares all available recordings because the
release defines no official train/dev/eval protocol. Language filters accept
ISO 639-3 codes (for example, ``eng`` selects both English locales). Speaker
filters accept canonical IDs such as ``mailabs-en_us-f-judy_bieber``. Mixed
reader books remain included with empty speaker and gender labels. Kaldi IDs
require every selected recording to have a known speaker.

Language and dialect are normalized labels. Directory locales map to codes
such as ``eng``/``eng-gbr`` and ``eng``/``eng-usa``. The two documented
Spanish speaker exceptions use ``spa-mex`` for ``karen_savage`` and
``spa-arg`` for ``victor_villarraza``, even though both are stored under
``es_ES``. The original directory designation is preserved in
``source_utterance_id``, so no separate ``locale`` column is written. The
Ukrainian release directory ``uk_UK`` is mapped to ``ukr``/``ukr-ukr``.
Directory-derived dialect labels should not be interpreted as independently
verified accents for every narrator.

Segment and recording IDs use the ``mailabs-`` prefix. Each segment preserves
its source-relative WAV path in ``source_utterance_id``, which matches the
source paths used by MLAAD and supports linking original recordings with their
derivatives. Original audio is labeled ``spoof_det=bonafide`` with
``vocoder_resynth=N`` and ``neural_codec_resynth=N``. Sample rate and duration
are measured from the recordings; ``original_bandwidth`` is half the measured
sample rate, normally 8000 Hz. A requested ``target_sample_freq`` does not
change this original bandwidth.

An optional custom split can assign source utterances deterministically using
``--split-strategy source_utterance`` and ``--subset train|dev|eval``. It uses
the same SHA-256 rule, seed, and fractions as MLAAD so a source and its MLAAD
derivatives receive the same assignment. This is a convenience split, not an
official protocol and not a speaker-disjoint partition. ``subset=all`` with
the custom strategy retains all selected recordings and records their
assignments in the segment table.

Prepare all available recordings with:

.. code-block:: bash

   hyperion-prepare-data mailabs --corpus-dir /export/fs05/corpora7/M-AILABS \
     --output-dir data/mailabs

Prepare a custom training partition with:

.. code-block:: bash

   hyperion-prepare-data mailabs --corpus-dir /export/fs05/corpora7/M-AILABS \
     --split-strategy source_utterance --subset train \
     --output-dir data/mailabs_train

CodecFake (Wu et al.)
---------------------

The ``codec_fake_wu`` preparer supports ``--subset all|train|dev|eval``. The
default ``all`` preserves every item in the extracted metadata. Train/dev/eval
use the speaker-disjoint partitions from the paper: ``p226`` and ``p229`` for dev,
``p227`` and ``p228`` for eval, and all remaining speakers for train. The
extracted Hugging Face metadata labels every row ``train``, so the preparer
selects these partitions by speaker ID rather than by that metadata column.
The preparer treats neural codec reconstruction as bona fide speech for spoof
detection: every segment has ``spoof_det=bonafide``. The source label is kept
in ``original_label``; ``neural_codec_resynth`` is ``N`` for original audio and
``Y`` for codec reconstructions. ``neural_codec_type`` stores the normalized
codec family for reconstructions, is null for original recordings, and uses
``unknown_codec`` when a reconstruction is established but its codec family
cannot be identified. The existing ``codec`` column retains the source's full
configuration name. This dataset therefore does not provide TTS attacks under
this labeling policy and the preparer does not create trial keys. Existing
extraction metadata and audio are reused unchanged; updated labels are applied
in memory while creating the prepared HyperDataset.
The current extracted corpus has 109 unique speaker IDs, although the paper
reports 107; all speakers other than the four held-out speakers are assigned
to train. Use a separate output directory for each prepared subset, for example:

.. code-block:: bash

   hyperion-prepare-data codec_fake_wu --corpus-dir /data/CodecFake_extract \
     --subset dev --output-dir data/codec_fake_wu_dev

Fake-or-Real
------------

The ``fake_or_real`` preparer reads the supplied/local FoR copy from its
``for-original`` layout. The ``training``, ``validation``, and ``testing``
directories map to Hyperion's ``train``, ``dev``, and ``eval`` subsets. You can
prepare one subset or all three in a single bundle:

.. code-block:: bash

   hyperion-prepare-data fake_or_real --corpus-dir /export/fs05/corpora7/fake-or-real/for-original \
     --subset train --output-dir data/fake_or_real_train
   hyperion-prepare-data fake_or_real --corpus-dir /export/fs05/corpora7/fake-or-real/for-original \
     --subset all --target-sample-freq 16000 --output-dir data/fake_or_real

The expected input folders are ``training/{fake,real}``,
``validation/{fake,real}``, and ``testing/{fake,real}``. Labels come only from
the class directory. WAV and MP3 files are included; unrelated files are
ignored. Source audio is referenced in place and retains its native format,
sample rate, and channel count. The recording table's ``sample_freq`` records
the native rate. An optional ``target_sample_freq`` specifies downstream
resampling and does not change the native metadata. ``original_bandwidth`` is
computed per recording as half its native sample rate, following the agreed
nominal Nyquist bandwidth convention; it is not a measured spectral cutoff.

The segment metadata records ``spoof_det=spoof`` and ``spoof_method=TTS`` for
``fake`` files, and ``spoof_det=bonafide`` for ``real`` files. The corpus is
English (``language=eng``), and the known spoof access type is ``LA``. The local
copy has no per-recording speaker, gender, source dataset, synthesis system,
acoustic model, or vocoder annotations, so those are left unknown. Its supplied
splits contain 69,316 files; the paper describes a larger, source-organized
original release of 195,541 recordings, and this local repackaging should not
be interpreted as reproducing that release's original protocols.

Development and evaluation bundles include one generated detection trial per
segment in ``trials_dev`` or ``trials_eval``. ``bonafide`` is the target model;
real recordings are targets and fake recordings are non-targets. These keys
are generated from the available directory labels and are not official
externally supplied trial protocols. Preparing ``all`` keeps separate dev and
eval trial sets, while training-only preparation has no trials.

DFADD
-----

The ``dfadd`` preparer reads the extracted model directories
``DATASET_GradTTS``, ``DATASET_MatchaTTS``, ``DATASET_NaturalSpeech2``,
``DATASET_PflowTTS``, and ``DATASET_StyleTTS2``, plus the shared
``DATASET_VCTK_BONAFIDE`` directory. It uses each model's ``train.txt``,
``valid.txt``, and ``test.txt`` protocols. The normalized ``train``, ``dev``,
and ``eval`` subsets map to those source partitions; ``all`` prepares them in
one bundle. Select one or more synthesis systems with ``--tts-models`` from
``GradTTS``, ``MatchaTTS``, ``NaturalSpeech2``, ``PflowTTS``, and
``StyleTTS2``:

.. code-block:: bash

   hyperion-prepare-data dfadd --corpus-dir /data/DFADD \
     --subset train --tts-models GradTTS MatchaTTS \
     --output-dir data/dfadd_train
   hyperion-prepare-data dfadd --corpus-dir /data/DFADD \
     --subset all --output-dir data/dfadd

The protocol determines membership and labels. Missing referenced files are
logged and skipped before duration inspection. Bona-fide files repeated in
multiple model protocols are included once, with stable corpus-prefixed IDs.
Speaker IDs follow the current VCTK mapping (for example, ``p225`` becomes
``vctk-225``); generated speech and its presumed VCTK speaker retain that
speaker label, without an additional original-speaker field. ``original_segment``
stores the source filename stem, while ``vctk_segment`` is populated only for
bona-fide recordings because synthesized utterance numbers do not identify
their source VCTK recordings.

Segments include English language, dataset/corpus ID ``dfadd``, native-rate
derived ``original_bandwidth``, and attack metadata. Generated recordings are
labeled ``spoof_det=spoof``, ``spoof_method=TTS``, and ``spoof_access=LA``.
The five synthesis systems have distinct ``spoof_system`` and
``acoustic_system`` values. GradTTS and PFlowTTS use the documented HiFi-GAN
vocoder; the other vocoders are ``unknown``. Bona-fide rows use
``spoof_det=bonafide`` and ``spoof_system=dfadd-bonafide``; attack-only
attributes are empty.

Dev and eval bundles contain an overall detection key and a key for each
selected synthesis model (``trials_spoof_det_dev`` and
``trials_spoof_det_dev_GradTTS``, for example). Each key uses ``bonafide`` as
the target model, with bona-fide recordings as targets and spoof recordings as
nontargets. Model-specific keys combine that model's available attacks with
all available bona-fide recordings from the partition. Training has no trial
keys.

CodecFake Xie
-------------

The ``codec_fake_xie`` preparer reads an extracted Xie et al. CodecFake corpus
from the supplied ``corpus_dir``. It does not infer or require a release version
from the directory name. The preparer reads the three-field files under
``label/`` and expects the corresponding audio to have been extracted. It supports the flat
layout (``train/``, ``dev/``, ``C1/`` … ``A3_fake/``) and the documented nested
``test/`` evaluation layout. It does not extract archives or modify source
audio.

Use ``--subset train``, ``dev``, ``eval``, ``eval_resynth``, ``eval_tts``,
``a3``, or ``all``. ``all`` creates one bundle with train, dev, and the merged
speech evaluation set. A3 is environmental text-to-audio generation and is
kept outside all speech selections. Its release archives omit 49,274 genuine
AudioCaps recordings listed in the protocol. The standalone ``a3`` selection
therefore reports the omission unless an external genuine-audio directory is
provided with ``--a3-bonafide-dir`` or the explicit ``--a3-fake-only`` option
is used. Fake-only A3 output has no complete binary detection key.

The labels follow the user-defined task distinction: original speech and
neural-codec reconstructions have ``spoof_det=bonafide``; reconstructions are
marked ``neural_codec_resynth=Y`` and their codec is recorded in
``neural_codec_type``. Original recordings have ``neural_codec_resynth=N``
and an empty codec type. The A1/A2 TTS recordings are ``spoof`` and have
``neural_codec_resynth=N``; their method/access labels are ``TTS``/``LA``.
The ``acoustic_system`` column records VALL-E, VALL-E X, or AudioGen for A1,
A2, and A3. EnCodec is recorded for these systems where established; otherwise
unknown codec identity is represented by ``unknown_codec``. Train and dev
contain original and reconstructed speech but no actual TTS attacks, so under
this labeling policy they do not provide both classes for training a speech
spoof detector.

The ``eval`` selection merges genuine evaluation speech, C1–C7 codec
reconstructions, and A1/A2 TTS. ``eval_resynth`` contains genuine speech and
C1–C7 for reconstruction detection. ``eval_tts`` contains the same genuine
evaluation pool and A1/A2 TTS for spoof detection. The bundles use distinct
``trials_spoof_det_*`` and ``trials_neural_codec_resynth_*`` keys; C-condition
keys evaluate original versus reconstructed speech, while A-condition keys
evaluate original versus TTS. Repeated genuine recordings are deduplicated
only when their file contents match, and their membership is retained in the
condition-specific trial keys. These labels and keys do not reproduce the
Speech DF Arena policy.

Recording metadata measures the stored native sample rate and duration.
``original_bandwidth`` is the nominal half-rate convention, not a measured
spectral cutoff; different copies may store the same utterances at different
native rates. An optional ``--target-sample-freq`` records a downstream rate without
changing native metadata. VCTK and AISHELL-3 source identities are retained
where their filenames establish them; generated TTS speakers and A3 language
remain unknown. The Wu et al. CodecFake dataset is prepared with
``codec_fake_wu``.

CodecFake+ (ResponsibleGenAI)
----------------------------

The ``codec_fake_plus`` preparer reads the extracted ``CoRS/`` and ``CoSG/``
directories and their whitespace-delimited ``*_labels.txt`` protocols. It
supports ``--subset train|dev|eval|all`` and one or more ``--components`` from
``cors``, ``maskgct_vctk``, and ``cosg``. The default selects all components;
CoSG is evaluation-only. The source layout is flat and the preparer references
audio in place. It does not unpack archives or alter audio.

The published VCTK speaker partition is used for CoRS and MaskGCT-VCTK:
``p226``/``p229`` form dev, ``p227``/``p228`` form eval, and all other speakers,
including ``s5``, form train. CoSG clips are all assigned to eval. CoRS label
filenames with the two known X-Codec spelling errors are resolved to the
corrected extracted names in memory.

Original speech and codec-only reconstructions are bona fide for spoof
detection. Reconstructions have ``neural_codec_resynth=Y`` and retain their
codec family/configuration. The unlisted ``encodec_mel`` group is included as
EnCodec reconstruction with bona-fide spoof label; its detailed architecture
and taxonomy remain unknown. MaskGCT-VCTK files are included as TTS spoof,
alongside the corresponding available VCTK bona-fide comparison recordings.
MaskGCT filenames preserve the intended speaker, but their matching utterance
number is not treated as a verified source-text or reference-audio mapping.
CoSG generated/edited clips remain spoof; source labels are preserved in
``original_label`` while the normalized task label follows this policy. CoSG
genuine clips retain every released clip ID, including byte-identical files.
Where a CoSG model's exact task is not established for a clip, its spoof method
is ``unknown``.

The preparer records the native sample rate and duration for each file and sets
``original_bandwidth`` to half the native sample rate. ``--target-sample-freq``
records an optional downstream rate without changing source metadata. Speaker
and VCTK utterance identities are retained where filenames establish them;
CoSG speakers remain unknown. Stable IDs use the ``codec_fake_plus`` prefix.
Dev/eval bundles include spoof-detection keys and codec-reconstruction keys
where the selected data contains both relevant classes. Model-specific CoSG
keys use that model's own genuine and generated protocol entries.

Example commands:

.. code-block:: bash

   hyperion-prepare-data codec_fake_plus --corpus-dir /export/fs07/corpora9/CodecFake-Plus \
     --subset all --output-dir data/codec_fake_plus
   hyperion-prepare-data codec_fake_plus --corpus-dir /export/fs07/corpora9/CodecFake-Plus \
     --subset eval --components cosg --output-dir data/codec_fake_plus_cosg_eval

SONAR
-----

The ``sonar`` preparer reads the recognized system folders directly from the
SONAR corpus root (``AudioGen/``, ``FlashSpeech/``, ``NaturalSpeech3/``,
``OpenAI/``, ``PromptTTS2/``, ``VALLE/``, ``VoiceBox/``, ``xTTS/``, and
``real_samples/``). It references the WAV files in place and ignores files such
as ``README.md`` and ``seedtts.csv``. The CSV refers to a separate Seed-TTS
download; no Seed-TTS recordings are present in the local corpus. The inspected
copy is also missing ``xTTS/1963_44.wav``. Missing components or individual
files do not create placeholder rows, and the class does not require a fixed
file count.

SONAR provides evaluation data. The default ``--subset eval`` includes every
available recognized recording, including AudioGen's environmental sounds.
``--subset eval_speech`` selects the same evaluation recordings except AudioGen.
These selections overlap; they are not separate random partitions. Both keep
``subset=eval`` in their segment metadata, and shared recordings keep identical
IDs and labels. Each invocation writes one HyperDataset bundle, so use separate
output directories:

.. code-block:: bash

   hyperion-prepare-data sonar --corpus-dir /export/fs05/corpora7/SONAR \
     --subset eval --output-dir data/sonar_eval
   hyperion-prepare-data sonar --corpus-dir /export/fs05/corpora7/SONAR \
     --subset eval_speech --output-dir data/sonar_eval_speech

AudioGen is labeled ``spoof_det=spoof`` to follow the published Speech DF Arena
selection. Its ``source_type=synth_enviromental_sound`` and ``spoof_method=TTA``
identify its non-speech task. ``source_type`` is ``read_speech`` for the
LibriTTS bona-fide recordings and ``tts`` for generated speech, including
systems with mixed TTS/VC examples; the more specific task remains in
``spoof_method`` when known.
Speech generators are labeled as spoof; methods
for FlashSpeech, NaturalSpeech3, and VoiceBox remain ``unknown`` when the
individual filename does not identify TTS versus voice conversion. VoiceBox's
numbered filenames do not identify each recording's language, so those language
values are empty. Speaker IDs are populated only for recognized LibriTTS,
LibriSpeech, VCTK, and named OpenAI voice patterns. The corpus does not provide
a reliable per-recording mapping for every system.

Durations and native sample rates are read from each audio file. The segment
``original_bandwidth`` is half the native sample rate (for example, 8000,
11025, or 12000 Hz); ``--target-sample-freq`` does not change that value.
``neural_codec_resynth=N`` is used for the currently identified originals and
generated examples; no pure codec-only reconstruction examples are identified
in the local SONAR inventory. Unknown vocoders are labeled ``unknown`` for
generated speech unless a filename identifies Vocos. No neural codec identity
is inferred from the acoustic-system name.

The Arena selection is an evaluation protocol. The student's earlier 80/20
random split by system is a separate custom split and is not reproduced by this
preparer.

In-The-Wild
-----------

The ``in_the_wild`` preparer reads a flat corpus directory containing WAV files
and ``meta.csv`` with the columns ``file``, ``speaker``, and ``label``. It
supports the official evaluation set only. ``bona-fide`` (and the equivalent
``bonafide`` spelling) maps to ``spoof_det=bonafide``; ``spoof`` maps to
``spoof_det=spoof``. The original label string is retained in
``original_label``. Files missing from disk are warned about and skipped before
audio inspection; WAVs absent from the metadata are warned about and ignored.
Malformed labels, duplicate metadata entries, unsafe paths, and unreadable
referenced audio are errors.

Segment and speaker IDs use the ``in_the_wild`` prefix. The source speaker name
is preserved in the ``speaker`` class table, and genuine and spoofed clips with
the same source speaker share an ID. The available copy contains 54 speakers;
the paper reports 58, so the preparer derives its speaker list from the local
metadata rather than forcing the paper's count. It does not infer per-file
source type or additional speaker metadata: ``source_type`` and
``neural_codec_type`` remain empty, and there is no ``content_type`` column.
Genuine samples have an empty ``spoof_system``; spoof samples use
``in_the_wild-unknown`` because the release does not identify their generator.
The class creates one ``trials_spoof_det_eval`` key with ``bonafide`` as the
target model. Native sample rate and duration are measured per file, and
``original_bandwidth`` is half the native sample rate.

.. code-block:: bash

   hyperion-prepare-data in_the_wild \
     --corpus-dir /export/fs05/corpora7/in_the_wild \
     --subset eval --output-dir data/in_the_wild_eval

LibriSeVoc
----------

The ``librisevoc`` preparer reads the seven condition directories ``gt``,
``wavenet``, ``wavernn``, ``wavegrad``, ``diffwave``, ``melgan``, and
``parallel_wave_gan``. Original filenames have the form
``<speaker>_<chapter>_<utterance>_<segment>.wav``; reconstructed files add
``_gen`` before ``.wav``. The four-part ID is shared across an original and
each of its reconstructions. Speaker IDs use the ``libri-`` prefix and preserve
the LibriTTS speaker number.

The dataset is derived from LibriTTS. The official ``train.txt``, ``dev.txt``,
and ``test.txt`` lists assign source utterances to partitions; the preparer
maps ``test`` to Hyperion's ``eval``. It groups every available condition for
an utterance into that source utterance's split. These partitions are
utterance-disjoint, not speaker-disjoint. ``--subset all`` writes all three
partition labels into one bundle and creates separate dev and eval
reconstruction keys. ``--subset train``, ``dev``, and ``eval`` select one
released partition. Lists are expected in the corpus root; ``--protocol-dir``
can point to another directory containing all three files. The lists copied
from the authors' repository are distributed with the local corpus.

LibriSeVoc contains original LibriTTS read speech and self-vocoded
reconstructions. Following the Hyperion reconstruction-label policy, all
recordings have ``spoof_det=bonafide``. ``dataset_spoof_det`` retains the
release distinction (``bonafide`` for ``gt`` and ``spoof`` for generated
conditions), while ``vocoder_resynth`` is ``N`` for originals and ``Y`` for
reconstructions. These files are vocoder reconstructions rather than TTS or
voice conversion, so ``source_type=read_speech`` throughout, spoof attack
fields are empty, and ``neural_codec_resynth=N``. The vocoder is recorded in
``vocoder``; its paper system IDs are:

.. list-table:: LibriSeVoc vocoder metadata
   :header-rows: 1

   * - Folder
     - Vocoder
     - Paper system ID
   * - ``wavenet``
     - WaveNet
     - A01
   * - ``wavernn``
     - WaveRNN
     - A02
   * - ``wavegrad``
     - WaveGrad
     - D01
   * - ``diffwave``
     - DiffWave
     - D02
   * - ``melgan``
     - MelGAN
     - G01
   * - ``parallel_wave_gan``
     - Parallel WaveGAN
     - G02

The preparer creates ``trials_vocoder_resynth_dev`` and
``trials_vocoder_resynth_eval`` when both originals and reconstructions are
available, plus per-vocoder versions of those keys. Originals are targets for
model ``non_resynth`` and reconstructions are nontargets. It does not create a
spoof-detection key because the normalized task labels contain only
``bonafide``.

Duration and native sample rate are inspected independently for every file;
``original_bandwidth`` is half that file's native sample rate. Missing expected
files are reported by split and condition, then skipped before audio inspection.
Malformed filenames, protocol inconsistencies, recordings absent from all
released split lists, and unreadable selected audio are errors.

.. code-block:: bash

   hyperion-prepare-data librisevoc \
     --corpus-dir /export/fs05/corpora7/LibriSeVoc \
     --subset all --output-dir data/librisevoc_all

   hyperion-prepare-data librisevoc \
     --corpus-dir /export/fs05/corpora7/LibriSeVoc \
     --protocol-dir /path/to/librisevoc_protocols \
     --subset eval --output-dir data/librisevoc_eval

Add a new preparer
------------------

A new preparer subclasses ``DataPrep``, implements a unique ``dataset_name``,
and implements its corpus-specific preparation flow in ``_prepare()``. Inherit
the public ``prepare()`` method so completion markers are handled consistently.
Subclass registration is automatic. Keep corpus parsing in that module and write
standard CSV manifests
instead of embedding corpus-specific behavior in training commands.

See also
--------

* :doc:`info_tables`
* :doc:`how-to/prepare-data-and-vad`
* :doc:`documentation-policy`
