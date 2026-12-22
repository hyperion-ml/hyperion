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

VoxBlink1
---------

``voxblink1`` reads ``resource/data/utt_clean.txt`` by default and
``resource/data/utt_full.txt`` with ``--subset full``. The clean list is
contained in the full list and is the VoxBlink training data used in the
`VoxBlink paper <https://arxiv.org/abs/2308.07056>`_. Each run writes one
training bundle. Listed clips are matched to
``audio/<speaker>/<video>/<utterance>.wav``. Missing clips are counted and
skipped, and preparation fails if there are no usable clips. Duration and
sample rate come from the stored WAV headers.

.. code-block:: bash

   hyperion-prepare-data voxblink1 --corpus-dir /data/voxblink-1 \
     --output-dir data/voxblink1_clean
   hyperion-prepare-data voxblink1 --corpus-dir /data/voxblink-1 \
     --subset full --cat-videos --output-dir data/voxblink1_full_cat

The default layout references individual WAVs. ``--cat-videos`` uses FFmpeg
to concatenate the selected utterances for each speaker and video in
utterance-number order. The saved recordings reference FFmpeg lists in the
output directory. Use separate output directories for different selections or
layouts. Speaker, segment, and recording IDs use the ``voxblink-`` prefix.
VoxBlink1 speaker IDs keep their five digits, including leading zeros.
Segment and recording IDs include the speaker and YouTube video ID in both
layouts, with an utterance suffix for individual WAVs. The ``video_id`` column
keeps the original YouTube ID.
Segments use ``corpusid=voxblink`` and ``dataset=voxblink1``.

``--merge-duplicated-speakers`` uses the ``speaker,canonical_speaker``
mapping in ``resource/vb1_confirmed_speaker_map.csv``. It updates the
segment speaker labels and speaker class table. Recording and segment IDs
retain their original speaker component. Segment gender and language
estimates still come from the original ID. The speaker table uses the
canonical ID's metadata.

The optional ``resource/meta`` maps supply audiovisual classifier gender,
Whisper-derived speaker language, and reported country. The ``language_est``
column uses lowercase ISO 639-3 codes and gives the same speaker-level
estimate to each segment for that speaker. ``speaker_country`` in the
speaker table uses lowercase ISO 3166-1 alpha-3 codes. Missing, unmappable,
and conflicting annotations are left empty. The reported location does
not establish a spoken dialect.

VoxBlink1 OSSI evaluation protocols
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When ``resource/data/ossi`` is present, the default clean utterance layout also
exports the nine VB-Eval conditions. The input layout is the OSSI directory
distributed with VoxBlink2, containing ``Small_120``, ``Medium_1.2k``, and
``Large_12k``, each with a ``gallery`` and ``probe`` file under
``perspk1``, ``perspk3``, and ``perspk5``.

The output uses names such as ``gallery_ossi_small_perspk1.csv`` and
``probes_ossi_small_perspk1.csv``. The gallery is registered as an
``EnrollmentMap`` under ``enrollments``, and the probes are registered as
``ProbeKey`` under ``probes``. Both tables refer to the prepared
``voxblink-`` segment IDs. Each enrolled model ID combines the source
directory, enrollment condition, and original integer label, for example
``Large_12k-perspk1-0``. The release labels unknown probes with the number
of gallery models, which is ``60``, ``600``, or ``6000`` for the small,
medium, and large conditions. Their exported ``modelid`` is empty.
The released gallery and probe assignments use the original IDs even when
the speaker merge option is enabled.

If a protocol is incomplete or references unavailable audio, preparation
fails instead of exporting a partial protocol. Full-list and concatenated
runs do not export OSSI manifests. To use this benchmark with a model
trained on VoxBlink1, hold out both gallery and probe speakers from training.

VoxBlink2
---------

``voxblink2`` prepares one training bundle from WAVs under
``audio/<speaker>/<video>/<utterance>.wav``. The speaker/video inventory comes
from ``resource/data/spk2videos``. Missing or empty listed video directories
are reported and skipped. Unreadable WAVs raise an error. Duration and native
sample rate come from WAV headers.

.. code-block:: bash

   hyperion-prepare-data voxblink2 --corpus-dir /data/voxblink-2 \
     --output-dir data/voxblink2
   hyperion-prepare-data voxblink2 --corpus-dir /data/voxblink-2 \
     --cat-videos --output-dir data/voxblink2_cat

The default layout references each WAV directly. With ``--cat-videos``,
FFmpeg joins a video's clips in numeric utterance order. Videos with a
single clip reference that WAV directly. Clips in a concatenated recording
must share their native WAV format. Speaker, segment, and recording IDs use
the ``voxblink-`` prefix. VoxBlink2 speaker IDs keep their six digits,
including leading zeros. Segment and recording IDs contain the speaker
and video IDs, followed by the utterance ID in the default layout.
``video_id`` retains the original YouTube ID.
Segments use ``corpusid=voxblink`` and ``dataset=voxblink2``.

``--merge-duplicated-speakers`` uses
``resource/vb2_confirmed_speaker_map.csv`` to relabel speakers, as in
VoxBlink1. ``--remove-vb1-speakers`` skips the VoxBlink2 speakers listed in
``resource/vb2_exclude_vb1_overlap.txt`` before inspecting their audio.
With both options enabled, all IDs in a confirmed speaker group are
excluded when any member is listed. These options are off by default.
For either release, requesting an option whose resource is missing logs
a warning and continues without that resource.

If ``resource/asr_res`` is available, the preparer uses the Whisper
language predictions for usable local cuts. Each clip with a valid
ISO 639-3 prediction contributes one vote to its speaker and video. A language
with more than half the valid votes becomes ``language_est`` for every cut
from that video and for its concatenated recording. Without a strict
majority, the field is blank. Automatic transcripts are omitted from
``segments.csv``. Gender and dialect are also omitted. The preparer uses the
already cropped audio and requires neither source timestamps nor video tags.

CN-Celeb1
---------

``cnceleb1`` prepares the development split for training and the released
speaker-verification evaluation protocol. ``--subset dev`` uses the speaker
list in ``dev/dev.lst`` and supports the same clip and ``--cat-sessions``
layouts as CN-Celeb2.

.. code-block:: bash

   hyperion-prepare-data cnceleb1 --corpus-dir /data/CN-Celeb_flac \
     --subset dev --cat-sessions --output-dir data/cnceleb1_dev_cat
   hyperion-prepare-data cnceleb1 --corpus-dir /data/CN-Celeb_flac \
     --subset eval --partition enrollment --output-dir data/cnceleb1_eval_enroll
   hyperion-prepare-data cnceleb1 --corpus-dir /data/CN-Celeb_flac \
     --subset eval --partition test --output-dir data/cnceleb1_eval_test

The eval enrollment bundle uses the released enrollment recordings and
``enroll.lst``. It keeps the original model IDs in the enrollment map.
``enroll.map`` provides the source genres and sessions. The corresponding
field is blank when the sources disagree. The eval test bundle uses
``test.lst`` and keeps the listed pairs and labels from ``trials.lst``,
with ``1`` meaning target and ``0`` meaning nontarget. Both bundles resolve
released WAV names to the local FLAC files. Use the eval enrollment
bundle to score the eval test key.

CN-Celeb2
---------

``cnceleb2`` prepares one training bundle from the CN-Celeb2 v2 FLAC
release. It reads ``spk.lst`` and parses clips named
``data/<speaker>/<genre>-<session_id>-<utterance_id>.flac``.

.. code-block:: bash

   hyperion-prepare-data cnceleb2 --corpus-dir /data/CN-Celeb2_flac \
     --output-dir data/cnceleb2
   hyperion-prepare-data cnceleb2 --corpus-dir /data/CN-Celeb2_flac \
     --cat-sessions --output-dir data/cnceleb2_cat

By default, each segment references one FLAC. With ``--cat-sessions``,
each speaker, genre, and session produces one segment with ID
``cnceleb-<speaker>-<genre>-<session_id>``. FFmpeg joins the clips in
numeric utterance order. Single-clip sessions reference the source FLAC
directly. Multi-clip pipes use list paths relative to the working
directory used for preparation and playback.

Both layouts use ``cnceleb-<speaker>`` for speaker labels, include the
released ``genre`` and ``session_id`` in ``segments.csv``, and export
``speaker.csv`` and ``genre.csv`` class tables. Segment and recording IDs
retain leading zeros from the source names. The ``cnceleb-`` prefix
distinguishes CN-Celeb IDs from VoxCeleb IDs.

VOiCES Challenge 2019
---------------------

``voices_challenge`` prepares the official speaker-recognition development
and evaluation protocols. By default, each subset produces one bundle
with both the enrollment and test WAVs, an ``enrollment`` map, and a labeled
``trials`` key. Use ``--partition enrollment`` for a separate bundle with
enrollment WAVs and the enrollment map, or ``--partition test`` for test
WAVs and the trial key. To score a test bundle, use the enrollment map
from the same subset and use the same ``--use-kaldi-ids`` setting for both
bundles.
The preparer uses the speaker-recognition release files. The fixed and
open training tracks share these protocols.

.. code-block:: bash

   hyperion-prepare-data voices_challenge --corpus-dir /data/VOiCES_challenge \
     --subset dev --output-dir data/voices_challenge_dev
   hyperion-prepare-data voices_challenge --corpus-dir /data/VOiCES_challenge \
     --subset eval --partition enrollment --output-dir data/voices_challenge_eval_enroll
   hyperion-prepare-data voices_challenge --corpus-dir /data/VOiCES_challenge \
     --subset eval --partition test --output-dir data/voices_challenge_eval_test

Development audio and lists are under
``Development_Data/Speaker_Recognition``. Evaluation audio and unlabeled
lists are under ``Speaker_Recognition``. Evaluation uses the
``VOiCES_challenge_2019_eval.SID.map`` from
``VOiCES_challenge_2019_post-eval-release``. Evaluation test and full bundles
also use ``VOiCES_challenge_2019_eval.SID.trial-keys.lst`` from that directory.
The labels ``tgt`` and ``imp`` become ``target`` and ``nontarget``.

The official enrollment model IDs are preserved. Segment and recording IDs
use the release WAV stem, including the anonymized IDs for evaluation.
``--use-kaldi-ids`` adds the source speaker prefix to those IDs and their
references in the enrollment map and trial key. The ``speaker`` column uses
``libri-<id>`` to match LibriSpeech. The ``room`` column distinguishes
clean-source enrollment (``src``) from room recordings such as ``rm3``.
Other source metadata includes the chapter, segment, distractor, microphone,
and loudspeaker angle when available.

Speakers in the Wild (SITW)
---------------------------

``sitw`` prepares one bundle for either official SITW subset, ``dev`` or
``eval``. It reads the original FLAC files from ``<subset>/audio``, the
enrollment and test lists from ``<subset>/lists``, and the labeled keys and
recording metadata from ``<subset>/keys``.

.. code-block:: bash

   hyperion-prepare-data sitw --corpus-dir /data/SITW \
     --subset dev --output-dir data/sitw_dev
   hyperion-prepare-data sitw --corpus-dir /data/SITW \
     --subset eval --output-dir data/sitw_eval

The bundle has ``enroll_core`` and ``enroll_assist`` enrollment maps and
four trial keys, ``core-core``, ``core-multi``, ``assist-core``, and
``assist-multi``. Each key contains the official listed trials and labels.
The auxiliary analysis keys are separate from these four protocols.
Enrollment model IDs retain their original leading zeros.

Use ``--partition`` to prepare a separate bundle for one condition within
either subset. Each bundle contains the audio segments from its release
list. Use a distinct output directory for each bundle.

.. list-table::
   :header-rows: 1

   * - Partition
     - Protocol manifests
   * - ``enroll-core``
     - ``enroll_core`` enrollment map
   * - ``enroll-assist``
     - ``enroll_assist`` enrollment map
   * - ``test-core``
     - ``core-core`` and ``assist-core`` trial keys
   * - ``test-multi``
     - ``core-multi`` and ``assist-multi`` trial keys

For scoring a test key, use the enrollment bundle from the same subset
with the corresponding enrollment condition. For example, score
``assist-core`` from ``test-core`` with models from ``enroll-assist``.
Segment IDs are consistent between bundles prepared with the same
``--use-kaldi-ids`` setting.

.. code-block:: bash

   hyperion-prepare-data sitw --corpus-dir /data/SITW --subset eval \
     --partition test-core --output-dir data/sitw_eval_test_core

Core enrollment and both test conditions use complete release clips.
Assist enrollment references virtual segments with the released start and
end times. The full FLAC is available through the segment's ``recording``
reference. The ``start`` field is relative to that FLAC. The
``session_start`` and ``session_end`` metadata refer to the original session.
Multi-speaker test clips retain the released person-of-interest label in
``poi``. The ``speaker`` label applies to single-speaker clips and the
annotated Assist excerpts. ``--use-kaldi-ids`` adds the SITW POI prefix to
recording and segment IDs while keeping model IDs in their released form.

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
Unidentified ``spoof_method`` and ``acoustic_system`` values are left empty,
so they do not become classifier classes.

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

Recording-level vocoder and neural codec use
-------------------------------------------

The spoofing/deepfake preparations and M-AILABS produce ``vocoder_used`` and
``neural_codec_used`` in ``segments.csv``. Each flag is ``Y`` for established
use, ``N`` for established absence, or empty when unknown. The scope is the
recording's generation and subsequent processing, including integrated vocoders
and later neural-codec reconstruction. Training-only tokenizers and ordinary
signal codecs such as MP3 do not establish neural audio codec use.

Known component names and positive ``vocoder_resynth`` or
``neural_codec_resynth`` flags imply use of the corresponding component.
Negative resynthesis flags do not imply absence. Verified original recordings
receive ``N/N``; the ``bonafide`` spoof-detection label alone is insufficient,
since pure reconstructions are also bona fide under this metadata convention.
All-unknown usage columns remain in the segment table, while usage class tables
are created only when there are known values. Unknowns are not classes.

Dataset attack/configuration evidence takes precedence over shared canonical
architecture defaults. For example, ASVspoof 2019 A05 and A17 share ``VAE_VC``
but use a vocoder and waveform filtering, respectively. ASVspoof 5 C04 and C07
establish neural-codec use even for models whose base synthesis path uses none.
Codec-only reconstructions use verified decoder-specific rules; a codec trained
with GAN losses is not automatically labeled as a separate vocoder. When a
codec uses an identified vocoder, such as Vocos, both flags are ``Y``.

Undisclosed pipelines, including proprietary systems and unknown attacks,
retain empty flags unless recording-level evidence establishes a value.
Architecture defaults and source references are maintained in
``hyperion/data_prep/spoof_components.py``; preparations supply original-audio
masks and attack-specific overrides. Contradictory explicit metadata raises an
error naming the flag and affected recordings. Updating these flags does not
require re-extracting CodecFake Wu audio or editing its extraction metadata.
Existing output directories must be prepared again to acquire the new columns;
recipes that skip completed preparations using ``.done`` must be rerun explicitly.

ASVspoof attack identifiers
--------------------------

Vocoder labels use model names such as ``WaveNet``, ``HiFi-GAN`` and
``ParallelWaveGAN``. Unknown or inapplicable models are empty, including
original recordings and replayed human speech. ASVspoof 2021 DF retains its
protocol category in ``original_vocoder_type``; its normalized ``vocoder``
is populated only when the originating attack identifies a published model.
VCC 2020 mappings distinguish tasks, including the WORLD vocoder for Task 2
team 05, whose WaveGlow stage is used for denoising. ASVspoof 5 retains
``vocoder_model`` and ``waveform_generator_type`` alongside ``vocoder``.

Spoof system IDs identify the originating attack definition: 2015 uses
``asvspoof2015-S1`` through ``asvspoof2015-S10``, and 2019 LA uses IDs such
as ``asvspoof2019-A07``. The same 2019 IDs are used for the corresponding
attacks in 2021 LA and the ASVspoof-derived portion of 2021 DF. The remaining
2021 DF attacks use their ``vcc2018-`` or ``vcc2020-`` source prefix. ASVspoof
5 attacks use ``asvspoof2024-`` for both ``spoof_system`` and
``base_spoof_system``.

2019 PA replay conditions use IDs such as ``asvspoof2019-pa-AC`` and
``spoof_method=replay``. Their first letter describes attacker-to-speaker
recording distance and their second describes playback-device quality. The
separate ``environment`` describes room and microphone conditions. The 2017
sentence IDs are not attack IDs. English is recorded as ``eng``.

``acoustic_system`` identifies the TTS or voice-conversion model independently
of the waveform generator. The 2015 and 2019 LA attack mappings use the
published method categories; 2015 S3, S4 and S10 are TTS and the remaining
2015 attacks are VC. The acoustic-system mappings use the
published challenge descriptions; 2021 LA and the 2019-derived portion of
2021 DF reuse the same 2019 mapping. Labels are shared where the underlying
system is the same or closely related: for example, 2015 S10, 2019 A04/A16,
and 2024 A19 use ``MaryTTS``, and 2019 A10/A11 and 2024 A11 use ``Tacotron2``.
The 2024 A14 and A28 attacks both use ``YourTTS``; their attack IDs preserve
the distinction between model variants and training provenance.
Some labels describe an architecture (such as ``LSTM_TTS``) rather than a
particular trained implementation. ``spoof_system`` remains the identifier
for the individual attack.

For 2021 DF, VCC 2020 labels follow the task-specific models in the
`challenge overview <https://www.isca-archive.org/vccbc_2020/yi20_vccbc.pdf>`_.
VCC 2018 and VCC 2020 spoof recordings use ``spoof_method=VC``; bona fide
recordings have no spoof method.
VCTK speaker identities use ``vctk-p<speaker>`` consistently with the VCTK
preparer. In ASVspoof 2019 and 2021, VCTK bona fide speech uses its source
speaker and TTS leaves ``speaker`` empty; VC uses the source VCTK speaker
when the released mapping identifies it. Target identities appear in
``tts_vc_target_speaker``, with VCTK IDs normalized and the released value in
``original_tts_vc_target_speaker``; missing source identities and hybrid TTS-then-VC
samples have empty ``speaker`` values. VCC speakers are not converted to VCTK
IDs without a verified mapping.
ASVspoof 2015 and 2024/5 retain challenge-specific identities in
``asvspoof_speaker`` only; these identities are not copied into
``tts_vc_target_speaker`` without a compatible speaker mapping.
Teams T18 and T30 have no published model details; Task 1 T10 and Task 2 T27
list multiple models without identifying which produced each utterance. Those
values are empty. For VCC 2018, B01, N10, and N17 are mapped from the
`challenge overview <https://www.isca-archive.org/odyssey_2018/lorenzotrueba18_odyssey.pdf>`_
and NU system papers. N08 is identified by its author's
`thesis <https://stopnienaukowe.archiwum.agh.edu.pl/fileadmin/default/templates/images/BIP%20-%20stopnie%20naukowe/habilitacje/2020/galka/Jakub_Galka_autoreferat.pdf>`_
and the `participant description <https://datashare.ed.ac.uk/handle/10283/3061>`_.
Other anonymized TTS/VC systems remain empty until their identities and
models can be verified. Bona fide and replay samples have empty values; an
entirely empty column may be omitted from a prepared subset.
``acoustic_system.csv`` lists the nonempty labels present in each prepared
subset. Replay data has no TTS/VC acoustic system.

Across the spoofing data preps, ``acoustic_system`` names the normalized
architecture or model family; it may identify a provider when no architecture
is released. ``deepfake_model`` holds a specific source checkpoint or model
identifier when known, while ``spoof_system`` keeps the dataset's attack or
generation condition. ASVspoof 5 A29 and SONAR xTTS use ``XTTS-v2`` based on
their citation of the XTTS-v2 model paper; their exact checkpoints are not
established. SONAR's ``OpenAI-TTS-2024`` identifies the source described in
the SONAR paper's 2024 model table, not a verified API model or generation date.

ASVspoof 2021 LA and DF preserve the released compression label as ``codec_raw``.
Processed conditions have track-qualified IDs such as ``asvspoof2021-la-C02``
or ``asvspoof2021-df-C02`` in ``codec``; the unprocessed reference condition
has an empty ``codec``. ``codec.csv`` lists the conditions present in the
selection, with ``codec_name``, released label, nominal bitrate range and
``original_bandwidth``. These details are also available in ``segments.csv``.
The LA PSTN condition includes an unknown intermediate stage and a known u-law
stage. Compound DF conditions retain the processing order and individual
nominal bitrate ranges in ``codec_bitrate_description``; their single-value
bitrate bounds remain empty. Ogg is retained as the released format name rather
than asserting a codec not specified by the protocol. LA A-law, PSTN, u-law,
and GSM conditions have nominal ``original_bandwidth=4000`` Hz; other LA and
DF conditions have 8000 Hz. All released recordings remain 16 kHz FLAC.

ASVspoof 5 (asvspoof2024)
----------------------------

``ASVSpoof2024DataPrep`` retains its ``asvspoof2024`` CLI name and reads the
public ASVspoof 5 protocols under ``<corpus_dir>/ASVspoof5_protocols``. Use
``--protocol-dir`` to override that location. Despite their ``.tsv`` suffix,
the files are whitespace-separated. The supported selections are ``train``,
``dev``, ``eval``, ``dev_enroll``, and ``eval_enroll``. The public release
replaces the former challenge-phase progress protocols; ``progress`` and
``progress_enroll`` are no longer supported. The annotation recipe reflects
these selections. Legacy root-level metadata files are not selected implicitly.

Training uses ``ASVspoof5.train.tsv``. Development and evaluation use
``ASVspoof5.<split>.track_1.tsv`` for recording metadata, plus the corresponding
``track_2.trial.tsv`` for labeled SASV trials. Audio is referenced in place from
``flac_T``, ``flac_D``, or ``flac_E_eval``. Missing recordings and the known bad
``D_0000402781`` are removed before duration inspection and from both trial
lists. Other corrupt audio fails preparation. Source codec references are
validated against the complete protocol before audio filtering, so a retained
processed recording may refer to an uncompressed source absent from the local
audio copy.

Existing columns such as ``asvspoof_speaker``, ``gender``, ``codec``,
``spoof_system``, ``spoof_det``, ``spoof_access``, ``language``,
``spoof_method``, ``duration``, ``dataset``, and ``corpusid`` are retained.
The A01--A32 attack mapping is corrected using the database paper, including
TTS/VC inheritance for adversarial variants. ``waveform_generator_type``
records the waveform generation approach (``gan``, ``flow``, ``diffusion``,
``autoregressive``, or ``waveform_concatenation``), while ``vocoder_model``
contains the specific model name when the attack uses one. ``acoustic_system``,
``base_spoof_system``, and ``adversarial_method`` add attack provenance.
Original bona fide recordings have empty attack and waveform-generation fields.
``attack_adapt_condition`` retains AC1/AC2/AC3 adaptation conditions; these
describe the attacker's speaker-adaptation data, not codecs.

Codec information is resolved from both tables in
``ASVspoof5.codec.config.csv`` and placed directly in ``segments.csv``:

* ``codec``: dataset-prefixed condition ID, such as ``asvspoof2024-C01``; empty
  for uncompressed data.
* ``codec_quality`` and ``codec_config``: quality number and joint key, such as
  ``asvspoof2024-C01-q2``; empty when not applicable. The prefix keeps codec IDs
  distinct from similarly named conditions in other corpora.
* ``codec_name`` and ``codec_name_raw``: interpreted and released names. The
  apparent ``arm`` spelling is normalized to ``amr`` in the interpreted name.
* ``codec_bitrate_min_kbps``, ``codec_bitrate_max_kbps``, and
  ``codec_bitrate_description``: bitrate bounds and the released description.
  Fixed bitrates have equal bounds; unknown and compound bitrates stay empty.
* ``codec_seed``: source basename before encoding/compression. It links a
  processed spoof to an uncompressed spoof, or processed bona fide speech to
  its uncompressed counterpart; it is not a spoof-to-genuine mapping.
* ``codec_component_quality_candidates``: for C07, a JSON array of possible
  ``[mp3_quality, encodec_quality]`` pairs. The reported C07 quality does not
  resolve a unique pair. C11 quality instead selects a calling pipeline.

C04 and C07 set ``neural_codec_type=EnCodec`` to match other data preps;
their released codec names and condition/configuration IDs remain unchanged.

Columns with no values in the selected subset are omitted from its segment
table. Concatenating it with a table containing those columns restores them,
with missing values for the rows from this subset. Populated columns such as
``neural_codec_resynth=N`` remain present.

``codec.csv`` and ``codec_config.csv`` provide corresponding class descriptions.
Stored audio is 16 kHz, but ``original_bandwidth`` is 4000 Hz for C08--C11,
which were processed at 8 kHz before upsampling, and 8000 Hz otherwise.
``target_sample_freq`` does not alter the original bandwidth.
``neural_codec_resynth=Y`` and ``neural_codec_type=encodec`` identify C04/C07
processing of either label. Other recordings have ``N`` and an empty type.
All released attack classes involve TTS/VC or adversarial processing of TTS/VC;
there are no reconstruction-only spoof classes to relabel. ``spoof_det`` thus
preserves released labels, and ``vocoder_resynth=N`` identifies the absence of
pure vocoder reconstruction.

Development and evaluation each save ``trials_track1`` (bonafide-target binary
key) and ``trials_track2`` (target/nontarget/spoof). Track 2 uses sparse masks.
Its first field is the claimed target/model ID, which can differ from the
actual recording speaker; segment metadata always comes from Track 1.
Load the potentially large trial tables with sparse handling:

.. code-block:: python

   from hyperion.utils import HyperDataset

   dataset = HyperDataset.load("data/asvspoof2024_eval", lazy=False, sparse_trials=True)

Enrollment remains a separate preparation selection producing ``enroll.csv``.
Speaker gender is recovered from Track 1 metadata. A model with no surviving
enrollment recording is an error. Default test IDs retain released basenames;
default enrollment IDs retain ``ASVSpoof2024-<basename>``. Speaker labels use
``ASVSpoof2024-<speaker>``. ``--use-kaldi-ids`` now consistently uses the actual
speaker prefix for test and enrollment recording IDs; raw target model IDs
remain aligned between the SASV key and enrollment map.

.. code-block:: bash

   hyperion-prepare-data asvspoof2024 --corpus-dir /export/fs06/corpora8/asvspoof/2024 \
     --subset eval --output-dir data/asvspoof2024_eval
   hyperion-prepare-data asvspoof2024 --corpus-dir /export/fs06/corpora8/asvspoof/2024 \
     --subset eval_enroll --output-dir data/asvspoof2024_eval_enroll

Sources: `release README <https://zenodo.org/records/14498691/files/README.txt>`_
and `database paper <https://arxiv.org/html/2502.08857>`_.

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

Segment and recording IDs start with ``spoofceleb-``. Bonafide ``speaker`` and
``video_id`` retain their original VoxCeleb values; TTS speaker identities are
in ``tts_vc_target_speaker``, with ``speaker`` empty. In standard mode,
``voxceleb_segment_id`` stores the VoxCeleb1 utterance key (speaker, video, and
utterance number); the full source path is available from ``recordings.csv``.
Segments include ``original_bandwidth=8000``, ``spoof_method=TTS`` for spoofed
clips, and ``acoustic_system`` and ``vocoder`` values from the corresponding
columns in the SpoofCeleb attack table. VALL-E attacks have
``neural_codec_type=EnCodec``, assuming the canonical implementation, and
``neural_codec_resynth=N``. ``spoofceleb-a00`` is bona fide and has no acoustic
system, vocoder, or spoof method;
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
is retained in ``original_spoof_det``. Griffin-Lim has an empty
``acoustic_system`` and ``deepfake_model``. TTS model IDs are preserved in
``deepfake_model`` while their family labels are normalized in
``acoustic_system``. M-AILABS originals are prepared by a
separate class; ``source_utterance_id`` links MLAAD output to the source path.
Generated speaker identity is left unknown unless released reference metadata
establishes it; known identities are in ``tts_vc_target_speaker``, not
``speaker``. Griffin-Lim speaker IDs are derived from the M-AILABS source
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
in ``original_label`` and its normalized binary interpretation is kept in
``original_spoof_det`` when available; ``neural_codec_resynth`` is ``N`` for original audio and
``Y`` for codec reconstructions. ``neural_codec_type`` stores the normalized
codec family for reconstructions, is null for original recordings, and uses
``unknown_codec`` when a reconstruction is established but its codec family
cannot be identified. The existing ``codec`` column retains the source's full
configuration name. This dataset therefore does not provide TTS attacks under
this labeling policy and the preparer does not create trial keys. Existing
extraction metadata and audio are reused unchanged; updated labels are applied
in memory while creating the prepared HyperDataset. Language is normalized to
``eng`` and ``original_bandwidth`` uses half the cached native sample rate as
a nominal upper bound.

AcademiCodec configurations explicitly named ``academicodec_hifi_...`` are
normalized to ``neural_codec_type=HiFi-Codec``; an unrecognized AcademiCodec
configuration is not assumed to use HiFi-Codec.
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
``vctk-p225``); generated speech has an empty ``speaker`` and its associated
VCTK identity is in ``tts_vc_target_speaker``. ``original_segment``
stores the source filename stem, while ``vctk_segment`` is populated only for
bona-fide recordings because synthesized utterance numbers do not identify
their source VCTK recordings.

Segments include English language, dataset/corpus ID ``dfadd``, native-rate
derived ``original_bandwidth``, and attack metadata. Generated recordings are
labeled ``spoof_det=spoof``, ``spoof_method=TTS``, and ``spoof_access=LA``.
The five synthesis systems have distinct ``spoof_system`` and
``acoustic_system`` values. GradTTS and PFlowTTS use the documented HiFi-GAN
vocoder; unidentified vocoders are empty. Bona-fide rows use
``spoof_det=bonafide`` and ``spoof_system=dfadd-bonafide``; attack-only
attributes are empty.

NaturalSpeech 2 uses ``neural_codec_type=HiFi-Codec`` from the
`implementation used to generate DFADD <https://github.com/CODEJIN/NaturalSpeech2>`_.
Its generated samples have ``neural_codec_resynth=N``.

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
``neural_codec_type``. The released real/fake label is retained in
``original_label`` and normalized to ``original_spoof_det``. Original recordings have ``neural_codec_resynth=N``
and an empty codec type. The A1/A2 TTS recordings are ``spoof`` and have
``neural_codec_resynth=N``; their method/access labels are ``TTS``/``LA``.
The ``acoustic_system`` column records VALL-E, VALL-E X, or AudioGen for A1,
A2, and A3. EnCodec is recorded for these systems where established; otherwise
unknown codec identity is represented by ``unknown_codec``. Train and dev
contain original and reconstructed speech but no actual TTS attacks, so under
this labeling policy they do not provide both classes for training a speech
spoof detector.

F06 uses ``neural_codec_type=HiFi-Codec``. The mapping is inferred from the
release paper's AcademiCodec description and HiFi-Codec reference; the exact
checkpoint is not specified. The original F06 condition and system code are
preserved.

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
MaskGCT filenames preserve the intended speaker in ``tts_vc_target_speaker``;
their ``speaker`` is empty, and their matching utterance
number is not treated as a verified source-text or reference-audio mapping.
CoSG generated/edited clips remain spoof; source labels are preserved in
``original_label`` and ``original_spoof_det`` while the normalized task label
follows this policy. Unlisted files without a released label have an empty
``original_spoof_det``. CoSG
genuine clips retain every released clip ID, including byte-identical files.
Where a CoSG model's exact task is not established for a clip, its spoof method
is empty.

Generated CLaM-TTS clips use ``neural_codec_type=Mel-VAE``,
``vocoder=BigVGAN``, and ``vocoder_resynth=N``. These values are not assigned
to the bonafide comparison clips. The hybrid ``Vocos`` and ``DAC-Vocos`` codec
pipelines remain distinct classes, with ``vocoder=Vocos`` where applicable.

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

VoicePrivacy attacker challenge
------------------------------

``VoicePrivacyAttackerChallengeDataPrep`` (CLI
``voice_privacy_attacker_challenge``) reads the extracted attacker-challenge
release containing ``B3``, ``B4``, ``B5``, ``T8-5``, ``T10-2``, ``T12-5``,
``T25-1`` and ``dev_test_orig``. The first attacker challenge was presented at
ICASSP 2025; its supplied anonymizers are from VoicePrivacy 2024. IDs use the
``voiceprivacy2024-`` prefix to identify that release.

``--subset train`` selects anonymized LibriSpeech train-clean-360 only.
Original training speech is prepared by ``librispeech``, never by this class.
``--subset dev`` and ``eval`` select the official female and male trial
utterances, while ``dev_enroll`` and ``eval_enroll`` select the corresponding
enrollment utterances. ``all`` includes their union and anonymized training
speech, with each recording included once. ``--systems`` selects one or more
of the seven system IDs and/or ``original``; its default selects all applicable
conditions. Original dev/test selections use the challenge's split lists,
including enrollment membership, rather than all files in the original
LibriSpeech folders. In particular, extra original test audio outside those
lists is excluded.

Each system has 104,014 training utterances. Development contains 343
enrollment utterances and 1,978 trial utterances (1,018 female and 960 male);
evaluation contains 438 enrollment utterances and 1,496 trial utterances
(734 female and 762 male). These counts describe the supplied complete release,
not hardcoded requirements for preparation.

Paths are resolved in place, including B4's ``libri360_anon_B4`` training
directory and T25-1's ``libri_dev_enrolls_T5-1`` alias. B4 has no metadata in
the supplied release: matching B3 metadata is used only after validating its
utterance IDs against the B4 audio inventory. Other systems use their own
metadata. Legacy relative ``wav.scp`` entries are not executed. Durations and
sampling frequencies come from parallel audio-header inspection, not copied
``utt2dur`` values. ``original_bandwidth`` is the inspected sample frequency
divided by two; target resampling does not change it.

Original speech has ``spoof_det=bonafide``; every anonymized output has
``spoof_det=spoof`` and ``spoof_access=LA``. Both ``*_resynth`` flags are ``N``:
identity-changing anonymization is not pure reconstruction. The released
original/anonymized status is retained as ``original_label``. No source
spoof-detection labels are supplied, so ``original_spoof_det`` is not invented.
``language=eng`` and ``corpusid=librivox`` match the LibriSpeech preparation.
``original_segment`` preserves the raw utterance ID; ``librispeech_segment``
provides its ``librispeech-`` identifier for joining other preparations.

.. list-table:: VoicePrivacy generation metadata
   :header-rows: 1

   * - Condition
     - Acoustic system
     - Vocoder
     - Neural codec
     - Vocoder / codec used
   * - original
     - empty
     - empty
     - empty
     - N / N
   * - B3
     - ToucanTTS
     - HiFi-GAN
     - empty
     - Y / N
   * - B4
     - Bark
     - empty
     - EnCodec
     - N / Y
   * - B5
     - VQ-BN-VC
     - HiFi-GAN
     - empty
     - Y / N
   * - T8-5
     - empty
     - HiFi-GAN
     - empty
     - Y / N
   * - T10-2
     - NPU-NTU-VP2024
     - empty
     - empty
     - N / Y
   * - T12-5
     - VQ-BN-VC
     - HiFi-GAN
     - empty
     - Y / N
   * - T25-1
     - VQ-BN-GST-VC
     - HiFi-GAN
     - empty
     - Y / N

``VQ-BN-VC`` identifies the ASR bottleneck conversion architecture shared by B5
and T12-5; the latter modifies pitch processing. ``VQ-BN-GST-VC`` identifies
T25-1's additional GST style-transfer architecture. These ASR bottlenecks are
not neural audio codecs. ``NPU-NTU-VP2024`` identifies T10-2's custom
disentangled-codec conversion family; its unnamed codec is not relabeled as
EnCodec, SpeechTokenizer or FACodec. It uses a direct waveform decoder, so
``neural_codec_used=Y`` despite an empty ``neural_codec_type``.

B3 performs ASR-to-TTS synthesis and is labeled ``spoof_method=TTS`` with
``source_type=tts``. B4/B5/T10-2/T12-5/T25-1 use ``spoof_method=VC`` and
``source_type=vc``. T8-5 randomly chooses Whisper-to-VITS synthesis or kNN-VC
per utterance. Both paths use HiFi-GAN, but there are no released branch labels:
its per-recording ``acoustic_system``, ``spoof_method`` and ``source_type`` stay
empty. A mixture is not labeled ``TTS_VC``, which denotes a combined pipeline.
``spoof_system`` retains each dataset-qualified anonymizer condition. Exact
checkpoints are not established by this release, so ``deepfake_model`` stays
empty. Unknown values do not create classifier classes.

``librispeech_speaker`` preserves the compatible real source identity
``libri-<speaker>`` for every utterance. It also populates ``speaker`` for
originals and known VC paths. B3 TTS and unidentified T8-5 paths have empty
``speaker``. ``tts_vc_target_speaker`` stays empty: released source IDs do not
identify the anonymized output pseudo-speakers. ``source_gender`` retains the
gender underlying the official female/male trial condition; it populates
``gender`` only for originals, since generated target gender is not established.
``--use-kaldi-ids`` prefixes segment IDs with the known source identity without
changing these speaker-label semantics.

Official verification keys are saved as ``trials_sv_<split>_<system>_f``,
``..._m`` and their union ``trials_sv_<split>_<system>``. They preserve listed
target/nontarget pairs and refer to real source-speaker identity, not perceived
output identity. ``enroll_<split>_<system>`` maps use matching system-qualified
model IDs. Prepare the separate ``*_enroll`` bundle to supply enrollment audio
for a dev/eval trial bundle; ``all`` contains both. Additional
``trials_spoof_det_<split>`` and ``trials_spoof_det_<split>_<system>`` keys compare
originals against anonymized trial speech when both are selected. Enrollment
recordings never enter these spoof-detection keys.

System references: the
`attacker evaluation plan <https://www.voiceprivacychallenge.org/attacker/docs/Attacker_Challenge_Eval_Plan_v2.2.pdf>`_,
the `2024 baseline descriptions <https://arxiv.org/abs/2404.02677>`_,
and the descriptions of
`T8 <https://arxiv.org/abs/2409.08913>`_,
`T10 <https://arxiv.org/abs/2409.04173>`_,
`T12 <https://www.voiceprivacychallenge.org/vp2024/docs/T12_____NTU-NPU_System_for_Voice_Privacy_2024_Challenge.pdf>`_
and `T25 <https://www.voiceprivacychallenge.org/vp2024/docs/T25_____USTC-PolyU_system_for_the_VoicePrivacy_2024_Challenge.pdf>`_.

Example::

   hyperion-prepare-data voice_privacy_attacker_challenge \
     --corpus-dir /export/fs07/corpora9/voice-privacy-attacker-challenge-2024 \
     --output-dir data/voiceprivacy2024_eval --subset eval
   hyperion-prepare-data voice_privacy_attacker_challenge \
     --corpus-dir /export/fs07/corpora9/voice-privacy-attacker-challenge-2024 \
     --output-dir data/voiceprivacy2024_eval_enroll --subset eval_enroll
   hyperion-prepare-data voice_privacy_attacker_challenge \
     --corpus-dir /export/fs07/corpora9/voice-privacy-attacker-challenge-2024 \
     --output-dir data/voiceprivacy2024_train_B4 --subset train --systems B4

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
for FlashSpeech, NaturalSpeech3, and VoiceBox remain empty when the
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
in the local SONAR inventory. ``neural_codec_type`` is ``EnCodec`` for AudioGen,
FlashSpeech, VALL-E and VALL-E 2, and ``FACodec`` for NaturalSpeech 3. VALL-E
uses the canonical-implementation assumption; FlashSpeech uses a modified
EnCodec, and VALL-E 2 uses EnCodec tokens with a Vocos decoder. Vocoders are
empty when unidentified; filenames
can identify Vocos. No neural codec identity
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

Segment IDs use the ``in_the_wild`` prefix. Nine exact-name matches against
the released VoxCeleb1/2 metadata use the original VoxCeleb ID for the
bonafide ``speaker`` or spoof ``tts_vc_target_speaker``. Other speakers retain
their dataset-prefixed IDs. All segments preserve the released name in
``in_the_wild_speaker_name`` and the dataset-prefixed identity in
``in_the_wild_speaker``. Name-based matches indicate the person associated with
the recording; they do not verify a generation reference. For spoofed clips,
``speaker`` is empty because the source speaker is unknown. Kaldi-style
segment IDs continue to use the In-the-Wild identity. The available copy contains 54 speakers;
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
recordings have ``spoof_det=bonafide``. ``original_spoof_det`` retains the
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
     - ParallelWaveGAN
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
