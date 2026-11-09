Optional Dependencies, External Assets, and TPM
================================================

Hyperion has a broad Python package surface, but an individual workflow should
only require the runtime it actually uses. This page defines what the CLI
documentation means by a *conditional runtime requirement* and how the stable
third-party model (TPM) wrappers behave.

Requirement levels
------------------

The command index labels a requirement when it is needed **for that command**;
it does not mean every Hyperion user must install it. There are four levels:

* **Core package runtime:** normal package dependencies, including PyTorch,
  audio IO, and ``jsonargparse``. Select the PyTorch/CUDA extra for the host;
  see :doc:`getting-started`.
* **Project extra:** an explicitly optional package extra. VoxProfile is the
  current example: install ``pip install -e .[voxprofile]`` before using its
  evaluator or CLI command.
* **External model asset:** a checkpoint, ONNX model, tokenizer, or corpus
  resource that the user must provide or allow the wrapper to retrieve.
* **Remote retrieval:** a wrapper may download an asset on first use. This is
  an observable network and cache side effect, not a transparent fallback.

When a command needs any non-core level, its inventory entry and generated
reference say ``Conditional runtime requirements``. Install/provision them
before running that command. A command that does not use the dependency remains
usable without it.

Offline and reproducible operation
----------------------------------

For production or offline runs, provision every external asset before the job.
Pass local paths whenever the parser exposes them, retain the asset file and
checksum, and record package versions, model identifier/revision, cache
location, device, and complete CLI configuration. Do not rely on a mutable
remote default or an already-populated personal cache.

The Sphinx build deliberately mocks heavyweight dependencies. It validates
documentation structure, not that external models can be imported, downloaded,
or executed. The generated CLI option reference instead runs real ``--help``
entry points and reports a diagnostic if a parser cannot import. See
:doc:`building-documentation`.

TPM wrappers
------------

TPM wrappers are stable Hyperion interfaces, but their output also depends on a
third-party package and asset. API stability does not guarantee that a remote
model revision, license, model quality, or cache contents remain unchanged.

Hugging Face frontends
~~~~~~~~~~~~~~~~~~~~~~

Hugging Face Wav2Vec2/Hubert/WavLM/Whisper wrappers require ``transformers``.
``pretrained_model_path`` may be a local directory or a Hugging Face identifier.
For an identifier, the wrapper can retrieve artifacts into ``cache_dir``;
``force_download`` requests a fresh retrieval. Pin ``revision`` to an immutable
revision and use a local pre-populated model path for offline jobs.

DNSMOS
~~~~~~

DNSMOS requires an ONNX Runtime build compatible with the requested device.
The default PyPI GPU release uses CUDA 13 in current releases; CUDA 12.2/12.4
systems can install the ``onnx-cuda12`` project extra, which selects ONNX
Runtime 1.20.2. On Linux, ensure CUDA and cuDNN library directories are in
``LD_LIBRARY_PATH`` before starting Python; see :doc:`getting-started` for a
command that adds the NVIDIA library directories installed with PyTorch.
With no supplied ``primary_model_path`` or ``p808_model_path``, it downloads
the corresponding ONNX file into ``cache_dir`` (default
``~/.cache/hyperion/dnsmos``). Provide local model paths to prevent retrieval.
The primary P.835 model is required. The optional P.808 regressor may be
disabled; if it cannot load, DNSMOS logs a warning and continues without its
P.808 score. Reports must say whether P.808 was enabled and identify the model
files used.

UTMOS v2
~~~~~~~~

UTMOS v2 requires the external ``utmosv2`` runtime and downloads its pretrained
model on first scoring. Hyperion resamples audio to 16 kHz. Clips up to three
seconds contribute one prediction each; longer clips are split into
non-overlapping three-second windows. Windows from different clips share
batches, and each clip's window scores are averaged. Any final remainder
shorter than three seconds is ignored. The CLI option
``--utmos-max-batch-size`` limits the number of windows sent to the GPU at once
(default: 16). Keep the UTMOS runtime and model version with reported MOS values.

VoxProfile
~~~~~~~~~~

VoxProfile requires the ``voxprofile`` project extra plus the model assets
selected by evaluator/CLI arguments. Supply local checkpoint paths and record
the model set, device, and asset licenses. A missing VoxProfile extra or asset
is an execution error; Hyperion does not substitute another profile model.

Command behavior
----------------

``hyperion-eval-speech-quality-metrics`` may enable DNSMOS and/or UTMOS v2.
``hyperion-eval-voxprofile-metrics`` requires the VoxProfile extra and selected
model paths. Wav2Vec2-family train, fine-tune, extraction, and logit commands
need ``transformers`` and compatible pretrained assets. Experimental codec,
VITS/FreeVC, transducer, Q-vector, and X-vector plus commands additionally
require matching version-coupled checkpoints; Wav2Vec2 X-vector plus models
also need ``transformers``. See :doc:`cli/experimental`.

Before relying on any such command, run its ``--help`` in the target runtime,
then run a small local input through the complete workflow. A successful import
or download is not validation of the resulting model outputs.

See also
--------

* :doc:`torch-integrations-and-robustness`
* :doc:`cli`
* :doc:`getting-started`
