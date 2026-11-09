Metrics and Evaluation API
==========================

Hyperion separates metric primitives from evaluators. Use NumPy functions for
in-memory score arrays; use evaluators or
``hyperion-eval-verification-metrics`` when scores and keys are stored in
tables/files.

Verification metrics
--------------------

The primary verification contract is a ``TrialKey`` plus an aligned
``TrialScores`` object. The evaluator extracts target/non-target scores, then
computes EER and min/actual DCF for the requested target priors.

.. autofunction:: hyperion.np.metrics.compute_eer

.. autofunction:: hyperion.np.metrics.compute_min_dcf

.. autoclass:: hyperion.metrics.VerificationEvaluator
   :no-index:
   :members: compute_dcf_eer, compute_equalized_dcf_eer, get_tar_non

Use the command-line workflow in :doc:`how-to/extract-score-xvectors` for
CSV/HDF5 result files and DET/DCF plots. EER is threshold-independent; DCF
depends on the declared prior and costs, so only compare DCF values computed
under the same policy.

Other evaluator families
------------------------

.. autoclass:: hyperion.metrics.VerificationAdvAttackEvaluator
   :no-index:
   :members: compute_dcf_eer_vs_stats

.. autoclass:: hyperion.metrics.VerificationAnonymizationEvaluator
   :no-index:

.. autoclass:: hyperion.metrics.SpeechQualityEvaluator
   :no-index:
   :members: __init__, __call__, accum_stats

Speech quality evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~

``SpeechQualityEvaluator`` can receive a :class:`~hyperion.utils.HyperDataset`
object or its manifest/directory path, or it can receive the segment and recording
manifests separately. The dataset object form is:

.. code-block:: python

   from hyperion.metrics import SpeechQualityEvaluator
   from hyperion.utils import HyperDataset

   dataset = HyperDataset.load("data/eval")
   evaluator = SpeechQualityEvaluator(
       dataset=dataset,
       whisper={"pretrained_model_path": "openai/whisper-large-v3-turbo"},
       transcript_name="transcript",
   )
   stats, scored_segments = evaluator()

Pass ``dataset="data/eval"`` to let the evaluator load a manifest or dataset
directory itself.

For separate manifests, pass ``segments="data/eval/segments.csv"`` and
``recordings="data/eval/recordings.csv"`` instead. The dataset and separate
manifest forms are mutually exclusive; the dataset must include recordings.

By default, Whisper uses the language configured in ``whisper`` (or detects the
language if none is configured). Set ``use_segment_language=True`` to use the
``language`` column of each segment row instead. Values in that column are
passed to Whisper as language codes and override ``whisper.language``. A null
value falls back to the configured Whisper language or automatic detection.
The option requires the ``language`` column when Whisper is enabled.

The CLI accepts a HyperDataset manifest or directory with ``--dataset``. Use
``--use-segment-language`` when the input segments contain per-segment language
codes:

.. code-block:: bash

   hyperion-eval-speech-quality-metrics \
     --dataset data/eval \
     --use-segment-language \
     --global-metrics-file exp/eval/quality.csv \
     --segments-metrics-file exp/eval/segments_scored.csv

Alternatively, replace ``--dataset data/eval`` with both ``--segments-file``
and ``--recordings-file``.

.. autoclass:: hyperion.metrics.VoxProfileEvaluator
   :no-index:

The anonymization/voice-conversion workflows that feed these evaluators are
experimental. TPM-backed quality and VoxProfile evaluators may require their
corresponding optional external packages.

Torch metrics
-------------

``hyperion.torch.metrics`` contains training-loop metrics such as categorical
accuracy. These are distinct from speaker-verification EER/DCF evaluation and
should not be used as a substitute for trial-based evaluation.

See also
--------

* :doc:`trials`
* :doc:`how-to/extract-score-xvectors`
* :doc:`data-model`
