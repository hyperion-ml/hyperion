"""Prepare the CN-Celeb2 training corpus for speaker recognition."""

from ._cnceleb import _CNCelebTraining
from .data_prep import DataPrep


class CNCeleb2DataPrep(_CNCelebTraining, DataPrep):
    """Prepare CN-Celeb2 as individual FLAC clips or concatenated sessions.

    Attributes:
        corpus_dir (Path): Root containing the release's data and spk.lst.
        output_dir (Path): Destination for manifests and concat lists.
        cat_sessions (bool): Whether to concatenate each speaker/genre/session.
        use_kaldi_ids (bool): Shared option. IDs always start with the speaker ID.
        target_sample_freq (Optional[int]): Optional downstream resampling rate.
        num_threads (int): Workers used to inspect FLAC headers.
    """

    speaker_list = "spk.lst"
    release_name = "CN-Celeb2"

    @staticmethod
    def dataset_name() -> str:
        """Return the registered CLI name."""
        return "cnceleb2"

    def _prepare(self) -> None:
        """Prepare and publish the training bundle."""
        self._prepare_training()
