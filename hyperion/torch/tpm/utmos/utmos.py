"""
Copyright 2025 Johns Hopkins University  (Author: Jesus Villalba)
Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)
"""

from typing import List, Optional, Union

import numpy as np
import torch

from ....np.preprocessing import ResamplerToTargetFreq
from ....utils.misc import PathLike

UTMOS_SAMPLE_RATE = 16000
UTMOS_WINDOW_SECONDS = 3
UTMOS_WINDOW_SAMPLES = UTMOS_SAMPLE_RATE * UTMOS_WINDOW_SECONDS


class UTMOSV2:
    """Wrapper around the Hyperion-maintained implementation of UTMOS v2.

    Attributes:
      model: UTMOS model instance, initialized lazily on the first prediction.
      audios: Resampled audio kept in memory until ``compute_mos`` is called.
      tmp_audio_ids: IDs corresponding to the audio in ``audios``.
      max_batch_size: Maximum number of three-second windows per prediction batch.
    """

    def __init__(self, tmp_dir: Optional[PathLike] = None, max_batch_size: int = 16):
        # Keep tmp_dir in the signature for compatibility with older callers.
        # The current UTMOS API accepts audio arrays directly, so it is unused.
        if not isinstance(max_batch_size, int) or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        self.model = None
        self.audios = []
        self.tmp_audio_ids = []
        self.max_batch_size = max_batch_size
        self.resampler = ResamplerToTargetFreq(float(UTMOS_SAMPLE_RATE))

    def add_audios(
        self,
        audios: Union[List[torch.Tensor], List[np.ndarray]],
        audio_fs: Union[torch.Tensor, np.ndarray, List[float]],
        audio_ids: Union[List[str], np.ndarray, None] = None,
    ):
        """Append audios to the in-memory prediction queue.

        ``compute_mos`` predicts each queued utterance directly from memory.

        Arguments:
          audios: List of audio np.ndarray or torch.Tensor
          audio_fs: List of audios sample freq
          audio_ids: List of audio ids, if None, it uses integers from 0 to num_audios-1
        """

        if audio_ids is None:
            audio_ids = [str(i) for i in range(len(audios))]

        for audio, fs, audio_id in zip(audios, audio_fs, audio_ids):
            if isinstance(audio, torch.Tensor):
                audio = audio.detach().cpu().numpy()

            audio, fs = self.resampler(audio, fs)
            self.audios.append(audio)
            self.tmp_audio_ids.append(audio_id)

    def compute_mos(
        self,
        audios: Union[List[torch.Tensor], List[np.ndarray], None] = None,
        audio_fs: Union[torch.Tensor, np.ndarray, List[float], None] = None,
        audio_ids: Union[List[str], np.ndarray, None] = None,
    ):
        """Compute MOS for queued or newly provided in-memory audios.

        Clips up to three seconds contribute one prediction; longer clips are
        split into non-overlapping three-second windows. Windows from different
        clips are batched together up to ``max_batch_size``. Each clip's window
        predictions are averaged, and trailing audio shorter than three seconds
        is ignored.

        Arguments:
          audios: List of audio np.ndarray or torch.Tensor
          audio_fs: List of audios sample freq
          audio_ids: List of audio ids, if None, it uses integers from 0 to num_audios-1
        """

        if audios is not None and audio_fs is not None:
            self.add_audios(audios, audio_fs, audio_ids)

        if self.model is None:
            import utmosv2

            self.model = utmosv2.create_model(pretrained=True)

        if not self.audios:
            raise ValueError("No audios have been added for UTMOS prediction")

        # Keep ordinary clips and exact three-second chunks in separate groups:
        # long-clip windows need silence removal disabled to preserve the
        # selected windows, while shorter clips use UTMOS's default handling.
        window_groups = {False: ([], []), True: ([], [])}
        for audio_idx, audio in enumerate(self.audios):
            if len(audio) <= UTMOS_WINDOW_SAMPLES:
                window_groups[False][0].append(audio)
                window_groups[False][1].append(audio_idx)
            else:
                num_chunks = len(audio) // UTMOS_WINDOW_SAMPLES
                chunks = audio[: num_chunks * UTMOS_WINDOW_SAMPLES].reshape(
                    num_chunks, UTMOS_WINDOW_SAMPLES
                )
                # UTMOS treats an input exactly three seconds long as too short
                # and randomly crops a tiled copy. One sentinel sample makes
                # its crop deterministic; disable silence removal so the
                # requested windows remain intact.
                chunks = np.pad(chunks, ((0, 0), (0, 1)), mode="edge")
                window_groups[True][0].extend(chunks)
                window_groups[True][1].extend([audio_idx] * num_chunks)

        # Batch windows across utterances as well as within long utterances.
        pred_by_audio = [[] for _ in self.audios]
        for is_long, (windows, window_audio_idx) in window_groups.items():
            for start in range(0, len(windows), self.max_batch_size):
                batch = windows[start : start + self.max_batch_size]
                # UTMOS v2's in-memory API accepts a 1D/2D ndarray or tensor,
                # not a list of waveforms. Pad short clips so this batch can
                # be represented as a rectangular (batch, samples) array.
                batch_samples = UTMOS_WINDOW_SAMPLES + 1
                batch_data = np.stack(
                    [
                        np.pad(
                            audio,
                            (0, batch_samples - len(audio)),
                            mode="constant",
                        )
                        for audio in batch
                    ]
                )
                pred = self.model.predict(
                    data=batch_data,
                    sr=UTMOS_SAMPLE_RATE,
                    batch_size=self.max_batch_size,
                    **({"remove_silent_section": False} if is_long else {}),
                    verbose=False,
                )
                if isinstance(pred, torch.Tensor):
                    pred = pred.detach().cpu().numpy()
                pred = np.asarray(pred).reshape(-1)
                for audio_idx, score in zip(
                    window_audio_idx[start : start + len(batch)], pred
                ):
                    pred_by_audio[audio_idx].append(float(score))

        pred_mos = np.asarray(
            [float(np.mean(preds)) for preds in pred_by_audio], dtype=float
        )

        audio_ids = self.tmp_audio_ids.copy()
        pred_mos = np.asarray(pred_mos)[:, np.newaxis]

        self.audios = []
        self.tmp_audio_ids = []
        return audio_ids, pred_mos

    def delete_model(self):
        """Releases the model memory"""
        del self.model
        self.model = None

    def __call__(
        self,
        audios: Union[List[torch.Tensor], List[np.ndarray], None] = None,
        audio_fs: Union[torch.Tensor, np.ndarray, List[float], None] = None,
        audio_ids: Union[List[str], np.ndarray, None] = None,
    ):
        """Computes MOS for all audios in the temporal directory.
           If audios and audio_fs are not None, it compute MOS for these input audios.

        Arguments:
          audios: List of audio np.ndarray or torch.Tensor
          audio_fs: List of audios sample freq
          audio_ids: List of audio ids, if None, it uses integers from 0 to num_audios-1
        """

        return self.compute_mos(audios, audio_fs, audio_ids)
