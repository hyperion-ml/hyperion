"""Recording-level evidence for vocoder and neural audio codec use.

A named vocoder can be integrated into a model or a codec decoder. A codec's
GAN training alone does not identify it as a vocoder. Defaults describe the
published synthesis path; recording-specific processing takes precedence.

Sources for the architecture defaults:
    https://arxiv.org/html/1911.01601
    https://www.isca-archive.org/vccbc_2020/yi20_vccbc.pdf
    https://raw.githubusercontent.com/coqui-ai/TTS/dev/TTS/.models.json
    https://raw.githubusercontent.com/coqui-ai/TTS/dev/TTS/tts/models/vits.py
    https://raw.githubusercontent.com/coqui-ai/TTS/dev/TTS/tts/models/xtts.py
    https://arxiv.org/html/2406.05370v1
    https://ojs.aaai.org/index.php/AAAI/article/download/26488/26260
    https://arxiv.org/pdf/2501.08238
    https://github.com/SWivid/F5-TTS
    https://huggingface.co/HKUSTAudio/xcodec2/blob/main/modeling_xcodec2.py
"""

from typing import Dict, Optional, Union

import pandas as pd

from ..utils import ClassInfo, SegmentSet

# These conventional models synthesize acoustic features with a waveform
# generator, including integrated generators in VITS/YourTTS/XTTS/MMS-TTS.
# VAE_VC is deliberately absent: A05 uses WORLD and A17 waveform filtering.
_VOCODER_MODELS = (
    "frame_selection_VC",
    "spectral_slope_shift_VC",
    "HTS",
    "joint_density_GMM_VC",
    "KPLS_VC",
    "tensor_based_VC",
    "SAR_VAE_TTS",
    "Merlin",
    "Tacotron2",
    "ASR_feature_LSTM_VC",
    "LSTM_TTS",
    "LSTM_duration_F0",
    "i_vector_PLDA_VC",
    "SAR_TTS",
    "VQ_VAE_VC",
    "ADAGAN_VC",
    "PPG_CBHG_VC",
    "AutoVC",
    "CycleVAE",
    "ASR_Tacotron_VC",
    "PPG_Tacotron_VC",
    "NAUTILUS",
    "Transformer_VC",
    "ASR_TransformerTTS_VC",
    "CycleGAN_VC",
    "Parrotron",
    "DNN_DMDN_VC",
    "PPG_IAF_VC",
    "Tacotron_VC",
    "VTLN_spectral_differential_VC",
    "one_shot_VC",
    "Cotatron",
    "PPG_Transformer_VC",
    "StarGAN_VC",
    "CNN-VAE+CycleGAN",
    "StarGAN-ZSVC",
    "ToucanTTS",
    "YourTTS",
    "in_house_ASR_based",
    "DiffVC",
    "XTTS-v2",
    "ZMM-TTS",
    "in_house_PPG_based",
    "FastPitch",
    "Glow-TTS",
    "Grad-TTS",
    "VITS",
    "MatchaTTS",
    "PFlowTTS",
    "StyleTTS2",
    "PromptTTS2",
    "VoiceBox",
    "BVAE-TTS",
    "TransformerTTS",
    "Capacitron",
    "E2-TTS",
    "F5-TTS",
    "IndicF5",
    "Jenny",
    "Kokoro",
    "MMS-TTS",
    "MeloTTS",
    "NeuralHMM",
    "OpenVoiceV2",
    "OptiSpeech",
    "Overflow",
    "SpeechT5",
    "SpeedySpeech",
    "Tacotron",
    "Tortoise",
    "XTTS-v1",
    "ZipVoice",
)
# Quantized waveform decoders without an additional identified vocoder in
# their canonical implementation. A decoder replacement overrides these defaults.
_CODEC_MODELS = (
    "AudioGen",
    "Bark",
    "ELLA-V",
    "GPST",
    "FlashSpeech",
    "Indri-TTS-0.1",
    "Nari Dia-1.6B",
    "NaturalSpeech3",
    "Orpheus-TTS",
    "Parler-TTS",
    "RALL-E",
    "SpeechX",
    "TacoLM",
    "UniAudio",
    "VALL-E",
    "Veena",
    "VioLA",
    "Spark-TTS",
    "ZonosTTS",
    "sesame_csm",
)
MODEL_COMPONENT_USAGE = {
    **{name: ("Y", "N") for name in _VOCODER_MODELS},
    **{name: ("N", "Y") for name in _CODEC_MODELS},
    **{
        name: ("Y", "Y")
        for name in (
            "CLaM-TTS",
            "MaskGCT",
            "Mars5",
            "WhisperSpeech",
            "Llasa",
            "VALL-E 2",
            "MQTTS",
            "Metavoice-1B",
        )
    },
    **{
        name: ("N", "N")
        for name in (
            "MaryTTS",
            "unit_selection",
            "GMM_UBM_VC",
            "moment_matching_VC",
            "sprocket",
        )
    },
    # Codec presence is established; do not infer the absence of an integrated
    # vocoder without identifying the particular implementation/decoder.
    **{
        name: (None, "Y")
        for name in (
            "Delay",
            "Multi-scale Transformer",
            "NaturalSpeech2",
            "SimpleSpeech1",
            "SimpleSpeech2",
            "USLM",
            "VALL-E X",
            "VALL-E-S",
            "VALL-E-T",
            "FishTTS",
            "Openaudio-S1-Mini",
            "MegaTTS3",
        )
    },
    "VAE_VC": (None, "N"),
    # Source DF protocol identifies an autoregressive neural vocoder for N17.
    "two_stage_DNN_VC": ("Y", "N"),
    # S3Gen has a HiFT vocoder. Semantic tokenization does not itself establish
    # use of a neural audio codec in the output path.
    "Chatterbox": ("Y", None),
}

# Only verified decoder families are included. This map is for codec-only
# reconstructions, not for codecs applied after a TTS/VC vocoder.
CODEC_VOCODER_USAGE = {
    "EnCodec": "N",
    "SoundStream": "N",
    "DAC": "N",
    "FACodec": "N",
    "Mimi": "N",
    "SNAC": "N",
    "BiCodec": "N",
    "Vocos": "Y",
    "DAC-Vocos": "Y",
    "Mel-VAE": "Y",
}

FlagDefault = Optional[Union[str, pd.Series]]


def _flags(values: pd.Series, column: str) -> pd.Series:
    """Normalize nullable flag values and reject unsupported labels.

    Args:
        values: Flag values indexed by segment ID.
        column: Column name for diagnostic messages.

    Returns:
        Nullable Y/N flags with the original index.
    """
    normalized = (
        values.astype("string")
        .str.strip()
        .str.upper()
        .replace({"": pd.NA, "TRUE": "Y", "FALSE": "N"})
    )
    invalid = normalized.notna() & ~normalized.isin(["Y", "N"])
    if invalid.any():
        examples = normalized.loc[invalid].head().to_dict()
        raise ValueError(f"Invalid {column} flags (segment ID: value): {examples}")
    return normalized


def add_component_usage(
    segments: SegmentSet,
    vocoder_default: FlagDefault = None,
    neural_codec_default: FlagDefault = None,
    known_originals: Optional[pd.Series] = None,
) -> Dict[str, ClassInfo]:
    """Add recording-level usage flags and return their nonempty class tables.

    Existing explicit flags and positive evidence are checked for conflicts.
    Known names and positive resynthesis flags establish use; negative resynthesis
    flags never establish absence. Verified originals receive N/N. Recording
    evidence overrides synthesis defaults, including later codec processing.
    Unknowns remain empty, and both columns are always retained.

    Args:
        segments: Segment manifest to update in place.
        vocoder_default: Dataset/attack-specific fallback, scalar or indexed series.
        neural_codec_default: Dataset/attack-specific codec fallback.
        known_originals: Mask identifying documented original, unprocessed audio.

    Returns:
        Class tables for flags with at least one known value.
    """
    frame = segments.df
    model = frame.get("acoustic_system", pd.Series(pd.NA, index=frame.index))
    originals = (
        known_originals.reindex(frame.index)
        .astype("boolean")
        .fillna(False)
        .astype(bool)
        if known_originals is not None
        else pd.Series(False, index=frame.index)
    )
    results = {}
    classes = {}
    for pos, (column, name_column, resynth_column, fallback) in enumerate(
        (
            ("vocoder_used", "vocoder", "vocoder_resynth", vocoder_default),
            (
                "neural_codec_used",
                "neural_codec_type",
                "neural_codec_resynth",
                neural_codec_default,
            ),
        )
    ):
        explicit = _flags(
            frame.get(column, pd.Series(pd.NA, index=frame.index)), column
        )
        positive = pd.Series(False, index=frame.index)
        if name_column in frame:
            names = frame[name_column].astype("string").str.strip().str.lower()
            positive |= names.notna() & ~names.isin(
                [
                    "",
                    "unknown",
                    "unknown_codec",
                    "n/a",
                    "none",
                    "human",
                    "bonafide",
                    "waveform_concatenation",
                    "waveform-concatenation",
                ]
            )
        if resynth_column in frame:
            positive |= (
                _flags(frame[resynth_column], resynth_column).eq("Y").fillna(False)
            )
        conflict = (positive & (explicit.eq("N").fillna(False) | originals)) | (
            originals & explicit.eq("Y").fillna(False)
        )
        if conflict.any():
            ids = frame.loc[conflict, "id"].head().tolist()
            raise ValueError(
                f"Conflicting {column} evidence for recordings {ids}: "
                f"check explicit flags, {name_column}, {resynth_column}, and original status"
            )
        defaults = model.map(
            {name: flags[pos] for name, flags in MODEL_COMPONENT_USAGE.items()}
        ).astype("string")
        if fallback is not None:
            supplied = (
                fallback.reindex(frame.index)
                if isinstance(fallback, pd.Series)
                else pd.Series(fallback, index=frame.index)
            )
            defaults = _flags(supplied, column).combine_first(defaults)
        values = explicit.copy()
        values.loc[positive] = "Y"
        values.loc[originals] = "N"
        values = values.fillna(defaults)
        results[column] = values
        labels = sorted(values.dropna().unique())
        if labels:
            classes[column] = ClassInfo(pd.DataFrame({"id": labels}))
    for column, values in results.items():
        segments[column] = values
    return classes
