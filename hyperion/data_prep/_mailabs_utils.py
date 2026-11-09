"""Shared ID and partition helpers for M-AILABS and MLAAD."""

import hashlib
from pathlib import PurePosixPath
from typing import Optional, Tuple
from urllib.parse import quote


def encode_mailabs_id_part(value: str) -> str:
    """Percent-encode a source ID component using MLAAD's convention."""
    return quote(value, safe="-_.~")


def speaker_from_mailabs_path(
    source_utterance_id: str,
) -> Tuple[Optional[str], Optional[str]]:
    """Return the canonical speaker and gender encoded by a M-AILABS path.

    Both the regular ``<locale>/by_book/...`` and French
    ``<locale>/...`` layouts are supported. Mixed-reader books have no single
    speaker identity and return ``(None, None)``.
    """
    parts = PurePosixPath(source_utterance_id).parts
    if not parts:
        return None, None
    locale = parts[0].lower()
    source_parts = parts[1:]
    if source_parts and source_parts[0] == "by_book":
        source_parts = source_parts[1:]
    if len(source_parts) < 2:
        return None, None

    gender_source, speaker_source = source_parts[:2]
    gender = {"female": "f", "male": "m"}.get(gender_source.lower())
    if gender is None:
        return None, None
    speaker = "mailabs-{}-{}-{}".format(
        encode_mailabs_id_part(locale),
        gender,
        encode_mailabs_id_part(speaker_source.lower()),
    )
    return speaker, gender


def split_mailabs_source(
    source_utterance_id: str,
    seed: int,
    train_fraction: float,
    dev_fraction: float,
) -> str:
    """Assign a source utterance to a stable custom train/dev/eval partition."""
    payload = f"{seed}\0{source_utterance_id}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64
    if bucket < train_fraction:
        return "train"
    if bucket < train_fraction + dev_fraction:
        return "dev"
    return "eval"
