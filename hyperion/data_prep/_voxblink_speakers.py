"""Read optional speaker identity resources for the VoxBlink preparers."""

import csv
import logging
import re
from pathlib import Path

CORPUS_ID = "voxblink"
_SPEAKER_ID = re.compile(rf"{CORPUS_ID}-id[0-9]+")


def load_speaker_map(path: Path) -> dict[str, str]:
    """Read a flat mapping from released speaker IDs to canonical IDs.

    Args:
        path: Optional CSV with ``speaker`` and ``canonical_speaker`` columns.

    Returns:
        The alias-to-canonical mapping, or an empty mapping if unavailable.
    """
    try:
        stream = path.open(encoding="utf-8", newline="")
    except FileNotFoundError:
        logging.warning("VoxBlink speaker map is missing: %s", path)
        return {}

    aliases = {}
    with stream:
        reader = csv.DictReader(stream)
        if not {"speaker", "canonical_speaker"}.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"Expected speaker and canonical_speaker columns in {path}"
            )
        for row in reader:
            speaker = row["speaker"] or ""
            canonical = row["canonical_speaker"] or ""
            if not _SPEAKER_ID.fullmatch(speaker) or not _SPEAKER_ID.fullmatch(
                canonical
            ):
                raise ValueError(
                    f"Invalid VoxBlink speaker ID in {path}:{reader.line_num}"
                )
            if speaker in aliases and aliases[speaker] != canonical:
                raise ValueError(f"Conflicting canonical IDs for {speaker} in {path}")
            aliases[speaker] = canonical

    aliases = {
        speaker: canonical
        for speaker, canonical in aliases.items()
        if speaker != canonical
    }
    chained = aliases.keys() & aliases.values()
    if chained:
        raise ValueError(
            f"Expected direct canonical IDs in {path}: {sorted(chained)[:5]}"
        )
    logging.info("Loaded %d VoxBlink speaker aliases from %s", len(aliases), path)
    return aliases


def load_speaker_exclusions(path: Path) -> set[str]:
    """Read the optional list of VoxBlink2 IDs suspected of overlapping VB1.

    Args:
        path: Text file with one prepared speaker ID per line.

    Returns:
        Speaker IDs to exclude, or an empty set if the file is unavailable.
    """
    try:
        stream = path.open(encoding="utf-8")
    except FileNotFoundError:
        logging.warning("VoxBlink speaker exclusion list is missing: %s", path)
        return set()

    with stream:
        speakers = {line.strip() for line in stream if line.strip()}
    invalid = sorted(
        speaker for speaker in speakers if not _SPEAKER_ID.fullmatch(speaker)
    )
    if invalid:
        raise ValueError(f"Invalid VoxBlink speaker IDs in {path}: {invalid[:5]}")
    logging.info("Loaded %d VoxBlink speaker exclusions from %s", len(speakers), path)
    return speakers
