"""Source-backed South African rand handling in Shona number normalization."""

from hyperion.text_norm.shona_number_normalizer import (
    ShonaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.shona_text_normalizer import ShonaTextNormalizer


def test_shona_expands_only_validated_zar_amounts() -> None:
    """Use CLDR and independent Shona currency grammar for 1 and 2 rand."""
    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "ZAR 1": "randi rimwe",
        "1 ZAR": "randi rimwe",
        "ZAR 2": "marandi maviri",
        "2 ZAR": "marandi maviri",
        "−ZAR 2": "mainasi marandi maviri",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    # The available Shona source validates local rand agreement only for 1 and
    # 2. Other amounts retain the explicit ISO code; sourced Shona decimal
    # readings preserve both fractional digits without inventing cent wording.
    for source, expected in {
        "ZAR 1.50": "motsi chimiso shanu ziro ZAR",
        "0.50 ZAR": "ziro chimiso shanu ziro ZAR",
        "−ZAR 2.05": "mainasi piri chimiso ziro shanu ZAR",
    }.items():
        assert normalize(source) == expected

    # Preserve malformed amounts, unsupported precision, and the ambiguous R
    # symbol.
    for source in (
        "ZAR 0",
        "ZAR 3",
        "ZAR 01",
        "ZAR 01.50",
        "ZAR 1.005",
        "ZAR 1,50",
        "+ZAR 1",
        "-ZAR -1",
        "R 1",
        "R 1.50",
    ):
        assert normalize(source) == source

    assert ShonaTextNormalizer()("Mutengo: ZAR 2.") == "mutengo marandi maviri"
    assert ShonaTextNormalizer()("Mutengo: ZAR 2.50.") == (
        "mutengo piri chimiso shanu ziro ZAR"
    )
