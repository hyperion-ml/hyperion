"""Sourced Gujarati readings for explicit Pakistani-rupee amounts."""

from hyperion.text_norm.gujarati_number_normalizer import (
    GujaratiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.gujarati_text_normalizer import GujaratiTextNormalizer


def test_gujarati_explicit_pkr_amounts() -> None:
    """Render Gujarati rupee and paisa using independently sourced rules.

    The State Bank of Pakistan defines the rupee as 100 paisa; IBM's Gujarati
    currency data provides the local rupee and paisa terms, and Gujarati
    amount examples demonstrate writing a rupee amount with paise.
    """
    normalize = GujaratiDigitsToWordsNumberNormalizer()
    examples = {
        "PKR 0": "શૂન્ય પાકિસ્તાની રૂપિયા",
        "PKR 1": "એક પાકિસ્તાની રૂપિયો",
        "PKR 2": "બે પાકિસ્તાની રૂપિયા",
        "PKR 1.50": "એક પાકિસ્તાની રૂપિયો પચાસ પૈસા",
        "PKR 2.05": "બે પાકિસ્તાની રૂપિયા પાંચ પૈસા",
        "PKR 0.50": "શૂન્ય પાકિસ્તાની રૂપિયા પચાસ પૈસા",
        "−PKR 1.01": "ઋણ એક પાકિસ્તાની રૂપિયો એક પૈસા",
        "−PKR 25": "ઋણ પચ્ચીસ પાકિસ્તાની રૂપિયા",
        "PKR 1,23,456": "લાખ તેવીસ હજાર ચારસો છપ્પન પાકિસ્તાની રૂપિયા",
        "PKR ૨": "બે પાકિસ્તાની રૂપિયા",
        "PKR ૧.૫૦": "એક પાકિસ્તાની રૂપિયો પચાસ પૈસા",
        "₹2": "બે રૂપિયા",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_gujarati_pkr_preserves_ambiguous_or_unsupported_forms() -> None:
    """Leave ambiguous symbols, malformed values, and identifiers intact."""
    normalize = GujaratiDigitsToWordsNumberNormalizer()
    for source in (
        "Rs 2",
        "PKR 1.005",
        "PKR 123,456",
        "PKR 01",
    ):
        assert normalize(source) == source, source
    assert normalize("+PKR 2") == "ધન બે પાકિસ્તાની રૂપિયા"


def test_gujarati_dedicated_rupee_sign_marks_inr() -> None:
    """Expand the Unicode Gujarati rupee sign as an explicit INR marker."""
    normalize = GujaratiDigitsToWordsNumberNormalizer()
    assert normalize("૱1.50") == "એક રૂપિયો પચાસ પૈસા"


def test_gujarati_text_normalizer_expands_pkr_amounts() -> None:
    """Keep explicit PKR wording through Gujarati transcript normalization."""
    normalize = GujaratiTextNormalizer()
    assert normalize("ખર્ચ: PKR 2.") == "ખર્ચ બે પાકિસ્તાની રૂપિયા"
    assert normalize("ખર્ચ: PKR 1.50.") == ("ખર્ચ એક પાકિસ્તાની રૂપિયો પચાસ પૈસા")
