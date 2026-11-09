"""Ukrainian rendering of explicitly marked Polish złoty amounts."""

from hyperion.text_norm.ukrainian_number_normalizer import (
    UkrainianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.ukrainian_text_normalizer import UkrainianTextNormalizer


def test_ukrainian_renders_explicit_pln_amounts_with_agreement() -> None:
    normalize = UkrainianDigitsToWordsNumberNormalizer()
    examples = {
        "PLN 1": "один польський злотий",
        "2 zł": "два польські злоті",
        "PLN 5": "п'ять польських злотих",
        "PLN 21": "двадцять один польський злотий",
        "PLN 22": "двадцять два польські злоті",
        "PLN 1,01": "один польський злотий один грош",
        "PLN 2,02": "два польські злоті два гроші",
        "PLN 5,05": "п'ять польських злотих п'ять грошів",
        "PLN 0,50": "нуль польських злотих п'ятдесят грошів",
        "−PLN 1,01": "мінус один польський злотий один грош",
        "+PLN 2,02": "плюс два польські злоті два гроші",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_ukrainian_preserves_unsupported_pln_amounts() -> None:
    normalize = UkrainianDigitsToWordsNumberNormalizer()
    for source in (
        "PLN 01,50",
        "PLN 1,005",
        "PLN 1.50",
        "PLN 1,50,00",
        "PLN 1000000000000",
    ):
        assert normalize(source) == source
    assert normalize("PLN +1") == "плюс один польський злотий"


def test_ukrainian_text_pipeline_keeps_local_currency_name() -> None:
    assert UkrainianTextNormalizer()("Ціна: 2,50 zł.") == (
        "ціна два польські злоті пятдесят грошів"
    )
