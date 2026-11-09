"""Pashto Pakistani rupee decimal normalization."""

from hyperion.text_norm.pashto_number_normalizer import (
    PashtoDigitsToWordsNumberNormalizer,
)


def test_pashto_pkr_decimals_use_rupees_and_paisa():
    normalize = PashtoDigitsToWordsNumberNormalizer()
    examples = {
        "PKR 12.50": "دولس روپۍ او پنځوس پيسې",
        "PKR 12.5": "دولس روپۍ او پنځوس پيسې",
        "PKR 1.01": "يوه روپۍ او يوه پيسه",
        "PKR 0.50": "صفر روپۍ او پنځوس پيسې",
        "55.10 PKR": "پنځه پنځوس روپۍ او لس پيسې",
        "-PKR 2.05": "منفي دوه روپۍ او پنځه پيسې",
        "PKR 12": "دولس روپۍ",
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected, expression


def test_pashto_pkr_unsupported_decimals_remain_unchanged():
    normalize = PashtoDigitsToWordsNumberNormalizer()
    for expression in (
        "PKR 1.234",
        "PKR 01.50",
        "PKR 1,50",
        "PKR 1e3",
    ):
        assert normalize(expression) == expression
    assert normalize("2024-01-02") == "2024-01-02"
