"""Tests for sourced Haitian Creole currency number readings."""

from hyperion.text_norm.haitian_creole_number_normalizer import (
    HaitianCreoleDigitsToWordsNumberNormalizer,
)


def test_haitian_creole_explicit_gourde_and_usd_amounts() -> None:
    normalize = HaitianCreoleDigitsToWordsNumberNormalizer()
    assert normalize("HTG 25") == "vennsenk goud"
    assert normalize("1 HTG") == "yon goud"
    assert normalize("HTG 1.25") == "yon goud ak vennsenk santim"
    assert normalize("0.05 HTG") == "zewo goud ak senk santim"
    assert normalize("USD 300.25") == (
        "twa san dola ameriken ak vennsenk santim ameriken"
    )
    assert normalize("300.25 USD") == (
        "twa san dola ameriken ak vennsenk santim ameriken"
    )
    assert normalize("−USD 300.25") == (
        "mwens twa san dola ameriken ak vennsenk santim ameriken"
    )


def test_haitian_gourde_symbol_requires_haiti_locale() -> None:
    from hyperion.text_norm.haitian_creole_text_normalizer import (
        HaitianCreoleTextNormalizer,
    )
    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    normalize = HaitianCreoleDigitsToWordsNumberNormalizer(currency_locale="hat-HTI")
    assert normalize("G 1.25") == "yon goud ak vennsenk santim"
    assert normalize("1.25 G") == "yon goud ak vennsenk santim"
    assert normalize("-G 2.05") == "mwens de goud ak senk santim"
    assert normalize("G 1.5") == "G 1.5"
    assert HaitianCreoleDigitsToWordsNumberNormalizer()("G 1.25") == "G 1.25"

    text_normalizer = HaitianCreoleTextNormalizer(currency_locale="hat-HTI")
    assert text_normalizer("Pri a se G 1.25.") == (
        "pri a se yon goud ak vennsenk santim"
    )
    factory_normalizer = TextNormalizerFactory.create("hat", dialect="hat-HTI")
    assert factory_normalizer("Pri a se G 1.25.") == (
        "pri a se yon goud ak vennsenk santim"
    )


def test_haitian_creole_preserves_ambiguous_or_unsupported_amounts() -> None:
    normalize = HaitianCreoleDigitsToWordsNumberNormalizer()
    for text in (
        "$300.25",
        "USD 300.250",
        "HTG 1,234.56",
        "HTG 001.25",
        "USD -300.25",
    ):
        assert normalize(text) == text


def test_haitian_creole_currency_text_pipeline_preserves_unsupported_amounts() -> None:
    from hyperion.text_norm.haitian_creole_text_normalizer import (
        HaitianCreoleTextNormalizer,
    )

    normalize = HaitianCreoleTextNormalizer()
    assert normalize("Sa koute 300.25 USD.") == (
        "sa koute twa san dola ameriken ak vennsenk santim ameriken"
    )
    assert normalize("Sa koute HTG 1.25.") == "sa koute yon goud ak vennsenk santim"
    assert normalize("Sa koute USD 300.250.") == "sa koute usd 300.250"
    assert normalize("Pri a se $300.25.") == "pri a se $300.25"


def test_haitian_creole_decimals_signs_and_percentages() -> None:
    normalize = HaitianCreoleDigitsToWordsNumberNormalizer()
    examples = {
        "1.2": "en pwen desimal de",
        "1,2": "en pwen desimal de",
        "0.05": "zewo pwen desimal zewo senk",
        "-2.5": "mwens de pwen desimal senk",
        "−2,5": "mwens de pwen desimal senk",
        "10%": "dis pousan",
        "21.5%": "venteyen pwen desimal senk pousan",
        "−2.5%": "mwens de pwen desimal senk pousan",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
    assert normalize("+2.5") == "plis de pwen desimal senk"
    assert normalize("+USD 300.25") == (
        "plis twa san dola ameriken ak vennsenk santim ameriken"
    )

    for unsupported in (
        "1,234",
        "1.234",
        "0,215%",
        "1.1234567890123456789",
        "2024-01-02",
        "12:30",
    ):
        assert normalize(unsupported) == unsupported


def test_haitian_creole_scientific_notation_uses_sourced_math_terms() -> None:
    normalize = HaitianCreoleDigitsToWordsNumberNormalizer()
    examples = {
        "1e3": "en miltipliye pa dis ak ekspozan twa",
        "1.25e-4": ("en pwen desimal de senk miltipliye pa dis ak ekspozan mwens kat"),
        "−3,00×10^+2": (
            "mwens twa pwen desimal zewo zewo miltipliye pa dis ak ekspozan plis de"
        ),
        "+2e+1": "plis de miltipliye pa dis ak ekspozan plis en",
        "١,٢e٣": "en pwen desimal de miltipliye pa dis ak ekspozan twa",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "0e3",
        "10e3",
        "1.2e",
        "1.2e3.4",
        "1.2e3%",
        "USD 1e3",
        "1e9999999999999",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    from hyperion.text_norm.haitian_creole_text_normalizer import (
        HaitianCreoleTextNormalizer,
    )

    assert HaitianCreoleTextNormalizer()("Rezilta a se 1,5×10^-3.") == (
        "rezilta a se en pwen desimal senk miltipliye pa dis ak ekspozan " "mwens twa"
    )


def test_haitian_creole_rich_numbers_in_text_pipeline() -> None:
    from hyperion.text_norm.haitian_creole_text_normalizer import (
        HaitianCreoleTextNormalizer,
    )

    normalize = HaitianCreoleTextNormalizer()
    assert normalize("Tanperati a se -2,5 degre, epi 10%.") == (
        "tanperati a se mwens de pwen desimal senk degre epi dis pousan"
    )
    assert normalize("1,234 se yon valè ki pa klè.") == ("1,234 se yon valè ki pa klè")
