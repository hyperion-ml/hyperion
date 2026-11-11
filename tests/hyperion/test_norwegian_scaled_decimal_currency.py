"""Norwegian decimal coefficients in explicitly marked scaled NOK amounts."""

from hyperion.text_norm.norwegian_number_normalizer import (
    NorwegianDigitsToWordsNumberNormalizer,
)


def test_scaled_decimal_nok_amounts_render_exact_whole_kroner() -> None:
    normalize = NorwegianDigitsToWordsNumberNormalizer("nob")

    # Statistics Norway attests ``1,5 millioner kroner``; E24 attests
    # ``1,234 milliarder kroner``. The renderer expands each exact value to
    # cardinals and preserves the explicit currency identity.
    assert normalize("NOK 1,5 millioner") == ("en million fem hundre tusen kroner")
    assert normalize("1,5 millioner NOK") == "en million fem hundre tusen kroner"
    assert normalize("NOK 1,234 milliarder") == (
        "en milliard to hundre og trettifire millioner kroner"
    )
    assert normalize("−NOK 1,5 million") == ("minus en million fem hundre tusen kroner")
    assert normalize("NOK 0,000001 million") == "én krone"


def test_scaled_decimal_nok_preserves_inexact_or_out_of_range_amounts() -> None:
    normalize = NorwegianDigitsToWordsNumberNormalizer("nob")

    assert normalize("NOK 1,0000001 million") == "NOK 1,0000001 million"
    assert normalize("NOK 1000000 million") == "NOK 1000000 million"
    assert normalize("kr 1,5 millioner") == "kr 1,5 millioner"


def test_scaled_decimal_nok_uses_configured_norwegian_standard() -> None:
    normalize = NorwegianDigitsToWordsNumberNormalizer("nno")

    assert normalize("NOK 1,5 millionar") == ("ein million fem hundre tusen kroner")


def test_norwegian_text_pipeline_expands_scaled_decimal_nok() -> None:
    from hyperion.text_norm.norwegian_text_normalizer import (
        NnoTextNormalizer,
        NobTextNormalizer,
    )

    assert NobTextNormalizer()("Budsjettet er NOK 1,5 millioner.") == (
        "budsjettet er en million fem hundre tusen kroner"
    )
    assert NnoTextNormalizer()("Budsjettet er NOK 1,5 millionar.") == (
        "budsjettet er ein million fem hundre tusen kroner"
    )
