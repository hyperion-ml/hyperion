"""Regression tests for shared Unicode text normalization."""

import importlib
import inspect
import pkgutil
import unicodedata

import pytest

import hyperion.text_norm
from hyperion.text_norm import (
    AfrikaansTextNormalizer,
    AlbanianTextNormalizer,
    ArabicTextNormalizer,
    ArmenianTextNormalizer,
    BasicTextNormalizer,
    BasqueTextNormalizer,
    BelarusianTextNormalizer,
    BosnianTextNormalizer,
    BretonTextNormalizer,
    BulgarianTextNormalizer,
    CatalanTextNormalizer,
    ChineseTextNormalizer,
    CroatianTextNormalizer,
    CzechTextNormalizer,
    DanishTextNormalizer,
    DutchTextNormalizer,
    FaroeseTextNormalizer,
    FinnishTextNormalizer,
    FrenchTextNormalizer,
    GalicianTextNormalizer,
    GeorgianTextNormalizer,
    GermanTextNormalizer,
    GreekTextNormalizer,
    GujaratiTextNormalizer,
    HaitianCreoleTextNormalizer,
    HawaiianTextNormalizer,
    HebrewTextNormalizer,
    HungarianTextNormalizer,
    IndonesianTextNormalizer,
    ItalianTextNormalizer,
    JapaneseTextNormalizer,
    KannadaTextNormalizer,
    KhmerTextNormalizer,
    LaoTextNormalizer,
    LatinTextNormalizer,
    MalagasyTextNormalizer,
    MalayTextNormalizer,
    MalteseTextNormalizer,
    MaoriTextNormalizer,
    MarathiTextNormalizer,
    MongolianTextNormalizer,
    NorwegianTextNormalizer,
    OccitanTextNormalizer,
    PersianTextNormalizer,
    PolishTextNormalizer,
    PortugueseTextNormalizer,
    PunjabiTextNormalizer,
    RomanianTextNormalizer,
    RussianTextNormalizer,
    SerbianTextNormalizer,
    ShonaTextNormalizer,
    SindhiTextNormalizer,
    SinhalaTextNormalizer,
    SlovenianTextNormalizer,
    SomaliTextNormalizer,
    SpanishTextNormalizer,
    SwahiliTextNormalizer,
    SwedishTextNormalizer,
    TagalogTextNormalizer,
    TajikTextNormalizer,
    TamilTextNormalizer,
    TextNormalizerFactory,
    ThaiTextNormalizer,
    TurkishTextNormalizer,
    UkrainianTextNormalizer,
    UrduTextNormalizer,
    UzbekTextNormalizer,
    VietnameseTextNormalizer,
    YiddishTextNormalizer,
    YorubaTextNormalizer,
)
from hyperion.text_norm.base_number_normalizer import BaseNumberNormalizer


def _assert_sourced_number_examples(
    normalize: BaseNumberNormalizer, examples: dict[str | int, str]
) -> None:
    """Check independently sourced examples in both normalization directions.

    Args:
        normalize: Configured number-to-words normalizer used by the test.
        examples: Mapping from integer strings to sourced canonical word forms.

    Returns:
        None.
    """
    reverse_class = type(normalize)
    module = importlib.import_module(reverse_class.__module__)
    forward_class = getattr(
        module,
        reverse_class.__name__.replace(
            "DigitsToWordsNumberNormalizer", "WordToDigitsNumberNormalizer"
        ),
    )
    kwargs = {}
    for name in inspect.signature(reverse_class.__init__).parameters:
        if name != "self" and hasattr(normalize, name):
            kwargs[name] = getattr(normalize, name)
    forward = forward_class(**kwargs)
    for numeral, words in examples.items():
        numeral = str(numeral)
        assert normalize(numeral) == words
        if reverse_class.__name__ == "HebrewDigitsToWordsNumberNormalizer":
            # Bare units 1–9 and forms above 99 remain unchanged; the
            # source-backed forward grammar handles zero, teens, and tens.
            value = int(numeral)
            expected = words if 1 <= value <= 9 or value > 99 else numeral
            assert forward(words) == expected
            continue
        max_value = getattr(forward_class, "max_value", None)
        if max_value is not None and int(numeral) > max_value:
            # The reverse renderer may intentionally cover a larger range
            # than the independently validated forward parser.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "SanskritDigitsToWordsNumberNormalizer"
            and 11 <= int(numeral) <= 19
        ):
            # The cited source marks the canonical spellings as both cardinal
            # and ordinal, so forward normalization must preserve ambiguity.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "KoreanDigitsToWordsNumberNormalizer"
            and numeral == "1"
        ):
            # Bare 일 has common nonnumeric dictionary senses; the forward
            # parser converts it only in supported counter contexts.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__
            in {
                "CatalanDigitsToWordsNumberNormalizer",
                "AlbanianDigitsToWordsNumberNormalizer",
                "AzerbaijaniDigitsToWordsNumberNormalizer",
                "DanishDigitsToWordsNumberNormalizer",
                "EstonianDigitsToWordsNumberNormalizer",
                "GalicianDigitsToWordsNumberNormalizer",
                "HungarianDigitsToWordsNumberNormalizer",
                "PersianDigitsToWordsNumberNormalizer",
                "SwedishDigitsToWordsNumberNormalizer",
                "TajikDigitsToWordsNumberNormalizer",
                "YorubaDigitsToWordsNumberNormalizer",
                "BretonDigitsToWordsNumberNormalizer",
                "OccitanDigitsToWordsNumberNormalizer",
                "FaroeseDigitsToWordsNumberNormalizer",
                "MalteseDigitsToWordsNumberNormalizer",
                "MalayalamDigitsToWordsNumberNormalizer",
                "SlovakDigitsToWordsNumberNormalizer",
                "UkrainianDigitsToWordsNumberNormalizer",
                "IcelandicDigitsToWordsNumberNormalizer",
                "ArmenianDigitsToWordsNumberNormalizer",
                "HaitianCreoleDigitsToWordsNumberNormalizer",
                "BosnianDigitsToWordsNumberNormalizer",
                "PashtoDigitsToWordsNumberNormalizer",
                "BulgarianDigitsToWordsNumberNormalizer",
                "BasqueDigitsToWordsNumberNormalizer",
                "CroatianDigitsToWordsNumberNormalizer",
                "CzechDigitsToWordsNumberNormalizer",
                "PolishDigitsToWordsNumberNormalizer",
                "GreekDigitsToWordsNumberNormalizer",
                "RussianDigitsToWordsNumberNormalizer",
                "BengaliDigitsToWordsNumberNormalizer",
                "AssameseDigitsToWordsNumberNormalizer",
                "MacedonianDigitsToWordsNumberNormalizer",
                "LithuanianDigitsToWordsNumberNormalizer",
                "LatvianDigitsToWordsNumberNormalizer",
                "TamilDigitsToWordsNumberNormalizer",
                "BashkirDigitsToWordsNumberNormalizer",
                "MongolianDigitsToWordsNumberNormalizer",
                "KazakhDigitsToWordsNumberNormalizer",
                "TatarDigitsToWordsNumberNormalizer",
                "TurkishDigitsToWordsNumberNormalizer",
                "UrduDigitsToWordsNumberNormalizer",
                "KhmerDigitsToWordsNumberNormalizer",
                "KannadaDigitsToWordsNumberNormalizer",
                "SindhiDigitsToWordsNumberNormalizer",
                "AmharicDigitsToWordsNumberNormalizer",
            }
            and numeral == "1"
        ):
            # These standalone forms are ambiguous with ordinary words,
            # articles, or determiners in their respective languages.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "AzerbaijaniDigitsToWordsNumberNormalizer"
            and numeral == "100"
        ):
            # Bare ``yüz`` also means "face" in Azerbaijani.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "TurkishDigitsToWordsNumberNormalizer"
            and numeral == "100"
        ):
            # Bare ``yüz`` also means “face” in Turkish.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "KazakhDigitsToWordsNumberNormalizer"
            and numeral == "100"
        ):
            # Bare ``жүз`` can mean “face” as well as “hundred”.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "TatarDigitsToWordsNumberNormalizer"
            and numeral
            in {
                "5",
                "7",
                "40",
                "100",
            }
        ):
            # Tatarica lists these as potentially nonnumeric outside phrases.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "TurkmenDigitsToWordsNumberNormalizer"
            and numeral
            in {
                "1",
                "100",
            }
        ):
            # Bare ``bir`` is a determiner, and ``ýüz`` also means “face”.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "CroatianDigitsToWordsNumberNormalizer"
            and numeral == "100"
        ):
            # Bare ``sto`` is also an ordinary Croatian noun.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "CzechDigitsToWordsNumberNormalizer"
            and numeral == "100"
        ):
            # Bare ``sto`` is also a Czech count noun.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "BosnianDigitsToWordsNumberNormalizer"
            and numeral == "100"
        ):
            # Bare ``sto`` is also the ordinary noun “table”.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "PolishDigitsToWordsNumberNormalizer"
            and numeral == "100"
        ):
            # Bare ``sto`` can be a noun meaning "hundred".
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "AssameseDigitsToWordsNumberNormalizer"
            and numeral == "9"
        ):
            # Bare ন also functions as a negative prefix in Assamese.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "ShonaDigitsToWordsNumberNormalizer"
            and numeral == "201000"
        ):
            # ``zviuru zana maviri neimwe`` is also parseable as 200,001;
            # retain this ambiguous construction in the forward parser.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "GujaratiDigitsToWordsNumberNormalizer"
            and numeral == "1"
        ):
            # The cited Gujarati grammar also describes એક as an article or
            # individualizer, so the bare form is intentionally preserved.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "HindiDigitsToWordsNumberNormalizer"
            and numeral == "1"
        ):
            # ``एक`` is ambiguous with the indefinite determiner without context.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "NepaliDigitsToWordsNumberNormalizer"
            and numeral == "1"
        ):
            # Bare ``एक`` is ambiguous with the indefinite determiner.
            assert forward(words) == words
            continue
        if (
            reverse_class.__name__ == "SlovenianDigitsToWordsNumberNormalizer"
            and numeral.startswith(("-", "−"))
        ):
            # Signed digit-to-word rendering is supported; the paired
            # word-to-digits parser intentionally remains cardinal-only.
            continue
        expected = str(int(numeral)) if numeral.isdecimal() else forward(numeral)
        assert forward(words) == expected, (reverse_class.__name__, numeral, words)


def test_reverse_renderers_preserve_decomposed_word_digit_boundaries():
    """Combining marks immediately before digits remain part of the word."""
    attached_digits = "a\u030112"
    checked = 0

    for module_info in pkgutil.iter_modules(hyperion.text_norm.__path__):
        if (
            not module_info.name.endswith("_number_normalizer")
            or module_info.name == "base_number_normalizer"
        ):
            continue
        module = importlib.import_module(f"hyperion.text_norm.{module_info.name}")
        reverse_classes = [
            cls
            for cls in vars(module).values()
            if isinstance(cls, type)
            and cls.__module__ == module.__name__
            and cls.__name__.endswith("DigitsToWordsNumberNormalizer")
        ]
        for reverse_class in reverse_classes:
            normalize = reverse_class()
            assert normalize(attached_digits) == attached_digits, reverse_class.__name__
            assert normalize("12") != "12", reverse_class.__name__
            checked += 1

    assert checked == 97


def test_sinhala_cardinals_use_contemporary_standard_forms():
    from hyperion.text_norm.sinhala_number_normalizer import (
        SinhalaDigitsToWordsNumberNormalizer,
    )

    normalize = SinhalaDigitsToWordsNumberNormalizer()
    # Independent examples from the contemporary Sinhala implementation and
    # the University of Colombo speech-text example cited in the inventory.
    examples = {
        "0": "බිංදුව",
        "5": "පහ",
        "18": "දහඅට",
        "20": "විස්ස",
        "35": "තිස් පහ",
        "40": "හතළිහ",
        "99": "අනූ නවය",
        "100": "සියය",
        "101": "එකසිය එක",
        "200": "දෙසිය",
        "350": "තුන්සිය පනහ",
        "1000": "එක් දහස්",
        "2000": "දෙදහස්",
        # The source renderer uses combining forms before scales, rather than
        # the standalone cardinal forms used outside scale expressions.
        "10000": "දස දහස්",
        "11000": "එකොළොස් දහස්",
        "20000": "විසි දහස්",
        "21000": "විසි එක් දහස්",
        "1500": "එක් දහස් පන්සිය",
        "100000": "එක් ලක්ෂ",
        "200000": "දෙලක්ෂ",
        "1000000": "දස ලක්ෂ",
        "2000000": "විසි ලක්ෂ",
        "10000000": "එක් කෝටි",
        "20000000": "දෙකෝටි",
        "1000000000": "බිලියනයක්",
        "2000000000": "බිලියන දෙක",
    }
    _assert_sourced_number_examples(normalize, examples)
    # Sinhala combining marks are part of the neighboring word, so attached
    # digits must not be expanded as a separate token.
    assert normalize("අම්මා12") == "අම්මා12"
    assert normalize("12අම්මා") == "12අම්මා"
    assert normalize("අම්මා 12") == "අම්මා දොළහ"
    assert normalize("100000000000") == "බිලියන එකසිය"
    assert normalize("999999999999") == (
        "බිලියන නවසිය අනූ නවය අනූ නව කෝටි අනූ නව ලක්ෂ " "අනූ නව දහස් නවසිය අනූ නවය"
    )
    assert normalize("1000000000000") == "1000000000000"
    assert SinhalaTextNormalizer()("පොත් 35 ඇත.") == "පොත් තිස් පහ ඇත"


def test_sinhala_text_normalizer_canonicalizes_validated_word_variants():
    normalize = SinhalaTextNormalizer()

    assert normalize("බින්දුව") == "බිංදුව"
    assert normalize("බින්\u200dදුව") == "බිංදුව"
    assert normalize("හතලිහ පොත් සහ නමය පැන්සල්") == ("හතළිහ පොත් සහ නවය පැන්සල්")
    assert normalize("එක පොත") == "එක පොත"
    assert normalize("එක, දෙක") == "එක දෙක"
    assert normalize("එක සහ දෙක") == "එක සහ දෙක"
    assert normalize("දෙක, එක පොත") == "දෙක එක පොත"
    assert normalize("තුන දශම පහ") == "තුන දශම පහ"
    assert normalize("රුපියල් දෙක") == "රුපියල් දෙක"
    assert normalize("13.14 -5 2024-10-22 10000000000") == (
        "දහතුන දශම එක හතර ඍණ පහ 2024-10-22 බිලියන දහය"
    )
    assert normalize("9999999999") == (
        "බිලියන නවය අනූ නව කෝටි අනූ නව ලක්ෂ අනූ නව දහස් නවසිය අනූ නවය"
    )
    assert normalize("LKR 99999999999") == (
        "රුපියල් බිලියන අනූ නවය අනූ නව කෝටි අනූ නව ලක්ෂ " "අනූ නව දහස් නවසිය අනූ නවයයි"
    )


def test_sinhala_digit_to_words_numeric_expressions():
    """Check sourced Sinhala decimal, sign, percentage, and LKR conventions."""
    from hyperion.text_norm.sinhala_number_normalizer import (
        SinhalaDigitsToWordsNumberNormalizer,
    )

    numbers = SinhalaDigitsToWordsNumberNormalizer()
    assert numbers("0.5") == "බිංදුව දශම පහ"
    assert numbers("0.05") == "බිංදුව දශම බිංදුව පහ"
    assert numbers("-5.2") == "ඍණ පහ දශම දෙක"
    assert numbers("50%") == "සියයට පනහ"
    assert numbers("12.5%") == "සියයට දොළහ දශම පහ"
    assert numbers("රු. 1.50") == "රුපියලයි ශත පනහ"
    assert numbers("LKR 2.05") == "රුපියල් දෙකයි ශත පහ"
    assert numbers("100000000000") == "බිලියන එකසිය"
    assert numbers("රු 0.01") == "ශතය"
    assert numbers("−LKR 3.00") == "ඍණ රුපියල් තුනයි"
    assert numbers("+LKR 3.00") == "ධන රුපියල් තුනයි"
    assert numbers("+රු. 0.50") == "ධන ශත පනහ"
    assert numbers("LKR 1.234") == "LKR 1.234"
    assert numbers("1.5×10^4") == "එක දශම පහ ගුණ කළ දහයේ බලය හතර"
    assert numbers("1.2e-3") == "එක දශම දෙක ගුණ කළ දහයේ බලය ඍණ තුන"
    # The Grade 9 government guide uses these coefficient/exponent examples.
    assert numbers("1.2×10^-1") == "එක දශම දෙක ගුණ කළ දහයේ බලය ඍණ එක"
    assert numbers("3.52×10^-2") == ("තුන දශම පහ දෙක ගුණ කළ දහයේ බලය ඍණ දෙක")
    assert numbers("+1.2e+3") == ("ධන එක දශම දෙක ගුණ කළ දහයේ බලය ධන තුන")
    assert numbers("−2×10**+5") == "ඍණ දෙක ගුණ කළ දහයේ බලය ධන පහ"
    assert numbers("10e3") == "10e3"
    assert numbers("0.5e2") == "0.5e2"
    assert numbers("1e+") == "1e+"
    assert numbers("2024-10-22") == "2024-10-22"

    normalize = SinhalaTextNormalizer()
    assert normalize("දුර 1.5×10^4") == ("දුර එක දශම පහ ගුණ කළ දහයේ බලය හතර")
    assert normalize("වට්ටම 50%") == "වට්ටම සියයට පනහ"
    assert normalize("ගාස්තුව රු. 1.50") == "ගාස්තුව රුපියලයි ශත පනහ"
    assert normalize("ගාස්තුව LKR 1.234") == "ගාස්තුව lkr 1.234"
    assert normalize("ගාස්තුව LKR 99999999999") == (
        "ගාස්තුව රුපියල් බිලියන අනූ නවය අනූ නව කෝටි අනූ නව ලක්ෂ "
        "අනූ නව දහස් නවසිය අනූ නවයයි"
    )


def test_occitan_cardinals_follow_classical_languedocian_examples():
    from hyperion.text_norm.occitan_number_normalizer import (
        OccitanDigitsToWordsNumberNormalizer,
        OccitanWordToDigitsNumberNormalizer,
    )

    normalize = OccitanDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zèro",
        "1": "un",
        "2": "dos",
        "6": "sièis",
        "10": "dètz",
        "11": "onze",
        "17": "dètz-e-sèt",
        "18": "dètz-e-uèch",
        "20": "vint",
        "21": "vint-e-un",
        "30": "trenta",
        "40": "quaranta",
        "70": "setanta",
        "80": "ochanta",
        "90": "nonanta",
        "100": "cent",
        "101": "cent un",
        "200": "dos cents",
        "1000": "mila",
        # The Easy Occitan example spaces the final compound, while the
        # Toulouse grammar specifies hyphens below 100; use the latter as the
        # reverse renderer's canonical spelling.
        "1998": "mila nòu cents nonanta-uèch",
        "1000000": "un milion",
        "5000000": "cinc milions",
        "1000000000": "un miliard",
        "6000000000": "sièis miliards",
    }
    _assert_sourced_number_examples(normalize, examples)

    mixed_scale_examples = {
        "1000001": "un milion un",
        "1234567": "un milion dos cents trenta-quatre mila cinc cents seissanta-sèt",
        "1000000001": "un miliard un",
        "999999999999": (
            "nòu cents nonanta-nòu miliards nòu cents nonanta-nòu milions "
            "nòu cents nonanta-nòu mila nòu cents nonanta-nòu"
        ),
    }
    for numeral, words in mixed_scale_examples.items():
        assert normalize(numeral) == words

    assert normalize("1000000000000") == "1000000000000"

    assert normalize("-2") == "mens dos"
    assert normalize("-1000000000") == "mens un miliard"
    assert normalize("1000000000,05") == "un miliard virgula zèro cinc"
    assert normalize("1000000000%") == "un miliard per cent"
    assert normalize("-1,5") == "mens un virgula cinc"
    assert normalize("1.05") == "un virgula zèro cinc"
    assert normalize("20%") == "vint per cent"
    assert normalize("1 234") == "mila dos cents trenta-quatre"
    assert normalize("1,234") == "1,234"
    assert normalize("2e3") == "dos còps dètz a la poténcia tres"
    assert normalize("3,5×10^-2") == (
        "tres virgula cinc còps dètz a la poténcia mens dos"
    )
    assert normalize("+1.05E+4") == (
        "mai un virgula zèro cinc còps dètz a la poténcia mai quatre"
    )
    for unsupported in (
        "0e3",
        "0,5e3",
        "10e3",
        "01e3",
        "1e3%",
        "EUR 1e3",
        "1e9999999999999",
        "1e",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("€1") == "un euro"
    assert normalize("EUR 2,50") == "dos euros e cinquanta centims"
    assert normalize("-€0,05") == "mens zèro euros e cinc centims"
    assert normalize("1 234,50 EUR") == (
        "mila dos cents trenta-quatre euros e cinquanta centims"
    )
    assert normalize("EUR 1,234") == "EUR 1,234"
    assert normalize("$1,50") == "$1,50"
    assert normalize("2024-10-22 1e-6") == (
        "2024-10-22 un còps dètz a la poténcia mens sièis"
    )
    assert normalize("1000001") == "un milion un"
    assert OccitanTextNormalizer()("Ai 21 ans.") == "ai vint e un ans"
    assert OccitanTextNormalizer()("−1,05%") == "mens un virgula zèro cinc per cent"
    assert OccitanTextNormalizer()("Escala 3,5×10^-2.") == (
        "escala tres virgula cinc còps dètz a la poténcia mens dos"
    )
    assert OccitanTextNormalizer()("Coût : 2,50 €") == (
        "coût dos euros e cinquanta centims"
    )

    forward = OccitanWordToDigitsNumberNormalizer()
    assert forward("vint-e-un") == "21"
    assert forward("dos cents") == "200"
    assert forward("mila nòu cents nonanta uèch") == "1998"
    assert forward("un milion") == "1000000"
    assert forward("un amic") == "un amic"
    assert forward("una amiga") == "una amiga"
    assert forward("dos cents cinquanta") == "250"
    assert forward("dos e tres") == "2 e 3"
    assert forward("mila e un") == "mila e un"
    assert forward("cent e un") == "cent e un"
    assert forward("un mila") == "un mila"
    # Toulouse Occitan pluralizes million scales after coefficients above one.
    assert forward("dos milions") == "2000000"
    assert forward("vint-e-un, dos cents") == "21, 200"
    text_normalize = OccitanTextNormalizer()
    assert text_normalize("quatre-vints-dos") == text_normalize("82")
    assert text_normalize("1000001") == "un milion un"


def test_yoruba_cardinals_follow_sourced_standard_forms_and_preserve_tones():
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaDigitsToWordsNumberNormalizer,
        YorubaWordToDigitsNumberNormalizer,
    )

    normalize = YorubaDigitsToWordsNumberNormalizer()
    examples = {
        "0": "òdo",
        "1": "ọ̀kan",
        "2": "èjì",
        "3": "ẹ̀ta",
        "10": "ẹ̀wá",
        "11": "ọ̀kànlá",
        "14": "ẹ̀rìnlá",
        "15": "àrùndínlógún",
        "18": "èjìdínlógún",
        "20": "ogún",
        "21": "ọ̀kànlélógún",
        "25": "ẹ̀ẹ́dọ́gbọ̀n",
        "30": "ọgbọ̀n",
        "35": "àrùndínlógójì",
        "40": "ogójì",
        "50": "àádọ́ta",
        "60": "ọgọ́ta",
        "70": "àádọ́rin",
        "80": "ọgọ́rin",
        "90": "àádọ́rùn-ún",
        "100": "ọgọ́rùn-ún",
        "200": "igba",
        "300": "ọ̀ọ́dúrún",
        "400": "irinwó",
        "600": "ẹgbẹ̀ta",
        "900": "ẹ̀ẹ́dẹ́gbẹ̀rún",
        "1000": "ẹgbẹ̀rún",
        "2000": "ẹgbẹ̀wá",
        "10000": "ẹgbàárùn-ún",
        "20000": "ọ̀kẹ́ kan",
        "100000": "ọ̀kẹ́ márùn-ún",
        "1000000": "àádọ́ta ọ̀kẹ́",
        # Explicit outputs reported in the 2014 computational-model study.
        "182": "ọgọ́sán ó lé méjì",
        "969": "òjìdínlẹ́gbẹ̀rún ó lé mẹ́sàn-án",
        "365": "irinwó ó dín márùndínlógójí",
        "666": "ọ̀tàlélẹgbẹ̀ta ó lé mẹfà",
        "905": "ẹ̀ẹ̀dẹ́gbẹ̀rún ó lé márùn-ún",
        "1247": "òjìlélẹ́gbẹ̀fà ó lé méje",
        "600000": "ọgbọ̀n ọ̀kẹ́",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("ẹgbẹ̀gbẹ̀rún") == "àádọ́ta ọ̀kẹ́"

    # Yoruba is spoken in Benin, whose West African CFA franc is XOF. The
    # currency name and XOF's country association are independently sourced;
    # conversion remains limited to cardinal forms attested in the tables.
    assert normalize("XOF 1") == "franki CFA ìwọ̀orùn Áfríkà kan"
    assert normalize("100 XOF") == "ọgọ́rùn-ún franki CFA ìwọ̀orùn Áfríkà"
    assert normalize("XOF 1.25") == "XOF 1.25"
    assert normalize("XOF 201") == "XOF 201"

    # Forward examples are independently documented in the same number
    # references; these assert phrase recognition rather than renderer round
    # trips, including the additive/subtractive constructions in the study.
    forward = YorubaWordToDigitsNumberNormalizer()
    assert forward("ẹgbẹ̀gbẹ̀rún") == "1000000"
    assert YorubaTextNormalizer()("Ẹgbẹ̀gbẹ̀rún") == "àádọ́ta ọ̀kẹ́"
    # COERLL Chapter 3's 0–100 table explicitly gives ``òdo`` for zero.
    assert forward("òdo") == "0"
    assert forward("ogún") == "20"
    assert forward("àádọ́ta") == "50"
    # Alternate forms documented in the computational analysis: additive
    # 13, the hyphenated subtractive 15, and subtractive 17.
    assert forward("ẹ̀tànlá") == "13"
    assert forward("àrún-úndínlógún") == "15"
    assert forward("ẹ̀tadínlógún") == "17"
    for sourced_variant, value in {
        "aárùnún": "5",
        "eéje": "7",
        "ẹ̀sànán": "9",
        "oókànlá": "11",
        "eéjìlá": "12",
    }.items():
        assert forward(sourced_variant) == value, sourced_variant
    assert forward("ọgọ́sán ó lé méjì") == "182"
    # Every Table 12 model output is included as an independently sourced
    # expression, covering additive, subtractive, and multiplicative forms.
    source_model_examples = {
        "ọgọ́sán ó lé méje": "187",
        "irinwó ó dín márùndínlógójí": "365",
        "ẹgbẹ̀ta ó dín márùn-ún": "595",
        "ọ̀tàlélẹgbẹ̀ta ó lé mẹfà": "666",
        "òjìdínlẹ́gbẹ̀rin": "760",
        "ẹ̀ẹ̀dẹ́gbẹ̀rin ó lé mẹ́tàdínlọ́gọ́rin": "777",
        "ẹgbẹ̀rin ó lé márùndínlógún": "815",
        "òjìlélẹ́gbẹ̀rin": "840",
        "ẹ̀ẹ̀dẹ́gbẹ̀rún ó lé márùn-ún": "905",
        "òjìlélẹ́gbẹ̀fà ó lé méje": "1247",
        "ọgbọ̀n ọ̀kẹ́": "600000",
    }
    for phrase, value in source_model_examples.items():
        assert forward(phrase) == value, phrase
    assert forward("ọ̀tàdínlẹ́gbẹ̀rún ó lé mọkandínlọgbọ̀n") == "969"
    assert forward("Mo rí ogún ọmọ.") == "Mo rí 20 ọmọ."
    # The University of Texas Yorùbá Yé Mi course documents distinct
    # post-nominal cardinal forms in its 1–12 table and sentence examples.
    postnominal_examples = {
        "ọmọ méjì dé": "ọmọ 2 dé",
        "ìwé mẹ́ta ni ó wà lórí tábìlì": "ìwé 3 ni ó wà lórí tábìlì",
        "ìwé mẹ́rin": "ìwé 4",
        "àga márùn-ún": "àga 5",
        "àga mẹ́fà": "àga 6",
        "ọjọ́ méje": "ọjọ́ 7",
        "mẹ́jọ ni mo rí": "8 ni mo rí",
        "akẹ́kọ̀ọ́ mẹ́sàn-án dé": "akẹ́kọ̀ọ́ 9 dé",
        "ẹja mẹ́wàá": "ẹja 10",
        "ìwé mókànlá": "ìwé 11",
        "ìwé méjìlá": "ìwé 12",
        "ìwé mẹ́tàlá": "ìwé 13",
        "ọmọ mẹ́tàdínlógún": "ọmọ 17",
    }
    for phrase, value in postnominal_examples.items():
        assert forward(phrase) == value, phrase
    assert forward("ọ̀kan") == "ọ̀kan"
    assert forward("kan") == "kan"
    # The course gives ``àga kan`` as the post-nominal one form; the same
    # counted-noun construction is used here.
    assert forward("ìwé kan") == "ìwé 1"
    assert forward("ení") == "ení"
    assert forward("odo") == "odo"
    assert normalize("ení odo") == "ení odo"
    assert forward("ogójì àti ẹ̀ta") == "40 àti 3"
    assert forward("ogójì ó lé ẹ̀ta") == "ogójì ó lé ẹ̀ta"
    # Preserve unsupported dates, clock readings, money, and percentage
    # phrases when a cardinal word appears inside them.
    assert forward("ogún Oṣù Ṣẹ́rẹ́") == "ogún Oṣù Ṣẹ́rẹ́"
    assert forward("Oṣù Ṣẹ́rẹ́ ogún") == "Oṣù Ṣẹ́rẹ́ ogún"
    assert forward("aago mẹ́ta ọ̀sán ku ogún ìṣẹ́jú") == (
        "aago mẹ́ta ọ̀sán ku ogún ìṣẹ́jú"
    )
    assert forward("ọgọ́rùn-ún náírà") == "ọgọ́rùn-ún náírà"
    assert forward("ogún ìpín ọgọ́rùn-ún") == "ogún ìpín ọgọ́rùn-ún"
    assert forward("Ẹ gba náírà kan àti àádọ́ta kóbò.") == (
        "Ẹ gba náírà kan àti àádọ́ta kóbò."
    )
    assert forward(unicodedata.normalize("NFD", "àádọ́ta")) == "50"

    assert normalize("101 999999 1.5 -2 2024-10-22") == (
        "101 999999 ọ̀kan ojú dẹ́símà àrún nọ́ḿbà adínsódo èjì 2024-10-22"
    )
    assert normalize("okòó ení") == "ogún ení"
    assert normalize("oókan") == "oókan"
    assert normalize("oókàn") == "oókàn"
    assert normalize("ẹ̀tànlá àti àrún-úndínlógún àti ẹ̀tadínlógún") == (
        "ẹ̀tàlá àti àrùndínlógún àti ẹ̀tàdínlógún"
    )
    assert YorubaTextNormalizer()("oókan") == "oókan"
    assert YorubaTextNormalizer()("Ọ̀kan ni") == "ọ̀kan ni"
    assert YorubaTextNormalizer()("Oókan àti oókan jẹ́ eéjì.") == (
        "ọ̀kan àti ọ̀kan jẹ́ èjì"
    )
    # The source-listed counting-form spelling for 44 canonicalizes through
    # the same forward parser and renderer used for transcript scoring.
    assert YorubaTextNormalizer()("ẹ̀ẹ́rìnlélógójì") == "ẹ̀rìnlélógójì"
    assert normalize("ọ̀tàdínlẹ́gbẹ̀rún ó lé mọkandínlọgbọ̀n") == (
        "òjìdínlẹ́gbẹ̀rún ó lé mẹ́sàn-án"
    )
    assert YorubaTextNormalizer()("Mo rí 20 ọmọ.") == "mo rí ogún ọmọ"
    assert (
        YorubaTextNormalizer()("ọ̀kẹ́ kan ó dín òjìlélọ̀dúnrún ó lé mẹ́sàn-án")
        == "19669"
    )


def test_yoruba_text_normalizer_preserves_aliases_in_unsupported_contexts():
    import unicodedata

    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaDigitsToWordsNumberNormalizer,
    )

    normalize = YorubaTextNormalizer()
    assert normalize("owó eéjì") == "owó eéjì"
    assert normalize("aago eéjì") == "aago eéjì"
    assert normalize("eéjì") == "èjì"

    preserve_punctuation = YorubaTextNormalizer(
        remove_punctuation=False, remove_symbols=False
    )
    assert preserve_punctuation("eéjì / ẹ̀ta") == "eéjì / ẹ̀ta"

    # Keep the direct reverse-normalizer alias behavior for callers that rely
    # on its historical canonicalization option.
    assert YorubaDigitsToWordsNumberNormalizer()("eéjì") == "èjì"
    decomposed_alias = unicodedata.normalize("NFD", "eéjì")
    assert YorubaDigitsToWordsNumberNormalizer()(decomposed_alias) == "èjì"
    # A combining mark belongs to the preceding grapheme and must prevent an
    # alias from matching inside the larger Unicode word.
    assert YorubaDigitsToWordsNumberNormalizer()("a\u0301eéjì") == "a\u0301eéjì"


def test_yoruba_digits_to_words_renders_sourced_decimal_point_conservatively():
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaDigitsToWordsNumberNormalizer,
    )

    normalize = YorubaDigitsToWordsNumberNormalizer()
    assert normalize("1.25") == "ọ̀kan ojú dẹ́símà èjì àrún"
    assert normalize("0.05") == "òdo ojú dẹ́símà òdo àrún"
    assert normalize("20.00") == "ogún ojú dẹ́símà òdo òdo"
    # Do not invent missing cardinal forms, reinterpret leading-zero IDs, or
    # partially expand scientific notation and date-like expressions.
    assert normalize("202.5") == "202.5"
    assert normalize("01.25") == "01.25"
    assert normalize("1.25e3") == "1.25e3"
    assert normalize("2024.01.02") == "2024.01.02"


def test_yoruba_digits_to_words_renders_explicit_naira_and_kobo_amounts():
    """Use source-attested NGN major/minor unit wording and preserve gaps."""
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaDigitsToWordsNumberNormalizer,
    )

    normalize = YorubaDigitsToWordsNumberNormalizer()
    examples = {
        "NGN 0.01": "kóbò kan",
        "NGN 3": "náírà ẹ̀ta",
        "NGN 20": "ogún náírà",
        "NGN 51": "oókànléláàádọ́ta náírà",
        "NGN 52": "eéjìléláàádọ́ta náírà",
        "NGN 53": "ẹ̀tàléláàádọ́ta náírà",
        "NGN 54": "ẹ̀rìnléláàádọ́ta náírà",
        "NGN 55": "aárùndínlọ́gọ́ta náírà",
        "NGN 56": "ẹ̀rìndínlọ́gọ́ta náírà",
        "NGN 57": "ẹ̀tàdínlọ́gọ́ta náírà",
        "NGN 58": "èjìdínlọ́gọ́ta náírà",
        "NGN 59": "ọ̀kàndínlọ́gọ́ta náírà",
        "NGN 61": "oókànlélógọ́ta náírà",
        "NGN 62": "eéjìlélógọ́ta náírà",
        "NGN 63": "ẹ̀tàlélógọ́ta náírà",
        "NGN 64": "ẹ̀rìnlélógọ́ta náírà",
        "NGN 65": "aárùndínláàádọ́rin náírà",
        "NGN 66": "ẹ̀rìndínláàádọ́rin náírà",
        "NGN 67": "ẹ̀tàdínláàádọ́rin náírà",
        "NGN 68": "èjìdínláàádọ́rin náírà",
        "NGN 69": "ọ̀kàndínláàádọ́rin náírà",
        "NGN 71": "oókànléláàádọ́rin náírà",
        "NGN 72": "eéjìléláàádọ́rin náírà",
        "NGN 73": "ẹ̀tàléláàádọ́rin náírà",
        "NGN 74": "ẹ̀rìnléláàádọ́rin náírà",
        "NGN 75": "aárùndínlọ́gọ́rin náírà",
        "NGN 76": "ẹ̀rìndínlọ́gọ́rin náírà",
        "NGN 77": "ẹ̀tàdínlọ́gọ́rin náírà",
        "NGN 78": "èjìdínlọ́gọ́rin náírà",
        "NGN 79": "ọ̀kàndínlọ́gọ́rin náírà",
        "NGN 81": "oókànlélógọ́rin náírà",
        "NGN 82": "eéjìlélógọ́rin náírà",
        "NGN 83": "ẹ̀tàlélógọ́rin náírà",
        "NGN 84": "ẹ̀rìnlélógọ́rin náírà",
        "NGN 85": "aárùndínláàádọ́rùn-ún náírà",
        "NGN 86": "ẹ̀rìndínláàádọ́rùn-ún náírà",
        "NGN 87": "ẹ̀tàdínláàádọ́rùn-ún náírà",
        "NGN 88": "èjìdínláàádọ́rùn-ún náírà",
        "NGN 89": "ọ̀kàndínláàádọ́rùn-ún náírà",
        "NGN 91": "oókànléláàádọ́rùn-ún náírà",
        "NGN 92": "eéjìléláàádọ́rùn-ún náírà",
        "NGN 93": "ẹ̀tàléláàádọ́rùn-ún náírà",
        "NGN 94": "ẹ̀rìnléláàádọ́rùn-ún náírà",
        "NGN 95": "aárùndínlọ́gọ́rùn-ún náírà",
        "NGN 96": "ẹ̀rìndínlọ́gọ́rùn-ún náírà",
        "NGN 97": "ẹ̀tàdínlọ́gọ́rùn-ún náírà",
        "NGN 98": "èjìdínlọ́gọ́rùn-ún náírà",
        "NGN 99": "ọ̀kàndínlọ́gọ́rùn-ún náírà",
        "NGN 101": "oókànlélógọ́rùn-ún náírà",
        "NGN 102": "eéjìlélógọ́rùn-ún náírà",
        "NGN 103": "ẹ̀tàlélógọ́rùn-ún náírà",
        "NGN 104": "ẹ̀rìnlélógọ́rùn-ún náírà",
        "NGN 105": "aárùndínláàádọ́fà náírà",
        "NGN 106": "ẹ̀rìndínláàádọ́fà náírà",
        "NGN 107": "ẹ̀tàdínláàádọ́fà náírà",
        "NGN 108": "èjìdínláàádọ́fà náírà",
        "NGN 109": "ọ̀kàndínláàádọ́fà náírà",
        "NGN 111": "oókànléláàádọ́fà náírà",
        "NGN 112": "eéjìléláàádọ́fà náírà",
        "NGN 113": "ẹ̀tàléláàádọ́fà náírà",
        "NGN 114": "ẹ̀rìnléláàádọ́fà náírà",
        "NGN 115": "aárùndínlọ́gọ́fà náírà",
        "NGN 116": "ẹ̀rìndínlọ́gọ́fà náírà",
        "NGN 117": "ẹ̀tàdínlọ́gọ́fà náírà",
        "NGN 118": "èjìdínlọ́gọ́fà náírà",
        "NGN 119": "ọ̀kàndínlọ́gọ́fà náírà",
        "NGN 121": "oókànlélógọ́fà náírà",
        "NGN 122": "eéjìlélógọ́fà náírà",
        "NGN 123": "ẹ̀tàlélógọ́fà náírà",
        "NGN 124": "ẹ̀rìnlélógọ́fà náírà",
        "NGN 125": "aárùndínláàádóje náírà",
        "NGN 126": "ẹ̀rìndínláàádóje náírà",
        "NGN 127": "ẹ̀tàdínláàádóje náírà",
        "NGN 128": "èjìdínláàádóje náírà",
        "NGN 129": "ọ̀kàndínláàádóje náírà",
        "NGN 131": "oókànléláàádóje náírà",
        "NGN 132": "eéjìléláàádóje náírà",
        "NGN 133": "ẹ̀tàléláàádóje náírà",
        "NGN 134": "ẹ̀rìnléláàádóje náírà",
        "NGN 135": "aárùndínlọ́gọ́je náírà",
        "NGN 136": "ẹ̀rìndínlọ́gọ́je náírà",
        "NGN 137": "ẹ̀tàdínlọ́gọ́je náírà",
        "NGN 138": "èjìdínlọ́gọ́je náírà",
        "NGN 139": "ọ̀kàndínlọ́gọ́je náírà",
        "₦50": "àádọ́ta náírà",
        "NGN 40": "ogójì náírà",
        "NGN 1.50": "náírà kan àti àádọ́ta kóbò",
        "₦0.50": "àádọ́ta kóbò",
        "NGN 1.16": "náírà kan àti kóbò mérìndínlógún",
        "₦0.16": "kóbò mérìndínlógún",
        # COERLL Chapter 6, p. 150 gives 30 kobo in its market dialogue.
        "NGN 1.30": "náírà kan àti ọgbọ̀n kóbò",
        "₦0.30": "ọgbọ̀n kóbò",
    }
    for source, expected in examples.items():
        if source.startswith("NGN ") and "." not in source:
            value = int(source.removeprefix("NGN "))
            if not (20 <= value <= 90 and value % 10 == 0) and expected.endswith(
                " náírà"
            ):
                expected = f"náírà {expected.removesuffix(' náírà')}"
        assert normalize(source) == expected, source

    assert YorubaTextNormalizer()("₦1.50") == "náírà kan àti àádọ́ta kóbò"

    for unsupported in (
        "NGN 1.05",  # Five is attested; a one-kobo counted form is not.
        "-NGN 20",  # Signed Yorùbá currency wording is not sourced here.
        "USD 20",
        "NGN 1+2",
        "NGN 1 - 2",
        "1+2 NGN",
        "XOF 1+2",
        "1+2 XOF",
    ):
        assert normalize(unsupported) == unsupported


def test_yoruba_lasu_cardinals_141_to_199_are_available_for_whole_naira():
    """Check LASU GNS 104 number-table values as explicit NGN amounts."""
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaDigitsToWordsNumberNormalizer,
    )

    normalize = YorubaDigitsToWordsNumberNormalizer()
    examples = {
        "NGN 141": "oókànlélógóje náírà",
        "NGN 142": "eéjìlélógóje náírà",
        "NGN 143": "ẹ̀tàlélógóje náírà",
        "NGN 144": "ẹ̀rìnlélógóje náírà",
        "NGN 145": "aárùndínláàádọ́jọ náírà",
        "NGN 146": "ẹ̀rìndínláàádọ́jọ náírà",
        "NGN 147": "ẹ̀tàdínláàádọ́jọ náírà",
        "NGN 148": "èjìdínláàádọ́jọ náírà",
        "NGN 149": "ọ̀kàndínláàádọ́jọ náírà",
        "NGN 151": "oókànléláàádọ́jọ náírà",
        "NGN 152": "eéjìléláàádọ́jọ náírà",
        "NGN 153": "ẹ̀tàléláàádọ́jọ náírà",
        "NGN 154": "ẹ̀rìnléláàádọ́jọ náírà",
        "NGN 155": "aárùndínlọ́gọ́jọ náírà",
        "NGN 156": "ẹ̀rìndínlọ́gọ́jọ náírà",
        "NGN 157": "ẹ̀tàdínlọ́gọ́jọ náírà",
        "NGN 158": "èjìdínlọ́gọ́jọ náírà",
        "NGN 159": "ọ̀kàndínlọ́gọ́jọ náírà",
        "NGN 161": "oókànlélógọ́jọ náírà",
        "NGN 162": "eéjìlélógọ́jọ náírà",
        "NGN 163": "ẹ̀tàlélógọ́jọ náírà",
        "NGN 164": "ẹ̀rìnlélógọ́jọ náírà",
        "NGN 165": "aárùndínláàádọ́sàn-án náírà",
        "NGN 166": "ẹ̀rìndínláàádọ́sàn-án náírà",
        "NGN 167": "ẹ̀tàdínláàádọ́sàn-án náírà",
        "NGN 168": "èjìdínláàádọ́sàn-án náírà",
        "NGN 169": "ọ̀kàndínláàádọ́sàn-án náírà",
        "NGN 171": "oókànléláàádọ́sàn-án náírà",
        "NGN 172": "eéjìléláàádọ́sàn-án náírà",
        "NGN 173": "ẹ̀tàléláàádọ́sàn-án náírà",
        "NGN 174": "ẹ̀rìnléláàádọ́sàn-án náírà",
        "NGN 175": "aárùndínlọ́gọ́sàn-án náírà",
        "NGN 176": "ẹ̀rìndínlọ́gọ́sàn-án náírà",
        "NGN 177": "ẹ̀tàdínlọ́gọ́sàn-án náírà",
        "NGN 178": "èjìdínlọ́gọ́sàn-án náírà",
        "NGN 179": "ọ̀kàndínlọ́gọ́sàn-án náírà",
        "NGN 181": "oókànlélógọ́sàn-án náírà",
        "NGN 182": "eéjìlélógọ́sàn-án náírà",
        "NGN 183": "ẹ̀tàlélógọ́sàn-án náírà",
        "NGN 184": "ẹ̀rìnlélógọ́sàn-án náírà",
        "NGN 185": "aárùndínláàádọ́wàá náírà",
        "NGN 186": "ẹ̀rìndínláàádọ́wàá náírà",
        "NGN 187": "ẹ̀tàdínláàádọ́wàá náírà",
        "NGN 188": "èjìdínláàádọ́wàá náírà",
        "NGN 189": "ọ̀kàndínláàádọ́wàá náírà",
        "NGN 191": "oókànléláàádọ́wàá náírà",
        "NGN 192": "eéjìléláàádọ́wàá náírà",
        "NGN 193": "ẹ̀tàléláàádọ́wàá náírà",
        "NGN 194": "ẹ̀rìnléláàádọ́wàá náírà",
        "NGN 195": "aárùndínlọ́gọ́wàá náírà",
        "NGN 196": "ẹ̀rìndínlọ́gọ́wàá náírà",
        "NGN 197": "ẹ̀tàdínlọ́gọ́wàá náírà",
        "NGN 198": "èjìdínlọ́gọ́wàá náírà",
        "NGN 199": "ọ̀kàndínlọ́gọ́wàá náírà",
    }
    for source, expected in examples.items():
        value = int(source.removeprefix("NGN "))
        if not (20 <= value <= 90 and value % 10 == 0):
            expected = f"náírà {expected.removesuffix(' náírà')}"
        assert normalize(source) == expected, source


def test_yoruba_digits_to_words_renders_only_sourced_percentages():
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.yoruba_text_normalizer import YorubaTextNormalizer

    normalize = YorubaDigitsToWordsNumberNormalizer()
    examples = {
        "2%": "ìdá méjì nínú ọgọ́rùn-ún",
        "27%": "ìdá ọgbọ̀n-ódín mẹ́ta",
        "29%": "ìdá mọ́kàndínlọ́gbọ̀n nínú ọgọ́rùn-ún",
        "30%": "ìdá ọgbọ̀n nínú ọgọ́rùn-ún",
        "33%": "ìdá ọgbọ̀n-ólémẹ́ta",
        "40%": "ogójì nínú ọgọ́rùn-ún",
        "60%": "ìdá ọgọ́ta",
        "70%": "ìdá àádọ́rin nínú ọgọ́rùn-ún",
        "98%": "ìdá ọgọ́rùn-ún ó dín méjì",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    for unsupported in (
        "1%",
        "47%",
        "50%",
        "100%",
        "02%",
        "+2%",
        "-2%",
        "2.5%",
    ):
        assert normalize(unsupported) == unsupported

    assert YorubaTextNormalizer()("Ìdá tí wọ́n rí jẹ́ 40%.") == (
        "ìdá tí wọ́n rí jẹ́ ogójì nínú ọgọ́rùn ún"
    )
    assert YorubaTextNormalizer()("Àbájáde jẹ́ 30% àti 70%.") == (
        "àbájáde jẹ́ ìdá ọgbọ̀n nínú ọgọ́rùn ún àti " "ìdá àádọ́rin nínú ọgọ́rùn ún"
    )


def test_yoruba_negative_cardinals_and_decimals_use_sourced_negative_term():
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.yoruba_text_normalizer import YorubaTextNormalizer

    normalize = YorubaDigitsToWordsNumberNormalizer()
    assert normalize("-5") == "nọ́ḿbà adínsódo àrún"
    assert normalize("−21") == "nọ́ḿbà adínsódo ọ̀kànlélógún"
    assert normalize("-1.05") == ("nọ́ḿbà adínsódo ọ̀kan ojú dẹ́símà òdo àrún")
    for unsupported in (
        "-0",
        "-01",
        "-2%",
        "-1/2",
        "-1.2.3",
        "1.2.3",
        "1.2,3",
        "-1,5",
        "-9999999",
    ):
        assert normalize(unsupported) == unsupported

    assert YorubaTextNormalizer()("Ìwọ̀n náà jẹ́ −5.") == (
        "ìwọ̀n náà jẹ́ nọ́ḿbà adínsódo àrún"
    )


def test_yoruba_conflicting_phrase_mappings_are_preserved() -> None:
    from hyperion.text_norm.yoruba_number_normalizer import (
        YorubaWordToDigitsNumberNormalizer,
        _build_yoruba_phrase_table,
    )

    phrase_values, ambiguous, number_words = _build_yoruba_phrase_table(
        {1: "ọ̀kan", 2: "èjì", 3: "ẹ̀ta"}, {}, {}, {"ọ̀kan": 2}
    )
    assert phrase_values == {"èjì": 2, "ẹ̀ta": 3}
    assert ambiguous == {"ọ̀kan"}

    class AmbiguousYorubaNumberNormalizer(YorubaWordToDigitsNumberNormalizer):
        _phrase_to_value = phrase_values
        _ambiguous_phrases = ambiguous
        _number_words = number_words

    normalize = AmbiguousYorubaNumberNormalizer()
    assert normalize("ọ̀kan") == "ọ̀kan"
    assert normalize("ọ̀kan àti ẹ̀ta") == "ọ̀kan àti 3"


def test_breton_cardinals_follow_standard_vigesimal_forms():
    from hyperion.text_norm.breton_number_normalizer import (
        BretonDigitsToWordsNumberNormalizer,
        BretonWordToDigitsNumberNormalizer,
    )

    normalize = BretonDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zero",
        "1": "unan",
        "2": "daou",
        "3": "tri",
        "4": "pevar",
        "5": "pemp",
        "6": "c'hwec'h",
        "7": "seizh",
        "8": "eizh",
        "9": "nav",
        "10": "dek",
        "11": "unnek",
        "12": "daouzek",
        "15": "pemzek",
        "18": "triwec'h",
        "19": "naontek",
        "20": "ugent",
        "21": "unan warn-ugent",
        "22": "daou warn-ugent",
        "29": "nav warn-ugent",
        "30": "tregont",
        "31": "unan ha tregont",
        "39": "nav ha tregont",
        "40": "daou-ugent",
        "50": "hanter-kant",
        "51": "unan hag hanter-kant",
        "52": "daou hag hanter-kant",
        "60": "tri-ugent",
        "70": "dek ha tri-ugent",
        "80": "pevar-ugent",
        "90": "dek ha pevar-ugent",
        "100": "kant",
        "101": "kant unan",
        "200": "daou c'hant",
        "300": "tri c'hant",
        "400": "pevar c'hant",
        "500": "pemp kant",
        "600": "c'hwec'h kant",
        "700": "seizh kant",
        "800": "eizh kant",
        "900": "nav kant",
        "1000": "mil",
        "1200": "mil daou c'hant",
        "1500": "mil pemp kant",
        "2000": "daou vil",
        "1000000": "milion",
    }
    _assert_sourced_number_examples(normalize, examples)

    large_examples = {
        "1000001": "milion unan",
        "2000000": "daou vilion",
        "3000000": "tri milion",
        "1000000000": "ur miliard",
        "2000000000": "daou viliard",
        "3000000000": "tri miliard",
        "1234567890": (
            "ur miliard daou c'hant pevar ha tregont milion "
            "pemp kant seizh ha tri-ugent mil eizh kant dek ha pevar-ugent"
        ),
        "3000000001": "tri miliard unan",
    }
    for numeral, words in large_examples.items():
        assert normalize(numeral) == words

    assert normalize("999999999999 1000000000000 EUR 1000001") == (
        "nav kant naontek ha pevar-ugent miliard "
        "nav kant naontek ha pevar-ugent milion "
        "nav kant naontek ha pevar-ugent mil "
        "nav kant naontek ha pevar-ugent 1000000000000 EUR milion unan"
    )
    assert normalize("EUR 1000001") == "EUR 1000001"
    assert normalize("1000001 EUR") == "1000001 EUR"
    assert normalize("1000001 1.5 -2 +3 2024-10-22") == (
        "milion unan 1.5 daou negativel tri pozitivel 2024-10-22"
    )
    assert normalize("3000000000 01000000000 -1000000000") == (
        "tri miliard 01000000000 ur miliard negativel"
    )
    assert normalize("1000001,5%") == "milion unan virgulenn pemp dre gant"
    assert normalize("+1,05") == "unan virgulenn zero pemp pozitivel"
    assert normalize("+20%") == "ugent pozitivel dre gant"
    assert BretonTextNormalizer()("Niver 21.") == "niver unan warn ugent"
    assert BretonTextNormalizer()("+EUR 2") == "pozitivel daou euro"
    assert BretonTextNormalizer()("EUR +2,50") == (
        "pozitivel daou euro hanter kant sent"
    )
    assert BretonTextNormalizer()("2000") == "daou vil"

    forward = BretonWordToDigitsNumberNormalizer()
    assert forward("div warn-ugent") == "22"
    assert forward("peder ha daou-ugent") == "44"
    assert forward("c'hwezek ha pevar-ugent") == "96"
    assert forward("seitek") == "17"
    assert forward("pemp kant") == "500"
    assert forward("tri c'hant daou warn-ugent") == "322"
    assert forward("mil daou c'hant") == "1200"
    assert forward("mil pemp kant") == "1500"
    assert forward("daou vil") == "2000"
    assert forward("div blac'h") == "2 blac'h"
    assert forward("unan") == "unan"
    assert forward("kant nemet unan") == "99"
    assert forward("kant hanter") == "150"
    assert forward("pemp mil") == "pemp mil"
    text_normalize = BretonTextNormalizer()
    assert text_normalize("kant nemet unan") == text_normalize("99")
    assert text_normalize("kant hanter") == text_normalize("150")
    assert text_normalize("1,9") == "unan virgulenn nav"
    assert text_normalize("−3") == "tri negativel"
    assert text_normalize("+3") == "tri pozitivel"
    assert text_normalize("20%") == "ugent dre gant"
    assert text_normalize("+20%") == "ugent pozitivel dre gant"
    assert normalize("1e3; 1,25 × 10^-3; 1,5×10**3; −3,5E+2") == (
        "unan liesaat dek d'ar mac'h tri; "
        "unan virgulenn daou pemp liesaat dek d'ar mac'h tri negativel; "
        "unan virgulenn pemp liesaat dek d'ar mac'h tri; "
        "tri virgulenn pemp negativel liesaat dek d'ar mac'h daou pozitivel"
    )
    assert normalize("1e3%; 1,5e-3%; +1e3%") == (
        "unan liesaat dek d'ar mac'h tri dre gant; "
        "unan virgulenn pemp liesaat dek d'ar mac'h tri negativel dre gant; "
        "unan pozitivel liesaat dek d'ar mac'h tri dre gant"
    )
    assert normalize("1×10^3%; 1,25×10^-3%") == (
        "unan liesaat dek d'ar mac'h tri dre gant; "
        "unan virgulenn daou pemp liesaat dek d'ar mac'h tri negativel dre gant"
    )
    for unsupported in (
        "0,5e3",
        "10e3",
        "1e9999999999999",
        "01e3%",
        "1e3%%",
        "EUR 1e3%",
        "1e3% EUR",
        "1e100000000000000%",
        "1e3 EUR",
    ):
        assert normalize(unsupported) == unsupported
    assert BretonTextNormalizer()("Rast eo 1e3%.") == (
        "rast eo unan liesaat dek d ar mac h tri dre gant"
    )
    assert text_normalize("1,25 × 10^-3") == (
        "unan virgulenn daou pemp liesaat dek d ar mac h tri negativel"
    )
    assert text_normalize("566,37 €") == (
        "pemp kant c hwec h euro ha tri ugent seizh sent ha tregont"
    )
    assert text_normalize("2026-10-31") == "2026-10-31"


def test_faroese_cardinals_use_sourced_standalone_forms():
    from hyperion.text_norm.faroese_number_normalizer import (
        FaroeseDigitsToWordsNumberNormalizer,
        FaroeseWordToDigitsNumberNormalizer,
    )

    normalize = FaroeseDigitsToWordsNumberNormalizer(currency_locale="fao-FRO")
    examples = {
        "0": "null",
        "1": "eitt",
        "2": "tvey",
        "3": "trý",
        "4": "fýra",
        "5": "fimm",
        "6": "seks",
        "7": "sjey",
        "8": "átta",
        "9": "níggju",
        "10": "tíggju",
        "11": "ellivu",
        "12": "tólv",
        "13": "trettan",
        "14": "fjórtan",
        "15": "fimmtan",
        "16": "sekstan",
        "17": "seytjan",
        "18": "átjan",
        "19": "nítjan",
        "20": "tjúgu",
        "21": "ein og tjúgu",
        "22": "tvey og tjúgu",
        "29": "níggju og tjúgu",
        "30": "tríati",
        "40": "fýrati",
        "50": "fimmti",
        "60": "seksti",
        "70": "sjeyti",
        "80": "áttati",
        "90": "níti",
        "100": "eitt hundrað",
        "200": "tvey hundrað",
        "300": "trý hundrað",
        "1000": "eitt túsund",
        "100000": "hundrað túsund",
        "1000000": "ein millión",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("1000001 1.5 -2 2024-10-22") == (
        "1000001 1.5 minus tvey 2024-10-22"
    )
    assert normalize("1,5") == "eitt komma fimm"
    assert normalize("−2,05") == "minus tvey komma null fimm"
    assert normalize("+5") == "pluss fimm"
    assert normalize("+2,05%") == "pluss tvey komma null fimm prosent"
    assert normalize("1,25e+3") == (
        "eitt komma tvey fimm faldað við tíggju í pluss trý"
    )
    assert normalize("−2×10^-3") == ("minus tvey faldað við tíggju í minus trý")
    assert normalize("31e3") == "31e3"
    assert FaroeseTextNormalizer()("1,25e+3") == (
        "eitt komma tvey fimm faldað við tíggju í pluss trý"
    )
    assert normalize("1,000") == "eitt komma null null null"
    assert normalize("50%") == "fimmti prosent"
    assert normalize("1.000") == "eitt túsund"
    assert normalize("1000001,5") == "1000001,5"
    assert normalize("DKK 1") == "ein króna"
    assert normalize("2 DKK") == "tvær krónur"
    assert normalize("DKK 1,50") == "ein króna og fimmti oyru"
    assert normalize("−DKK 0,50") == "minus null krónur og fimmti oyru"
    assert normalize("+DKK 1,50") == "pluss ein króna og fimmti oyru"
    assert normalize("+5 + 2") == "+5 + 2"
    assert normalize("2+3") == "2+3"
    assert normalize("DKK 123") == "DKK 123"
    assert normalize("kr 1") == "ein króna"
    assert normalize("kr. 50") == "fimmti krónur"
    assert normalize("2 kr") == "tvær krónur"
    assert normalize("−kr. 0,50") == "minus null krónur og fimmti oyru"
    assert normalize("kr 123") == "kr 123"
    forward = FaroeseWordToDigitsNumberNormalizer()
    assert forward("ein og tjúgu") == "21"
    assert forward("einogtjúgu") == "21"
    assert forward("tveir og tjúgu") == "22"
    assert forward("tríggjar og tjúgu") == "23"
    assert forward("fimmtan") == "15"
    assert forward("hálvtrýss") == "50"
    assert forward("hundrað") == "100"
    assert forward("fimtan") == "15"
    assert forward("hundrað túsund") == "100000"
    assert forward("ein millión") == "1000000"
    assert forward("eitt") == "eitt"
    assert forward("ein") == "ein"
    assert forward("tjúgu og tríati") == "20 og 30"
    assert forward("eitt hundrað og tólv") == "eitt hundrað og tólv"
    assert FaroeseTextNormalizer()("tríatieitt") == "31"
    assert FaroeseTextNormalizer()("Eg síggi 21 børn.") == (
        "eg síggi ein og tjúgu børn"
    )
    assert FaroeseTextNormalizer()("1,5%") == "eitt komma fimm prosent"
    from hyperion.text_norm.amharic_text_normalizer import AmharicTextNormalizer

    assert AmharicTextNormalizer()("እኔ 21 መጽሐፍት አሉኝ።") == ("እኔ ሀያ አንድ መጽሐፍት አሉኝ")
    assert FaroeseTextNormalizer()("Eg síggi 21 børn.") == "eg síggi ein og tjúgu børn"


def test_yiddish_cardinals_follow_yivo_hebrew_spellings():
    from hyperion.text_norm.yiddish_number_normalizer import (
        YiddishDigitsToWordsNumberNormalizer,
    )

    normalize = YiddishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "נול",
        "1": "אײנס",
        "2": "צװײ",
        "3": "דרײַ",
        "4": "פֿיר",
        "5": "פֿינף",
        "6": "זעקס",
        "7": "זיבן",
        "8": "אכט",
        "9": "נײַן",
        "10": "צען",
        "11": "עלף",
        "12": "צוועלף",
        "13": "דרײַצן",
        "14": "פערצן",
        "15": "פופצן",
        "16": "זעכצן",
        "17": "זיבעצן",
        "18": "אַכצן",
        "19": "נײַנצן",
        "20": "צוואַנציק",
        "21": "איין און צוואנציק",
        "22": "צוויי און צוואנציק",
        "29": "נײַן און צוואנציק",
        "30": "דרײַסיק",
        "40": "פערציק",
        "50": "פופציק",
        "60": "זעכציק",
        "70": "זיבעציק",
        "80": "אַכציק",
        "90": "נײַנציק",
        "100": "הונדערט",
        "221": "צװײ הונדערט איין און צוואנציק",
        "200": "צװײ הונדערט",
        "300": "דרײַ הונדערט",
        "375": "דרײַ הונדערט פֿינף און זיבעציק",
        "1000": "טויזנט",
        "10000": "צען טויזנט",
        "100000": "הונדערט טויזנט",
        "5944": "פֿינף טויזנט נײַן הונדערט פֿיר און פערציק",
        "65944": "פֿינף און זעכציק טויזנט נײַן הונדערט פֿיר און פערציק",
        "27687812": (
            "זיבן און צוואנציק מיליאָן זעקס הונדערט זיבן און אַכציק "
            "טויזנט אכט הונדערט צוועלף"
        ),
        "1000000": "מיליאָן",
        "1000000000": "ביליאָן",
        "1000000000000": "טריליאָן",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("101 1.5 -2 2024-10-22 1000000000001") == (
        "הונדערט אײנס אײנס פּונקט פֿינף מינוס צװײ 2024-10-22 1000000000001"
    )
    assert YiddishTextNormalizer()("איך האָב 21 ביכער.") == (
        "איך האָב איין און צוואנציק ביכער"
    )


def test_yiddish_numeric_expressions_and_explicit_currencies():
    from hyperion.text_norm.yiddish_number_normalizer import (
        YiddishDigitsToWordsNumberNormalizer,
    )

    normalize = YiddishDigitsToWordsNumberNormalizer()
    assert normalize("0.0; 0.1; 0.12; 50%") == (
        "נול פּונקט נישט; נול פּונקט אײנס; " "נול פּונקט אײנס צװײ; פופציק פּראָצענט"
    )
    assert normalize("−2.5; +2.5") == ("מינוס צװײ פּונקט פֿינף; פּלוס צװײ פּונקט פֿינף")
    assert normalize("USD 2.50; US$ 0.01") == (
        "צװײ אמעריקאנער דאלארן און פופציק סענט; אײנס סענט"
    )
    assert normalize("+USD 2.50; CAD +1.25") == (
        "פּלוס צװײ אמעריקאנער דאלארן און פופציק סענט; פּלוס איין קאַנאַדישער דאָלאַר "
        "און פֿינף און צוואנציק סענט"
    )
    assert normalize("EUR 1; CHF 2; RUB 3; GBP 4; ILS 5; NIS 1; ₪ 2") == (
        "איין אייראָ; צװײ פֿראַנק; דרײַ רובל; פֿיר פֿונט שטערלינג; "
        "פֿינף שקלים; איין שקל; צװײ שקלים"
    )
    assert normalize("USD 1.005; CAD 2.5001; EUR 1.50; ILS 1.50") == (
        "USD 1.005; CAD 2.5001; איין אייראָ און פופציק סענט; "
        "איין שקל און פופציק אגורות"
    )
    assert normalize("ILS 1.01; NIS 0.01; ₪2.05") == (
        "איין שקל און איין אגורה; איין אגורה; " "צװײ שקלים און פֿינף אגורות"
    )
    assert normalize("CHF 2.000000000000000000") == ("CHF 2.000000000000000000")
    for unsupported in ("$5", "USD 1.0000000000000000000", "1e3"):
        assert normalize(unsupported) == unsupported
    assert normalize("+USD +2.50") == "+USD +2.50"
    assert YiddishTextNormalizer()("מחיר +USD 2.50") == (
        "מחיר פּלוס צװײ אמעריקאנער דאלארן און פופציק סענט"
    )
    assert YiddishTextNormalizer()("מחיר ILS 1.50") == (
        "מחיר איין שקל און פופציק אגורות"
    )


def test_sindhi_cardinals_use_authority_attested_arabic_script_forms():
    from hyperion.text_norm.sindhi_number_normalizer import (
        SindhiDigitsToWordsNumberNormalizer,
    )

    normalize = SindhiDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ٻڙي",
        "1": "هِڪُ",
        "2": "ٻه",
        "3": "ٽي",
        "4": "چار",
        "5": "پنج",
        "6": "ڇهه",
        "7": "ست",
        "8": "اٺ",
        "9": "نو",
        "10": "ڏهه",
        "11": "يارنهن",
        "12": "ٻارنهن",
        "13": "تيرنهن",
        "14": "چوڏنهن",
        "15": "پندرنهن",
        "16": "سورنهن",
        "17": "سترنهن",
        "18": "ارڙنهن",
        "19": "اوڻيهه",
        "20": "ويهه",
        "21": "ايڪيهه",
        "22": "ٻاويهه",
        "29": "اُڻٽيهه",
        "30": "ٽيهه",
        "40": "چاليهه",
        "50": "پنجاهه",
        "60": "سٺ",
        "70": "ستر",
        "80": "اسي",
        "90": "نوي",
        "100": "سؤ",
        "101": "هِڪُ سؤ هِڪُ",
        "102": "ٻِڙو سؤ",
        "120": "ويهو سؤ",
        "180": "نويو سؤ",
        "110": "سؤ ڏهه",
        "1000": "هزار",
        "10000": "ڏھه ھزار",
        "100000": "لک",
        "1000000": "ڏهه لک",
        "10000000": "ڪروڙ",
        "100000000": "ڏهه ڪروڙ",
        "1000000000": "ارب",
        "100000000000": "کرب",
    }
    _assert_sourced_number_examples(normalize, examples)


def test_sindhi_composes_sourced_kharab_and_arab_cardinal_groups():
    from hyperion.text_norm.sindhi_number_normalizer import (
        SindhiDigitsToWordsNumberNormalizer,
    )

    normalize = SindhiDigitsToWordsNumberNormalizer()
    assert normalize("101000000000") == "هِڪُ کرب هِڪُ ارب"
    assert normalize("102000000028") == "هِڪُ کرب ٻه ارب اٺاويهه"
    assert normalize("999000000000") == "نو کرب نوانوي ارب"
    assert normalize("-101000000000") == "منفي هِڪُ کرب هِڪُ ارب"
    assert normalize("+101000000000") == "مثبت هِڪُ کرب هِڪُ ارب"
    # The 999-million residual is not in the independently sourced finite
    # table, so this mixed expression is preserved instead of partly read.
    assert normalize("999999999999") == "999999999999"
    assert normalize("1000000000000") == "1000000000000"
    assert SindhiTextNormalizer()("عدد 101000000000") == ("عدد هِڪُ کرب هِڪُ ارب")
    assert SindhiTextNormalizer()("عدد 999999999999") == "عدد 999999999999"

    from hyperion.text_norm.sindhi_number_normalizer import (
        SindhiWordToDigitsNumberNormalizer,
    )

    forward = SindhiWordToDigitsNumberNormalizer()
    for value in ("101", "102", "110", "120", "180", "10000"):
        assert forward(normalize(value)) == value
    assert forward("ڏھه لک") == "1000000"
    assert forward("ڏهه لک") == "1000000"

    assert normalize("101 1.5 and -2 2024-10-22 1000000000000") == (
        "هِڪُ سؤ هِڪُ هِڪُ ڏهائيءَ جي نشاني پنج and منفي ٻه " "2024-10-22 1000000000000"
    )
    signed_examples = {
        "+5": "مثبت پنج",
        "+5.2": "مثبت پنج ڏهائيءَ جي نشاني ٻه",
        "+5.2%": "مثبت پنج ڏهائيءَ جي نشاني ٻه في سيڪڙو",
        "-5": "منفي پنج",
        "−1": "منفي هِڪُ",
        "-101": "منفي هِڪُ سؤ هِڪُ",
        "-15%": "منفي پندرنهن في سيڪڙو",
        "−20٪": "منفي ويهه في سيڪڙو",
        "3.14": "ٽي ڏهائيءَ جي نشاني هِڪُ چار",
        "−2.05": "منفي ٻه ڏهائيءَ جي نشاني ٻڙي پنج",
        "1٫50": "هِڪُ ڏهائيءَ جي نشاني پنج ٻڙي",
        "5.5%": "پنج ڏهائيءَ جي نشاني پنج في سيڪڙو",
        "−0.05٪": "منفي ٻڙي ڏهائيءَ جي نشاني ٻڙي پنج في سيڪڙو",
    }
    for source, expected in signed_examples.items():
        assert normalize(source) == expected
    currency_examples = {
        "₹1.50": "هِڪُ هندستاني روپيو پنجاهه پئسا",
        "INR 1.50": "هِڪُ هندستاني روپيو پنجاهه پئسا",
        "1.50 INR": "هِڪُ هندستاني روپيو پنجاهه پئسا",
        "PKR -1.50": "منفي هِڪُ پاڪستاني روپيو پنجاهه پئسا",
        "₹0.01": "ٻڙي هندستاني روپيا هِڪُ پيسو",
    }
    for source, expected in currency_examples.items():
        assert normalize(source) == expected
    for unchanged in (
        "-200",
        "-01",
        "2-5",
        "-2024-10-22",
        "500.1",
        "₹1.234",
        "Rs 1.50",
    ):
        assert normalize(unchanged) == unchanged
    assert SindhiTextNormalizer()("گرمي پد −5 آهي") == "گرمي پد منفي پنج آهي"
    assert normalize("200") == "200"
    assert forward("ٻه سوَ") == "ٻه سوَ"  # The source classifies this as collective.
    assert SindhiTextNormalizer()("200 ڪتاب") == "200 ڪتاب"
    assert SindhiTextNormalizer()("ٻه سوَ ڪتاب") == "ٻه سوَ ڪتاب"
    assert SindhiTextNormalizer()("مون وٽ 102 ڪتاب آهن.") == ("مون وٽ ٻِڙو سؤ ڪتاب آهن")
    assert SindhiTextNormalizer()("مون وٽ ٻِروتر سؤ ڪتاب آهن.") == (
        "مون وٽ ٻِڙو سؤ ڪتاب آهن"
    )
    assert SindhiTextNormalizer()("مون وٽ 21 ڪتاب آهن.") == ("مون وٽ ايڪيهه ڪتاب آهن")
    assert SindhiTextNormalizer()("ا\u200cٺ ڪتاب") == SindhiTextNormalizer()("8 ڪتاب")


def test_maltese_cardinals_follow_standard_forms_and_compounding():
    from hyperion.text_norm.maltese_number_normalizer import (
        MalteseDigitsToWordsNumberNormalizer,
        MalteseWordToDigitsNumberNormalizer,
    )

    normalize = MalteseDigitsToWordsNumberNormalizer()
    examples = {
        "0": "żero",
        "1": "wieħed",
        "2": "tnejn",
        "3": "tlieta",
        "4": "erbgħa",
        "5": "ħamsa",
        "6": "sitta",
        "7": "sebgħa",
        "8": "tmienja",
        "9": "disgħa",
        "10": "għaxra",
        "11": "ħdax",
        "12": "tnax",
        "13": "tlettax",
        "14": "erbatax",
        "15": "ħmistax",
        "16": "sittax",
        "17": "sbatax",
        "18": "tmintax",
        "19": "dsatax",
        "20": "għoxrin",
        "21": "wieħed u għoxrin",
        "29": "disgħa u għoxrin",
        "30": "tletin",
        "40": "erbgħin",
        "50": "ħamsin",
        "60": "sittin",
        "70": "sebgħin",
        "80": "tmenin",
        "90": "disgħin",
        "100": "mija",
        "200": "mitejn",
        "300": "tliet mija",
        "1000": "elf",
        "2000": "elfejn",
        "10000": "għaxart elef",
        "100000": "mitt elf",
        "1000000": "miljun",
        "412": "erba’ mija u tnax",
        "5412": "ħamest elef erba’ mija u tnax",
        "65412": "ħamsa u sittin elf erba’ mija u tnax",
        "650412": "sitt mija u ħamsin elf erba’ mija u tnax",
        "1650412": "miljun sitt mija u ħamsin elf erba’ mija u tnax",
    }
    _assert_sourced_number_examples(normalize, examples)
    # The Maltese numeral appendix and contemporary reporting attest these
    # forms for 1–8 billion, with the European Central Bank documenting 9
    # billion. Signed forms use ``nieqes``.
    assert normalize("1000000000") == "biljun"
    assert normalize("2000000000") == "żewġ biljuni"
    assert normalize("-1000000000 −2000000000") == ("nieqes biljun nieqes żewġ biljuni")
    assert normalize("3000000000 4000000000") == "tliet biljuni erba’ biljuni"
    assert normalize("5000000000 6000000000") == "ħames biljuni sitt biljuni"
    assert normalize("7000000000 8000000000") == "seba’ biljuni tmien biljuni"
    assert normalize("9000000000") == "disa’ biljuni"
    assert normalize("-3000000000 −8000000000") == (
        "nieqes tliet biljuni nieqes tmien biljuni"
    )
    assert normalize("+1000000000 +8000000000") == ("plus biljun plus tmien biljuni")
    assert normalize("7152935500") == (
        "seba’ biljun mija u tnejn u ħamsin miljun "
        "disa’ mija u ħames u tletin elf u ħames mitt"
    )
    assert normalize("−7152935500") == (
        "nieqes seba’ biljun mija u tnejn u ħamsin miljun "
        "disa’ mija u ħames u tletin elf u ħames mitt"
    )
    assert normalize("€7,152,935,500") == (
        "seba’ biljun mija u tnejn u ħamsin miljun "
        "disa’ mija u ħames u tletin elf u ħames mitt Euro"
    )
    for unsupported in (
        "1000000001",
        "10000000000",
        "7152935501",
        "EUR 1000000000",
        "€1000000000",
        "1000000000 EUR",
        "USD 1000000000",
        "US$1000000000",
        "1000000000 US$",
    ):
        assert normalize(unsupported) == unsupported
    forward = MalteseWordToDigitsNumberNormalizer()
    assert forward("wieħed u għoxrin") == "21"
    assert forward("erba’ mija u tnax") == "412"
    assert forward("ħamest elef erba’ mija u tnax") == "5412"
    assert forward("ħamest elef, erba’ mija u tnax") == "5412"
    assert forward("ħamsa u sittin elf erba’ mija u tnax") == "65412"
    assert forward("sitt mija u ħamsin elf erba’ mija u tnax") == "650412"
    assert forward("miljun sitt mija u ħamsin elf erba’ mija u tnax") == ("1650412")
    assert forward("miljun, sitt mija u ħamsin elf, erba’ mija u tnax") == ("1650412")
    assert forward("elf erba’ mija u ħamsa") == "1405"
    assert forward("mitt elf") == "100000"
    assert forward("għaxart elef") == "10000"
    assert forward("wieħed ktieb") == "wieħed ktieb"
    assert forward("wieħed") == "wieħed"
    assert forward("miljun wieħed") == "miljun wieħed"
    # A separately tokenized ``il`` can mark an ordinal built from a cardinal.
    assert forward("il ħamsa u għoxrin ta’ Diċembru") == (
        "il ħamsa u għoxrin ta’ Diċembru"
    )
    assert forward("il mitt elf") == "il mitt elf"
    assert forward("it tletin ta’ Marzu") == "it tletin ta’ Marzu"
    assert forward("is sittin sena") == "is sittin sena"
    assert forward("id disgħin sena") == "id disgħin sena"
    assert forward("erba' mija u tnax") == "412"
    assert forward("ħamsa, tnejn") == "5, 2"
    assert MalteseTextNormalizer()("Għandi 21 ktieb.") == (
        "għandi wieħed u għoxrin ktieb"
    )
    assert MalteseTextNormalizer()("1000000000") == "biljun"


def test_maltese_decimal_sign_percent_and_euro_normalization():
    from hyperion.text_norm.maltese_number_normalizer import (
        MalteseDigitsToWordsNumberNormalizer,
    )

    normalize = MalteseDigitsToWordsNumberNormalizer()
    sourced_examples = {
        "12.2": "tnax punt tnejn",
        "9.9%": "disgħa punt disgħa fil-mija",
        "-2": "nieqes tnejn",
        "−2": "nieqes tnejn",
        "+2": "plus tnejn",
        "+2.5": "plus tnejn punt ħamsa",
        "+9.9%": "plus disgħa punt disgħa fil-mija",
        "€1.05": "ewro u ħames ċenteżmi",
        "€1.01": "ewro u ċenteżmu",
        "€2.15": "żewġ ewro u ħmistax-il ċenteżmu",
        "€6.30": "sitt ewro u tletin ċenteżmu",
        "€10.90": "għaxar ewro u disgħin ċenteżmu",
        "10.90 EUR": "għaxar ewro u disgħin ċenteżmu",
        "€12": "tnax-il ewro",
        "€100": "mitt ewro",
        "€500": "ħames mitt ewro",
        "-€2.15": "nieqes żewġ ewro u ħmistax-il ċenteżmu",
        "+€2.15": "plus żewġ ewro u ħmistax-il ċenteżmu",
        "€+2.15": "plus żewġ ewro u ħmistax-il ċenteżmu",
    }
    for numeral, words in sourced_examples.items():
        assert normalize(numeral) == words
    # The terms and reading convention are a deterministic scoring form built
    # from Maltese educational math terminology and the attested spoken form.
    assert normalize("1e3") == ("wieħed darbiet għaxra għall-qawwa ta’ tlieta")
    assert normalize("1.20E-3") == (
        "wieħed punt tnejn żero darbiet għaxra għall-qawwa ta’ nieqes tlieta"
    )
    assert normalize("−2.5×10^+4") == (
        "nieqes tnejn punt ħamsa darbiet għaxra għall-qawwa ta’ plus erbgħa"
    )
    assert normalize("1×10**2") == ("wieħed darbiet għaxra għall-qawwa ta’ tnejn")
    assert normalize("1e3%; 1.20E-3%; −2.5×10^+4%; +1e3%") == (
        "wieħed darbiet għaxra għall-qawwa ta’ tlieta fil-mija; "
        "wieħed punt tnejn żero darbiet għaxra għall-qawwa ta’ nieqes tlieta fil-mija; "
        "nieqes tnejn punt ħamsa darbiet għaxra għall-qawwa ta’ plus erbgħa fil-mija; "
        "plus wieħed darbiet għaxra għall-qawwa ta’ tlieta fil-mija"
    )
    for unsupported in (
        "0e3",
        "12e3",
        "1e1000001",
        "1e2000000",
        "1e",
        "0e3%",
        "12e3%",
        "1e1000001%",
        "1e3%%",
        "€1e3%",
        "1e3% EUR",
        "€1e3",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("€1,234.50") == (
        "elf mitejn u erbgħa u tletin ewro u ħamsin ċenteżmu"
    )
    assert normalize("5 + 2") == "5 + 2"
    assert normalize("5+2") == "5+2"
    assert normalize("5 + 1000000000") == "5 + 1000000000"
    assert normalize("+€1.005") == "+€1.005"
    assert normalize("€1.005") == "€1.005"
    assert normalize("1,000,001") == "1,000,001"
    assert normalize("€1,000,001") == "€1,000,001"
    assert normalize("1.2.3") == "1.2.3"
    assert normalize("2024-06-19") == "2024-06-19"
    assert MalteseTextNormalizer()("€10.90 u 9.9%") == (
        "għaxar ewro u disgħin ċenteżmu u disgħa punt disgħa fil mija"
    )
    assert MalteseTextNormalizer()("Valur +2.5%") == (
        "valur plus tnejn punt ħamsa fil mija"
    )
    assert MalteseTextNormalizer()("Ir-rata hi 1e3%.") == (
        "ir rata hi wieħed darbiet għaxra għall qawwa ta tlieta fil mija"
    )


def test_lao_cardinals_follow_standard_scale_and_compound_forms():
    from hyperion.text_norm.lao_number_normalizer import (
        LaoDigitsToWordsNumberNormalizer,
    )

    normalize = LaoDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ສູນ",
        "1": "ໜຶ່ງ",
        "2": "ສອງ",
        "3": "ສາມ",
        "4": "ສີ່",
        "5": "ຫ້າ",
        "6": "ຫົກ",
        "7": "ເຈັດ",
        "8": "ແປດ",
        "9": "ເກົ້າ",
        "10": "ສິບ",
        "11": "ສິບເອັດ",
        "12": "ສິບສອງ",
        "19": "ສິບເກົ້າ",
        "20": "ຊາວ",
        "21": "ຊາວເອັດ",
        "22": "ຊາວສອງ",
        "29": "ຊາວເກົ້າ",
        "30": "ສາມສິບ",
        "40": "ສີ່ສິບ",
        "50": "ຫ້າສິບ",
        "55": "ຫ້າສິບຫ້າ",
        "60": "ຫົກສິບ",
        "70": "ເຈັດສິບ",
        "80": "ແປດສິບ",
        "90": "ເກົ້າສິບ",
        "100": "ຮ້ອຍ",
        "101": "ຮ້ອຍເອັດ",
        "1000": "ພັນ",
        "1001": "ພັນເອັດ",
        "10000": "ໝື່ນ",
        "100000": "ແສນ",
        "1000000": "ລ້ານ",
        "10000000": "ສິບລ້ານ",
        "100000000": "ຮ້ອຍລ້ານ",
        "1000000000": "ຕື້",
        "10000000000": "ສິບຕື້",
        "100000000000": "ຮ້ອຍຕື້",
        "7349": "ເຈັດພັນສາມຮ້ອຍສີ່ສິບເກົ້າ",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("999999999999") == (
        "ເກົ້າຮ້ອຍເກົ້າສິບເກົ້າຕື້"
        "ເກົ້າຮ້ອຍເກົ້າສິບເກົ້າລ້ານ"
        "ເກົ້າແສນເກົ້າໝື່ນເກົ້າພັນ"
        "ເກົ້າຮ້ອຍເກົ້າສິບເກົ້າ"
    )

    assert normalize("1000001 1.5 -2 2024-10-22") == ("ລ້ານໜຶ່ງ 1.5 ລົບສອງ 2024-10-22")
    assert normalize("123,45") == "ຮ້ອຍຊາວສາມຈຸດສີ່ສິບຫ້າ"
    assert normalize("1,05") == "ໜຶ່ງຈຸດສູນຫ້າ"
    assert normalize("1,50") == "ໜຶ່ງຈຸດຫ້າສູນ"
    assert normalize("80%") == "ແປດສິບສ່ວນຮ້ອຍ"
    assert normalize("0,8%") == "ສູນຈຸດແປດສ່ວນຮ້ອຍ"
    assert normalize("0,05%") == "ສູນຈຸດສູນຫ້າສ່ວນຮ້ອຍ"
    assert normalize("-120%") == "ລົບຮ້ອຍຊາວສ່ວນຮ້ອຍ"
    assert normalize("LAK 80%") == "LAK 80%"
    assert normalize("80% LAK") == "80% LAK"
    assert normalize("1e3") == "ໜຶ່ງ ຄູນ ສິບກຳລັງ ສາມ"
    assert normalize("1,05e-3") == ("ໜຶ່ງຈຸດສູນຫ້າ ຄູນ ສິບກຳລັງ ລົບ ສາມ")
    assert normalize("-2×10^+4") == ("ລົບ ສອງ ຄູນ ສິບກຳລັງ ບວກ ສີ່")
    assert normalize("1e3.4") == "1e3.4"
    assert normalize("1e1000001") == "ໜຶ່ງ ຄູນ ສິບກຳລັງ ລ້ານໜຶ່ງ"
    assert normalize("1e1000000000000") == "1e1000000000000"
    assert normalize("1e3%") == "1e3%"
    assert normalize("1e3 LAK") == "1e3 LAK"
    assert normalize("1.234,5") == "ພັນສອງຮ້ອຍສາມສິບສີ່ຈຸດຫ້າ"
    assert normalize("໑,໐໕") == "ໜຶ່ງຈຸດສູນຫ້າ"
    assert normalize("1.500") == "ພັນຫ້າຮ້ອຍ"
    assert normalize("-50") == "ລົບຫ້າສິບ"
    assert normalize("LAK 1.500") == "ພັນຫ້າຮ້ອຍກີບ"
    assert normalize("LAK 1,50") == "ໜຶ່ງກີບຈຸດຫ້າສູນ"
    assert normalize("₭1,05") == "ໜຶ່ງກີບຈຸດສູນຫ້າ"
    assert normalize("-1.500,25 ກີບ") == "ລົບພັນຫ້າຮ້ອຍກີບຈຸດຊາວຫ້າ"
    assert normalize("LAK 1,1234567890123456789") == "LAK 1,1234567890123456789"
    assert normalize("+LAK 1.500") == "ບວກພັນຫ້າຮ້ອຍກີບ"
    assert normalize("₭1.500") == "ພັນຫ້າຮ້ອຍກີບ"
    assert normalize("-LAK 1.500") == "ລົບພັນຫ້າຮ້ອຍກີບ"
    assert normalize("1500 ກີບ") == "ພັນຫ້າຮ້ອຍກີບ"
    assert normalize("1.500.000") == "ລ້ານຫ້າແສນ"
    assert normalize("1.000.000.000.000") == "1.000.000.000.000"
    assert LaoTextNormalizer()("ອ້າຍສອງຄົນ") == "ອ້າຍ2ຄົນ"
    assert LaoTextNormalizer()("ຂ້ອຍມີ 21 ປຶ້ມ.") == "ຂ້ອຍມີ ຊາວເອັດ ປຶ້ມ"
    assert LaoTextNormalizer()("ຂ້ອຍມີ -2,5") == ("ຂ້ອຍມີ ລົບສອງຈຸດຫ້າ")
    assert LaoTextNormalizer()("80%") == "ແປດສິບສ່ວນຮ້ອຍ"
    assert LaoTextNormalizer()("1e3") == "ຫນຶ່ງ ຄູນ ສິບກໍາລັງ ສາມ"
    assert LaoTextNormalizer()("LAK 1,500") == "ຫນຶ່ງກີບຈຸດຫ້າສູນສູນ"
    assert LaoTextNormalizer()("ລາຄາ +LAK 1.500") == ("ລາຄາ ບວກພັນຫ້າຮ້ອຍກີບ")
    assert LaoTextNormalizer()("abcສອງຄົນ") == "abcສອງຄົນ"


def test_lao_forward_parser_uses_sourced_forms_and_preserves_unsupported_spans():
    """Check Lao attested alternatives, compact composition, and boundaries.

    The examples are independently listed in Lao Lessons' number table,
    Omniglot's Lao cardinal table, and the NIU/SEAsite Lao grammar notes; they
    are not generated by the paired reverse normalizer.
    """
    from hyperion.text_norm.lao_number_normalizer import LaoWordToDigitsNumberNormalizer

    normalize = LaoWordToDigitsNumberNormalizer()
    examples = {
        "ສູນ": "0",
        "ຫນຶ່ງ": "1",
        "ສິບເອັດ": "11",
        "ຊາວເອັດ": "21",
        "ຫ້າສິບຫ້າ": "55",
        "ຮ້ອຍຫນຶ່ງ": "100",
        "ຫນຶ່ງຮ້ອຍ": "100",
        "ລ້ອຍໜຶ່ງ": "100",
        "ພັນ": "1000",
        "ພັນເອັດ": "1001",
        "ຫນຶ່ງພັນ": "1000",
        "ເຈັດພັນສາມ\u200bລ້ອຍສີ່\u200bສິບ\u200bເກົ້າ": "7349",
        "ສິບ\u200bພັນ": "10000",
        "ໝື່ນ": "10000",
        "ແສນ": "100000",
        "ລ້ອຍພັນ": "100000",
        "ຮ້ອຍພັນ": "100000",
        "ລ້ານ": "1000000",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("ຂ້ອຍມີຊາວເອັດຄົນ") == "ຂ້ອຍມີ21ຄົນ"
    assert normalize("ທີ່ຊາວເອັດ") == "ທີ່ຊາວເອັດ"
    assert normalize("ລົບຊາວເອັດ") == "ລົບຊາວເອັດ"
    assert normalize("ຊາວເອັດກີບ") == "ຊາວເອັດກີບ"
    assert normalize("ຊາວເອັດ.ຫ້າ") == "ຊາວເອັດ.ຫ້າ"
    assert normalize("ຫ້າ,ສອງ") == "5,2"
    assert normalize("ຊາວເອັດ ຄົນ ຫ້າ ຄັນ") == "21 ຄົນ 5 ຄັນ"
    assert normalize("ຫ້າ ແລະ ສອງ") == "5 ແລະ 2"
    assert normalize("ລ້ານໜຶ່ງ") == "ລ້ານໜຶ່ງ"
    assert normalize("ຊາວເອັດຄຳ") == "ຊາວເອັດຄຳ"


def test_hawaiian_cardinals_follow_hawaiian_grammar_composition():
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianDigitsToWordsNumberNormalizer,
        HawaiianWordToDigitsNumberNormalizer,
    )

    normalize = HawaiianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ʻole",
        "1": "ʻekahi",
        "2": "ʻelua",
        "3": "ʻekolu",
        "4": "ʻehā",
        "5": "ʻelima",
        "6": "ʻeono",
        "7": "ʻehiku",
        "8": "ʻewalu",
        "9": "ʻeiwa",
        "10": "ʻumi",
        "11": "ʻumikūmākahi",
        "12": "ʻumikūmālua",
        "19": "ʻumikūmāiwa",
        "20": "iwakālua",
        "21": "iwakāluakūmākahi",
        "29": "iwakāluakūmāiwa",
        "30": "kanakolu",
        "31": "kanakolukūmākahi",
        "40": "kanahā",
        "50": "kanalima",
        "60": "kanaono",
        "70": "kanahiku",
        "80": "kanawalu",
        "90": "kanaiwa",
        "100": "hoʻokahi haneli",
        "200": "ʻelua haneli",
        "1000": "kaukani",
        "4000": "ʻehā kaukani",
        "10000": "ʻumi kaukani",
        "100000": "hoʻokahi haneli kaukani",
        "1000000": "miliona",
        "5000000": "ʻelima miliona",
        "1000000000": "piliona",
        "2000000000": "ʻelua piliona",
        "1000000001": "piliona a me ʻekahi",
        "999999999999": (
            "ʻeiwa haneli kanaiwakūmāiwa piliona "
            "ʻeiwa haneli kanaiwakūmāiwa miliona "
            "ʻeiwa haneli kanaiwakūmāiwa kaukani "
            "ʻeiwa haneli kanaiwakūmāiwa"
        ),
        "109": "hoʻokahi haneli a me ʻeiwa",
        "3002": "ʻekolu kaukani a me ʻelua",
        "4352": "ʻehā kaukani ʻekolu haneli kanalimakūmālua",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("1000001 1.5 -2 2024-10-22") == (
        "miliona a me ʻekahi ʻekahi kiko kekimala ʻelima emi ʻelua 2024-10-22"
    )
    assert (
        HawaiianWordToDigitsNumberNormalizer()("ʻelua piliona a me ʻekahi")
        == "2000000001"
    )
    assert (
        HawaiianWordToDigitsNumberNormalizer()(examples["999999999999"])
        == "999999999999"
    )
    assert HawaiianTextNormalizer()("Loaʻa iaʻu nā puke 21.") == (
        "loaʻa iaʻu nā puke iwakāluakūmākahi"
    )
    assert HawaiianTextNormalizer()("Loaʻa iaʻu 2,000,000,000.") == (
        "loaʻa iaʻu ʻelua piliona"
    )


def test_hawaiian_explicit_usd_amounts_use_sourced_money_terms():
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianDigitsToWordsNumberNormalizer,
    )

    normalize = HawaiianDigitsToWordsNumberNormalizer()
    assert normalize("USD 10.50") == "ʻumi kālā me kanalima keneka"
    assert normalize("USD 2,000,000.50") == ("ʻelua miliona kālā me kanalima keneka")
    assert HawaiianTextNormalizer()("Budget: USD 2,000,000.50") == (
        "budget ʻelua miliona kālā me kanalima keneka"
    )
    assert normalize("USD 999,999,999,999") == (
        "ʻeiwa haneli kanaiwakūmāiwa piliona "
        "ʻeiwa haneli kanaiwakūmāiwa miliona "
        "ʻeiwa haneli kanaiwakūmāiwa kaukani "
        "ʻeiwa haneli kanaiwakūmāiwa kālā"
    )
    assert normalize("US$1") == "hoʻokahi kālā"
    assert normalize("50 USD") == "kanalima kālā"
    assert normalize("USD 0.50") == "kanalima keneka"
    assert normalize("-USD 10.50") == "emi ʻumi kālā me kanalima keneka"
    assert HawaiianTextNormalizer()("USD 10.50") == "ʻumi kālā me kanalima keneka"
    for unsupported in (
        "$10.50",
        "USD 10.555",
        "USD 0.00",
        "1000000000000 USD",
    ):
        assert normalize(unsupported) == unsupported


def test_hawaiian_integer_percentages_use_sourced_term():
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianDigitsToWordsNumberNormalizer,
    )

    normalize = HawaiianDigitsToWordsNumberNormalizer()
    assert normalize("5%") == "ʻelima pākēneka"
    assert normalize("0%") == "ʻole pākēneka"
    assert normalize("0.0%") == "ʻole kiko kekimala ʻole pākēneka"
    assert normalize("50％") == "kanalima pākēneka"
    assert HawaiianTextNormalizer()("0%") == "ʻole pākēneka"
    assert HawaiianTextNormalizer()("Ua piʻi ka ʻauhau he 5%.") == (
        "ua piʻi ka ʻauhau he ʻelima pākēneka"
    )
    for unsupported in (
        "+5%",
        "005%",
        "5%foo",
        "USD 10.50%",
    ):
        assert normalize(unsupported) == unsupported


def test_hawaiian_decimal_sign_and_scientific_expressions():
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianDigitsToWordsNumberNormalizer,
    )

    normalize = HawaiianDigitsToWordsNumberNormalizer()
    examples = {
        "0.05": "ʻole kiko kekimala ʻole ʻelima",
        "1.05": "ʻekahi kiko kekimala ʻole ʻelima",
        "-2.5": "emi ʻelua kiko kekimala ʻelima",
        "5.5%": "ʻelima kiko kekimala ʻelima pākēneka",
        "−5.05%": "emi ʻelima kiko kekimala ʻole ʻelima pākēneka",
        "3.2e4": ("ʻekolu kiko kekimala ʻelua hoʻonui i ka ʻumi pāhoʻonui ʻehā"),
        "1e1000001": ("ʻekahi hoʻonui i ka ʻumi pāhoʻonui miliona a me ʻekahi"),
        "−3.20 × 10^-4": (
            "emi ʻekolu kiko kekimala ʻelua ʻole hoʻonui i ka ʻumi "
            "pāhoʻonui emi ʻehā"
        ),
        "3.2e4%": (
            "ʻekolu kiko kekimala ʻelua hoʻonui i ka ʻumi " "pāhoʻonui ʻehā pākēneka"
        ),
        "−3.20 × 10^-4%": (
            "emi ʻekolu kiko kekimala ʻelua ʻole hoʻonui i ka ʻumi "
            "pāhoʻonui emi ʻehā pākēneka"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    from hyperion.text_norm.hawaiian_text_normalizer import HawaiianTextNormalizer

    assert HawaiianTextNormalizer()("3.2e4") == examples["3.2e4"]
    assert HawaiianTextNormalizer()("He 3.2e4%.") == (
        "he ʻekolu kiko kekimala ʻelua hoʻonui i ka ʻumi " "pāhoʻonui ʻehā pākēneka"
    )
    for unsupported in (
        "+2.5",
        "+1e3",
        "1e",
        "01e3",
        "1e1000000000000",
        "1000000000000e3",
        "USD 1e3",
        "1e3%%",
        "01e3%",
        "+1e3%",
        "USD 1e3%",
        "1e3% USD",
        "1e1000000000000%",
        "1.2.3",
    ):
        assert normalize(unsupported) == unsupported, unsupported


def test_hawaiian_explicit_positive_integers_use_sourced_term():
    from hyperion.text_norm.hawaiian_number_normalizer import (
        HawaiianDigitsToWordsNumberNormalizer,
    )

    normalize = HawaiianDigitsToWordsNumberNormalizer()
    assert normalize("+1, +7, +21") == (
        "helu piha ʻiʻo ʻekahi, helu piha ʻiʻo ʻehiku, "
        "helu piha ʻiʻo iwakāluakūmākahi"
    )
    assert normalize("+٧") == "helu piha ʻiʻo ʻehiku"
    from hyperion.text_norm.hawaiian_text_normalizer import HawaiianTextNormalizer

    assert HawaiianTextNormalizer()("+7") == "helu piha ʻiʻo ʻehiku"
    for unsupported in ("+0", "+01", "+7.5", "+7%", "+1e3", "2+3"):
        assert normalize(unsupported) == unsupported, unsupported


def test_luxembourgish_cardinals_follow_speak_lu_compound_spelling():
    from hyperion.text_norm.luxembourgish_number_normalizer import (
        LuxembourgishDigitsToWordsNumberNormalizer,
    )

    normalize = LuxembourgishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "null",
        "1": "eent",
        "2": "zwee",
        "3": "dräi",
        "5": "fënnef",
        "9": "néng",
        "10": "zéng",
        "11": "eelef",
        "12": "zwielef",
        "13": "dräizéng",
        "18": "uechtzéng",
        "19": "nonzéng",
        "20": "zwanzeg",
        "21": "eenanzwanzeg",
        "22": "zweeanzwanzeg",
        "29": "nénganzwanzeg",
        "30": "drësseg",
        "40": "véierzeg",
        "50": "fofzeg",
        "60": "sechzeg",
        "70": "siwwenzeg",
        "80": "achtzeg",
        "90": "nonzeg",
        "99": "néngannonzeg",
        "100": "honnert",
        "101": "honnerteent",
        "110": "honnertzéng",
        "125": "honnertfënnefanzwanzeg",
        "200": "zweehonnert",
        "999": "nénghonnertnéngannonzeg",
        "1000": "dausend",
        "2000": "zweedausend",
        "2026": "zweedausendsechsanzwanzeg",
        "1000000": "eng millioun",
        "2000000": "zwou milliounen",
        "3000000": "dräi milliounen",
        "40000000": "véierzeg milliounen",
        "1000000000": "eng milliard",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("2%") == "zwee prozent"
    assert normalize("17 Prozent") == "siwwenzéng prozent"
    assert normalize("-2") == "minus zwee"
    assert normalize("−21") == "minus eenanzwanzeg"
    assert normalize("0,05 €") == "fënnef cent"
    assert normalize("0,15 EUR") == "fofzéng cent"
    assert normalize("0,50 €") == "fofzeg cent"
    assert normalize("1,50 €") == "eent Euro fofzeg"
    assert normalize("+1,50 €") == "plus eent Euro fofzeg"
    assert normalize("+0,05 EUR") == "plus fënnef cent"
    assert normalize("1,5") == "eent komma fënnef"
    assert normalize("0,05") == "null komma null fënnef"
    assert normalize("12,50") == "zwielef komma fënnef null"
    assert normalize("-2,5") == "minus zwee komma fënnef"
    assert normalize("+0,05") == "plus null komma null fënnef"
    assert normalize("1,05%") == "eent komma null fënnef prozent"
    assert normalize("−12,50 Prozent") == "minus zwielef komma fënnef null prozent"
    assert normalize("1.234,05") == "dausendzweehonnertvéierandrësseg komma null fënnef"
    assert normalize("EUR 40000000") == "véierzeg milliounen Euro"

    assert normalize("1000001 1000000001 1.5 2024-10-22") == (
        "eng millioun eent eng milliard eent 1.5 2024-10-22"
    )
    from hyperion.text_norm.luxembourgish_text_normalizer import (
        LuxembourgishTextNormalizer,
    )

    assert LuxembourgishTextNormalizer()("Ech hunn 21 Bicher.") == (
        "ech hunn eenanzwanzeg bicher"
    )
    assert LuxembourgishTextNormalizer()("1000000000") == "eng milliard"
    assert LuxembourgishTextNormalizer()("1000000001") == "eng milliard eent"
    assert LuxembourgishTextNormalizer()("2000000000") == "zwou Milliarden"
    assert LuxembourgishTextNormalizer()("3000000000") == "dräi Milliarden"
    assert LuxembourgishTextNormalizer()("21000000000") == "eenanzwanzeg Milliarden"
    assert LuxembourgishTextNormalizer()("-2000000000") == "minus zwou Milliarden"
    assert LuxembourgishTextNormalizer()("−3000000000") == "minus dräi Milliarden"
    assert LuxembourgishTextNormalizer()("2100000001") == (
        "zwou Milliarden honnert milliounen eent"
    )
    assert LuxembourgishTextNormalizer()("De Präis ass 2% méi héich.") == (
        "de präis ass zwee prozent méi héich"
    )
    assert LuxembourgishTextNormalizer()("Et si -2 Grad.") == "et si minus zwee grad"
    assert LuxembourgishTextNormalizer()("D'Temperatur ass -2,5 Grad.") == (
        "d temperatur ass minus zwee komma fënnef grad"
    )
    assert LuxembourgishTextNormalizer()("De Präis ass 12,5% méi héich.") == (
        "de präis ass zwielef komma fënnef prozent méi héich"
    )
    assert LuxembourgishTextNormalizer()("Dat kascht 0,05 €.") == (
        "dat kascht fënnef cent"
    )
    assert LuxembourgishTextNormalizer()("Dat kascht +1,50 €.") == (
        "dat kascht plus eent Euro fofzeg"
    )
    text_normalizer = LuxembourgishTextNormalizer()
    assert text_normalizer("EUR 1.000.001") == "eng millioun eent Euro"
    for unsupported, expected in (
        ("EUR 1,00", "eur 1,00"),
        ("+EUR 1,05", "plus eent Euro fënnef"),
    ):
        assert text_normalizer(unsupported) == expected


def test_turkmen_cardinals_follow_descriptive_grammar_composition():
    from hyperion.text_norm.turkmen_number_normalizer import (
        TurkmenDigitsToWordsNumberNormalizer,
    )

    normalize = TurkmenDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nol",
        "1": "bir",
        "2": "iki",
        "3": "üç",
        "4": "dört",
        "5": "bäş",
        "6": "alty",
        "7": "ýedi",
        "8": "sekiz",
        "9": "dokuz",
        "10": "on",
        "11": "on bir",
        "12": "on iki",
        "19": "on dokuz",
        "20": "ýigrimi",
        "21": "ýigrimi bir",
        "30": "otuz",
        "40": "kyrk",
        "50": "elli",
        "60": "altmyş",
        "70": "ýetmiş",
        "80": "segsen",
        "90": "togsan",
        "99": "togsan dokuz",
        "100": "ýüz",
        "101": "ýüz bir",
        "200": "iki ýüz",
        "999": "dokuz ýüz togsan dokuz",
        "1000": "müň",
        "2000": "iki müň",
        "1000000": "bir million",
        "1352647": "bir million üç ýüz elli iki müň alty ýüz kyrk ýedi",
        "1000000000": "bir milliard",
        "999999999": (
            "dokuz ýüz togsan dokuz million dokuz ýüz togsan dokuz müň "
            "dokuz ýüz togsan dokuz"
        ),
        "999999999999": (
            "dokuz ýüz togsan dokuz milliard dokuz ýüz togsan dokuz million "
            "dokuz ýüz togsan dokuz müň dokuz ýüz togsan dokuz"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("1,05") == "bir otur nol bäş"
    assert normalize("−2") == "otrisatel iki"
    assert normalize("+2") == "položitel iki"
    assert normalize("+2,05") == "položitel iki otur nol bäş"
    assert normalize("+25%") == "položitel ýigrimi bäş göterim"
    assert normalize("25%") == "ýigrimi bäş göterim"
    assert normalize("TMT 1,2") == "bir manat we ýigrimi teňňe"
    assert normalize("−2,05 TMT") == "otrisatel iki manat we bäş teňňe"
    assert normalize("+TMT 2,05") == "položitel iki manat we bäş teňňe"
    assert normalize("+2 + 3") == "+2 + 3"
    assert normalize("1,234 1,234 TMT 2024-10-22") == ("1,234 1,234 TMT 2024-10-22")
    assert normalize("1000000000000 1.5 2024-10-22") == ("1000000000000 1.5 2024-10-22")


def test_turkmen_text_normalizer_expands_supported_rich_numeric_forms():
    from hyperion.text_norm.turkmen_text_normalizer import TurkmenTextNormalizer

    normalize = TurkmenTextNormalizer()
    assert normalize("TMT 1,2") == "bir manat we ýigrimi teňňe"
    assert normalize("25%") == "ýigrimi bäş göterim"
    assert normalize("+TMT 2,05") == "položitel iki manat we bäş teňňe"
    assert normalize("+2 + 3") == "+2 + 3"
    assert normalize("2024-10-22") == "2024-10-22"


def test_turkmen_scientific_notation_with_explicit_tmt_currency():
    from hyperion.text_norm.turkmen_number_normalizer import (
        TurkmenDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.turkmen_text_normalizer import TurkmenTextNormalizer

    normalize = TurkmenDigitsToWordsNumberNormalizer()
    text_normalize = TurkmenTextNormalizer()
    examples = {
        "2e4 TMT": "iki köpeltmek on dereje dört manat",
        "TMT 2e4": "iki köpeltmek on dereje dört manat",
        "TMT +2e4": "položitel iki köpeltmek on dereje dört manat",
        "−TMT 3,5×10^-2": (
            "otrisatel üç otur bäş köpeltmek on dereje otrisatel iki manat"
        ),
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected

    for unsupported in (
        "TMT +−2e3",
        "TMT 01e3",
        "01e3 TMT",
        "TMT 1e99999999999999",
        "2e4 USD",
        "2e4% TMT",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("01e3") == "01e3"


def test_bashkir_cardinals_follow_simple_and_compound_number_rules():
    from hyperion.text_norm.bashkir_number_normalizer import (
        BashkirDigitsToWordsNumberNormalizer,
    )

    normalize = BashkirDigitsToWordsNumberNormalizer()
    examples = {
        "0": "нуль",
        "1": "бер",
        "2": "ике",
        "3": "өс",
        "4": "дүрт",
        "5": "биш",
        "6": "алты",
        "7": "ете",
        "8": "һигеҙ",
        "9": "туғыҙ",
        "10": "ун",
        "11": "ун бер",
        "12": "ун ике",
        "19": "ун туғыҙ",
        "20": "егерме",
        "21": "егерме бер",
        "29": "егерме туғыҙ",
        "30": "утыҙ",
        "40": "ҡырҡ",
        "50": "илле",
        "60": "алтмыш",
        "70": "етмеш",
        "80": "һикһән",
        "90": "туҡһан",
        "99": "туҡһан туғыҙ",
        "100": "йөҙ",
        "201": "ике йөҙ бер",
        "200": "ике йөҙ",
        "1946": "бер мең туғыҙ йөҙ ҡырҡ алты",
        "1000000": "миллион",
        "1000001": "бер миллион бер",
        "1000000000": "миллиард",
        "1000000001": "бер миллиард бер",
        "999999999999": (
            "туғыҙ йөҙ туҡһан туғыҙ миллиард туғыҙ йөҙ туҡһан туғыҙ миллион "
            "туғыҙ йөҙ туҡһан туғыҙ мең туғыҙ йөҙ туҡһан туғыҙ"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("1000000000 999999999999 1000000000000 1.5 -2 2024-10-22") == (
        "миллиард туғыҙ йөҙ туҡһан туғыҙ миллиард туғыҙ йөҙ туҡһан туғыҙ миллион "
        "туғыҙ йөҙ туҡһан туғыҙ мең туғыҙ йөҙ туҡһан туғыҙ 1000000000000 "
        "1.5 тиҫкәре ике 2024-10-22"
    )
    from hyperion.text_norm.bashkir_text_normalizer import BashkirTextNormalizer

    assert BashkirTextNormalizer()("Миндә 21 китап.") == "миндә егерме бер китап"
    assert BashkirTextNormalizer()("Миндә бер йөҙ ҙә етмеш ете китап.") == (
        "миндә йөҙ етмеш ете китап"
    )
    assert BashkirTextNormalizer()("Бер китап кәрәк.") == "бер китап кәрәк"


def test_bashkir_decimals_negatives_percentages_and_rubles():
    from hyperion.text_norm.bashkir_number_normalizer import (
        BashkirDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.bashkir_text_normalizer import BashkirTextNormalizer

    normalize = BashkirDigitsToWordsNumberNormalizer()
    examples = {
        "-2": "тиҫкәре ике",
        "−2,5": "тиҫкәре ике бөтөн ундан биш",
        "+2": "плюс ике",
        "+2,5": "плюс ике бөтөн ундан биш",
        "1,2": "бер бөтөн ундан ике",
        "4,75": "дүрт бөтөн йөҙҙән етмеш биш",
        "3%": "өс процент",
        "50%": "илле процент",
        "+50%": "плюс илле процент",
        "RUB 50,20": "илле һум егерме тин",
        "+RUB 5": "плюс биш һум",
        "RUB +5": "плюс биш һум",
        "₽1,50": "бер һум илле тин",
        "1,50 RUB": "бер һум илле тин",
        "RUB 0,00": "нуль һум",
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert BashkirTextNormalizer()(expression) == expected

    for unsupported in (
        "2024-01-02",
        "1.5",
        "1,234",
        "01,5",
        "0002",
        "$5",
    ):
        assert normalize(unsupported) == unsupported


def test_bashkir_scientific_notation_is_rendered_without_evaluation():
    from hyperion.text_norm.bashkir_number_normalizer import (
        BashkirDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.bashkir_text_normalizer import BashkirTextNormalizer

    normalize = BashkirDigitsToWordsNumberNormalizer()
    text_normalize = BashkirTextNormalizer()
    examples = {
        "2e4": "ике тапҡыр ун дәрәжә күрһәткесе дүрт",
        "3,5×10^-3": ("өс бөтөн ундан биш тапҡыр ун дәрәжә күрһәткесе тиҫкәре өс"),
        "−1e2": "тиҫкәре бер тапҡыр ун дәрәжә күрһәткесе ике",
        "1e+2": "бер тапҡыр ун дәрәжә күрһәткесе плюс ике",
        "+1e2": "плюс бер тапҡыр ун дәрәжә күрһәткесе ике",
        "+3,5×10^+3": ("плюс өс бөтөн ундан биш тапҡыр ун дәрәжә күрһәткесе плюс өс"),
        "1e1000000000": "бер тапҡыр ун дәрәжә күрһәткесе миллиард",
        "2e4 RUB": "ике тапҡыр ун дәрәжә күрһәткесе дүрт һум",
        "RUB 2e4": "ике тапҡыр ун дәрәжә күрһәткесе дүрт һум",
        "₽3,5×10^-3": ("өс бөтөн ундан биш тапҡыр ун дәрәжә күрһәткесе тиҫкәре өс һум"),
        "−RUB 2e4": "тиҫкәре ике тапҡыр ун дәрәжә күрһәткесе дүрт һум",
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected

    for unsupported in (
        "1,234e2",  # More than two fractional places.
        "01e2",  # Leading zero may identify a code.
        "RUB 2e4%",  # Currency and percentage attachment is ambiguous.
        "RUB +−2e4",  # Conflicting signs are malformed.
        "RUB 01e2",  # Leading zero may identify a code.
        "RUB 2,345e4",  # Scientific mantissas support at most two decimals.
        "1e",
    ):
        assert normalize(unsupported) == unsupported
    scientific_percentages = {
        "2e4%": "ике тапҡыр ун дәрәжә күрһәткесе дүрт процент",
        "−3,5×10^-3%": (
            "тиҫкәре өс бөтөн ундан биш тапҡыр ун дәрәжә күрһәткесе "
            "тиҫкәре өс процент"
        ),
        "+1e+2%": "плюс бер тапҡыр ун дәрәжә күрһәткесе плюс ике процент",
    }
    for expression, expected in scientific_percentages.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected
    assert text_normalize("Ҡиммәте: 2e4 RUB.") == (
        "ҡиммәте ике тапҡыр ун дәрәжә күрһәткесе дүрт һум"
    )


def test_shona_percentages_and_signed_values_preserve_unsupported_dates():
    text_normalize = ShonaTextNormalizer()
    assert text_normalize("10% 20% 95%") == (
        "zvinhu gumi kubva muzana zvinhu makumi maviri kubva muzana "
        "makumi mapfumbamwe nezvishanu kubva muzana"
    )
    assert text_normalize("-20% −95%") == (
        "mainasi zvinhu makumi maviri kubva muzana mainasi "
        "makumi mapfumbamwe nezvishanu kubva muzana"
    )
    assert text_normalize("25%") == "25%"
    assert text_normalize("Ndine -2, asi −5.") == (
        "ndine mainasi piri asi mainasi shanu"
    )
    assert text_normalize("2024-01-02 USD -5") == ("2024-01-02 usd mainasi shanu")


def test_amharic_cardinals_follow_documented_geez_spelling():
    from hyperion.text_norm.amharic_number_normalizer import (
        AmharicDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.amharic_text_normalizer import AmharicTextNormalizer

    normalize = AmharicDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ዜሮ",
        "1": "አንድ",
        "2": "ሁለት",
        "3": "ሶስት",
        "4": "አራት",
        "5": "አምስት",
        "6": "ስድስት",
        "7": "ሰባት",
        "8": "ስምንት",
        "9": "ዘጠኝ",
        "10": "አስር",
        "11": "አስራ አንድ",
        "12": "አስራ ሁለት",
        "19": "አስራ ዘጠኝ",
        "20": "ሀያ",
        "21": "ሀያ አንድ",
        "30": "ሰላሳ",
        "40": "አርባ",
        "50": "አምሳ",
        "60": "ስልሳ",
        "70": "ሰባ",
        "80": "ሰማኒያ",
        "90": "ዘጠና",
        "99": "ዘጠና ዘጠኝ",
        "100": "አንድ መቶ",
        "101": "አንድ መቶ አንድ",
        "200": "ሁለት መቶ",
        "1000": "አንድ ሺህ",
        "1000000": "አንድ ሚሊዮን",
        # ANRSEB Grade 4 mathematics lists these scale names and exercises
        # reading composed values above one billion.
        "1000000000": "አንድ ቢሊዮን",
        "100000000000": "መቶ ቢሊዮን",
        "1523126748": (
            "አንድ ቢሊዮን አምስት መቶ ሀያ ሶስት ሚሊዮን " "አንድ መቶ ሀያ ስድስት ሺህ ሰባት መቶ አርባ ስምንት"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000001 1.5 -2 2024-10-22") == (
        "አንድ ሚሊዮን አንድ አንድ ነጥብ አምስት " "አሉታዊ ሁለት 2024-10-22"
    )
    assert normalize("22.44") == "ሀያ ሁለት ነጥብ አርባ አራት"
    assert normalize("1.05") == "አንድ ነጥብ ዜሮ አምስት"
    assert normalize("30%") == "ሰላሳ በመቶ"
    assert normalize("+5") == "አዎንታዊ አምስት"
    assert normalize("+2.5") == "አዎንታዊ ሁለት ነጥብ አምስት"
    assert normalize("+30%") == "አዎንታዊ ሰላሳ በመቶ"
    assert normalize("2 + 3, 2+3=5, 2 - 3") == "2 + 3, 2+3=5, 2 - 3"
    assert normalize("−2.5") == "አሉታዊ ሁለት ነጥብ አምስት"
    assert normalize("1,000.5") == "አንድ ሺህ ነጥብ አምስት"
    assert normalize("1000001.5") == "አንድ ሚሊዮን አንድ ነጥብ አምስት"
    assert normalize("ETB 1") == "አንድ ብር"
    assert normalize("ETB 70.83") == "ሰባ ብር ከሰማኒያ ሶስት ሳንቲም"
    assert normalize("+ETB 1") == "አዎንታዊ አንድ ብር"
    assert normalize("ETB +1.50") == "አዎንታዊ አንድ ብር ከአምሳ ሳንቲም"
    assert normalize("Br 70.83") == "ሰባ ብር ከሰማኒያ ሶስት ሳንቲም"
    assert normalize("1.50 Br") == "አንድ ብር ከአምሳ ሳንቲም"
    assert normalize("1.50 ብር") == "አንድ ብር ከአምሳ ሳንቲም"
    assert normalize("−ETB 0.50") == "አሉታዊ አምሳ ሳንቲም"
    assert normalize("−Br 0.50") == "አሉታዊ አምሳ ሳንቲም"
    assert normalize("ETB 0.00") == "ዜሮ ብር"
    assert normalize("ETB 1.234") == "ETB 1.234"
    assert normalize("ETB 12,34.50") == "ETB 12,34.50"
    assert normalize("ETB 1.5 million") == "ETB 1.5 million"
    assert normalize("1,000 ብር ሚሊዮን") == "1,000 ብር ሚሊዮን"
    assert normalize("$12") == "$12"
    assert normalize("9.2×10^7") == ("ዘጠኝ ነጥብ ሁለት ሲባዛ አስር ርቢ ሰባት")
    assert normalize("4.01 x 10**10") == ("አራት ነጥብ ዜሮ አንድ ሲባዛ አስር ርቢ አስር")
    assert normalize("1.2e-3") == ("አንድ ነጥብ ሁለት ሲባዛ አስር ርቢ አሉታዊ ሶስት")
    assert normalize("−2.5E+2") == ("አሉታዊ ሁለት ነጥብ አምስት ሲባዛ አስር ርቢ አዎንታዊ ሁለት")
    assert normalize("1e1000001") == ("አንድ ሲባዛ አስር ርቢ አንድ ሚሊዮን አንድ")
    assert normalize("1e1000000000000") == "1e1000000000000"
    assert normalize("1e+") == "1e+"
    assert normalize("ETB 1e3") == "ETB 1e3"
    assert normalize("Br 1e3") == "Br 1e3"
    assert normalize("1e3%; 1.5e-3%; +2×10^4%") == (
        "አንድ ሲባዛ አስር ርቢ ሶስት በመቶ; "
        "አንድ ነጥብ አምስት ሲባዛ አስር ርቢ አሉታዊ ሶስት በመቶ; "
        "አዎንታዊ ሁለት ሲባዛ አስር ርቢ አራት በመቶ"
    )
    for unsupported in (
        "01e3%",
        "ETB 1e3%",
        "1e3% ETB",
        "1e3%%",
        "1e1000000000000%",
    ):
        assert normalize(unsupported) == unsupported
    assert AmharicTextNormalizer()("ETB 70.83") == ("ሰባ ብር ከሰማኒያ ሶስት ሳንቲም")
    assert AmharicTextNormalizer()("Br 70.83") == ("ሰባ ብር ከሰማኒያ ሶስት ሳንቲም")
    assert AmharicTextNormalizer()("ውጤቱ +5.") == "ውጤቱ አዎንታዊ አምስት"
    assert AmharicTextNormalizer()("9.2×10^7") == ("ዘጠኝ ነጥብ ሁለት ሲባዛ አስር ርቢ ሰባት")
    assert AmharicTextNormalizer()("ምጣኔው 1e3%.") == ("ምጣኔው አንድ ሲባዛ አስር ርቢ ሶስት በመቶ")


def test_amharic_reverse_normalizer_preserves_calendar_and_clock_context():
    from hyperion.text_norm.amharic_number_normalizer import (
        AmharicDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.amharic_text_normalizer import AmharicTextNormalizer

    reverse = AmharicDigitsToWordsNumberNormalizer()
    assert reverse("ጥር 20 ቀን") == "ጥር 20 ቀን"
    assert reverse("20 ጥር") == "20 ጥር"
    assert reverse("2015 ዓ.ም.") == "2015 ዓ.ም."
    assert reverse("2 ሰዓት") == "2 ሰዓት"
    assert reverse("2 ሰዓት 30 ደቂቃ") == "2 ሰዓት 30 ደቂቃ"
    assert reverse("10 ተኩል") == "10 ተኩል"
    assert reverse("10:30 ከሰዓት በኋላ") == "10:30 ከሰዓት በኋላ"

    normalize = AmharicTextNormalizer()
    assert normalize("ጥር 20 ቀን") == "ጥር 20 ቀን"
    assert normalize("2015 ዓ.ም.") == "2015 ዓ ም"
    assert normalize("2 ሰዓት") == "2 ሰዓት"
    assert normalize("2 ሰዓት 30 ደቂቃ") == "2 ሰዓት 30 ደቂቃ"


def test_amharic_text_normalizer_canonicalizes_attested_cardinal_aliases():
    from hyperion.text_norm.amharic_text_normalizer import AmharicTextNormalizer

    normalize = AmharicTextNormalizer()
    assert normalize("ሀምሳ ነው።") == "አምሳ ነው"
    assert normalize("አሥር ነው።") == "አስር ነው"
    assert normalize("አንድ መጽሐፍ አለኝ።") == "አንድ መጽሐፍ አለኝ"


def test_tatar_cardinals_follow_contemporary_tatar_grammar():
    from hyperion.text_norm.tatar_number_normalizer import (
        TatarDigitsToWordsNumberNormalizer,
    )

    normalize = TatarDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ноль",
        "1": "бер",
        "2": "ике",
        "3": "өч",
        "4": "дүрт",
        "5": "биш",
        "6": "алты",
        "7": "җиде",
        "8": "сигез",
        "9": "тугыз",
        "10": "ун",
        "11": "унбер",
        "12": "унике",
        "19": "унтугыз",
        "20": "егерме",
        "21": "егерме бер",
        "29": "егерме тугыз",
        "30": "утыз",
        "40": "кырык",
        "50": "илле",
        "60": "алтмыш",
        "70": "җитмеш",
        "80": "сиксән",
        "90": "туксан",
        "99": "туксан тугыз",
        "100": "йөз",
        "101": "йөз бер",
        "200": "ике йөз",
        "1000": "мең",
        "3579": "өч мең биш йөз җитмеш тугыз",
        "300684": "өч йөз мең алты йөз сиксән дүрт",
        "1000000": "миллион",
        "1200000": "бер миллион ике йөз мең",
        "1000000000": "миллиард",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("1000000000000 1.5 -2 2024-10-22") == (
        "1000000000000 1.5 тискәре ике 2024-10-22"
    )
    from hyperion.text_norm.tatar_text_normalizer import TatarTextNormalizer

    assert TatarTextNormalizer()("Мин 21 китап укыдым.") == (
        "мин егерме бер китап укыдым"
    )


def test_tatar_decimals_negatives_percentages_and_rubles():
    from hyperion.text_norm.tatar_number_normalizer import (
        TatarDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.tatar_text_normalizer import TatarTextNormalizer

    normalize = TatarDigitsToWordsNumberNormalizer()
    examples = {
        "-2": "тискәре ике",
        "−2,5": "тискәре ике бөтен уннан биш",
        "+5": "уңай биш",
        "+5,2": "уңай биш бөтен уннан ике",
        "+5%": "уңай биш процент",
        "3,5%": "өч бөтен уннан биш процент",
        "9,2%": "тугыз бөтен уннан ике процент",
        "4,75": "дүрт бөтен йөздән җитмеш биш",
        "RUB 50,20": "илле сум егерме тиен",
        "₽1,50": "бер сум илле тиен",
        "1,50 RUB": "бер сум илле тиен",
        "RUB 0,00": "ноль сум",
        "RUB +5": "уңай биш сум",
        "+₽5": "уңай биш сум",
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert TatarTextNormalizer()(expression) == expected

    for unsupported in (
        "2024-01-02",
        "1.5",
        "1,234",
        "01,5",
        "0002",
        "$5",
        "RUB 1,234",
    ):
        assert normalize(unsupported) == unsupported


def test_tatar_numeric_ordinals_use_sourced_suffix_harmony():
    from hyperion.text_norm.tatar_number_normalizer import (
        TatarDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.tatar_text_normalizer import TatarTextNormalizer

    normalize = TatarDigitsToWordsNumberNormalizer()
    text_normalize = TatarTextNormalizer()
    examples = {
        "1нче": "беренче",
        "2 нче": "икенче",
        "4нче йорт": "дүртенче йорт",
        "26 нчы апрель": "егерме алтынчы апрель",
        "89нчы": "сиксән тугызынчы",
        "1001нче ел": "бер мең беренче ел",
        "1 001 нче": "бер мең беренче",
        "1000000000нчы": "миллиардынчы",
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected

    for unsupported in (
        "0нчы",
        "01нче",
        "1000000000000нче",
        "1,5нче",
        "1 2 3нче",
        "2024-10нче",
    ):
        assert normalize(unsupported) == unsupported


def test_tatar_scientific_notation_is_spelled_without_evaluating_the_exponent():
    from hyperion.text_norm.tatar_number_normalizer import (
        TatarDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.tatar_text_normalizer import TatarTextNormalizer

    normalize = TatarDigitsToWordsNumberNormalizer()
    text_normalize = TatarTextNormalizer()
    examples = {
        "2,5e4": "ике бөтен уннан биш тапкыр ун дәрәҗә күрсәткече дүрт",
        "3,20×10^-3": ("өч бөтен йөздән егерме тапкыр ун дәрәҗә күрсәткече тискәре өч"),
        "−1e2": "тискәре бер тапкыр ун дәрәҗә күрсәткече ике",
        "RUB 2,5e4": ("ике бөтен уннан биш тапкыр ун дәрәҗә күрсәткече дүрт сум"),
        "2e3 RUB": "ике тапкыр ун дәрәҗә күрсәткече өч сум",
        "2,5e4%": ("ике бөтен уннан биш тапкыр ун дәрәҗә күрсәткече дүрт процент"),
        "−1,25×10^-2%": (
            "тискәре бер бөтен йөздән егерме биш тапкыр ун дәрәҗә "
            "күрсәткече тискәре ике процент"
        ),
        "₽−1,25×10^-2": (
            "тискәре бер бөтен йөздән егерме биш тапкыр ун дәрәҗә "
            "күрсәткече тискәре ике сум"
        ),
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected

    for unsupported in (
        "1,234e2",  # More fractional places than the sourced decimal convention.
        "01e2",  # Leading zero could indicate an identifier.
        "1e1000000000000",  # Exponent outside the validated cardinal bound.
        "1,234e2%",  # More fractional places than the sourced decimal convention.
        "RUB 2e3%",  # A percent attachment is outside the supported amount form.
        "RUB 01e2",  # Leading zero could indicate an identifier.
        "1e",
    ):
        assert normalize(unsupported) == unsupported

    assert normalize("+2,5e+4") == (
        "уңай ике бөтен уннан биш тапкыр ун дәрәҗә күрсәткече уңай дүрт"
    )
    assert normalize("+5 + 2") == "+5 + 2"
    assert normalize("2+3") == "2+3"


def test_lingala_cardinals_use_independently_attested_values():
    from hyperion.text_norm.lingala_number_normalizer import (
        LingalaDigitsToWordsNumberNormalizer,
    )

    normalize = LingalaDigitsToWordsNumberNormalizer()
    examples = {
        "0": "libungutulu",
        "1": "mókó",
        "2": "míbalé",
        "3": "mísáto",
        "4": "mínei",
        "5": "mítáno",
        "6": "motóbá",
        "7": "nsambo",
        "8": "mwámbe",
        "9": "libwá",
        "10": "zómi",
        "11": "zómi na mókó",
        "12": "zómi na míbalé",
        "19": "zómi na libwá",
        "20": "ntúkú míbalé",
        "21": "ntúkú míbalé na mókó",
        "29": "ntúkú míbalé na libwá",
        "30": "ntúkú mísáto",
        "40": "ntúkú mínei",
        "50": "ntúkú mítáno",
        "60": "ntúkú motóbá",
        "70": "ntúkú nsambo",
        "80": "ntúkú mwámbe",
        "90": "ntúkú libwá",
        "100": "nkámá",
        "200": "nkámá míbalé",
        "900": "nkámá libwá",
        "1000": "nkóto",
        "2000": "nkóto míbalé",
        "1234": "nkóto na nkámá míbalé na ntúkú mísáto na mínei",
        "7539": ("nkóto nsambo na nkámá mítáno na ntúkú mísáto na libwá"),
        "9875": ("nkóto libwá na nkámá mwámbe na ntúkú nsambo na mítáno"),
        "10000": "monkoko",
        "20000": "minkoko míbalé",
        "47539": (
            "minkoko mínei na nkóto nsambo na nkámá mítáno na " "ntúkú mísáto na libwá"
        ),
        "100000": "elúndu",
        "847539": (
            "bilúndu mwámbe na minkoko mínei na nkóto nsambo na "
            "nkámá mítáno na ntúkú mísáto na libwá"
        ),
        "1000000": "efúku",
    }
    _assert_sourced_number_examples(normalize, examples)

    # Lingala.uk documents million composition; a translated Congolese legal
    # text independently uses ``milio mibale`` for 2,000,000.
    assert normalize("1000001") == "milio mókó na mókó"
    assert normalize("2000000") == "milio míbalé"
    assert normalize("999999999").startswith("milio nkámá libwá na ")
    # LingalaVision's billion section documents singular epúná and plural
    # bipúná, with examples at one, two, three, ten, and three hundred billion.
    large_examples = {
        "1000000000": "epúná",
        "2000000000": "bipúná míbalé",
        "3000000000": "bipúná mísáto",
        "10000000000": "bipúná zómi",
        "300000000000": "bipúná nkámá mísáto",
    }
    for digits, words in large_examples.items():
        assert normalize(digits) == words
    assert normalize("1234567890") == (
        "epúná na milio nkámá míbalé na ntúkú mísáto na mínei na "
        "bilúndu mítáno na minkoko motóbá na nkóto nsambo na nkámá mwámbe "
        "na ntúkú libwá"
    )
    assert normalize("999999999999").startswith("bipúná nkámá libwá na ")
    assert normalize("1000000000000") == "1000000000000"
    assert normalize("1.5 -2 2024-10-22") == "1.5 -2 2024-10-22"
    from hyperion.text_norm.lingala_text_normalizer import LingalaTextNormalizer

    assert LingalaTextNormalizer()("Nazali na 21 buku.") == (
        "nazali na ntúkú míbalé na mókó buku"
    )
    assert LingalaTextNormalizer()("1000000000") == "epúná"


def test_lingala_comma_decimals_are_read_digitwise():
    from hyperion.text_norm.lingala_number_normalizer import (
        LingalaDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.lingala_text_normalizer import LingalaTextNormalizer

    normalize = LingalaDigitsToWordsNumberNormalizer()
    examples = {
        "7,7": "nsambo kóma nsambo",
        "7,07": "nsambo kóma libungutulu nsambo",
        "0,5": "libungutulu kóma mítáno",
        "1,234": "1,234",  # Decimal/grouping interpretation is ambiguous.
        "1.5": "1.5",  # Period decimal is not the sourced convention.
        "−2,5": "−2,5",  # Negative-number wording is not yet sourced.
        "71%": "71%",  # The apparent source term conflicts with “minute.”
        "7,7%": "7,7%",  # Decimal percentages are not independently attested.
        "−71%": "−71%",  # Sign wording is not yet sourced.
        "CDF 21": "bafalánga ya kongó ntúkú míbalé na mókó",
        "FC 21": "bafalánga ya kongó ntúkú míbalé na mókó",
        "21 FC": "bafalánga ya kongó ntúkú míbalé na mókó",
        "USD 16": "badolarɛ ya ameriki zómi na motóbá",
        "2 XAF": "bafalánga cfa beac míbalé",
        "FCFA 2": "FCFA 2",  # Does not distinguish XAF from XOF.
        "2 FCFA": "2 FCFA",
        "USD 1 million": "dolarɛ ya ameriki milio mókó",
        "2 million USD": "badolarɛ ya ameriki milio míbalé",
        "CDF 3 milio": "bafalánga ya kongó milio mísáto",
        "USD 2 billion": "USD 2 billion",  # Currency billions lack direct phrase evidence.
        "-USD 2 million": "-USD 2 million",  # Signed currency scales are unsupported.
        "USD -2 million": "USD -2 million",
        "-2 million USD": "-2 million USD",
        "$21": "$21",  # Ambiguous currency symbol is not inferred.
        "CDF 1,25": "CDF 1,25",  # Minor-unit reading is not validated.
        "XAF 0002": "XAF 0002",  # Preserve leading-zero sequences.
        "CDF −21": "CDF −21",  # Negative currency wording is unsupported.
        "2024-01-02": "2024-01-02",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert LingalaTextNormalizer()("7,7") == "nsambo kóma nsambo"
    assert LingalaTextNormalizer()("−2,5") == "−2,5"
    assert LingalaTextNormalizer()("CDF 21") == (
        "bafalánga ya kongó ntúkú míbalé na mókó"
    )
    assert LingalaTextNormalizer()("21 FC") == (
        "bafalánga ya kongó ntúkú míbalé na mókó"
    )
    assert LingalaTextNormalizer()("2 FCFA") == "2 fcfa"
    assert LingalaTextNormalizer()("-USD 2 million") == "-usd 2 million"


def test_burmese_cardinals_follow_place_tone_and_scale_rules():
    from hyperion.text_norm.burmese_number_normalizer import (
        BurmeseDigitsToWordsNumberNormalizer,
        BurmeseWordToDigitsNumberNormalizer,
    )

    normalize = BurmeseDigitsToWordsNumberNormalizer()
    forward = BurmeseWordToDigitsNumberNormalizer()
    examples = {
        "0": "သုည",
        "1": "တစ်",
        "2": "နှစ်",
        "3": "သုံး",
        "4": "လေး",
        "5": "ငါး",
        "6": "ခြောက်",
        "7": "ခုနစ်",
        "8": "ရှစ်",
        "9": "ကိုး",
        "10": "ဆယ်",
        "11": "ဆယ့်တစ်",
        "19": "ဆယ့်ကိုး",
        "20": "နှစ်ဆယ်",
        "21": "နှစ်ဆယ့်တစ်",
        "30": "သုံးဆယ်",
        "40": "လေးဆယ်",
        "50": "ငါးဆယ်",
        "60": "ခြောက်ဆယ်",
        "70": "ခုနစ်ဆယ်",
        "80": "ရှစ်ဆယ်",
        "90": "ကိုးဆယ်",
        "99": "ကိုးဆယ့်ကိုး",
        "100": "ရာ",
        "200": "နှစ်ရာ",
        "301": "သုံးရာ့တစ်",
        "1000": "ထောင်",
        "10000": "သောင်း",
        "100000": "သိန်း",
        "1000000": "တစ်သန်း",
        # Large Burmese cardinals continue composing coefficients with သန်း.
        # The cited phrasebook lists ဆယ်သန်း as a form for ten million.
        "10000000": "ဆယ်သန်း",
        "100000000": "ရာသန်း",
        "1000000000": "တစ်ထောင်သန်း",
        "1234567890": (
            "တစ်ထောင့်နှစ်ရာ့သုံးဆယ့် လေးသန်း ငါးသိန်း ခြောက်သောင်း "
            "ခုနစ်ထောင့် ရှစ်ရာ့ ကိုးဆယ်"
        ),
        "999999999999": (
            "ကိုးသိန်း ကိုးသောင်း ကိုးထောင့် ကိုးရာ့ ကိုးဆယ့် ကိုးသန်း "
            "ကိုးသိန်း ကိုးသောင်း ကိုးထောင့် ကိုးရာ့ ကိုးဆယ့် ကိုး"
        ),
        "1234567": (
            "တစ်သန်း နှစ်သိန်း သုံးသောင်း လေးထောင့် ငါးရာ့ " "ခြောက်ဆယ့် ခုနစ်"
        ),
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words
        if int(numeral) <= 9_999_999:
            if numeral in {"1", "2", "3", "7"}:
                assert forward(words) == words
            else:
                assert forward(words) == numeral

    scientific_examples = {
        "1e3": "တစ် မြှောက် ဆယ် သုံးထပ်",
        "3.2 × 10^4": "သုံး ဒသမ နှစ် မြှောက် ဆယ် လေးထပ်",
        "−6.0×10^-3": "အနုတ် ခြောက် ဒသမ သုည မြှောက် ဆယ် အနုတ် သုံးထပ်",
        "1.0E+2": "တစ် ဒသမ သုည မြှောက် ဆယ် အပေါင်း နှစ်ထပ်",
    }
    for numeral, words in scientific_examples.items():
        assert normalize(numeral) == words
    for unsupported in ("01e3", "1e", "1e1000000000000", "MMK 1e3", "1e3%"):
        assert normalize(unsupported) == unsupported

    currency_examples = {
        "MMK 1.50": "တစ် ကျပ် ငါးဆယ် ပြား",
        "0.25 ကျပ်": "နှစ်ဆယ့်ငါး ပြား",
        "MMK 10000000": "ဆယ်သန်း ကျပ်",
        "−MMK 2.05": "အနုတ် နှစ် ကျပ် ငါး ပြား",
        "MMK 0.00": "သုည ကျပ်",
    }
    for amount, words in currency_examples.items():
        assert normalize(amount) == words
    for unsupported_currency in ("MMK 1.005", "MMK 01.50", "MMK 1,00.50"):
        assert normalize(unsupported_currency) == unsupported_currency

    assert normalize("1000000000000 1.5 -2 2024-10-22") == (
        "1000000000000 တစ် ဒသမ ငါး အနုတ် နှစ် 2024-10-22"
    )
    # CLDR Gregorian dates and colloquial time phrases remain numerals because
    # they are outside this renderer's supported expression types.
    assert normalize("2012၊ ဇန်နဝါရီ ၁၃") == "2012၊ ဇန်နဝါရီ ၁၃"
    assert normalize("၁၃ ဇန် ၂၀၁၂") == "၁၃ ဇန် ၂၀၁၂"
    assert normalize("2024 ခုနှစ်") == "2024 ခုနှစ်"
    assert normalize("၆ နာရီခွဲ") == "၆ နာရီခွဲ"
    assert normalize("၁၀ မိနစ်") == "၁၀ မိနစ်"
    assert normalize("၂ နှစ်ကြာရင်") == "၂ နှစ်ကြာရင်"
    from hyperion.text_norm.burmese_text_normalizer import BurmeseTextNormalizer

    assert BurmeseTextNormalizer()("ကျွန်ုပ်မှာ 21 ရှိသည်။") == (
        "ကျွန်ုပ်မှာ နှစ်ဆယ့်တစ် ရှိသည်"
    )
    assert BurmeseTextNormalizer()("ကျွန်ုပ်မှာ 10000000 ရှိသည်။") == (
        "ကျွန်ုပ်မှာ ဆယ်သန်း ရှိသည်"
    )
    assert BurmeseTextNormalizer()("ကျွန်ုပ်မှာ တစ်ဆယ်တစ် ရှိသည်။") == (
        "ကျွန်ုပ်မှာ ဆယ့်တစ် ရှိသည်"
    )
    assert BurmeseTextNormalizer()("MMK 1.50") == "တစ် ကျပ် ငါးဆယ် ပြား"
    assert BurmeseTextNormalizer()("0.25 ကျပ်") == "နှစ်ဆယ့်ငါး ပြား"
    assert BurmeseTextNormalizer()("1e3") == "တစ် မြှောက် ဆယ် သုံးထပ်"
    assert BurmeseTextNormalizer()("ခွက် နှစ်လုံး") == "ခွက် 2လုံး"
    assert BurmeseTextNormalizer()("နှစ် နာရီ။") == "နှစ် နာရီ"
    assert BurmeseTextNormalizer()("6 နာရီခွဲ") == "6 နာရီခွဲ"
    assert BurmeseTextNormalizer()("2012၊ ဇန်နဝါရီ 13") == "2012 ဇန်နဝါရီ 13"


def test_burmese_forward_parser_uses_sourced_place_composition():
    """Check independently sourced Burmese cardinal grammar and boundaries."""
    from hyperion.text_norm.burmese_number_normalizer import (
        BurmeseWordToDigitsNumberNormalizer,
    )

    normalize = BurmeseWordToDigitsNumberNormalizer()
    examples = {
        "သုည": "0",
        "ဆယ်": "10",
        "တစ်ဆယ်": "10",
        "ဆယ့်တစ်": "11",
        "ဆယ့်ကိုး": "19",
        "နှစ်ဆယ်": "20",
        "နှစ်ဆယ့်တစ်": "21",
        # Keeler records the counting-series form ခွန် as an alternative
        # final seven in 77.
        "ခုနစ်ဆယ့်ခြွန်": "77",
        "ခြောက်ဆယ့်": "60",
        "ခုနှစ်ဆယ်": "70",
        "ရာ": "100",
        "သုံးရာ့တစ်": "301",
        # Cornyn §136 gives independent examples for these hundreds:
        # 101, 202, 330, 555, and 678.
        "တစ်ရာ့တစ်": "101",
        "နှစ်ရာ့နှစ်": "202",
        "သုံးရာ့သုံးဆယ်": "330",
        "ငါးရာ့ ငါးဆယ့် ငါး": "555",
        "ခြောက်ရာ့ ခုနစ်ဆယ့် ရှစ်": "678",
        "ငါးရာ့": "500",
        "ထောင်": "1000",
        "သောင်း": "10000",
        "သိန်း": "100000",
        "သန်း": "1000000",
        "တစ်သန်း": "1000000",
        "တစ်သန်း နှစ်သိန်း သုံးသောင်း လေးထောင့် ငါးရာ့ ခြောက်ဆယ့် ခုနစ်": ("1234567"),
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("အိမ်မှာ နှစ်ဆယ့်တစ် ရှိသည်။") == "အိမ်မှာ 21 ရှိသည်။"
    assert normalize("ငါးခွက်") == "5ခွက်"
    assert normalize("နှစ်ယောက်") == "2ယောက်"
    assert normalize("လူ နှစ်ယောက်") == "လူ 2ယောက်"
    assert normalize("တစ်ယောက်") == "1ယောက်"
    assert normalize("ခုနစ်ခု") == "7ခု"
    assert normalize("ခြွန်") == "ခြွန်"
    assert normalize("ခုနှစ်") == "ခုနှစ်"
    assert normalize("နှစ်") == "နှစ်"
    assert normalize("တစ်") == "တစ်"
    assert normalize("တစ် သုံး") == "တစ် သုံး"
    assert normalize("ဆယ် ဒသမ တစ်") == "ဆယ် ဒသမ တစ်"
    assert normalize("ဆယ်.တစ်") == "ဆယ်.တစ်"
    assert normalize("လေးပုံသုံး") == "လေးပုံသုံး"
    assert normalize("အနုတ် ဆယ့်တစ်") == "အနုတ် ဆယ့်တစ်"
    assert normalize("− ဆယ့်တစ်") == "− ဆယ့်တစ်"
    assert normalize("ဆယ့်တစ်မြောက်") == "ဆယ့်တစ်မြောက်"
    assert normalize("တစ်ကျပ်") == "တစ်ကျပ်"
    assert normalize("ဆယ့်တစ်၊ နှစ်ဆယ်") == "11၊ 20"


def test_sanskrit_attested_cardinals_and_scales():
    from hyperion.text_norm.sanskrit_number_normalizer import (
        SanskritDigitsToWordsNumberNormalizer,
        SanskritWordToDigitsNumberNormalizer,
    )

    normalize = SanskritDigitsToWordsNumberNormalizer()
    examples = {
        "0": "शून्य",
        "1": "एक",
        "2": "द्वि",
        "3": "त्रि",
        "4": "चतुर्",
        "5": "पञ्चन्",
        "6": "षष्",
        "7": "सप्त",
        "8": "अष्ट",
        "9": "नव",
        "10": "दश",
        "11": "एकादश",
        "12": "द्वादश",
        "13": "त्रयोदश",
        "14": "चतुर्दश",
        "15": "पञ्चदश",
        "16": "षोडश",
        "17": "सप्तदश",
        "18": "अष्टादश",
        "19": "नवदश",
        "20": "विंशति",
        "30": "त्रिंशति",
        "40": "चत्वारिंशति",
        "50": "पञ्चाशत",
        "60": "षष्टि",
        "70": "सप्तति",
        "80": "अशीति",
        "90": "नवति",
        "100": "शत",
        "200": "द्विशत",
        "300": "त्रिशत",
        "400": "चतुःशत",
        "500": "पञ्चशत",
        "600": "षट्शत",
        "700": "सप्तशत",
        "800": "अष्टशत",
        "900": "नवशत",
        "1000": "सहस्र",
        "2000": "द्विसहस्र",
        "3000": "त्रिसहस्र",
        "4000": "चतुःसहस्र",
        "5000": "पञ्चसहस्र",
        "6000": "षट्सहस्र",
        "7000": "सप्तसहस्र",
        "8000": "अष्टसहस्र",
        "9000": "नवसहस्र",
        "10000": "अयुत",
        "100000": "लक्ष",
        "1000000": "प्रयुत",
        "10000000": "कोटि",
    }
    _assert_sourced_number_examples(normalize, examples)

    forward = SanskritWordToDigitsNumberNormalizer()
    for numeral, words in examples.items():
        if 11 <= int(numeral) <= 19:
            # Omniglot lists the same spellings as cardinals and ordinals.
            # Preserve them because the forward direction cannot disambiguate.
            assert forward(words) == words
        else:
            assert forward(words) == str(numeral)
    for words in ("एकोनविंशति", "ऊनविंशति", "एकान्नविंशति"):
        assert forward(words) == "19"
    assert forward("अध्याय एकादश") == "अध्याय एकादश"
    assert forward("जनाः विंशति आगताः") == "जनाः 20 आगताः"
    assert forward("एकादश विंशति") == "एकादश विंशति"
    assert forward("शून्य, दश") == "0, 10"

    assert normalize("21 1.5 -2 2024-10-22") == ("21 1.5 ऋण द्वि 2024-10-22")
    assert normalize("पुस्तकम्12") == "पुस्तकम्12"
    assert normalize("12पुस्तकम्") == "12पुस्तकम्"
    assert normalize("पुस्तकम् 12") == "पुस्तकम् द्वादश"


def test_sanskrit_expands_only_independently_attested_percentages():
    from hyperion.text_norm.sanskrit_number_normalizer import (
        SanskritDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.sanskrit_text_normalizer import SanskritTextNormalizer

    normalize = SanskritDigitsToWordsNumberNormalizer()
    examples = {
        "5%": "पञ्च-प्रतिशतं",
        "50%": "पञ्चाशत्-प्रतिशतं",
        "100%": "शतप्रतिशतं",
        "५％": "पञ्च-प्रतिशतं",
        "-50%": "ऋण पञ्चाशत्-प्रतिशतं",
        "+5%": "धन पञ्च-प्रतिशतं",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words
        assert SanskritTextNormalizer()(numeral) == words.replace("-", " ")

    for unsupported in ("25%", "05%", "5.5%", "101%"):
        assert normalize(unsupported) == unsupported
        assert SanskritTextNormalizer()(unsupported) == unsupported


def test_sanskrit_expands_only_independently_attested_decimals():
    from hyperion.text_norm.sanskrit_number_normalizer import (
        SanskritDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.sanskrit_text_normalizer import SanskritTextNormalizer

    normalize = SanskritDigitsToWordsNumberNormalizer()
    examples = {
        "45.5": "पञ्चचत्वारिंशत्-पञ्चदशांशमितम्",
        "54.5": "चतुष्पञ्चाशत्-पञ्चदशांशमितम्",
        "४५.५": "पञ्चचत्वारिंशत्-पञ्चदशांशमितम्",
        "-45.5": "ऋण पञ्चचत्वारिंशत्-पञ्चदशांशमितम्",
        "+54.5": "धन चतुष्पञ्चाशत्-पञ्चदशांशमितम्",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words
        assert SanskritTextNormalizer()(numeral) == words.replace("-", " ")

    for unsupported in ("45.50", "045.5", "45.6", "45.5%", "2024-10-22", "4.5e1"):
        assert normalize(unsupported) == unsupported
        assert SanskritTextNormalizer()(unsupported) == unsupported


def test_hausa_cardinals_use_standard_additive_composition():
    from hyperion.text_norm.hausa_number_normalizer import (
        HausaDigitsToWordsNumberNormalizer,
    )

    normalize = HausaDigitsToWordsNumberNormalizer()
    examples = {
        "0": "sifiri",
        "1": "ɗaya",
        "2": "biyu",
        "3": "uku",
        "4": "huɗu",
        "5": "biyar",
        "6": "shida",
        "7": "bakwai",
        "8": "takwas",
        "9": "tara",
        "10": "goma",
        "11": "goma sha ɗaya",
        "19": "goma sha tara",
        "20": "ashirin",
        "21": "ashirin da ɗaya",
        "30": "talatin",
        "40": "arba’in",
        "50": "hamsin",
        "60": "sittin",
        "70": "saba’in",
        "80": "tamanin",
        "90": "casa’in",
        "99": "casa’in da tara",
        "100": "ɗari",
        "101": "ɗari da ɗaya",
        "305": "ɗari uku da biyar",
        "1000": "dubu",
        "1001": "dubu ɗaya da ɗaya",
        "1234": "dubu ɗaya da ɗari biyu da talatin da huɗu",
        "2010": "dubu biyu da goma",
        "2318": "dubu biyu da ɗari uku da goma sha takwas",
        "4716": "dubu huɗu da ɗari bakwai da goma sha shida",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("1000000 1.5 -2 2024-10-22") == (
        "miliyan ɗaya ɗaya da digo biyar korau biyu 2024-10-22"
    )


def test_hausa_scientific_notation_preserves_signed_exponents_and_boundaries():
    from hyperion.text_norm.hausa_number_normalizer import (
        HausaDigitsToWordsNumberNormalizer,
    )

    normalize = HausaDigitsToWordsNumberNormalizer()
    assert normalize("2.5e3") == "biyu da digo biyar sau goma zuwa ikon uku"
    assert normalize("5,3 × 10^-4") == (
        "biyar da digo uku sau goma zuwa ikon korau huɗu"
    )
    assert normalize("−1.20E2") == (
        "korau ɗaya da digo biyu sifiri sau goma zuwa ikon biyu"
    )
    assert normalize("1e0") == "ɗaya sau goma zuwa ikon sifiri"
    from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer

    assert HausaTextNormalizer()("5,3 × 10^-4") == (
        "biyar da digo uku sau goma zuwa ikon korau huɗu"
    )
    for unsupported in (
        "0.2e3",  # not normalized scientific form: mantissa must be 1–9
        "10e3",
        "1.2e+3",  # explicit positive exponent has no validated sign reading
        "NGN 1.2e3",
        "1.2e9999999999999",
    ):
        assert normalize(unsupported) == unsupported


def test_hausa_explicit_ngn_amounts_use_sourced_currency_order():
    from hyperion.text_norm.hausa_number_normalizer import (
        HausaDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer

    normalize = HausaDigitsToWordsNumberNormalizer()
    examples = {
        "NGN 1,000": "naira dubu ɗaya",
        "₦800": "naira ɗari takwas",
        "₦45.25": "naira arba’in da biyar da kobo ashirin da biyar",
        "NGN 12.75": "naira goma sha biyu da kobo saba’in da biyar",
        "₦0.50": "kobo hamsin",
        "NGN 1.005": "NGN 1.005",
        "₦-5": "korau naira biyar",
        "USD 5": "USD 5",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    text_normalize = HausaTextNormalizer()
    assert text_normalize("₦45.25") == (
        "naira arba in da biyar da kobo ashirin da biyar"
    )


def test_hausa_explicit_xof_amounts_use_sourced_dala_counting_unit():
    from hyperion.text_norm.hausa_number_normalizer import (
        HausaDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer

    normalize = HausaDigitsToWordsNumberNormalizer()
    examples = {
        "XOF 0": "dala sifiri",
        "XOF 5": "dala ɗaya",
        "XOF 100": "dala ashirin",
        "1,500 XOF": "dala ɗari uku",
        "−XOF 50": "korau dala goma",
        "XAF 100": "dala ashirin",
        "50 XAF": "dala goma",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    for unsupported in (
        "XOF 101",  # Not an integral count of the five-franc dala unit.
        "XOF 1.50",  # XOF is normalized only in whole CFA-franc amounts.
        "+XOF 5",  # Positive signs are outside Hausa's canonical policy.
        "CFA 100",  # The abbreviation does not distinguish XOF from XAF.
    ):
        assert normalize(unsupported) == unsupported

    assert HausaTextNormalizer()("XOF 100") == "dala ashirin"
    assert HausaTextNormalizer()("XAF 100") == "dala ashirin"


def test_hausa_text_normalizer_canonicalizes_validated_number_aliases():
    from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer

    normalize = HausaTextNormalizer()
    assert normalize("Mutane shidda sun iso.") == "mutane shida sun iso"
    assert normalize("Sifili ne.") == "sifiri ne"
    assert normalize("na biyu.") == "na biyu"


def test_tibetan_attested_cardinals_and_scales():
    from hyperion.text_norm.tibetan_number_normalizer import (
        TibetanDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.tibetan_text_normalizer import TibetanTextNormalizer

    normalize = TibetanDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ཀླད་ཀོར",
        "1": "གཅིག",
        "2": "གཉིས",
        "3": "གསུམ",
        "4": "བཞི",
        "5": "ལྔ",
        "6": "དྲུག",
        "7": "བདུན",
        "8": "བརྒྱད",
        "9": "དགུ",
        "10": "བཅུ",
        "11": "བཅུ་གཅིག",
        "12": "བཅུ་གཉིས",
        "13": "བཅུ་གསུམ",
        "14": "བཅུ་བཞི",
        "15": "བཅོ་ལྔ",
        "16": "བཅུ་དྲུག",
        "17": "བཅུ་བདུན",
        "18": "བཅུ་བརྒྱད",
        "19": "བཅུ་དགུ",
        "20": "ཉི་ཤུ",
        "30": "སུམ་ཅུ",
        "40": "བཞི་བཅུ",
        "50": "ལྔ་བཅུ",
        "60": "དྲུག་ཅུ",
        "70": "བདུན་ཅུ",
        "80": "བརྒྱད་ཅུ",
        "90": "དགུ་བཅུ",
        "100": "བརྒྱ",
        "500": "བརྒྱ་ལྔ",
        "600": "བརྒྱ་དྲུག",
        "700": "བརྒྱ་བདུན",
        "800": "བརྒྱ་པརྒྱད",
        "900": "བརྒྱ་དགུ",
        "1000": "སྟོང",
        "10000": "ཁྲི",
        "100000": "འབུམ",
        "1000000": "ས་ཡ",
        "10000000": "བྱེ་བ",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("21 1.5 -2 2024-10-22") == ("21 གཅིག་དང་ཚེག་ལྔ -2 2024-10-22")
    assert normalize("1.25 2.30 3.05 1.00 1.000") == (
        "གཅིག་དང་ཚེག་ཉི་ཤུ་རྩ་ལྔ " "གཉིས་དང་ཚེག་སུམ་ཅུ 3.05 1.00 1.000"
    )
    assert normalize("0.5%") == "བརྒྱ་ཆ་གྲངས་ཆུང་ལྔ"
    assert normalize("0.55% 1.5% -0.5%") == "0.55% 1.5% -0.5%"
    assert normalize("NPR 1 BTN 2") == "གཅིག NPR གཉིས BTN"
    assert normalize("1 NPR 2 BTN") == "གཅིག NPR གཉིས BTN"
    assert normalize("NPR 0 BTN 10") == "ཀླད་ཀོར NPR བཅུ BTN"
    assert normalize("NPR 22 BTN 101") == "NPR 22 BTN 101"
    assert TibetanTextNormalizer()("CNY 30.3") == ("སུམ་ཅུ་ཡུན་དང་གསུམ་ཇའོ")
    assert TibetanTextNormalizer()("USD 1.5") == "usd 1.5"
    assert TibetanTextNormalizer()("BTN 2") == "གཉིས BTN"
    assert TibetanTextNormalizer()("NPR 22") == "npr 22"


def test_sundanese_cardinals_use_decimal_composition():
    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseDigitsToWordsNumberNormalizer,
    )

    normalize = SundaneseDigitsToWordsNumberNormalizer()
    examples = {
        "0": "enol",
        "1": "hiji",
        "2": "dua",
        "3": "tilu",
        "4": "opat",
        "5": "lima",
        "6": "genep",
        "7": "tujuh",
        "8": "dalapan",
        "9": "salapan",
        "10": "sapuluh",
        "11": "sabelas",
        "12": "dua belas",
        "19": "salapan belas",
        "20": "dua puluh",
        "21": "dua puluh hiji",
        "30": "tilu puluh",
        "40": "opat puluh",
        "50": "lima puluh",
        "60": "genep puluh",
        "70": "tujuh puluh",
        "80": "dalapan puluh",
        "90": "salapan puluh",
        "99": "salapan puluh salapan",
        "100": "saratus",
        "101": "saratus hiji",
        "200": "dua ratus",
        "1000": "sarébu",
        "1001": "sarébu hiji",
        "9999": "salapan rébu salapan ratus salapan puluh salapan",
        "1000000": "sajuta",
        "10000000": "sabaran",
        "9999999": "salapan juta salapan ratus salapan puluh salapan rébu salapan ratus salapan puluh salapan",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("10000001 1.5 -2 2024-10-22") == (
        "10000001 1.5 minus dua 2024-10-22"
    )


def test_sundanese_comma_decimals_and_decimal_percentages():
    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseDigitsToWordsNumberNormalizer,
    )

    normalize = SundaneseDigitsToWordsNumberNormalizer()
    examples = {
        "3,5": "tilu koma lima",
        "0,05": "enol koma enol lima",
        "12,30": "dua belas koma tilu enol",
        "-2,5": "minus dua koma lima",
        "−0,50": "minus enol koma lima enol",
        "3,5%": "tilu koma lima persén",
        "-0,25％": "minus enol koma dua lima persén",
        "5%": "lima persén",
        "1.5": "1.5",
        "1000000,5": "sajuta koma lima",
        "01,5": "01,5",
        "2,": "dua,",
        "1,234,5": "1,234,5",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_sundanese_explicit_idr_whole_amounts():
    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.sundanese_text_normalizer import SundaneseTextNormalizer

    normalize = SundaneseDigitsToWordsNumberNormalizer()
    examples = {
        "Rp0": "enol rupiah",
        "Rp1": "hiji rupiah",
        "Rp10.000": "sapuluh rébu rupiah",
        "IDR 1.000": "sarébu rupiah",
        "Rp1.000.000": "sajuta rupiah",
        "Rp10.000.000": "sabaran rupiah",
        "IDR 9.999.999": "salapan juta salapan ratus salapan puluh salapan rébu salapan ratus salapan puluh salapan rupiah",
        "100 IDR": "saratus rupiah",
        "Rp1,50": "hiji rupiah lima puluh sen",
        "Rp1,05": "hiji rupiah lima sen",
        "Rp0,01": "enol rupiah hiji sen",
        "Rp1,00": "hiji rupiah",
        "Rp999.999,99": "salapan ratus salapan puluh salapan rébu salapan ratus salapan puluh salapan rupiah salapan puluh salapan sen",
        "Rp1,500": "Rp1,500",
        "Rp1.00": "Rp1.00",
        "−Rp1": "minus hiji rupiah",
        "-Rp500": "minus lima ratus rupiah",
        "Rp001": "Rp001",
        "+Rp1": "positif hiji rupiah",
        "+IDR 10": "positif sapuluh rupiah",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    text_normalize = SundaneseTextNormalizer()
    assert text_normalize("Hargana Rp10.000.") == "hargana sapuluh rébu rupiah"
    assert text_normalize("Hargana Rp1.050,50.") == (
        "hargana sarébu lima puluh rupiah lima puluh sen"
    )
    assert normalize("−2 -001 +2 -10000001 −Rp0,50") == (
        "minus dua -001 +2 -10000001 minus enol rupiah lima puluh sen"
    )


def test_sundanese_large_cardinal_anchors_converge_in_text_pipeline():
    from hyperion.text_norm.sundanese_text_normalizer import SundaneseTextNormalizer

    normalize = SundaneseTextNormalizer()
    assert normalize("samiliar") == normalize("1000000000") == "samiliar"
    assert normalize("satiriliun") == normalize("1000000000000") == "satiriliun"
    assert normalize("1000000001") == "1000000001"


def test_sundanese_explicit_positive_signs():
    from hyperion.text_norm.sundanese_number_normalizer import (
        SundaneseDigitsToWordsNumberNormalizer,
    )

    normalize = SundaneseDigitsToWordsNumberNormalizer()
    examples = {
        "+5": "positif lima",
        "+2,05": "positif dua koma enol lima",
        "+5%": "positif lima persén",
        "+Rp1,50": "positif hiji rupiah lima puluh sen",
        "+2e+4": "positif dua kali sapuluh pangkat positif opat",
        "+5 + 2": "+5 + 2",
        "+001": "+001",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_pashto_expands_only_explicitly_attested_cardinals():
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoDigitsToWordsNumberNormalizer,
    )

    normalize = PashtoDigitsToWordsNumberNormalizer()
    examples = {
        "0": "صفر",
        "1": "يو",
        "2": "دوه",
        "3": "درې",
        "4": "څلور",
        "5": "پنځه",
        "6": "شپږ",
        "7": "اووه",
        "8": "اته",
        "9": "نهه",
        "10": "لس",
        "11": "يوولس",
        "12": "دولس",
        "13": "دیار لس",
        "14": "څوار لس",
        "15": "پنځه لس",
        "16": "شپاړس",
        "17": "اووه لس",
        "18": "ات لس",
        "19": "نولس",
        "20": "شل",
        "21": "یوویشت",
        "30": "دېرش",
        "40": "څلویښت",
        "50": "پنځوس",
        "60": "شپېته",
        "70": "اويا",
        "80": "اتیا",
        "90": "نوي",
        "100": "سل",
        "1000": "زر",
        "1000000": "ميليون",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("31 1.5 -2 2024-10-22") == "31 1.5 -2 2024-10-22"
    assert normalize("31 100") == "یو دیرش سل"


def test_pashto_digit_to_words_composes_sourced_lakh_million_and_billion_scales():
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoDigitsToWordsNumberNormalizer,
        PashtoWordToDigitsNumberNormalizer,
    )

    normalize = PashtoDigitsToWordsNumberNormalizer()
    examples = {
        "1000000000": "میلیارد",
        "1000000001": "یو میلیارد يو",
        "1000000023": "یو میلیارد در ویشت",
        "2000000080": "دوه میلیارده اتیا",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize.max_value == 999_999_999_999
    assert normalize("999999999999") != "999999999999"
    assert PashtoWordToDigitsNumberNormalizer.max_value == 1_000_000


def test_pashto_signed_numbers_and_decimals_use_sourced_math_terms():
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoDigitsToWordsNumberNormalizer,
    )

    normalize = PashtoDigitsToWordsNumberNormalizer()
    assert normalize("-2 +3") == "منفي دوه مثبت درې"
    assert normalize("-1.05 0.03") == ("منفي يو عشاریه صفر پنځه صفر عشاریه صفر درې")
    assert normalize("-001 2024-10-22 1,5") == "-001 2024-10-22 1,5"


def test_pashto_explicit_currency_amounts_accept_sourced_signs():
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.pashto_text_normalizer import PashtoTextNormalizer

    normalize = PashtoDigitsToWordsNumberNormalizer()
    examples = {
        "AFN 5": "پنځه افغانۍ",
        "؋ 5": "پنځه افغانۍ",
        "5 ؋": "پنځه افغانۍ",
        "AFN 1.50": "يوه افغانۍ او پنځوس پوله",
        "AFN 5.00": "پنځه افغانۍ",
        "؋ 0.50": "پنځوس پوله",
        "AFN 0.01": "يو پول",
        "AFN 1.01": "يوه افغانۍ او يو پول",
        "AFN 1.2": "يوه افغانۍ او شل پوله",
        "AFN ۵.۵۰": "پنځه افغانۍ او پنځوس پوله",
        "PKR 5": "پنځه روپۍ",
        "PKR 1.50": "يوه روپۍ او پنځوس پيسې",
        "-AFN 5": "منفي پنځه افغانۍ",
        "−5 PKR": "منفي پنځه روپۍ",
        "+AFN 5": "مثبت پنځه افغانۍ",
        "+5 PKR": "مثبت پنځه روپۍ",
        "IRR 2": "دوه IRR",
        "1 IRR": "يو IRR",
        "−IRR 3": "منفي درې IRR",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "AFN 1.234",
        "AFN 01.50",
        "IRR 1.50",
        "IRR 01",
    ):
        assert normalize(unsupported) == unsupported

    assert PashtoTextNormalizer()("بیه -AFN 5") == "بیه منفي پنځه افغانۍ"
    assert PashtoTextNormalizer()("بیه ؋ 5") == "بیه پنځه افغانۍ"
    assert PashtoTextNormalizer()("بیه −AFN 1.50") == (
        "بیه منفي يوه افغانۍ او پنځوس پوله"
    )
    assert PashtoTextNormalizer()("بیه IRR 2") == "بیه دوه IRR"


def test_pashto_forward_parser_uses_only_listed_cardinal_phrases():
    from hyperion.text_norm.pashto_number_normalizer import (
        PashtoWordToDigitsNumberNormalizer,
    )

    normalize = PashtoWordToDigitsNumberNormalizer()
    examples = {
        "صفر": "0",
        "يو": "يو",
        "دوه": "2",
        "دیار لس": "13",
        "یوویشت": "21",
        "دوه ویشت": "22",
        "دېرش": "30",
        "سل": "100",
        "زر": "1000",
        "ميليون": "1000000",
        "زه دوه کتابونه لرم.": "زه 2 کتابونه لرم.",
        "یوویشت کتابونه": "21 کتابونه",
        "یو کتاب": "یو کتاب",
        "دوه درې": "دوه درې",
        "یوویشت، دوه ویشت": "21، 22",
        "دیارلس": "13",  # Sourced fused spelling for thirteen.
        "1.5 -2 2024-01-02": "1.5 -2 2024-01-02",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_javanese_register_selects_canonical_number_forms():
    from hyperion.text_norm.javanese_number_normalizer import (
        JavaneseDigitsToWordsNumberNormalizer,
    )

    ngoko = JavaneseDigitsToWordsNumberNormalizer()
    krama = JavaneseDigitsToWordsNumberNormalizer(register="krama")
    assert ngoko("10 16") == "sepuluh nembelas"
    assert krama("10 16") == "sedasa nembelas"
    assert ngoko("1 11 21 25 31 100 1000") == (
        "siji sewelas selikur selawé telung puluh siji satus sèwu"
    )
    assert krama("1 11 21 25 31 100 1000") == (
        "setunggal sewelas selikur selangkung "
        "tigang dasa setunggal setunggal atus setunggal èwu"
    )
    assert ngoko("siji telung puluh siji") == "siji telung puluh siji"
    # The unsupported adjacent sequence is ambiguous, so neither operand is
    # partially canonicalized. Clear compound expressions use the selected
    # register through the full supported scale range.
    assert krama("siji telung puluh siji") == "siji telung puluh siji"
    assert krama("telung puluh siji") == "tigang dasa setunggal"
    assert krama("siji ewu rong atus telung puluh lima") == (
        "setunggal èwu kalih atus tigang dasa gangsal"
    )
    assert ngoko("setunggal èwu kalih atus telung puluh lima") == (
        "sèwu rong atus telung puluh lima"
    )
    assert ngoko("100000") == "satus èwu"
    assert krama("100000") == "satus èwu"
    assert ngoko("100% 25% −12%") == ("satus persen selawé persen minus rolas persen")
    assert krama("100% 25% -12%") == (
        "setunggal atus persen selangkung persen minus kalih welas persen"
    )
    assert ngoko("2024-10-22 005% 1000000000000%") == ("2024-10-22 005% 1000000000000%")
    decimal_examples = {
        "3,7": "telu koma pitu",
        "3,07": "telu koma das pitu",
        "−2,05": "minus loro koma das lima",
        "1.234,5": "sèwu rong atus telung puluh papat koma lima",
        "3,7%": "telu koma pitu persen",
        "1,5%": "siji koma lima persen",
        "١,٢": "siji koma loro",
    }
    for source, expected in decimal_examples.items():
        assert ngoko(source) == expected, source
    for unsupported in (
        "01,5",
        "1,234.56",
        "1,2-3",
        "3,1234567890123456789",
    ):
        assert ngoko(unsupported) == unsupported, unsupported
    scientific_examples = {
        "1e3": "siji ping sepuluh pangkat telu",
        "3,7e-2": "telu koma pitu ping sepuluh pangkat minus loro",
        "6,02 × 10^23": "enem koma das loro ping sepuluh pangkat telu likur",
        "−4,7×10^-3": "minus papat koma pitu ping sepuluh pangkat minus telu",
        "1,0E+2": "siji koma das ping sepuluh pangkat positif loro",
    }
    for source, expected in scientific_examples.items():
        assert ngoko(source) == expected, source
    for unsupported in ("0,5e3", "10e3", "Rp 1e3", "1e3%", "1e"):
        assert ngoko(unsupported) == unsupported, unsupported
    # Unsupported decimal syntax and the ISO date remain intact, while the
    # standalone negative cardinal is within the documented Javanese feature
    # set and is expanded.
    assert ngoko("1.5; -2; 2024-10-22") == "1.5; minus loro; 2024-10-22"


def test_language_text_normalizers_apply_number_policies_to_transcripts():
    from hyperion.text_norm.english_text_normalizer import EnglishTextNormalizer
    from hyperion.text_norm.hausa_text_normalizer import HausaTextNormalizer
    from hyperion.text_norm.javanese_text_normalizer import JavaneseTextNormalizer
    from hyperion.text_norm.pashto_text_normalizer import PashtoTextNormalizer
    from hyperion.text_norm.sanskrit_text_normalizer import SanskritTextNormalizer
    from hyperion.text_norm.sundanese_text_normalizer import SundaneseTextNormalizer
    from hyperion.text_norm.tibetan_text_normalizer import TibetanTextNormalizer
    from hyperion.text_norm.turkmen_text_normalizer import TurkmenTextNormalizer

    assert EnglishTextNormalizer()("I have 21 books.") == "i have twenty one books"
    assert HausaTextNormalizer()("Muna da 4716.") == (
        "muna da dubu huɗu da ɗari bakwai da goma sha shida"
    )
    assert JavaneseTextNormalizer(register="krama")("Ana 21 buku.") == (
        "ana selikur buku"
    )
    assert JavaneseTextNormalizer()("Satus persen.") == "satus persen"
    assert JavaneseTextNormalizer()("Ambane 3,7 hektar.") == (
        "ambane telu koma pitu hektar"
    )
    assert JavaneseTextNormalizer()("3,7e-2") == (
        "telu koma pitu ping sepuluh pangkat minus loro"
    )
    assert JavaneseTextNormalizer()("6,02 × 10^23") == (
        "enem koma das loro ping sepuluh pangkat telu likur"
    )
    assert PashtoTextNormalizer()("زه 21 کتابونه لرم.") == ("زه یوویشت کتابونه لرم")
    assert SanskritTextNormalizer()("एक 20।") == "एक विंशति"
    sanskrit = SanskritTextNormalizer()
    assert sanskrit("ऊनविंशति") == "नवदश"
    assert sanskrit("एकादश") == "एकादश"
    assert sanskrit("अध्याय एकादश") == "अध्याय एकादश"
    assert sanskrit("एकविंशति") == "21"
    assert SundaneseTextNormalizer()("Abdi gaduh 21 buku.") == (
        "abdi gaduh dua puluh hiji buku"
    )
    assert TibetanTextNormalizer()("གཅིག 20") == "གཅིག ཉི་ཤུ"
    tibetan = TibetanTextNormalizer()
    assert tibetan("བཅོ་བརྒྱད") == "བཅུ་བརྒྱད"
    assert tibetan("རྩ་གཉིས") == "22"
    assert tibetan("བྱེ་བ") == "བྱེ་བ"
    assert tibetan("སྟོང་དང་རྩ་གཉིས") == "སྟོང་དང་རྩ་གཉིས"
    assert tibetan("100%") == "བརྒྱ་ཆ་བརྒྱ"
    assert tibetan("1.5%") == "1.5%"
    assert tibetan("1.5") == "གཅིག་དང་ཚེག་ལྔ"
    assert TurkmenTextNormalizer()("Mende 21 kitap bar.") == (
        "mende ýigrimi bir kitap bar"
    )


def test_text_normalizers_expose_language_name_and_iso_alpha3():
    import inspect

    import pycountry
    import pytest

    import hyperion.text_norm as text_norm
    from hyperion.text_norm import TextNormalizerFactory
    from hyperion.text_norm.text_normalizer import BasicTextNormalizer

    normalizer_classes = [
        value
        for value in vars(text_norm).values()
        if inspect.isclass(value)
        and value is not BasicTextNormalizer
        and value.__name__ != "MultilingualTextNormalizer"
        and value.__name__.endswith("TextNormalizer")
    ]
    assert len(normalizer_classes) == 100
    for normalizer_class in normalizer_classes:
        language = normalizer_class.language()
        language_alpha3 = normalizer_class.language_alpha3()
        languages = language if isinstance(language, list) else [language]
        alpha3_codes = (
            language_alpha3 if isinstance(language_alpha3, list) else [language_alpha3]
        )
        assert languages and all(isinstance(item, str) and item for item in languages)
        assert len(languages) == len(alpha3_codes)
        for alpha3 in alpha3_codes:
            assert len(alpha3) == 3
            assert alpha3.isalpha()
            assert pycountry.languages.get(alpha_3=alpha3) is not None
            assert alpha3 in TextNormalizerFactory.normalizers

    from hyperion.text_norm.croatian_text_normalizer import CroatianTextNormalizer
    from hyperion.text_norm.english_text_normalizer import EnglishTextNormalizer
    from hyperion.text_norm.norwegian_text_normalizer import (
        NnoTextNormalizer,
        NobTextNormalizer,
        NorwegianTextNormalizer,
    )
    from hyperion.text_norm.portuguese_text_normalizer import PortugueseTextNormalizer
    from hyperion.text_norm.tagalog_text_normalizer import TagalogTextNormalizer

    assert EnglishTextNormalizer.language() == "English"
    assert EnglishTextNormalizer.language_alpha3() == "eng"
    assert CroatianTextNormalizer.language() == "Croatian"
    assert CroatianTextNormalizer.language_alpha3() == "hrv"
    assert NorwegianTextNormalizer.language() == [
        "Norwegian Bokmål",
        "Norwegian Nynorsk",
    ]
    assert NorwegianTextNormalizer.language_alpha3() == ["nob", "nno"]
    assert NobTextNormalizer.language() == "Norwegian Bokmål"
    assert NobTextNormalizer.language_alpha3() == "nob"
    assert NnoTextNormalizer.language() == "Norwegian Nynorsk"
    assert NnoTextNormalizer.language_alpha3() == "nno"
    assert PortugueseTextNormalizer.language() == "Portuguese"
    assert PortugueseTextNormalizer.language_alpha3() == "por"
    with pytest.raises(NotImplementedError):
        BasicTextNormalizer.language()


def test_text_normalizer_factory_resolves_language_codes_and_locales():
    import pytest

    from hyperion.text_norm import TextNormalizerFactory
    from hyperion.text_norm.english_text_normalizer import EnglishTextNormalizer
    from hyperion.text_norm.norwegian_text_normalizer import (
        NnoTextNormalizer,
        NobTextNormalizer,
    )
    from hyperion.text_norm.portuguese_text_normalizer import PortugueseTextNormalizer

    assert isinstance(TextNormalizerFactory.create("eng"), EnglishTextNormalizer)
    assert isinstance(TextNormalizerFactory.create("tgl"), TagalogTextNormalizer)
    assert isinstance(TextNormalizerFactory.create("tl"), TagalogTextNormalizer)
    assert isinstance(TextNormalizerFactory.create("fil"), TagalogTextNormalizer)
    assert isinstance(TextNormalizerFactory.create("nor"), NobTextNormalizer)
    assert isinstance(TextNormalizerFactory.create("nob"), NobTextNormalizer)
    assert isinstance(TextNormalizerFactory.create("nno"), NnoTextNormalizer)
    assert isinstance(
        TextNormalizerFactory.create("nor", dialect="nn-NO"), NnoTextNormalizer
    )
    assert isinstance(
        TextNormalizerFactory.create("nob", dialect="nor-NO"), NobTextNormalizer
    )
    assert TextNormalizerFactory.create("nob")("21") == "tjueen"
    assert TextNormalizerFactory.create("nno")("21") == "tjueein"
    assert TextNormalizerFactory.create("nob")("tjueein") == "tjueen"
    assert TextNormalizerFactory.create("nno")("tjueen") == "tjueein"
    assert TextNormalizerFactory.create("no", dialect="nn-NO")("tjueen") == ("tjueein")
    with pytest.raises(ValueError, match="does not match"):
        TextNormalizerFactory.create("nob", dialect="nno-NO")
    assert isinstance(
        TextNormalizerFactory.create("por", dialect="pt-BR"),
        PortugueseTextNormalizer,
    )
    assert TextNormalizerFactory.create("por", dialect="pt-BR")("1000000000") == (
        "um bilhão"
    )
    assert TextNormalizerFactory.create("por", dialect="por-bra")("1000000000") == (
        "um bilhão"
    )
    assert TextNormalizerFactory.create("por", dialect="por-prt")("1000000000") == (
        "mil milhões"
    )
    with pytest.raises(ValueError, match="does not match"):
        TextNormalizerFactory.create("eng", dialect="pt-BR")
    with pytest.raises(ValueError, match="dialect_detail"):
        TextNormalizerFactory.create("vie", dialect="south")
    # Common Voice's `vie-vnm` / `vie-usa` values identify the locale only;
    # the Northern convention remains the fallback unless a regional variant
    # is supplied separately as dialect_detail.
    assert TextNormalizerFactory.create("vie", dialect="vie-vnm")("1000") == (
        "một nghìn"
    )
    assert TextNormalizerFactory.create("vie", dialect="vie-usa")("1000") == (
        "một nghìn"
    )
    assert TextNormalizerFactory.create("vie", dialect_detail="south")("1000") == (
        "một ngàn"
    )
    assert (
        TextNormalizerFactory.create(
            "vie",
            dialect="vie-vnm",
            dialect_detail="vie-vnm-southern-vietnam",
        )("1001")
        == "một ngàn lẻ một"
    )
    assert (
        TextNormalizerFactory.create(
            "vie",
            dialect="vie-vnm",
            dialect_detail="vie-vnm-central-vietnam",
        )("1001")
        == "một nghìn lẻ một"
    )


def test_multilingual_text_normalizer_reuses_and_evicts_lru_entries():
    from hyperion.text_norm import MultilingualTextNormalizer

    normalize = MultilingualTextNormalizer(remove_punctuation=False, max_normalizers=2)
    assert normalize("Hello!", "eng") == "hello!"
    english = normalize.normalizers[("eng", None, None)]
    normalize("Bonjour!", "fra")
    normalize("Hello again!", "en")
    assert normalize.normalizers[("eng", None, None)] is english

    normalize("Guten Tag!", "deu")
    assert list(normalize.normalizers) == [
        ("eng", None, None),
        ("deu", None, None),
    ]
    assert normalize("Olá!", "por", dialect="pt-BR") == "olá!"
    assert len(normalize.normalizers) == 2


def test_multilingual_text_normalizer_canonicalizes_filipino_alias():
    from hyperion.text_norm import MultilingualTextNormalizer

    normalize = MultilingualTextNormalizer(normalizer_options={"fil": {}})
    assert normalize("21", "tgl") == "dalawampu't isa"
    tagalog = normalize.normalizers[("tgl", None, None)]
    assert normalize("21", "fil") == "dalawampu't isa"
    assert list(normalize.normalizers) == [("tgl", None, None)]
    assert normalize.normalizers[("tgl", None, None)] is tagalog


def test_multilingual_text_normalizer_keeps_portuguese_locales_distinct():
    from hyperion.text_norm import MultilingualTextNormalizer

    normalize = MultilingualTextNormalizer()
    assert normalize("1000000000", "por", dialect="pt-BR") == "um bilhão"
    brazilian = normalize.normalizers[("por", "br", None)]
    assert normalize("1000000000", "por", dialect="por-bra") == "um bilhão"
    assert normalize.normalizers[("por", "br", None)] is brazilian
    assert normalize("1000000000", "por", dialect="por-prt") == "mil milhões"
    assert normalize.normalizers[("por", "pt", None)] is not brazilian
    assert len(normalize.normalizers) == 2


def test_multilingual_text_normalizer_splits_graphemes_for_every_language():
    from hyperion.text_norm import MultilingualTextNormalizer

    normalize = MultilingualTextNormalizer(split_chars=True)
    assert normalize("привет", "rus") == "п р и в е т"
    # The wrapper must not double-space output from a normalizer that already
    # performs grapheme splitting.
    assert normalize("hello", "eng") == "h e l l o"


def test_every_language_normalizer_uses_the_shared_grapheme_splitter():
    from hyperion.text_norm import BasicTextNormalizer, TextNormalizerFactory

    normalizer_classes = set(TextNormalizerFactory.normalizers.values())
    normalizer_classes.add(BasicTextNormalizer)
    for normalizer_class in normalizer_classes:
        normalizer = normalizer_class(split_chars=True)
        unsplit_normalizer = normalizer_class(split_chars=False)
        text = "Hello world 21!"
        splitter = getattr(normalizer, "_split_text_chars", None)
        if splitter is None:
            splitter = normalizer.text_normalizer._split_text_chars
        expected = splitter(unsplit_normalizer(text))
        assert normalizer(text) == expected, normalizer_class.__name__


def test_non_english_text_normalizers_preserve_compatibility_numeric_expressions():
    from hyperion.text_norm import TextNormalizerFactory

    expressions = (
        "1．5",
        "１，２３４",
        "２０２４－０１－０２",
        "12：30",
    )
    normalizer_classes = {
        normalizer_class
        for normalizer_class in TextNormalizerFactory.normalizers.values()
        if normalizer_class.__name__ != "EnglishTextNormalizer"
    }
    assert len(normalizer_classes) == 98
    for normalizer_class in normalizer_classes:
        normalize = normalizer_class(unicode_normalization="none")
        for expression in expressions:
            assert normalize(expression) == expression, (
                normalizer_class.__name__,
                expression,
            )
    assert TextNormalizerFactory.create("kor")("₩50") == "오십 원"
    assert TextNormalizerFactory.create("ara")("50٪") == "خمسون بالمائة"


def test_multilingual_text_normalizer_handles_named_number_variants():
    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    normalize = MultilingualTextNormalizer()
    assert normalize("1000", "vie") == "một nghìn"
    assert normalize("1000", "vie", dialect_detail="south") == "một ngàn"
    assert (
        normalize("1000", "vie", dialect_detail="vie_vnm_southern_vietnam")
        == "một ngàn"
    )
    assert normalize("1001", "vie", dialect_detail="central") == ("một nghìn lẻ một")
    assert normalize("1000", "vie", "vie-vnm", "vie-vnm-hanoi") == "một nghìn"
    assert normalize("1000", "vie", "vie-vnm", "vie-vnm-southern-vietnam") == "một ngàn"
    assert normalize("1000", "vie", "vie-vnm", "vie-vnm-saigon") == "một ngàn"
    assert (
        normalize("1001", "vie", "vie-vnm", "vie-vnm-central-vietnam")
        == "một nghìn lẻ một"
    )
    assert TextNormalizerFactory.create("vie", dialect="vie-usa")("1000") == (
        "một nghìn"
    )
    assert (
        TextNormalizerFactory.create("vie", dialect_detail="vie_vnm_southern_vietnam")(
            "1000"
        )
        == "một ngàn"
    )
    assert normalize("1001", "vie", dialect_detail="central-vietnam") == (
        "một nghìn lẻ một"
    )
    assert len(normalize.normalizers) == 3


def test_multilingual_text_normalizer_forwards_language_specific_options():
    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    normalize = MultilingualTextNormalizer(
        normalizer_options={
            "srp": {"script": "latin"},
            "uzb": {"script": "cyrillic"},
            "cym": {"system": "vigesimal"},
            "jav": {"register": "krama"},
            "pan": {"script": "shahmukhi"},
            "lat": {"ordinal": True, "roman_numerals": False},
        }
    )
    assert normalize("21", "srp") == "dvadeset jedan"
    assert normalize("21", "uzb") == "йигирма бир"
    assert normalize("21", "cym") == "un ar hugain"
    assert normalize("21", "jav") == "selikur"
    assert normalize("21", "pan") == "اِکّی"
    assert normalize("4", "lat") == "quartus"
    assert normalize("IV", "lat") == "iv"

    # The factory already accepts the same language-specific constructor
    # options directly; the multilingual wrapper must preserve that behavior.
    assert TextNormalizerFactory.create("srp", script="latin")("21") == (
        "dvadeset jedan"
    )
    assert TextNormalizerFactory.create("cym", system="vigesimal")("21") == (
        "un ar hugain"
    )
    assert TextNormalizerFactory.create("jav", register="krama")("21") == ("selikur")
    latin = TextNormalizerFactory.create("lat", ordinal=True, roman_numerals=False)
    assert latin("4") == "quartus"
    assert latin("IV") == "iv"
    assert TextNormalizerFactory.create("uzb", script="cyrillic")("21") == (
        "йигирма бир"
    )
    assert TextNormalizerFactory.create("pan", script="shahmukhi")("21") == ("اِکّی")


def test_multilingual_text_normalizer_rejects_conflicting_language_options():
    import pytest

    from hyperion.text_norm import MultilingualTextNormalizer

    with pytest.raises(ValueError, match="cannot override shared options"):
        MultilingualTextNormalizer(
            normalizer_options={"srp": {"remove_punctuation": False}}
        )
    with pytest.raises(ValueError, match="duplicate aliases"):
        MultilingualTextNormalizer(normalizer_options={"eng": {}, "en": {}})
    with pytest.raises(ValueError, match="duplicate aliases"):
        MultilingualTextNormalizer(normalizer_options={"tgl": {}, "fil": {}})
    with pytest.raises(ValueError, match="routing options"):
        MultilingualTextNormalizer(normalizer_options={"srp": {"dialect": "sr-RS"}})


def test_separate_cardinals_with_spaces_are_not_treated_as_grouped_numbers():
    from hyperion.text_norm.russian_text_normalizer import RussianTextNormalizer

    assert RussianTextNormalizer()("2 3") == "два три"
    assert RussianTextNormalizer()("нуль") == "ноль"
    assert RussianTextNormalizer()("один человек") == "один человек"


def test_belarusian_cardinals_follow_current_spelling_and_scale_agreement():
    from hyperion.text_norm.belarusian_number_normalizer import (
        BelarusianDigitsToWordsNumberNormalizer,
    )

    normalize = BelarusianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "нуль",
        "1": "адзін",
        "2": "два",
        "3": "тры",
        "10": "дзесяць",
        "11": "адзінаццаць",
        "18": "васямнаццаць",
        "19": "дзевятнаццаць",
        "20": "дваццаць",
        "40": "сорак",
        "50": "пяцьдзясят",
        "66": "шэсцьдзясят шэсць",
        "70": "семдзесят",
        "80": "восемдзесят",
        "90": "дзевяноста",
        "99": "дзевяноста дзевяць",
        "100": "сто",
        "101": "сто адзін",
        "200": "дзвесце",
        "300": "трыста",
        "400": "чатырыста",
        "500": "пяцьсот",
        "600": "шэсцьсот",
        "700": "семсот",
        "800": "восемсот",
        "900": "дзевяцьсот",
        "1000": "адна тысяча",
        "1234": "адна тысяча дзвесце трыццаць чатыры",
        "2000": "дзве тысячы",
        "2023": "дзве тысячы дваццаць тры",
        "2345": "дзве тысячы трыста сорак пяць",
        "5678": "пяць тысяч шэсцьсот семдзесят восем",
        "10000": "дзесяць тысяч",
        "20020": "дваццаць тысяч дваццаць",
        "30300": "трыццаць тысяч трыста",
        "44000": "сорак чатыры тысячы",
        "100000": "сто тысяч",
        "500000": "пяцьсот тысяч",
        "1000000": "адзін мільён",
        "6000000": "шэсць мільёнаў",
        "10000000": "дзесяць мільёнаў",
        "100000000": "сто мільёнаў",
        "800000000": "восемсот мільёнаў",
        "1000000000": "адзін мільярд",
    }
    _assert_sourced_number_examples(normalize, examples)

    feminine = BelarusianDigitsToWordsNumberNormalizer(gender="feminine")
    assert feminine("1 2 21 1234") == (
        "адна дзве дваццаць адна адна тысяча дзвесце трыццаць чатыры"
    )
    assert normalize("1.5 -2 2024-10-22 1000000000000") == (
        "1.5 мінус два 2024-10-22 1000000000000"
    )
    assert normalize("999999999999") == (
        "дзевяцьсот дзевяноста дзевяць мільярдаў "
        "дзевяцьсот дзевяноста дзевяць мільёнаў "
        "дзевяцьсот дзевяноста дзевяць тысяч "
        "дзевяцьсот дзевяноста дзевяць"
    )
    assert BelarusianTextNormalizer()("Ён мае 21 кнігу.") == (
        "ён мае дваццаць адзін кнігу"
    )


def test_belarusian_decimal_sign_percent_and_byn_expressions():
    from hyperion.text_norm.belarusian_number_normalizer import (
        BelarusianDigitsToWordsNumberNormalizer,
    )

    normalize = BelarusianDigitsToWordsNumberNormalizer()
    examples = {
        "6,18": "шэсць цэлых васямнаццаць сотых",
        "0,05": "нуль цэлых пяць сотых",
        "23,5": "дваццаць тры цэлыя пяць дзясятых",
        "−12,30": "мінус дванаццаць цэлых трыццаць сотых",
        "-12": "мінус дванаццаць",
        "+12": "плюс дванаццаць",
        "+2,5": "плюс дзве цэлыя пяць дзясятых",
        "1%": "адзін працэнт",
        "2%": "два працэнты",
        "5%": "пяць працэнтаў",
        "1,5%": "адна цэлая пяць дзясятых працэнта",
        "+5%": "плюс пяць працэнтаў",
        "BYN 1": "адзін беларускі рубель",
        "BYN 2": "два беларускія рублі",
        "5 BYN": "пяць беларускіх рублёў",
        "BYN 1,01": "адзін беларускі рубель адна капейка",
        "-BYN 5,20": "мінус пяць беларускіх рублёў дваццаць капеек",
        "+BYN 5,20": "плюс пяць беларускіх рублёў дваццаць капеек",
        "BYN 1 234,00": (
            "адна тысяча дзвесце трыццаць чатыры беларускія рублі " "нуль капеек"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("+5 + 2") == "+5 + 2"
    assert normalize("2+3") == "2+3"
    assert normalize("+12 1,23456 2024-10-22 1,234") == (
        "плюс дванаццаць 1,23456 2024-10-22 "
        "адна цэлая дзвесце трыццаць чатыры тысячныя"
    )
    assert BelarusianTextNormalizer()("Кошт: BYN 1,50.") == (
        "кошт адзін беларускі рубель пяцьдзясят капеек"
    )
    assert BelarusianTextNormalizer()("Кошт: +BYN 5,20.") == (
        "кошт плюс пяць беларускіх рублёў дваццаць капеек"
    )


def test_belarusian_scientific_notation_preserves_the_signed_exponent():
    from hyperion.text_norm.belarusian_number_normalizer import (
        BelarusianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.belarusian_text_normalizer import BelarusianTextNormalizer

    normalize = BelarusianDigitsToWordsNumberNormalizer()
    text_normalize = BelarusianTextNormalizer()
    examples = {
        "2e4": "два памножыць на дзесяць з паказчыкам ступені чатыры",
        "+2e+4": ("плюс два памножыць на дзесяць з паказчыкам ступені плюс чатыры"),
        "2,5e+4": (
            "дзве цэлыя пяць дзясятых памножыць на дзесяць з "
            "паказчыкам ступені плюс чатыры"
        ),
        "2e4 BYN": (
            "два памножыць на дзесяць з паказчыкам ступені чатыры " "беларускіх рублёў"
        ),
        "BYN +2e4": (
            "плюс два памножыць на дзесяць з паказчыкам ступені чатыры "
            "беларускіх рублёў"
        ),
        "BYN 2e4": (
            "два памножыць на дзесяць з паказчыкам ступені чатыры " "беларускіх рублёў"
        ),
        "2,5×10^3": (
            "дзве цэлыя пяць дзясятых памножыць на дзесяць з " "паказчыкам ступені тры"
        ),
        "−3,05e-2": (
            "мінус тры цэлыя пяць сотых памножыць на дзесяць з "
            "паказчыкам ступені мінус два"
        ),
        "−BYN 2,5×10^-3": (
            "мінус дзве цэлыя пяць дзясятых памножыць на дзесяць з "
            "паказчыкам ступені мінус тры беларускіх рублёў"
        ),
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected

    for unsupported in (
        "1.5e2",  # Belarusian scientific mantissas use the decimal comma.
        "01e2",  # A leading zero may indicate an identifier.
        "1,23456e2",  # More fractional places than the Belarusian decimal rules.
        "1e1000000000000",  # Exponent outside the supported cardinal range.
        "2e4%",  # Scientific percentages have not been validated.
        "BYN +−2e4",  # Conflicting signs are malformed.
        "BYN 01e2",  # A leading zero may identify an identifier.
        "BYN 1,23456e2",  # More than four mantissa digits is unsupported.
        "BYN 1e1000000000000",  # Exponent outside the supported cardinal range.
        "1e",
    ):
        assert normalize(unsupported) == unsupported


def test_tajik_cardinals_follow_standard_cyrillic_and_conjunction_patterns():
    from hyperion.text_norm.tajik_number_normalizer import (
        TajikDigitsToWordsNumberNormalizer,
    )

    normalize = TajikDigitsToWordsNumberNormalizer()
    examples = {
        "0": "сифр",
        "1": "як",
        "2": "ду",
        "3": "се",
        "4": "чор",
        "5": "панҷ",
        "9": "нӯҳ",
        "10": "даҳ",
        "11": "ёздаҳ",
        "12": "дувоздаҳ",
        "13": "сездаҳ",
        "14": "чордаҳ",
        "15": "понздаҳ",
        "16": "шонздаҳ",
        "17": "ҳабдаҳ",
        "18": "ҳашдаҳ",
        "19": "нуздаҳ",
        "20": "бист",
        "21": "бисту як",
        "30": "сӣ",
        "31": "сию як",
        "40": "чил",
        "50": "панҷоҳ",
        "60": "шаст",
        "70": "ҳафтод",
        "80": "ҳаштод",
        "90": "навад",
        "99": "наваду нӯҳ",
        "100": "сад",
        "101": "саду як",
        "232": "дусаду сию ду",
        "500": "панҷсад",
        "900": "нӯҳсад",
        "1000": "ҳазор",
        "1001": "як ҳазору як",
        "1955": "як ҳазору нӯҳсаду панҷоҳу панҷ",
        "2000": "ду ҳазор",
        "10000": "даҳ ҳазор",
        "100000": "сад ҳазор",
        "1000000": "як миллион",
        "1000000000": "як миллиард",
        "123456789": (
            "саду бисту се миллиону чорсаду панҷоҳу шаш ҳазору " "ҳафтсаду ҳаштоду нӯҳ"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("бисту як / бисту чаҳор") == "бисту як / бисту чор"
    assert normalize("як китоб") == "як китоб"
    assert normalize("як ду / сад як") == "як ду / сад як"
    assert normalize("1.5 -2 2024-10-22 1000000000000") == (
        "1.5 минус ду 2024-10-22 1000000000000"
    )
    assert normalize("999999999999") == (
        "нӯҳсаду наваду нӯҳ миллиарду нӯҳсаду наваду нӯҳ миллиону "
        "нӯҳсаду наваду нӯҳ ҳазору нӯҳсаду наваду нӯҳ"
    )
    assert TajikTextNormalizer()("Ман 21 китоб дорам.") == ("ман бисту як китоб дорам")


def test_tajik_decimal_sign_and_percent_readings_follow_tajik_sources():
    from hyperion.text_norm.tajik_number_normalizer import (
        TajikDigitsToWordsNumberNormalizer,
    )

    normalize = TajikDigitsToWordsNumberNormalizer()
    assert normalize("0,0023") == "нол бутуну аз даҳ ҳазор бисту се"
    assert normalize("2,5") == "ду бутуну аз даҳ панҷ"
    assert normalize("4,003") == "чор бутуну аз ҳазор се"
    assert normalize("20%") == "бист фоиз"
    assert normalize("-1,2%") == "минус як бутуну аз даҳ ду фоиз"
    assert normalize("−2") == "минус ду"
    assert normalize("1,0000") == "як бутуну аз даҳ ҳазор сифр"
    assert normalize("1,00000 1.5 2024-10-22 +2 1 234") == (
        "1,00000 1.5 2024-10-22 +2 1 234"
    )
    assert normalize("TJS 2,80") == "ду сомонию ҳаштод дирам"
    assert normalize("1,25 TJS") == "як сомонию бисту панҷ дирам"
    assert normalize("50 TJS") == "панҷоҳ сомонӣ"
    assert normalize("100 TJS") == "сад сомонӣ"
    assert normalize("0,50 TJS") == "панҷоҳ дирам"
    assert normalize("-1,50 TJS") == "минус як сомонию панҷоҳ дирам"
    assert normalize("+1,50 TJS") == "плюс як сомонию панҷоҳ дирам"
    assert normalize("TJS +1,50") == "плюс як сомонию панҷоҳ дирам"
    # Official Tajik government vacancy notices attest amounts such as
    # ``2099 сомонию 60 дирам`` and ``3991 сомонию 90 дирам``.
    assert normalize("TJS 2 099,60") == ("ду ҳазору наваду нӯҳ сомонию шаст дирам")
    assert normalize("3 991,90 TJS") == (
        "се ҳазору нӯҳсаду наваду як сомонию навад дирам"
    )
    assert normalize("1,234 TJS") == "1,234 TJS"
    assert normalize("+1 TJS") == "плюс як сомонӣ"
    assert normalize("001 TJS") == "001 TJS"
    assert normalize("TJS +1") == "плюс як сомонӣ"
    assert normalize("+TJS -1") == "+TJS -1"
    assert normalize("USD 1,25") == "USD 1,25"
    assert normalize("2,5*10^-3") == (
        "ду бутуну аз даҳ панҷ зарб ба даҳ ба дараҷаи минус се"
    )
    assert normalize("1,354×10^8") == (
        "як бутуну аз ҳазор сесаду панҷоҳу чор зарб ба даҳ ба дараҷаи ҳашт"
    )
    assert normalize("−2,5e+3") == (
        "минус ду бутуну аз даҳ панҷ зарб ба даҳ ба дараҷаи плюс се"
    )
    assert normalize("2,5e1000000000000 2,5e") == "2,5e1000000000000 2,5e"
    assert normalize("2,5e3 TJS 2,5e3%") == "2,5e3 TJS 2,5e3%"
    assert TajikTextNormalizer()("−1,2%") == "минус як бутуну аз даҳ ду фоиз"
    assert TajikTextNormalizer()("4,003") == "чор бутуну аз ҳазор се"
    assert TajikTextNormalizer()("2,5*10^-3") == (
        "ду бутуну аз даҳ панҷ зарб ба даҳ ба дараҷаи минус се"
    )
    assert TajikTextNormalizer()("TJS 2,80") == "ду сомонию ҳаштод дирам"
    assert TajikTextNormalizer()("1,234 TJS") == "1,234 tjs"


def test_punjabi_number_normalization_uses_configured_scripts_and_validated_forms():
    from hyperion.text_norm.punjabi_number_normalizer import (
        PunjabiDigitsToWordsNumberNormalizer,
    )

    normalize = PunjabiDigitsToWordsNumberNormalizer()
    gurmukhi_examples = {
        "0": "ਸਿਫਰ",
        "1": "ਇੱਕ",
        "2": "ਦੋ",
        "3": "ਤਿੰਨ",
        "4": "ਚਾਰ",
        "5": "ਪੰਜ",
        "6": "ਛੇ",
        "7": "ਸੱਤ",
        "8": "ਅੱਠ",
        "9": "ਨੌਂ",
        "10": "ਦਸ",
        "11": "ਗਿਆਰਾਂ",
        "12": "ਬਾਰਾਂ",
        "13": "ਤੇਰਾਂ",
        "14": "ਚੌਦਾਂ",
        "15": "ਪੰਦਰਾਂ",
        "16": "ਸੋਲ਼ਾਂ",
        "17": "ਸਤਾਰਾਂ",
        "18": "ਅਠਾਰਾਂ",
        "19": "ਉੱਨੀ",
        "20": "ਵੀਹ",
        "21": "ਇੱਕੀ",
        "23": "ਤੇਈ",
        "29": "ਉਣੱਤੀ",
        "30": "ਤੀਹ",
        "34": "ਚੌਂਤੀ",
        "40": "ਚਾਲੀ",
        "49": "ਉਣਿੰਜਾ",
        "50": "ਪੰਜਾਹ",
        "59": "ਉਣਾਹਠ",
        "60": "ਸੱਠ",
        "69": "ਉਣੱਤਰ",
        "70": "ਸੱਤਰ",
        "79": "ਉਣਾਸੀ",
        "80": "ਅੱਸੀ",
        "89": "ਉਣਾਨਵੇਂ",
        "90": "ਨੱਬੇ",
        "99": "ਨੜਿੰਨਵੇਂ",
        "100": "ਸੌ",
        "101": "ਸੌ ਇੱਕ",
        "200": "ਦੋ ਸੌ",
        "999": "ਨੌਂ ਸੌ ਨੜਿੰਨਵੇਂ",
        "1000": "ਹਜ਼ਾਰ",
        "2000": "ਦੋ ਹਜ਼ਾਰ",
        "100000": "ਲੱਖ",
        "1000000": "ਦਸ ਲੱਖ",
        "10000000": "ਕਰੋੜ",
        "999999999": ("ਨੜਿੰਨਵੇਂ ਕਰੋੜ ਨੜਿੰਨਵੇਂ ਲੱਖ ਨੜਿੰਨਵੇਂ ਹਜ਼ਾਰ " "ਨੌਂ ਸੌ ਨੜਿੰਨਵੇਂ"),
        "123456789": ("ਬਾਰਾਂ ਕਰੋੜ ਚੌਂਤੀ ਲੱਖ ਛਪੰਜਾ ਹਜ਼ਾਰ " "ਸੱਤ ਸੌ ਉਣਾਨਵੇਂ"),
    }
    for numeral, words in gurmukhi_examples.items():
        assert normalize(numeral) == words

    assert normalize("ਕੁੜੀ12") == "ਕੁੜੀ12"
    assert normalize("12ਕੁੜੀ") == "12ਕੁੜੀ"
    assert normalize("ਕੁੜੀ 12") == "ਕੁੜੀ ਬਾਰਾਂ"

    shahmukhi = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")
    assert shahmukhi("1 3 9 10 21 100 1000 100000 10000000") == (
        "اِکّ تِنّ نَوں دس اِکّی سَو ہزار لکھ کروڑ"
    )
    assert shahmukhi("ਇਕ ਸੌ / ਤਿੱਨ / ترَے / دَہ / نو") == (
        "سَو / تِنّ / تِنّ / دس / نَوں"
    )
    assert normalize("دو سَو ویہ") == "ਦੋ ਸੌ ਵੀਹ"
    assert shahmukhi("ਦੋ ਸੌ ਵੀਹ") == "دو سَو ویہ"
    assert normalize("دو لکھ") == "ਦੋ ਲੱਖ"
    assert normalize("ترَے / داہ / نَو") == "ਤਿੰਨ / ਦਸ / ਨੌਂ"
    assert normalize("تِن") == "ਤਿੰਨ"
    assert normalize("تن") == "تن"
    assert normalize("تن دا") == "تن دا"
    assert normalize("تن سو") == "ਤਿੰਨ ਸੌ"
    assert normalize("اَٹھ") == "ਅੱਠ"
    assert normalize("اٹھ") == "اٹھ"
    assert normalize("اُٹھ") == "اُٹھ"
    assert normalize("اَٹھ سو") == "ਅੱਠ ਸੌ"
    assert normalize("دس") == "دس"
    assert normalize("دس لکھ") == "ਦਸ ਲੱਖ"
    assert normalize("اسی") == "اسی"
    assert normalize("اسی ہزار") == "ਅੱਸੀ ਹਜ਼ਾਰ"
    assert PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")("اسی ہزار") == (
        "اسّی ہزار"
    )
    assert normalize("3 ੩ ٣ ۳") == "ਤਿੰਨ ਤਿੰਨ ਤਿੰਨ ਤਿੰਨ"
    assert normalize("ਇੱਕ") == "ਇੱਕ"
    assert normalize("1.5 -2 2024-10-22 1000000000") == (
        "ਇੱਕ ਦਸ਼ਮਲਵ ਪੰਜ ਮਾਈਨਸ ਦੋ 2024-10-22 ਅਰਬ"
    )
    assert PunjabiTextNormalizer()("ਮੇਰੇ ਕੋਲ 21 ਕਿਤਾਬਾਂ ਹਨ।") == (
        "ਮੇਰੇ ਕੋਲ ਇੱਕੀ ਕਿਤਾਬਾਂ ਹਨ"
    )
    assert PunjabiTextNormalizer()("دس لکھ") == "ਦਸ ਲੱਖ"
    assert PunjabiTextNormalizer(script="shahmukhi")("ਦਸ ਲੱਖ") == "دس لکھ"
    assert PunjabiTextNormalizer()("اسی") == "اسی"
    assert PunjabiTextNormalizer()("اسی ہزار") == "ਅੱਸੀ ਹਜ਼ਾਰ"
    assert PunjabiTextNormalizer(script="shahmukhi")("اسی ہزار") == "اسّی ہزار"
    assert PunjabiTextNormalizer()("اِکی") == "ਇੱਕੀ"
    assert PunjabiTextNormalizer(script="shahmukhi")("اِکی") == "اِکّی"
    assert PunjabiTextNormalizer()("تن") == "تن"
    # Reverse canonicalization must respect the same unsupported-expression
    # guards as forward parsing instead of rewriting a preserved word prefix.
    reverse_shahmukhi = PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")
    for unsupported in ("ਦੋ ਅਕਤੂਬਰ", "ਪੰਜ ਵਜੇ", "ਦੋ ਰੁਪਏ", "ਦੋ ਵੀਹਾਂ"):
        assert reverse_shahmukhi(unsupported) == unsupported
        assert PunjabiTextNormalizer(script="shahmukhi")(unsupported) == unsupported
    assert PunjabiDigitsToWordsNumberNormalizer()("ਦੋ ਤਿੰਨ") == "ਦੋ ਤਿੰਨ"
    assert reverse_shahmukhi("ਦੋ, ਤਿੰਨ") == "دو, تِنّ"


def test_punjabi_scientific_notation_uses_sourced_power_wording():
    from hyperion.text_norm.punjabi_number_normalizer import (
        PunjabiDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    normalize = PunjabiDigitsToWordsNumberNormalizer()
    assert normalize("1.545×10^8") == ("ਇੱਕ ਦਸ਼ਮਲਵ ਪੰਜ ਚਾਰ ਪੰਜ ਗੁਣਾ ਦਸ ਦੀ ਅੱਠ ਘਾਤ")
    assert normalize("−0.03e−2") == (
        "ਮਾਈਨਸ ਸਿਫਰ ਦਸ਼ਮਲਵ ਸਿਫਰ ਤਿੰਨ ਗੁਣਾ ਦਸ ਦੀ ਮਾਈਨਸ ਦੋ ਘਾਤ"
    )
    assert normalize("2.5e+3") == ("ਦੋ ਦਸ਼ਮਲਵ ਪੰਜ ਗੁਣਾ ਦਸ ਦੀ ਪਲੱਸ ਤਿੰਨ ਘਾਤ")
    assert normalize("2.5e1000000000000 2.5e") == "2.5e1000000000000 2.5e"
    assert normalize("1.234") == "ਇੱਕ ਦਸ਼ਮਲਵ ਦੋ ਤਿੰਨ ਚਾਰ"
    assert normalize("value2.5e3") == "value2.5e3"
    assert normalize("−15.57") == "ਮਾਈਨਸ ਪੰਦਰਾਂ ਦਸ਼ਮਲਵ ਪੰਜ ਸੱਤ"
    assert normalize("0.03%") == "ਸਿਫਰ ਦਸ਼ਮਲਵ ਸਿਫਰ ਤਿੰਨ ਪ੍ਰਤੀਸ਼ਤ"
    assert normalize("1,234.50") == "ਹਜ਼ਾਰ ਦੋ ਸੌ ਚੌਂਤੀ ਦਸ਼ਮਲਵ ਪੰਜ ਸਿਫਰ"
    assert normalize("001.2 +2.5 12,34.5") == "001.2 +2.5 12,34.5"
    assert PunjabiDigitsToWordsNumberNormalizer(script="shahmukhi")("14%") == (
        "چوداں پرتیشت"
    )
    assert PunjabiTextNormalizer()("1.545×10^8") == (
        "ਇੱਕ ਦਸ਼ਮਲਵ ਪੰਜ ਚਾਰ ਪੰਜ ਗੁਣਾ ਦਸ ਦੀ ਅੱਠ ਘਾਤ"
    )
    assert PunjabiTextNormalizer()("−15.57 14%") == (
        "ਮਾਈਨਸ ਪੰਦਰਾਂ ਦਸ਼ਮਲਵ ਪੰਜ ਸੱਤ ਚੌਦਾਂ ਪ੍ਰਤੀਸ਼ਤ"
    )
    assert normalize("₹1") == "ਇੱਕ ਭਾਰਤੀ ਰੁਪਿਆ"
    assert normalize("INR 1.05") == "ਇੱਕ ਭਾਰਤੀ ਰੁਪਿਆ ਪੰਜ ਪੈਸੇ"
    assert normalize("2.01 PKR") == "ਦੋ ਪਾਕਿਸਤਾਨੀ ਰੁਪਏ ਇੱਕ ਪੈਸਾ"
    assert normalize("−₹0.50") == "ਮਾਈਨਸ ਸਿਫਰ ਭਾਰਤੀ ਰੁਪਏ ਪੰਜਾਹ ਪੈਸੇ"
    assert normalize("₨1.50") == "₨1.50"
    assert PunjabiDigitsToWordsNumberNormalizer(dialect="pa-PK")("₨0.05") == (
        "ਸਿਫਰ ਪਾਕਿਸਤਾਨੀ ਰੁਪਏ ਪੰਜ ਪੈਸੇ"
    )
    assert (
        TextNormalizerFactory.create("pan", dialect="pan-pak", script="shahmukhi")(
            "₨1.50"
        )
        == "اِکّ پاکستانی روپیا پنجاہ پیسے"
    )
    assert PunjabiTextNormalizer()("₹1.05") == "ਇੱਕ ਭਾਰਤੀ ਰੁਪਿਆ ਪੰਜ ਪੈਸੇ"
    assert PunjabiTextNormalizer(dialect="pa-PK")("₨0.05") == (
        "ਸਿਫਰ ਪਾਕਿਸਤਾਨੀ ਰੁਪਏ ਪੰਜ ਪੈਸੇ"
    )
    assert normalize("₹1.234% 001 INR") == "₹1.234% 001 INR"

    from hyperion.text_norm.multilingual_text_normalizer import (
        MultilingualTextNormalizer,
    )

    multilingual = MultilingualTextNormalizer()
    assert multilingual("₨1", "pan", dialect="pa-PK") == "ਇੱਕ ਪਾਕਿਸਤਾਨੀ ਰੁਪਿਆ"
    assert multilingual("₨1", "pan") == "₨1"
    assert len(multilingual.normalizers) == 2


def test_basic_normalizer_preserves_unicode_letters_and_normalizes_space():
    normalize = BasicTextNormalizer()

    assert normalize("  Καλημέρα，世界！  ") == "καλημέρα 世界"


def test_basic_normalizer_selectively_preserves_punctuation_and_symbols():
    normalize = BasicTextNormalizer(
        preserve_punctuation="'-!?",
        preserve_symbols="$+",
    )
    assert normalize("can't-stop, really!× $+€") == "can't-stop really! $+"


def test_selective_character_preservation_is_independent_of_removal_switches():
    punctuation_kept = BasicTextNormalizer(
        remove_punctuation=False,
        preserve_punctuation="'",
    )
    symbols_kept = BasicTextNormalizer(remove_symbols=False, preserve_symbols="$")
    assert punctuation_kept("a,b!") == "a,b!"
    assert symbols_kept("$+ x") == "$+ x"


def test_allowlists_match_after_unicode_and_apostrophe_normalization():
    normalize = BasicTextNormalizer(
        preserve_punctuation="',",
        normalize_apostrophes=True,
        unicode_normalization="NFKC",
    )
    assert normalize("can’t，stop") == "can't,stop"


def test_allowlisted_parentheses_do_not_restore_removed_annotations():
    normalize = BasicTextNormalizer(preserve_punctuation="()")
    assert normalize("keep (annotation) this") == "keep this"


def test_allowlists_do_not_disable_diacritic_or_whitespace_normalization():
    normalize = BasicTextNormalizer(
        remove_diacritics=True,
        unicode_normalization="none",
        preserve_punctuation="'",
        preserve_symbols="$",
    )
    assert normalize("  café,  $  now  ") == "cafe $ now"


def test_allowlists_do_not_change_non_english_unsupported_number_protection():
    from hyperion.text_norm import YorubaTextNormalizer

    normalize = YorubaTextNormalizer(preserve_punctuation="'")
    assert normalize("Price -2%. now!") == "price -2% now"


@pytest.mark.parametrize(
    "option, value",
    [
        ("preserve_punctuation", None),
        ("preserve_symbols", 1),
    ],
)
def test_preservation_allowlists_require_strings(option, value):
    with pytest.raises(TypeError, match=option):
        BasicTextNormalizer(**{option: value})


@pytest.mark.parametrize(
    "option, value",
    [
        ("preserve_punctuation", "a"),
        ("preserve_punctuation", "1"),
        ("preserve_punctuation", "$"),
        ("preserve_punctuation", " "),
        ("preserve_symbols", "a"),
        ("preserve_symbols", "1"),
        ("preserve_symbols", "!"),
        ("preserve_symbols", " "),
    ],
)
def test_preservation_allowlists_validate_unicode_categories(option, value):
    with pytest.raises(ValueError, match=option):
        BasicTextNormalizer(**{option: value})


def test_preservation_allowlists_accept_duplicates_and_non_ascii_characters():
    normalize = BasicTextNormalizer(
        preserve_punctuation="———",
        preserve_symbols="××",
    )
    assert normalize("a——b, × ∑") == "a——b ×"


def test_factory_and_multilingual_normalizers_propagate_character_allowlists():
    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    factory_normalizer = TextNormalizerFactory.create(
        "eng",
        standardize_numbers_digits_to_words=False,
        expand_contractions=False,
        preserve_punctuation="'",
        preserve_symbols="€",
    )
    assert factory_normalizer("can't! €") == "can't €"

    multilingual = MultilingualTextNormalizer(
        max_normalizers=1,
        preserve_punctuation="'",
        preserve_symbols="€",
        expand_contractions=False,
        standardize_numbers_digits_to_words=False,
    )
    assert multilingual("can't! €", "eng") == "can't €"
    multilingual("bonjour!", "fra")
    assert multilingual("can't! €", "eng") == "can't €"


def test_registered_text_normalizers_accept_shared_character_allowlists():
    from hyperion.text_norm import TextNormalizerFactory

    for normalizer_class in set(TextNormalizerFactory.normalizers.values()):
        normalizer = normalizer_class(
            preserve_punctuation="'-",
            preserve_symbols="$+",
        )
        assert normalizer is not None, normalizer_class.__name__


def test_text_normalizer_cli_exposes_character_allowlists():
    from jsonargparse import ArgumentParser

    from hyperion.text_norm import TextNormalizerFactory

    parser = ArgumentParser(exit_on_error=False)
    TextNormalizerFactory.add_class_args(parser)
    defaults = parser.parse_args(["--language", "eng"])
    configured = parser.parse_args(
        [
            "--language",
            "eng",
            "--preserve-punctuation",
            "'!?",
            "--preserve-symbols",
            "$+",
        ]
    )
    assert defaults.preserve_punctuation == ""
    assert defaults.preserve_symbols == ""
    assert configured.preserve_punctuation == "'!?"
    assert configured.preserve_symbols == "$+"


def test_annotation_replacements_supports_removal_boundaries_and_aliases():
    normalize = BasicTextNormalizer(
        annotation_replacements={
            "[noise]": "",
            "[laugh]": "<laugh>",
            "[laughter]": "<laugh>",
            "{breath}": "<breath>",
        }
    )
    assert normalize("hello[noise]world") == "hello world"
    assert normalize("[laugh]hello[laughter]") == "<laugh> hello <laugh>"
    assert normalize("a{breath}b") == "a <breath> b"
    assert normalize("[noise][noise]") == ""


def test_annotation_replacements_precede_generic_removal_and_are_not_recursive():
    normalize = BasicTextNormalizer(
        annotation_replacements={
            "[noise]": "[laughter]",
            "[laughter]": "<laugh>",
            "[keep]": "[keep]",
        }
    )
    assert normalize("a [noise] [keep] [unmapped noise] b") == ("a [laughter] [keep] b")

    nested = BasicTextNormalizer(
        annotation_replacements={"[laughter]": "<laugh>"},
        remove_parenthesized_content=True,
    )
    assert nested("hello (editor note [laughter]) world") == "hello world"

    generic_removal_disabled = BasicTextNormalizer(
        annotation_replacements={"[keep]": "<kept>"},
        remove_bracketed_content=False,
    )
    assert generic_removal_disabled("[keep] [unmapped]") == "<kept> unmapped"


def test_longest_annotation_key_and_case_sensitive_literal_matching():
    normalize = BasicTextNormalizer(
        annotation_replacements={
            "[noise]": "short",
            "[noise level]": "long",
            "[a.+]": "literal",
        },
        remove_bracketed_content=False,
        remove_punctuation=False,
        lowercase=False,
    )
    assert normalize("[noise level] [NOISE] [a.+]") == "long [NOISE] literal"


def test_annotation_replacement_matching_uses_unicode_normalized_view():
    normalize = BasicTextNormalizer(
        annotation_replacements={"[noise]": "<EVENT2>"},
        unicode_normalization="NFKC",
    )
    assert normalize("before［noise］after") == "before <EVENT2> after"

    # The configured key itself is literal and is not compatibility-normalized.
    no_hidden_key_normalization = BasicTextNormalizer(
        annotation_replacements={"［noise］": "matched"},
        unicode_normalization="NFKC",
    )
    assert no_hidden_key_normalization("[noise]") == ""


def test_annotation_replacement_output_is_protected_from_english_processing():
    from hyperion.text_norm import EnglishTextNormalizer

    normalize = EnglishTextNormalizer(
        annotation_replacements={"[tag]": "<MiX2> can't Café uh colour Mr."},
        split_chars=False,
    )
    assert normalize("[tag]") == "<MiX2> can't Café uh colour Mr."

    with_diacritics_removed = BasicTextNormalizer(
        annotation_replacements={"[tag]": "<Café>"},
        remove_diacritics=True,
    )
    assert with_diacritics_removed("[tag]") == "<Café>"


def test_annotation_replacements_are_restored_before_character_splitting():
    normalize = BasicTextNormalizer(
        annotation_replacements={"[tag]": "<MiX>"},
        split_chars=True,
    )
    assert normalize("a[tag]b") == "a < M i X > b"


def test_annotation_protection_is_local_and_avoids_existing_private_use_text():
    private_use = chr(0xF0000)
    from hyperion.text_norm import UzbekTextNormalizer

    normalize = UzbekTextNormalizer(
        annotation_replacements={private_use: "configured", "[tag]": "<tag>"},
    )
    assert normalize(f"{private_use}[tag]") == "configured <tag>"
    assert normalize("[tag]") == "<tag>"
    assert normalize("[tag][tag]") == "<tag> <tag>"

    keeps_input_marker = BasicTextNormalizer(annotation_replacements={"[tag]": "<tag>"})
    assert keeps_input_marker(f"{private_use}[tag]") == f"{private_use} <tag>"


def test_annotation_replacements_are_copied_and_validated():
    replacements = {"[noise]": ""}
    normalize = BasicTextNormalizer(annotation_replacements=replacements)
    replacements["[noise]"] = "changed"
    assert normalize("[noise]") == ""

    assert BasicTextNormalizer(annotation_replacements={})("[noise]") == ""
    sample = "before [noise] after"
    assert BasicTextNormalizer(annotation_replacements=None)(sample) == (
        BasicTextNormalizer(annotation_replacements={})(sample)
    )
    with pytest.raises(TypeError, match="mapping"):
        BasicTextNormalizer(annotation_replacements=[("[noise]", "")])
    with pytest.raises(ValueError, match="empty"):
        BasicTextNormalizer(annotation_replacements={"": "value"})
    with pytest.raises(TypeError, match="keys"):
        BasicTextNormalizer(annotation_replacements={1: "value"})
    with pytest.raises(TypeError, match="values"):
        BasicTextNormalizer(annotation_replacements={"[noise]": None})


def test_annotation_replacements_in_registered_language_normalizers():
    from hyperion.text_norm import TextNormalizerFactory

    classes = set(TextNormalizerFactory.normalizers.values())
    for normalizer_class in classes:
        normalize = normalizer_class(annotation_replacements={"{event}": "<MiX2>"})
        assert normalize("{event}") == "<MiX2>", normalizer_class.__name__


def test_annotation_replacements_factory_and_multilingual_cache_recreation():
    from hyperion.text_norm import MultilingualTextNormalizer, TextNormalizerFactory

    normalize = TextNormalizerFactory.create(
        "eng", annotation_replacements={"[noise]": "<event2>"}
    )
    assert normalize("[noise]") == "<event2>"

    replacements = {"[noise]": "<event2>"}
    multilingual = MultilingualTextNormalizer(
        max_normalizers=1,
        annotation_replacements=replacements,
        standardize_numbers_digits_to_words=False,
    )
    replacements["[noise]"] = "mutated"
    assert multilingual("[noise]", "eng") == "<event2>"
    multilingual("bonjour", "fra")
    assert multilingual("[noise]", "eng") == "<event2>"

    with pytest.raises(ValueError, match="shared options"):
        MultilingualTextNormalizer(
            normalizer_options={"eng": {"annotation_replacements": {}}}
        )


def test_annotation_replacements_jsonargparse_cli_and_yaml(tmp_path):
    from jsonargparse import ArgumentParser

    from hyperion.text_norm import TextNormalizerFactory

    parser = ArgumentParser(exit_on_error=False)
    TextNormalizerFactory.add_class_args(parser)
    cli = parser.parse_args(
        [
            "--language",
            "eng",
            '--annotation-replacements={"[noise]":"","[laugh]":"<laugh>"}',
        ]
    )
    assert cli.annotation_replacements == {"[noise]": "", "[laugh]": "<laugh>"}
    cli_normalizer = TextNormalizerFactory.create(**vars(cli))
    assert cli_normalizer("[noise] [laugh]") == "<laugh>"

    config_path = tmp_path / "normalizer.yaml"
    config_path.write_text(
        'language: eng\nannotation_replacements:\n  "[noise]": ""\n'
        '  "[laughter]": "<laugh>"\n',
        encoding="utf-8",
    )
    yaml = parser.parse_path(str(config_path))
    assert yaml.annotation_replacements == {
        "[noise]": "",
        "[laughter]": "<laugh>",
    }

    nested_parser = ArgumentParser(exit_on_error=False)
    TextNormalizerFactory.add_class_args(nested_parser, prefix="text_normalizer")
    nested = nested_parser.parse_args(
        [
            "--text_normalizer.language=eng",
            '--text_normalizer.annotation-replacements={"[noise]":"<event>"}',
        ]
    )
    assert nested.text_normalizer.annotation_replacements == {"[noise]": "<event>"}

    nested_config_path = tmp_path / "nested.yaml"
    nested_config_path.write_text(
        "text_normalizer:\n  language: eng\n"
        '  annotation_replacements:\n    "[noise]": "<event>"\n',
        encoding="utf-8",
    )
    nested_yaml = nested_parser.parse_path(str(nested_config_path))
    assert nested_yaml.text_normalizer.annotation_replacements == {"[noise]": "<event>"}

    from argparse import ArgumentError

    with pytest.raises(ArgumentError):
        parser.parse_args(
            ["--language", "eng", '--annotation-replacements={"[noise]":2}']
        )


def test_latin_cardinal_numerals_follow_classical_canonical_forms():
    from hyperion.text_norm.latin_number_normalizer import (
        LatinDigitsToWordsNumberNormalizer,
    )

    normalize = LatinDigitsToWordsNumberNormalizer()
    examples = {
        0: "nihil",
        1: "unus",
        2: "duo",
        3: "tres",
        8: "octo",
        13: "tredecim",
        18: "duodeviginti",
        19: "undeviginti",
        20: "viginti",
        21: "viginti unus",
        22: "viginti duo",
        99: "nonaginta novem",
        100: "centum",
        101: "centum unus",
        200: "ducenti",
        999: "nongenti nonaginta novem",
        1000: "mille",
        2000: "duo milia",
        100000: "centum milia",
        999999: "nongenti nonaginta novem milia nongenti nonaginta novem",
    }
    for value, words in examples.items():
        assert normalize(str(value)) == words

    assert normalize("1.5 2024-10-22 1000000") == (
        "unus et dimidia pars 2024-10-22 decies centena milia"
    )
    assert normalize("1 2") == "unus duo"


def test_latin_ordinals_and_roman_numerals_are_explicit_and_conservative():
    from hyperion.text_norm.latin_number_normalizer import (
        LatinDigitsToWordsNumberNormalizer,
    )

    ordinal = LatinDigitsToWordsNumberNormalizer(ordinal=True)
    assert ordinal("1 2 3 18 19 20 21 100 1000") == (
        "primus secundus tertius duodevicesimus undevicesimus vicesimus "
        "vicesimus primus centesimus millesimus"
    )
    assert ordinal("0") == "0"

    cardinal = LatinDigitsToWordsNumberNormalizer()
    assert (
        cardinal("IV IIII MCMXCIV")
        == "quattuor quattuor mille nongenti nonaginta quattuor"
    )
    assert cardinal("I V X") == "I V X"
    assert cardinal("mix") == "mix"


def test_latin_signed_integers_and_percentages_use_scoring_readings():
    from hyperion.text_norm.latin_number_normalizer import (
        LatinDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.latin_text_normalizer import LatinTextNormalizer

    normalize = LatinDigitsToWordsNumberNormalizer()
    assert normalize("-2, −21, +3") == "minus duo, minus viginti unus, plus tres"
    assert normalize("50% 2% -12% +3％") == (
        "quinquaginta per centum duo per centum "
        "minus duodecim per centum plus tres per centum"
    )
    assert normalize("0.5 0.25 1.25 0.005 0.001 0.125") == (
        "dimidia pars viginti quinque centesimae "
        "unus et viginti quinque centesimae quinque millesimae "
        "millesima pars centum viginti quinque millesimae"
    )
    assert normalize("-0.05% +1.5") == (
        "minus quinque centesimae per centum plus unus et dimidia pars"
    )
    assert normalize("1-2 2024-10-22 01 -1000000") == ("1-2 2024-10-22 01 -1000000")
    assert normalize("-2.5") == "minus duo et dimidia pars"
    assert normalize("1.234 1.2345 1.00") == "1.234 1.2345 1.00"
    assert normalize("2 - 3") == "2 - 3"
    assert LatinDigitsToWordsNumberNormalizer(ordinal=True)("-2 50%") == (
        "-2 quinquaginta per centum"
    )
    assert LatinTextNormalizer()("−2%") == "minus duo per centum"


def test_latin_recognizes_inflected_number_forms_inside_number_phrases():
    from hyperion.text_norm.latin_number_normalizer import (
        LatinDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.latin_text_normalizer import LatinTextNormalizer

    normalize = LatinDigitsToWordsNumberNormalizer()
    # Allen and Greenough §§134–135 describe case/gender inflection and
    # additive constructions; the canonical cardinal values are checked above.
    assert normalize("viginti una; duae milia; ducentae viginti unum; una") == (
        "viginti unus; duo milia; ducenti viginti unus; una"
    )
    assert normalize("viginti et unus") == "viginti unus"
    assert LatinTextNormalizer()("viginti una libras") == "viginti unus libras"


def test_latin_text_normalizer_handles_roman_numerals_before_case_folding():
    normalize = LatinTextNormalizer()

    assert normalize("Capitulum IV, anno 2024.") == (
        "capitulum quattuor anno duo milia viginti quattuor"
    )
    assert normalize("Dies 2024-10-22") == "dies 2024-10-22"


def test_kannada_cardinals_use_sourced_forms_and_indian_scales():
    from hyperion.text_norm.kannada_number_normalizer import (
        KannadaDigitsToWordsNumberNormalizer,
    )

    normalize = KannadaDigitsToWordsNumberNormalizer()
    examples = {
        0: "ಸೊನ್ನೆ",
        1: "ಒಂದು",
        9: "ಒಂಬತ್ತು",
        11: "ಹನ್ನೊಂದು",
        19: "ಹತ್ತೊಂಬತ್ತು",
        20: "ಇಪ್ಪತ್ತು",
        23: "ಇಪ್ಪತ್ತ್ಮೂರು",
        41: "ನಲವತ್ತೊಂದು",
        83: "ಎಂಬತ್ತ್ಮೂರು",
        99: "ತೊಂಬತ್ತೊಂಬತ್ತು",
        100: "ನೂರು",
        101: "ನೂರ ಒಂದು",
        200: "ಇನ್ನೂರು",
        212: "ಇನ್ನೂರ ಹನ್ನೆರಡು",
        999: "ಒಂಬೈನೂರ ತೊಂಬತ್ತೊಂಬತ್ತು",
        1000: "ಸಾವಿರ",
        1211: "ಸಾವಿರದ ಇನ್ನೂರ ಹನ್ನೊಂದು",
        100000: "ಒಂದು ಲಕ್ಷ",
        1000000: "ಹತ್ತು ಲಕ್ಷ",
        10000000: "ಒಂದು ಕೋಟಿ",
        100000001: "ಹತ್ತು ಕೋಟಿ ಒಂದು",
        999999999: (
            "ತೊಂಬತ್ತೊಂಬತ್ತು ಕೋಟಿ ತೊಂಬತ್ತೊಂಬತ್ತು ಲಕ್ಷದ "
            "ತೊಂಬತ್ತೊಂಬತ್ತು ಸಾವಿರದ "
            "ಒಂಬೈನೂರ ತೊಂಬತ್ತೊಂಬತ್ತು"
        ),
    }
    for value, words in examples.items():
        assert normalize(str(value)) == words

    # The sourced Indian scale system composes hundred crore and larger
    # values; the paired word-to-digits parser remains capped at 99 crore.
    assert normalize("1000000000") == "ನೂರು ಕೋಟಿ"
    assert normalize("10000000000") == "ಸಾವಿರ ಕೋಟಿ"
    assert normalize("999999999999") == (
        "ತೊಂಬತ್ತೊಂಬತ್ತು ಸಾವಿರದ ಒಂಬೈನೂರ ತೊಂಬತ್ತೊಂಬತ್ತು ಕೋಟಿ "
        "ತೊಂಬತ್ತೊಂಬತ್ತು ಲಕ್ಷದ ತೊಂಬತ್ತೊಂಬತ್ತು ಸಾವಿರದ "
        "ಒಂಬೈನೂರ ತೊಂಬತ್ತೊಂಬತ್ತು"
    )
    assert normalize("೮೩") == "ಎಂಬತ್ತ್ಮೂರು"
    assert normalize("1000000000000") == "1000000000000"
    assert normalize("1.5 -2 2024-01-02 1000000000") == (
        "ಒಂದು ದಶಮಾಂಶ ಬಿಂದು ಐದು ಋಣಾತ್ಮಕ ಎರಡು 2024-01-02 ನೂರು ಕೋಟಿ"
    )
    assert normalize("-0.05 and 12.030%") == (
        "ಋಣಾತ್ಮಕ ಸೊನ್ನೆ ದಶಮಾಂಶ ಬಿಂದು ಸೊನ್ನೆ ಐದು and "
        "ಹನ್ನೆರಡು ದಶಮಾಂಶ ಬಿಂದು ಸೊನ್ನೆ ಮೂರು ಸೊನ್ನೆ ಶೇಕಡಾ"
    )
    assert normalize("₹1,23,456.05; INR 0.50") == (
        "ಒಂದು ಲಕ್ಷದ ಇಪ್ಪತ್ತ್ಮೂರು ಸಾವಿರದ ನಾನ್ನೂರ ಐವತ್ತಾರು ರೂಪಾಯಿ "
        "ಐದು ಪೈಸೆ; ಐವತ್ತು ಪೈಸೆ"
    )
    assert normalize("+₹5.75; INR +1.05") == (
        "ಧನಾತ್ಮಕ ಐದು ರೂಪಾಯಿ ಎಪ್ಪತ್ತೈದು ಪೈಸೆ; " "ಧನಾತ್ಮಕ ಒಂದು ರೂಪಾಯಿ ಐದು ಪೈಸೆ"
    )
    assert normalize("+INR +5") == "+INR +5"
    assert normalize("₹೧೨.೦೫; INR ೦.೫೦") == ("ಹನ್ನೆರಡು ರೂಪಾಯಿ ಐದು ಪೈಸೆ; ಐವತ್ತು ಪೈಸೆ")
    assert normalize("1,234.567 INR") == "1,234.567 INR"
    assert normalize("1e3 and 2024-01-02") == (
        "ಒಂದು ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ ಮೂರು and 2024-01-02"
    )
    assert normalize("5.97 × 10^24; 4.5e-3; -2.5e+3") == (
        "ಐದು ದಶಮಾಂಶ ಬಿಂದು ಒಂಬತ್ತು ಏಳು ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ ಇಪ್ಪತ್ನಾಲ್ಕು; "
        "ನಾಲ್ಕು ದಶಮಾಂಶ ಬಿಂದು ಐದು ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ ಋಣಾತ್ಮಕ ಮೂರು; "
        "ಋಣಾತ್ಮಕ ಎರಡು ದಶಮಾಂಶ ಬಿಂದು ಐದು ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ ಧನಾತ್ಮಕ ಮೂರು"
    )
    assert normalize("1e1000000000") == ("ಒಂದು ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ ನೂರು ಕೋಟಿ")
    assert normalize("1e1000000000000") == "1e1000000000000"
    assert normalize("೫.೯೭E೨೪; 01e3; 1e3%; INR 1e3") == (
        "ಐದು ದಶಮಾಂಶ ಬಿಂದು ಒಂಬತ್ತು ಏಳು ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ ಇಪ್ಪತ್ನಾಲ್ಕು; "
        "01e3; 1e3%; INR 1e3"
    )
    assert normalize("ಮನೆ12") == "ಮನೆ12"
    assert normalize("12ಮನೆ") == "12ಮನೆ"
    assert normalize("ಮನೆ 12") == "ಮನೆ ಹನ್ನೆರಡು"


def test_kannada_text_normalizer_expands_cardinals_and_preserves_other_numbers():
    normalize = KannadaTextNormalizer()

    assert normalize("ನನ್ನ ಬಳಿ ೨೩ ಪುಸ್ತಕಗಳಿವೆ.") == "ನನ್ನ ಬಳಿ ಇಪ್ಪತ್ತ್ಮೂರು ಪುಸ್ತಕಗಳಿವೆ"
    assert normalize("ಬೆಲೆ ₹12.05; ಬದಲಾವಣೆ 25%.") == (
        "ಬೆಲೆ ಹನ್ನೆರಡು ರೂಪಾಯಿ ಐದು ಪೈಸೆ ಬದಲಾವಣೆ ಇಪ್ಪತ್ತೈದು ಶೇಕಡಾ"
    )
    assert normalize("ಬೆಲೆ +₹1.05") == "ಬೆಲೆ ಧನಾತ್ಮಕ ಒಂದು ರೂಪಾಯಿ ಐದು ಪೈಸೆ"
    assert normalize("ದಿನಾಂಕ 2024-01-02, ಸಮಯ 12:30") == "ದಿನಾಂಕ 2024-01-02 ಸಮಯ 12:30"
    assert normalize("ವೈಜ್ಞಾನಿಕ ರೂಪ 5.97 × 10^24.") == (
        "ವೈಜ್ಞಾನಿಕ ರೂಪ ಐದು ದಶಮಾಂಶ ಬಿಂದು ಒಂಬತ್ತು ಏಳು " "ಗುಣಿಸಿ ಹತ್ತರ ಘಾತ ಇಪ್ಪತ್ನಾಲ್ಕು"
    )
    assert normalize("ಒಟ್ಟು 1000000000") == "ಒಟ್ಟು ನೂರು ಕೋಟಿ"
    assert normalize("ಒಟ್ಟು INR 1000000000") == "ಒಟ್ಟು ನೂರು ಕೋಟಿ ರೂಪಾಯಿ"


def test_marathi_cardinals_use_irregular_forms_and_lakh_crore_scales():
    from hyperion.text_norm.marathi_number_normalizer import (
        MarathiDigitsToWordsNumberNormalizer,
    )

    normalize = MarathiDigitsToWordsNumberNormalizer()
    examples = {
        0: "शून्य",
        1: "एक",
        9: "नऊ",
        10: "दहा",
        11: "अकरा",
        19: "एकोणीस",
        20: "वीस",
        21: "एकवीस",
        29: "एकोणतीस",
        30: "तीस",
        39: "एकोणचाळीस",
        41: "एकेचाळीस",
        49: "एकोणपन्नास",
        59: "एकोणसाठ",
        69: "एकोणसत्तर",
        79: "एकोणऐंशी",
        89: "एकोणनव्वद",
        99: "नव्याण्णव",
        100: "शंभर",
        101: "एकशे एक",
        200: "दोनशे",
        243: "दोनशे त्रेचाळीस",
        999: "नऊशे नव्याण्णव",
        1000: "एक हजार",
        1212: "एक हजार दोनशे बारा",
        10000: "दहा हजार",
        100000: "एक लाख",
        1000000: "दहा लाख",
        10000000: "एक कोटी",
        100000000: "दहा कोटी",
        999999999: ("नव्याण्णव कोटी नव्याण्णव लाख नव्याण्णव हजार " "नऊशे नव्याण्णव"),
    }
    for value, words in examples.items():
        assert normalize(str(value)) == words

    assert normalize("मुलगी12") == "मुलगी12"
    assert normalize("12मुलगी") == "12मुलगी"
    assert normalize("मुलगी 12") == "मुलगी बारा"

    assert normalize("५१") == "एकावन्न"
    assert normalize("1000000000") == "एक अब्ज"
    assert normalize("1.5 -2 2024-01-02") == ("एक दशांशचिन्ह पाच ऋण दोन 2024-01-02")


def test_marathi_text_normalizer_expands_numbers_and_preserves_other_formats():
    normalize = MarathiTextNormalizer()

    assert normalize("माझ्याकडे २३ पुस्तके आहेत.") == "माझ्याकडे तेवीस पुस्तके आहेत"
    assert normalize("माझ्याकडे ₹1.50 आहेत.") == "माझ्याकडे एक रुपया पन्नास पैसे आहेत"
    assert normalize("वाढ 50% आहे.") == "वाढ पन्नास टक्के आहे"
    assert normalize("तापमान −2 आहे.") == "तापमान ऋण दोन आहे"
    assert normalize("दिनांक 2024-01-02, वेळ 12:30") == "दिनांक 2024-01-02 वेळ 12:30"


def test_persian_normalizer_verbalizes_sourced_cardinals():
    normalize = PersianTextNormalizer()

    assert normalize("من 21 و 101 و 1001 کتاب دارم.") == (
        "من بیست و یک و صد و یک و هزار و یک کتاب دارم"
    )
    assert normalize("100") == normalize("صد")
    assert normalize("یک سد کنار رودخانه.") == "یک سد کنار رودخانه"


def test_arabic_msa_cardinals_and_supported_variants():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "0": "صفر",
        "1": "واحد",
        "10": "عشرة",
        "11": "أحد عشر",
        "12": "اثنا عشر",
        "19": "تسعة عشر",
        "20": "عشرون",
        "21": "واحد و عشرون",
        "23": "ثلاثة و عشرون",
        "100": "مائة",
        "101": "مائة و واحد",
        "200": "مئتان",
        "212": "مئتان و اثنا عشر",
        "431": "أربعمائة و واحد و ثلاثون",
        "1000": "ألف",
        "1431": "ألف و أربعمائة و واحد و ثلاثون",
        "1000000": "مليون",
        "1000000000": "مليار",
        "999999999999": (
            "تسعمائة و تسعة و تسعون مليارا و تسعمائة و تسعة و تسعون مليونا "
            "و تسعمائة و تسعة و تسعون ألفا و تسعمائة و تسعة و تسعون"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("بَ12") == "بَ12"
    assert normalize("12بَ") == "12بَ"
    assert normalize("بَ 12") == "بَ اثنا عشر"

    assert normalize("١٢٣") == normalize("123")
    assert normalize("مئة و واحدة") == "مائة و واحد"
    assert normalize("ثلاثمئة و واحد وعشرون") == "ثلاثمائة و واحد و عشرون"
    # An article-marked decade is ordinal, so preserve it in word text.
    assert normalize("العشرون") == "العشرون"
    assert normalize("اليوم العشرون") == "اليوم العشرون"
    assert normalize("1" + "0" * 12) == "1" + "0" * 12


def test_arabic_msa_signed_decimal_and_percentage_numbers():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    assert normalize("-3") == "سالب ثلاثة"
    assert normalize("−7.56") == "سالب سبعة فاصلة خمسة ستة"
    assert normalize("٠٫٠٥٦") == "صفر فاصلة صفر خمسة ستة"
    assert normalize("62٪") == "اثنان و ستون بالمائة"
    assert normalize("7.5%") == "سبعة فاصلة خمسة بالمائة"
    assert normalize("١٬٢٣٤٫٥") == "ألف و مئتان و أربعة و ثلاثون فاصلة خمسة"
    # Currency, malformed decimals, and ambiguous punctuation remain intact
    # instead of being partially expanded.
    for text in ("$12", "1.2.3", "1,234.5"):
        assert normalize(text) == text


def test_arabic_msa_explicit_djiboutian_franc_amounts():
    """Render DJF with MSA count forms and preserve unsupported fractions."""
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "DJF 0": "صفر فرنك جيبوتي",
        "DJF 1": "فرنك جيبوتي واحد",
        "DJF 2": "فرنكان جيبوتيان",
        "DJF 3": "ثلاثة فرنكات جيبوتية",
        "DJF 11": "أحد عشر فرنكاً جيبوتياً",
        "−DJF 1,234": "سالب ألف و مئتان و أربعة و ثلاثون فرنكاً جيبوتياً",
        "١٠ DJF": "عشرة فرنكات جيبوتية",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("+DJF 2") == "موجب فرنكان جيبوتيان"
    for unsupported in ("DJF 1.00", "DJF 1.5"):
        assert normalize(unsupported) == unsupported


def test_arabic_msa_explicit_israeli_new_shekel_amounts():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.arabic_text_normalizer import ArabicTextNormalizer

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "ILS 1": "شيكل إسرائيلي جديد واحد",
        "ILS 2": "شيكلان إسرائيليان جديدان",
        "ILS 3": "ثلاثة شواكل إسرائيلية جديدة",
        "ILS 11": "أحد عشر شيكلاً إسرائيلياً جديداً",
        "₪3.95": "ثلاثة شواكل إسرائيلية جديدة و خمس و تسعون أغورة",
        "ILS 1.01": "شيكل إسرائيلي جديد واحد و أغورة واحدة",
        "ILS 1.02": "شيكل إسرائيلي جديد واحد و أغورتان",
        "ILS 1.03": "شيكل إسرائيلي جديد واحد و ثلاث أغورات",
        "ILS 1.11": "شيكل إسرائيلي جديد واحد و إحدى عشرة أغورة",
        "ILS 0.50": "صفر شيكل إسرائيلي جديد و خمسون أغورة",
        "−₪5": "سالب خمسة شواكل إسرائيلية جديدة",
        "+ILS 1.00": "موجب شيكل إسرائيلي جديد واحد",
        "1.03 ILS": "شيكل إسرائيلي جديد واحد و ثلاث أغورات",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("ILS 1.000", "ILS 01.50"):
        assert normalize(unsupported) == unsupported

    assert ArabicTextNormalizer()("السعر ₪3.95") == (
        "السعر ثلاثة شواكل إسرائيلية جديدة و خمس و تسعون أغورة"
    )


def test_arabic_msa_explicit_somali_shilling_whole_amounts():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "SOS 0": "صفر شلن صومالي",
        "SOS 1": "شلن صومالي واحد",
        "SOS 2": "شلنان صوماليان",
        "SOS 3": "ثلاثة شلنات صومالية",
        "SOS 11": "أحد عشر شلناً صومالياً",
        "−SOS 1,234": "سالب ألف و مئتان و أربعة و ثلاثون شلناً صومالياً",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("+SOS 2") == "موجب شلنان صوماليان"
    for unsupported in ("SOS 1.00", "SOS 1.5"):
        assert normalize(unsupported) == unsupported


def test_arabic_msa_explicit_omani_rial_amounts():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "OMR 1": "ريال عماني واحد",
        "OMR 2": "ريالان عمانيان",
        "OMR 3": "ثلاثة ريالات عمانية",
        "OMR 15": "خمسة عشر ريالاً عمانياً",
        "OMR 100": "مائة ريال عماني",
        "OMR 200": "مئتا ريال عماني",
        "OMR 1.001": "ريال عماني واحد و بيسة واحدة",
        "OMR 0.250": "صفر ريال عماني و مئتان و خمسون بيسة",
        "−OMR 1.500": "سالب ريال عماني واحد و خمسمائة بيسة",
        "+OMR 1.000": "موجب ريال عماني واحد",
        "OMR ١٫٠٠١": "ريال عماني واحد و بيسة واحدة",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("OMR 1.0000", "OMR 01.500"):
        assert normalize(unsupported) == unsupported

    assert ArabicTextNormalizer()("رسوم OMR 1.500") == (
        "رسوم ريال عماني واحد و خمسمائة بيسة"
    )
    assert ArabicTextNormalizer()("رسوم +OMR 1.000") == ("رسوم موجب ريال عماني واحد")


def test_arabic_msa_explicit_qatari_riyal_amounts():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "QAR 1": "ريال قطري واحد",
        "QAR 2": "ريالان قطريان",
        "QAR 3": "ثلاثة ريالات قطرية",
        "QAR 15": "خمسة عشر ريالاً قطرياً",
        "QAR 100": "مائة ريال قطري",
        "QAR 1.01": "ريال قطري واحد و درهم واحد",
        "1.01 QAR": "ريال قطري واحد و درهم واحد",
        "QAR 1.02": "ريال قطري واحد و درهمان",
        "QAR 1.03": "ريال قطري واحد و ثلاثة دراهم",
        "QAR 1.11": "ريال قطري واحد و أحد عشر درهماً",
        "QAR 0.50": "صفر ريال قطري و خمسون درهماً",
        "−QAR 2.25": "سالب ريالان قطريان و خمسة و عشرون درهماً",
        "+QAR 1.00": "موجب ريال قطري واحد",
        "QAR ١٫٠١": "ريال قطري واحد و درهم واحد",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("QAR 1.001", "QAR 01.50", "+QAR 1.001"):
        assert normalize(unsupported) == unsupported

    assert ArabicTextNormalizer()("رسوم QAR 1.50") == (
        "رسوم ريال قطري واحد و خمسون درهماً"
    )


def test_arabic_msa_explicit_bahraini_dinar_amounts():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    examples = {
        "BHD 1": "دينار بحريني واحد",
        "BHD 2": "ديناران بحرينيان",
        "BHD 3": "ثلاثة دنانير بحرينية",
        "BHD 15": "خمسة عشر ديناراً بحرينياً",
        "BHD 100": "مائة دينار بحريني",
        "BHD 1.001": "دينار بحريني واحد و فلس واحد",
        "BHD 1.002": "دينار بحريني واحد و فلسان",
        "BHD 1.003": "دينار بحريني واحد و ثلاثة فلوس",
        "BHD 0.025": "صفر دينار بحريني و خمسة و عشرون فلساً",
        "−BHD 2.500": "سالب ديناران بحرينيان و خمسمائة فلس",
        "+BHD 1.000": "موجب دينار بحريني واحد",
        "BHD ١٫٠٠١": "دينار بحريني واحد و فلس واحد",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("BHD 1.0000", "BHD 01.500", "+BHD 1.0000"):
        assert normalize(unsupported) == unsupported

    assert ArabicTextNormalizer()("رسوم BHD 1.250") == (
        "رسوم دينار بحريني واحد و مئتان و خمسون فلساً"
    )


def test_arabic_msa_scientific_notation_uses_sourced_math_reading():
    from hyperion.text_norm.arabic_number_normalizer import (
        ArabicDigitsToWordsNumberNormalizer,
    )

    normalize = ArabicDigitsToWordsNumberNormalizer()
    # Arabic-language Swedish math lessons give 7,2 × 10^3; Arabic school
    # materials also show negative powers of ten.
    assert normalize("7,2×10^3") == "سبعة فاصلة اثنان مضروب في عشرة أس ثلاثة"
    assert normalize("٧٫٢ × ١٠^−٣") == ("سبعة فاصلة اثنان مضروب في عشرة أس سالب ثلاثة")
    assert normalize("1e+3") == "واحد مضروب في عشرة أس موجب ثلاثة"
    assert normalize("1.5×10**2") == ("واحد فاصلة خمسة مضروب في عشرة أس اثنان")
    scientific_percentages = {
        "5e2%": "خمسة مضروب في عشرة أس اثنان بالمائة",
        "−1.5e2٪": "سالب واحد فاصلة خمسة مضروب في عشرة أس اثنان بالمائة",
        "+3e+2%": "موجب ثلاثة مضروب في عشرة أس موجب اثنان بالمائة",
        "٧٫٢ × ١٠^−٣٪": "سبعة فاصلة اثنان مضروب في عشرة أس سالب ثلاثة بالمائة",
    }
    for source, expected in scientific_percentages.items():
        assert normalize(source) == expected, source
        assert ArabicTextNormalizer()(source) == expected, source
    for text in ("1e", "1e3.4", "$1e3", "0001e3", "1,234e3"):
        assert normalize(text) == text
    for unsupported in ("0001e3%", "SAR 5e2%", "1,234e3%"):
        assert normalize(unsupported) == unsupported
        assert ArabicTextNormalizer()(unsupported) == unsupported.lower()


def test_arabic_text_normalizer_protects_unsupported_numbers_and_dialects():
    normalize = ArabicTextNormalizer()

    assert normalize("القيمة 7,2×10^3") == (
        "القيمة سبعة فاصلة اثنان مضروب في عشرة أس ثلاثة"
    )
    assert (
        normalize("لدي 21 كتابا و 1.5 كجم")
        == "لدي واحد و عشرون كتابا و واحد فاصلة خمسة كجم"
    )
    assert normalize("العشرون") == "العشرون"
    assert normalize("اليوم العشرون") == "اليوم العشرون"
    assert normalize("مئة وثلاث آلاف") == "مئة وثلاث آلاف"
    assert normalize("ثَلَاثَةٌ وَثَلَاثُونَ") == "ثلاثة و ثلاثون"
    assert (
        normalize("النتيجة -3 و 7.5٪") == "النتيجة سالب ثلاثة و سبعة فاصلة خمسة بالمائة"
    )
    assert (
        normalize("التاريخ 2024-01-02 والرقم -2")
        == "التاريخ 2024-01-02 والرقم سالب اثنان"
    )
    for compatibility_number in (
        "1．5",
        "１．５",
        "１，２３４",
        "1 234",
        "２０２４－０１－０２",
        "2024／01／02",
        "12：30",
        "＄50",
        "￡50",
        "￥50",
        "￦50",
    ):
        assert normalize(compatibility_number) == compatibility_number
    assert normalize("50%") == "خمسون بالمائة"
    assert normalize("50٪") == "خمسون بالمائة"
    assert normalize("٥٠٪") == "خمسون بالمائة"
    assert normalize("50％") == "خمسون بالمائة"
    for unsupported_percentage in (
        "50﹪",
        "50‰",
        "50‱",
        "50؉",
        "50؊",
    ):
        assert normalize(unsupported_percentage) == unsupported_percentage
    for unsupported_currency in (
        "₩50",
        "50₩",
        "₽50",
        "50₽",
        "₺50",
        "₨50",
        "฿50",
        "﷼50",
        "֏50",
        "50֏",
    ):
        assert normalize(unsupported_currency) == unsupported_currency
    try:
        ArabicTextNormalizer(dialect="egy")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("unvalidated Arabic dialect must not be accepted")


def test_hebrew_counting_cardinals_match_independent_examples():
    from hyperion.text_norm.hebrew_number_normalizer import (
        HebrewDigitsToWordsNumberNormalizer,
    )

    normalize = HebrewDigitsToWordsNumberNormalizer()
    examples = {
        "0": "אפס",
        "1": "אחת",
        "2": "שתיים",
        "3": "שלוש",
        "4": "ארבע",
        "5": "חמש",
        "6": "שש",
        "7": "שבע",
        "8": "שמונה",
        "9": "תשע",
        "10": "עשר",
        "11": "אחת עשרה",
        "12": "שתים עשרה",
        "19": "תשע עשרה",
        "20": "עשרים",
        "21": "עשרים ואחת",
        "23": "עשרים ושלוש",
        "30": "שלושים",
        "40": "ארבעים",
        "50": "חמישים",
        "60": "שישים",
        "70": "שבעים",
        "80": "שמונים",
        "90": "תשעים",
        "99": "תשעים ותשע",
        "100": "מאה",
        "101": "מאה ואחת",
        "123": "מאה עשרים ושלוש",
        "200": "מאתיים",
        "300": "שלוש מאות",
        "321": "שלוש מאות עשרים ואחת",
        "999": "תשע מאות תשעים ותשע",
        "1000": "אלף",
        "1001": "אלף ואחת",
        "2000": "אלפיים",
        "3000": "שלושת אלפים",
        "10000": "עשרת אלפים",
        "11000": "אחד עשר אלף",
        "100000": "מאה אלף",
        "999999": "תשע מאות תשעים ותשעה אלף ותשע מאות תשעים ותשע",
        "1000000": "מיליון",
        "2000000": "שני מיליון",
        "3000000": "שלושה מיליון",
        "10000000": "עשרה מיליון",
        "1000000000": "מיליארד",
        "999999999999": (
            "תשע מאות תשעים ותשעה מיליארד תשע מאות תשעים ותשעה מיליון "
            "תשע מאות תשעים ותשעה אלף ותשע מאות תשעים ותשע"
        ),
        "1000000000000": "טריליון",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("בָּ12") == "בָּ12"
    assert normalize("12בָּ") == "12בָּ"
    assert normalize("בָּ 12") == "בָּ שתים עשרה"

    assert normalize("1.5 -2 2024-01-02") == ("אחת נקודה חמש מינוס שתיים 2024-01-02")
    assert normalize("1" + "0" * 13) == "1" + "0" * 13


def test_hebrew_digits_to_words_supports_decimals_percentages_and_ils():
    from hyperion.text_norm.hebrew_number_normalizer import (
        HebrewDigitsToWordsNumberNormalizer,
    )

    normalize = HebrewDigitsToWordsNumberNormalizer()
    examples = {
        "3.14": "שלוש נקודה אחת ארבע",
        "0.05": "אפס נקודה אפס חמש",
        "-2.5": "מינוס שתיים נקודה חמש",
        "−12": "מינוס שתים עשרה",
        "5%": "חמישה אחוזים",
        "1%": "אחוז אחד",
        "2%": "שני אחוזים",
        "20%": "עשרים אחוז",
        "3.5%": "שלושה נקודה חמש אחוזים",
        "₪3.95": "שלושה שקלים ותשעים וחמש אגורות",
        "ILS 1.01": "שקל אחד ואגורה אחת",
        "ILS -5": "מינוס חמישה שקלים",
        "₪-5": "מינוס חמישה שקלים",
        "2 ש״ח": "שני שקלים",
        "-₪5.00": "מינוס חמישה שקלים",
        "₪1.234": "₪1.234",
        "$5": "$5",
        "+5": "פלוס חמש",
        "+2.5": "פלוס שתיים נקודה חמש",
        "+5%": "פלוס חמישה אחוזים",
        "+₪1.50": "פלוס שקל אחד וחמישים אגורות",
        "01.5": "01.5",
        "2024-01-02": "2024-01-02",
        "2+3": "2+3",
        "+5 + 2": "+5 + 2",
        "1.23E+10": "אחת נקודה שתיים שלוש כפול עשר בחזקת פלוס עשר",
        "2×10^-3": "שתיים כפול עשר בחזקת מינוס שלוש",
        "−4.8e8": "מינוס ארבע נקודה שמונה כפול עשר בחזקת שמונה",
        "₪1e3": "₪1e3",
        "1e": "1e",
        "01e3": "01e3",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert HebrewTextNormalizer()("המחיר הוא ₪3.95 וההנחה 5%") == (
        "המחיר הוא שלושה שקלים ותשעים וחמש אגורות וההנחה חמישה אחוזים"
    )
    assert HebrewTextNormalizer()("המסה היא 1.2×10^-5") == (
        "המסה היא אחת נקודה שתיים כפול עשר בחזקת מינוס חמש"
    )
    assert HebrewTextNormalizer()("המחיר הוא +₪1.50 וההנחה +5%") == (
        "המחיר הוא פלוס שקל אחד וחמישים אגורות וההנחה פלוס חמישה אחוזים"
    )


def test_hebrew_text_normalizer_expands_numbers_and_preserves_ambiguous_words():
    normalize = HebrewTextNormalizer()

    assert normalize("יש לי 21 ספרים") == "יש לי עשרים ואחת ספרים"
    assert normalize("ושלושה ספרים") == "ו3 ספרים"
    assert normalize("שלושה אנשים וארבעה ספרים") == "שלוש אנשים ו4 ספרים"
    assert normalize("וְשְׁלוֹשָׁה סְפָרִים") == "וְ3 סְפָרִים"
    assert normalize("אחת ושתיים") == "אחת ושתיים"
    assert normalize("2024-01-02 -5 3.14") == (
        "2024-01-02 מינוס חמש שלוש נקודה אחת ארבע"
    )


def test_somali_cardinals_match_independent_unit_first_examples():
    from hyperion.text_norm.somali_number_normalizer import (
        SomaliDigitsToWordsNumberNormalizer,
    )

    normalize = SomaliDigitsToWordsNumberNormalizer()
    examples = {
        "0": "eber",
        "1": "kow",
        "2": "laba",
        "9": "sagaal",
        "10": "toban",
        "11": "kow iyo toban",
        "12": "laba iyo toban",
        "19": "sagaal iyo toban",
        "20": "labaatan",
        "21": "kow iyo labaatan",
        "25": "shan iyo labaatan",
        "30": "soddon",
        "40": "afartan",
        "50": "konton",
        "60": "lixdan",
        "70": "toddobaatan",
        "80": "siddeetan",
        "90": "sagaashan",
        "99": "sagaal iyo sagaashan",
        "100": "boqol",
        "200": "laba boqol",
        "300": "saddex boqol",
        "500": "shan boqol",
        "700": "toddoba boqol",
        "250": "laba boqol iyo konton",
        "1000": "kun",
        "2000": "laba kun",
        "2500": "laba kun iyo shan boqol",
        "10000": "toban kun",
        "100000": "boqol kun",
        "1000000": "hal milyan",
        "100000000": "boqol milyan",
        "1000000000": "hal bilyan",
        "999999999999": (
            "sagaal boqol iyo sagaal iyo sagaashan bilyan iyo "
            "sagaal boqol iyo sagaal iyo sagaashan milyan iyo "
            "sagaal boqol iyo sagaal iyo sagaashan kun iyo "
            "sagaal boqol iyo sagaal iyo sagaashan"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("123") == "boqol iyo saddex iyo labaatan"
    assert normalize("56000000000002") == "56000000000002"
    huge_digit_token = "9" * 5000
    assert normalize(huge_digit_token) == huge_digit_token


def test_somali_text_normalizer_expands_only_supported_cardinals():
    normalize = SomaliTextNormalizer()

    assert normalize("Seddex buug") == "saddex buug"
    assert normalize("Hal buug") == "kow buug"
    assert normalize("Waxaan haystaa 25 doolar") == (
        "waxaan haystaa shan iyo labaatan doolar"
    )
    assert normalize("Waxaan dhashay laba kun.") == "waxaan dhashay laba kun"
    assert normalize("Laba iyo bar") == "laba iyo bar"
    assert normalize("Kulanku waa afar Janaayo.") == "kulanku waa afar janaayo"
    assert normalize("Taariikhdu waa 2024-01-02, qiimuhuna waa 1.50") == (
        "taariikhdu waa 2024-01-02 qiimuhuna waa kow dhibic shan eber"
    )
    assert normalize("Sicirku waa 1e3%.") == (
        "sicirku waa boqolkiiba kow lagu dhuftay toban la jibaaray saddex"
    )


def test_somali_digits_to_words_supports_sourced_numeric_expressions():
    from hyperion.text_norm.somali_number_normalizer import (
        SomaliDigitsToWordsNumberNormalizer,
    )

    normalize = SomaliDigitsToWordsNumberNormalizer()
    assert normalize("0.5") == "eber dhibic shan"
    assert normalize("1.25") == "kow dhibic laba shan"
    assert normalize("2.05") == "laba dhibic eber shan"
    assert normalize("-10") == "taban toban"
    assert normalize("+5") == "togan shan"
    assert normalize("10%") == "boqolkiiba toban"
    assert normalize("25%") == "boqolkiiba shan iyo labaatan"
    assert normalize("USD 12.50") == "laba iyo toban doolar iyo konton senti"
    assert normalize("12 USD") == "laba iyo toban doolar"
    assert normalize("SOS 2") == "laba shilin"
    assert normalize("SOS 1.25") == "hal shilin iyo shan iyo labaatan senti"
    assert normalize("SOS 0.50") == "eber shilin iyo konton senti"
    assert normalize("−SOS 0.01") == "taban eber shilin iyo hal senti"
    assert normalize("SOS −0.01") == "taban eber shilin iyo hal senti"
    assert normalize("SOS 1.005") == "SOS 1.005"
    assert normalize("SOS 1.25 USD") == "SOS 1.25 USD"
    assert normalize("DJF 1") == "hal faranka Jabuuti"
    assert normalize("ETB 5") == "shan birr"
    assert normalize("KES 20") == "labaatan shilingka Kenya"
    assert normalize("SLSH 1") == "hal shilin Somaliland"
    assert normalize("2 SLSH") == "laba shilin Somaliland"
    assert normalize("SLSH −2") == "taban laba shilin Somaliland"
    assert normalize("SLSH 1.50") == "SLSH 1.50"
    assert normalize("SLSH 2%") == "SLSH 2%"
    assert normalize("ETB 132.18") == (
        "boqol iyo laba iyo soddon birr iyo siddeed iyo toban senti"
    )
    assert normalize("ETB 1.50") == "hal birr iyo konton senti"
    assert normalize("ETB 1.5") == "hal birr iyo konton senti"
    assert normalize("KES 0.05") == "eber shilingka Kenya iyo shan senti"
    assert normalize("KES 1.005") == "KES 1.005"
    assert normalize("1e3") == "kow lagu dhuftay toban la jibaaray saddex"
    assert normalize("1.25E-3") == (
        "kow dhibic laba shan lagu dhuftay toban la jibaaray taban saddex"
    )
    assert normalize("2 × 10^+4") == ("laba lagu dhuftay toban la jibaaray togan afar")
    assert normalize("1e3%") == ("boqolkiiba kow lagu dhuftay toban la jibaaray saddex")
    assert normalize("−1.25e-3%") == (
        "taban boqolkiiba kow dhibic laba shan lagu dhuftay toban "
        "la jibaaray taban saddex"
    )
    assert normalize("+2×10^+4%") == (
        "togan boqolkiiba laba lagu dhuftay toban la jibaaray togan afar"
    )
    for unsupported in (
        "01e3%",
        "1e1000000000000%",
        "1e3%%",
        "USD 1e3%",
        "1e3% USD",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("USD 1e3") == "USD 1e3"
    assert normalize("1e3 USD") == "1e3 USD"
    assert normalize("1e3.4") == "1e3.4"
    assert normalize("1e1000000000000") == "1e1000000000000"
    assert normalize("$12.50") == "$12.50"
    assert normalize("2024-01-02") == "2024-01-02"
    assert normalize("1,234") == "1,234"
    assert normalize("001") == "001"


def test_somali_text_normalizer_expands_supported_numeric_expressions():
    normalize = SomaliTextNormalizer()
    assert normalize("Waa 2.05") == "waa laba dhibic eber shan"
    assert normalize("Qiimuhu waa USD 12.50") == (
        "qiimuhu waa laba iyo toban doolar iyo konton senti"
    )
    assert normalize("Qiimuhu waa ETB 132.18") == (
        "qiimuhu waa boqol iyo laba iyo soddon birr iyo siddeed iyo toban senti"
    )
    assert normalize("Qiimuhu waa SOS 1.25") == (
        "qiimuhu waa hal shilin iyo shan iyo labaatan senti"
    )
    assert normalize("Qiimuhu waa KES 20") == ("qiimuhu waa labaatan shilingka Kenya")
    assert normalize("Qiimuhu waa SLSH 2!") == "qiimuhu waa laba shilin Somaliland"
    assert normalize("Qiimuhu waa SLSH 1.50") == "qiimuhu waa slsh 1.50"
    assert normalize("25%") == "boqolkiiba shan iyo labaatan"
    assert normalize("-10") == "taban toban"
    assert normalize("$12.50") == "$12.50"
    assert normalize("ETB 1.005") == "etb 1.005"
    assert normalize("DJF 1.5") == "djf 1.5"
    assert normalize("1.25E-3") == (
        "kow dhibic laba shan lagu dhuftay toban la jibaaray taban saddex"
    )
    assert normalize("1e3.4") == "1e3.4"


def test_mongolian_cardinals_match_independently_sourced_forms():
    from hyperion.text_norm.mongolian_number_normalizer import (
        MongolianDigitsToWordsNumberNormalizer,
    )

    normalize = MongolianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "тэг",
        "1": "нэг",
        "2": "хоёр",
        "3": "гурав",
        "4": "дөрөв",
        "5": "тав",
        "6": "зургаа",
        "7": "долоо",
        "8": "найм",
        "9": "ес",
        "10": "арав",
        "11": "арван нэг",
        "12": "арван хоёр",
        "19": "арван ес",
        "20": "хорь",
        "21": "хорин нэг",
        "31": "гучин нэг",
        "40": "дөч",
        "41": "дөчин нэг",
        "50": "тавь",
        "60": "жар",
        "64": "жаран дөрөв",
        "70": "дал",
        "80": "ная",
        "90": "ер",
        "99": "ерэн ес",
        "100": "зуу",
        "101": "зуун нэг",
        "200": "хоёр зуу",
        "300": "гурван зуу",
        "319": "гурван зуун арван ес",
        "596": "таван зуун ерэн зургаа",
        "1000": "мянга",
        "2000": "хоёр мянга",
        "2024": "хоёр мянга хорин дөрөв",
        "4500": "дөрвөн мянга таван зуун",
        "1000000": "нэг сая",
        "1200000": "нэг сая хоёр зуун мянга",
        "1000000000": "нэг тэрбум",
        "1000000000000": "нэг их наяд",
        "999999999999": (
            "есөн зуун ерэн есөн тэрбум есөн зуун ерэн есөн сая "
            "есөн зуун ерэн есөн мянга есөн зуун ерэн ес"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1.5 -2 2024-01-02") == "1.5 сөрөг хоёр 2024-01-02"
    assert normalize("1000000000001") == "1000000000001"
    assert normalize("1" + "0" * 15) == "1" + "0" * 15


def test_mongolian_text_normalizer_expands_supported_cardinals():
    normalize = MongolianTextNormalizer()

    assert normalize("Надад 21 ном байна.") == "надад хорин нэг ном байна"
    assert normalize("2024-01-02, үнэ 1.50") == "2024-01-02 үнэ 1.50"


def test_bosnian_cardinals_match_independently_sourced_forms():
    from hyperion.text_norm.bosnian_number_normalizer import (
        BosnianDigitsToWordsNumberNormalizer,
    )

    normalize = BosnianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nula",
        "1": "jedan",
        "2": "dva",
        "3": "tri",
        "4": "četiri",
        "5": "pet",
        "6": "šest",
        "7": "sedam",
        "8": "osam",
        "9": "devet",
        "10": "deset",
        "11": "jedanaest",
        "12": "dvanaest",
        "19": "devetnaest",
        "20": "dvadeset",
        "21": "dvadeset jedan",
        "30": "trideset",
        "40": "četrdeset",
        "50": "pedeset",
        "60": "šezdeset",
        "70": "sedamdeset",
        "80": "osamdeset",
        "90": "devedeset",
        "99": "devedeset devet",
        "100": "sto",
        "101": "sto jedan",
        "123": "sto dvadeset tri",
        "200": "dvjesto",
        "300": "tristo",
        "500": "petsto",
        "999": "devetsto devedeset devet",
        "1000": "hiljada",
        "2000": "dvije hiljade",
        "22000": "dvadeset dvije hiljade",
        "3000": "tri hiljade",
        "5000": "pet hiljada",
        "10000": "deset hiljada",
        "100000": "sto hiljada",
        "1000000": "milion",
        "2000000": "dva miliona",
        "5000000": "pet miliona",
        "1000000000": "milijarda",
        "35841": "trideset pet hiljada osamsto četrdeset jedan",
        "321100": "tristo dvadeset jedna hiljada sto",
        "999999999999": (
            "devetsto devedeset devet milijardi "
            "devetsto devedeset devet miliona "
            "devetsto devedeset devet hiljada "
            "devetsto devedeset devet"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1" + "0" * 12) == "1" + "0" * 12


def test_bosnian_text_normalizer_expands_supported_cardinals():
    normalize = BosnianTextNormalizer()

    assert normalize("Imam 21 knjigu.") == "imam dvadeset jedan knjigu"
    assert normalize("Imam dvadeset i jedan knjigu.") == ("imam dvadeset jedan knjigu")
    assert normalize("sto") == normalize("100") == "sto"
    assert normalize("Dvije knjige.") == "dva knjige"
    assert normalize("Jedan čovek.") == "jedan čovek"
    for unsupported in (
        "minus dvadeset i jedan",
        "dvadeset i jedan euro",
        "dvije konvertibilne marke",
        "dvadeset i jedan posto",
        "dvadeset i jedan fening",
        "dvije trećine",
        "dvije i po",
        "dvije i jedna polovina",
        "tri zarez pet",
        "dvadeset i jedan sat",
        "dvadeset i jedan januar",
        "dvadeset i jedan prvi",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("Datum je 2024-01-02, iznos 1.50") == (
        "datum je 2024-01-02 iznos 1.50"
    )


def test_bosnian_forward_parser_uses_bounded_cardinal_grammar():
    from hyperion.text_norm.bosnian_number_normalizer import (
        BosnianWordToDigitsNumberNormalizer,
    )

    normalize = BosnianWordToDigitsNumberNormalizer()
    examples = {
        "nula": "0",
        "jedan": "jedan",
        "dvije": "2",
        "deset": "10",
        "jedanaest": "11",
        "dvadeset": "20",
        "dvadeset jedan": "21",
        "dvadeset i dva": "22",
        "devetsto devedeset i devet": "999",
        "sto": "sto",
        "sto jedan": "101",
        "sto deset": "110",
        "dvjesto": "200",
        "tristo": "300",
        "devetsto devedeset devet": "999",
        "hiljada": "1000",
        "dvije hiljade": "2000",
        "devet hiljada": "9000",
        "sto hiljada": "100000",
        "milion": "1000000",
        "dva miliona": "2000000",
        "milijarda": "1000000000",
        "jedan čovek": "jedan čovek",
        "minus dvadeset i jedan": "minus dvadeset i jedan",
        "dvadeset i jedan euro": "dvadeset i jedan euro",
        "dvije konvertibilne marke": "dvije konvertibilne marke",
        "dvadeset i jedan posto": "dvadeset i jedan posto",
        "dvadeset i jedan fening": "dvadeset i jedan fening",
        "dvije trećine": "dvije trećine",
        "dvije i po": "dvije i po",
        "dvije i jedna polovina": "dvije i jedna polovina",
        "tri zarez pet": "tri zarez pet",
        "dvadeset i jedan sat": "dvadeset i jedan sat",
        "dvadeset i jedan januar": "dvadeset i jedan januar",
        "dvadeset i jedan prvi": "dvadeset i jedan prvi",
        "dvadeset dvadeset": "dvadeset dvadeset",
        "dva milijarda": "dva milijarda",
        "2024-01-02 1.5 -2": "2024-01-02 1.5 -2",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_serbian_cardinals_support_cyrillic_and_latin_scripts():
    from hyperion.text_norm.serbian_number_normalizer import (
        SerbianDigitsToWordsNumberNormalizer,
        SerbianWordToDigitsNumberNormalizer,
    )

    examples = {
        "0": "нула",
        "1": "један",
        "10": "десет",
        "11": "једанаест",
        "19": "деветнаест",
        "20": "двадесет",
        "21": "двадесет један",
        "99": "деведесет девет",
        "100": "сто",
        "101": "сто један",
        "200": "двеста",
        "300": "триста",
        "400": "четиристо",
        "600": "шестсто",
        "900": "деветсто",
        "1000": "хиљаду",
        "1001": "хиљаду један",
        "2000": "две хиљаде",
        "1256": "хиљаду двеста педесет шест",
        "10430": "десет хиљада четиристо тридесет",
        "74999": "седамдесет четири хиљаде деветсто деведесет девет",
        "10000": "десет хиљада",
        "100000": "сто хиљада",
        "1000000": "милион",
        "2000000": "два милиона",
        "1000000000": "милијарда",
        "999999999999": (
            "деветсто деведесет девет милијарди "
            "деветсто деведесет девет милиона "
            "деветсто деведесет девет хиљада "
            "деветсто деведесет девет"
        ),
    }
    cyrillic = SerbianDigitsToWordsNumberNormalizer()
    latin = SerbianDigitsToWordsNumberNormalizer(script="latin")
    latin_examples = {
        "0": "nula",
        "1": "jedan",
        "10": "deset",
        "11": "jedanaest",
        "19": "devetnaest",
        "20": "dvadeset",
        "21": "dvadeset jedan",
        "99": "devedeset devet",
        "100": "sto",
        "101": "sto jedan",
        "200": "dvesta",
        "300": "trista",
        "400": "četiristo",
        "600": "šeststo",
        "900": "devetsto",
        "1000": "hiljadu",
        "1001": "hiljadu jedan",
        "2000": "dve hiljade",
        "1256": "hiljadu dvesta pedeset šest",
        "10430": "deset hiljada četiristo trideset",
        "74999": "sedamdeset četiri hiljade devetsto devedeset devet",
        "10000": "deset hiljada",
        "100000": "sto hiljada",
        "1000000": "milion",
        "2000000": "dva miliona",
        "1000000000": "milijarda",
        "999999999999": (
            "devetsto devedeset devet milijardi devetsto devedeset devet miliona "
            "devetsto devedeset devet hiljada devetsto devedeset devet"
        ),
    }
    for numeral, words in examples.items():
        assert cyrillic(numeral) == words
        assert latin(numeral) == latin_examples[numeral]
        if numeral == "100":
            # Standalone ``сто`` can mean the ordinary noun “table”.
            assert (
                SerbianWordToDigitsNumberNormalizer(script="cyrillic")(words) == words
            )
            assert SerbianWordToDigitsNumberNormalizer(script="latin")(
                latin_examples[numeral]
            ) == (latin_examples[numeral])
            continue
        assert SerbianWordToDigitsNumberNormalizer(script="cyrillic")(words) == str(
            numeral
        )
        assert SerbianWordToDigitsNumberNormalizer(script="latin")(
            latin_examples[numeral]
        ) == str(numeral)
    assert cyrillic("dvadeset jedan") == "двадесет један"
    assert latin("двадесет један") == "dvadeset jedan"
    assert cyrillic("jedan drugog") == "jedan drugog"
    assert latin("један другог") == "један другог"
    assert cyrillic("sto") == "sto"  # Also means "table".
    assert latin("сто") == "сто"
    assert cyrillic("1.5 -2 2024-01-02") == ("1.5 минус два 2024-01-02")
    assert cyrillic("1" + "0" * 12) == "1" + "0" * 12
    try:
        SerbianDigitsToWordsNumberNormalizer(script="mixed")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported Serbian output script must be rejected")


def test_serbian_text_normalizer_uses_configured_script_for_both_inputs():
    cyrillic = SerbianTextNormalizer()
    latin = SerbianTextNormalizer(script="latin")

    assert cyrillic("Imam 21 knjigu.") == "imam двадесет један knjigu"
    assert cyrillic("Imam dvadeset jedan knjigu.") == "imam двадесет један knjigu"
    assert cyrillic("jedan drugog") == "jedan drugog"
    assert cyrillic("sto") == "sto"
    assert latin("Имам 21 књигу.") == "имам dvadeset jedan књигу"
    assert latin("Имам двадесет један књигу.") == "имам dvadeset jedan књигу"


def test_serbian_digits_to_words_supports_decimals_percentages_and_rsd():
    from hyperion.text_norm.serbian_number_normalizer import (
        SerbianDigitsToWordsNumberNormalizer,
    )

    cyrillic = SerbianDigitsToWordsNumberNormalizer()
    latin = SerbianDigitsToWordsNumberNormalizer(script="latin")
    examples = {
        "3,4": ("три зарез четири", "tri zarez četiri"),
        "3,14": ("три зарез четрнаест", "tri zarez četrnaest"),
        "0,05": ("нула зарез нула пет", "nula zarez nula pet"),
        "1,20": ("један зарез два нула", "jedan zarez dva nula"),
        "−2,5": ("минус два зарез пет", "minus dva zarez pet"),
        "1%": ("један проценат", "jedan procenat"),
        "2%": ("два процента", "dva procenta"),
        "25%": ("двадесет пет процената", "dvadeset pet procenata"),
        "1,2%": (
            "један зарез два процената",
            "jedan zarez dva procenata",
        ),
        "RSD 1": ("један динар", "jedan dinar"),
        "RSD 2": ("два динара", "dva dinara"),
        "5 RSD": ("пет динара", "pet dinara"),
        "RSD 85,50": (
            "осамдесет пет динара и педесет пара",
            "osamdeset pet dinara i pedeset para",
        ),
        "3,02 RSD": (
            "три динара и две паре",
            "tri dinara i dve pare",
        ),
        "RSD 0,50": ("педесет пара", "pedeset para"),
        "−RSD 1,50": (
            "минус један динар и педесет пара",
            "minus jedan dinar i pedeset para",
        ),
        "RSD -1,50": (
            "минус један динар и педесет пара",
            "minus jedan dinar i pedeset para",
        ),
    }
    for written, (expected_cyrillic, expected_latin) in examples.items():
        assert cyrillic(written) == expected_cyrillic
        assert latin(written) == expected_latin

    assert cyrillic("1.234,50 RSD") == (
        "хиљаду двеста тридесет четири динара и педесет пара"
    )
    for unsupported in (
        "3.14",
        "+2,5",
        "01,5",
        "1,234 RSD",
        "12.50 RSD",
        "2024-01-02",
        "10:30",
    ):
        assert cyrillic(unsupported) == unsupported

    assert cyrillic("1e3") == "један пута десет на степен три"

    assert SerbianTextNormalizer()("Cena je 85,50 RSD.") == (
        "cena je осамдесет пет динара и педесет пара"
    )
    assert SerbianTextNormalizer(script="latin")("Цена је 85,50 RSD.") == (
        "цена је osamdeset pet dinara i pedeset para"
    )


def test_eastern_armenian_cardinals_match_independent_examples():
    from hyperion.text_norm.armenian_number_normalizer import (
        ArmenianDigitsToWordsNumberNormalizer,
        ArmenianWordToDigitsNumberNormalizer,
    )

    normalize = ArmenianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "զրո",
        "1": "մեկ",
        "2": "երկու",
        "3": "երեք",
        "4": "չորս",
        "5": "հինգ",
        "6": "վեց",
        "7": "յոթ",
        "8": "ութ",
        "9": "ինը",
        "10": "տասը",
        "11": "տասնմեկ",
        "12": "տասներկու",
        "19": "տասնինը",
        "20": "քսան",
        "21": "քսանմեկ",
        "29": "քսանինը",
        "30": "երեսուն",
        "40": "քառասուն",
        "50": "հիսուն",
        "60": "վաթսուն",
        "70": "յոթանասուն",
        "80": "ութսուն",
        "90": "իննսուն",
        "99": "իննսունինը",
        "100": "հարյուր",
        "101": "հարյուր մեկ",
        "123": "հարյուր քսաներեք",
        "200": "երկու հարյուր",
        "300": "երեք հարյուր",
        "745": "յոթ հարյուր քառասունհինգ",
        "999": "ինը հարյուր իննսունինը",
        "1000": "հազար",
        "2000": "երկու հազար",
        "10000": "տասը հազար",
        "100000": "հարյուր հազար",
        "1000000": "միլիոն",
        "2000000": "երկու միլիոն",
        "1000000000": "միլիարդ",
        "999999999999": (
            "ինը հարյուր իննսունինը միլիարդ "
            "ինը հարյուր իննսունինը միլիոն "
            "ինը հարյուր իննսունինը հազար "
            "ինը հարյուր իննսունինը"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    forward = ArmenianWordToDigitsNumberNormalizer()
    # The numeral tables and grammar examples independently document fused
    # tens, spaced scales, and both fused and separated hundred constructions.
    forward_examples = {
        "զրո": "0",
        "մեկ": "մեկ",
        "երկու": "2",
        "տասը": "10",
        "տասնմեկ": "11",
        "տասնինը": "19",
        "քսանմեկ": "21",
        "քսանինը": "29",
        "երեսունհինգ": "35",
        "իննսունինը": "99",
        "հարյուր": "100",
        "հարյուր մեկ": "101",
        "հարյուր քսաներեք": "123",
        "երկու հարյուր": "200",
        "յոթ հարյուր քառասունհինգ": "745",
        "երեքհարյուր հիսունմեկ": "351",
        "հազար": "1000",
        "երկու հազար": "2000",
        "երկու հազար երեք հարյուր վաթսունութ": "2368",
        "հարյուր հազար": "100000",
        "միլիոն": "1000000",
        "երկու միլիոն": "2000000",
        "միլիարդ": "1000000000",
    }
    for words, expected in forward_examples.items():
        assert forward(words) == expected, words
    assert forward("մեկ երկու") == "մեկ երկու"
    assert forward("երկու միլիոն զրո") == "երկու միլիոն զրո"
    assert forward("քսանմեկ, քսաներկու") == "21, 22"
    assert forward("առաջին և երկրորդ") == "առաջին և երկրորդ"
    assert forward("3.5 -2 2024-01-02") == "3.5 -2 2024-01-02"
    assert forward("1000000000000") == "1000000000000"
    assert normalize("1.5 -2 2024-01-02") == "1.5 մինուս երկու 2024-01-02"
    assert normalize("1" + "0" * 12) == "1" + "0" * 12


def test_armenian_text_normalizer_expands_cardinals_and_preserves_other_numbers():
    normalize = ArmenianTextNormalizer()

    assert normalize("Ես ունեմ 21 գիրք։") == "ես ունեմ քսանմեկ գիրք"
    assert normalize("երեքհարյուր հիսունմեկ") == "երեք հարյուր հիսունմեկ"
    assert normalize("մեկ գիրք") == "մեկ գիրք"
    assert normalize("Ամսաթիվը 2024-01-02, արժեքը 1.50") == (
        "ամսաթիվը 2024-01-02 արժեքը 1.50"
    )
    expanded = {
        "3,14": "երեք ամբողջ տասնչորս հարյուրերորդական",
        "0,45": "զրո ամբողջ քառասունհինգ հարյուրերորդական",
        "375,0891": (
            "երեք հարյուր յոթանասունհինգ ամբողջ ութ հարյուր "
            "իննսունմեկ տասհազարերորդական"
        ),
        "-2": "մինուս երկու",
        "−2,5": "մինուս երկու ամբողջ հինգ տասնորդական",
        "+2": "պլյուս երկու",
        "+2,5": "պլյուս երկու ամբողջ հինգ տասնորդական",
        "5%": "հինգ տոկոս",
        "+5%": "պլյուս հինգ տոկոս",
        "2,5%": "երկու ամբողջ հինգ տասնորդական տոկոս",
        "֏50,20": "հիսուն դրամ քսան լումա",
        "+֏1,00": "պլյուս մեկ դրամ զրո լումա",
        "֏+1,00": "պլյուս մեկ դրամ զրո լումա",
        "AMD 1,00": "մեկ դրամ զրո լումա",
        "-0,05 AMD": "մինուս զրո դրամ հինգ լումա",
    }
    for source, expected in expanded.items():
        assert normalize.number_normalizer(source) == expected
        assert normalize(source) == expected
    ordinals = {
        "1-ին": "առաջին",
        "2-րդ": "երկրորդ",
        "3-րդ": "երրորդ",
        "4-րդ": "չորրորդ",
        "5-րդ": "հինգերորդ",
        "10-րդ": "տասներորդ",
        "21-րդ": "քսանմեկերորդ",
        "100-րդ": "հարյուրերորդ",
    }
    for source, expected in ordinals.items():
        assert normalize.number_normalizer(source) == expected
        assert normalize(source) == expected
    for unchanged in (
        "1.5",
        "2,12345",
        "01,5",
        "2024-01-02",
        "12:30",
        "$12",
        "֏2,345",
        "2 + 3",
        "1-րդ",
        "01-րդ",
        "101-րդ",
        "2+3",
        "−2+3",
    ):
        assert normalize.number_normalizer(unchanged) == unchanged


def test_shona_cardinals_match_attested_forms_and_supported_range():
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaDigitsToWordsNumberNormalizer,
    )

    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "1": "motsi",
        "2": "piri",
        "3": "tatu",
        "4": "ina",
        "5": "shanu",
        "6": "tanhatu",
        "7": "nomwe",
        "8": "sere",
        "9": "pfumbamwe",
        "10": "gumi",
        "11": "gumi nerimwe",
        "12": "gumi nembiri",
        "13": "gumi nenhatu",
        "14": "gumi neina",
        "15": "gumi neshanu",
        "16": "gumi nenhanhatu",
        "17": "gumi nenomwe",
        "18": "gumi nesere",
        "19": "gumi nepfumbamwe",
        "20": "makumi maviri",
        "21": "makumi maviri neimwe",
        "22": "makumi maviri nembiri",
        "25": "makumi maviri neshanu",
        "29": "makumi maviri nepfumbamwe",
        "30": "makumi matatu",
        "40": "makumi mana",
        "50": "makumi mashanu",
        "60": "makumi matanhatu",
        "70": "makumi manomwe",
        "80": "makumi masere",
        "90": "makumi mapfumbamwe",
        "95": "makumi mapfumbamwe neshanu",
        "99": "makumi mapfumbamwe nepfumbamwe",
        "100": "zana",
        "101": "zana neimwe",
        "108": "zana nesere",
        "125": "zana nemakumi maviri neshanu",
        "200": "mazana maviri",
        "300": "mazana matatu",
        "400": "mazana mana",
        "500": "mazana mashanu",
        "600": "mazana matanhatu",
        "700": "mazana manomwe",
        "800": "mazana masere",
        "900": "mazana mapfumbamwe",
        "1000": "chiuru",
        "2000": "zviuru zviviri",
        "3000": "zviuru zvitatu",
        "5000": "zviuru zvishanu",
        "10000": "zviuru gumi",
        "100000": "zviuru zana",
        "201000": "zviuru zana maviri neimwe",
        "1000000": "miriyoni imwe",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("0") == "zai"
    assert normalize("ziro") == "ziro"
    assert normalize("-2 −5 -1000000") == (
        "mainasi piri mainasi shanu mainasi miriyoni imwe"
    )
    for unsupported in (
        "-0",
        "-02",
        "-1000001",
        "2024-01-02",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("-10%") == "mainasi zvinhu gumi kubva muzana"
    assert normalize("1.5 2024-01-02") == "motsi chimiso shanu 2024-01-02"
    assert normalize("1000001 999999999") == "1000001 999999999"


def test_shona_expands_only_independently_attested_million_expressions():
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaDigitsToWordsNumberNormalizer,
    )

    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        # SACP Matching Grants brochure: three million dollars.
        "3000000": "mamiriyoni matatu",
        # VOA Shona report states 3.3 million people (three million and
        # three hundred thousand), with the displayed Shona phrase.
        "3300000": "mamiriyoni matatu nezviuru mazana matatu",
        # The Zimbabwean newspaper reports salaries totaling 17 million.
        "17000000": "mamiriyoni gumi nemanomwe",
        # VOA Shona reports 30 million US dollars.
        "30000000": "mamiriyoni makumi matatu",
        # Shona Contemporary Bible, Revelation 9:16: 200 million horsemen.
        "200000000": "mamiriyoni mazana maviri",
    }
    for digits, words in examples.items():
        assert normalize(digits) == words
    assert normalize("1000001 999999999 200000001") == ("1000001 999999999 200000001")
    assert normalize("-17000000") == "mainasi mamiriyoni gumi nemanomwe"


def test_shona_attested_whole_number_percentages():
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaDigitsToWordsNumberNormalizer,
    )

    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "10%": "zvinhu gumi kubva muzana",
        "20%": "zvinhu makumi maviri kubva muzana",
        "30%": "makumi matatu kubva muzana",
        "50%": "makumi mashanu kubva muzana",
        "70%": "makumi manomwe kubva muzana",
        "80%": "zvinhu makumi masere kubva muzana",
        "95%": "makumi mapfumbamwe nezvishanu kubva muzana",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    for unsupported in (
        "0%",
        "25%",
        "28%",
        "31%",
        "100%",
        "020%",
        "-25%",
        "+20%",
    ):
        assert normalize(unsupported) == unsupported

    assert normalize("18.4%") == "zvikamu gumi nesere nezviga zvina kubva muzana"


def test_shona_expands_only_sourced_usd_amounts():
    """Expand only independently sourced Shona dollar price phrases."""
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaDigitsToWordsNumberNormalizer,
    )

    normalize = ShonaDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1": "dhora rimwe",
        "5 USD": "madhora mashanu",
        "USD 20": "makumi maviri emadhora",
        "USD 12": "madhora gumi nemaviri",
        "USD 15": "madhora gumi nemashanu",
        "USD 30": "madhora makumi matatu",
        "USD 35": "madhora makumi matatu nemashanu",
        "USD 40": "madhora makumi mana",
        "USD 85": "madhora makumi masere nemashanu",
        "50 USD": "madhora makumi mashanu",
        "USD 100": "zana remadhora",
        "USD 200": "mazana maviri emadhora",
        "USD 250": "mazana maviri nemakumi mashanu emadhora",
        "USD 300": "mazana matatu emadhora",
        "USD 195": "madhora zana nemakumi mapfumbamwe nemashanu",
        "USD 0.04": "masendi mana",
        "USD 0.20": "masendi makumi maviri",
        "-USD 5": "mainasi madhora mashanu",
        "USD −10": "mainasi madhora gumi",
        "-5 USD": "mainasi madhora mashanu",
        "USD -0.20": "mainasi masendi makumi maviri",
        "USD -0.50": "mainasi masendi makumi mashanu",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert normalize("USD 2") == "madhora maviri"

    for unsupported in (
        "USD 5.00",
        "USD 1.50",
        "USD 0.21",
        "USD 01",
        "-USD 0",
        "+USD 5",
        "$5",
    ):
        assert normalize(unsupported) == unsupported

    assert normalize("ZWG 5") == "shanu ZiG"
    assert normalize("ZWG 5.50") == "shanu chimiso shanu ziro ZWG"

    assert ShonaTextNormalizer()("Ndabhadhara USD 5.") == (
        "ndabhadhara madhora mashanu"
    )
    assert ShonaTextNormalizer()("Ndabhadhara USD 20.") == (
        "ndabhadhara makumi maviri emadhora"
    )
    assert ShonaTextNormalizer()("Ndabhadhara USD 0.50.") == (
        "ndabhadhara masendi makumi mashanu"
    )
    assert ShonaTextNormalizer()("Ndabhadhara USD 0.20.") == (
        "ndabhadhara masendi makumi maviri"
    )
    assert ShonaTextNormalizer()("Ndabhadhara USD -0.50.") == (
        "ndabhadhara mainasi masendi makumi mashanu"
    )


def test_shona_botswana_pula_amounts_retain_currency_code():
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaDigitsToWordsNumberNormalizer,
    )

    normalize = ShonaDigitsToWordsNumberNormalizer()
    assert normalize("BWP 1; 5 BWP; −BWP 20") == (
        "motsi BWP; shanu BWP; mainasi makumi maviri BWP"
    )
    assert normalize("BWP 1,000,000") == "miriyoni imwe BWP"
    assert normalize("BWP 0.50") == "ziro chimiso shanu ziro BWP"
    for unsupported in (
        "BWP 01",
        "BWP 10,00",
        "BWP 01,000",
        "BWP -0",
        "+BWP 5",
        "BWP 999999999",
    ):
        assert normalize(unsupported) == unsupported

    assert ShonaTextNormalizer()("Ndine BWP 20.") == "ndine makumi maviri BWP"


def test_shona_mozambican_metical_amounts_retain_currency_code():
    from hyperion.text_norm.shona_number_normalizer import (
        ShonaDigitsToWordsNumberNormalizer,
    )

    normalize = ShonaDigitsToWordsNumberNormalizer()
    assert normalize("MZN 1; 2 MZN; −MZN 20") == (
        "motsi MZN; piri MZN; mainasi makumi maviri MZN"
    )
    assert normalize("MZN 1,000") == "MZN 1,000"
    assert normalize("MZN 2.50") == "piri chimiso shanu ziro MZN"
    for unsupported in (
        "MZN 01",
        "MZN -0",
        "+MZN 5",
        "MZN 999999999",
    ):
        assert normalize(unsupported) == unsupported

    assert ShonaTextNormalizer()("Ndine MZN 20.") == "ndine makumi maviri MZN"


def test_shona_text_normalizer_expands_cardinals_and_canonicalizes_zero():
    normalize = ShonaTextNormalizer()

    assert normalize("Ndine 25 mabhuku.") == "ndine makumi maviri neshanu mabhuku"
    assert normalize("Ndine mabhuku 0.") == "ndine mabhuku zai"
    assert normalize("Ndine mabhuku ziro.") == "ndine mabhuku zai"
    assert normalize("Ndine mabhuku ZIRO.") == "ndine mabhuku zai"
    # The forward parser accepts sourced lexical and construction variants;
    # render those values with the same attested-first forms as digit input.
    assert normalize("Ndine poshi bhuku.") == "ndine motsi bhuku"
    assert normalize("Ndine modza bhuku.") == "ndine motsi bhuku"
    assert normalize("Ndine potsi bhuku.") == "ndine motsi bhuku"
    assert normalize("gumi nematatu") == "gumi nenhatu"
    # Sourced hundreds-of-thousands aliases normalize to the same canonical
    # reverse forms as their digit spellings.
    for digits, words in (
        ("100000", "mazana ezviuru"),
        ("300000", "mazana matatu ezviuru"),
        ("800000", "mazana masere ezviuru"),
    ):
        assert normalize(digits) == normalize(words)
    # Context guards keep number-like words in ordinary expressions intact.
    assert normalize("motsi iyi") == "motsi iyi"
    assert normalize("motsi wechikwata") == "motsi wechikwata"
    assert normalize("potsi iyi") == "potsi iyi"
    assert normalize("potsi yangu") == "potsi yangu"
    assert normalize("makumi maviri Chukumi") == "makumi maviri chukumi"
    assert normalize("Zuva iri 2024-01-02, mutengo 1.50") == (
        "zuva iri 2024-01-02 mutengo motsi chimiso shanu ziro"
    )


def test_icelandic_cardinals_use_standalone_masculine_forms():
    from hyperion.text_norm.icelandic_number_normalizer import (
        IcelandicDigitsToWordsNumberNormalizer,
        IcelandicWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.icelandic_text_normalizer import IcelandicTextNormalizer

    normalize = IcelandicDigitsToWordsNumberNormalizer()
    examples = {
        "0": "núll",
        "1": "einn",
        "2": "tveir",
        "3": "þrír",
        "4": "fjórir",
        "5": "fimm",
        "9": "níu",
        "10": "tíu",
        "11": "ellefu",
        "12": "tólf",
        "13": "þrettán",
        "19": "nítján",
        "20": "tuttugu",
        "21": "tuttugu og einn",
        "22": "tuttugu og tveir",
        "30": "þrjátíu",
        "40": "fjörutíu",
        "50": "fimmtíu",
        "60": "sextíu",
        "70": "sjötíu",
        "80": "áttatíu",
        "90": "níutíu",
        "99": "níutíu og níu",
        "100": "hundrað",
        "101": "hundrað og einn",
        "110": "hundrað og tíu",
        "123": "hundrað tuttugu og þrír",
        "200": "tvö hundruð",
        "300": "þrjú hundruð",
        "999": "níu hundruð níutíu og níu",
        "1000": "eitt þúsund",
        "1001": "eitt þúsund og einn",
        "2000": "tvö þúsund",
        "10000": "tíu þúsund",
        "100000": "hundrað þúsund",
        "1234": "eitt þúsund tvö hundruð þrjátíu og fjórir",
        "1000000": "ein milljón",
        "1000001": "ein milljón og einn",
        "2000000": "tvær milljónir",
        "21000000": "tuttugu og ein milljón",
        "22000000": "tuttugu og tvær milljónir",
        "1000000000": "einn milljarður",
        "2000000000": "tveir milljarðar",
        "5000000000": "fimm milljarðar",
        "21000000000": "tuttugu og einn milljarður",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words, numeral
    assert normalize("0,45") == "núll komma fjórir fimm"
    assert normalize("1,05") == "einn komma núll fimm"
    assert normalize("+2; +2,5; +5%") == (
        "plús tveir; plús tveir komma fimm; plús fimm prósent"
    )
    assert normalize("−2,5") == "mínus tveir komma fimm"
    assert normalize("5%") == "fimm prósent"
    assert normalize("1.234,50") == (
        "eitt þúsund tvö hundruð þrjátíu og fjórir komma fimm núll"
    )
    assert normalize("1.234 567") == "1.234 567"
    assert normalize("2 + 3; 2+3; −2+3; 2 × 3") == ("2 + 3; 2+3; −2+3; 2 × 3")
    assert normalize("2024-10-22") == "2024-10-22"
    isk_examples = {
        "ISK 0": "núll krónur",
        "ISK 1": "ein króna",
        "ISK 2": "tvær krónur",
        "ISK 3": "þrjár krónur",
        "ISK 4": "fjórar krónur",
        "ISK 11": "ellefu krónur",
        "ISK 21": "tuttugu og ein króna",
        "ISK 22": "tuttugu og tvær krónur",
        "ISK 100": "eitt hundrað krónur",
        "ISK 131": "eitt hundrað þrjátíu og ein króna",
        "ISK 469": "fjögur hundruð sextíu og níu krónur",
        "ISK 620": "sex hundruð og tuttugu krónur",
        "ISK 1.000": "eitt þúsund krónur",
        "ISK 1.254": "eitt þúsund tvö hundruð fimmtíu og fjórar krónur",
        "ISK 230.560": ("tvö hundruð og þrjátíu þúsund fimm hundruð og sextíu krónur"),
        "ISK 1.250.000": ("ein milljón tvö hundruð og fimmtíu þúsund krónur"),
        "10 m.kr.": "tíu milljónir króna",
        "38 m.kr.": "þrjátíu og átta milljónir króna",
        "−ISK 21": "mínus tuttugu og ein króna",
        "+ISK 21": "plús tuttugu og ein króna",
        "21 ISK": "tuttugu og ein króna",
    }
    for amount, expected in isk_examples.items():
        assert normalize(amount) == expected
    assert normalize("ISK 1,50") == "ein komma fimm núll krónur"
    assert normalize("5,2 m.kr.") == "5,2 m.kr."
    assert normalize("ISK 1.000.000.000.000") == "ISK 1.000.000.000.000"
    assert normalize("ISK 2 million") == "ISK 2 million"
    assert normalize("ISK 2 milljónir") == "ISK 2 milljónir"
    assert normalize("ISK 2 milljarðar") == "ISK 2 milljarðar"
    assert normalize("ISK +2") == "plús tvær krónur"
    assert IcelandicTextNormalizer()("−2,5%") == "mínus tveir komma fimm prósent"
    forward = IcelandicWordToDigitsNumberNormalizer()
    forward_examples = {
        "núll": "0",
        "einn": "einn",
        "tveir": "2",
        "tvær": "2",
        "tvö": "2",
        "þrír": "3",
        "þrjár": "3",
        "þrjú": "3",
        "fjórir": "4",
        "fjórar": "4",
        "fjögur": "4",
        "fimm": "5",
        "tuttugu og einn": "21",
        "tuttugu og ein": "21",
        "þrjátíu og tvær": "32",
        "hundrað": "100",
        "hundrað og tíu": "110",
        "hundrað tuttugu og þrír": "123",
        "tvö hundruð": "200",
        "níu hundruð níutíu og níu": "999",
        "eitt þúsund": "1000",
        "eitt þúsund og einn": "1001",
        "tvö þúsund": "2000",
        "eitt þúsund tvö hundruð þrjátíu og fjórir": "1234",
        "ein milljón": "1000000",
    }
    for words, expected in forward_examples.items():
        assert forward(words) == expected, words
    assert forward("einn hestur") == "einn hestur"
    assert forward("einn þúsund") == "einn þúsund"
    assert forward("eitt þúsund og tuttugu og sex") == ("eitt þúsund og tuttugu og sex")
    assert forward("tuttugu og einn, tuttugu og tvær") == "21, 22"
    assert forward("fyrsti og annar") == "fyrsti og annar"
    assert forward("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"
    assert forward("1000001") == "1000001"
    assert IcelandicTextNormalizer()("Ég á 21 bók.") == "ég á tuttugu og einn bók"
    assert IcelandicTextNormalizer()("5000000000") == "fimm milljarðar"
    assert IcelandicTextNormalizer()("+2; 2 + 3") == "plús tveir 2 + 3"
    assert normalize("1.5 -2 2024-01-02") == "1.5 mínus tveir 2024-01-02"
    assert normalize("1000001") == "ein milljón og einn"
    assert normalize("999999999999").startswith("níu hundruð níutíu og níu milljarðar")
    assert normalize("1000000000000") == "1000000000000"


def test_icelandic_scientific_notation_preserves_mantissa_and_exponent():
    from hyperion.text_norm.icelandic_number_normalizer import (
        IcelandicDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.icelandic_text_normalizer import IcelandicTextNormalizer

    normalize = IcelandicDigitsToWordsNumberNormalizer()
    # The Icelandic workbook gives 200,7 = 2,007 × 10², 0,00465 =
    # 4,65 × 10⁻³, and 297300000 = 2,973 × 10⁸. The canonical reading
    # follows its terminology for multiplying by a power of ten and naming
    # the exponent; the power is never evaluated.
    examples = {
        "2,007×10^2": (
            "tveir komma núll núll sjö margfaldað með veldi á tíu " "veldisvísir tveir"
        ),
        "4,65×10^-3": (
            "fjórir komma sex fimm margfaldað með veldi á tíu " "veldisvísir mínus þrír"
        ),
        "2,973E8": (
            "tveir komma níu sjö þrír margfaldað með veldi á tíu " "veldisvísir átta"
        ),
        "−1,5e−3": (
            "mínus einn komma fimm margfaldað með veldi á tíu " "veldisvísir mínus þrír"
        ),
        "1,0E+2": (
            "einn komma núll margfaldað með veldi á tíu " "veldisvísir plús tveir"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert IcelandicTextNormalizer()(source) == expected
    for unsupported in (
        "01e3",
        "1e+",
        "1e1000000000000",
        "1.5e3",
        "2024-10-22",
        "ISK 2,5e3",
    ):
        assert normalize(unsupported) == unsupported


def test_nepali_cardinals_use_lexical_forms_and_south_asian_scales():
    from hyperion.text_norm.nepali_number_normalizer import (
        NepaliDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.nepali_text_normalizer import NepaliTextNormalizer

    normalize = NepaliDigitsToWordsNumberNormalizer()
    examples = {
        "0": "शून्य",
        "1": "एक",
        "2": "दुई",
        "3": "तीन",
        "4": "चार",
        "5": "पाँच",
        "6": "छ",
        "7": "सात",
        "8": "आठ",
        "9": "नौ",
        "10": "दस",
        "11": "एघार",
        "12": "बाह्र",
        "13": "तेह्र",
        "14": "चौध",
        "15": "पन्ध्र",
        "16": "सोह्र",
        "17": "सत्र",
        "18": "अठार",
        "19": "उन्नाइस",
        "20": "बीस",
        "21": "एक्काइस",
        "22": "बाइस",
        "23": "तेइस",
        "24": "चौबिस",
        "25": "पच्चिस",
        "29": "उनन्तिस",
        "30": "तीस",
        "40": "चालिस",
        "50": "पचास",
        "60": "साठी",
        "70": "सत्तरी",
        "80": "असी",
        "90": "नब्बे",
        "99": "उनान्सय",
        "100": "एक सय",
        "101": "एक सय एक",
        "200": "दुई सय",
        "999": "नौ सय उनान्सय",
        "1000": "एक हजार",
        "10000": "दस हजार",
        "100000": "एक लाख",
        "1000000": "दस लाख",
        "10000000": "एक करोड",
        "1000000000": "एक अर्ब",
        "100000000000": "एक खर्ब",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("२१") == "एक्काइस"
    assert NepaliTextNormalizer()("मसँग २१ किताब छन्।") == "मसँग एक्काइस किताब छन्"
    assert NepaliTextNormalizer()("मसँग दश किताब छन्।") == "मसँग दस किताब छन्"
    assert NepaliTextNormalizer()("उनन्तीस जना आए।") == "उनन्तिस जना आए"
    assert NepaliTextNormalizer()("बैसाख एक गते दुई हजार उनन्तीस साल") == (
        "बैसाख एक गते दुई हजार उनन्तीस साल"
    )
    assert NepaliTextNormalizer()("बैसाख दस") == "बैसाख दस"
    assert NepaliTextNormalizer()("दुई गुणा तीन") == "दुई गुणा तीन"
    assert NepaliTextNormalizer()("दुई डलर") == "दुई डलर"
    scientific_examples = {
        "1.5 × 10^-2": "एक दशमलव पाँच गुणा दसको घाताङ्क ऋणात्मक दुई",
        "2.00E+3": "दुई दशमलव शून्य शून्य गुणा दसको घाताङ्क धनात्मक तीन",
        "−4.20e−1": "ऋणात्मक चार दशमलव दुई शून्य गुणा दसको घाताङ्क ऋणात्मक एक",
        "३.५×१०^२": "तीन दशमलव पाँच गुणा दसको घाताङ्क दुई",
    }
    for source, expected in scientific_examples.items():
        assert normalize(source) == expected
    for unsupported in (
        "01.5e2",
        "1.5e",
        "1.5e10000000000000",
        "NPR 1e2",
        "1e2 NPR",
        "1e2%",
        "2024-01-02",
    ):
        assert normalize(unsupported) == unsupported
    assert NepaliTextNormalizer()("मान 1.5 × 10^-2") == (
        "मान एक दशमलव पाँच गुणा दसको घाताङ्क ऋणात्मक दुई"
    )
    assert normalize("3.14 0.05 -2 50%") == (
        "तीन दशमलव एक चार शून्य दशमलव शून्य पाँच ऋणात्मक दुई पचास प्रतिशत"
    )
    assert normalize("NPR 5.75 रु. ५.७५ 1,23,456.50 NPR") == (
        "पाँच रुपैयाँ पचहत्तर पैसा पाँच रुपैयाँ पचहत्तर पैसा "
        "एक लाख तेइस हजार चार सय छपन्न रुपैयाँ पचास पैसा"
    )
    assert normalize("NPR 1,234.50") == "एक हजार दुई सय चौतिस रुपैयाँ पचास पैसा"
    assert normalize("+NPR 1.50") == "धनात्मक एक रुपैयाँ पचास पैसा"
    assert normalize("NPR 0.50") == "पचास पैसा"
    assert normalize("NPR 1.234 +5 2024-01-02") == "NPR 1.234 +5 2024-01-02"
    assert normalize("1.5 -2 2024-01-02") == ("एक दशमलव पाँच ऋणात्मक दुई 2024-01-02")
    assert NepaliTextNormalizer()("दर 3.14 र NPR 5.75।") == (
        "दर तीन दशमलव एक चार र पाँच रुपैयाँ पचहत्तर पैसा"
    )
    assert NepaliTextNormalizer()("1,23,456.50 NPR") == (
        "एक लाख तेइस हजार चार सय छपन्न रुपैयाँ पचास पैसा"
    )
    assert NepaliTextNormalizer()("NPR 1.234") == "npr 1.234"
    indian_currency_examples = {
        "INR 1": "एक रुपियाँ",
        "₹2": "दुई रुपियाँ",
        "INR 1.50": "एक रुपियाँ पचास पैसा",
        "₹१.५०": "एक रुपियाँ पचास पैसा",
        "1,23,456.05 INR": ("एक लाख तेइस हजार चार सय छपन्न रुपियाँ पाँच पैसा"),
        "−₹0.50": "ऋणात्मक पचास पैसा",
        "INR 0.00": "शून्य रुपियाँ",
        "INR 1.234": "INR 1.234",
        "+INR 1": "धनात्मक एक रुपियाँ",
        "INR 01": "INR 01",
    }
    for source, expected in indian_currency_examples.items():
        assert normalize(source) == expected
    assert normalize("+INR 1.05") == "धनात्मक एक रुपियाँ पाँच पैसा"
    assert NepaliTextNormalizer()("मूल्य +NPR 1.50 र +INR 1") == (
        "मूल्य धनात्मक एक रुपैयाँ पचास पैसा र धनात्मक एक रुपियाँ"
    )
    assert NepaliTextNormalizer()("मूल्य ₹1,234.50") == (
        "मूल्य एक हजार दुई सय चौतिस रुपियाँ पचास पैसा"
    )
    assert normalize("1000000000000") == "दस खर्ब"
    assert normalize("10000000000000") == "10000000000000"


def test_welsh_decimal_and_vigesimal_numbers_share_configured_canonical_form():
    from hyperion.text_norm.welsh_number_normalizer import (
        WelshDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.welsh_text_normalizer import WelshTextNormalizer

    decimal = WelshDigitsToWordsNumberNormalizer()
    vigesimal = WelshDigitsToWordsNumberNormalizer(system="vigesimal")
    assert decimal("0 1 2 3 4 5 6 7 8 9") == (
        "sero un dau tri pedwar pump chwech saith wyth naw"
    )
    assert decimal("11 12 19 20 21 22 30 31 40 41 50 60 70 80 90 99") == (
        "un deg un un deg dau un deg naw dau ddeg dau ddeg un "
        "dau ddeg dau tri deg tri deg un pedwar deg pedwar deg un pum deg "
        "chwe deg saith deg wyth deg naw deg naw deg naw"
    )
    assert decimal("100 200 300 1000 2000") == ("cant dau gant tri chant mil dwy fil")
    assert decimal("100000") == "can mil"
    assert decimal("123 1001") == "cant dau ddeg tri mil ac un"
    assert decimal("un ar hugain") == "dau ddeg un"
    assert decimal("dwy ar hugain") == "dau ddeg dau"
    assert decimal("deuddeg") == "un deg dau"
    assert vigesimal("150 151 152 153") == (
        "cant a hanner cant a hanner cant ac un "
        "cant a hanner cant a dau cant a hanner cant a thri"
    )
    assert (
        WelshDigitsToWordsNumberNormalizer(system="vigesimal", gender="fem")("152 153")
        == "cant a hanner cant a dwy cant a hanner cant a thair"
    )
    assert vigesimal("un deg dau") == "deuddeg"
    assert decimal("dau ddeg dwy") == "dau ddeg dau"
    assert decimal("dau deg un") == "dau ddeg un"
    assert decimal("dwy gant") == "dau gant"
    assert vigesimal("21 22") == "un ar hugain dau ar hugain"
    assert vigesimal("dau ddeg un") == "un ar hugain"
    assert vigesimal("deugain ac un") == "un a deugain"
    assert vigesimal("123") == "cant tri ar hugain"
    assert decimal("cant tri ar hugain") == "cant dau ddeg tri"
    assert WelshTextNormalizer(system="vigesimal")("21") == "un ar hugain"
    welsh_vigesimal_text = WelshTextNormalizer(system="vigesimal")
    for value, expected in {
        "150": "cant a hanner",
        "151": "cant a hanner cant ac un",
        "152": "cant a hanner cant a dau",
        "153": "cant a hanner cant a thri",
    }.items():
        assert welsh_vigesimal_text(value) == expected
    assert (
        WelshDigitsToWordsNumberNormalizer(gender="fem")("2 22") == "dwy dau ddeg dwy"
    )
    assert WelshTextNormalizer()("Mae gen i 21 llyfr.") == "mae gen i dau ddeg un llyfr"
    assert WelshTextNormalizer()("un ar hugain o bobl") == "dau ddeg un o bobl"
    assert WelshTextNormalizer()("deuddeg") == "un deg dau"
    scientific = {
        "1e3": "un gwaith deg i'r pŵer tri",
        "6.02 × 10^23": "chwech pwynt sero dau gwaith deg i'r pŵer dau ddeg tri",
        "−4.7×10^-3": "minws pedwar pwynt saith gwaith deg i'r pŵer minws tri",
        "1.0E+2": "un pwynt sero gwaith deg i'r pŵer plws dau",
        "+1e3": "plws un gwaith deg i'r pŵer tri",
    }
    for source, expected in scientific.items():
        assert decimal(source) == expected
    plus_signed_examples = {
        "+5": "plws pump",
        "+1.05": "plws un pwynt sero pump",
        "+50%": "plws pum deg y cant",
        "+GBP 2": "plws dwy bunt",
        "£5 million": "pum miliwn o bunnoedd",
        "£1.5 million": "miliwn pum cant mil o bunnoedd",
        "£11 million": "un deg un miliwn o bunnoedd",
        "GBP 2 million": "dwy filiwn o bunnoedd",
        "10 biliwn GBP": "deg biliwn o bunnoedd",
        "−£5 miliwn": "minws pum miliwn o bunnoedd",
        "+EUR 1": "plws un ewro",
        "+ARS 1.05": "plws un pwynt sero pump peso yr Ariannin",
        "GBP 5": "pum punt",
        "GBP 2.05": "dwy bunt pum ceiniog",
        "£2.05": "dwy bunt pum ceiniog",
        "GBP 1.02": "un bunt dwy geiniog",
        "GBP 1.03": "un bunt tair ceiniog",
        "GBP 1.04": "un bunt pedair ceiniog",
    }
    for source, expected in plus_signed_examples.items():
        assert decimal(source) == expected
    assert vigesimal("£5 million") == "pum miliwn o bunnoedd"
    assert decimal("+£5 million") == "plws pum miliwn o bunnoedd"
    assert decimal("2+3") == "2+3"
    for unsupported in ("01e3", "1e", "1e1000000000000", "£1e3"):
        assert decimal(unsupported) == unsupported
    for unsupported in (
        "£1000 billion",
        "£05 million",
    ):
        assert decimal(unsupported) == unsupported
    euro_examples = {
        "EUR 1": "un ewro",
        "€2": "dau ewro",
        "EUR 3": "tri ewro",
        "€10.50": "deg ewro a hanner can sent",
        "10,50 EUR": "deg ewro a hanner can sent",
        "EUR 1,25": "un ewro a dau ddeg pump sent",
        "€0.50": "hanner can sent",
        "-EUR 2.10": "minws dau ewro a deg sent",
    }
    for source, expected in euro_examples.items():
        assert decimal(source) == expected
    argentine_peso_examples = {
        "ARS 0": "sero peso yr Ariannin",
        "ARS 1": "un peso yr Ariannin",
        "ARS 2": "dau peso yr Ariannin",
        "ARS 1.05": "un pwynt sero pump peso yr Ariannin",
        "-ARS 2.10": "minws dau pwynt un sero peso yr Ariannin",
        "1,234 ARS": "mil dau gant tri deg pedwar peso yr Ariannin",
    }
    for source, expected in argentine_peso_examples.items():
        assert decimal(source) == expected
    for unsupported in ("$1", "ARS 01", "ARS 1.234", "ARS 1,23"):
        assert decimal(unsupported) == unsupported
    for unsupported in (
        "EUR 1.234",
        "EUR 1.234,50",
        "EUR 1,234",
        "USD 1.00",
        "€1e3",
    ):
        assert decimal(unsupported) == unsupported
    assert WelshTextNormalizer()("Mae'n costio €10.50.") == (
        "mae n costio deg ewro a hanner can sent"
    )
    assert WelshTextNormalizer()("Mae'n costio £2.05.") == (
        "mae n costio dwy bunt pum ceiniog"
    )
    assert WelshTextNormalizer()("Mae'n costio £5 million.") == (
        "mae n costio pum miliwn o bunnoedd"
    )
    assert WelshTextNormalizer(remove_punctuation=False)("Mae 1e3") == (
        "mae un gwaith deg i'r pŵer tri"
    )
    assert decimal("un, cant, a dim") == "un, cant, a dim"
    assert WelshTextNormalizer()("un cant a dim") == "un cant a dim"
    assert WelshTextNormalizer()("un llyfr") == "un llyfr"


def test_bengali_cardinals_use_sourced_irregular_words_and_indic_scales():
    from hyperion.text_norm.bengali_number_normalizer import (
        BengaliDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.bengali_text_normalizer import BengaliTextNormalizer

    normalize = BengaliDigitsToWordsNumberNormalizer()
    examples = {
        "0": "শূন্য",
        "1": "এক",
        "2": "দুই",
        "3": "তিন",
        "4": "চার",
        "5": "পাঁচ",
        "6": "ছয়",
        "7": "সাত",
        "8": "আট",
        "9": "নয়",
        "10": "দশ",
        "11": "এগারো",
        "12": "বারো",
        "13": "তেরো",
        "14": "চৌদ্দ",
        "15": "পনেরো",
        "16": "ষোল",
        "17": "সতেরো",
        "18": "আঠারো",
        "19": "ঊনিশ",
        "20": "বিশ",
        "21": "একুশ",
        "22": "বাইশ",
        "23": "তেইশ",
        "24": "চব্বিশ",
        "25": "পঁচিশ",
        "29": "ঊনত্রিশ",
        "30": "ত্রিশ",
        "39": "ঊনচল্লিশ",
        "40": "চল্লিশ",
        "49": "ঊনপঞ্চাশ",
        "50": "পঞ্চাশ",
        "60": "ষাট",
        "70": "সত্তর",
        "80": "আশি",
        "90": "নব্বই",
        "99": "নিরানব্বই",
        "100": "একশো",
        "101": "একশো এক",
        "200": "দুইশো",
        "900": "নয়শো",
        "1000": "এক হাজার",
        "1065": "এক হাজার পঁয়ষট্টি",
        "10000": "দশ হাজার",
        "100000": "এক লাখ",
        "1000000": "দশ লাখ",
        "10000000": "এক কোটি",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("১২৩৪") == "এক হাজার দুইশো চৌত্রিশ"
    assert BengaliTextNormalizer()("আমার ২১টি বই আছে।") == "আমার একুশটি বই আছে"
    assert BengaliTextNormalizer()("আমার কুড়ি বই আছে।") == "আমার বিশ বই আছে"
    assert BengaliTextNormalizer()("হার 1e3%।") == ("হার এক গুণ দশের তিন ঘাত শতাংশ")
    assert BengaliTextNormalizer()("দুই লক্ষ মানুষ") == "দুই লাখ মানুষ"
    assert normalize("+5; +2.5; +25%") == (
        "ধনাত্মক পাঁচ; ধনাত্মক দুই দশমিক পাঁচ; ধনাত্মক পঁচিশ শতাংশ"
    )
    assert normalize("1e3%") == "এক গুণ দশের তিন ঘাত শতাংশ"
    assert normalize("১e৩%") == "এক গুণ দশের তিন ঘাত শতাংশ"
    assert normalize("1.20e-3%") == (
        "এক দশমিক দুই শূন্য গুণ দশের ঋণাত্মক তিন ঘাত শতাংশ"
    )
    assert normalize("+2×10^+4%") == ("ধনাত্মক দুই গুণ দশের ধনাত্মক চার ঘাত শতাংশ")
    for unsupported in (
        "1e3%%",
        "01e3%",
        "INR 1e3%",
        "1e3% INR",
        "1e1000000000000%",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("+INR 1.05; BDT +0.50") == (
        "ধনাত্মক এক ভারতীয় রুপি পাঁচ পয়সা; ধনাত্মক শূন্য বাংলাদেশী টাকা "
        "পঞ্চাশ পয়সা"
    )
    assert normalize("+INR +5") == "+INR +5"
    assert normalize("+5 + 2") == "+5 + 2"
    assert normalize("2+3") == "2+3"
    assert BengaliTextNormalizer()("মূল্য +৳ 1.50") == (
        "মূল্য ধনাত্মক এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    )
    assert (
        BengaliTextNormalizer(currency_locale="ben-BD")("মূল্য +৳ 1.50")
        == "মূল্য ধনাত্মক এক বাংলাদেশী টাকা পঞ্চাশ পয়সা"
    )
    # The parser must leave the numeral-like indefinite determiner unchanged.
    assert BengaliTextNormalizer()("একটি বই") == "একটি বই"
    assert normalize("ঘর12") == "ঘর12"
    assert normalize("12ঘর") == "12ঘর"
    for classifier in ("টা", "টি", "জন", "খানা"):
        assert normalize(f"12{classifier}") == f"বারো{classifier}"
    assert BengaliTextNormalizer()("5টা বাজে") == "5টা বাজে"
    assert normalize("1.5 -2 2024-01-02") == "এক দশমিক পাঁচ ঋণাত্মক দুই 2024-01-02"


def test_bengali_reverse_renderer_supports_extended_crore_composition():
    from hyperion.text_norm.bengali_number_normalizer import (
        BengaliDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.bengali_text_normalizer import BengaliTextNormalizer

    normalize = BengaliDigitsToWordsNumberNormalizer()
    examples = {
        "1000000000": "একশো কোটি",
        "10000000000": "এক হাজার কোটি",
        "1234567890": ("একশো তেইশ কোটি পঁয়তাল্লিশ লাখ সাতষট্টি হাজার আটশো নব্বই"),
        "999999999999": (
            "নিরানব্বই হাজার নয়শো নিরানব্বই কোটি নিরানব্বই লাখ "
            "নিরানব্বই হাজার নয়শো নিরানব্বই"
        ),
    }
    text_normalize = BengaliTextNormalizer()
    for digits, words in examples.items():
        assert normalize(digits) == words
        assert text_normalize(f"সংখ্যা {digits}") == text_normalize(f"সংখ্যা {words}")

    assert normalize("1000000000000") == "1000000000000"


def test_macedonian_cardinals_use_standalone_forms_and_scale_agreement():
    from hyperion.text_norm.macedonian_number_normalizer import (
        MacedonianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.macedonian_text_normalizer import MacedonianTextNormalizer

    normalize = MacedonianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "нула",
        "1": "еден",
        "2": "два",
        "3": "три",
        "4": "четири",
        "5": "пет",
        "6": "шест",
        "7": "седум",
        "8": "осум",
        "9": "девет",
        "10": "десет",
        "11": "единаесет",
        "12": "дванаесет",
        "13": "тринаесет",
        "14": "четиринаесет",
        "15": "петнаесет",
        "16": "шеснаесет",
        "17": "седумнаесет",
        "18": "осумнаесет",
        "19": "деветнаесет",
        "20": "дваесет",
        "21": "дваесет и еден",
        "29": "дваесет и девет",
        "30": "триесет",
        "40": "четириесет",
        "50": "педесет",
        "60": "шеесет",
        "70": "седумдесет",
        "80": "осумдесет",
        "90": "деведесет",
        "99": "деведесет и девет",
        "100": "сто",
        "101": "сто и еден",
        "105": "сто и пет",
        "120": "сто и дваесет",
        "123": "сто дваесет и три",
        "200": "двесте",
        "300": "триста",
        "400": "четиристотини",
        "600": "шестотини",
        "900": "деветстотини",
        "1000": "илјада",
        "2000": "две илјади",
        "401000": "четиристотини и една илјада",
        "2023": "две илјади дваесет и три",
        "1001": "илјада и еден",
        "1234": "илјада двесте триесет и четири",
        "1000000": "милион",
        "2000000": "два милиони",
        "381000000": "триста осумдесет и еден милион",
        "123456789": (
            "сто дваесет и три милиони четиристотини педесет и шест илјади "
            "седумстотини осумдесет и девет"
        ),
        "1000000000": "милијарда",
        "999999999999": (
            "деветстотини деведесет и девет милијарди деветстотини "
            "деведесет и девет милиони деветстотини деведесет и девет илјади "
            "деветстотини деведесет и девет"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1.5 -2 2024-01-02") == "1.5 минус два 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"

    assert MacedonianTextNormalizer()("Имам 21 книги.") == "имам дваесет и еден книги"
    assert MacedonianTextNormalizer()("Имам 2023 книги.") == (
        "имам две илјади дваесет и три книги"
    )


def test_macedonian_digits_to_words_decimals_signs_and_percentages():
    from hyperion.text_norm.macedonian_number_normalizer import (
        MacedonianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.macedonian_text_normalizer import MacedonianTextNormalizer

    normalize = MacedonianDigitsToWordsNumberNormalizer()
    assert normalize("3,14") == "три запирка еден четири"
    assert normalize("0,05") == "нула запирка нула пет"
    assert normalize("-2,5 и −12") == "минус два запирка пет и минус дванаесет"
    assert normalize("1%, 5%, 21%") == (
        "еден процент, пет проценти, дваесет и еден процент"
    )
    assert normalize("2023-01-02 и 1,234") == (
        "2023-01-02 и еден запирка два три четири"
    )
    assert MacedonianTextNormalizer()("Промена од -2,5%.") == (
        "промена од минус два запирка пет проценти"
    )


def test_macedonian_digits_to_words_scientific_notation():
    from hyperion.text_norm.macedonian_number_normalizer import (
        MacedonianDigitsToWordsNumberNormalizer,
    )

    normalize = MacedonianDigitsToWordsNumberNormalizer()
    assert normalize("1,23e4") == ("еден запирка два три пати десет на четврти степен")
    assert normalize("1.2E-3") == ("еден запирка два пати десет на минус трет степен")
    assert normalize("−2,5×10^+2") == (
        "минус два запирка пет пати десет на плус втор степен"
    )
    assert normalize("1.234e3; 01e3; 2e21; 2e9999999999999; MKD 1e3") == (
        "1.234e3; 01e3; 2e21; 2e9999999999999; MKD 1e3"
    )


def test_macedonian_explicit_mkd_amounts():
    from hyperion.text_norm.macedonian_number_normalizer import (
        MacedonianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.macedonian_text_normalizer import MacedonianTextNormalizer

    normalize = MacedonianDigitsToWordsNumberNormalizer()
    assert normalize("1 MKD, 2 ден, 5,50 MKD") == (
        "еден денар, два денари, пет денари и педесет дени"
    )
    assert normalize("+2 MKD и MKD +1,50") == (
        "плус два денари и плус еден денар и педесет дени"
    )
    assert normalize("ден. 0,01 и -1 MKD") == (
        "нула денари и еден ден и минус еден денар"
    )
    assert normalize("1,234 MKD, 1,234.56 MKD, +2 MKD") == (
        "1,234 MKD, 1,234.56 MKD, плус два денари"
    )
    assert MacedonianTextNormalizer()("Износ: -5,50 MKD.") == (
        "износ минус пет денари и педесет дени"
    )


def test_urdu_cardinals_use_sourced_irregular_forms_and_indian_scales():
    from hyperion.text_norm.urdu_number_normalizer import (
        UrduDigitsToWordsNumberNormalizer,
    )

    normalize = UrduDigitsToWordsNumberNormalizer()
    examples = {
        "0": "صفر",
        "1": "ایک",
        "6": "چھہ",
        "10": "دس",
        "11": "گیارہ",
        "19": "انیس",
        "20": "بیس",
        "21": "اکیس",
        "38": "اڑتیس",
        "40": "چالیس",
        "50": "پچاس",
        "90": "نوے",
        "99": "ننانوے",
        "100": "ایک سو",
        "101": "ایک سو ایک",
        "200": "دو سو",
        "999": "نو سو ننانوے",
        "1000": "ایک ہزار",
        "722530": "سات لاکھ بائس ہزار پانچ سو تیس",
        "1000000": "دس لاکھ",
        "10000000": "ایک کروڑ",
        "1000000000": "ایک ارب",
        "100000000000": "ایک کھرب",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("۱۲۳") == normalize("123")
    assert normalize("١٢٣") == normalize("123")
    assert normalize("1.5 -2 2024-01-02") == ("ایک اعشاریہ پانچ منفی دو 2024-01-02")
    assert normalize("1" + "0" * 12) == "1" + "0" * 12
    assert normalize("گھر12") == "گھر12"
    assert normalize("12گھر") == "12گھر"
    assert normalize("12 افراد") == "بارہ افراد"


def test_urdu_text_normalizer_expands_cardinals_and_preserves_other_forms():
    normalize = UrduTextNormalizer()

    assert normalize("میرے پاس 21 کتابیں ہیں") == "میرے پاس اکیس کتابیں ہیں"
    assert normalize("میرے پاس بائیس کتابیں ہیں") == "میرے پاس بائس کتابیں ہیں"
    assert normalize("میرے پاس تئیس کتابیں ہیں") == "میرے پاس تیئیس کتابیں ہیں"
    assert normalize("چوھتر") == "چوہتر"
    assert normalize("ایک سو چوھتر") == "ایک سو چوہتر"
    assert normalize("تاریخ 2024-01-02، وزن 1.5") == (
        "تاریخ 2024-01-02 وزن ایک اعشاریہ پانچ"
    )


def test_urdu_digits_to_words_supports_sourced_decimals_signs_percent_and_pkr():
    from hyperion.text_norm.urdu_number_normalizer import (
        UrduDigitsToWordsNumberNormalizer,
    )

    normalize = UrduDigitsToWordsNumberNormalizer()
    # The Urdu TTS study gives 13.11; UrduPod101 gives 1.03 and a 50-percent
    # example. Their currency lesson 11 includes both rupee-and-paisa phrases.
    examples = {
        "1.03": "ایک اعشاریہ صفر تین",
        "13.11": "تیرہ اعشاریہ ایک ایک",
        "12.123": "بارہ اعشاریہ ایک دو تین",
        "1,00,000": "ایک لاکھ",
        "1٬00٬000٫5": "ایک لاکھ اعشاریہ پانچ",
        "0.05": "صفر اعشاریہ صفر پانچ",
        "2.03": "دو اعشاریہ صفر تین",
        "2٫50": "دو اعشاریہ پانچ صفر",
        "1,234.567": "ایک ہزار دو سو چونتیس اعشاریہ پانچ چھہ سات",
        "-2.5": "منفی دو اعشاریہ پانچ",
        "−12": "منفی بارہ",
        "50%": "پچاس فیصد",
        "1.5e-3": "ایک اعشاریہ پانچ ضرب دس کی قوت منفی تین",
        "1٫275×10^-5": "ایک اعشاریہ دو سات پانچ ضرب دس کی قوت منفی پانچ",
        "−5.97×10^+24": "منفی پانچ اعشاریہ نو سات ضرب دس کی قوت مثبت چوبیس",
        "۵٫۹۷e۲۴": "پانچ اعشاریہ نو سات ضرب دس کی قوت چوبیس",
        "1.20E+2": "ایک اعشاریہ دو صفر ضرب دس کی قوت مثبت دو",
        "PKR 1": "ایک پاکستانی روپیہ",
        "+PKR 1": "مثبت ایک پاکستانی روپیہ",
        "PKR 10": "دس پاکستانی روپے",
        "₹1,000": "ایک ہزار بھارتی روپے",
        "INR 26.70": "چھبیس بھارتی روپے اور ستر پیسے",
        "INR +1.05": "مثبت ایک بھارتی روپیہ اور پانچ پیسے",
        "55.10 PKR": "پچپن پاکستانی روپے اور دس پیسے",
        "PKR 26.70": "چھبیس پاکستانی روپے اور ستر پیسے",
        "PKR 0.50": "صفر پاکستانی روپے اور پچاس پیسے",
        "+BDT 1.50": "+BDT 1.50",  # Positive BDT signs are not validated.
        "₹0.01": "صفر بھارتی روپے اور ایک پیسہ",
        "-PKR 2": "منفی دو پاکستانی روپے",
        "1,00,000 PKR": "ایک لاکھ پاکستانی روپے",
        "1 روپیہ": "ایک روپیہ",
        "2 روپے": "دو روپے",
        "AED 1": "ایک متحدہ عرب اماراتی درہم",
        "+AED 1": "مثبت ایک متحدہ عرب اماراتی درہم",
        "AED 2.50": "دو متحدہ عرب اماراتی درہم اور پچاس فلس",
        "AED 0.50": "صفر متحدہ عرب اماراتی درہم اور پچاس فلس",
        "0.01 AED": "صفر متحدہ عرب اماراتی درہم اور ایک فلس",
        "-AED 12.05": "منفی بارہ متحدہ عرب اماراتی درہم اور پانچ فلس",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "2024-01-02",
        "PKR 1.234",
        "PKR 1,23",
        "+PKR +1",
        "USD 1.234",
        "₨5",
        "Rs 5",
        "5 Rs.",
        "1,23.4",
        "01.5",
        "10e3",
        "0e3",
        "1e3.4",
        "PKR 1e3",
        "AED 1.234",
        "AED 01",
        "د.إ 5",
        "AED 1e3",
        "1e3%",
        "1e9999999999999",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert UrduTextNormalizer()("رقم PKR 26.70 ہے") == (
        "رقم چھبیس پاکستانی روپے اور ستر پیسے ہے"
    )
    assert UrduTextNormalizer()("رقم +PKR 1 ہے") == ("رقم مثبت ایک پاکستانی روپیہ ہے")
    assert UrduTextNormalizer()("رقم AED 2.50 ہے") == (
        "رقم دو متحدہ عرب اماراتی درہم اور پچاس فلس ہے"
    )
    assert UrduTextNormalizer()("د.إ 5") == "د.إ 5"
    assert UrduTextNormalizer()("1.5e-3 اور −2×10^+4") == (
        "ایک اعشاریہ پانچ ضرب دس کی قوت منفی تین اور " "منفی دو ضرب دس کی قوت مثبت چار"
    )


def test_telugu_cardinals_match_sourced_forms_and_scales():
    from hyperion.text_norm.telugu_number_normalizer import (
        TeluguDigitsToWordsNumberNormalizer,
    )

    normalize = TeluguDigitsToWordsNumberNormalizer()
    examples = {
        "0": "సున్నా",
        "1": "ఒకటి",
        "9": "తొమ్మిది",
        "10": "పది",
        "11": "పదకొండు",
        "15": "పదిహేను",
        "19": "పందొమ్మిది",
        "20": "ఇరవై",
        "21": "ఇరవై ఒకటి",
        "30": "ముప్పై",
        "40": "నలభై",
        "50": "యాభై",
        "60": "అరవై",
        "70": "డెబ్బై",
        "80": "ఎనభై",
        "90": "తొంభై",
        "100": "వంద",
        "101": "నూట ఒకటి",
        "200": "రెండు వందలు",
        "1000": "వెయ్యి",
        "2013": "రెండు వేల పదమూడు",
        "10000": "పది వేలు",
        "100000": "ఒక లక్ష",
        "1000000": "పది లక్షలు",
        "10000000": "ఒక కోటి",
    }
    _assert_sourced_number_examples(normalize, examples)

    # Telugu uses recursive lakh/crore composition through the renderer's
    # 99,999-crore limit; the paired word-to-digits parser has a lower bound.
    assert normalize("1000000000") == "వంద కోట్లు"
    assert normalize("10000000000") == "వెయ్యి కోట్లు"
    assert normalize("999999999999") == (
        "తొంభై తొమ్మిది వేల తొమ్మిది వందల తొంభై తొమ్మిది కోట్లు "
        "తొంభై తొమ్మిది లక్షల తొంభై తొమ్మిది వేల తొమ్మిది వందల తొంభై తొమ్మిది"
    )
    assert normalize("1000000000000") == "1000000000000"

    assert normalize("౧౨౩") == normalize("123")
    assert normalize("౩.౧౪") == "మూడు దశాంశ బిందువు ఒకటి నాలుగు"
    assert normalize("1.5 -2 2024-01-02") == (
        "ఒకటి దశాంశ బిందువు ఐదు ఋణాత్మక రెండు 2024-01-02"
    )
    assert normalize("-0.05 and 12.030%") == (
        "ఋణాత్మక సున్నా దశాంశ బిందువు సున్నా ఐదు and "
        "పన్నెండు దశాంశ బిందువు సున్నా మూడు సున్నా శాతం"
    )
    assert normalize("₹1,23,456.05; INR 0.50; ₹1.00; ₹0.01; ₹-2.50") == (
        "ఒక లక్షా ఇరవై మూడు వేల నాలుగు వందల యాభై ఆరు రూపాయలు "
        "ఐదు పైసలు; యాభై పైసలు; ఒక రూపాయి; ఒక పైసా; "
        "ఋణాత్మక రెండు రూపాయలు యాభై పైసలు"
    )
    assert normalize("1,234.567 INR and 1e3") == (
        "1,234.567 INR and ఒకటి గుణించి పది ఘాతాంకం మూడు"
    )
    assert normalize("1" + "0" * 12) == "1" + "0" * 12
    assert normalize("ఇల్లు12") == "ఇల్లు12"
    assert normalize("12ఇల్లు") == "12ఇల్లు"
    assert normalize("12 పుస్తకాలు") == "పన్నెండు పుస్తకాలు"


def test_telugu_text_normalizer_expands_numbers_and_preserves_formats():
    from hyperion.text_norm.telugu_text_normalizer import TeluguTextNormalizer

    normalize = TeluguTextNormalizer()
    assert normalize("నా దగ్గర 21 పుస్తకాలు ఉన్నాయి") == (
        "నా దగ్గర ఇరవై ఒకటి పుస్తకాలు ఉన్నాయి"
    )
    assert normalize("తేదీ 2024-01-02, ధర 1.5") == (
        "తేదీ 2024-01-02 ధర ఒకటి దశాంశ బిందువు ఐదు"
    )
    assert normalize("ధర ₹12.05; మార్పు 25%.") == (
        "ధర పన్నెండు రూపాయలు ఐదు పైసలు మార్పు ఇరవై ఐదు శాతం"
    )
    assert normalize("మొత్తం 1000000000 రూపాయలు") == "మొత్తం వంద కోట్లు రూపాయలు"
    assert normalize("మొత్తం 1000000000 రూపాయలు") == "మొత్తం వంద కోట్లు రూపాయలు"


def test_telugu_scientific_notation_preserves_exponents():
    from hyperion.text_norm.telugu_number_normalizer import (
        TeluguDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.telugu_text_normalizer import TeluguTextNormalizer

    normalize = TeluguDigitsToWordsNumberNormalizer()
    examples = {
        "2,1 × 10^8": "రెండు దశాంశ బిందువు ఒకటి గుణించి పది ఘాతాంకం ఎనిమిది",
        "4,5x10^-3": ("నాలుగు దశాంశ బిందువు ఐదు గుణించి పది ఘాతాంకం ఋణాత్మక మూడు"),
        "1.25e+3": ("ఒకటి దశాంశ బిందువు రెండు ఐదు గుణించి పది ఘాతాంకం ధనాత్మక మూడు"),
        "7×10⁻²": "ఏడు గుణించి పది ఘాతాంకం ఋణాత్మక రెండు",
        "1e3%": "ఒకటి గుణించి పది ఘాతాంకం మూడు శాతం",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for source in ("1e", "1e3.4", "1e9999999999999", "2024-01-02", "₹1e3"):
        assert normalize(source) == source, source

    text_normalize = TeluguTextNormalizer()
    assert text_normalize("సుమారు 2,1 × 10^8") == (
        "సుమారు రెండు దశాంశ బిందువు ఒకటి గుణించి పది ఘాతాంకం ఎనిమిది"
    )


def test_malayalam_cardinals_match_sourced_forms_and_scales():
    from hyperion.text_norm.malayalam_number_normalizer import (
        MalayalamDigitsToWordsNumberNormalizer,
        MalayalamWordToDigitsNumberNormalizer,
    )

    normalize = MalayalamDigitsToWordsNumberNormalizer()
    examples = {
        "0": "പൂജ്യം",
        "1": "ഒന്ന്",
        "2": "രണ്ട്",
        "9": "ഒമ്പത്",
        "10": "പത്ത്",
        "11": "പതിനൊന്ന്",
        "12": "പന്ത്രണ്ട്",
        "19": "പത്തൊമ്പത്",
        "20": "ഇരുപത്",
        "21": "ഇരുപത്തിയൊന്ന്",
        "30": "മുപ്പത്",
        "40": "നാല്പത്",
        "50": "അൻപത്",
        "60": "അറുപത്",
        "70": "എഴുപത്",
        "80": "എൺപത്",
        "90": "തൊണ്ണൂറ്",
        "100": "നൂറ്",
        "101": "നൂറ്റി ഒന്ന്",
        "200": "ഇരുന്നൂറ്",
        "999": "തൊള്ളായിരത്തി തൊണ്ണൂറ്റിയൊൻപത്",
        "1000": "ആയിരം",
        "3000": "മുവ്വായിരം",
        "8000": "എണ്ണായിരം",
        "2013": "രണ്ടായിരത്തി പതിമൂന്ന്",
        "10000": "പതിനായിരം",
        "100000": "ഒരു ലക്ഷം",
        "1000000": "പത്തുലക്ഷം",
        "10000000": "ഒരു കോടി",
    }
    _assert_sourced_number_examples(normalize, examples)

    # The documented Malayalam lakh/crore rules are recursive. Reverse output
    # follows those rules through the English normalizer's 99,999-crore bound;
    # the paired word-to-digits parser intentionally retains its older limit.
    assert normalize("1000000000") == "നൂറ് കോടി"
    assert normalize("999999999999") == (
        "തൊണ്ണൂറ്റിയൊൻപതായിരത്തി തൊള്ളായിരത്തി തൊണ്ണൂറ്റിയൊൻപത് കോടി "
        "തൊണ്ണൂറ്റിയൊൻപത് ലക്ഷത്തി തൊണ്ണൂറ്റിയൊൻപതായിരത്തി "
        "തൊള്ളായിരത്തി തൊണ്ണൂറ്റിയൊൻപത്"
    )
    assert normalize("1000000000000") == "1000000000000"

    assert normalize("൩.൧൪") == "മൂന്ന് ദശാംശം ഒന്ന് നാല്"
    assert normalize("-0.05 and 12.030%") == (
        "മൈനസ് പൂജ്യം ദശാംശം പൂജ്യം അഞ്ച് and "
        "പന്ത്രണ്ട് ദശാംശം പൂജ്യം മൂന്ന് പൂജ്യം ശതമാനം"
    )
    assert normalize("₹1,23,456.05; INR 0.50; ₹1.00; ₹0.01; ₹-2.50") == (
        "ഒരു ലക്ഷത്തി ഇരുപത്തി മൂന്ന് ആയിരത്തി നാനൂറ്റി അമ്പത്തിയാറ് രൂപ "
        "അഞ്ച് പൈസ; അൻപത് പൈസ; ഒരു രൂപ; ഒരു പൈസ; "
        "മൈനസ് രണ്ട് രൂപ അൻപത് പൈസ"
    )
    assert normalize("+₹1.50; INR +1.05") == (
        "പ്ലസ് ഒരു രൂപ അൻപത് പൈസ; പ്ലസ് ഒരു രൂപ അഞ്ച് പൈസ"
    )
    assert normalize("+INR +5") == "+INR +5"
    scientific_examples = {
        "1.49 × 10^8": ("ഒന്ന് ദശാംശം നാല് ഒമ്പത് ഗുണനം പത്തിന്റെ ഘാതം എട്ട്"),
        "9.46e17": "ഒമ്പത് ദശാംശം നാല് ആറ് ഗുണനം പത്തിന്റെ ഘാതം പതിനേഴു",
        "−6.0×10^-3": ("മൈനസ് ആറ് ദശാംശം പൂജ്യം ഗുണനം പത്തിന്റെ ഘാതം മൈനസ് മൂന്ന്"),
        "1.0E+2": ("ഒന്ന് ദശാംശം പൂജ്യം ഗുണനം പത്തിന്റെ ഘാതം പ്ലസ് രണ്ട്"),
    }
    for source, expected in scientific_examples.items():
        assert normalize(source) == expected, source
    currency_scientific_examples = {
        "INR 1e3": "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് രൂപ",
        "1e3 INR": "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് രൂപ",
        "+INR 1e3": "പ്ലസ് ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് രൂപ",
        "₹1.5×10^-2": ("ഒന്ന് ദശാംശം അഞ്ച് ഗുണനം പത്തിന്റെ ഘാതം മൈനസ് രണ്ട് രൂപ"),
        "−AED 2.5E-2": (
            "മൈനസ് രണ്ട് ദശാംശം അഞ്ച് ഗുണനം പത്തിന്റെ ഘാതം മൈനസ് രണ്ട് "
            "യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം"
        ),
    }
    for source, expected in currency_scientific_examples.items():
        assert normalize(source) == expected, source
    for unsupported in (
        "01e3",
        "1e",
        "1e1000000000000",
        "₹01e3",
        "AED 1e3%",
    ):
        assert normalize(unsupported) == unsupported
    assert normalize("1,234.567 INR and 1e3") == (
        "1,234.567 INR and ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന്"
    )

    from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer

    assert (
        MalayalamTextNormalizer()("1.49 × 10^8") == scientific_examples["1.49 × 10^8"]
    )
    assert MalayalamTextNormalizer()("AED 1e3") == (
        "ഒന്ന് ഗുണനം പത്തിന്റെ ഘാതം മൂന്ന് യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം"
    )

    assert normalize("വീട്12") == "വീട്12"
    assert normalize("12വീട്") == "12വീട്"
    assert normalize("12 പുസ്തകങ്ങൾ") == "പന്ത്രണ്ട് പുസ്തകങ്ങൾ"

    forward = MalayalamWordToDigitsNumberNormalizer()
    forward_examples = {
        "പൂജ്യം": "0",
        "രണ്ട്": "2",
        "മൂന്ന്": "3",
        "നാല്": "4",
        "അഞ്ച്": "5",
        "ആറ്": "6",
        "ഏഴ്": "7",
        "എട്ട്": "8",
        "പത്ത്": "10",
        "പതിനൊന്ന്": "11",
        "പന്ത്രണ്ട്": "12",
        "പതിമൂന്ന്": "13",
        "പതിനാല്": "14",
        "പതിനഞ്ച്": "15",
        "പതിനാറ്": "16",
        "പതിനേഴ്": "17",
        "പതിനെട്ട്": "18",
        "പത്തൊൻപത്": "19",
        "ഇരുപത്": "20",
        "ഇരുപത്തിയൊന്ന്": "21",
        "ഇരുപത്തൊന്ന്": "21",
        "ഇരുപത്തിരണ്ട്": "22",
        "ഇരുപത്തിമൂന്ന്": "23",
        "ഇരുപത്തിനാല്": "24",
        "ഇരുപത്തിഅഞ്ചു": "25",
        "ഇരുപത്തിആറ്": "26",
        "ഇരുപത്തിഏഴ്": "27",
        "ഇരുപത്തിഎട്ടു": "28",
        "ഇരുപത്തിഒന്‍പത്": "29",
        "മുപ്പത്": "30",
        "മുപ്പത്തിഒന്ന്": "31",
        "മുപ്പത്തിരണ്ട്": "32",
        "മുപ്പത്തിമൂന്ന്": "33",
        "മുപ്പത്തിനാല്": "34",
        "മുപ്പത്തിഅഞ്ചു": "35",
        "മുപ്പത്തിആറ്": "36",
        "മുപ്പത്തിഏഴ്": "37",
        "മുപ്പത്തിഎട്ട്": "38",
        "മുപ്പത്തിഒന്‍പതു": "39",
        "നൂറ്റെട്ട്": "108",
        "അറുനൂറ്റിയിരുപത്തിമൂന്ന്": "623",
        "അറുനൂറ്റിരുപത്തിമൂന്ന്": "623",
        "എണ്ണൂറ്റിപ്പതിനേഴ്": "817",
        "തൊള്ളായിരത്തിത്തൊണ്ണൂറ്റിയൊമ്പത്": "999",
        "തൊള്ളായിരത്തിത്തൊണ്ണൂറ്റൊമ്പത്": "999",
        "രണ്ടായിരം": "2000",
        "മുവ്വായിരം": "3000",
        "അയ്യായിരം": "5000",
        "പതിനായിരം": "10000",
        "ഇരുപതിനായിരം": "20000",
        "എഴുപത്തിമുവ്വായിരം": "73000",
        "ഒരു ലക്ഷം": "100000",
        "പത്തുലക്ഷം": "1000000",
        "പത്തുലക്ഷത്തി ഒന്ന്": "1000001",
        "ഒരു കോടി": "10000000",
        "പന്ത്രണ്ട് ലക്ഷം": "1200000",
        "രണ്ടായിരത്തി പതിമൂന്ന്": "2013",
        "ഒരായിരത്തിയെട്ട്": "1008",
        "രണ്ടായിരത്തിപ്പതിനേഴ്": "2017",
        "ഒരായിരത്തിയൊരുന്നൂറ്റിയിരുപത്തിരണ്ട്": "1122",
        "പതിനാറായിരത്തൊരുനൂറ്റെട്ട്": "16108",
        "പന്ത്രണ്ടുലക്ഷത്തിത്തൊണ്ണൂറ്": "1200090",
        "ജനാഃ ഇരുപത്തിയൊന്ന് പുസ്തകങ്ങൾ": "ജനാഃ 21 പുസ്തകങ്ങൾ",
    }
    for source, expected in forward_examples.items():
        assert forward(source) == expected, source
    assert forward("ഒന്ന്") == "ഒന്ന്"
    assert forward("ഒന്ന്, രണ്ട്") == "ഒന്ന്, 2"
    assert forward("നൂറ്റെട്ടാം തീയതി 1.5") == "നൂറ്റെട്ടാം തീയതി 1.5"
    assert forward("ആയിരം ആയിരം") == "ആയിരം ആയിരം"
    maximum_words = normalize("999999999")
    assert forward(maximum_words) == "999999999"
    assert forward("നൂറ് കോടി") == "നൂറ് കോടി"

    assert normalize("൧൨൩") == normalize("123")
    assert normalize("1.5 -2 2024-01-02") == (
        "ഒന്ന് ദശാംശം അഞ്ച് മൈനസ് രണ്ട് 2024-01-02"
    )
    assert normalize("1" + "0" * 12) == "1" + "0" * 12


def test_malayalam_text_normalizer_expands_numbers_and_preserves_formats():
    from hyperion.text_norm.malayalam_text_normalizer import MalayalamTextNormalizer

    normalize = MalayalamTextNormalizer()

    assert normalize("എനിക്ക് 21 പുസ്തകങ്ങൾ ഉണ്ട്") == (
        "എനിക്ക് ഇരുപത്തിയൊന്ന് പുസ്തകങ്ങൾ ഉണ്ട്"
    )
    # Currency words in text are not reinterpreted as numeric tokens.
    assert normalize("ഒൻപത് പുസ്തകങ്ങൾ, അമ്പത് രൂപ") == ("ഒമ്പത് പുസ്തകങ്ങൾ അമ്പത് രൂപ")
    assert normalize("എമ്പത് പുസ്തകങ്ങൾ") == "എൺപത് പുസ്തകങ്ങൾ"
    assert normalize("മൂവായിരം പേർ") == "മുവ്വായിരം പേർ"
    assert normalize("പത്തായിരം പേർ") == "പതിനായിരം പേർ"
    assert normalize("ഒന്ന്") == "ഒന്ന്"
    assert normalize("തീയതി 2024-01-02, വില 1.5") == (
        "തീയതി 2024-01-02 വില ഒന്ന് ദശാംശം അഞ്ച്"
    )
    assert normalize("വില ₹1.05; മാറ്റം 25%.") == (
        "വില ഒരു രൂപ അഞ്ച് പൈസ മാറ്റം ഇരുപത്തിയഞ്ച് ശതമാനം"
    )
    assert normalize("മൊത്തം 1000000000 രൂപ") == "മൊത്തം നൂറ് കോടി രൂപ"


def test_tamil_cardinals_use_modern_lakh_crore_scales_and_traditional_aliases():
    from hyperion.text_norm.tamil_number_normalizer import (
        TamilDigitsToWordsNumberNormalizer,
    )

    normalize = TamilDigitsToWordsNumberNormalizer()
    examples = {
        "0": "பூஜ்ஜியம்",
        "1": "ஒன்று",
        "9": "ஒன்பது",
        "10": "பத்து",
        "11": "பதினொன்று",
        "19": "பத்தொன்பது",
        "20": "இருபது",
        "21": "இருபத்து ஒன்று",
        "38": "முப்பத்து எட்டு",
        "40": "நாற்பது",
        "90": "தொண்ணூறு",
        "99": "தொண்ணூற்று ஒன்பது",
        "100": "நூறு",
        "101": "நூற்று ஒன்று",
        "200": "இருநூறு",
        "999": "தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது",
        "1000": "ஆயிரம்",
        "1001": "ஆயிரத்து ஒன்று",
        "2500": "இரண்டு ஆயிரத்து ஐநூறு",
        "100000": "ஒரு இலட்சம்",
        "1000000": "பத்து இலட்சம்",
        "10000000": "ஒரு கோடி",
        "100000000": "பத்து கோடி",
        "999999999": (
            "தொண்ணூற்று ஒன்பது கோடியே தொண்ணூற்று ஒன்பது லட்சத்து "
            "தொண்ணூற்று ஒன்பது ஆயிரத்து தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)

    # Recursive crore formation is documented in the Tamil numeral grammar.
    # The paired word-to-digits parser has a narrower scale-coefficient grammar.
    assert normalize("1000000000") == "நூறு கோடி"
    assert normalize("10000000000") == "ஆயிரம் கோடி"
    assert normalize("999999999999") == (
        "தொண்ணூற்று ஒன்பது ஆயிரத்து தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது "
        "கோடியே தொண்ணூற்று ஒன்பது லட்சத்து தொண்ணூற்று ஒன்பது ஆயிரத்து "
        "தொள்ளாயிரத்து தொண்ணூற்று ஒன்பது"
    )

    assert normalize("௨௧") == normalize("21")
    assert normalize("நூறாயிரம்") == normalize("100000")
    assert normalize("இரு நூறாயிரம்") == normalize("200000")
    assert normalize("முந்நூறாயிரம்") == normalize("300000")
    assert normalize("மெய்யிரம்") == normalize("1000000")
    assert normalize("நூறு நூறாயிரம்") == "நூறு நூறாயிரம்"
    assert normalize("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"
    assert normalize("-2.05") == "எதிர்ம இரண்டு புள்ளி பூஜ்ஜியம் ஐந்து"
    assert normalize("+2.05") == "நேர்ம இரண்டு புள்ளி பூஜ்ஜியம் ஐந்து"
    assert normalize("25%") == "இருபத்து ஐந்து விழுக்காடு"
    assert normalize("௧.௦௫") == "ஒன்று புள்ளி பூஜ்ஜியம் ஐந்து"
    assert normalize("₹1.50") == "ஒன்று ரூபாய் மற்றும் ஐம்பது பைசா"
    assert normalize("INR 1,23,456.50") == (
        "ஒரு லட்சத்து இருபத்து மூன்று ஆயிரத்து நானூற்று "
        "ஐம்பத்து ஆறு ரூபாய் மற்றும் ஐம்பது பைசா"
    )
    assert normalize("₹0.50") == "ஐம்பது பைசா"
    assert normalize("LKR 1.50") == "ஒன்று ரூபா மற்றும் ஐம்பது சதம்"
    assert normalize("0.50 LKR") == "ஐம்பது சதம்"
    assert normalize("SGD 1") == "ஒன்று சிங்கப்பூர் டாலர்"
    assert normalize("SGD 1.50") == "ஒன்று சிங்கப்பூர் டாலர் மற்றும் ஐம்பது காசு"
    assert normalize("SGD 0.50") == (
        "பூஜ்ஜியம் சிங்கப்பூர் டாலர்கள் மற்றும் ஐம்பது காசு"
    )
    assert normalize("MYR 2.05") == "இரண்டு மலேசிய ரிங்கிட் மற்றும் ஐந்து சென்"
    assert normalize("−MYR 3.50") == (
        "எதிர்ம மூன்று மலேசிய ரிங்கிட் மற்றும் ஐம்பது சென்"
    )
    assert normalize("MYR 1.234") == "MYR 1.234"
    assert normalize("S$ 1.50") == "ஒன்று சிங்கப்பூர் டாலர் மற்றும் ஐம்பது காசு"
    assert normalize("RM 2.05") == "இரண்டு மலேசிய ரிங்கிட் மற்றும் ஐந்து சென்"
    assert normalize("1.50 S$") == "ஒன்று சிங்கப்பூர் டாலர் மற்றும் ஐம்பது காசு"
    assert normalize("2.05 RM") == "இரண்டு மலேசிய ரிங்கிட் மற்றும் ஐந்து சென்"
    assert normalize("₹1.234") == "₹1.234"
    assert normalize("₹1,23,4567.50") == "₹1,23,4567.50"
    assert normalize("1e3") == "ஒன்று பெருக்கல் பத்தின் அடுக்கு மூன்று"
    assert normalize("1000000000000") == "1000000000000"
    assert normalize("வீடு12") == "வீடு12"
    assert normalize("12வீடு") == "12வீடு"
    assert normalize("12 புத்தகம்") == "பன்னிரண்டு புத்தகம்"


def test_tamil_scientific_notation_preserves_signed_exponents():
    """Use the Tamil mathematics textbook's ``அடுக்கு`` power terminology."""
    from hyperion.text_norm.tamil_number_normalizer import (
        TamilDigitsToWordsNumberNormalizer,
    )

    normalize = TamilDigitsToWordsNumberNormalizer()
    cases = {
        "9.768854 × 10^6": (
            "ஒன்பது புள்ளி ஏழு ஆறு எட்டு எட்டு ஐந்து நான்கு "
            "பெருக்கல் பத்தின் அடுக்கு ஆறு"
        ),
        "4.567891e-2": (
            "நான்கு புள்ளி ஐந்து ஆறு ஏழு எட்டு ஒன்பது ஒன்று "
            "பெருக்கல் பத்தின் அடுக்கு எதிர்ம இரண்டு"
        ),
        "−2.5e+3": (
            "எதிர்ம இரண்டு புள்ளி ஐந்து பெருக்கல் பத்தின் அடுக்கு " "நேர்ம மூன்று"
        ),
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "1.2 × 12^3",
        "1.2e3%",
        "1.2e1000000000000",
        "2024-01-02",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert normalize("1.2e1000000000") == (
        "ஒன்று புள்ளி இரண்டு பெருக்கல் பத்தின் அடுக்கு நூறு கோடி"
    )

    assert TamilTextNormalizer()("அளவு 4.567891e-2.") == (
        "அளவு நான்கு புள்ளி ஐந்து ஆறு ஏழு எட்டு ஒன்பது ஒன்று "
        "பெருக்கல் பத்தின் அடுக்கு எதிர்ம இரண்டு"
    )


def test_tamil_currency_forms_cover_supported_local_and_regional_units():
    """Check Tamil currency names and minor units against locale/legal sources.

    CLDR 49's Tamil currency data supplies the localized major-unit names.
    The language-support entry links the central-bank or statutory sources for
    each minor-unit subdivision. These examples verify the renderer's
    deterministic standalone money-reading convention.
    """
    from hyperion.text_norm.tamil_number_normalizer import (
        TamilDigitsToWordsNumberNormalizer,
    )

    normalize = TamilDigitsToWordsNumberNormalizer()
    examples = {
        "INR ௧.௦௫": "ஒன்று ரூபாய் மற்றும் ஐந்து பைசா",
        "MUR 1.50": "ஒன்று மொரீஷியன் ருபீ மற்றும் ஐம்பது சென்ட்",
        "ZAR 2.05": "இரண்டு தென் ஆப்ரிக்க ராண்ட் மற்றும் ஐந்து சென்ட்",
        "CAD 3.10": "மூன்று கனடியன் டாலர்கள் மற்றும் பத்து சென்ட்",
        "AED 1.01": "ஒன்று ஐக்கிய அரபு எமிரேட்ஸ் திர்ஹாம் மற்றும் ஒன்று ஃபில்ஸ்",
        "SAR 2.01": "இரண்டு சவுதி ரியால்கள் மற்றும் ஒன்று ஹலாலா",
        "QAR 1.01": "ஒன்று கத்தாரி ரியால் மற்றும் ஒன்று திர்ஹம்",
        "OMR 1.001": "ஒன்று ஓமானி ரியால் மற்றும் ஒன்று பைசா",
        "KWD 2.001": "இரண்டு குவைத்தி தினார்கள் மற்றும் ஒன்று ஃபில்ஸ்",
        "BHD 2.001": "இரண்டு பஹ்ரைனி தினார்கள் மற்றும் ஒன்று ஃபில்ஸ்",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    # Preserve the supported currency code and the full precision when a
    # currency's minor-unit precision is exceeded.
    for unsupported in ("INR 1.005", "AED 1.001", "OMR 1.0001"):
        assert normalize(unsupported) == unsupported, unsupported


def test_tamil_text_normalizer_expands_cardinals_and_preserves_other_forms():
    normalize = TamilTextNormalizer()

    assert normalize("எனக்கு 21 புத்தகங்கள் உள்ளன") == (
        "எனக்கு இருபத்து ஒன்று புத்தகங்கள் உள்ளன"
    )
    assert normalize("தேதி 2024-01-02, அளவு 1.5") == (
        "தேதி 2024-01-02 அளவு ஒன்று புள்ளி ஐந்து"
    )
    assert normalize("LKR 1.50") == "ஒன்று ரூபா மற்றும் ஐம்பது சதம்"
    assert normalize("+2.05; -2.05; 25%; ₹1.50") == (
        "நேர்ம இரண்டு புள்ளி பூஜ்ஜியம் ஐந்து எதிர்ம இரண்டு புள்ளி பூஜ்ஜியம் ஐந்து "
        "இருபத்து ஐந்து விழுக்காடு ஒன்று ரூபாய் மற்றும் ஐம்பது பைசா"
    )
    assert normalize("ஒரு நூறாயிரம்") == "ஒரு இலட்சம்"
    assert normalize("இரு நூறாயிரம்") == "இரண்டு இலட்சம்"
    assert normalize("முந்நூறாயிரம்") == "மூன்று இலட்சம்"
    assert normalize("மெய்யிரம்") == "பத்து இலட்சம்"
    for incomplete in ("ஆயிரத்து", "ஆயிரத்துத்", "ஒரு இலட்சத்து", "கோடியே"):
        assert normalize(incomplete) == incomplete


def test_assamese_cardinals_use_irregular_forms_and_indian_scales():
    from hyperion.text_norm.assamese_number_normalizer import (
        AssameseDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.assamese_text_normalizer import AssameseTextNormalizer

    normalize = AssameseDigitsToWordsNumberNormalizer()
    examples = {
        "0": "শূন্য",
        "1": "এক",
        "2": "দুই",
        "3": "তিনি",
        "4": "চাৰি",
        "5": "পাঁচ",
        "6": "ছয়",
        "7": "সাত",
        "8": "আঠ",
        "9": "ন",
        "10": "দহ",
        "11": "এঘাৰ",
        "12": "বাৰ",
        "13": "তেৰ",
        "14": "চৈধ্য",
        "15": "পোন্ধৰ",
        "16": "ষোল্ল",
        "17": "সোতৰ",
        "18": "ওঁঠৰ",
        "19": "ঊনৈছ",
        "20": "বিছ",
        "21": "একৈছ",
        "29": "উনত্ৰিছ",
        "30": "ত্ৰিছ",
        "39": "ঊনচল্লিছ",
        "40": "চল্লিছ",
        "49": "ঊনপঞ্চাছ",
        "50": "পঞ্চাছ",
        "59": "উন্নষাঠী",
        "60": "ষাঠি",
        "69": "ঊনসত্তৰ",
        "70": "সত্তৰ",
        "79": "ঊনাশী",
        "80": "আশী",
        "89": "ঊননবৈ",
        "90": "নব্বৈ",
        "99": "নিৰান্নব্বৈ",
        "100": "এশ",
        "101": "এশ এক",
        "200": "দুশ",
        "300": "তিনিশ",
        "400": "চাৰিশ",
        "500": "পাঁচশ",
        "900": "নশ",
        "1000": "এহাজাৰ",
        "1065": "এহাজাৰ পঁষষ্ঠি",
        "10000": "দহ হাজাৰ",
        "100000": "এক লাখ",
        "1000000": "দহ লাখ",
        "10000000": "এক কোটি",
        "999999999": (
            "নিৰান্নব্বৈ কোটি নিৰান্নব্বৈ লাখ নিৰান্নব্বৈ হাজাৰ " "নশ নিৰান্নব্বৈ"
        ),
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words, numeral
    # CLDR's Assamese compact-number data attests the hundred-crore scale,
    # while the renderer composes the sourced crore groups through the target
    # ceiling. The word-to-digits parser deliberately retains its older bound.
    assert normalize("1000000000") == "এশ কোটি"
    assert normalize("10000000000") == "এহাজাৰ কোটি"
    assert normalize("999999999999") == (
        "নিৰান্নব্বৈ হাজাৰ নশ নিৰান্নব্বৈ কোটি নিৰান্নব্বৈ লাখ "
        "নিৰান্নব্বৈ হাজাৰ নশ নিৰান্নব্বৈ"
    )
    assert normalize("1000000000000") == "1000000000000"
    assert normalize("3.14 0.05 -2 50%") == (
        "তিনি দশমিক এক চাৰি শূন্য দশমিক শূন্য পাঁচ ঋণাত্মক দুই পঞ্চাছ শতাংশ"
    )
    assert normalize("+5; +3.14; +50%") == (
        "ধনাত্মক পাঁচ; ধনাত্মক তিনি দশমিক এক চাৰি; ধনাত্মক পঞ্চাছ শতাংশ"
    )
    assert normalize("+৫") == "ধনাত্মক পাঁচ"
    assert normalize("₹5.75 INR 1,23,456.50") == (
        "পাঁচ ভাৰতীয় ৰুপী পঁসত্তৰ পইচা এক লাখ তেইছ হাজাৰ চাৰিশ ছাপন্ন ভাৰতীয় ৰুপী পঞ্চাছ পইচা"
    )
    assert normalize("INR 1,234.50") == "এহাজাৰ দুশ চৌত্ৰিছ ভাৰতীয় ৰুপী পঞ্চাছ পইচা"
    assert normalize("BDT 1.50 ৳2") == (
        "এক বাংলাদেশী টকা পঞ্চাছ পইচা দুই বাংলাদেশী টকা"
    )
    assert normalize("BDT 0.05") == "শূন্য বাংলাদেশী টকা পাঁচ পইচা"
    assert normalize("−৳0.50") == "ঋণাত্মক শূন্য বাংলাদেশী টকা পঞ্চাছ পইচা"
    assert normalize("$5.75 BDT 1.234") == "$5.75 BDT 1.234"
    assert normalize("+₹5.75 +5 ₹1.234 2024-01-02") == (
        "ধনাত্মক পাঁচ ভাৰতীয় ৰুপী পঁসত্তৰ পইচা ধনাত্মক পাঁচ ₹1.234 2024-01-02"
    )
    assert normalize("2 + 3; 2+3; 2 × 3") == "2 + 3; 2+3; 2 × 3"
    assert normalize("1.5 -2 2024-01-02") == ("এক দশমিক পাঁচ ঋণাত্মক দুই 2024-01-02")
    assert normalize("2.5e3") == "দুই দশমিক পাঁচ পূৰণ দহৰ ঘাতাংক তিনি"
    assert normalize("6.02×10^−4") == (
        "ছয় দশমিক শূন্য দুই পূৰণ দহৰ ঘাতাংক ঋণাত্মক চাৰি"
    )
    assert normalize("−1.2 x 10**+2") == (
        "ঋণাত্মক এক দশমিক দুই পূৰণ দহৰ ঘাতাংক ধনাত্মক দুই"
    )
    assert normalize("1e3%") == "এক পূৰণ দহৰ ঘাতাংক তিনি শতাংশ"
    assert normalize("6.02×10^−4%") == (
        "ছয় দশমিক শূন্য দুই পূৰণ দহৰ ঘাতাংক ঋণাত্মক চাৰি শতাংশ"
    )
    assert normalize("−1.2 x 10**+2%") == (
        "ঋণাত্মক এক দশমিক দুই পূৰণ দহৰ ঘাতাংক ধনাত্মক দুই শতাংশ"
    )
    for unsupported in ("1e3%%", "INR 1e3%", "1e3% INR", "1e1000000000000%"):
        assert normalize(unsupported) == unsupported
    assert normalize("1e1000000000") == ("এক পূৰণ দহৰ ঘাতাংক এশ কোটি")
    assert normalize("1e1000000000000") == "1e1000000000000"
    assert normalize("1e+") == "1e+"
    assert normalize("INR 1e3") == "INR 1e3"
    # Unicode letters and digits attached to a token are not standalone
    # cardinal numbers, while known Assamese classifiers remain attached.
    assert normalize("ঘৰ12") == "ঘৰ12"
    assert normalize("12ঘৰ") == "12ঘৰ"
    assert normalize("2024চন") == "2024চন"
    for classifier in ("জন", "খন", "টা", "টি"):
        assert normalize(f"12{classifier}") == f"বাৰ{classifier}"
    assert AssameseTextNormalizer()("মোৰ ২১খন কিতাপ আছে।") == "মোৰ একৈছখন কিতাপ আছে"
    assert AssameseTextNormalizer()("মুঠ INR 1000000000") == (
        "মুঠ এশ কোটি ভাৰতীয় ৰুপী"
    )
    assert AssameseTextNormalizer()("মুঠ BDT 100") == "মুঠ এশ বাংলাদেশী টকা"
    assert AssameseTextNormalizer()("+5") == "ধনাত্মক পাঁচ"
    assert AssameseTextNormalizer()("2.5e3") == ("দুই দশমিক পাঁচ পূৰণ দহৰ ঘাতাংক তিনি")
    assert AssameseTextNormalizer()("মাপ 1e3%।") == (
        "মাপ এক পূৰণ দহৰ ঘাতাংক তিনি শতাংশ"
    )
    assert AssameseTextNormalizer()("মোৰ ২১খন কিতাপ আছে।") == AssameseTextNormalizer()(
        "মোৰ একৈছখন কিতাপ আছে।"
    )
    normalize_text = AssameseTextNormalizer()
    assert normalize_text("শূণ্য।") == "শূন্য"
    assert normalize_text("এক হাজাৰ।") == "এহাজাৰ"
    assert normalize_text("এক কিতাপ আছে।") == "এক কিতাপ আছে"
    assert normalize_text("মাপ 3.14 আৰু 50%; ₹5.75।") == (
        "মাপ তিনি দশমিক এক চাৰি আৰু পঞ্চাছ শতাংশ পাঁচ ভাৰতীয় ৰুপী পঁসত্তৰ পইচা"
    )
    assert normalize_text("₹1.234 আৰু -5।") == "₹1.234 আৰু ঋণাত্মক পাঁচ"
    assert normalize_text("5.75 টকা আৰু 20 পইচা") == "5.75 টকা আৰু 20 পইচা"


def test_persian_cardinals_match_independent_number_examples():
    from hyperion.text_norm.persian_number_normalizer import (
        PersianDigitsToWordsNumberNormalizer,
    )

    normalize = PersianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "صفر",
        "1": "یک",
        "10": "ده",
        "11": "یازده",
        "19": "نوزده",
        "20": "بیست",
        "21": "بیست و یک",
        "23": "بیست و سه",
        "40": "چهل",
        "50": "پنجاه",
        "70": "هفتاد",
        "90": "نود",
        "100": "صد",
        "101": "صد و یک",
        "123": "صد و بیست و سه",
        "200": "دویست",
        "222": "دویست و بیست و دو",
        "333": "سیصد و سی و سه",
        "999": "نهصد و نود و نه",
        "1000": "هزار",
        "1001": "هزار و یک",
        "2000": "دو هزار",
        "112121": "صد و دوازده هزار و صد و بیست و یک",
        "1000000": "یک میلیون",
        "1000000000": "یک میلیارد",
        "1000000000000": "یک تریلیون",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000001") == "1000000000001"


def test_iranian_persian_decimal_sign_percent_and_currency_normalization():
    from hyperion.text_norm.persian_number_normalizer import (
        PersianDigitsToWordsNumberNormalizer,
    )

    normalize = PersianDigitsToWordsNumberNormalizer()
    assert normalize("-3") == "منفی سه"
    assert normalize("+3") == "مثبت سه"
    assert normalize("−2.05") == "منفی دو ممیز صفر پنج"
    assert normalize("+2.05") == "مثبت دو ممیز صفر پنج"
    assert normalize("۳٫۰۷") == "سه ممیز صفر هفت"
    assert (
        normalize("۱۲۳٬۴۵۶٫۷") == "صد و بیست و سه هزار و چهارصد و پنجاه و شش ممیز هفت"
    )
    assert normalize("7.5٪") == "هفت ممیز پنج درصد"
    assert normalize("+7.5٪") == "مثبت هفت ممیز پنج درصد"
    assert normalize("IRR 1,234") == "هزار و دویست و سی و چهار ریال"
    assert normalize("+IRR 1.50") == "مثبت یک ممیز پنج صفر ریال"
    assert normalize("AFN 1") == "یک افغانی افغانستان"
    assert normalize("2 AFN") == "دو افغانی افغانستان"
    assert normalize("−AFN 1,234") == "منفی هزار و دویست و سی و چهار افغانی افغانستان"
    assert normalize("AFN 1.50") == "یک ممیز پنج صفر افغانی افغانستان"
    assert normalize("−AFN 0.05") == "منفی صفر ممیز صفر پنج افغانی افغانستان"
    assert normalize("1.5 AFN") == "یک ممیز پنج افغانی افغانستان"
    assert normalize("AFN 1.005") == "AFN 1.005"
    assert normalize("−۲۵۰ ریال") == "منفی دویست و پنجاه ریال"
    assert normalize("2 تومان") == "دو تومان"
    scientific_examples = {
        "1e3": "یک ضرب در ده به توان سه",
        "1.05E-3": "یک ممیز صفر پنج ضرب در ده به توان منفی سه",
        "-2.5 × 10^+4": "منفی دو ممیز پنج ضرب در ده به توان مثبت چهار",
        "۲٫۵×۱۰^−۲": "دو ممیز پنج ضرب در ده به توان منفی دو",
    }
    for source, expected in scientific_examples.items():
        assert normalize(source) == expected, source
    for unsupported in (
        "﷼50",
        "+01",
        "1/2",
        "1e",
        "1e3.4",
        "1e9999999999999",
        "01.25",
        "01.2e3",
        "1e3%",
        "IRR 01e3",
        "AFN 01e3",
        "01e3 تومان",
    ):
        assert normalize(unsupported) == unsupported
    assert PersianTextNormalizer()("قیمت ۲۵۰ ریال") == "قیمت دویست و پنجاه ریال"
    assert PersianTextNormalizer()("مقدار برابر 1.05e-3 است") == (
        "مقدار برابر یک ممیز صفر پنج ضرب در ده به توان منفی سه است"
    )
    assert PersianTextNormalizer()("قیمت IRR 1e3 است") == (
        "قیمت یک ضرب در ده به توان سه ریال است"
    )


def test_croatian_cardinals_match_sourced_number_examples():
    from hyperion.text_norm.croatian_number_normalizer import (
        CroatianDigitsToWordsNumberNormalizer,
    )

    normalize = CroatianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nula",
        "1": "jedan",
        "2": "dva",
        "9": "devet",
        "10": "deset",
        "11": "jedanaest",
        "12": "dvanaest",
        "14": "četrnaest",
        "16": "šesnaest",
        "19": "devetnaest",
        "20": "dvadeset",
        "21": "dvadeset jedan",
        "30": "trideset",
        "40": "četrdeset",
        "50": "pedeset",
        "60": "šezdeset",
        "90": "devedeset",
        "99": "devedeset devet",
        "100": "sto",
        "101": "sto jedan",
        "200": "dvjesto",
        "300": "tristo",
        "400": "četiristo",
        "500": "petsto",
        "999": "devetsto devedeset devet",
        "1000": "tisuću",
        "2000": "dvije tisuće",
        "5000": "pet tisuća",
        "25000": "dvadeset pet tisuća",
        "1000000": "jedan milijun",
        "2000000": "dva milijuna",
        "1000000000": "jedna milijarda",
        "1234567890": (
            "jedna milijarda dvjesto trideset četiri milijuna "
            "petsto šezdeset sedam tisuća osamsto devedeset"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert CroatianTextNormalizer()("Broj je 21.") == "broj je dvadeset jedan"
    assert CroatianTextNormalizer()("dvjesta") == "dvjesto"
    assert CroatianTextNormalizer()("jedan") == "jedan"
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus dva 2024-01-02"
    assert normalize("1" + "0" * 12) == "1" + "0" * 12


def test_croatian_digit_to_words_decimals_signs_percent_and_euro():
    """Use Croatian decimal agreement attested by HeMED/CARNET materials."""
    from hyperion.text_norm.croatian_number_normalizer import (
        CroatianDigitsToWordsNumberNormalizer,
    )

    normalize = CroatianDigitsToWordsNumberNormalizer()
    examples = {
        "1,2": "jedno cijelo dva",
        "2,3": "dva cijela tri",
        "5,4": "pet cijelih četiri",
        "36,6": "trideset šest cijelih šest",
        "0,31": "nula cijelih trideset jedan",
        "0,05": "nula cijelih nula pet",
        "1,50": "jedno cijelo pet nula",
        "−2,5": "minus dva cijela pet",
        "12%": "dvanaest posto",
        "2,50%": "dva cijela pet nula posto",
        "EUR 1": "jedan euro",
        "EUR 2": "dva eura",
        "EUR 5": "pet eura",
        "EUR 21": "dvadeset jedan euro",
        "€3,50": "tri eura i pedeset centa",
        "−EUR 1,01": "minus jedan euro i jedan cent",
        "EUR 0,05": "nula eura i pet centa",
        "1.234,56 EUR": ("tisuću dvjesto trideset četiri eura i pedeset šest centa"),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "1.5",
        "EUR 1,234",
        "EUR +2",
        "2024-10-22",
        "1/2",
        "USD 1.234",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    scientific = {
        "1e3": "jedan puta deset na potenciju s eksponentom tri",
        "1,5e-3": "jedno cijelo pet puta deset na potenciju s eksponentom minus tri",
        "−3,05×10^+4": (
            "minus tri cijela nula pet puta deset na potenciju s eksponentom plus četiri"
        ),
        "1,00×10**0": (
            "jedno cijelo nula nula puta deset na potenciju s eksponentom nula"
        ),
        "1e3%": "jedan puta deset na potenciju s eksponentom tri posto",
        "1,5e-3%": (
            "jedno cijelo pet puta deset na potenciju s eksponentom minus tri posto"
        ),
        "+2e4%": "plus dva puta deset na potenciju s eksponentom četiri posto",
        "01e3%": "01e3%",
        "1e3%%": "1e3%%",
        "€1e3%": "€1e3%",
        "1e3% EUR": "1e3% EUR",
        "€1e3": "€1e3",
        "1e3 EUR": "1e3 EUR",
        "01e3": "01e3",
        "1e": "1e",
        "1e1000000000000": "1e1000000000000",
    }
    for source, expected in scientific.items():
        assert normalize(source) == expected, source

    assert CroatianTextNormalizer()("Cijena: EUR 2,50") == (
        "cijena dva eura i pedeset centa"
    )
    assert CroatianTextNormalizer()("−2,5 i 5%") == "minus dva cijela pet i pet posto"
    assert CroatianTextNormalizer()("Rezultat: 1,5e-3.") == (
        "rezultat jedno cijelo pet puta deset na potenciju s eksponentom minus tri"
    )
    assert CroatianTextNormalizer()("Rast je 1e3%.") == (
        "rast je jedan puta deset na potenciju s eksponentom tri posto"
    )


def test_croatian_forward_parser_uses_explicit_cardinal_grammar():
    from hyperion.text_norm.croatian_number_normalizer import (
        CroatianWordToDigitsNumberNormalizer,
    )

    normalize = CroatianWordToDigitsNumberNormalizer()
    examples = {
        "nula": "0",
        "dva": "2",
        "dvije": "2",
        "jedanaest": "11",
        "dvadeset jedan": "21",
        "dvadeset i jedan": "21",
        "sto pet": "105",
        "sto i pet": "105",
        "sto dvadeset jedan": "121",
        "sto dvadeset i jedan": "121",
        "tisuću": "1000",
        "tisuću jedanaest": "1011",
        "tisuću i jedanaest": "1011",
        "dvije tisuće": "2000",
        "dvije tisuće i jedanaest": "2011",
        "pet tisuća": "5000",
        "tisuću devetsto osamdeset i četiri": "1984",
        "jedan milijun": "1000000",
        "dva milijuna": "2000000",
        "jedna milijarda": "1000000000",
        (
            "jedna milijarda dvjesto trideset četiri milijuna "
            "petsto šezdeset sedam tisuća osamsto devedeset"
        ): "1234567890",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    for ambiguous in ("jedan", "jedna", "jedno", "sto"):
        assert normalize(ambiguous) == ambiguous
    for untouched in (
        "dva tri",
        "jedan dvadeset",
        "dvije milijun",
        "dvadeset jedan euro",
        "sto dvadeset pet centi",
        "sto i dvadeset jedan",
        "dvije tisuće, pet eura",
    ):
        assert normalize(untouched) == untouched, untouched
    # The parser keeps a potentially determiner-like one form when it stands
    # alone, even before an ordinary noun.
    assert normalize("jedan stol") == "jedan stol"
    assert normalize("dvadeset jedan, trideset dva") == "21, 32"
    assert normalize("Imam dvadeset i jedan stol.") == "Imam 21 stol."
    assert normalize("dvadeset i jedan. trideset dva") == "21. 32"
    # A slash can mark a ratio, so preserve the complete ambiguous expression.
    assert normalize("dvadeset i jedan / trideset dva") == (
        "dvadeset i jedan / trideset dva"
    )


def test_uzbek_cardinals_and_number_words_use_configured_script():
    from hyperion.text_norm.uzbek_number_normalizer import (
        UzbekDigitsToWordsNumberNormalizer,
    )

    latin = UzbekDigitsToWordsNumberNormalizer(script="latin")
    cyrillic = UzbekDigitsToWordsNumberNormalizer(script="cyrillic")
    examples = {
        "0": ("nol", "ноль"),
        "1": ("bir", "бир"),
        "9": ("toʻqqiz", "тўққиз"),
        "10": ("oʻn", "ўн"),
        "11": ("oʻn bir", "ўн бир"),
        "14": ("oʻn toʻrt", "ўн тўрт"),
        "20": ("yigirma", "йигирма"),
        "21": ("yigirma bir", "йигирма бир"),
        "30": ("oʻttiz", "ўттиз"),
        "40": ("qirq", "қирқ"),
        "50": ("ellik", "эллик"),
        "60": ("oltmish", "олтмиш"),
        "70": ("yetmish", "етмиш"),
        "80": ("sakson", "саксон"),
        "90": ("toʻqson", "тўқсон"),
        "99": ("toʻqson toʻqqiz", "тўқсон тўққиз"),
        "100": ("yuz", "юз"),
        "101": ("yuz bir", "юз бир"),
        "120": ("yuz yigirma", "юз йигирма"),
        "200": ("ikki yuz", "икки юз"),
        "999": ("toʻqqiz yuz toʻqson toʻqqiz", "тўққиз юз тўқсон тўққиз"),
        "1000": ("ming", "минг"),
        "2000": ("ikki ming", "икки минг"),
        "2500": ("ikki ming besh yuz", "икки минг беш юз"),
        "45000": ("qirq besh ming", "қирқ беш минг"),
        "1000000": ("bir million", "бир миллион"),
        "1000000000": ("bir milliard", "бир миллиард"),
        "1000000000000": ("bir trillion", "бир триллион"),
    }
    for numeral, (latin_words, cyrillic_words) in examples.items():
        assert latin(numeral) == latin_words
        assert cyrillic(numeral) == cyrillic_words
    assert latin("йигирма бир") == "yigirma bir"
    assert cyrillic("yigirma bir") == "йигирма бир"
    assert latin("юз бир") == "yuz bir"
    assert cyrillic("yuz bir") == "юз бир"
    assert latin("юз") == "юз"  # Also means "face" when isolated.
    assert cyrillic("yuz") == "yuz"
    assert latin("o'n to'rt") == "oʻn toʻrt"
    assert latin("Соат ўн бир") == "Соат ўн бир"
    assert latin("Икки январ") == "Икки январ"
    # A sentence boundary ends the protected context.
    assert latin("Соат. ўн бир") == "Соат. oʻn bir"
    assert latin("OʻZBEKISTON 21!") == "OʻZBEKISTON yigirma bir!"
    assert latin("YIGIRMA BIR") == "yigirma bir"
    assert latin("bir ikki uch") == "bir ikki uch"
    assert latin("bir yuz yigirma") == "yuz yigirma"
    assert cyrillic("21") == "йигирма бир"
    assert UzbekTextNormalizer()("Менда 21 китоб бор.") == "менда yigirma bir китоб бор"
    # Cyrillic time and month contexts stay intact in the integrated pipeline.
    assert UzbekTextNormalizer()("Соат ўн бир") == "соат ўн бир"
    assert UzbekTextNormalizer()("Икки январ") == "икки январ"
    assert UzbekTextNormalizer(script="cyrillic")("Menda 21 kitob bor.") == (
        "menda йигирма бир kitob bor"
    )
    assert UzbekTextNormalizer(script="cyrillic")("Menda yuz kitob bor.") == (
        "menda yuz kitob bor"
    )
    assert UzbekTextNormalizer()("1.5 -2 2024-01-02 $5") == (
        "1.5 minus ikki 2024-01-02 $5"
    )
    assert latin("1" + "0" * 13) == "1" + "0" * 13


def test_uzbek_digits_to_words_supports_decimals_signs_percent_and_uzs():
    from hyperion.text_norm.uzbek_number_normalizer import (
        UzbekDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.uzbek_text_normalizer import UzbekTextNormalizer

    latin = UzbekDigitsToWordsNumberNormalizer(script="latin")
    cyrillic = UzbekDigitsToWordsNumberNormalizer(script="cyrillic")
    examples = {
        "5,6": ("besh butun oʻndan olti", "беш бутун ўндан олти"),
        "3,14": ("uch butun yuzdan oʻn toʻrt", "уч бутун юздан ўн тўрт"),
        "0,05": ("nol butun yuzdan besh", "ноль бутун юздан беш"),
        "21,018": (
            "yigirma bir butun mingdan oʻn sakkiz",
            "йигирма бир бутун мингдан ўн саккиз",
        ),
        "−2,5": ("minus ikki butun oʻndan besh", "минус икки бутун ўндан беш"),
        "+5": ("musbat besh", "мусбат беш"),
        "+2,5": ("musbat ikki butun oʻndan besh", "мусбат икки бутун ўндан беш"),
        "25%": ("yigirma besh foiz", "йигирма беш фоиз"),
        "+25%": ("musbat yigirma besh foiz", "мусбат йигирма беш фоиз"),
        "+1e+3": (
            "musbat bir koʻpaytirilgan oʻnning musbat uchinchi darajasi",
            "мусбат бир кўпайтирилган ўннинг мусбат учинчи даражаси",
        ),
        "1e3": (
            "bir koʻpaytirilgan oʻnning uchinchi darajasi",
            "бир кўпайтирилган ўннинг учинчи даражаси",
        ),
        "UZS 1 250,50": (
            "bir ming ikki yuz ellik soʻm ellik tiyin",
            "бир минг икки юз эллик сўм эллик тийин",
        ),
        "+UZS 1,25": (
            "musbat bir soʻm yigirma besh tiyin",
            "мусбат бир сўм йигирма беш тийин",
        ),
        "1,05 soʻm": ("bir soʻm besh tiyin", "бир сўм беш тийин"),
        "−0,50 UZS": ("minus nol soʻm ellik tiyin", "минус ноль сўм эллик тийин"),
        # Uzbek translations of O. Henry attest ``bir dollar-u sakson yetti
        # senti`` for $1.87; other Uzbek prose uses ``sent`` as the unit name.
        "USD 1.87": (
            "bir dollar-u sakson yetti senti",
            "бир доллар-у саксон етти сенти",
        ),
        "+USD 1.50": (
            "musbat bir dollar-u ellik senti",
            "мусбат бир доллар-у эллик сенти",
        ),
        "−USD 0,50": ("minus ellik senti", "минус эллик сенти"),
        "75 USD": ("yetmish besh dollar", "етмиш беш доллар"),
        "AFN 12": ("oʻn ikki afgʻoniy", "ўн икки афғоний"),
        "+AFN 5": ("musbat besh afgʻoniy", "мусбат беш афғоний"),
        "−1 000 AFN": ("minus ming afgʻoniy", "минус минг афғоний"),
        "25 TJS": ("yigirma besh somoniy", "йигирма беш сомоний"),
        "+TJS 5": ("musbat besh somoniy", "мусбат беш сомоний"),
        "TJS 9,20": (
            "toʻqqiz somoniy yigirma diram",
            "тўққиз сомоний йигирма дирам",
        ),
        "3 afgʻoniy": ("uch afgʻoniy", "уч афғоний"),
    }
    for numeral, (latin_words, cyrillic_words) in examples.items():
        assert latin(numeral) == latin_words
        assert cyrillic(numeral) == cyrillic_words

    for unsupported in (
        "1,123456",
        "01,5",
        "1.234",
        "12.50 UZS",
        "1,234 UZS",
        "AFN 1,50",
        "1,50 afgʻoniy",
        "AFN 1.50",
        "TJS 1.50",
        "AFN 01",
        "USD 1.234",
        "$5",
        "2024-01-02",
        "+2 + 3",
        "2 + 3",
    ):
        assert latin(unsupported) == unsupported
    assert UzbekTextNormalizer()("Harorat −2,5 daraja va 25%.") == (
        "harorat minus ikki butun oʻndan besh daraja va yigirma besh foiz"
    )
    assert UzbekTextNormalizer(script="cyrillic")("Narx 1,50 UZS.") == (
        "narx бир сўм эллик тийин"
    )
    assert UzbekTextNormalizer()("Narx USD 1.87.") == (
        "narx bir dollar u sakson yetti senti"
    )
    assert UzbekTextNormalizer()("+2") == "musbat ikki"
    assert UzbekTextNormalizer()("Narx: AFN 12.") == "narx oʻn ikki afgʻoniy"
    assert UzbekTextNormalizer(script="cyrillic")("Narx −1 000 TJS.") == (
        "narx минус минг сомоний"
    )
    assert UzbekTextNormalizer()("1,50 UZS") == UzbekTextNormalizer()("1,50 soʻm")


def test_maori_normalizer_verbalizes_sourced_cardinals():
    normalize = MaoriTextNormalizer()

    assert normalize("E 101, 123, 1001, 1021 me 1000000 tāngata.") == (
        "e kotahi rau mā tahi kotahi rau e rua tekau mā toru "
        "kotahi mano mā tahi kotahi mano e rua tekau mā tahi me kotahi miriona tāngata"
    )
    assert normalize("rua miriona") == normalize("2000000") == "rua miriona"

    from hyperion.text_norm.maori_number_normalizer import (
        MaoriDigitsToWordsNumberNormalizer,
    )

    reverse = MaoriDigitsToWordsNumberNormalizer()
    for value in ("2384", "12345", "23456", "123456"):
        words = reverse(value)
        assert normalize(words) == normalize(value), (value, words)
        assert not words.startswith("e "), (value, words)


def test_maori_cardinals_match_independent_number_examples():
    from hyperion.text_norm.maori_number_normalizer import (
        MaoriDigitsToWordsNumberNormalizer,
    )

    normalize = MaoriDigitsToWordsNumberNormalizer()
    examples = {
        "0": "kore",
        "1": "tahi",
        "10": "tekau",
        "11": "tekau mā tahi",
        "20": "rua tekau",
        "21": "rua tekau mā tahi",
        "30": "toru tekau",
        "40": "whā tekau",
        "98": "iwa tekau mā waru",
        "100": "kotahi rau",
        "101": "kotahi rau mā tahi",
        "123": "kotahi rau e rua tekau mā toru",
        "200": "rua rau",
        "425": "whā rau e rua tekau mā rima",
        "1000": "kotahi mano",
        "1001": "kotahi mano mā tahi",
        "1021": "kotahi mano e rua tekau mā tahi",
        "1120": "kotahi mano e kotahi rau e rua tekau",
        "2000": "rua mano",
        "1000000": "kotahi miriona",
        "2000000": "rua miriona",
        "20000000": "rua tekau miriona",
        "1000000000": "kotahi piriona",
        # Te Aka's attested example: two billion, seven hundred million.
        "2700000000": "rua piriona e whitu rau miriona",
    }
    _assert_sourced_number_examples(normalize, examples)
    maximum = 999_999_999_999
    maximum_words = normalize(str(maximum))
    assert maximum_words.startswith("iwa rau e iwa tekau mā iwa piriona")
    assert normalize(str(maximum + 1)) == str(maximum + 1)
    assert maximum_words.count("piriona") == 1
    assert maximum_words.count("miriona") == 1
    assert maximum_words.count("mano") == 1

    from hyperion.text_norm.maori_number_normalizer import (
        MaoriWordToDigitsNumberNormalizer,
    )

    parse = MaoriWordToDigitsNumberNormalizer()
    assert parse("rua piriona e whitu rau miriona") == "2700000000"
    assert parse(maximum_words) == str(maximum)


def test_maori_decimals_negative_percent_and_nzd_amounts():
    from hyperion.text_norm.maori_number_normalizer import (
        MaoriDigitsToWordsNumberNormalizer,
    )

    normalize = MaoriDigitsToWordsNumberNormalizer()
    examples = {
        "3.56": "toru ira rima ono",
        "13.58": "tekau mā toru ira rima waru",
        "-4": "whā tōraro",
        "−4": "whā tōraro",
        "+4": "whā tōrunga",
        "20%": "rua tekau ōrau",
        "+20%": "rua tekau ōrau tōrunga",
        "NZD3.60": "toru tāra ono tekau hēneti",
        "NZ$6.50": "ono tāra rima tekau hēneti",
        "+NZD1.00": "kotahi tāra tōrunga",
        "NZD1.00": "kotahi tāra",
        "NZD0.50": "kore tāra rima tekau hēneti",
        "AUD3.60": "toru tāra Ahitereiria ono tekau hēneti",
        "AUD1.00": "kotahi tāra Ahitereiria",
        "AUD0.50": "kore tāra Ahitereiria rima tekau hēneti",
        "-AUD1.01": "kotahi tāra Ahitereiria kotahi hēneti tōraro",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words
        assert MaoriTextNormalizer()(numeral) == words

    assert normalize("-3.56") == "toru ira rima ono tōraro"
    assert normalize("+4.5") == "whā ira rima tōrunga"
    assert normalize("50.00%") == "rima tekau ira kore kore ōrau"
    assert normalize("NZD1.005") == "NZD1.005"
    assert normalize("AUD1.005") == "AUD1.005"
    assert normalize("AUD01.50") == "AUD01.50"
    assert normalize("NZD01.50") == "NZD01.50"
    assert normalize("$3.60") == "$3.60"
    assert normalize("2024-06-19") == "2024-06-19"
    assert MaoriTextNormalizer()("NZD1.005") == "nzd1.005"


def test_maori_scientific_notation_uses_sourced_math_terms():
    from hyperion.text_norm.maori_number_normalizer import (
        MaoriDigitsToWordsNumberNormalizer,
    )

    normalize = MaoriDigitsToWordsNumberNormalizer()
    # The Ministry of Education curriculum uses 3.61 × 10², 1.5 × 10⁸,
    # and 1.06 × 10⁻¹⁰ as scientific-notation examples. The spoken form
    # composes the sourced Māori terms for multiplication and signed powers.
    examples = {
        "3.61×10^2": "toru ira ono tahi whakareatia ki te tekau ki te pū tōrunga rua",
        "1.5e+8": "tahi ira rima whakareatia ki te tekau ki te pū tōrunga waru",
        "1.06×10^-10": (
            "tahi ira kore ono whakareatia ki te tekau ki te pū tōraro tekau"
        ),
        "1e0": "tahi whakareatia ki te tekau ki te pū kore",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
        assert MaoriTextNormalizer()(source) == expected
    for unsupported in ("01e3", "1e+", "1e1000000000000", "2024-10-22"):
        assert normalize(unsupported) == unsupported


def test_greek_normalizer_verbalizes_sourced_cardinals():
    normalize = GreekTextNormalizer()

    assert normalize("Έχω 21, 101, 1538 και 2000000 βιβλία.") == (
        "έχω είκοσι ένα εκατόν ένα χίλια πεντακόσια τριάντα οχτώ "
        "και δύο εκατομμύρια βιβλία"
    )


def test_greek_cardinals_match_independent_number_examples():
    from hyperion.text_norm.greek_number_normalizer import (
        GreekDigitsToWordsNumberNormalizer,
    )

    normalize = GreekDigitsToWordsNumberNormalizer()
    examples = {
        "0": "μηδέν",
        "1": "ένα",
        "3": "τρία",
        "4": "τέσσερα",
        "11": "έντεκα",
        "12": "δώδεκα",
        "13": "δεκατρία",
        "14": "δεκατέσσερα",
        "20": "είκοσι",
        "21": "είκοσι ένα",
        "37": "τριάντα εφτά",
        "78": "εβδομήντα οχτώ",
        "99": "ενενήντα εννιά",
        "100": "εκατό",
        "101": "εκατόν ένα",
        "200": "διακόσια",
        "1000": "χίλια",
        "2000": "δύο χιλιάδες",
        "1538": "χίλια πεντακόσια τριάντα οχτώ",
        "350000": "τριακόσιες πενήντα χιλιάδες",
        "1200000": "ένα εκατομμύριο διακόσιες χιλιάδες",
        "2000000": "δύο εκατομμύρια",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000000") == "1000000000000"


def test_greek_digits_to_words_supports_decimals_signs_percent_and_eur():
    from hyperion.text_norm.greek_number_normalizer import (
        GreekDigitsToWordsNumberNormalizer,
    )

    normalize = GreekDigitsToWordsNumberNormalizer()
    examples = {
        "7,75": "εφτά κόμμα εβδομήντα πέντε",
        "3,14": "τρία κόμμα δεκατέσσερα",
        "0,05": "μηδέν κόμμα μηδέν πέντε",
        "3,140": "τρία κόμμα ένα τέσσερα μηδέν",
        "-12": "μείον δώδεκα",
        "−2,5": "μείον δύο κόμμα πέντε",
        "23%": "είκοσι τρία τοις εκατό",
        "-5%": "μείον πέντε τοις εκατό",
        "€20,50": "είκοσι ευρώ και πενήντα λεπτά",
        "EUR 1,01": "ένα ευρώ και ένα λεπτό",
        "0,01 EUR": "μηδέν ευρώ και ένα λεπτό",
        "1.234": "χίλια διακόσια τριάντα τέσσερα",
        "1.234,50 EUR": "χίλια διακόσια τριάντα τέσσερα ευρώ και πενήντα λεπτά",
        "1,234 EUR": "1,234 EUR",
        "$5": "$5",
        "+5": "συν πέντε",
        "+2,5": "συν δύο κόμμα πέντε",
        "+5%": "συν πέντε τοις εκατό",
        "+€1,50": "συν ένα ευρώ και πενήντα λεπτά",
        "EUR +1,01": "συν ένα ευρώ και ένα λεπτό",
        "01,5": "01,5",
        "2024-01-02": "2024-01-02",
        "2/3": "2/3",
        "1e3": "ένα επί δέκα με εκθέτη ίσο με τον αριθμό τρία",
        "1,5e-3": "ένα κόμμα πέντε επί δέκα με εκθέτη ίσο με τον αριθμό μείον τρία",
        "−3,05×10^+4": (
            "μείον τρία κόμμα μηδέν πέντε επί δέκα με εκθέτη ίσο με τον αριθμό συν τέσσερα"
        ),
        "1,00×10**0": (
            "ένα κόμμα μηδέν μηδέν επί δέκα με εκθέτη ίσο με τον αριθμό μηδέν"
        ),
        "€1e3": "€1e3",
        "1e3 EUR": "1e3 EUR",
        "1e3%": "1e3%",
        "01e3": "01e3",
        "1e": "1e",
        "1e1000000000000": "1e1000000000000",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert GreekTextNormalizer()("Το ποσό είναι €1,50 και 23%.") == (
        "το ποσό είναι ένα ευρώ και πενήντα λεπτά και είκοσι τρία τοις εκατό"
    )
    assert GreekTextNormalizer()("Το αποτέλεσμα είναι 1,5e-3.") == (
        "το αποτέλεσμα είναι ένα κόμμα πέντε επί δέκα με εκθέτη ίσο με τον αριθμό μείον τρία"
    )
    assert GreekTextNormalizer()("Τιμή +€1,50 και +5%.") == (
        "τιμή συν ένα ευρώ και πενήντα λεπτά και συν πέντε τοις εκατό"
    )


def test_greek_forward_parser_uses_explicit_cardinal_grammar():
    from hyperion.text_norm.greek_number_normalizer import (
        GreekWordToDigitsNumberNormalizer,
    )

    normalize = GreekWordToDigitsNumberNormalizer()
    examples = {
        "μηδέν": "0",
        "δύο": "2",
        "τρία": "3",
        "τρεις": "3",
        "τέσσερα": "4",
        "τέσσερις": "4",
        "επτά": "7",
        "οκτώ": "8",
        "εννέα": "9",
        "έντεκα": "11",
        "δεκατρία": "13",
        "δεκατρείς": "13",
        "δεκατέσσερα": "14",
        "δεκατέσσερις": "14",
        "είκοσι ένα": "21",
        "είκοσι ένας": "21",
        "είκοσι μία": "21",
        "είκοσι τρία": "23",
        "είκοσι τρεις": "23",
        "εκατό": "100",
        "εκατόν ένα": "101",
        "εκατόν τριάντα ένα": "131",
        "διακόσια": "200",
        "διακόσιοι": "200",
        "διακόσιες": "200",
        "τριακόσιες πενήντα": "350",
        "χίλια": "1000",
        "χίλια πεντακόσια": "1500",
        "δύο χιλιάδες": "2000",
        "τρεις χιλιάδες": "3000",
        "τέσσερις χιλιάδες": "4000",
        "τριακόσιες πενήντα χιλιάδες": "350000",
        "ένα εκατομμύριο": "1000000",
        "ένα εκατομμύριο διακόσιες χιλιάδες": "1200000",
        "δύο εκατομμύρια": "2000000",
        "τρία δισεκατομμύρια": "3000000000",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    for ambiguous in ("ένα", "ένας", "μία", "μια"):
        assert normalize(ambiguous) == ambiguous
    assert normalize("Έχω είκοσι τρία βιβλία.") == "Έχω 23 βιβλία."
    assert normalize("Έχω είκοσι τρεις καρέκλες.") == "Έχω 23 καρέκλες."
    assert normalize("είκοσι, τριάντα") == "20, 30"
    assert normalize("είκοσι. τριάντα") == "20. 30"
    for unsupported in (
        "δύο τρία",
        "εκατό είκοσι",
        "εκατόν μηδέν",
        "δύο εκατομμύριο",
        "είκοσι ευρώ",
        "δέκα τοις εκατό",
        "δεκαπέντε Μαΐου δύο χιλιάδες είκοσι τέσσερα",
        "μείον πέντε",
        "δύο κόμμα πέντε",
        "1.5 -2 2024-01-02",
    ):
        assert normalize(unsupported) == unsupported, unsupported
    for clock_time in (
        "στις δύο",
        "στις δύο και μισή",
        "στις δύο και δέκα",
        "δύο η ώρα",
        "δύο το μεσημέρι",
    ):
        assert normalize(clock_time) == clock_time, clock_time
    assert normalize("δύο βιβλία") == "2 βιβλία"
    assert normalize("σε δύο ώρες") == "σε 2 ώρες"
    assert normalize("δεκατε\u0301σσερα") == "14"


def test_albanian_normalizer_verbalizes_sourced_cardinals():
    normalize = AlbanianTextNormalizer()

    assert normalize("Kam 21, 101, 1001 dhe 1000000 libra.") == (
        "kam njëzet e një njëqind e një një mijë e një dhe një milion libra"
    )
    assert normalize("Kam tri libra.") == "kam tre libra"
    assert normalize("Një libër dhe një kafe.") == "një libër dhe një kafe"


def test_albanian_cardinals_match_independent_number_examples():
    from hyperion.text_norm.albanian_number_normalizer import (
        AlbanianDigitsToWordsNumberNormalizer,
    )

    normalize = AlbanianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zero",
        "1": "një",
        "3": "tre",
        "10": "dhjetë",
        "11": "njëmbëdhjetë",
        "15": "pesëmbëdhjetë",
        "19": "nëntëmbëdhjetë",
        "20": "njëzet",
        "21": "njëzet e një",
        "40": "dyzet",
        "50": "pesëdhjetë",
        "100": "njëqind",
        "101": "njëqind e një",
        "500": "pesëqind",
        "1000": "një mijë",
        "1001": "një mijë e një",
        "1200": "një mijë e dyqind",
        "1000000": "një milion",
        "1234567": "një milion e dyqind e tridhjetë e katër mijë e pesëqind "
        "e gjashtëdhjetë e shtatë",
    }
    _assert_sourced_number_examples(normalize, examples)


def test_albanian_digit_to_words_decimals_signs_percent_and_lek():
    from hyperion.text_norm.albanian_number_normalizer import (
        AlbanianDigitsToWordsNumberNormalizer,
    )

    normalize = AlbanianDigitsToWordsNumberNormalizer()
    assert normalize("0,2") == "zero presje dy"
    assert normalize("0,27") == "zero presje njëzet e shtatë"
    assert normalize("0,05") == "zero presje zero pesë"
    assert normalize("−2,5") == "minus dy presje pesë"
    assert normalize("+2") == "plus dy"
    assert normalize("+2,05") == "plus dy presje zero pesë"
    assert normalize("5%") == "pesë për qind"
    assert normalize("−5%") == "minus pesë për qind"
    assert normalize("+5%") == "plus pesë për qind"
    assert normalize("1.234,56") == (
        "një mijë e dyqind e tridhjetë e katër presje pesëdhjetë e gjashtë"
    )
    assert normalize("ALL 1") == "një lek"
    assert normalize("ALL 2") == "dy lekë"
    assert normalize("+ALL 2") == "plus dy lekë"
    assert normalize("−ALL 1.000") == "minus një mijë lekë"
    assert normalize("1,50 ALL") == "1,50 ALL"
    assert normalize("+EUR 2,50") == "plus dy euro e pesëdhjetë cent"
    assert normalize("+MKD 1") == "plus një denar maqedonas"
    assert normalize("ALL 001") == "ALL 001"
    assert normalize("2024-10-22") == "2024-10-22"

    assert AlbanianTextNormalizer()("Çmimi: ALL 2") == "çmimi dy lekë"
    assert AlbanianTextNormalizer()("ALL 1,50") == "ALL 1,50"
    assert AlbanianTextNormalizer()("+2,5 dhe +5%") == (
        "plus dy presje pesë dhe plus pesë për qind"
    )
    assert AlbanianTextNormalizer()("−2,5 dhe 5%") == (
        "minus dy presje pesë dhe pesë për qind"
    )
    assert normalize("1000000000000") == "1000000000000"


def test_albanian_scientific_notation_uses_sourced_power_of_ten_construction():
    from hyperion.text_norm.albanian_number_normalizer import (
        AlbanianDigitsToWordsNumberNormalizer,
    )

    normalize = AlbanianDigitsToWordsNumberNormalizer()
    # The official Grade 7 curriculum gives 350 = 3.5 × 10² as a scientific
    # notation example. The spoken wording is a documented scoring convention
    # composed from its terminology for scientific notation and powers of ten.
    assert normalize("3.5×10^2") == (
        "tre presje pesë shumëzuar me dhjetë në fuqi të dy"
    )
    assert normalize("−1,25e−3") == (
        "minus një presje njëzet e pesë shumëzuar me dhjetë në fuqi të minus tre"
    )
    assert normalize("1.0E+2") == (
        "një presje zero shumëzuar me dhjetë në fuqi të plus dy"
    )
    assert normalize("01e3") == "01e3"
    assert normalize("1e") == "1e"
    assert normalize("1e1000000000000") == "1e1000000000000"


def test_albanian_explicit_euro_amounts_cover_kosovo_currency_usage():
    from hyperion.text_norm.albanian_number_normalizer import (
        AlbanianDigitsToWordsNumberNormalizer,
    )

    normalize = AlbanianDigitsToWordsNumberNormalizer()
    # The Kosovo central bank confirms the euro is used in Kosovo and gives
    # Albanian price examples with euro and cent wording.
    examples = {
        "EUR 1": "një euro",
        "€2": "dy euro",
        "1,50 EUR": "një euro e pesëdhjetë cent",
        "1.5€": "një euro e pesëdhjetë cent",
        "EUR 0,01": "një cent",
        "−€2,05": "minus dy euro e pesë cent",
        "EUR 0,00": "zero euro",
        "EUR 1.234": "EUR 1.234",
        "EUR 1,234": "EUR 1,234",
        "+EUR 1": "plus një euro",
        "EUR 001": "EUR 001",
    }
    for text, expected in examples.items():
        assert normalize(text) == expected

    assert AlbanianTextNormalizer()("Çmimi është 1,50 €.") == (
        "çmimi është një euro e pesëdhjetë cent"
    )


def test_albanian_explicit_mkd_amounts_use_albanian_cldr_currency_names():
    from hyperion.text_norm.albanian_number_normalizer import (
        AlbanianDigitsToWordsNumberNormalizer,
    )

    normalize = AlbanianDigitsToWordsNumberNormalizer()
    examples = {
        "MKD 1": "një denar maqedonas",
        "MKD 2": "dy denarë maqedonas",
        "MKD 1,50": "një presje pesë zero denarë maqedonas",
        "2,05 MKD": "dy presje zero pesë denarë maqedonas",
        "MKD 1.000,50": "një mijë presje pesë zero denarë maqedonas",
        "−MKD 1.000": "minus një mijë denarë maqedonas",
        "1 234 MKD": "një mijë e dyqind e tridhjetë e katër denarë maqedonas",
        "MKD 1.50": "MKD 1.50",
        "MKD 1,234": "MKD 1,234",
        "MKD 1,000.50": "MKD 1,000.50",
        "MKD 001": "MKD 001",
        "+MKD 1": "plus një denar maqedonas",
    }
    for text, expected in examples.items():
        assert normalize(text) == expected

    assert AlbanianTextNormalizer()("Çmimi: MKD 2.") == ("çmimi dy denarë maqedonas")
    assert AlbanianTextNormalizer()("Çmimi: MKD 1,50.") == (
        "çmimi një presje pesë zero denarë maqedonas"
    )


def test_albanian_explicit_rsd_amounts_use_cldr_currency_names():
    from hyperion.text_norm.albanian_number_normalizer import (
        AlbanianDigitsToWordsNumberNormalizer,
    )

    normalize = AlbanianDigitsToWordsNumberNormalizer()
    examples = {
        "RSD 1": "një dinar serb",
        "2 RSD": "dy dinarë serbë",
        "−RSD 1.234": "minus një mijë e dyqind e tridhjetë e katër dinarë serbë",
        "+5 RSD": "plus pesë dinarë serbë",
        "RSD 0": "zero dinarë serbë",
        "RSD 1,50": "një presje pesë zero dinarë serbë",
        "−RSD 1,50": "minus një presje pesë zero dinarë serbë",
        "RSD 0,50": "zero presje pesë zero dinarë serbë",
        "+RSD 1,05": "plus një presje zero pesë dinarë serbë",
        "RSD 1,00": "një presje zero zero dinar serb",
        "1.234,05 RSD": (
            "një mijë e dyqind e tridhjetë e katër presje zero pesë dinarë serbë"
        ),
        "RSD 1,005": "RSD 1,005",
        "RSD 1.50": "RSD 1.50",
        "RSD 001": "RSD 001",
        "RSD 1.23.456": "RSD 1.23.456",
        "RSD 1000000000000": "RSD 1000000000000",
    }
    for text, expected in examples.items():
        assert normalize(text) == expected

    assert AlbanianTextNormalizer()("Çmimi: RSD 2.") == "çmimi dy dinarë serbë"
    assert AlbanianTextNormalizer()("Çmimi: RSD 1,50.") == (
        "çmimi një presje pesë zero dinarë serbë"
    )


def test_haitian_creole_normalizer_verbalizes_sourced_cardinals():
    normalize = HaitianCreoleTextNormalizer()

    assert normalize("Mwen gen 21, 71, 81, 100, 1001 ak 1000000.") == (
        "mwen gen venteyen swasannonz katrevenen san mil en ak yon milyon"
    )
    assert normalize("Te gen 1400200000.") == (
        "te gen en milya kat san milyon de san mil"
    )
    assert normalize("+5; +50%.") == "plis senk plis senkant pousan"


def test_haitian_creole_cardinals_match_independent_number_examples():
    from hyperion.text_norm.haitian_creole_number_normalizer import (
        HaitianCreoleDigitsToWordsNumberNormalizer,
        HaitianCreoleWordToDigitsNumberNormalizer,
    )

    normalize = HaitianCreoleDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zewo",
        "1": "en",
        "11": "onz",
        "20": "ven",
        "21": "venteyen",
        "30": "trant",
        "60": "swasant",
        "70": "swasanndis",
        "71": "swasannonz",
        "80": "katreven",
        "81": "katrevenen",
        "90": "katrevendis",
        "99": "katrevendiznèf",
        "100": "san",
        "200": "de san",
        "1000": "mil",
        "2000": "de mil",
        "1000000": "yon milyon",
        "1000001": "yon milyon en",
        "1234567": "yon milyon de san trannkat mil senk san swasannsèt",
        "1000000000": "en milya",
        "1400200000": "en milya kat san milyon de san mil",
    }
    _assert_sourced_number_examples(normalize, examples)
    forward = HaitianCreoleWordToDigitsNumberNormalizer()
    sourced = {
        "zewo": "0",
        "en": "en",
        "de": "2",
        "uit": "8",
        "dizwit": "18",
        "ven": "20",
        "venteyen": "21",
        "vennde": "22",
        "tranteyen": "31",
        "karant uit": "48",
        "karant nèf": "49",
        "swasanndis": "70",
        "swasannonz": "71",
        "katrevenen": "81",
        "katrevendiznèf": "99",
        "san": "100",
        "de san": "200",
        "sèt san karann-de": "742",
        "nèf san trantuit": "938",
        "mil": "1000",
        "de mil": "2000",
        "mil trantuit": "1038",
        "sis san mil": "600000",
        "en milyon": "1000000",
        "yon milyon": "1000000",
        "yon milyon en": "1000001",
        "en milyon de san mil ven": "1200020",
        "en milya": "1000000000",
    }
    for words, expected in sourced.items():
        assert forward(words) == expected, words
    assert forward("en timoun ak yon moun") == "en timoun ak yon moun"
    assert forward("de twa") == "de twa"
    assert forward("de milyon zewo") == "de milyon zewo"
    assert forward("venteyen, vennde") == "21, 22"
    assert forward("premye ak dezyèm") == "premye ak dezyèm"
    assert forward("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"
    assert normalize("+5; +1.25; +50%") == (
        "plis senk; plis en pwen desimal de senk; plis senkant pousan"
    )
    assert normalize("+HTG 1.00; +1.50 USD") == (
        "plis yon goud; plis yon dola ameriken ak senkant santim ameriken"
    )
    for expression in ("2 + 3", "2+3", "−2+3", "2 × 3", "2 - 3"):
        assert normalize(expression) == expression
    assert normalize("1000000000000") == "1000000000000"


def test_tagalog_normalizer_verbalizes_sourced_cardinals():
    normalize = TagalogTextNormalizer()

    assert normalize("May 21, 371, 1000 at 1000000 aklat.") == (
        "may dalawampu't isa tatlong daan at pitumpu't isa isang libo "
        "at isang milyon aklat"
    )
    assert normalize("labing-dalawa") == "labindalawa"
    assert normalize("dalawampu’t dalawa") == "dalawampu't dalawa"
    assert normalize("isang libo't-isa") == "isang libo isa"
    assert normalize("alas dos") == "alas dos"


def test_tagalog_cardinals_match_independent_number_examples():
    from hyperion.text_norm.tagalog_number_normalizer import (
        TagalogDigitsToWordsNumberNormalizer,
    )

    normalize = TagalogDigitsToWordsNumberNormalizer()
    examples = {
        "0": "sero",
        "1": "isa",
        "11": "labing-isa",
        "14": "labing-apat",
        "20": "dalawampu",
        "21": "dalawampu't isa",
        "30": "tatlumpu",
        "90": "siyamnapu",
        "100": "isang daan",
        "200": "dalawang daan",
        "400": "apat na raan",
        "1000": "isang libo",
        "10000": "sampung libo",
        "1000000": "isang milyon",
        "1234567": "isang milyon dalawang daan at tatlumpu't apat na libo "
        "limang daan at animnapu't pito",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000000") == "1000000000000"


def test_tagalog_digits_to_words_supports_decimals_signs_and_percentages():
    from hyperion.text_norm.tagalog_number_normalizer import (
        TagalogDigitsToWordsNumberNormalizer,
    )

    normalize = TagalogDigitsToWordsNumberNormalizer()
    cases = {
        "2.5": "dalawa punto lima",
        "-2": "negatibong dalawa",
        "+3": "positibong tatlo",
        "−2.05": "negatibong dalawa punto sero lima",
        "+2.05": "positibong dalawa punto sero lima",
        "25%": "dalawampu't lima porsiyento",
        "+25%": "positibong dalawampu't lima porsiyento",
        "-12.50%": "negatibong labindalawa punto lima sero porsiyento",
        "1,234.50": ("isang libo dalawang daan at tatlumpu't apat punto lima sero"),
        "1.234": "isa punto dalawa tatlo apat",
        "1.5 -2": "1.5 -2",
        "+01": "+01",
        "2024-01-02": "2024-01-02",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert TagalogTextNormalizer()("Halaga: −2.05; diskuwento: 25%.") == (
        "halaga negatibong dalawa punto sero lima diskuwento "
        "dalawampu't lima porsiyento"
    )
    assert TagalogTextNormalizer()("Halaga: +3; diskuwento: +25%.") == (
        "halaga positibong tatlo diskuwento positibong dalawampu't lima porsiyento"
    )


def test_tagalog_digits_to_words_supports_explicit_currency_amounts():
    """Check currency readings against Tagalog grammar and official guides."""
    from hyperion.text_norm.tagalog_number_normalizer import (
        TagalogDigitsToWordsNumberNormalizer,
    )

    normalize = TagalogDigitsToWordsNumberNormalizer()
    cases = {
        "₱0": "serong piso",
        "₱1.00": "piso",
        "PHP2.05": "dalawang piso at limang sentimo",
        "P65.50": "animnapu't limang piso at limampung sentimo",
        "1,234.50 PHP": (
            "isang libo dalawang daan at tatlumpu't apat na piso "
            "at limampung sentimo"
        ),
        "PHP0.35": "serong piso at tatlumpu't limang sentimo",
        "−₱2.50": "negatibong dalawang piso at limampung sentimo",
        "+₱1": "positibong piso",
        "+PHP2.50": "positibong dalawang piso at limampung sentimo",
        "CAD 1.87": "isang dolyar ng Canada at walumpu't pitong sentimo",
        "C$2.05": "dalawang dolyar ng Canada at limang sentimo",
        "CAD 0.05": "serong dolyar ng Canada at limang sentimo",
        "−CAD 0.05": "negatibong serong dolyar ng Canada at limang sentimo",
        "75 CAD": "pitumpu't limang dolyar ng Canada",
        "USD 1.87": "isang dolyar ng Estados Unidos at walumpu't pitong sentimo",
        "US$2.05": "dalawang dolyar ng Estados Unidos at limang sentimo",
        "USD 0.05": "serong dolyar ng Estados Unidos at limang sentimo",
        "−USD 0.05": "negatibong serong dolyar ng Estados Unidos at limang sentimo",
        "75 USD": "pitumpu't limang dolyar ng Estados Unidos",
        "SGD 1": "isang dolyar ng Singapore",
        "S$2.05": "dalawang dolyar ng Singapore at limang sentimo",
        "SGD 0.05": "serong dolyar ng Singapore at limang sentimo",
        "−SGD 0.05": "negatibong serong dolyar ng Singapore at limang sentimo",
        "HKD 1": "isang dolyar ng Hong Kong",
        "HK$2.05": "dalawang dolyar ng Hong Kong at limang sentimo",
        "HKD 0.05": "serong dolyar ng Hong Kong at limang sentimo",
        "−HKD 0.05": "negatibong serong dolyar ng Hong Kong at limang sentimo",
        "AUD 1.87": "isang dolyar ng Australya at walumpu't pitong sentimo",
        "A$2.05": "dalawang dolyar ng Australya at limang sentimo",
        "AUD 0.05": "serong dolyar ng Australya at limang sentimo",
        "−AUD 0.05": "negatibong serong dolyar ng Australya at limang sentimo",
        "75 AUD": "pitumpu't limang dolyar ng Australya",
        "NZD 1.87": "isang dolyar ng New Zealand at walumpu't pitong sentimo",
        "NZ$2.05": "dalawang dolyar ng New Zealand at limang sentimo",
        "NZD 0.05": "serong dolyar ng New Zealand at limang sentimo",
        "−NZD 0.05": "negatibong serong dolyar ng New Zealand at limang sentimo",
        "75 NZD": "pitumpu't limang dolyar ng New Zealand",
        "BND 1.87": "isang dolyar ng Brunei at walumpu't pitong sentimo",
        "B$2.05": "dalawang dolyar ng Brunei at limang sentimo",
        "BND 0.05": "serong dolyar ng Brunei at limang sentimo",
        "−BND 0.05": "negatibong serong dolyar ng Brunei at limang sentimo",
        "75 BND": "pitumpu't limang dolyar ng Brunei",
        "PHP01.50": "PHP01.50",
        "PHP1.234": "PHP1.234",
        "PHP1,00": "PHP1,00",
        "CAD01.50": "CAD01.50",
        "CAD1.234": "CAD1.234",
        "USD01.50": "USD01.50",
        "USD1.234": "USD1.234",
        "SGD01.50": "SGD01.50",
        "SGD1.234": "SGD1.234",
        "S$1.234": "S$1.234",
        "HKD01.50": "HKD01.50",
        "HKD1.234": "HKD1.234",
        "HK$1.234": "HK$1.234",
        "AUD01.50": "AUD01.50",
        "AUD1.234": "AUD1.234",
        "A$1.234": "A$1.234",
        "NZD01.50": "NZD01.50",
        "NZD1.234": "NZD1.234",
        "NZ$1.234": "NZ$1.234",
        "BND01.50": "BND01.50",
        "BND1.234": "BND1.234",
        "B$1.234": "B$1.234",
        "$1.87": "$1.87",
        "+USD 5": "positibong limang dolyar ng Estados Unidos",
        "$1.50": "$1.50",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert TagalogTextNormalizer()("Halaga: ₱65.50.") == (
        "halaga animnapu't limang piso at limampung sentimo"
    )
    assert TagalogTextNormalizer()("Bayad: CAD 1.87.") == (
        "bayad isang dolyar ng Canada at walumpu't pitong sentimo"
    )
    assert TagalogTextNormalizer()("Bayad: USD 1.87.") == (
        "bayad isang dolyar ng Estados Unidos at walumpu't pitong sentimo"
    )
    assert TagalogTextNormalizer()("Bayad: S$2.05.") == (
        "bayad dalawang dolyar ng Singapore at limang sentimo"
    )
    assert TagalogTextNormalizer()("Bayad: HK$2.05.") == (
        "bayad dalawang dolyar ng Hong Kong at limang sentimo"
    )
    assert TagalogTextNormalizer()("Bayad: A$2.05.") == (
        "bayad dalawang dolyar ng Australya at limang sentimo"
    )
    assert TagalogTextNormalizer()("Bayad: NZ$2.05.") == (
        "bayad dalawang dolyar ng New Zealand at limang sentimo"
    )
    assert TagalogTextNormalizer()("Bayad: B$2.05.") == (
        "bayad dalawang dolyar ng Brunei at limang sentimo"
    )


def test_tagalog_scientific_notation_preserves_mantissa_and_exponent():
    """Read scientific notation using sourced power-of-ten terminology."""
    from hyperion.text_norm.tagalog_number_normalizer import (
        TagalogDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.tagalog_text_normalizer import TagalogTextNormalizer

    normalize = TagalogDigitsToWordsNumberNormalizer()
    cases = {
        "2.997925 x 10^8": (
            "dalawa punto siyam siyam pito siyam dalawa lima "
            "pinarami ng sampu sa kapangyarihan ng walo"
        ),
        "1.06×10^-10": (
            "isa punto sero anim pinarami ng sampu sa kapangyarihan "
            "ng negatibong sampu"
        ),
        "-2.5e+3": (
            "negatibong dalawa punto lima pinarami ng sampu sa "
            "kapangyarihan ng positibong tatlo"
        ),
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "2.5e1000000000000",
        "2.5x12^3",
        "PHP 2.5e3%",
        "CAD 2.5e3%",
        "2.5e3% USD",
        "01e2%",
        "2.5e",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    scientific_percentages = {
        "2.5e3%": (
            "dalawa punto lima pinarami ng sampu sa kapangyarihan ng tatlo "
            "porsiyento"
        ),
        "-2.5e+3%": (
            "negatibong dalawa punto lima pinarami ng sampu sa kapangyarihan "
            "ng positibong tatlo porsiyento"
        ),
        "+2.5×10^-3%": (
            "positibong dalawa punto lima pinarami ng sampu sa kapangyarihan "
            "ng negatibong tatlo porsiyento"
        ),
    }
    text_normalize = TagalogTextNormalizer()
    for source, expected in scientific_percentages.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source

    assert TagalogTextNormalizer()("Sukat: 2.5e3.") == (
        "sukat dalawa punto lima pinarami ng sampu sa kapangyarihan ng tatlo"
    )


def test_basic_normalizer_can_remove_diacritics_and_latin_special_letters():
    normalize = BasicTextNormalizer(remove_diacritics=True)

    assert (
        normalize("Crème brûlée, smørrebrød, Straße")
        == "creme brulee smorrebrod strasse"
    )


def test_basic_normalizer_splits_grapheme_clusters():
    normalize = BasicTextNormalizer(
        remove_punctuation=False, remove_symbols=False, split_chars=True
    )

    assert normalize("é🙂") == "é 🙂"


def test_basic_normalizer_can_keep_selected_symbols():
    normalize = BasicTextNormalizer()

    assert normalize._normalize_unicode_text("$12.50", keep=".$") == "$12.50"


def test_spanish_normalizer_preserves_accents_and_numeric_forms():
    normalize = SpanishTextNormalizer()

    assert normalize("¡Árboles! tengo 21 años.") == "árboles tengo veintiuno años"
    assert normalize("un millardo") == "mil millones"
    assert normalize("un libro") == "un libro"
    assert normalize("dos billones") == "dos billones"


def test_spanish_locale_qualifies_us_dollars_in_ecuador_and_el_salvador():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    for locale in ("spa-ecu", "es-EC", "spa-slv", "es-SV"):
        normalize = SpanishDigitsToWordsNumberNormalizer(dialect=locale)
        assert normalize("$1") == "un dólar estadounidense"
        assert normalize("$5") == "cinco dólares estadounidenses"
        assert (
            normalize("$5.50") == "cinco dólares estadounidenses con cincuenta centavos"
        )
        assert (
            normalize("$5,50") == "cinco dólares estadounidenses con cincuenta centavos"
        )

    assert SpanishDigitsToWordsNumberNormalizer()("$5") == "$5"
    assert SpanishTextNormalizer(dialect="spa-ecu")("Precio: $5.") == (
        "precio cinco dólares estadounidenses"
    )
    assert SpanishTextNormalizer(dialect="es-SV")("Precio: $5,50.") == (
        "precio cinco dólares estadounidenses con cincuenta centavos"
    )


def test_spanish_normalizer_supports_canadian_dollars_and_locale_symbol():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    assert normalize("CAD 1; CAD 0.05; −CAD 2.75") == (
        "un dólar canadiense; cinco centavos de dólar canadiense; "
        "menos dos dólares canadienses con setenta y cinco centavos"
    )
    for locale in ("spa-can", "es-CA"):
        normalize = SpanishDigitsToWordsNumberNormalizer(dialect=locale)
        assert normalize("$1 $5.50") == (
            "un dólar canadiense cinco dólares canadienses con cincuenta centavos"
        )
    assert normalize("CA$1 CA$5.50 2.75 CA$") == (
        "un dólar canadiense cinco dólares canadienses con cincuenta centavos "
        "dos dólares canadienses con setenta y cinco centavos"
    )
    assert normalize("CA$1.234") == "CA$1.234"
    assert SpanishDigitsToWordsNumberNormalizer()("$5") == "$5"
    assert SpanishTextNormalizer(dialect="spa-can")("Precio: $5.50.") == (
        "precio cinco dólares canadienses con cincuenta centavos"
    )


def test_spanish_uruguay_locale_resolves_dollar_symbol_to_uyu():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    for locale in ("spa-ury", "es-UY"):
        normalize = SpanishDigitsToWordsNumberNormalizer(dialect=locale)
        assert normalize("$1,50; $5") == (
            "un peso uruguayo con cincuenta centésimos; cinco pesos uruguayos"
        )
    assert SpanishDigitsToWordsNumberNormalizer()("$1,50") == "$1,50"


def test_spanish_paraguayan_guarani_sign_uses_pyg_renderer():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    assert normalize("₲1 ₲1000") == ("un guaraní paraguayo mil guaraníes paraguayos")
    assert normalize("₲1,50") == "₲1,50"


def test_spanish_bs_symbol_requires_locale_and_resolves_by_country():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    bolivian = "un boliviano con cincuenta centavos; cinco bolivianos"
    venezuelan = (
        "un bolívar venezolano con cincuenta céntimos; cinco bolívares venezolanos"
    )
    for locale in ("spa-bol", "es-BO"):
        assert (
            SpanishDigitsToWordsNumberNormalizer(dialect=locale)("Bs 1,50; 5 Bs")
            == bolivian
        )
    for locale in ("spa-ven", "es-VE"):
        assert (
            SpanishDigitsToWordsNumberNormalizer(dialect=locale)("Bs 1,50; 5 Bs")
            == venezuelan
        )
    assert SpanishDigitsToWordsNumberNormalizer()("Bs 1,50; 5 Bs") == ("Bs 1,50; 5 Bs")


def test_spanish_usd_amounts_render_cents_and_preserve_unsupported_precision():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1,00": "un dólar estadounidense",
        "USD 1.01": "un dólar estadounidense con un centavo",
        "USD 0,05": "cinco centavos de dólar estadounidense",
        "−USD 1,50": "menos un dólar estadounidense con cincuenta centavos",
        "+USD 1,50": "más un dólar estadounidense con cincuenta centavos",
        "USD 1,234.50": (
            "mil doscientos treinta y cuatro dólares estadounidenses con "
            "cincuenta centavos"
        ),
        "USD 12,345.67": (
            "doce mil trescientos cuarenta y cinco dólares estadounidenses con "
            "sesenta y siete centavos"
        ),
        "USD 1.234": "USD 1.234",
        "USD 1,500": "USD 1,500",
        "USD 1.500": "USD 1.500",
        "USD 1.2345": "USD 1.2345",
        "USD 01,50": "USD 01,50",
        "USD 0,00": "cero dólares estadounidenses",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_spanish_normalizer_verbalizes_multiple_cardinal_integers():
    normalize = SpanishTextNormalizer()

    assert normalize("Tengo 21, 101, 1001 y 1000000.") == (
        "tengo veintiuno ciento uno mil uno y un millón"
    )


def test_spanish_normalizer_normalizes_supported_and_preserves_unsupported_numbers():
    normalize = SpanishTextNormalizer()

    assert normalize("-12, 1.25, 2024-01-02, 12:30, $50 and 1 234") == (
        "menos doce uno coma dos cinco 2024-01-02 12:30 $50 and mil "
        "doscientos treinta y cuatro"
    )
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    digits_to_words = SpanishDigitsToWordsNumberNormalizer()
    assert digits_to_words("1.234.56") == "1.234.56"
    assert digits_to_words("1.234,56") == (
        "mil doscientos treinta y cuatro coma cinco seis"
    )


def test_spanish_cardinals_match_upstream_number_word_examples():
    # Independent reference vectors from num2words/tests/test_es.py and lang_ES.py.
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "cero",
        "1": "uno",
        "16": "dieciséis",
        "21": "veintiuno",
        "31": "treinta y uno",
        "100": "cien",
        "101": "ciento uno",
        "1000": "mil",
        "1001": "mil uno",
        "1000000": "un millón",
        "4000000": "cuatro millones",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000000") == "1000000000000"


def test_spanish_digits_to_words_supports_scaled_explicit_currency_amounts():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "1 millón EUR": "un millón de euros",
        "2 millones de euros": "dos millones de euros",
        "3,5 millones EUR": "tres coma cinco millones de euros",
        "1,5 millones de USD": ("uno coma cinco millones de dólares estadounidenses"),
        "1,00 millón EUR": "uno coma cero cero millón de euros",
        "21 millones MXN": "veintiún millones de pesos mexicanos",
        "−2 millones de EUR": "menos dos millones de euros",
        "+2 millones EUR": "más dos millones de euros",
        "1.000 millones de EUR": "mil millones de euros",
        "1 mil millones EUR": "mil millones de euros",
        "2 mil millones de EUR": "dos mil millones de euros",
        "3,5 mil millones USD": (
            "tres coma cinco mil millones de dólares estadounidenses"
        ),
        "999 mil millones EUR": "novecientos noventa y nueve mil millones de euros",
        "1,00 mil millones EUR": "uno coma cero cero mil millones de euros",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "1 millones EUR",  # Incorrect singular/plural agreement.
        "2 millón EUR",  # Incorrect singular/plural agreement.
        "01 millones EUR",  # Leading zero may indicate an identifier.
        "1,234 millones EUR",  # Unsupported coefficient precision.
        "1000 mil millones EUR",  # Coefficient exceeds the supported range.
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert SpanishTextNormalizer()("El presupuesto: 3,5 millones EUR") == (
        "el presupuesto tres coma cinco millones de euros"
    )


def test_spanish_positive_signs_are_preserved_for_marked_currency_amounts():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    normalize = SpanishDigitsToWordsNumberNormalizer()
    examples = {
        "+EUR 1,50": "más un euro con cincuenta céntimos",
        "MXN +1.50": "más un peso mexicano con cincuenta centavos",
        "+ARS 1.50": "más un peso argentino con cincuenta centavos",
        "+XAF 2": "más dos francos CFA de África Central",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert SpanishDigitsToWordsNumberNormalizer(dialect="spa-ecu")("+$1.50") == (
        "más un dólar estadounidense con cincuenta centavos"
    )
    assert SpanishDigitsToWordsNumberNormalizer(dialect="spa-mex")("+$1.50") == (
        "más un peso mexicano con cincuenta centavos"
    )

    for unsupported in ("+-MXN 1.00", "+MXN +1.00", "+MXN 01.00"):
        assert normalize(unsupported) == unsupported, unsupported


def test_spanish_xaf_amounts_use_central_african_cfa_names():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )

    # CLDR 49 gives the Spanish XAF forms ``franco CFA de África Central``
    # and ``francos CFA de África Central`` and assigns XAF zero minor digits.
    normalize = SpanishDigitsToWordsNumberNormalizer()
    assert normalize("XAF 1") == "un franco CFA de África Central"
    assert normalize("2 XAF") == "dos francos CFA de África Central"
    assert normalize("0 XAF") == "cero francos CFA de África Central"
    assert normalize("XAF 1,50") == "XAF 1,50"
    assert SpanishTextNormalizer(dialect="spa-gnq")("Presupuesto: XAF 2.") == (
        "presupuesto dos francos cfa de áfrica central"
    )


def test_spanish_normalizer_preserves_unreviewed_words():
    normalize = SpanishTextNormalizer()

    assert normalize("Ehhh, yo... mmmmm, no sé.") == "ehhh yo mmmmm no sé"


def test_french_normalizer_verbalizes_numbers_and_preserves_accents():
    normalize = FrenchTextNormalizer()

    assert normalize("J'ai 21, 71, 1001 et 1000000.") == (
        "j'ai vingt et un soixante et onze mille un et un million"
    )
    assert normalize("Il a septante-deux ans.") == "il a soixante douze ans"
    assert normalize("Elle a nonante et un ans.") == "elle a quatre vingt onze ans"
    assert normalize("cent-trois") == "cent trois"
    assert normalize("un chat") == "un chat"


def test_french_normalizer_preserves_unreviewed_words():
    normalize = FrenchTextNormalizer()

    assert normalize("Euuuh, je pense.") == "euuuh je pense"


def test_french_cardinals_match_upstream_and_oqlf_examples():
    # Vectors use num2words/tests/test_fr.py; 71 follows the OQLF reference.
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zéro",
        "1": "un",
        "16": "seize",
        "21": "vingt et un",
        "31": "trente et un",
        "70": "soixante-dix",
        "71": "soixante et onze",
        "80": "quatre-vingts",
        "81": "quatre-vingt-un",
        "100": "cent",
        "101": "cent un",
        "1000": "mille",
        "1000000": "un million",
        "1000000000": "un milliard",
        "3200000000": "trois milliards deux cents millions",
        "999999999999": (
            "neuf cent quatre-vingt-dix-neuf milliards "
            "neuf cent quatre-vingt-dix-neuf millions "
            "neuf cent quatre-vingt-dix-neuf mille "
            "neuf cent quatre-vingt-dix-neuf"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000000") == "1000000000000"
    assert FrenchTextNormalizer()("3 200 000 000") == (
        "trois milliards deux cents millions"
    )


def test_french_ordinal_abbreviations_follow_academie_and_oqlf_rules():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "1er": "premier",
        "1re": "première",
        "1ers": "premiers",
        "1res": "premières",
        "2d": "second",
        "2de": "seconde",
        "2ds": "seconds",
        "2des": "secondes",
        "2e": "deuxième",
        "2es": "deuxièmes",
        "3e": "troisième",
        "5e": "cinquième",
        "17e": "dix-septième",
        "21e": "vingt et unième",
        "71e": "soixante et onzième",
        "80e": "quatre-vingtième",
        "81e": "quatre-vingt-unième",
        "99e": "quatre-vingt-dix-neuvième",
        "100e": "centième",
        "1000e": "millième",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words

    assert FrenchTextNormalizer()("La 1re et la 2e place.") == (
        "la première et la deuxième place"
    )
    for unsupported in ("1e", "01er", "101e", "3ème", "1º"):
        assert normalize(unsupported) == unsupported


def test_french_scientific_notation_is_spoken_and_invalid_forms_are_preserved():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "5×10^4": "cinq fois dix puissance quatre",
        "7×10^-7": "sept fois dix puissance moins sept",
        "2,43×10^13": "deux virgule quarante-trois fois dix puissance treize",
        "+3e+2": "plus trois fois dix puissance plus deux",
        "1,05e-3": "un virgule zéro cinq fois dix puissance moins trois",
        "5e2%": "cinq fois dix puissance deux pour cent",
        "−1,5e2%": "moins un virgule cinq fois dix puissance deux pour cent",
        "+3e+2%": "plus trois fois dix puissance plus deux pour cent",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words
        assert FrenchTextNormalizer()(numeral) == words.replace("-", " ")

    for unsupported in (
        "5e4,2",
        "3e9999999999999",
        "$5e2",
        "CHF 5e2%",
        "USD 5e2%",
    ):
        assert normalize(unsupported) == unsupported
        assert FrenchTextNormalizer()(unsupported) == unsupported.lower()


def test_french_digits_to_words_supports_explicit_swiss_franc_amounts():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "CHF 1": "un franc suisse",
        "CHF 2": "deux francs suisses",
        "CHF 1,50": "un franc suisse et cinquante centimes",
        "CHF 1.50": "un franc suisse et cinquante centimes",
        "CHF +1": "plus un franc suisse",
        "-CHF 0,05": "moins cinq centimes de franc suisse",
        "CHF 1 000,01": "mille francs suisses et un centime",
        "1,99 CHF": "un franc suisse et quatre-vingt-dix-neuf centimes",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "CHF 1.234",  # Neither three decimal places nor valid French grouping.
        "CHF 1,234",  # Unsupported fractional precision.
        "CHF 01,50",
        "CHF 1,23,45",
        "fr. 1.99",  # Abbreviation alone does not identify CHF reliably.
        "$1.50",
        "USD 1.50",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert FrenchTextNormalizer()("Prix: CHF 1.50") == (
        "prix un franc suisse et cinquante centimes"
    )


def test_french_explicit_currency_amounts_accept_unary_positive_signs():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "+€1,50": "plus un euro et cinquante centimes",
        "EUR +2": "plus deux euros",
        "+CAD 1,25": "plus un dollar canadien et vingt-cinq cents",
        "CAD +1": "plus un dollar canadien",
        "+CHF 1,50": "plus un franc suisse et cinquante centimes",
        "+MAD 2,50": "plus deux dirhams marocains et cinquante centimes",
        "+2 millions EUR": "plus deux millions d'euros",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "+-CHF 1",
        "+CAD +1",
        "+MAD 01,50",
        "EUR 1+2",
        "1+2 EUR",
        "1 million EUR + 2",
        "EUR 1 million + 2",
        "€1 million +2",
    ):
        assert normalize(unsupported) == unsupported, unsupported


def test_french_digits_to_words_supports_explicit_moroccan_dirham_amounts():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "MAD 0": "zéro dirham marocain",
        "MAD 1": "un dirham marocain",
        "MAD 2": "deux dirhams marocains",
        "MAD 2,50": "deux dirhams marocains et cinquante centimes",
        "MAD +1": "plus un dirham marocain",
        "MAD 0,01": "un centime de dirham marocain",
        "−MAD 1,01": "moins un dirham marocain et un centime",
        "MAD 1 000,01": "mille dirhams marocains et un centime",
        "1,99 MAD": "un dirham marocain et quatre-vingt-dix-neuf centimes",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "MAD 1,234",  # Unsupported precision.
        "MAD 01,50",  # Leading zero may indicate an identifier.
        "MAD 1,23,45",
        "XOF 1,50",  # Other regional currencies remain whole-unit only.
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert FrenchTextNormalizer()("Prix: MAD 1,50") == (
        "prix un dirham marocain et cinquante centimes"
    )


def test_french_digits_to_words_supports_explicit_mauritian_rupee_amounts():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "MUR 0": "zéro roupie mauricienne",
        "MUR 1": "une roupie mauricienne",
        "MUR 2": "deux roupies mauriciennes",
        "MUR 2,50": "deux roupies mauriciennes et cinquante cents",
        "MUR +1": "plus une roupie mauricienne",
        "MUR 0,01": "un cent de roupie mauricienne",
        "−MUR 1,01": "moins une roupie mauricienne et un cent",
        "MUR 1 000,01": "mille roupies mauriciennes et un cent",
        "1,99 MUR": "une roupie mauricienne et quatre-vingt-dix-neuf cents",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "MUR 1,234",  # Unsupported precision.
        "MUR 01,50",  # Leading zero may indicate an identifier.
        "MUR 1,23,45",
        "XOF 1,50",  # Other regional currencies remain whole-unit only.
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert FrenchTextNormalizer()("Prix: MUR 1,50") == (
        "prix une roupie mauricienne et cinquante cents"
    )


def test_french_digits_to_words_supports_us_dollar_and_sterling_amounts():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.french_text_normalizer import FrenchTextNormalizer

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1": "un dollar des États-Unis",
        "USD 2,50": "deux dollars des États-Unis et cinquante cents",
        "USD 0,01": "un cent de dollar des États-Unis",
        "−USD 1,01": "moins un dollar des États-Unis et un cent",
        "USD +1": "plus un dollar des États-Unis",
        "GBP 0": "zéro livre sterling",
        "GBP 1": "une livre sterling",
        "GBP 2,50": "deux livres sterling cinquante pence",
        "GBP 0,01": "un penny de livre sterling",
        "-GBP 1,01": "moins une livre sterling un penny",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "USD 1,234",
        "USD 01,50",
        "$1,50",
        "GBP 1,234",
        "GBP 01,50",
        "£1,50",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert FrenchTextNormalizer()("Budget: USD 2,50 and GBP 1") == (
        "budget deux dollars des états unis et cinquante cents "
        "and une livre sterling"
    )


def test_french_digits_to_words_supports_scaled_euro_amounts():
    from hyperion.text_norm.french_number_normalizer import (
        FrenchDigitsToWordsNumberNormalizer,
    )

    normalize = FrenchDigitsToWordsNumberNormalizer()
    examples = {
        "1 million EUR": "un million d'euros",
        "2 millions d'euros": "deux millions d'euros",
        "1,5 million €": "un virgule cinq million d'euros",
        "3,5 millions EUR": "trois virgule cinq millions d'euros",
        "−2 milliards EUR": "moins deux milliards d'euros",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "2 million EUR",  # Incorrect singular agreement.
        "1 millions EUR",  # Incorrect plural agreement.
        "01 millions EUR",  # Leading zero may indicate an identifier.
        "1,234 millions EUR",  # Unsupported precision.
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert FrenchTextNormalizer()("Budget : 3,5 millions EUR") == (
        "budget trois virgule cinq millions d'euros"
    )


def test_european_number_normalizers_read_scientific_notation():
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.dutch_text_normalizer import DutchTextNormalizer
    from hyperion.text_norm.german_number_normalizer import (
        GermanDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.german_text_normalizer import GermanTextNormalizer
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.italian_text_normalizer import ItalianTextNormalizer
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.portuguese_text_normalizer import PortugueseTextNormalizer
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer

    normalizers = {
        "es": SpanishDigitsToWordsNumberNormalizer(),
        "de": GermanDigitsToWordsNumberNormalizer(),
        "it": ItalianDigitsToWordsNumberNormalizer(),
        "pt": PortugueseDigitsToWordsNumberNormalizer(),
        "nl": DutchDigitsToWordsNumberNormalizer(),
    }
    text_normalizers = {
        "es": SpanishTextNormalizer(),
        "de": GermanTextNormalizer(),
        "it": ItalianTextNormalizer(),
        "pt": PortugueseTextNormalizer(),
        "nl": DutchTextNormalizer(),
    }
    expected = {
        "es": (
            "cinco por diez elevado a cuatro",
            "siete por diez elevado a menos siete",
            "dos coma cuatro tres por diez elevado a trece",
            "más tres por diez elevado a más dos",
            "uno coma cero cinco por diez elevado a menos tres",
        ),
        "de": (
            "fünf mal zehn hoch vier",
            "sieben mal zehn hoch minus sieben",
            "zwei komma dreiundvierzig mal zehn hoch dreizehn",
            "plus drei mal zehn hoch plus zwei",
            "eins komma null fünf mal zehn hoch minus drei",
        ),
        "it": (
            "cinque per dieci elevato a quattro",
            "sette per dieci elevato a meno sette",
            "due virgola quarantatré per dieci elevato a tredici",
            "più tre per dieci elevato a più due",
            "uno virgola zero cinque per dieci elevato a meno tre",
        ),
        "pt": (
            "cinco vezes dez elevado a quatro",
            "sete vezes dez elevado a menos sete",
            "dois vírgula quarenta e três vezes dez elevado a treze",
            "mais três vezes dez elevado a mais dois",
            "um vírgula zero cinco vezes dez elevado a menos três",
        ),
        "nl": (
            "vijf maal tien tot de macht vier",
            "zeven maal tien tot de macht min zeven",
            "twee komma drieënveertig maal tien tot de macht dertien",
            "plus drie maal tien tot de macht plus twee",
            "een komma nul vijf maal tien tot de macht min drie",
        ),
    }
    inputs = ("5×10^4", "7×10^-7", "2,43×10^13", "+3e+2", "1,05e-3")
    for language, normalizer in normalizers.items():
        assert tuple(normalizer(token) for token in inputs) == expected[language]
        assert (
            tuple(text_normalizers[language](token) for token in inputs)
            == expected[language]
        )
        if language == "nl":
            # Dutch ``5e`` is an attested ordinal abbreviation (``vijfde``),
            # so it is not an unambiguously malformed scientific literal.
            assert normalizer("5e") == "vijfde"
        else:
            assert normalizer("5e") == "5e"
        for unsupported in ("5e4,2", "3e1000000000000", "$5e2"):
            assert normalizer(unsupported) == unsupported
            assert text_normalizers[language](unsupported) == unsupported
        if language == "de":
            assert normalizer("5e2%") == "fünf mal zehn hoch zwei Prozent"
            assert text_normalizers[language]("5e2%") == (
                "fünf mal zehn hoch zwei prozent"
            )
        elif language == "es":
            assert normalizer("5e2%") == "cinco por diez elevado a dos por ciento"
            assert text_normalizers[language]("5e2%") == (
                "cinco por diez elevado a dos por ciento"
            )
        elif language == "it":
            assert normalizer("5e2%") == ("cinque per dieci elevato a due per cento")
            assert text_normalizers[language]("5e2%") == (
                "cinque per dieci elevato a due per cento"
            )
        elif language == "pt":
            assert normalizer("5e2%") == ("cinco vezes dez elevado a dois por cento")
            assert text_normalizers[language]("5e2%") == (
                "cinco vezes dez elevado a dois por cento"
            )
        elif language == "nl":
            assert normalizer("5e2%") == ("vijf maal tien tot de macht twee procent")
            assert text_normalizers[language]("5e2%") == (
                "vijf maal tien tot de macht twee procent"
            )
        else:
            assert normalizer("5e2%") == "5e2%"
            assert text_normalizers[language]("5e2%") == "5e2%"

    assert normalizers["es"]("2.43e13") == expected["es"][2]
    assert normalizers["es"]("1,234e2") == "1,234e2"


def test_spanish_scientific_percentages_preserve_unsupported_currency_forms():
    from hyperion.text_norm.spanish_number_normalizer import (
        SpanishDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.spanish_text_normalizer import SpanishTextNormalizer

    normalize = SpanishDigitsToWordsNumberNormalizer()
    text_normalize = SpanishTextNormalizer()
    examples = {
        "5e2%": "cinco por diez elevado a dos por ciento",
        "−1,5e2%": "menos uno coma cinco por diez elevado a dos por ciento",
        "5×10^-2%": "cinco por diez elevado a menos dos por ciento",
        "+3e+2%": "más tres por diez elevado a más dos por ciento",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert text_normalize(source) == expected, source

    for unsupported in ("EUR 5e2%", "USD 5e2%", "1,234e2%", "5e1000000000000%"):
        assert normalize(unsupported) == unsupported, unsupported
        assert text_normalize(unsupported) == unsupported.lower(), unsupported


def test_german_normalizer_verbalizes_numbers_and_preserves_umlauts():
    normalize = GermanTextNormalizer()

    # Source text is lowercased before number conversion; German capitalization
    # generated by the number renderer is preserved afterward.
    assert normalize("Ich habe 21, 100, 1000 und 1000000 Äpfel.") == (
        "ich habe einundzwanzig einhundert eintausend und eine Million äpfel"
    )
    assert normalize("hundert") == "einhundert"


def test_german_normalizer_normalizes_supported_and_preserves_unsupported_numbers():
    normalize = GermanTextNormalizer()

    assert normalize("-12, 1.25, 2024-01-02, 12:30, €50 und 1 234") == (
        "minus zwölf 1.25 2024-01-02 12:30 fünfzig Euro und "
        "eintausendzweihundertvierunddreißig"
    )
    assert normalize("+5 und +2,5%") == "plus fünf und plus zwei komma fünf prozent"
    assert normalize("2 +3") == "2 +3"


def test_german_cardinals_match_upstream_number_word_examples():
    # Independent reference vectors from num2words/tests/test_de.py and lang_DE.py.
    from hyperion.text_norm.german_number_normalizer import (
        GermanDigitsToWordsNumberNormalizer,
    )

    normalize = GermanDigitsToWordsNumberNormalizer()
    examples = {
        "0": "null",
        "1": "eins",
        "11": "elf",
        "21": "einundzwanzig",
        "100": "einhundert",
        "1000": "eintausend",
        "1000000": "eine Million",
        "1000000000": "eine Milliarde",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000000") == "1000000000000"


def test_german_normalizer_preserves_unreviewed_words():
    normalize = GermanTextNormalizer()

    assert normalize("Äääähm, genau.") == "äääähm genau"


def test_german_digits_to_words_supports_explicit_swiss_franc_amounts():
    from hyperion.text_norm.german_number_normalizer import (
        GermanDigitsToWordsNumberNormalizer,
    )

    normalize = GermanDigitsToWordsNumberNormalizer()
    examples = {
        "CHF 1": "ein Schweizer Franken",
        "CHF 2": "zwei Schweizer Franken",
        "CHF 1,50": "ein Schweizer Franken und fünfzig Rappen",
        "CHF 1.50": "ein Schweizer Franken und fünfzig Rappen",
        "CHF +1": "plus ein Schweizer Franken",
        "+CHF 2,50": "plus zwei Schweizer Franken und fünfzig Rappen",
        "-CHF 0,05": "minus fünf Rappen",
        "CHF 1.234,50": (
            "eintausendzweihundertvierunddreißig Schweizer Franken und fünfzig Rappen"
        ),
        "1,99 CHF": "ein Schweizer Franken und neunundneunzig Rappen",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "CHF 1.234",  # Ambiguous German grouping versus unsupported Swiss precision.
        "CHF 1,234",  # Unsupported fractional precision.
        "CHF 01,50",
        "CHF 1,23,45",
        "Fr. 1.50",  # Abbreviation alone is not an unambiguous currency code.
        "$1.50",
        "USD 1.50",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert GermanTextNormalizer()("Preis: CHF 1.50") == (
        "preis ein schweizer franken und fünfzig rappen"
    )
    assert GermanTextNormalizer()("Wert: +€2,50") == (
        "wert plus zwei euro und fünfzig cent"
    )


def test_german_digits_to_words_supports_scientific_currency_amounts():
    from hyperion.text_norm.german_number_normalizer import (
        GermanDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.german_text_normalizer import GermanTextNormalizer

    normalize = GermanDigitsToWordsNumberNormalizer()
    examples = {
        "EUR 1e2": "eins mal zehn hoch zwei Euro",
        "1,5×10^-3 EUR": "eins komma fünf mal zehn hoch minus drei Euro",
        "−CHF 2e4": "minus zwei mal zehn hoch vier Schweizer Franken",
        "N$ 3e2": "drei mal zehn hoch zwei Namibia-Dollar",
        "4e2 NAD": "vier mal zehn hoch zwei Namibia-Dollar",
        "ZAR +5e2": "plus fünf mal zehn hoch zwei Rand",
        "5e2%": "fünf mal zehn hoch zwei Prozent",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "CHF 01e2",  # Leading zero may indicate an identifier.
        "USD 1e2",  # No German-language currency renderer is configured for USD.
        "EUR 1e2%",  # Currency and percentage attachments are ambiguous together.
        "EUR 1e1000000000000",  # Exponent exceeds the validated cardinal range.
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert GermanTextNormalizer()("Betrag: EUR 1e2") == (
        "betrag eins mal zehn hoch zwei euro"
    )


def test_german_digits_to_words_supports_scaled_explicit_euro_amounts():
    from hyperion.text_norm.german_number_normalizer import (
        GermanDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.german_text_normalizer import GermanTextNormalizer

    normalize = GermanDigitsToWordsNumberNormalizer()
    examples = {
        "1,8 Millionen Euro": "eine Million achthunderttausend Euro",
        "EUR 1,5 Millionen": "eine Million fünfhunderttausend Euro",
        "+€ 0,5 Millionen": "plus fünfhunderttausend Euro",
        "1 Milliarde EUR": "eine Milliarde Euro",
        "2 Milliarden €": "zwei Milliarden Euro",
        "−0,8 Millionen EUR": "minus achthunderttausend Euro",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "1,5 Million EUR",  # Singular/plural scale mismatch.
        "1,1234567 Millionen EUR",  # Not a whole-Euro amount.
        "1,8 Millionen",  # No unambiguous EUR identifier.
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert GermanTextNormalizer()("Betrag: 1,8 Millionen Euro") == (
        "betrag eine million achthunderttausend euro"
    )


def test_italian_cardinals_match_upstream_number_word_examples():
    # Independent vectors from num2words/tests/test_it.py.
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianDigitsToWordsNumberNormalizer,
    )

    normalize = ItalianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zero",
        "1": "uno",
        "11": "undici",
        "21": "ventuno",
        "31": "trentuno",
        "100": "cento",
        "101": "centouno",
        "108": "centotto",
        "111": "centoundici",
        "1000": "mille",
        "1001": "milleuno",
        "1000000": "un milione",
        "3000000": "tre milioni",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000") == "un miliardo"


def test_italian_text_normalizer_preserves_non_cardinal_expressions():
    normalize = ItalianTextNormalizer()

    assert normalize("Ho 21 anni; prezzo: €12,50 e il 3.14") == (
        "ho ventuno anni prezzo dodici euro e cinquanta centesimi e il 3.14"
    )
    # The forward parser accepts targeted accentless numeric spellings such
    # as ``ventitre`` and canonicalizes them to the renderer's spelling.
    assert normalize("Ventitre studenti, ventitré anni.") == (
        "ventitré studenti ventitré anni"
    )
    assert normalize("due milioni e centomila abitanti") == (
        "due milioni centomila abitanti"
    )
    assert normalize("uno studente e due libri") == "uno studente e due libri"
    assert normalize("due milioni, cinque") == "due milioni cinque"


def test_italian_digits_to_words_supports_explicit_swiss_franc_amounts():
    from hyperion.text_norm.italian_number_normalizer import (
        ItalianDigitsToWordsNumberNormalizer,
    )

    normalize = ItalianDigitsToWordsNumberNormalizer()
    # The Swiss Federal Chancellery's Italian style guide gives CHF 400, the
    # written form “12.50 franchi”, and the terms franco svizzero/centesimi.
    examples = {
        "CHF 1": "un franco svizzero",
        "CHF 400": "quattrocento franchi svizzeri",
        "CHF 12.50": "dodici franchi svizzeri e cinquanta centesimi",
        "CHF 12,50": "dodici franchi svizzeri e cinquanta centesimi",
        "-CHF 1,01": "meno un franco svizzero e un centesimo",
        "+CHF 1,01": "più un franco svizzero e un centesimo",
        "CHF 0,50": "cinquanta centesimi di franco svizzero",
        "1 000 CHF": "mille franchi svizzeri",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "CHF 1.234",  # one dot plus three digits is locale-ambiguous
        "CHF 1,234",  # unsupported fractional precision
        "CHF 01,50",
        "CHF 1,23,45",
        "$12",
        "USD 12",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert ItalianTextNormalizer()("Prezzo: CHF 12.50") == (
        "prezzo dodici franchi svizzeri e cinquanta centesimi"
    )
    assert ItalianTextNormalizer()("Prezzo: +CHF 12,50") == (
        "prezzo più dodici franchi svizzeri e cinquanta centesimi"
    )


def test_dutch_cardinals_match_upstream_number_word_examples():
    # Independent vectors from num2words and the Dutch Academy number table.
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchDigitsToWordsNumberNormalizer,
    )

    normalize = DutchDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nul",
        "1": "een",
        "13": "dertien",
        "20": "twintig",
        "21": "eenentwintig",
        "22": "tweeëntwintig",
        "82": "tweeëntachtig",
        "100": "honderd",
        "101": "honderdeen",
        "1000": "duizend",
        "1001": "duizend een",
        "1013": "duizenddertien",
        "2000000": "twee miljoen",
    }
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchWordToDigitsNumberNormalizer,
    )

    assert normalize("1") == examples["1"]
    _assert_sourced_number_examples(
        normalize,
        {numeral: words for numeral, words in examples.items() if numeral != "1"},
    )
    assert DutchWordToDigitsNumberNormalizer()("een") == "een"
    assert normalize("1000000000") == "een miljard"


def test_dutch_text_normalizer_preserves_non_cardinal_expressions():
    normalize = DutchTextNormalizer()

    assert normalize("82, €12.50 en 2024-01-02") == "tweeëntachtig €12.50 en 2024-01-02"


def test_dutch_positive_signs_are_preserved_for_explicit_currency_amounts():
    from hyperion.text_norm.dutch_number_normalizer import (
        DutchDigitsToWordsNumberNormalizer,
    )

    normalize = DutchDigitsToWordsNumberNormalizer()
    examples = {
        "+EUR 1,50": "plus een euro en vijftig cent",
        "EUR +2": "plus twee euro",
        "+SRD 12,50": "plus twaalf Surinaamse dollar en vijftig cent",
        "+AWG 1,50": "plus een Arubaanse florin en vijftig cent",
        "+USD 2": "plus twee Amerikaanse dollars",
        "+XCG 2,50": "plus twee Caribische gulden en vijftig cent",
        "+€ 1,5 miljoen": "plus een miljoen vijfhonderdduizend euro",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("+-SRD 1,00", "+SRD +1,00", "+AWG 01,50"):
        assert normalize(unsupported) == unsupported, unsupported


def test_indonesian_cardinals_match_independent_number_examples():
    # Vectors from Indonesian Grammar and the DLI Indonesian course.
    from hyperion.text_norm.indonesian_number_normalizer import (
        IndonesianDigitsToWordsNumberNormalizer,
    )

    normalize = IndonesianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nol",
        "1": "satu",
        "11": "sebelas",
        "12": "dua belas",
        "20": "dua puluh",
        "21": "dua puluh satu",
        "100": "seratus",
        "101": "seratus satu",
        "1000": "seribu",
        "1001": "seribu satu",
        "342718": "tiga ratus empat puluh dua ribu tujuh ratus delapan belas",
        "1000000": "satu juta",
        "1000000000": "satu miliar",
        "100000000000": "seratus miliar",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000000") == "1000000000000"


def test_indonesian_digits_to_words_supports_locale_decimals_signs_and_percent():
    from hyperion.text_norm.indonesian_number_normalizer import (
        IndonesianDigitsToWordsNumberNormalizer,
    )

    normalize = IndonesianDigitsToWordsNumberNormalizer()
    examples = {
        "0,5": "nol koma lima",
        "1,3": "satu koma tiga",
        "15,75": "lima belas koma tujuh lima",
        "2,03": "dua koma nol tiga",
        "1.234,50": "seribu dua ratus tiga puluh empat koma lima nol",
        "-15,571": "negatif lima belas koma lima tujuh satu",
        "50%": "lima puluh persen",
        "-2,5%": "negatif dua koma lima persen",
        "+5": "positif lima",
        "+2,05": "positif dua koma nol lima",
        "+5%": "positif lima persen",
        "3,2 × 10^6": "tiga koma dua kali sepuluh pangkat enam",
        "+1e+2": "positif satu kali sepuluh pangkat positif dua",
        "1e-6": "satu kali sepuluh pangkat negatif enam",
        "2×10⁻³": "dua kali sepuluh pangkat negatif tiga",
        "ke-1": "pertama",
        "ke-7": "ketujuh",
        "ke-20": "kedua puluh",
        "ke-21": "kedua puluh satu",
        "ke-100": "keseratus",
        "ke-101": "ke-101",
        "ke-02": "ke-02",
        "1e-": "1e-",
        "3,2 × 10^": "3,2 × 10^",
        "2025-03-04": "2025-03-04",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert IndonesianTextNormalizer()("Hasilnya -2,05 dan 50%.") == (
        "hasilnya negatif dua koma nol lima dan lima puluh persen"
    )
    assert IndonesianTextNormalizer()("Nilai +5 dan +5%.") == (
        "nilai positif lima dan positif lima persen"
    )
    assert IndonesianTextNormalizer()("2 + 3 dan 2+3") == "2 + 3 dan 2+3"
    assert IndonesianTextNormalizer()("Peringkat ke-21.") == (
        "peringkat kedua puluh satu"
    )
    assert IndonesianTextNormalizer()("Peringkat ke-101 dan ke-02.") == (
        "peringkat ke-101 dan ke-02"
    )


def test_indonesian_text_normalizer_preserves_non_cardinal_expressions():
    normalize = IndonesianTextNormalizer()

    assert normalize("Sejuta orang hadir.") == "satu juta orang hadir"
    assert normalize("1000000 orang hadir.") == "satu juta orang hadir"
    assert normalize("Dua koma lima orang") == "dua koma lima orang"
    assert normalize("Penduduk 21.000,5; tanggal 2024-01-02") == (
        "penduduk dua puluh satu ribu koma lima tanggal 2024-01-02"
    )


def test_indonesian_digits_to_words_supports_explicit_idr_amounts():
    """Check IDR output against EYD V's rupiah-and-sen examples."""
    from hyperion.text_norm.indonesian_number_normalizer import (
        IndonesianDigitsToWordsNumberNormalizer,
    )

    normalize = IndonesianDigitsToWordsNumberNormalizer()
    cases = {
        "Rp0": "nol rupiah",
        "Rp1": "satu rupiah",
        "Rp1.000": "seribu rupiah",
        "Rp5.000,00": "lima ribu rupiah",
        "Rp900.500,50": "sembilan ratus ribu lima ratus rupiah lima puluh sen",
        "IDR 1.000,50": "seribu rupiah lima puluh sen",
        "0,01 IDR": "satu sen",
        "−Rp500,25": "minus lima ratus rupiah dua puluh lima sen",
        "+Rp1": "positif satu rupiah",
        "Rp+1,50": "positif satu rupiah lima puluh sen",
        "Rp001": "Rp001",
        "Rp1,234": "Rp1,234",
        "Rp1.000.000.000": "satu miliar rupiah",
        "IDR 1+2": "IDR 1+2",
        "IDR 1 - 2": "IDR 1 - 2",
        "1+2 IDR": "1+2 IDR",
        "Rp1 + 2": "Rp1 + 2",
        "$500,00": "$500,00",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    text_normalize = IndonesianTextNormalizer()
    assert text_normalize("Rp900.500,50") == cases["Rp900.500,50"]
    assert text_normalize("Rp1,234") == "rp1,234"


def test_malay_cardinals_match_university_of_malaya_examples():
    # Independent lexical and magnitude examples from Universiti Malaya.
    from hyperion.text_norm.malay_number_normalizer import (
        MalayDigitsToWordsNumberNormalizer,
    )

    normalize = MalayDigitsToWordsNumberNormalizer()
    examples = {
        "0": "sifar",
        "1": "satu",
        "11": "sebelas",
        "15": "lima belas",
        "20": "dua puluh",
        "50": "lima puluh",
        "100": "seratus",
        "500": "lima ratus",
        "1000": "seribu",
        "5000": "lima ribu",
        "1000000": "sejuta",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("1000000000") == "satu bilion"


def test_malay_digits_to_words_supports_explicit_myr_amounts():
    """Check MYR phrases against DBP money-amount guidance and examples."""
    from hyperion.text_norm.malay_number_normalizer import (
        MalayDigitsToWordsNumberNormalizer,
    )

    normalize = MalayDigitsToWordsNumberNormalizer()
    cases = {
        "RM0": "sifar ringgit",
        "RM1": "satu ringgit",
        "RM1.00": "satu ringgit",
        "RM1.50": "satu ringgit lima puluh sen",
        "RM20,000.50": "dua puluh ribu ringgit lima puluh sen",
        "MYR 1,234.5": "seribu dua ratus tiga puluh empat ringgit lima puluh sen",
        "1,234.50 MYR": "seribu dua ratus tiga puluh empat ringgit lima puluh sen",
        "BND2.50": "dua dolar brunei lima puluh sen",
        "B$3.05": "tiga dolar brunei lima sen",
        "SGD1.50": "satu dolar singapura lima puluh sen",
        "S$0.01": "S$0.01",
        "−RM2.05": "negatif dua ringgit lima sen",
        "+RM1": "positif satu ringgit",
        "+BND 2.05": "positif dua dolar brunei lima sen",
        "+SGD 1.50": "positif satu dolar singapura lima puluh sen",
        "+IDR 3.50": "positif tiga rupiah lima puluh sen",
        "RM01.50": "RM01.50",
        "RM1.234": "RM1.234",
        "RM1,00": "RM1,00",
        "RM1,000,000,000.00": "satu bilion ringgit",
        "RM 1 juta": "sejuta ringgit",
        "MYR 1.5 juta": "sejuta lima ratus ribu ringgit",
        "RM 1.2345 juta": "sejuta dua ratus tiga puluh empat ribu lima ratus ringgit",
        "RM 0.000000001 juta": "RM 0.000000001 juta",
        "IDR 1.25 ribu": "seribu dua ratus lima puluh rupiah",
        "2.25 juta BND": "dua juta dua ratus lima puluh ribu dolar brunei",
        "−SGD 1 bilion": "negatif satu bilion dolar singapura",
        "+RM 1 juta": "positif sejuta ringgit",
        "RM 1000 bilion": "RM 1000 bilion",
        "$1.50": "$1.50",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert MalayTextNormalizer()("Harga RM12.50, tarikh 2025-03-04") == (
        "harga dua belas ringgit lima puluh sen tarikh 2025-03-04"
    )
    assert MalayTextNormalizer()("BND2.50, S$3.05") == (
        "dua dolar brunei lima puluh sen tiga dolar singapura lima sen"
    )
    assert MalayTextNormalizer()("RM 1 juta, RM 1.5 juta") == (
        "sejuta ringgit sejuta lima ratus ribu ringgit"
    )


def test_malay_digits_to_words_supports_decimals_signs_and_percentages():
    """Check DBP decimal and percentage readings and Malay negative wording."""
    from hyperion.text_norm.malay_number_normalizer import (
        MalayDigitsToWordsNumberNormalizer,
    )

    normalize = MalayDigitsToWordsNumberNormalizer()
    cases = {
        "1.23": "satu perpuluhan dua puluh tiga",
        "1.23%": "satu perpuluhan dua puluh tiga peratus",
        "75%": "tujuh puluh lima peratus",
        "-3": "negatif tiga",
        "−0.05": "negatif sifar perpuluhan sifar lima",
        "1,234.50": "seribu dua ratus tiga puluh empat perpuluhan lima sifar",
        "1,23": "1,23",
        "01.2": "01.2",
        "2025-03-04": "2025-03-04",
        "1.234.5": "1.234.5",
        "+3": "+3",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert MalayTextNormalizer()("Nilai 1.23% dan -3") == (
        "nilai satu perpuluhan dua puluh tiga peratus dan negatif tiga"
    )


def test_malay_scientific_notation_preserves_the_exponent():
    from hyperion.text_norm.malay_number_normalizer import (
        MalayDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.malay_text_normalizer import MalayTextNormalizer

    normalize = MalayDigitsToWordsNumberNormalizer()
    examples = {
        "6.02e23": "enam perpuluhan sifar dua darab sepuluh kuasa dua puluh tiga",
        "6.02×10^23": "enam perpuluhan sifar dua darab sepuluh kuasa dua puluh tiga",
        "−1.5e−3": "negatif satu perpuluhan lima darab sepuluh kuasa negatif tiga",
        "2e+3": "dua darab sepuluh kuasa positif tiga",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
        assert MalayTextNormalizer()(source) == expected

    for preserved in (
        "1e+",
        "2×3^4",
        "MYR 1e3%",
        "1e3% MYR",
        "1e3 MYR",
        "1e1000000000000%",
        "01.5e2",
        "01.5e2%",
    ):
        assert normalize(preserved) == preserved

    scientific_percentages = {
        "1e3%": "satu darab sepuluh kuasa tiga peratus",
        "-2.5e+3%": (
            "negatif dua perpuluhan lima darab sepuluh kuasa positif tiga " "peratus"
        ),
        "+2.5×10^-3%": (
            "positif dua perpuluhan lima darab sepuluh kuasa negatif tiga " "peratus"
        ),
    }
    for source, expected in scientific_percentages.items():
        assert normalize(source) == expected, source
        assert MalayTextNormalizer()(source) == expected, source


def test_malay_text_normalizer_preserves_non_cardinal_expressions():
    normalize = MalayTextNormalizer()

    assert normalize("Harga RM12.50, tarikh 2025-03-04") == (
        "harga dua belas ringgit lima puluh sen tarikh 2025-03-04"
    )


def test_portuguese_dialect_selection_and_default():
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )

    european = PortugueseDigitsToWordsNumberNormalizer()
    brazilian = PortugueseDigitsToWordsNumberNormalizer(dialect="pt-BR")
    assert european("0 1 11 16 21 31 100 101 1000 1001 1000000 1000001") == (
        "zero um onze dezasseis vinte e um trinta e um cem cento e um mil "
        "mil e um um milhão um milhão e um"
    )
    assert european("1000000000") == "mil milhões"
    assert brazilian("1000000000") == "um bilhão"
    assert (
        PortugueseDigitsToWordsNumberNormalizer(dialect="por-bra")("1000000000")
        == "um bilhão"
    )
    assert (
        PortugueseDigitsToWordsNumberNormalizer(dialect="brazil")("1000000000")
        == "um bilhão"
    )
    assert PortugueseTextNormalizer(dialect=None)("Tenho 1000000000.") == (
        "tenho mil milhões"
    )
    assert PortugueseTextNormalizer(dialect="pt-PT")("dezesseis") == "dezasseis"
    assert PortugueseTextNormalizer(dialect="pt-BR")("dezasseis") == "dezesseis"
    assert PortugueseTextNormalizer(dialect="pt-BR")("mil milhões") == "um bilhão"
    # The configured locale controls scale interpretation as well as output.
    assert PortugueseTextNormalizer(dialect="pt-PT")("um bilhão") == "um bilhão"


def test_portuguese_explicit_brazilian_real_amounts():
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )

    normalize = PortugueseDigitsToWordsNumberNormalizer(dialect="pt-BR")
    examples = {
        "R$ 1,50": "um real e cinquenta centavos",
        "BRL 18,25": "dezoito reais e vinte e cinco centavos",
        "1.250,50 BRL": "mil e duzentos e cinquenta reais e cinquenta centavos",
        "−R$ 12,50": "menos doze reais e cinquenta centavos",
        "R$ 0,50": "cinquenta centavos de real",
        "R$ 1,00": "um real",
        "R$ 0,00": "zero reais",
        "R$ 2.000.000,00": "dois milhões de reais",
        "R$ 1,234": "R$ 1,234",
        "BRL 01,50": "BRL 01,50",
        "USD 10,00": "dez dólares dos estados unidos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    european = PortugueseDigitsToWordsNumberNormalizer(dialect="pt-PT")
    assert european("R$ 1,50") == "um real e cinquenta centavos"
    assert PortugueseTextNormalizer(dialect="pt-BR")("Preço: R$ 1,50.") == (
        "preço um real e cinquenta centavos"
    )
    assert PortugueseTextNormalizer(dialect="pt-BR")("Preço: R$ 1,234.") == (
        "preço r$ 1,234"
    )


def test_portuguese_digits_to_words_supports_scaled_euro_amounts():
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )

    normalize = PortugueseDigitsToWordsNumberNormalizer()
    examples = {
        "1 milhão de euros": "um milhão de euros",
        "2 milhões de euros": "dois milhões de euros",
        "1,5 milhões de euros": "um milhão e quinhentos mil euros",
        "EUR 1,5 milhões": "um milhão e quinhentos mil euros",
        "−€ 1,5 milhões": "menos um milhão e quinhentos mil euros",
        "1,5 mil milhões de euros": "mil milhões e quinhentos milhões de euros",
        "1,5 mil milhões EUR": "mil milhões e quinhentos milhões de euros",
        "1,234567 milhões EUR": (
            "um milhão e duzentos e trinta e quatro mil e quinhentos e sessenta e sete euros"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "1,5 milhão de euros",  # Singular scale disagrees with the coefficient.
        "1 milhões de euros",  # Plural scale disagrees with the coefficient.
        "1,1234567 milhões EUR",  # More than six coefficient decimal places.
        "01 milhões de euros",  # Leading zero may indicate an identifier.
        "1,5 milhões",  # EUR identity is not explicit.
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert PortugueseTextNormalizer()("Orçamento: 1,5 milhões de euros.") == (
        "orçamento um milhão e quinhentos mil euros"
    )


def test_portuguese_explicit_xaf_amounts():
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )

    normalize = PortugueseDigitsToWordsNumberNormalizer()
    assert normalize("XAF 1") == "um franco cfa de beac"
    assert normalize("2 XAF") == "dois francos cfa de beac"
    assert normalize("XAF 1.000") == "mil francos cfa de beac"
    assert PortugueseTextNormalizer()("Preço: XAF 1.") == (
        "preço um franco cfa de beac"
    )
    # XAF has no minor-unit digits in CLDR; do not reinterpret a decimal amount
    # as an integer cardinal or invent a fractional currency unit.
    assert normalize("XAF 1,50") == "XAF 1,50"


def test_portuguese_explicit_usd_amounts_use_timor_leste_centavos():
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )

    normalize = PortugueseDigitsToWordsNumberNormalizer()
    examples = {
        "USD 1,50": "um dólar dos estados unidos e cinquenta centavos",
        "USD 0,50": "zero dólares dos estados unidos e cinquenta centavos",
        "−USD 2,05": "menos dois dólares dos estados unidos e cinco centavos",
        "1,00 USD": "um dólar dos estados unidos",
        "USD 1,234": "USD 1,234",
        "+USD 1,00": "mais um dólar dos estados unidos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert PortugueseTextNormalizer()("Preço: USD 1,50.") == (
        "preço um dólar dos estados unidos e cinquenta centavos"
    )


def test_portuguese_positive_signs_cover_numeric_and_currency_forms():
    from hyperion.text_norm.portuguese_number_normalizer import (
        PortugueseDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.portuguese_text_normalizer import PortugueseTextNormalizer

    normalize = PortugueseDigitsToWordsNumberNormalizer()
    examples = {
        "+5": "mais cinco",
        "+2,5": "mais dois vírgula cinco",
        "+20%": "mais vinte por cento",
        "+1,2e+3": "mais um vírgula dois vezes dez elevado a mais três",
        "+EUR 1,05": "mais um euro e cinco cêntimos",
        "+USD 1,50": "mais um dólar dos estados unidos e cinquenta centavos",
        "+XAF 1": "mais um franco cfa de beac",
        "+AOA 1,50": "mais um kwanza angolano e cinquenta cêntimos",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    brazilian = PortugueseDigitsToWordsNumberNormalizer(dialect="pt-BR")
    assert brazilian("+BRL 1,50") == "mais um real e cinquenta centavos"
    assert brazilian("+R$ 1,5 milhão") == "mais um milhão e quinhentos mil reais"
    assert PortugueseTextNormalizer()("Valor +5 e +EUR 1,05.") == (
        "valor mais cinco e mais um euro e cinco cêntimos"
    )
    for unchanged in ("+R$ +1,50", "+5 + 2", "2 + 3", "2024-01-02"):
        assert normalize(unchanged) == unchanged


def test_vietnamese_cardinal_examples_and_regional_dialect():
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseDigitsToWordsNumberNormalizer,
    )

    northern = VietnameseDigitsToWordsNumberNormalizer()
    southern = VietnameseDigitsToWordsNumberNormalizer(dialect="south")
    central = VietnameseDigitsToWordsNumberNormalizer(dialect="central")
    examples = {
        "0": "không",
        "1": "một",
        "11": "mười một",
        "15": "mười lăm",
        "20": "hai mươi",
        "21": "hai mươi mốt",
        "25": "hai mươi lăm",
        "100": "một trăm",
        "-3": "âm ba",
        "−3": "âm ba",
        "101": "một trăm linh một",
        "1001": "một nghìn linh một",
        "1051": "một nghìn không trăm năm mươi mốt",
        "155000": "một trăm năm mươi lăm nghìn",
        "1000000": "một triệu",
        "1000000000": "một tỷ",
    }
    for numeral, words in examples.items():
        assert northern(numeral) == words
    assert northern("1000000000000") == "1000000000000"
    assert southern("1001") == "một ngàn lẻ một"
    assert central("1001") == "một nghìn lẻ một"
    assert VietnameseTextNormalizer(dialect="north")("Có 21 người.") == (
        "có hai mươi mốt người"
    )
    assert VietnameseTextNormalizer(dialect="vie-vnm-central-vietnam")(
        "Có 1001 người."
    ) == ("có một nghìn lẻ một người")
    assert VietnameseTextNormalizer(dialect="north")("Có một ngàn lẻ một người.") == (
        "có một nghìn linh một người"
    )
    assert (
        VietnameseTextNormalizer(dialect="south")("Có một nghìn linh một người.")
        == "có một ngàn lẻ một người"
    )
    # The region setting controls canonical rendering, not which documented
    # Northern/Southern input bridge and scale forms are recognized.
    assert VietnameseTextNormalizer(dialect="south")("hai mươi mốt") == ("hai mươi mốt")
    assert VietnameseTextNormalizer()("Năm nay trời đẹp.") == "năm nay trời đẹp"
    assert VietnameseTextNormalizer()("2025-03-04, 1.5") == "2025-03-04 1.5"


def test_vietnamese_digits_to_words_supports_locale_decimals_signs_and_percent():
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseDigitsToWordsNumberNormalizer,
    )

    northern = VietnameseDigitsToWordsNumberNormalizer()
    examples = {
        "0,5": "không phẩy năm",
        "1,3": "một phẩy ba",
        "3,14": "ba phẩy một bốn",
        "12,004": "mười hai phẩy không không bốn",
        "2,050": "hai phẩy không năm không",
        "1.234,50": "một nghìn hai trăm ba mươi bốn phẩy năm không",
        "+5": "dương năm",
        "+2,5": "dương hai phẩy năm",
        "-2,5": "âm hai phẩy năm",
        "+5%": "dương năm phần trăm",
        "−3,14%": "âm ba phẩy một bốn phần trăm",
        "50%": "năm mươi phần trăm",
        "1.5": "1.5",
        "VND1,5": "VND1,5",
        "2025-03-04": "2025-03-04",
        "1e-6": "một nhân mười mũ âm sáu",
        "1,6e-19": "một phẩy sáu nhân mười mũ âm mười chín",
        "6,02×10^23": "sáu phẩy không hai nhân mười mũ hai mươi ba",
        "−2,5 x 10**+2": "âm hai phẩy năm nhân mười mũ dương hai",
        "1e3%": "một nhân mười mũ ba phần trăm",
        "1,5e-3%": "một phẩy năm nhân mười mũ âm ba phần trăm",
        "+2×10^4%": "dương hai nhân mười mũ bốn phần trăm",
        "1e1000000000000": "1e1000000000000",
        "1,2e+": "1,2e+",
        "VND1,2e3": "VND1,2e3",
        "VND1,2e3%": "VND1,2e3%",
        "1,2e3% VND": "1,2e3% VND",
        "1,2e+%": "1,2e+%",
        "1e3%%": "1e3%%",
        "01e3%": "01e3%",
    }
    for source, expected in examples.items():
        assert northern(source) == expected, source

    text_normalize = VietnameseTextNormalizer()
    assert text_normalize("Giá trị là -2,05 và tỷ lệ là 50%.") == (
        "giá trị là âm hai phẩy không năm và tỷ lệ là năm mươi phần trăm"
    )
    assert text_normalize("Giá trị là 1,6e-19.") == (
        "giá trị là một phẩy sáu nhân mười mũ âm mười chín"
    )
    assert text_normalize("Giá trị là +5 và tỷ lệ là +5%.") == (
        "giá trị là dương năm và tỷ lệ là dương năm phần trăm"
    )
    assert text_normalize("Tỷ lệ là 1e3%.") == (
        "tỷ lệ là một nhân mười mũ ba phần trăm"
    )
    assert northern("+5 + 2") == "+5 + 2"
    assert northern("+VND5 + 2") == "+VND5 + 2"


def test_vietnamese_digits_to_words_supports_explicit_ordinals():
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseDigitsToWordsNumberNormalizer,
    )

    northern = VietnameseDigitsToWordsNumberNormalizer()
    southern = VietnameseDigitsToWordsNumberNormalizer(dialect="south")
    examples = {
        "thứ 1": "thứ nhất",
        "thứ 2": "thứ hai",
        "thứ 4": "thứ tư",
        "thứ 21": "thứ hai mươi mốt",
        "thứ 24": "thứ hai mươi tư",
        "thứ 94": "thứ chín mươi tư",
        "thứ 101": "thứ một trăm linh một",
    }
    for source, expected in examples.items():
        assert northern(source) == expected

    assert southern("thứ 1001") == "thứ một ngàn lẻ một"
    for unsupported in (
        "thứ 0",
        "thứ 01",
        "thứ 1000000000000",
        "thứ 2025-03-04",
        "thứ 21/03",
        "thứ -21",
        "thứ 21,5",
        "thứ 21st",
        "thứ 1e3",
        "thứ +21",
    ):
        assert northern(unsupported) == unsupported
    assert VietnameseTextNormalizer()("Lần thứ 21.") == "lần thứ hai mươi mốt"


def test_vietnamese_digits_to_words_supports_explicit_whole_vnd_amounts():
    """Check VND output against Vietnamese legal and language references."""
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseDigitsToWordsNumberNormalizer,
    )

    northern = VietnameseDigitsToWordsNumberNormalizer()
    cases = {
        "VND0": "không đồng",
        "VND1": "một đồng",
        "1.000 VND": "một nghìn đồng",
        "1.370.500 đ": "một triệu ba trăm bảy mươi nghìn năm trăm đồng",
        "−₫500": "âm năm trăm đồng",
        "+₫500": "dương năm trăm đồng",
        "+VND 5": "dương năm đồng",
        "VND1,5": "VND1,5",
        "₫01.000": "₫01.000",
        "₫1.000.000.000.000": "₫1.000.000.000.000",
        "$1.000": "$1.000",
    }
    for source, expected in cases.items():
        assert northern(source) == expected, source

    southern = VietnameseTextNormalizer(dialect="south")
    assert southern("Giá 1.370.500 đ") == (
        "giá một triệu ba trăm bảy mươi ngàn năm trăm đồng"
    )
    assert southern("Giá VND1,5") == "giá vnd1,5"


def test_vietnamese_digits_to_words_expands_explicit_scaled_vnd_exactly():
    """Check scaled đồng forms against Vietnamese government usage."""
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseDigitsToWordsNumberNormalizer,
    )

    northern = VietnameseDigitsToWordsNumberNormalizer()
    cases = {
        # Vietnamese government sources use the exact ``1,5 tỷ đồng`` and
        # ``1,5 triệu đồng`` amount constructions.
        "1,5 tỷ đồng": "một tỷ năm trăm triệu đồng",
        "1,5 triệu đồng": "một triệu năm trăm nghìn đồng",
        "VND 1,5 tỷ": "một tỷ năm trăm triệu đồng",
        "₫ 1,25 triệu": "một triệu hai trăm năm mươi nghìn đồng",
        "0,5 triệu VND": "năm trăm nghìn đồng",
        "−1,5 tỷ đồng": "âm một tỷ năm trăm triệu đồng",
        "+1,5 tỷ đồng": "dương một tỷ năm trăm triệu đồng",
    }
    for source, expected in cases.items():
        assert northern(source) == expected, source

    southern = VietnameseDigitsToWordsNumberNormalizer(dialect="south")
    assert southern("1,5 triệu đồng") == "một triệu năm trăm ngàn đồng"
    assert VietnameseTextNormalizer()("Ngân sách: 1,5 tỷ đồng.") == (
        "ngân sách một tỷ năm trăm triệu đồng"
    )

    for unsupported in (
        "1.5 tỷ đồng",
        "1000,5 tỷ đồng",
        "1,0000000001 tỷ đồng",
    ):
        assert northern(unsupported) == unsupported


def test_vietnamese_digits_to_words_supports_explicit_usd_amounts():
    """Check USD output against Vietnamese legal and government documents."""
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseDigitsToWordsNumberNormalizer,
    )

    normalize = VietnameseDigitsToWordsNumberNormalizer()
    cases = {
        "USD0": "không đô la mỹ",
        "USD1": "một đô la mỹ",
        "US$ 1.234,50": "một nghìn hai trăm ba mươi bốn đô la mỹ và năm mươi cent",
        "1.234,05 USD": "một nghìn hai trăm ba mươi bốn đô la mỹ và năm cent",
        "−US$2,5": "âm hai đô la mỹ và năm mươi cent",
        "+US$2,5": "dương hai đô la mỹ và năm mươi cent",
        "USD 0,05": "không đô la mỹ và năm cent",
        "$12.50": "$12.50",
        "USD 01.000": "USD 01.000",
        "USD 1,234": "USD 1,234",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert VietnameseTextNormalizer()("Giá là USD 5,30.") == (
        "giá là năm đô la mỹ và ba mươi cent"
    )


def test_vietnamese_digits_to_words_supports_explicit_aud_amounts():
    """Check AUD wording against Vietnamese Australian usage and currency law."""
    from hyperion.text_norm.vietnamese_number_normalizer import (
        VietnameseDigitsToWordsNumberNormalizer,
    )

    normalize = VietnameseDigitsToWordsNumberNormalizer()
    cases = {
        "AUD 1": "một đô la úc",
        "A$ 1,05": "một đô la úc và năm cent",
        "1,50 AUD": "một đô la úc và năm mươi cent",
        "−AUD 2,05": "âm hai đô la úc và năm cent",
        "+AUD 0,50": "dương không đô la úc và năm mươi cent",
        "$1,50": "$1,50",
        "AUD 1.234,50": "một nghìn hai trăm ba mươi bốn đô la úc và năm mươi cent",
        "AUD 1,234": "AUD 1,234",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    assert VietnameseTextNormalizer()("Chi phí: AUD 1,50.") == (
        "chi phí một đô la úc và năm mươi cent"
    )


def test_danish_cardinals_match_num2words_and_danish_grammar_examples():
    from hyperion.text_norm.danish_number_normalizer import (
        DanishDigitsToWordsNumberNormalizer,
    )

    normalize = DanishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nul",
        "1": "et",
        "2": "to",
        "11": "elleve",
        "18": "atten",
        "20": "tyve",
        "21": "enogtyve",
        "45": "femogfyrre",
        "50": "halvtreds",
        "70": "halvfjerds",
        "90": "halvfems",
        "100": "hundrede",
        "101": "hundrede og en",
        "275": "to hundrede og femoghalvfjerds",
        "1000": "tusinde",
        "1001": "tusinde og en",
        "1234": "et tusinde to hundrede og fireogtredive",
        "5000": "fem tusinde",
        "1000000": "en million",
        "1000001": "en million og en",
        "1000000000": "en milliard",
        "1000000001": "en milliard og en",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert DanishTextNormalizer()("Jeg har 45 æbler.") == "jeg har femogfyrre æbler"
    assert DanishTextNormalizer()("tusind") == "tusinde"
    assert DanishTextNormalizer()("en mand") == "en mand"
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus to 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_danish_digits_to_words_supports_decimals_signs_percent_and_dkk():
    from hyperion.text_norm.danish_number_normalizer import (
        DanishDigitsToWordsNumberNormalizer,
    )

    normalize = DanishDigitsToWordsNumberNormalizer()
    examples = {
        "−12": "minus tolv",
        "+7": "plus syv",
        "3,14": "tre komma fjorten",
        "0,45": "nul komma femogfyrre",
        "1,05": "et komma nul fem",
        "5%": "fem procent",
        "DKK 1": "en krone",
        "2 DKK": "to kroner",
        "DKK 20,50": "tyve kroner og halvtreds øre",
        "DKK 165,55": "hundrede og femogtres kroner og femoghalvtreds øre",
        "1.000,01 DKK": "tusinde kroner og en øre",
        "DKK 0,50": "halvtreds øre",
        "DKK 0,00": "nul kroner",
        "1.234": "et tusinde to hundrede og fireogtredive",
        "1,234": "et komma to hundrede og fireogtredive",
        "01": "01",
        "1,234 DKK": "1,234 DKK",
        "2024-03-08": "2024-03-08",
        "1e3": "en gange ti opløftet til eksponenten tre",
        "1,5e-3": "et komma fem gange ti opløftet til eksponenten minus tre",
        "1,00E+14": ("et komma nul nul gange ti opløftet til eksponenten plus fjorten"),
        "−3,05×10^+4": (
            "minus tre komma nul fem gange ti opløftet til eksponenten plus fire"
        ),
        "1.00E14": "1.00E14",
        "DKK 1e3": "DKK 1e3",
        "1e3 DKK": "1e3 DKK",
        "01e3": "01e3",
        "1e": "1e",
        "1e1000000000000": "1e1000000000000",
        "5 kr.": "5 kr.",
        "$12": "$12",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert DanishTextNormalizer()("Pris: DKK 20,50.") == (
        "pris tyve kroner og halvtreds øre"
    )
    assert DanishTextNormalizer()("Resultatet var 1,5e-3.") == (
        "resultatet var et komma fem gange ti opløftet til eksponenten minus tre"
    )


def test_danish_contextual_ordinals_and_date_preservation():
    from hyperion.text_norm.danish_number_normalizer import (
        DanishDigitsToWordsNumberNormalizer,
    )

    normalize = DanishDigitsToWordsNumberNormalizer()
    examples = {
        "den 1. plads": "den første plads",
        "den 2. plads": "den anden plads",
        "det 2. kapitel": "det andet kapitel",
        "den 3. plads": "den tredje plads",
        "den 21. plads": "den enogtyvende plads",
        "den 27. plads": "den syvogtyvende plads",
        "den 40. plads": "den fyrretyvende plads",
        "den 99. plads": "den nioghalvfemsindstyvende plads",
        "den 100. gang": "den hundrede gang",
        "den 101. gang": "den 101. gang",
        "den 2. januar": "den 2. januar",
        "den 7.7.1912": "den 7.7.1912",
        "2. plads": "2. plads",
        "2024-02-03": "2024-02-03",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_danish_faroese_locale_resolves_kr_to_dkk():
    from hyperion.text_norm.danish_number_normalizer import (
        DanishDigitsToWordsNumberNormalizer,
    )

    for locale in ("da-FO", "dan-FRO"):
        normalize = DanishDigitsToWordsNumberNormalizer(currency_locale=locale)
        assert normalize("kr 1") == "en krone"
        assert normalize("1,50 kr") == "en krone og halvtreds øre"
        assert normalize("DKK 1,50") == "en krone og halvtreds øre"

    assert DanishDigitsToWordsNumberNormalizer()("kr 1") == "kr 1"
    normalize_text = TextNormalizerFactory.create("dan", dialect="dan-fro")
    assert normalize_text("Pris: kr 1,50.") == ("pris en krone og halvtreds øre")


def test_catalan_cardinals_match_num2words_test_vectors():
    from hyperion.text_norm.catalan_number_normalizer import (
        CatalanDigitsToWordsNumberNormalizer,
    )

    normalize = CatalanDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zero",
        "1": "un",
        "11": "onze",
        "16": "setze",
        "19": "dinou",
        "20": "vint",
        "21": "vint-i-un",
        "30": "trenta",
        "31": "trenta-un",
        "44": "quaranta-quatre",
        "50": "cinquanta",
        "100": "cent",
        "101": "cent un",
        "199": "cent noranta-nou",
        "203": "dos-cents tres",
        "999": "nou-cents noranta-nou",
        "1000": "mil",
        "1001": "mil un",
        "2385": "dos mil tres-cents vuitanta-cinc",
        "1000000": "un milió",
        "4000000": "quatre milions",
        "10000000000000": "deu bilions",
        "100000000000000": "cent bilions",
        "1000000000000000000": "un trilió",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert CatalanTextNormalizer()("Tinc 21 anys.") == "tinc vint i un anys"
    assert normalize("1.5 2024-01-02") == "1.5 2024-01-02"


def test_catalan_decimal_negative_percent_and_euro_expressions():
    from hyperion.text_norm.catalan_number_normalizer import (
        CatalanDigitsToWordsNumberNormalizer,
    )

    normalize = CatalanDigitsToWordsNumberNormalizer()
    examples = {
        "2,725": "dos coma set-cents vint-i-cinc",
        "1,05": "un coma zero cinc",
        "-21": "menys vint-i-un",
        "−2,5": "menys dos coma cinc",
        "10 %": "deu per cent",
        "37,8%": "trenta-set coma vuit per cent",
        "-1,50 €": "menys un euro amb cinquanta cèntims",
        "1.234,56 €": "mil dos-cents trenta-quatre euros amb cinquanta-sis cèntims",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert normalize("1.234") == "1.234"
    assert normalize("2024-01-02 1,234e5") == (
        "2024-01-02 un coma dos tres quatre per deu elevat a cinc"
    )


def test_catalan_scientific_notation_uses_sourced_power_of_ten_reading():
    from hyperion.text_norm.catalan_number_normalizer import (
        CatalanDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.catalan_text_normalizer import CatalanTextNormalizer

    normalize = CatalanDigitsToWordsNumberNormalizer()
    examples = {
        "1e3": "un per deu elevat a tres",
        "3,3×10^6": "tres coma tres per deu elevat a sis",
        "9,8e-3": "nou coma vuit per deu elevat a menys tres",
        "−1,20E+4": "menys un coma dos zero per deu elevat a més quatre",
        "١,٢e٣": "un coma dos per deu elevat a tres",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "0e3",
        "10e3",
        "1e3.4",
        "1e-",
        "1e1000000000000000000000",
        "1e3 EUR",
        "EUR 1e3%",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    percentage = "un per deu elevat a tres per cent"
    assert normalize("1e3%") == percentage
    assert CatalanTextNormalizer()("1e3%") == percentage

    assert CatalanTextNormalizer()("La massa és 1,5e-3 kg.") == (
        "la massa és un coma cinc per deu elevat a menys tres kg"
    )


def test_turkish_cardinals_use_standard_separated_spelling():
    from hyperion.text_norm.turkish_number_normalizer import (
        TurkishDigitsToWordsNumberNormalizer,
    )

    normalize = TurkishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "sıfır",
        "1": "bir",
        "2": "iki",
        "9": "dokuz",
        "10": "on",
        "11": "on bir",
        "44": "kırk dört",
        "100": "yüz",
        "101": "yüz bir",
        "103": "yüz üç",
        "110": "yüz on",
        "111": "yüz on bir",
        "1000": "bin",
        "1001": "bin bir",
        "1010": "bin on",
        "2341": "iki bin üç yüz kırk bir",
        "116331": "yüz on altı bin üç yüz otuz bir",
        "1000000": "bir milyon",
        "1000111": "bir milyon yüz on bir",
        "111001111": "yüz on bir milyon bin yüz on bir",
        "1000000000001": "bir trilyon bir",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert TurkishTextNormalizer()("Ben 44 yaşındayım.") == ("ben kırk dört yaşındayım")
    assert normalize("1.5 -2 2024-01-02") == "1.5 eksi iki 2024-01-02"
    assert normalize("1000000000000000000000") == "1000000000000000000000"


def test_turkish_digits_to_words_supports_decimals_signs_percent_and_try():
    from hyperion.text_norm.turkish_number_normalizer import (
        TurkishDigitsToWordsNumberNormalizer,
    )

    normalize = TurkishDigitsToWordsNumberNormalizer()
    examples = {
        "−12": "eksi on iki",
        "+24": "artı yirmi dört",
        "3,32": "üç virgül otuz iki",
        "5,06": "beş virgül sıfır altı",
        "%25": "yüzde yirmi beş",
        "25%": "yüzde yirmi beş",
        "₺20,50": "yirmi türk lirası elli kuruş",
        "20.50 TL": "yirmi türk lirası elli kuruş",
        "1.000,01 TRY": "bin türk lirası bir kuruş",
        "−₺2,50": "eksi iki türk lirası elli kuruş",
        "₺1.000": "bin türk lirası",
        "₺0,00": "sıfır türk lirası",
        "₺0,25": "yirmi beş kuruş",
        "₺٢,٠٥": "iki türk lirası beş kuruş",
        "€1": "bir avro",
        "EUR 2,50": "iki avro elli sent",
        "0,05 EUR": "sıfır avro beş sent",
        "−€3,01": "eksi üç avro bir sent",
        "1.000,01 EUR": "bin avro bir sent",
        "EUR 1.000": "bin avro",
        "EUR 1.50": "EUR 1.50",
        "EUR 1,234": "EUR 1,234",
        "USD 1": "bir ABD doları",
        "US$ 1,50": "bir ABD doları elli sent",
        "USD 2,05": "iki ABD doları beş sent",
        "−USD 0,05": "eksi sıfır ABD doları beş sent",
        "+1.000,01 USD": "artı bin ABD doları bir sent",
        "USD 1,234": "USD 1,234",
        "USD 01,50": "USD 01,50",
        "$1,50": "$1,50",
        "1,234": "1,234",
        "1,234.56": "1,234.56",
        "2024-01-02": "2024-01-02",
        "1e6": "bir çarpı on üzeri altı",
        "9e9": "dokuz çarpı on üzeri dokuz",
        "2e4 TRY": "iki çarpı on üzeri dört türk lirası",
        "TRY 2e4": "iki çarpı on üzeri dört türk lirası",
        "−TL 2,5×10^-3": ("eksi iki virgül beş çarpı on üzeri eksi üç türk lirası"),
        "+₺2e3": "artı iki çarpı on üzeri üç türk lirası",
        "2e4 EUR": "iki çarpı on üzeri dört avro",
        "EUR 2,5E+3": "iki virgül beş çarpı on üzeri artı üç avro",
        "−2e4 €": "eksi iki çarpı on üzeri dört avro",
        "2e4 USD": "iki çarpı on üzeri dört ABD doları",
        "US$ 2,5e-3": "iki virgül beş çarpı on üzeri eksi üç ABD doları",
        "−6,7 × 10^-11": ("eksi altı virgül yedi çarpı on üzeri eksi on bir"),
        "+2,05E+3": ("artı iki virgül sıfır beş çarpı on üzeri artı üç"),
        "01,2e3": "01,2e3",
        "TRY 01e2": "TRY 01e2",
        "TRY +−2e3": "TRY +−2e3",
        "TRY 1e99999999999999999999999": "TRY 1e99999999999999999999999",
        "2e4% TRY": "2e4% TRY",
        "2e4 CAD": "2e4 CAD",
        "1e6%": "yüzde bir çarpı on üzeri altı",
        "1e999999999999999999999999": "1e999999999999999999999999",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert TurkishTextNormalizer()("Fiyat: ₺20,50.") == (
        "fiyat yirmi türk lirası elli kuruş"
    )
    assert TurkishTextNormalizer()("Fiyat: €1,50.") == "fiyat bir avro elli sent"
    assert TurkishTextNormalizer()("Bütçe: USD 1,50.") == (
        "bütçe bir ABD doları elli sent"
    )
    assert TurkishTextNormalizer()("Bütçe: 2e4 EUR.") == (
        "bütçe iki çarpı on üzeri dört avro"
    )
    assert TurkishTextNormalizer()("Alan 9,0 × 10^9 metre.") == (
        "alan dokuz virgül sıfır çarpı on üzeri dokuz metre"
    )


def test_finnish_cardinals_match_university_grammar_examples():
    from hyperion.text_norm.finnish_number_normalizer import (
        FinnishDigitsToWordsNumberNormalizer,
    )

    normalize = FinnishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nolla",
        "1": "yksi",
        "2": "kaksi",
        "10": "kymmenen",
        "11": "yksitoista",
        "12": "kaksitoista",
        "19": "yhdeksäntoista",
        "20": "kaksikymmentä",
        "21": "kaksikymmentäyksi",
        "30": "kolmekymmentä",
        "100": "sata",
        "101": "satayksi",
        "200": "kaksisataa",
        "1000": "tuhat",
        "1001": "tuhatyksi",
        "2000": "kaksituhatta",
        "10000": "kymmenentuhatta",
        "100000": "satatuhatta",
        "1000000": "miljoona",
        "2000000": "kaksi miljoonaa",
        "1000000000": "miljardi",
        # FSI's Finnish cardinal table explicitly maps viisimiljardia to
        # 5,000,000,000; current Finnish guidance writes the scale phrase
        # separately (viisi miljardia).
        "5000000000": "viisi miljardia",
        "17000000000": "seitsemäntoista miljardia",
        "1000000000000": "biljoona",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert FinnishTextNormalizer()("Minulla on 21 kirjaa.") == (
        "minulla on kaksikymmentäyksi kirjaa"
    )
    assert normalize("1.5 -2 2024-01-02") == "1.5 miinus kaksi 2024-01-02"
    assert normalize("1000000000001") == "1000000000001"


def test_finnish_signed_decimals_percent_and_currency():
    from hyperion.text_norm.finnish_number_normalizer import (
        FinnishDigitsToWordsNumberNormalizer,
    )

    normalize = FinnishDigitsToWordsNumberNormalizer()
    examples = {
        "-2": "miinus kaksi",
        "+2": "plus kaksi",
        "−12": "miinus kaksitoista",
        "2,5": "kaksi pilkku viisi",
        "0,45": "nolla pilkku neljä viisi",
        "1,05": "yksi pilkku nolla viisi",
        "10 %": "kymmenen prosenttia",
        "+10 %": "plus kymmenen prosenttia",
        "-2,5 %": "miinus kaksi pilkku viisi prosenttia",
        "1 234,5": "tuhatkaksisataakolmekymmentäneljä pilkku viisi",
        "EUR 1,25": "yksi euro kaksikymmentäviisi senttiä",
        "+EUR 1,25": "plus yksi euro kaksikymmentäviisi senttiä",
        "SEK 1": "yksi Ruotsin kruunu",
        "SEK 2": "kaksi Ruotsin kruunua",
        "42 SEK": "neljäkymmentäkaksi Ruotsin kruunua",
        "+SEK 1": "plus yksi Ruotsin kruunu",
        "−2 SEK": "miinus kaksi Ruotsin kruunua",
        "−€0,50": "miinus viisikymmentä senttiä",
        "SEK 1,50": "yksi Ruotsin kruunu viisikymmentä äyriä",
        "1,50 SEK": "yksi Ruotsin kruunu viisikymmentä äyriä",
        "DKK 42": "DKK 42",
        "1.234": "1.234",
        "1,234": "1,234",
        "2024-01-02": "2024-01-02",
        "1e3": "yksi kertaa kymmenen potenssiin kolme",
        "1,5e-3": "yksi pilkku viisi kertaa kymmenen potenssiin miinus kolme",
        "−3,05E+4": (
            "miinus kolme pilkku nolla viisi kertaa kymmenen potenssiin plus neljä"
        ),
        "2 × 10^5": "kaksi kertaa kymmenen potenssiin viisi",
        "1.2e3": "1.2e3",
        "01,2e3": "01,2e3",
        "1e3%": "yksi kertaa kymmenen potenssiin kolme prosenttia",
        "1,5e-3%": (
            "yksi pilkku viisi kertaa kymmenen potenssiin miinus kolme prosenttia"
        ),
        "+2×10^4%": ("plus kaksi kertaa kymmenen potenssiin neljä prosenttia"),
        "01e3%": "01e3%",
        "1e9999999999999%": "1e9999999999999%",
        "1e3%%": "1e3%%",
        "EUR 1e3": "EUR 1e3",
        "1e9999999999999": "1e9999999999999",
        "2 + 3": "2 + 3",
        "2+3": "2+3",
        "+5 + 2": "+5 + 2",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert FinnishTextNormalizer()("Tulos oli −2,5 %.") == (
        "tulos oli miinus kaksi pilkku viisi prosenttia"
    )
    assert FinnishTextNormalizer()("Tulos oli +2,5 %.") == (
        "tulos oli plus kaksi pilkku viisi prosenttia"
    )
    assert FinnishTextNormalizer()("Tulos oli 1e3 %.") == (
        "tulos oli yksi kertaa kymmenen potenssiin kolme prosenttia"
    )
    assert FinnishTextNormalizer()("Maksu oli 42 SEK.") == (
        "maksu oli neljäkymmentäkaksi Ruotsin kruunua"
    )
    assert FinnishTextNormalizer()("Lasku: 2 + 3.") == "lasku 2 + 3"
    assert FinnishTextNormalizer()("Tulos oli 1,5×10^-3.") == (
        "tulos oli yksi pilkku viisi kertaa kymmenen potenssiin miinus kolme"
    )


def test_thai_cardinals_match_royal_institute_and_course_examples():
    from hyperion.text_norm.thai_number_normalizer import (
        ThaiDigitsToWordsNumberNormalizer,
    )

    normalize = ThaiDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ศูนย์",
        "1": "หนึ่ง",
        "9": "เก้า",
        "10": "สิบ",
        "11": "สิบเอ็ด",
        "12": "สิบสอง",
        "20": "ยี่สิบ",
        "21": "ยี่สิบเอ็ด",
        "25": "ยี่สิบห้า",
        "100": "หนึ่งร้อย",
        "101": "หนึ่งร้อยเอ็ด",
        "200": "สองร้อย",
        "1000": "หนึ่งพัน",
        "1001": "หนึ่งพันเอ็ด",
        "10000": "หนึ่งหมื่น",
        "100000": "หนึ่งแสน",
        "1000000": "หนึ่งล้าน",
        "2000000": "สองล้าน",
        "1000001": "หนึ่งล้านเอ็ด",
        "1000000000": "หนึ่งพันล้าน",
        "56000000000001": "ห้าสิบหกล้านล้านเอ็ด",
        "94567501654306": (
            "เก้าสิบสี่ล้านห้าแสนหกหมื่นเจ็ดพันห้าร้อยเอ็ดล้าน"
            "หกแสนห้าหมื่นสี่พันสามร้อยหก"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("501741222") == (
        "ห้าร้อยเอ็ดล้านเจ็ดแสนสี่หมื่นหนึ่งพันสองร้อยยี่สิบสอง"
    )
    # The text normalizer parses supported word variants before rendering, so
    # ``ร้อยเอ็ด`` and numeric ``101`` reach the same canonical spelling.
    assert ThaiTextNormalizer()("ร้อยเอ็ด") == "หนึ่งร้อยเอ็ด"
    assert ThaiTextNormalizer()("ฉันมี 21 เล่ม") == "ฉันมี ยี่สิบเอ็ด เล่ม"
    assert normalize("1.5 -2 2024-01-02") == "หนึ่งจุดห้า ลบสอง 2024-01-02"
    assert normalize("94567501654307") == "94567501654307"


def test_thai_digits_to_words_supports_decimals_signs_percentages_and_thb():
    from hyperion.text_norm.thai_number_normalizer import (
        ThaiDigitsToWordsNumberNormalizer,
    )

    normalize = ThaiDigitsToWordsNumberNormalizer()
    examples = {
        "3.5": "สามจุดห้า",
        "๓.๕": "สามจุดห้า",
        "0.25": "ศูนย์จุดสองห้า",
        "−0.05": "ลบศูนย์จุดศูนย์ห้า",
        "2.75%": "สองจุดเจ็ดห้าเปอร์เซ็นต์",
        "75%": "เจ็ดสิบห้าเปอร์เซ็นต์",
        "1,234.50": "หนึ่งพันสองร้อยสามสิบสี่จุดห้าศูนย์",
        "฿1.50": "หนึ่งบาทห้าสิบสตางค์",
        "THB 1,234.50": "หนึ่งพันสองร้อยสามสิบสี่บาทห้าสิบสตางค์",
        "+THB 2.05": "บวกสองบาทห้าสตางค์",
        "THB +2.05": "บวกสองบาทห้าสตางค์",
        "1.50 THB": "หนึ่งบาทห้าสิบสตางค์",
        "+1.50 THB": "บวกหนึ่งบาทห้าสิบสตางค์",
        "฿๑.๕๐": "หนึ่งบาทห้าสิบสตางค์",
        "฿0.05": "ห้าสตางค์",
        "THB 0.00": "ศูนย์บาท",
        "−฿2.05": "ลบสองบาทห้าสตางค์",
        "+฿2.05": "บวกสองบาทห้าสตางค์",
        "+-฿1.50": "+-฿1.50",
        "+THB +1.50": "+THB +1.50",
        "THB 1+2": "THB 1+2",
        "THB 1 - 2": "THB 1 - 2",
        "1+2 THB": "1+2 THB",
        "฿1.234": "฿1.234",
        "฿01.50": "฿01.50",
        "฿2.50%": "฿2.50%",
        "THB1.50-2": "THB1.50-2",
        "2024-03-08": "2024-03-08",
        "12:30": "12:30",
        "1/2": "1/2",
        "1e-6": "หนึ่งคูณสิบยกกำลังลบหก",
        "1.25E-3": "หนึ่งจุดสองห้าคูณสิบยกกำลังลบสาม",
        "−2×10^+4": "ลบสองคูณสิบยกกำลังบวกสี่",
        "๑e-๖": "หนึ่งคูณสิบยกกำลังลบหก",
        "10e3": "10e3",
        "0e3": "0e3",
        "1e3.4": "1e3.4",
        "฿1e3": "฿1e3",
        "1e3%": "1e3%",
        "$12": "$12",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert ThaiTextNormalizer()("ราคา ฿1.50 ลด 2.5%") == (
        "ราคา หนึ่งบาทห้าสิบสตางค์ ลด สองจุดห้าเปอร์เซ็นต์"
    )
    assert ThaiTextNormalizer()("1.5e-3 และ −2×10^+4") == (
        "หนึ่งจุดห้าคูณสิบยกกําลังลบสาม และ " "ลบสองคูณสิบยกกําลังบวกสี่"
    )


def test_norwegian_cardinals_match_bokmal_and_nynorsk_examples():
    from hyperion.text_norm.norwegian_number_normalizer import (
        NorwegianDigitsToWordsNumberNormalizer,
        NorwegianWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.norwegian_text_normalizer import (
        NnoTextNormalizer,
        NobTextNormalizer,
    )

    bokmal = NorwegianDigitsToWordsNumberNormalizer()
    nynorsk = NorwegianDigitsToWordsNumberNormalizer("nno")
    bokmal_examples = {
        "0": "null",
        "1": "én",
        "2": "to",
        "10": "ti",
        "11": "elleve",
        "12": "tolv",
        "19": "nitten",
        "20": "tjue",
        "21": "tjueen",
        "30": "tretti",
        "40": "førti",
        "50": "femti",
        "60": "seksti",
        "70": "sytti",
        "80": "åtti",
        "90": "nitti",
        "100": "ett hundre",
        "101": "ett hundre og én",
        "200": "to hundre",
        "1000": "ett tusen",
        "1001": "ett tusen og én",
        "10000": "ti tusen",
        "100000": "ett hundre tusen",
        "1000000": "en million",
        "2000000": "to millioner",
        "1000000000": "en milliard",
    }
    bokmal_forward = NorwegianWordToDigitsNumberNormalizer()
    for numeral, words in bokmal_examples.items():
        assert bokmal(numeral) == words
        assert bokmal_forward(words) == numeral
    nynorsk_words = (
        ("1", "éin"),
        ("21", "tjueein"),
        ("100", "eitt hundre"),
        ("1001", "eitt tusen og éin"),
        ("1000000", "ein million"),
        ("2000000", "to millionar"),
    )
    nynorsk_forward = NorwegianWordToDigitsNumberNormalizer("nno")
    for numeral, words in nynorsk_words:
        assert nynorsk(numeral) == words
        assert nynorsk_forward(words) == numeral
    assert nynorsk("1; 21; 100; 1001; 1000000; 2000000") == (
        "éin; tjueein; eitt hundre; eitt tusen og éin; ein million; to millionar"
    )
    assert NorwegianTextNormalizer()("Jeg har 21 bøker") == "jeg har tjueen bøker"
    assert NorwegianTextNormalizer("nno")("Eg har 21 bøker") == "eg har tjueein bøker"
    assert NobTextNormalizer()("Eg har tjueein bøker.") == "eg har tjueen bøker"
    assert NnoTextNormalizer()("Jeg har tjueen bøker.") == "jeg har tjueein bøker"
    assert NobTextNormalizer()("Jeg har ein og tjue bøker.") == ("jeg har tjueen bøker")
    assert NobTextNormalizer()("en bok og to hus.") == "en bok og to hus"
    assert NobTextNormalizer()("klokka er ti på to.") == "klokka er ti på to"
    assert bokmal("1.5 -2 2024-01-02") == "1.5 minus to 2024-01-02"


def test_norwegian_signed_decimals_percent_and_nok_currency():
    from hyperion.text_norm.norwegian_number_normalizer import (
        NorwegianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.norwegian_text_normalizer import (
        NnoTextNormalizer,
        NobTextNormalizer,
    )

    bokmal = NorwegianDigitsToWordsNumberNormalizer()
    bokmal_examples = {
        "-2": "minus to",
        "+7": "pluss sju",
        "−12": "minus tolv",
        "+2,5": "pluss to komma fem",
        "0,5": "null komma fem",
        "12,50": "tolv komma fem null",
        "1,05": "én komma null fem",
        "50 %": "femti prosent",
        "+50 %": "pluss femti prosent",
        "-2,5 %": "minus to komma fem prosent",
        "1 234,5": "ett tusen to hundre og trettifire komma fem",
        "NOK 1,50": "en krone og femti øre",
        "+NOK 1,50": "pluss en krone og femti øre",
        "NOK +1,50": "pluss en krone og femti øre",
        "+1,50 NOK": "pluss en krone og femti øre",
        "kr 20": "kr 20",
        "20 kr": "20 kr",
        "1,50 kr": "1,50 kr",
        "kr 0,01": "kr 0,01",
        "100 NOK": "ett hundre kroner",
        "NOK 0,01": "ett øre",
        "NOK 0,00": "null kroner",
        "NOK 1 million": "en million kroner",
        "NOK 2 millioner": "to millioner kroner",
        "3 milliard NOK": "tre milliarder kroner",
        "-NOK 2 million": "minus to millioner kroner",
        "+2 million NOK": "pluss to millioner kroner",
        "NOK 01 million": "NOK 01 million",
        "NOK 1000 milliard": "NOK 1000 milliard",
        "NOK 2,5 million": "to millioner fem hundre tusen kroner",
        "NOK 2 billion": "NOK 2 billion",
        "2 million kr": "2 million kr",
        "1,234": "1,234",
        "2024-01-02": "2024-01-02",
        "1e-6": "én ganger ti opphøyd i minus seks",
        "9e9": "ni ganger ti opphøyd i ni",
        "−6,7 × 10^-11": "minus seks komma sju ganger ti opphøyd i minus elleve",
        "2 x 10^+5": "to ganger ti opphøyd i pluss fem",
        "1.2e3": "1.2e3",
        "01,2e3": "01,2e3",
        "1e6%": "én ganger ti opphøyd i seks prosent",
        "1,5e-3%": "én komma fem ganger ti opphøyd i minus tre prosent",
        "+2x10^5%": "pluss to ganger ti opphøyd i fem prosent",
        "01e3%": "01e3%",
        "1e3%%": "1e3%%",
        "1e999999999999999": "1e999999999999999",
        "2 + 3": "2 + 3",
        "2 +3": "2 +3",
        "kr 1.234": "kr 1.234",
    }
    for source, expected in bokmal_examples.items():
        assert bokmal(source) == expected, source

    nynorsk = NorwegianDigitsToWordsNumberNormalizer("nno")
    assert nynorsk("+7") == "pluss sju"
    assert nynorsk("+50 %") == "pluss femti prosent"
    assert nynorsk("+NOK 1,50") == "pluss ei krone og femti øre"
    assert nynorsk("-2,5 %") == "minus to komma fem prosent"
    assert nynorsk("NOK 1,50") == "ei krone og femti øre"
    assert nynorsk("1,50 kr") == "1,50 kr"
    assert nynorsk("NOK 0,01") == "eitt øre"
    assert nynorsk("NOK 2 million") == "to millionar kroner"
    assert nynorsk("2 million NOK") == "to millionar kroner"
    assert nynorsk("21 100") == "21 100"
    assert nynorsk("−6,7 × 10^-11") == (
        "minus seks komma sju gonger ti opphøgd i minus elleve"
    )
    assert nynorsk("1e6%") == "éin gonger ti opphøgd i seks prosent"
    assert nynorsk("1,5e-3%") == ("éin komma fem gonger ti opphøgd i minus tre prosent")
    assert NobTextNormalizer()("Pris: NOK 1,50.") == ("pris en krone og femti øre")
    assert NnoTextNormalizer()("Pris: NOK 1,50.") == ("pris ei krone og femti øre")
    assert NobTextNormalizer()("Budsjett: NOK 2 million.") == (
        "budsjett to millioner kroner"
    )
    assert NnoTextNormalizer()("Budsjett: NOK 2 million.") == (
        "budsjett to millionar kroner"
    )
    assert NobTextNormalizer()("Massen er 9e9.") == (
        "massen er ni ganger ti opphøyd i ni"
    )
    assert NnoTextNormalizer()("Massen er 9e9.") == (
        "massen er ni gonger ti opphøgd i ni"
    )
    assert NobTextNormalizer()("Veksten var 1e6 %.") == (
        "veksten var én ganger ti opphøyd i seks prosent"
    )
    assert NnoTextNormalizer()("Veksten var 1e6 %.") == (
        "veksten var éin gonger ti opphøgd i seks prosent"
    )

    bokmal_norway = NorwegianDigitsToWordsNumberNormalizer(currency_locale="nob-nor")
    nynorsk_norway = NorwegianDigitsToWordsNumberNormalizer(
        "nno", currency_locale="nno-nor"
    )
    assert bokmal_norway("kr 20") == "tjue kroner"
    assert nynorsk_norway("20 kr") == "tjue kroner"
    assert bokmal_norway("2 million kr") == "to millioner kroner"
    assert NorwegianDigitsToWordsNumberNormalizer(dialect="nob-nor")("kr 20") == (
        "tjue kroner"
    )

    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    localized_bokmal = TextNormalizerFactory.create("nob", dialect="nob-nor")
    assert localized_bokmal("Pris: kr 20") == "pris tjue kroner"
    assert TextNormalizerFactory.create("nob")("Pris: kr 20") == "pris kr 20"


def test_norwegian_contextual_ordinals_follow_selected_written_standard():
    from hyperion.text_norm.norwegian_number_normalizer import (
        NorwegianDigitsToWordsNumberNormalizer,
    )

    bokmal = NorwegianDigitsToWordsNumberNormalizer()
    bokmal_examples = {
        "den 1. plassen": "den første plassen",
        "den 2. plassen": "den andre plassen",
        "det 2. bindet": "det andre bindet",
        "den 3. plassen": "den tredje plassen",
        "den 21. plassen": "den tjueførste plassen",
        "den 22. plassen": "den tjueandre plassen",
        "den 27. plassen": "den tjuesjuende plassen",
        "den 31. plassen": "den trettiførste plassen",
        "den 90. plassen": "den nittiende plassen",
        "den 99. plassen": "den nittiniende plassen",
        "den 100. plassen": "den hundrede plassen",
        "den 1000. plassen": "den tusende plassen",
        "den 1000000. plassen": "den millionte plassen",
        "den 1000000000. plassen": "den milliardte plassen",
        "den 2. mai": "den 2. mai",
        "den 2. mai 2024": "den 2. mai 2024",
        "1. januar": "1. januar",
        "2. mai 2024": "2. mai 2024",
        "2. plassen": "2. plassen",
        "den 01. plassen": "den 01. plassen",
        "den 101. plassen": "den 101. plassen",
    }
    for source, expected in bokmal_examples.items():
        assert bokmal(source) == expected, source

    nynorsk = NorwegianDigitsToWordsNumberNormalizer("nno")
    assert nynorsk("den 7. plassen") == "den sjuande plassen"
    assert nynorsk("den 13. plassen") == "den trettande plassen"
    assert nynorsk("den 27. plassen") == "den tjuesjuande plassen"
    assert nynorsk("den 80. plassen") == "den åttiande plassen"
    assert nynorsk("den 100. plassen") == "den hundrade plassen"
    assert nynorsk("den 1000. plassen") == "den tusende plassen"
    assert nynorsk("den 1000000. plassen") == "den millionte plassen"
    assert nynorsk("den 1000000000. plassen") == "den milliardte plassen"


def test_swedish_krone_symbol_requires_swedish_locale():
    from hyperion.text_norm.swedish_number_normalizer import (
        SwedishDigitsToWordsNumberNormalizer,
    )

    assert SwedishDigitsToWordsNumberNormalizer()("kr 20") == "kr 20"
    assert (
        SwedishDigitsToWordsNumberNormalizer(currency_locale="swe-swe")("kr 20")
        == "tjugo kronor"
    )
    assert (
        SwedishDigitsToWordsNumberNormalizer(currency_locale="sv-SE")("−20,50 kr")
        == "minus tjugo kronor och femtio öre"
    )

    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    assert TextNormalizerFactory.create("swe", dialect="swe-swe")("Pris: kr 20") == (
        "pris tjugo kronor"
    )
    assert TextNormalizerFactory.create("swe")("Pris: kr 20") == "pris kr 20"


def test_danish_krone_symbol_requires_matching_locale():
    from hyperion.text_norm.danish_number_normalizer import (
        DanishDigitsToWordsNumberNormalizer,
    )

    assert DanishDigitsToWordsNumberNormalizer()("kr 20") == "kr 20"
    assert (
        DanishDigitsToWordsNumberNormalizer(currency_locale="dan-dnk")("kr. 20,50")
        == "tyve kroner og halvtreds øre"
    )
    assert (
        DanishDigitsToWordsNumberNormalizer(currency_locale="da-DK")("−20,01 kr")
        == "minus tyve kroner og en øre"
    )
    assert (
        DanishDigitsToWordsNumberNormalizer(currency_locale="da-GL")("kr 20")
        == "tyve kroner"
    )
    assert (
        DanishDigitsToWordsNumberNormalizer(currency_locale="dan-grl")("kr 20")
        == "tyve kroner"
    )
    assert (
        DanishDigitsToWordsNumberNormalizer(currency_locale="da-FO")("kr 20")
        == "tyve kroner"
    )
    assert (
        DanishDigitsToWordsNumberNormalizer(currency_locale="dan-FRO")("kr 20")
        == "tyve kroner"
    )
    assert DanishDigitsToWordsNumberNormalizer(currency_locale="da-FO")("DKK 20") == (
        "tyve kroner"
    )

    from hyperion.text_norm.text_normalizer_factory import TextNormalizerFactory

    assert TextNormalizerFactory.create("dan", dialect="dan-dnk")("Pris: kr 20") == (
        "pris tyve kroner"
    )
    assert TextNormalizerFactory.create("dan", dialect="dan-grl")("Pris: kr 20") == (
        "pris tyve kroner"
    )
    assert TextNormalizerFactory.create("dan")("Pris: kr 20") == "pris kr 20"


def test_chinese_cardinals_match_mandarin_number_examples():
    from hyperion.text_norm.chinese_number_normalizer import (
        ChineseDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.chinese_text_normalizer import ChineseTextNormalizer

    normalize = ChineseDigitsToWordsNumberNormalizer()
    examples = {
        "0": "零",
        "1": "一",
        "2": "二",
        "9": "九",
        "10": "十",
        "11": "十一",
        "19": "十九",
        "20": "二十",
        "21": "二十一",
        "100": "一百",
        "101": "一百零一",
        "110": "一百一十",
        "200": "二百",
        "1000": "一千",
        "1001": "一千零一",
        "1010": "一千零一十",
        "10000": "一万",
        "10001": "一万零一",
        "10010": "一万零一十",
        "10011": "一万零一十一",
        "100000": "十万",
        "1000000": "一百万",
        "100000000": "一亿",
        "100000001": "一亿零一",
        "123456789": "一亿二千三百四十五万六千七百八十九",
        # Chingram documents four-digit grouping with 万 and 亿; these
        # boundary cases validate the renderer's complete supported range.
        "10000000001": "一百亿零一",
        "999000000001": "九千九百九十亿零一",
        "999999999999": "九千九百九十九亿九千九百九十九万九千九百九十九",
        "1000000000000": "1000000000000",
    }
    _assert_sourced_number_examples(normalize, examples)
    ordinal_examples = {
        "第1个句子": "第一个句子",
        "第3本书": "第三本书",
        "第21章": "第二十一章",
        "第10000名": "第一万名",
    }
    for source, expected in ordinal_examples.items():
        assert normalize(source) == expected, source
    for unsupported in ("第01名", "第21.2名", "第1000000000000名", "第21st名"):
        assert normalize(unsupported) == unsupported
    assert ChineseTextNormalizer()("这是第21章。") == "这是第二十一章"

    expression_examples = {
        "1.5": "一点五",
        "0.05": "零点零五",
        "-2.5": "负二点五",
        "-12.5": "负十二点五",
        "+5": "正五",
        "+2.5": "正二点五",
        "50%": "百分之五十",
        "93%": "百分之九十三",
        "-12.5%": "负百分之十二点五",
        "+5%": "正百分之五",
    }
    for digits, words in expression_examples.items():
        assert normalize(digits) == words
    scientific_examples = {
        "5.67×10^8": "五点六七乘以十的八次方",
        "5.67e8": "五点六七乘以十的八次方",
        "1.23E-4": "一点二三乘以十的负四次方",
        "−6.02×10^+3": "负六点零二乘以十的正三次方",
    }
    for source, expected in scientific_examples.items():
        assert normalize(source) == expected, source
    currency_scientific_examples = {
        "CNY 1e3": "一乘以十的三次方元",
        "1e3 RMB": "一乘以十的三次方元",
        "−USD 2.5E-2": "负二点五乘以十的负二次方美元",
        "JPY 1×10^3": "一乘以十的三次方日元",
        "CAD 1e3": "一乘以十的三次方加拿大元",
        "+SGD 2.0e+4": "正二点零乘以十的正四次方新加坡元",
    }
    for source, expected in currency_scientific_examples.items():
        assert normalize(source) == expected, source
    currency_examples = {
        "CNY 1": "一元",
        "CNY 0": "零元",
        "RMB 1.50": "一元五角",
        "CNY 1.10": "一元一角",
        "CNY 1.01": "一元零一分",
        "CNY 1.11": "一元一角一分",
        "人民币0.05": "五分钱",
        "CNY 0.00": "零元",
        "CNY 0.10": "一角钱",
        "-CNY 1.05": "负一元零五分",
        "+CNY 1.05": "正一元零五分",
        "CNY +5": "正五元",
        "1,234.56 CNY": "一千二百三十四元五角六分",
        "CNY ¥2": "二元",
        "¥2 CNY": "二元",
        "2 RMB": "二元",
        "HKD 1.50": "一港元五十分",
        "1.05 HKD": "一港元五分",
        "SGD 1.50": "一新加坡元五十分",
        "SGD 0.50": "零新加坡元五十分",
        "−SGD 2.05": "负二新加坡元五分",
        "+SGD 1.50": "正一新加坡元五十分",
        "1,234.50 SGD": "一千二百三十四新加坡元五十分",
        "USD 1.50": "一美元五十分",
        "AUD 1.05": "一澳大利亚元五分",
        "1.25 CAD": "一加拿大元二十五分",
        # Macao official Chinese materials use 澳門元 and 毫; one pataca
        # consists of 100 avos, with 10 avos expressed as one 毫.
        "MOP 1.50": "一澳门元五毫",
        "MOP 1.05": "一澳门元五仙",
        "MOP 1.15": "一澳门元一毫五仙",
        "MOP 0.05": "零澳门元五仙",
        "−MOP 2.55": "负二澳门元五毫五仙",
        # Taiwan's currency law defines yuan, jiao, and fen, with ten fen
        # to one jiao and ten jiao to one yuan.
        "TWD 1.50": "一新台币五角",
        "TWD 1.05": "一新台币五分",
        "TWD 0.05": "零新台币五分",
        "−TWD 2.55": "负二新台币五角五分",
        "IDR 5": "五印度尼西亚卢比",
        "JPY 100": "一百日元",
        "KRW 1": "一韩元",
        "NZD 2": "二新西兰元",
        "10 PHP": "十菲律宾比索",
    }
    for digits, words in currency_examples.items():
        assert normalize(digits) == words
    for preserved in (
        "001.5",
        "1,5",
        "2024-01-02",
        "08:30",
        "$5.25",
        "¥5",
        "￥5",
        "USD 1.234",
        "CNY 1.234",
        "¥1.234 CNY",
        "+CNY +5",
        "CNY 12,34",
        "CNY 5%",
        "MYR 1.50",
        "IDR 1.50",
        "JPY 1.00",
        "KRW 1.00",
        "NZD 1.50",
        "PHP 1.50",
        "HKD 1.234",
        "SGD 1.234",
        "+SGD +5.00",
        "+5 + 2",
        "2+3",
        "1e+",
        "1e3.4",
        "2×2^3",
        "1e3%",
        "CNY 01e3",
        "CNY 1e3%",
        "CAD 1e3%",
        "1000000000000",
    ):
        assert normalize(preserved) == preserved
    text_normalizer = ChineseTextNormalizer()
    assert text_normalizer("我有21本书") == "我有二十一本书"
    for digits, words in expression_examples.items():
        assert text_normalizer(digits) == words
    for source, expected in scientific_examples.items():
        assert text_normalizer(source) == expected
    for source, expected in currency_scientific_examples.items():
        assert text_normalizer(source) == expected
    for digits, words in currency_examples.items():
        assert text_normalizer(digits) == words
    assert ChineseDigitsToWordsNumberNormalizer(dialect="zh-CN")("+¥1.05") == (
        "正一元零五分"
    )
    assert ChineseDigitsToWordsNumberNormalizer()("+¥1.05") == "+¥1.05"
    for attached_word in ("Ж12", "12Ж", "অ12", "12অ"):
        assert normalize(attached_word) == attached_word
    assert normalize("1.5 -2 2024-01-02") == "一点五 负二 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_japanese_cardinals_match_kanji_number_examples():
    from hyperion.text_norm.japanese_number_normalizer import (
        JapaneseDigitsToWordsNumberNormalizer,
    )

    normalize = JapaneseDigitsToWordsNumberNormalizer()
    examples = {
        "0": "零",
        "1": "一",
        "2": "二",
        "9": "九",
        "10": "十",
        "11": "十一",
        "19": "十九",
        "20": "二十",
        "21": "二十一",
        "100": "百",
        "101": "百一",
        "200": "二百",
        "1000": "千",
        "1001": "千一",
        "10000": "一万",
        "10001": "一万一",
        "100000": "十万",
        "1000000": "百万",
        "100000000": "一億",
        "1000000000000": "一兆",
        "10000000000000000": "一京",
        "123456789": "一億二千三百四十五万六千七百八十九",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("第1章") == "第一章"
    assert normalize("第１次") == "第一次"
    assert normalize("第2編第2章第2節第1図") == "第二編第二章第二節第一図"
    assert JapaneseTextNormalizer()("本が21冊あります") == "本が二十一冊あります"
    assert normalize("1.5 -2 2024-01-02") == "一点五 マイナス二 2024-01-02"
    assert normalize("1000000000000000000") == "1000000000000000000"
    for unsupported in (
        "2024年",
        "3月",
        "21日",
        "12時30分",
        "1分の2",
        "5ドル",
        "$12",
        "2/3",
        "3×4",
        "Ж12",
        "12Ж",
        "二12",
        "12二",
        "第01章",
        "第0章",
        "第1000000000000000000章",
        "第1.5章",
        "第-1章",
    ):
        assert normalize(unsupported) == unsupported
    japanese_text_normalize = JapaneseTextNormalizer()
    assert japanese_text_normalize("2024年 3月 21日 12時30分") == (
        "2024年 3月 21日 12時30分"
    )
    assert japanese_text_normalize("本21冊") == "本二十一冊"
    assert japanese_text_normalize("第1回の会議") == "第一回の会議"
    assert normalize("−5") == "マイナス五"


def test_german_digits_to_words_supports_explicit_namibian_and_south_african_currencies():
    """Check regional German currency names against CLDR and Namibia sources."""
    from hyperion.text_norm.german_number_normalizer import (
        GermanDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.german_text_normalizer import GermanTextNormalizer

    normalize = GermanDigitsToWordsNumberNormalizer()
    examples = {
        "NAD 1": "ein Namibia-Dollar",
        "N$2": "zwei Namibia-Dollar",
        "NAD 1,50": "ein Namibia-Dollar und fünfzig Cent",
        "N$ 0.01": "null Namibia-Dollar und ein Cent",
        "1.000,50 NAD": "eintausend Namibia-Dollar und fünfzig Cent",
        "−ZAR 2,05": "minus zwei Rand und fünf Cent",
        "+NAD 1": "plus ein Namibia-Dollar",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in ("NAD 01,50", "N$ 1.234", "N$1,234", "$1,50"):
        assert normalize(unsupported) == unsupported, unsupported
    assert GermanTextNormalizer()("Wert: NAD 1,50 und N$ 0,05") == (
        "wert ein namibia dollar und fünfzig cent und null namibia dollar "
        "und fünf cent"
    )


def test_japanese_digits_to_words_supports_decimals_signs_and_percentages():
    from hyperion.text_norm.japanese_number_normalizer import (
        JapaneseDigitsToWordsNumberNormalizer,
    )

    normalize = JapaneseDigitsToWordsNumberNormalizer()
    examples = {
        "+5": "プラス五",
        "+2.5": "プラス二点五",
        "+50%": "プラス五十パーセント",
        "＋5": "プラス五",
        "3.14": "三点一四",
        "0.05": "零点零五",
        "12.00%": "十二点零零パーセント",
        "50%": "五十パーセント",
        "-2.5%": "マイナス二点五パーセント",
        "−12": "マイナス十二",
        "+5円": "プラス五円",
        "JPY +5": "プラス五円",
        "1e3": "一かける十の三乗",
        "1.23 × 10^4": "一点二三かける十の四乗",
        "9.8×10^-3": "九点八かける十のマイナス三乗",
        "1.05E-3": "一点零五かける十のマイナス三乗",
        "2 × 10^+5": "二かける十のプラス五乗",
        "-9.8e-3": "マイナス九点八かける十のマイナス三乗",
        "JPY 1e3": "一かける十の三乗円",
        "−JPY 2.5E-2": "マイナス二点五かける十のマイナス二乗円",
        "2×10^3円": "二かける十の三乗円",
        "1e3 JPY": "一かける十の三乗円",
        "JPY 01e3": "JPY 01e3",
        "JPY 1e3%": "JPY 1e3%",
        "¥1e3": "¥1e3",
        "2 + 3": "2 + 3",
        "2+3": "2+3",
        "$12.50": "$12.50",
        "5.5円": "5.5円",
        "2024-01-02": "2024-01-02",
        "01.5": "01.5",
        "01.2e3": "01.2e3",
        "1e3.4": "1e3.4",
        "1e999999999999999999999": "1e999999999999999999999",
        "1e3%": "1e3%",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected
    japanese_locale = JapaneseDigitsToWordsNumberNormalizer("ja-JP")
    assert japanese_locale("+¥5") == "プラス五円"
    assert japanese_locale("¥1e3") == "一かける十の三乗円"
    assert JapaneseTextNormalizer()("値は2.5×10^-3です。") == (
        "値は二点五かける十のマイナス三乗です"
    )
    assert (
        JapaneseTextNormalizer()("値は+2.5%です。") == "値はプラス二点五パーセントです"
    )
    assert JapaneseTextNormalizer()("計算: 2 + 3") == "計算 2 + 3"
    assert JapaneseTextNormalizer()("値はJPY 1e3です") == ("値は一かける十の三乗円です")
    assert JapaneseTextNormalizer()("値はJPY 2×10^3です。") == (
        "値は二かける十の三乗円です"
    )


def test_afrikaans_cardinals_follow_unit_before_tens_order():
    from hyperion.text_norm.afrikaans_number_normalizer import (
        AfrikaansDigitsToWordsNumberNormalizer,
    )

    normalize = AfrikaansDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nul",
        "1": "een",
        "2": "twee",
        "10": "tien",
        "11": "elf",
        "12": "twaalf",
        "13": "dertien",
        "19": "negentien",
        "20": "twintig",
        "21": "een-en-twintig",
        "32": "twee-en-dertig",
        "40": "veertig",
        "80": "tagtig",
        "99": "nege-en-negentig",
        "100": "honderd",
        "101": "honderd een",
        "200": "twee honderd",
        "365": "drie honderd vyf-en-sestig",
        "1000": "duisend",
        "1001": "duisend een",
        "2025": "twee duisend vyf-en-twintig",
        "10000": "tien duisend",
        "100000": "honderd duisend",
        "1000000": "een miljoen",
        "2000000": "twee miljoen",
        "1000000000": "een miljard",
        "1234567890": (
            "een miljard twee honderd vier-en-dertig miljoen vyf honderd "
            "sewe-en-sestig duisend agt honderd negentig"
        ),
        "999999999999": (
            "nege honderd nege-en-negentig miljard nege honderd "
            "nege-en-negentig miljoen nege honderd nege-en-negentig "
            "duisend nege honderd nege-en-negentig"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    text_normalize = AfrikaansTextNormalizer()
    assert text_normalize("Ek het 21 boeke") == "ek het een en twintig boeke"
    assert text_normalize("'n miljoen mense") == "een miljoen mense"
    assert text_normalize("ag-en-tagtig mense") == "agt en tagtig mense"
    assert text_normalize("ag asseblief") == "ag asseblief"
    assert normalize("1.5 -2 2024-01-02") == "1.5 negatief twee 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_afrikaans_digits_to_words_supports_decimal_sign_percent_and_zar():
    from hyperion.text_norm.afrikaans_number_normalizer import (
        AfrikaansDigitsToWordsNumberNormalizer,
    )

    normalize = AfrikaansDigitsToWordsNumberNormalizer()
    examples = {
        "2,5": "twee komma vyf",
        "+5": "positief vyf",
        "+2,05": "positief twee komma nul vyf",
        "3,14": "drie komma een vier",
        "−6": "negatief ses",
        "−0,05": "negatief nul komma nul vyf",
        "78,6%": "agt-en-sewentig komma ses persent",
        "+50%": "positief vyftig persent",
        "1 234,50": "duisend twee honderd vier-en-dertig komma vyf nul",
        "1.234,50": "duisend twee honderd vier-en-dertig komma vyf nul",
        "R5,50": "vyf rand en vyftig sent",
        "+R5,50": "positief vyf rand en vyftig sent",
        "R12,99": "twaalf rand en nege-en-negentig sent",
        "R250,00": "twee honderd vyftig rand",
        "R0,05": "nul rand en vyf sent",
        "ZAR 0,05": "nul rand en vyf sent",
        "+ZAR 0,05": "positief nul rand en vyf sent",
        "−ZAR 0,05": "negatief nul rand en vyf sent",
        "R1 000 000 000": "een miljard rand",
        "ZAR 1 miljoen": "een miljoen rand",
        "R 1,5 miljoen": "een miljoen vyf honderd duisend rand",
        "2,25 miljoen NAD": "twee miljoen twee honderd vyftig duisend Namibiese dollar",
        "+2,25 miljoen NAD": "positief twee miljoen twee honderd vyftig duisend Namibiese dollar",
        "−BWP 2 miljoen": "negatief twee miljoen pula",
        "+BWP 2,05": "positief twee pula en vyf thebe",
        "+R 1,5 miljoen": "positief een miljoen vyf honderd duisend rand",
        "++R5,50": "++R5,50",
        "R +5,50": "R +5,50",
        "+ +5": "+ +5",
        "R 1,0001 miljoen": "R 1,0001 miljoen",
        "ZAR 1000 miljard": "ZAR 1000 miljard",
        "BWP 5,50": "vyf pula en vyftig thebe",
        "BWP 1,01": "een pula en een thebe",
        "BWP 0,05": "nul pula en vyf thebe",
        "−BWP 2,75": "negatief twee pula en vyf-en-sewentig thebe",
        "2,50 BWP": "twee pula en vyftig thebe",
        "BWP 5,00": "vyf pula",
        "P5,50": "P5,50",
        "BWP 1,234": "BWP 1,234",
        "ZAR 1 000 000 000,01": "een miljard rand en een sent",
        "ZAR 1 234,50": "duisend twee honderd vier-en-dertig rand en vyftig sent",
        "−R5,50": "negatief vyf rand en vyftig sent",
        "+5 + 2": "+5 + 2",
        "5 + 2": "5 + 2",
        "++R5,50": "++R5,50",
        "R1,234": "R1,234",
        "R1 234.567,89": "R1 234.567,89",
        "1 234.567,89": "1 234.567,89",
        "01,2": "01,2",
        "2024-03-08": "2024-03-08",
        "1e-6": "een maal met tien tot die mag van negatief ses",
        "6,02 × 10^23": (
            "ses komma nul twee maal met tien tot die mag van drie-en-twintig"
        ),
        "3,12×10^-5": (
            "drie komma een twee maal met tien tot die mag van negatief vyf"
        ),
        "1,25E+3": ("een komma twee vyf maal met tien tot die mag van positief drie"),
        "R 2,5×10^3": "R 2,5×10^3",
        "2,5×10^3 ZAR": "2,5×10^3 ZAR",
        "01,2e3": "01,2e3",
        "1,2e3.4": "1,2e3.4",
        "1,2e99999999999999999999": "1,2e99999999999999999999",
        "21st": "21st",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    from hyperion.text_norm.afrikaans_text_normalizer import AfrikaansTextNormalizer

    text_normalize = AfrikaansTextNormalizer()
    assert normalize("+5 + 2") == "+5 + 2"
    assert normalize("5 - 2") == "5 - 2"
    assert text_normalize("Bedrag: R 1,5 miljoen") == (
        "bedrag een miljoen vyf honderd duisend rand"
    )
    assert text_normalize("Bedrag: +R5,50") == (
        "bedrag positief vyf rand en vyftig sent"
    )
    assert text_normalize("Bedrag: R 1,0001 miljoen") == "bedrag r 1,0001 miljoen"


def test_afrikaans_text_normalizer_handles_billions_symmetrically():
    from hyperion.text_norm.afrikaans_number_normalizer import (
        AfrikaansWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.afrikaans_text_normalizer import AfrikaansTextNormalizer

    forward = AfrikaansWordToDigitsNumberNormalizer()
    text_normalize = AfrikaansTextNormalizer()
    cases = {
        "een miljard": "1000000000",
        "twee miljard een miljoen": "2001000000",
        "nege honderd nege-en-negentig miljard nege honderd "
        "nege-en-negentig miljoen nege honderd nege-en-negentig "
        "duisend nege honderd nege-en-negentig": "999999999999",
        "een miljoen twee miljard": "een miljoen twee miljard",
    }
    for words, digits in cases.items():
        assert forward(words) == digits
        if digits.isdigit():
            assert text_normalize(digits) == text_normalize(words)

    assert AfrikaansTextNormalizer()("Die bedrag is R5,50 en −2,5.") == (
        "die bedrag is vyf rand en vyftig sent en negatief twee komma vyf"
    )
    assert AfrikaansTextNormalizer()("6,02 × 10^23 is groot.") == (
        "ses komma nul twee maal met tien tot die mag van drie en twintig is groot"
    )


def test_basque_cardinals_follow_vigesimal_and_scale_examples():
    from hyperion.text_norm.basque_number_normalizer import (
        BasqueDigitsToWordsNumberNormalizer,
    )

    normalize = BasqueDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zero",
        "1": "bat",
        "2": "bi",
        "9": "bederatzi",
        "10": "hamar",
        "11": "hamaika",
        "12": "hamabi",
        "19": "hemeretzi",
        "20": "hogei",
        "21": "hogeita bat",
        "30": "hogeita hamar",
        "40": "berrogei",
        "41": "berrogeita bat",
        "60": "hirurogei",
        "80": "laurogei",
        "99": "laurogeita hemeretzi",
        "100": "ehun",
        "101": "ehun eta bat",
        "200": "berrehun",
        "300": "hirurehun",
        "1000": "mila",
        "1001": "mila eta bat",
        "1200": "mila eta berrehun",
        "1202": "mila berrehun eta bi",
        "10000": "hamar mila",
        "100000": "ehun mila",
        "1000000": "milioi bat",
        "2000000": "bi milioi",
        "1000000000": "mila milioi",
        "1234567890": (
            "mila milioi berrehun eta hogeita hamalau milioi "
            "bostehun eta hirurogeita zazpi mila "
            "zortziehun eta laurogeita hamar"
        ),
        "999999999999": (
            "bederatziehun eta laurogeita hemeretzi mila milioi "
            "bederatziehun eta laurogeita hemeretzi milioi "
            "bederatziehun eta laurogeita hemeretzi mila "
            "bederatziehun eta laurogeita hemeretzi"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert BasqueTextNormalizer()("21 liburu ditut") == "hogeita bat liburu ditut"
    basque_text_normalizer = BasqueTextNormalizer()
    assert basque_text_normalizer("hamairu txori") == "hamahiru txori"
    assert basque_text_normalizer("hamazortzi txori") == "hemezortzi txori"
    assert (
        basque_text_normalizer("laurogeita hamazortzi txori")
        == "laurogeita hemezortzi txori"
    )
    sourced_expressions = {
        "6,7": "sei koma zazpi",
        "−6,7": "minus sei koma zazpi",
        "% 3,5": "ehuneko hiru koma bost",
        "% 70,2": "ehuneko hirurogeita hamar koma bi",
        "−% 3": "minus ehuneko hiru",
        "3%": "ehuneko hiru",
        "27,25 €": "hogeita zazpi euro eta hogeita bost zentimo",
        "1.000.000.000 €": "mila milioi euro",
        "5×10^4": "bost bider hamar ber lau",
        "7×10^-7": "zazpi bider hamar ber minus zazpi",
        "2,43×10^13": "bi koma lau hiru bider hamar ber hamahiru",
        "+3e+2": "plus hiru bider hamar ber plus bi",
    }
    for numeral, words in sourced_expressions.items():
        assert normalize(numeral) == words
        assert BasqueTextNormalizer()(numeral) == words
    assert normalize("-3%") == "minus ehuneko hiru"
    assert normalize("+3,5") == "+3,5"
    assert normalize("2,75,3") == "2,75,3"
    assert normalize("% -3") == "% -3"
    assert normalize("% 03") == "% 03"
    assert normalize("% 3.5") == "% 3.5"
    for unsupported_scientific in (
        "12e3",
        "0,5e2",
        "5e",
        "5e4,2",
        "3e9999999999",
    ):
        assert normalize(unsupported_scientific) == unsupported_scientific
    assert normalize("8,9 - 6,7 = 2,2") == "8,9 - 6,7 = 2,2"
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus bi 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_basque_forward_parser_uses_vigesimal_and_scale_composition():
    from hyperion.text_norm.basque_number_normalizer import (
        BasqueWordToDigitsNumberNormalizer,
    )

    normalize = BasqueWordToDigitsNumberNormalizer()
    examples = {
        "zero": "0",
        "hutsa": "hutsa",
        "huts": "huts",
        "etxe hutsa": "etxe hutsa",
        "bost eta huts": "5 eta 0",
        "huts eta huts": "0 eta 0",
        "bat": "bat",
        "bi": "2",
        "hamaika": "11",
        "hogei": "20",
        "hogeita bat": "21",
        "hogeita hamar": "30",
        "berrogeita bi": "42",
        "hirurogeita hamar": "70",
        "laurogeita hemeretzi": "99",
        "ehun": "100",
        "ehun eta bat": "101",
        "ehun eta hogeita bi": "122",
        "berrehun": "200",
        "mila": "1000",
        "mila eta bat": "1001",
        "mila eta ehun": "1100",
        "mila eta berrehun": "1200",
        "mila berrehun eta bi": "1202",
        "bi mila": "2000",
        "bimila": "2000",
        "hirumila": "3000",
        "laumila": "4000",
        "ehun mila": "100000",
        "milioi bat": "1000000",
        "bi milioi": "2000000",
        "milioi bi": "2000000",
        "hamar milioi": "10000000",
        "mila milioi": "1000000000",
        "bat miliar": "1000000000",
        "miliar bat": "1000000000",
        "bi mila milioi": "2000000000",
        "mila milioi eta bat": "1000000001",
        "milioi bat eta bat": "1000001",
        "milioi bat mila eta bat": "1001001",
        "hiru milioi bostehun eta laurogeita bi mila seiehun eta hirurogeita hamar": "3582670",
        "mila milioi berrehun eta hogeita hamalau milioi "
        "bostehun eta hirurogeita zazpi mila "
        "zortziehun eta laurogeita hamar": "1234567890",
        "bederatziehun eta laurogeita hemeretzi mila milioi "
        "bederatziehun eta laurogeita hemeretzi milioi "
        "bederatziehun eta laurogeita hemeretzi mila "
        "bederatziehun eta laurogeita hemeretzi": "999999999999",
        "21 liburu ditut": "21 liburu ditut",
        "bat liburu": "bat liburu",
        "bi eta hiru": "bi eta hiru",
        "hogeita hogeita": "hogeita hogeita",
        "bat mila": "bat mila",
        "bat milioi": "bat milioi",
        "milioi": "milioi",
        "hogeita bat euro": "hogeita bat euro",
        "hiru milioi, bostehun eta laurogeita bi mila, seiehun eta hirurogeita hamar euro": (
            "hiru milioi, bostehun eta laurogeita bi mila, seiehun eta "
            "hirurogeita hamar euro"
        ),
        "1.5 -2 2024-01-02": "1.5 -2 2024-01-02",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert BasqueTextNormalizer()("bat miliar") == "mila milioi"
    assert BasqueTextNormalizer()("miliar bat") == "mila milioi"


def test_swahili_cardinals_match_university_and_oer_examples():
    from hyperion.text_norm.swahili_number_normalizer import (
        SwahiliDigitsToWordsNumberNormalizer,
    )

    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "0": "sifuri",
        "1": "moja",
        "2": "mbili",
        "9": "tisa",
        "10": "kumi",
        "11": "kumi na moja",
        "19": "kumi na tisa",
        "20": "ishirini",
        "25": "ishirini na tano",
        "30": "thelathini",
        "40": "arobaini",
        "50": "hamsini",
        "60": "sitini",
        "70": "sabini",
        "80": "themanini",
        "90": "tisini",
        "99": "tisini na tisa",
        "100": "mia moja",
        "101": "mia moja na moja",
        "200": "mia mbili",
        "500": "mia tano",
        "1000": "elfu moja",
        "1001": "elfu moja na moja",
        "1500": "elfu moja na mia tano",
        "2000": "elfu mbili",
        "10000": "elfu kumi",
        "100000": "laki moja",
        "1000000": "milioni moja",
        "2000000": "milioni mbili",
        "100000000": "milioni mia moja",
    }
    _assert_sourced_number_examples(normalize, examples)
    billion_examples = {
        # University of Kansas attests bilioni moja and bilioni mbili;
        # Almasi et al. explicitly gives coefficient-before-scale order for
        # 100 billion to avoid ambiguity at larger scales.
        "1000000000": "bilioni moja",
        "2000000000": "bilioni mbili",
        "10000000000": "kumi bilioni",
        "100000000000": "mia moja bilioni",
        "100000000001": "mia moja bilioni na moja",
    }
    for numeral, words in billion_examples.items():
        assert normalize(numeral) == words
    assert SwahiliTextNormalizer()("Nina vitabu 21") == "nina vitabu ishirini na moja"
    text_normalize = SwahiliTextNormalizer()
    assert text_normalize("kumi na nne elfu") == text_normalize("14000")
    assert text_normalize("mia moja milioni") == text_normalize("100000000")
    assert text_normalize("mia moja bilioni") == "mia moja bilioni"
    assert text_normalize("1000000000") == "bilioni moja"
    assert text_normalize("100000000000") == "mia moja bilioni"
    assert normalize("1.5 -2 2024-01-02") == ("moja nukta tano hasi mbili 2024-01-02")
    assert normalize("999999999999") == (
        "mia tisa na tisini na tisa bilioni milioni mia tisa na tisini na tisa "
        "laki tisa na elfu tisini na tisa na mia tisa na tisini na tisa"
    )
    assert normalize("1000000000000") == "1000000000000"
    ambiguous_grouping = "elfu thelathini na nne, mia nane, tisini na tisa"
    assert text_normalize(ambiguous_grouping) == (
        "elfu thelathini na nne mia nane tisini na tisa"
    )


def test_swahili_decimals_signs_percentages_and_explicit_shilling_currencies():
    from hyperion.text_norm.swahili_number_normalizer import (
        SwahiliDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.swahili_text_normalizer import SwahiliTextNormalizer

    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "2.01": "mbili nukta sifuri moja",
        "20.59": "ishirini nukta tano tisa",
        "0.05": "sifuri nukta sifuri tano",
        "−12": "hasi kumi na mbili",
        "-3.5": "hasi tatu nukta tano",
        "68%": "asilimia sitini na nane",
        "50%": "asilimia hamsini",
        "26.25%": "asilimia ishirini na sita nukta mbili tano",
        "-5%": "hasi asilimia tano",
        "KES 26.70": "shilingi za Kenya ishirini na sita na senti sabini",
        "TZS 1.50": "shilingi ya Tanzania moja na senti hamsini",
        "KES 50": "shilingi za Kenya hamsini",
        "KSh 50": "shilingi za Kenya hamsini",
        "KES 1.50": "shilingi ya Kenya moja na senti hamsini",
        "KES 1,000": "shilingi za Kenya elfu moja",
        "KES 1,000.50": "shilingi za Kenya elfu moja na senti hamsini",
        "KSh 1.50": "shilingi ya Kenya moja na senti hamsini",
        "1.50 TSh": "shilingi ya Tanzania moja na senti hamsini",
        "TSh 1.05": "shilingi ya Tanzania moja na senti tano",
        "0.50 TZS": "shilingi za Tanzania sifuri na senti hamsini",
        "-KES 5.50": "hasi shilingi za Kenya tano na senti hamsini",
        "+KES 5.50": "chanya shilingi za Kenya tano na senti hamsini",
        "KES 001.20": "KES 001.20",
        "KES 1.234": "KES 1.234",
        "KES 12,34.50": "KES 12,34.50",
        "USD 1": "dola ya Marekani moja",
        "USD 5.50": "dola za Marekani tano na senti hamsini",
        "US$0.05": "dola za Marekani sifuri na senti tano",
        "-USD 2.05": "hasi dola za Marekani mbili na senti tano",
        "KMF 1": "faranga ya Komoro moja",
        "MZN 2": "metikali za Msumbiji mbili",
        "MZN 2.50": "MZN 2.50",
        "$5.50": "$5.50",
        "Sh 50": "Sh 50",
        "2.5e3": "mbili nukta tano mara kumi kipeo cha tatu",
        "2.5E3": "mbili nukta tano mara kumi kipeo cha tatu",
        "6.02×10^−4": "sita nukta sifuri mbili mara kumi kipeo cha hasi nne",
        "−1.2 x 10**+2": "hasi moja nukta mbili mara kumi kipeo cha chanya mbili",
        "1e1000000000": "moja mara kumi kipeo cha bilioni moja",
        "1e+": "1e+",
        "1e": "1e",
        "KES 1e3": "KES 1e3",
        "1e3%": "1e3%",
        "2024-01-02": "2024-01-02",
        "1/2": "1/2",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    text_normalize = SwahiliTextNormalizer()
    assert text_normalize("Bei ni KES 26.70.") == (
        "bei ni shilingi za Kenya ishirini na sita na senti sabini"
    )
    assert text_normalize("Asilimia ni 68%.") == "asilimia ni asilimia sitini na nane"
    assert text_normalize("2.5e3") == "mbili nukta tano mara kumi kipeo cha tatu"
    assert text_normalize("1e+") == "1e+"
    assert text_normalize("1e3%") == "1e3%"
    assert text_normalize("KES 1e3") == "kes 1e3"
    assert text_normalize("1e1000000000") == ("moja mara kumi kipeo cha bilioni moja")


def test_swahili_explicit_regional_currency_codes():
    from hyperion.text_norm.swahili_number_normalizer import (
        SwahiliDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.swahili_text_normalizer import SwahiliTextNormalizer

    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "UGX 1": "shilingi ya Uganda moja",
        "UGX 2": "shilingi za Uganda mbili",
        "-RWF 1": "hasi faranga ya Rwanda moja",
        "BIF 25": "faranga za Burundi ishirini na tano",
        "100 CDF": "faranga za Kongo mia moja",
        "UGX 1.50": "UGX 1.50",
        "RWF 1.00": "RWF 1.00",
        "BIF 001": "BIF 001",
        "USD 5": "dola za Marekani tano",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    text_normalize = SwahiliTextNormalizer()
    assert text_normalize("Nina UGX 2") == "nina shilingi za Uganda mbili"
    assert text_normalize("Bei ni RWF 300") == ("bei ni faranga za Rwanda mia tatu")
    assert text_normalize("Bei ni KSh 1.50") == (
        "bei ni shilingi ya Kenya moja na senti hamsini"
    )
    assert text_normalize("Bei ni UGX 1.50") == "bei ni ugx 1.50"


def test_swahili_explicit_somali_shilling_amounts_are_whole_units_only():
    from hyperion.text_norm.swahili_number_normalizer import (
        SwahiliDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.swahili_text_normalizer import SwahiliTextNormalizer

    normalize = SwahiliDigitsToWordsNumberNormalizer()
    examples = {
        "SOS 0": "shilingi za Somalia sifuri",
        "SOS 1": "shilingi ya Somalia moja",
        "2 SOS": "shilingi za Somalia mbili",
        "−SOS 5": "hasi shilingi za Somalia tano",
        "SOS 1,000": "shilingi za Somalia elfu moja",
        "SOS 1.00": "SOS 1.00",
        "SOS 0.50": "SOS 0.50",
        "SOS 01": "SOS 01",
        "+SOS 1": "chanya shilingi ya Somalia moja",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert SwahiliTextNormalizer()("Bei ni SOS 2.") == (
        "bei ni shilingi za Somalia mbili"
    )


def test_georgian_cardinals_match_vigesimal_and_scale_examples():
    from hyperion.text_norm.georgian_number_normalizer import (
        GeorgianDigitsToWordsNumberNormalizer,
    )

    normalize = GeorgianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ნული",
        "1": "ერთი",
        "2": "ორი",
        "9": "ცხრა",
        "10": "ათი",
        "11": "თერთმეტი",
        "12": "თორმეტი",
        "19": "ცხრამეტი",
        "20": "ოცი",
        "21": "ოცდაერთი",
        "30": "ოცდაათი",
        "31": "ოცდათერთმეტი",
        "40": "ორმოცი",
        "41": "ორმოცდაერთი",
        "60": "სამოცი",
        "80": "ოთხმოცი",
        "99": "ოთხმოცდაცხრამეტი",
        "100": "ასი",
        "101": "ას ერთი",
        "200": "ორასი",
        "250": "ორას ორმოცდაათი",
        "1000": "ათასი",
        "2000": "ორი ათასი",
        "2010": "ორი ათას ათი",
        "10000": "ათი ათასი",
        "1000000": "ერთი მილიონი",
        "1000000000": "ერთი მილიარდი",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert GeorgianTextNormalizer()("მე მაქვს 21 წიგნი") == "მე მაქვს ოცდაერთი წიგნი"
    text_normalize = GeorgianTextNormalizer()
    assert text_normalize("ორი მილიონ ხუთი ათას სამას თექვსმეტი") == text_normalize(
        "2005316"
    )
    assert text_normalize("ხუთ ათას") == "ხუთ ათას"
    assert normalize("1.5 -2 2024-01-02") == "1.5 მინუს ორი 2024-01-02"
    assert normalize("სახლი12") == "სახლი12"
    assert normalize("12სახლი") == "12სახლი"
    assert normalize("12 სახლი") == "თორმეტი სახლი"


def test_georgian_numeric_extensions():
    from hyperion.text_norm.georgian_number_normalizer import (
        GeorgianDigitsToWordsNumberNormalizer,
    )

    normalize = GeorgianDigitsToWordsNumberNormalizer()
    cases = {
        "8,93": "რვა მთელი ოთხმოცდაცამეტი მეასედი",
        "1,2": "ერთი მთელი ორი მეათედი",
        "2,001": "ორი მთელი ერთი მეათასედი",
        "−2": "მინუს ორი",
        "+3": "პლუს სამი",
        "3,5%": "სამი მთელი ხუთი მეათედი პროცენტი",
        "1 GEL": "ერთი ლარი",
        "2,40 ₾": "ორი ლარი და ორმოცი თეთრი",
        "GEL 0,05": "ხუთი თეთრი",
        "−1,25 GEL": "მინუს ერთი ლარი და ოცდახუთი თეთრი",
        "50 თეთრი": "ორმოცდაათი თეთრი",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    for source in (
        "1,2345",
        "01,2",
        "1.234,50",
        "2024-01-02",
        "12:30",
        "$12",
        "GEL 1,234",
    ):
        assert normalize(source) == source, source

    text_normalize = GeorgianTextNormalizer()
    assert text_normalize("8,93") == "რვა მთელი ოთხმოცდაცამეტი მეასედი"
    assert text_normalize("2,40 ₾") == "ორი ლარი და ორმოცი თეთრი"
    assert text_normalize("2024-01-02") == "2024-01-02"


def test_georgian_scientific_notation_preserves_signed_exponents():
    from hyperion.text_norm.georgian_number_normalizer import (
        GeorgianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.georgian_text_normalizer import GeorgianTextNormalizer

    normalize = GeorgianDigitsToWordsNumberNormalizer()
    text_normalize = GeorgianTextNormalizer()
    examples = {
        "5e3": "ხუთი გამრავლებული ათზე ხარისხის მაჩვენებელი სამი",
        "2e4 GEL": ("ორი გამრავლებული ათზე ხარისხის მაჩვენებელი ოთხი ლარი"),
        "GEL 2e4": ("ორი გამრავლებული ათზე ხარისხის მაჩვენებელი ოთხი ლარი"),
        "−GEL 2,5×10^-3": (
            "მინუს ორი მთელი ხუთი მეათედი გამრავლებული ათზე "
            "ხარისხის მაჩვენებელი მინუს სამი ლარი"
        ),
        "+2e3 GEL": "პლუს ორი გამრავლებული ათზე ხარისხის მაჩვენებელი სამი ლარი",
        "2,5×10^-3": (
            "ორი მთელი ხუთი მეათედი გამრავლებული ათზე "
            "ხარისხის მაჩვენებელი მინუს სამი"
        ),
        "−1e+2": ("მინუს ერთი გამრავლებული ათზე ხარისხის მაჩვენებელი პლუს ორი"),
    }
    for expression, expected in examples.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected

    for unsupported in (
        "1.5e2",  # Georgian scientific mantissas use a decimal comma.
        "01e2",  # A leading zero may indicate an identifier.
        "1,2345e2",  # More fractional places than the Georgian decimal rules.
        "1e1000000000000",  # Exponent exceeds the cardinal bound.
        "GEL 01e2",  # A leading zero may identify an identifier.
        "GEL 2,1234e2",  # More fractional places than the Georgian rules.
        "GEL 1e1000000000000",  # Exponent exceeds the cardinal bound.
        "2e4 USD",  # The currency is not identified by a supported code.
        "GEL 2e4%",  # Currency and percentage attachment is ambiguous.
        "2e4% GEL",  # Scientific percentage/currency combinations are unsupported.
        "1e",
    ):
        assert normalize(unsupported) == unsupported

    scientific_percentages = {
        "2e4%": "ორი გამრავლებული ათზე ხარისხის მაჩვენებელი ოთხი პროცენტი",
        "−3,5×10^-3%": (
            "მინუს სამი მთელი ხუთი მეათედი გამრავლებული ათზე "
            "ხარისხის მაჩვენებელი მინუს სამი პროცენტი"
        ),
        "+1e+2%": "პლუს ერთი გამრავლებული ათზე ხარისხის მაჩვენებელი პლუს ორი პროცენტი",
    }
    for expression, expected in scientific_percentages.items():
        assert normalize(expression) == expected
        assert text_normalize(expression) == expected


def test_galician_cardinals_use_masculine_canonical_forms():
    from hyperion.text_norm.galician_number_normalizer import (
        GalicianDigitsToWordsNumberNormalizer,
    )

    normalize = GalicianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "cero",
        "1": "un",
        "2": "dous",
        "9": "nove",
        "10": "dez",
        "11": "once",
        "12": "doce",
        "19": "dezanove",
        "20": "vinte",
        "21": "vinte e un",
        "22": "vinte e dous",
        "30": "trinta",
        "31": "trinta e un",
        "40": "corenta",
        "50": "cincuenta",
        "60": "sesenta",
        "70": "setenta",
        "80": "oitenta",
        "90": "noventa",
        "99": "noventa e nove",
        "100": "cen",
        "101": "cento un",
        "200": "douscentos",
        "300": "trescentos",
        "500": "cincocentos",
        "999": "novecentos noventa e nove",
        "1000": "mil",
        "1001": "mil un",
        "10000": "dez mil",
        "100000": "cen mil",
        "1000000": "un millón",
        "2000000": "dous millóns",
        "1000000000": "mil millóns",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("1.234.56") == "1.234.56"
    assert normalize("1.234,56") == ("mil douscentos trinta e catro coma cinco seis")
    assert normalize("1e3%") == ("un multiplicado por dez elevado a tres por cento")
    assert normalize("1,5e-3%") == (
        "un coma cinco multiplicado por dez elevado a menos tres por cento"
    )
    for unsupported in ("+1e3%", "01e3%", "1e3%%", "EUR 1e3%", "1e3% EUR"):
        assert normalize(unsupported) == unsupported, unsupported

    normalize_text = GalicianTextNormalizer()
    assert normalize_text("vinte e unha persoas") == "vinte e un persoas"
    assert normalize_text("vinte e dúas persoas") == "vinte e dous persoas"
    assert normalize_text("cento unha") == "cento un"
    assert normalize_text("douscentas") == "douscentos"
    assert normalize_text("duascentas") == "douscentos"
    assert normalize_text("duascentas unha") == "douscentos un"
    assert normalize_text("douscentas vinte e dúas persoas") == (
        "douscentos vinte e dous persoas"
    )
    assert normalize_text("duascentas vinte e dúas persoas") == (
        "douscentos vinte e dous persoas"
    )
    assert normalize_text("dúas mil") == "dous mil"
    assert normalize_text("un mil") == "un mil"
    assert normalize_text("unha mil") == "unha mil"
    assert normalize_text("unha millón") == "unha millón"
    assert normalize_text("dúas millóns") == "dúas millóns"
    assert normalize_text("unha casa e dúas mesas") == "unha casa e dúas mesas"
    assert normalize_text("A taxa é 1e3%.") == (
        "a taxa é un multiplicado por dez elevado a tres por cento"
    )
    assert normalize("1.5 -2 2024-01-02") == ("un coma cinco menos dous 2024-01-02")


def test_russian_cardinals_use_nominative_forms():
    from hyperion.text_norm.russian_number_normalizer import (
        RussianDigitsToWordsNumberNormalizer,
        RussianWordToDigitsNumberNormalizer,
    )

    normalize = RussianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "ноль",
        "1": "один",
        "2": "два",
        "9": "девять",
        "10": "десять",
        "11": "одиннадцать",
        "19": "девятнадцать",
        "20": "двадцать",
        "21": "двадцать один",
        "40": "сорок",
        "50": "пятьдесят",
        "99": "девяносто девять",
        "100": "сто",
        "101": "сто один",
        "200": "двести",
        "500": "пятьсот",
        "999": "девятьсот девяносто девять",
        "1000": "одна тысяча",
        "2000": "две тысячи",
        "5000": "пять тысяч",
        "10000": "десять тысяч",
        "100000": "сто тысяч",
        "1000000": "один миллион",
        "2000000": "два миллиона",
        "5000000": "пять миллионов",
        "1000000000": "один миллиард",
        "1234567890": (
            "один миллиард двести тридцать четыре миллиона "
            "пятьсот шестьдесят семь тысяч восемьсот девяносто"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    forward = RussianWordToDigitsNumberNormalizer()
    sourced_words = {
        "ноль": "0",
        "нуль": "0",
        "двадцать": "20",
        "двадцать один": "21",
        "сорок четыре": "44",
        "триста пятьдесят семь": "357",
        "одна тысяча": "1000",
        "две тысячи": "2000",
        "пять тысяч": "5000",
        "сто тысяч": "100000",
        "один миллион": "1000000",
        "два миллиона": "2000000",
        "пять миллионов": "5000000",
        "один миллиард двести тридцать четыре миллиона пятьсот шестьдесят семь тысяч восемьсот девяносто": "1234567890",
        "у меня двадцать одна книга": "у меня 21 книга",
        "один человек": "один человек",
        "двадцать, один": "20, один",
        "пять тысяч рублей": "пять тысяч рублей",
        "пять тысяч и сто рублей": "пять тысяч и сто рублей",
        "пять целых три десятых": "пять целых три десятых",
        "пять процентов": "пять процентов",
        "двадцать первого мая": "двадцать первого мая",
        "один миллион миллиард": "один миллион миллиард",
    }
    for source, expected in sourced_words.items():
        assert forward(source) == expected, source
    assert RussianTextNormalizer()("У меня 21 книга") == "у меня двадцать один книга"
    russian_text = RussianTextNormalizer()
    assert russian_text("Цена: US$1,01.") == "цена один доллар США один цент"
    assert russian_text("Курс: €0,01.") == "курс ноль евро один цент"
    assert russian_text("Цена: CA$1,87.") == (
        "цена один канадский доллар восемьдесят семь центов"
    )
    assert russian_text("Цена: ₪1,50.") == (
        "цена один новый израильский шекель пятьдесят агорот"
    )
    assert russian_text("Сумма $5,20.") == "сумма $5,20"
    assert normalize("1,2e3") == "один запятая два умножить на десять в степени три"
    assert normalize("−3,05E−4") == (
        "минус три запятая ноль пять умножить на десять в степени минус четыре"
    )
    assert normalize("2 × 10^+5") == ("два умножить на десять в степени плюс пять")
    assert normalize("9,10956E−28") == (
        "девять запятая один ноль девять пять шесть "
        "умножить на десять в степени минус двадцать восемь"
    )
    byn_examples = {
        "BYN 1": "один белорусский рубль",
        "2 BYN": "два белорусских рубля",
        "BYN 5": "пять белорусских рублей",
        "BYN 1,01": "один белорусский рубль одна копейка",
        "BYN 0,01": "ноль белорусских рублей одна копейка",
        "-BYN 2,02": "минус два белорусских рубля две копейки",
    }
    for source, expected in byn_examples.items():
        assert normalize(source) == expected, source
    international_currency_examples = {
        "USD 1": "один доллар США",
        "USD 2": "два доллара США",
        "USD 5": "пять долларов США",
        "USD 1,01": "один доллар США один цент",
        "USD 2,02": "два доллара США два цента",
        "USD 5,05": "пять долларов США пять центов",
        "USD 0,01": "ноль долларов США один цент",
        "-USD 2,02": "минус два доллара США два цента",
        "+USD 1,01": "плюс один доллар США один цент",
        "US$1,01": "один доллар США один цент",
        "1,50 EUR": "один евро пятьдесят центов",
        "EUR 2,02": "два евро два цента",
        "€0,01": "ноль евро один цент",
        "-€2,05": "минус два евро пять центов",
        "CAD 1,87": "один канадский доллар восемьдесят семь центов",
        "CAD 2,02": "два канадских доллара два цента",
        "CAD 5,05": "пять канадских долларов пять центов",
        "CAD 0,05": "ноль канадских долларов пять центов",
        "-CAD 2,75": "минус два канадских доллара семьдесят пять центов",
        "CA$1,01": "один канадский доллар один цент",
    }
    for source, expected in international_currency_examples.items():
        assert normalize(source) == expected, source
    shekel_examples = {
        "ILS 1": "один новый израильский шекель",
        "ILS 2": "два новых израильских шекеля",
        "ILS 5": "пять новых израильских шекелей",
        "ILS 21": "двадцать один новый израильский шекель",
        "₪ 1,01": "один новый израильский шекель одна агора",
        "ILS 1,02": "один новый израильский шекель две агоры",
        "ILS 1,05": "один новый израильский шекель пять агорот",
        "ILS 0,50": "ноль новых израильских шекелей пятьдесят агорот",
        "-NIS 2,03": "минус два новых израильских шекеля три агоры",
        "₪ 6 247,66": (
            "шесть тысяч двести сорок семь новых израильских шекелей "
            "шестьдесят шесть агорот"
        ),
    }
    for source, expected in shekel_examples.items():
        assert normalize(source) == expected, source
    kzt_examples = {
        "KZT 1": "один тенге",
        "KZT 2": "два тенге",
        "₸5": "пять тенге",
        "KZT 0,00": "ноль тенге",
        "KZT 1,01": "один тенге один тиын",
        "KZT 2,02": "два тенге два тиына",
        "KZT 5,05": "пять тенге пять тиынов",
        "468,94 KZT": ("четыреста шестьдесят восемь тенге " "девяносто четыре тиына"),
        "-KZT 2,02": "минус два тенге два тиына",
    }
    for source, expected in kzt_examples.items():
        assert normalize(source) == expected, source
    kgs_examples = {
        "KGS 1": "один сом",
        "KGS 2": "два сома",
        "KGS 5": "пять сомов",
        "20 KGS": "двадцать сомов",
        "KGS 0,00": "ноль сомов",
        "KGS 1,01": "один сом один тыйын",
        "KGS 2,02": "два сома два тыйына",
        "KGS 5,05": "пять сомов пять тыйынов",
        "KGS 0,50": "ноль сомов пятьдесят тыйынов",
        "-KGS 2,02": "минус два сома два тыйына",
    }
    for source, expected in kgs_examples.items():
        assert normalize(source) == expected, source
    uzs_examples = {
        "UZS 1": "один узбекский сум",
        "UZS 2": "два узбекских сума",
        "UZS 5": "пять узбекских сумов",
        "UZS 0": "ноль узбекских сумов",
        "UZS 0,25": "ноль узбекских сумов двадцать пять тийин",
        "UZS 1,25": "один узбекский сум двадцать пять тийин",
        "UZS 1000,76": "одна тысяча узбекских сумов семьдесят шесть тийин",
        "-UZS 2,01": "минус два узбекских сума один тийин",
    }
    for source, expected in uzs_examples.items():
        assert normalize(source) == expected, source
    tjs_examples = {
        "TJS 1": "один сомони",
        "TJS 2": "два сомони",
        "50 TJS": "пятьдесят сомони",
        "TJS 0,00": "ноль сомони",
        "TJS 1,01": "один сомони один дирам",
        "TJS 2,02": "два сомони два дирама",
        "TJS 5,05": "пять сомони пять дирамов",
        "TJS 0,50": "ноль сомони пятьдесят дирамов",
        "-TJS 2,02": "минус два сомони два дирама",
    }
    for source, expected in tjs_examples.items():
        assert normalize(source) == expected, source
    tmt_examples = {
        "TMT 1": "один туркменский манат",
        "TMT 2": "два туркменских маната",
        "TMT 5": "пять туркменских манатов",
        "1,20 TMT": "один туркменский манат двадцать тенге",
        "0,50 TMT": "ноль туркменских манатов пятьдесят тенге",
        "-TMT 2,02": "минус два туркменских маната два тенге",
    }
    for source, expected in tmt_examples.items():
        assert normalize(source) == expected, source
    azn_examples = {
        "AZN 1": "один азербайджанский манат",
        "AZN 2": "два азербайджанских маната",
        "AZN 5": "пять азербайджанских манатов",
        "₼1,01": "один азербайджанский манат один гяпик",
        "AZN 2,02": "два азербайджанских маната два гяпика",
        "5 AZN": "пять азербайджанских манатов",
        "0,50 AZN": "ноль азербайджанских манатов пятьдесят гяпиков",
        "-AZN 2,02": "минус два азербайджанских маната два гяпика",
    }
    for source, expected in azn_examples.items():
        assert normalize(source) == expected, source
    uah_examples = {
        "UAH 1": "одна украинская гривна",
        "UAH 2": "две украинские гривны",
        "UAH 5": "пять украинских гривен",
        "UAH 21": "двадцать одна украинская гривна",
        "UAH 101": "сто одна украинская гривна",
        "UAH 1001": "одна тысяча одна украинская гривна",
        "UAH 1,01": "одна украинская гривна одна копейка",
        "UAH 2,02": "две украинские гривны две копейки",
        "₴5,05": "пять украинских гривен пять копеек",
        "UAH 0,50": "ноль украинских гривен пятьдесят копеек",
        "-UAH 2,02": "минус две украинские гривны две копейки",
    }
    for source, expected in uah_examples.items():
        assert normalize(source) == expected, source
    gel_examples = {
        "GEL 1": "один грузинский лари",
        "GEL 2": "два грузинских лари",
        "GEL 5": "пять грузинских лари",
        "GEL 21": "двадцать один грузинский лари",
        "GEL 1,01": "один грузинский лари один тетри",
        "GEL 2,02": "два грузинских лари два тетри",
        "₾5,05": "пять грузинских лари пять тетри",
        "GEL 0,50": "ноль грузинских лари пятьдесят тетри",
        "-GEL 2,02": "минус два грузинских лари два тетри",
    }
    for source, expected in gel_examples.items():
        assert normalize(source) == expected, source
    amd_examples = {
        "AMD 1": "один армянский драм",
        "AMD 2": "два армянских драма",
        "5 AMD": "пять армянских драмов",
        "AMD 21": "двадцать один армянский драм",
        "-AMD 5": "минус пять армянских драмов",
    }
    for source, expected in amd_examples.items():
        assert normalize(source) == expected, source
    mdl_examples = {
        "MDL 1": "один молдавский лей",
        "MDL 2": "два молдавских лея",
        "MDL 5": "пять молдавских леев",
        "MDL 1,30": "один молдавский лей тридцать банов",
        "2,60 MDL": "два молдавских лея шестьдесят банов",
        "5,20 MDL": "пять молдавских леев двадцать банов",
        "-MDL 2,05": "минус два молдавских лея пять банов",
    }
    for source, expected in mdl_examples.items():
        assert normalize(source) == expected, source
    for unsupported_currency in (
        "BYN 1,234",
        "BYN 01,00",
        "KZT 01,00",
        "KZT 1.50",
        "KZT 1,001",
        "KGS 01,00",
        "KGS 1.50",
        "KGS 1,001",
        "UZS 01,00",
        "UZS 1.25",
        "UZS 1,234",
        "TJS 01,00",
        "TJS 1.25",
        "TJS 1,234",
        "TMT 01,00",
        "TMT 1.25",
        "TMT 1,234",
        "AZN 01,00",
        "AZN 1.25",
        "AZN 1,234",
        "UAH 01,00",
        "UAH 1.25",
        "UAH 1,234",
        "GEL 01,00",
        "GEL 1.25",
        "GEL 1,234",
        "AMD 1,00",
        "AMD 1,25",
        "$5,20",
        "$5.00",
        "USD 1,001",
        "EUR 1,001",
        "CAD 01,50",
        "CAD 1,001",
        "CAD 1.50",
        "ILS 01,50",
        "ILS 1,001",
        "ILS 1.50",
        "Br 5",
        "$5",
    ):
        assert normalize(unsupported_currency) == unsupported_currency
    assert normalize("1.2e3") == "1.2e3"
    assert normalize("1e3% and 1e99999999999999") == ("1e3% and 1e99999999999999")
    assert russian_text("Ускорение 3,2 × 10^4 м/с.") == (
        "ускорение три запятая два умножить на десять в степени четыре м с"
    )
    assert russian_text("Цена BYN 1,02") == ("цена один белорусский рубль две копейки")
    assert russian_text("Цена KZT 1,02") == "цена один тенге два тиына"
    assert russian_text("Цена ₸5") == "цена пять тенге"
    assert russian_text("Цена KGS 20") == "цена двадцать сомов"
    assert russian_text("Дивиденд UZS 1,25") == (
        "дивиденд один узбекский сум двадцать пять тийин"
    )
    assert russian_text("Цена TJS 2,80") == ("цена два сомони восемьдесят дирамов")
    assert russian_text("Цена TMT 1,20") == (
        "цена один туркменский манат двадцать тенге"
    )
    assert russian_text("Цена AZN 1,15") == (
        "цена один азербайджанский манат пятнадцать гяпиков"
    )
    assert russian_text("Цена UAH 2,02") == ("цена две украинские гривны две копейки")
    assert russian_text("Цена AMD 2") == "цена два армянских драма"
    assert russian_text("Цена AMD 1,25") == "цена amd 1,25"
    assert russian_text("Цена MDL 1,30") == "цена один молдавский лей тридцать банов"
    assert normalize("1.5 -2 2024-01-02") == "1.5 минус два 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_russian_positive_signs_preserve_arithmetic_and_currency_identity():
    from hyperion.text_norm.russian_number_normalizer import (
        RussianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.russian_text_normalizer import RussianTextNormalizer

    normalize = RussianDigitsToWordsNumberNormalizer()
    examples = {
        "+5": "плюс пять",
        "+2,05": "плюс два запятая ноль пять",
        "+50 %": "плюс пятьдесят процентов",
        "+2,05E+3": (
            "плюс два запятая ноль пять умножить на десять в степени плюс три"
        ),
        "+RUB 1,01": "плюс один рубль одна копейка",
        "+BYN 1": "плюс один белорусский рубль",
        "+KZT 1": "плюс один тенге",
        "+KGS 1": "плюс один сом",
        "+UZS 1": "плюс один узбекский сум",
        "+TJS 1": "плюс один сомони",
        "+TMT 1": "плюс один туркменский манат",
        "+AZN 1": "плюс один азербайджанский манат",
        "+GEL 1": "плюс один грузинский лари",
        "+UAH 1": "плюс одна украинская гривна",
        "2 + 3": "2 + 3",
        "2+3": "2+3",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert RussianTextNormalizer()("Значение +5,5 %.") == (
        "значение плюс пять запятая пять процентов"
    )


def test_polish_cardinals_use_nominative_forms():
    from hyperion.text_norm.polish_number_normalizer import (
        PolishDigitsToWordsNumberNormalizer,
    )

    normalize = PolishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zero",
        "1": "jeden",
        "2": "dwa",
        "9": "dziewięć",
        "10": "dziesięć",
        "11": "jedenaście",
        "19": "dziewiętnaście",
        "20": "dwadzieścia",
        "21": "dwadzieścia jeden",
        "40": "czterdzieści",
        "50": "pięćdziesiąt",
        "90": "dziewięćdziesiąt",
        "99": "dziewięćdziesiąt dziewięć",
        "100": "sto",
        "101": "sto jeden",
        "200": "dwieście",
        "400": "czterysta",
        "999": "dziewięćset dziewięćdziesiąt dziewięć",
        "1000": "tysiąc",
        "1001": "tysiąc jeden",
        "2000": "dwa tysiące",
        "5000": "pięć tysięcy",
        "11000": "jedenaście tysięcy",
        "21000": "dwadzieścia jeden tysięcy",
        "1000000": "milion",
        "2000000": "dwa miliony",
        "5000000": "pięć milionów",
        "1000000000": "miliard",
        "1234567890": (
            "miliard dwieście trzydzieści cztery miliony pięćset "
            "sześćdziesiąt siedem tysięcy osiemset dziewięćdziesiąt"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert PolishTextNormalizer()("Mam 21 książek") == "mam dwadzieścia jeden książek"
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus dwa 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_polish_digits_to_words_supports_decimals_signs_percent_and_pln():
    from hyperion.text_norm.polish_number_normalizer import (
        PolishDigitsToWordsNumberNormalizer,
    )

    normalize = PolishDigitsToWordsNumberNormalizer()
    examples = {
        "+5": "plus pięć",
        "+1,25": "plus jeden przecinek dwa pięć",
        "+5%": "plus pięć procent",
        "1,25": "jeden przecinek dwa pięć",
        "1,234456789": "jeden przecinek dwa trzy cztery cztery pięć sześć siedem osiem dziewięć",
        "-2,05": "minus dwa przecinek zero pięć",
        "−0,50%": "minus zero przecinek pięć zero procent",
        "5%": "pięć procent",
        "PLN 1": "jeden złoty",
        "+PLN 1,25": "plus jeden złoty i dwadzieścia pięć groszy",
        "+1,25 zł": "plus jeden złoty i dwadzieścia pięć groszy",
        "2 zł": "dwa złote",
        "5 zł": "pięć złotych",
        "12,05 PLN": "dwanaście złotych i pięć groszy",
        "-1 234,50 zł": "minus tysiąc dwieście trzydzieści cztery złote i pięćdziesiąt groszy",
        "0,01 PLN": "jeden grosz",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source
    assert PolishTextNormalizer()("Cena: 2,50 zł, stopa wynosi -1,25%") == (
        "cena dwa złote i pięćdziesiąt groszy stopa wynosi "
        "minus jeden przecinek dwa pięć procent"
    )
    assert PolishTextNormalizer()("Wynik: +2,5%.") == (
        "wynik plus dwa przecinek pięć procent"
    )
    assert PolishTextNormalizer()("Wynik: 2 + 3.") == "wynik 2 + 3"
    assert PolishTextNormalizer()("Wynik: +5.") == "wynik plus pięć"

    for unsupported in (
        "2 + 3",
        "2+3",
        "1.234",
        "1,234.56",
        "1,234 PLN",
        "2024-01-02",
        "10:30",
        "1-2",
        "$5",
        "PLN 1,2345",
        "0005",
        "1.",
        "1. miejsce",
        "1000000000000",
    ):
        assert normalize(unsupported) == unsupported, unsupported


def test_polish_scientific_notation_uses_polish_power_of_ten_construction():
    from hyperion.text_norm.polish_number_normalizer import (
        PolishDigitsToWordsNumberNormalizer,
    )

    normalize = PolishDigitsToWordsNumberNormalizer()
    examples = {
        "9×10^3": "dziewięć razy dziesięć do potęgi o wykładniku trzy",
        "+1,25E+2": (
            "plus jeden przecinek dwa pięć razy dziesięć do potęgi "
            "o wykładniku plus dwa"
        ),
        "1,25e-4": (
            "jeden przecinek dwa pięć razy dziesięć do potęgi "
            "o wykładniku minus cztery"
        ),
        "−3,00E+2": (
            "minus trzy przecinek zero zero razy dziesięć do potęgi "
            "o wykładniku plus dwa"
        ),
        "١,٢e٣": "jeden przecinek dwa razy dziesięć do potęgi o wykładniku trzy",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "0e3",
        "10e3",
        "1,2e",
        "1,2e3,4",
        "1,2e3%",
        "PLN 1e3",
        "1e9999999999999",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert PolishTextNormalizer()("Wynik: 1,5×10^-3.") == (
        "wynik jeden przecinek pięć razy dziesięć do potęgi " "o wykładniku minus trzy"
    )


def test_romanian_cardinals_use_standalone_forms():
    from hyperion.text_norm.romanian_number_normalizer import (
        RomanianDigitsToWordsNumberNormalizer,
        RomanianWordToDigitsNumberNormalizer,
    )

    normalize = RomanianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "zero",
        "1": "unu",
        "2": "doi",
        "9": "nouă",
        "10": "zece",
        "11": "unsprezece",
        "12": "doisprezece",
        "19": "nouăsprezece",
        "20": "douăzeci",
        "21": "douăzeci și unu",
        "30": "treizeci",
        "40": "patruzeci",
        "50": "cincizeci",
        "60": "șaizeci",
        "70": "șaptezeci",
        "80": "optzeci",
        "90": "nouăzeci",
        "99": "nouăzeci și nouă",
        "100": "o sută",
        "101": "o sută unu",
        "200": "două sute",
        "300": "trei sute",
        "523": "cinci sute douăzeci și trei",
        "1000": "o mie",
        "2000": "două mii",
        "1025": "o mie douăzeci și cinci",
        "20000": "douăzeci de mii",
        "1000000": "un milion",
        "2000000": "două milioane",
        "1000000000": "un miliard",
    }
    _assert_sourced_number_examples(normalize, examples)
    forward = RomanianWordToDigitsNumberNormalizer()
    # These forward forms and compositions are attested in the Romanalia
    # cardinal tables and its explanation of the de linker.
    sourced_forward = {
        "zero": "0",
        "unu": "1",
        "doi": "2",
        "douăsprezece": "12",
        "douăzeci și trei": "23",
        "doua\u0306zeci și trei": "23",
        "treizeci și șapte": "37",
        "o sută": "100",
        "o sută unu": "101",
        "două sute": "200",
        "cinci sute douăzeci și trei": "523",
        "o mie": "1000",
        "o mie douăzeci și cinci": "1025",
        "douăzeci de mii": "20000",
        "o sută de mii": "100000",
        "un milion": "1000000",
        "două milioane": "2000000",
        "douăzeci și una de mii": "21000",
        "am douăzeci și unu de studenți": "am 21 de studenți",
        "douăzeci și două de cărți": "22 de cărți",
        "douăzeci, trei": "20, 3",
        "cinci și trei": "5 și 3",
        "o carte": "o carte",
        "douăzeci primul": "douăzeci primul",
        "douăzeci mai": "douăzeci mai",
        "anul două mii douăzeci și patru": "anul două mii douăzeci și patru",
        "ora douăzeci și cinci": "ora douăzeci și cinci",
        "douăzeci și unu de lei": "douăzeci și unu de lei",
        "cinci virgulă doi": "cinci virgulă doi",
        "minus cinci": "minus cinci",
        "−cinci": "−cinci",
        "+ cinci": "+ cinci",
        "cinci la sută": "cinci la sută",
        "douăzeci unu": "douăzeci unu",
        "douăzeci și": "douăzeci și",
    }
    for source, expected in sourced_forward.items():
        assert forward(source) == expected, source
    assert RomanianTextNormalizer()("Am 21 de cărți") == ("am douăzeci și unu de cărți")
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus doi 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_romanian_digits_to_words_supports_decimals_percentages_and_ron_mdl():
    from hyperion.text_norm.romanian_number_normalizer import (
        RomanianDigitsToWordsNumberNormalizer,
    )

    normalize = RomanianDigitsToWordsNumberNormalizer()
    examples = {
        "−12": "minus doisprezece",
        "+24": "plus douăzeci și patru",
        "3,32": "trei virgulă treizeci și doi",
        "0,05": "zero virgulă zero cinci",
        "13,75%": "treisprezece virgulă șaptezeci și cinci la sută",
        "5%": "cinci la sută",
        "RON 1": "un leu",
        "2 RON": "doi lei",
        "1 leu": "un leu",
        "2 lei": "doi lei",
        "1 ban": "un ban",
        "50 bani": "cincizeci de bani",
        "RON 20,50": "douăzeci de lei și cincizeci de bani",
        "1.234,01 RON": "o mie două sute treizeci și patru de lei și un ban",
        "−MDL 1,01": "minus un leu moldovenesc și un ban",
        "MDL 0,50": "zero lei moldovenești și cincizeci de bani",
        "RON 0,50": "zero lei și cincizeci de bani",
        "RON 0,00": "zero lei",
        "1.234": "o mie două sute treizeci și patru",
        "1,234": "unu virgulă două sute treizeci și patru",
        "01": "01",
        "1.234,567 RON": "1.234,567 RON",
        "1,234 lei": "1,234 lei",
        "2024-01-02": "2024-01-02",
        "1e6": "unu înmulțit cu zece la puterea șase",
        "6,25·10^18": "șase virgulă douăzeci și cinci înmulțit cu zece la puterea optsprezece",
        "−4,7 × 10^-3": "minus patru virgulă șapte înmulțit cu zece la puterea minus trei",
        "+1,05E+2": "plus unu virgulă zero cinci înmulțit cu zece la puterea plus doi",
        "1e1000000000000": "1e1000000000000",
        "1e3%": "unu înmulțit cu zece la puterea trei la sută",
        "1,5e-3%": ("unu virgulă cinci înmulțit cu zece la puterea minus trei la sută"),
        "+1e2%": "plus unu înmulțit cu zece la puterea doi la sută",
        "01e3%": "01e3%",
        "1e3%%": "1e3%%",
        "RON 1e3%": "RON 1e3%",
        "1e3% RON": "1e3% RON",
        "RON 1e3": "RON 1e3",
        "1e3 lei": "1e3 lei",
        "01,2e3": "01,2e3",
        "$12": "$12",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert RomanianTextNormalizer()("Preț: RON 20,50.") == (
        "preț douăzeci de lei și cincizeci de bani"
    )
    assert RomanianTextNormalizer()("MDL 0,50") == (
        "zero lei moldovenești și cincizeci de bani"
    )
    assert RomanianTextNormalizer()("Masa este 6,25×10^-3 kg.") == (
        "masa este șase virgulă douăzeci și cinci înmulțit cu zece la puterea minus trei kg"
    )
    assert RomanianTextNormalizer()("Valoarea este 1e3%.") == (
        "valoarea este unu înmulțit cu zece la puterea trei la sută"
    )


def test_ukrainian_cardinals_use_nominative_forms():
    from hyperion.text_norm.ukrainian_number_normalizer import (
        UkrainianDigitsToWordsNumberNormalizer,
        UkrainianWordToDigitsNumberNormalizer,
    )

    normalize = UkrainianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "нуль",
        "1": "один",
        "2": "два",
        "9": "дев'ять",
        "10": "десять",
        "11": "одинадцять",
        "19": "дев'ятнадцять",
        "20": "двадцять",
        "21": "двадцять один",
        "30": "тридцять",
        "40": "сорок",
        "50": "п'ятдесят",
        "60": "шістдесят",
        "70": "сімдесят",
        "80": "вісімдесят",
        "90": "дев'яносто",
        "99": "дев'яносто дев'ять",
        "100": "сто",
        "101": "сто один",
        "200": "двісті",
        "300": "триста",
        "356": "триста п'ятдесят шість",
        "999": "дев'ятсот дев'яносто дев'ять",
        "1000": "одна тисяча",
        "1001": "одна тисяча один",
        "2012": "дві тисячі дванадцять",
        "12519": "дванадцять тисяч п'ятсот дев'ятнадцять",
        "1000000": "один мільйон",
        "1000000000": "один мільярд",
        "1234567890": (
            "один мільярд двісті тридцять чотири мільйони "
            "п'ятсот шістдесят сім тисяч вісімсот дев'яносто"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    forward = UkrainianWordToDigitsNumberNormalizer()
    # Independently sourced cardinal spellings from the Ukrainian numeral
    # table and num2words' Ukrainian cardinal vectors. Both genders are
    # recognized where Ukrainian numeral agreement permits them.
    forward_examples = {
        "нуль": "0",
        "один": "один",
        "одна": "одна",
        "дві": "2",
        "двадцять один": "21",
        "двадцять одна": "21",
        "двадцять одне": "21",
        "двадцять одно": "21",
        "двадцять одні двері": "21 двері",
        "тридцять дві": "32",
        "сто одна": "101",
        "двісті три": "203",
        "триста п'ятдесят шість": "356",
        "дев'ятсот дев'яносто дев'ять": "999",
        "одна тисяча": "1000",
        "одна тисяча одна": "1001",
        "двадцять дві тисячі": "22000",
        "дві тисячі дванадцять": "2012",
        "дванадцять тисяч п'ятсот дев'ятнадцять": "12519",
        "один мільйон": "1000000",
        "два мільйони": "2000000",
        "один мільярд двісті тридцять чотири мільйони п'ятсот шістдесят сім тисяч вісімсот дев'яносто": "1234567890",
    }
    for words, expected in forward_examples.items():
        assert forward(words) == expected, words
    for one_form in ("один", "одна", "одне", "одно", "одні"):
        assert forward(one_form) == one_form
    assert forward("один мільйони") == "один мільйони"
    assert forward("один два") == "один два"
    assert forward("один мільйон нуль") == "один мільйон нуль"
    for invalid_scale_agreement in (
        "один тисяча",
        "дві мільйони",
        "одна мільйон",
        "двадцять один тисяча",
        "двадцять одна мільйон",
    ):
        assert forward(invalid_scale_agreement) == invalid_scale_agreement
    assert forward("одна, дві") == "одна, 2"
    assert forward("п'ять книжок") == "5 книжок"
    assert forward("п’ять книжок") == "5 книжок"
    assert forward("пʼять книжок") == "5 книжок"
    for unsupported in (
        "двадцять першого дня",
        "двадцять першого січня",
        "двадцять одного дня",
        "дві третини",
        "три чверті",
        "мінус два",
        "+ два",
        "п'ять гривень",
        "два відсотки",
        "два січня",
    ):
        assert forward(unsupported) == unsupported
    assert forward("перший і другий") == "перший і другий"
    assert forward("1.5 -2 2024-01-02") == "1.5 -2 2024-01-02"
    assert forward("1000000000000") == "1000000000000"
    assert UkrainianTextNormalizer()("У мене 21 книжка") == (
        "у мене двадцять один книжка"
    )
    for apostrophe in ("'", "’"):
        assert UkrainianTextNormalizer()(f"П{apostrophe}ять книжок") == ("пять книжок")
    assert UkrainianTextNormalizer()("Пʼять книжок") == "пʼять книжок"
    assert normalize("1.5 -2 2024-01-02") == "1.5 мінус два 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_ukrainian_digits_to_words_supports_decimal_percent_and_uah_forms():
    from hyperion.text_norm.ukrainian_number_normalizer import (
        UkrainianDigitsToWordsNumberNormalizer,
    )

    normalize = UkrainianDigitsToWordsNumberNormalizer()
    examples = {
        "3,14": "три цілих чотирнадцять сотих",
        "0,7": "нуль цілих сім десятих",
        "0,03": "нуль цілих три сотих",
        "2,0508": "дві цілих п'ятсот вісім десятитисячних",
        "3,140": "три цілих сто сорок тисячних",
        "-12": "мінус дванадцять",
        "−2,5": "мінус дві цілих п'ять десятих",
        "+5": "плюс п'ять",
        "+2,5": "плюс дві цілих п'ять десятих",
        "+5%": "плюс п'ять відсотків",
        "1%": "один відсоток",
        "2%": "два відсотки",
        "5%": "п'ять відсотків",
        "21%": "двадцять один відсоток",
        "0,3%": "нуль цілих три десятих відсотка",
        "₴1,50": "одна гривня п'ятдесят копійок",
        "UAH 1,50": "одна гривня п'ятдесят копійок",
        "1,50 грн.": "одна гривня п'ятдесят копійок.",
        "2 грн": "дві гривні",
        "5 гривень": "п'ять гривень",
        "-₴0,01": "мінус нуль гривень одна копійка",
        "+₴1,50": "плюс одна гривня п'ятдесят копійок",
        "₴+1,50": "плюс одна гривня п'ятдесят копійок",
        "1 234": "одна тисяча двісті тридцять чотири",
        "UAH 1,234": "UAH 1,234",
        "USD 5": "USD 5",
        "+5 + 2": "+5 + 2",
        "2+3": "2+3",
        "01,5": "01,5",
        "2024-01-02": "2024-01-02",
        "2/3": "2/3",
        "1.5": "1.5",
        "0,00001": "0,00001",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected

    assert UkrainianTextNormalizer()("Ціна ₴1,50 і знижка 5%") == (
        "ціна одна гривня пятдесят копійок і знижка пять відсотків"
    )


def test_czech_cardinals_use_nominative_forms():
    from hyperion.text_norm.czech_number_normalizer import (
        CzechDigitsToWordsNumberNormalizer,
    )

    normalize = CzechDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nula",
        "1": "jedna",
        "2": "dva",
        "9": "devět",
        "10": "deset",
        "11": "jedenáct",
        "19": "devatenáct",
        "20": "dvacet",
        "21": "dvacet jedna",
        "22": "dvacet dva",
        "30": "třicet",
        "40": "čtyřicet",
        "50": "padesát",
        "60": "šedesát",
        "70": "sedmdesát",
        "80": "osmdesát",
        "90": "devadesát",
        "99": "devadesát devět",
        "100": "sto",
        "101": "sto jedna",
        "200": "dvě stě",
        "300": "tři sta",
        "500": "pět set",
        "753": "sedm set padesát tři",
        "999": "devět set devadesát devět",
        "1000": "tisíc",
        "2000": "dva tisíce",
        "5000": "pět tisíc",
        "10000": "deset tisíc",
        "21000": "dvacet jedna tisíc",
        "1000000": "milion",
        "2000000": "dva miliony",
        "5000000": "pět milionů",
        "1000000000": "miliarda",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert CzechTextNormalizer()("Mám 21 knih.") == "mám dvacet jedna knih"
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus dva 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"
    scientific_examples = {
        "1e3": "jedna krát deset na exponent tři",
        "1,23E+10": "jedna celá dvacet tři setin krát deset na exponent plus deset",
        "−3,20×10^-3": ("minus tři celé dvacet setin krát deset na exponent minus tři"),
        "+0,5 * 10**+2": "plus nula celá pět desetin krát deset na exponent plus dva",
    }
    for source, expected in scientific_examples.items():
        assert normalize(source) == expected
    for unsupported in (
        "01e3",
        "1.2e3",
        "1e",
        "1e1000000000000",
        "CZK 1e3",
        "1e3 Kč",
        "2024-01-02",
    ):
        assert normalize(unsupported) == unsupported


def test_czech_forward_parser_uses_explicit_cardinal_grammar():
    from hyperion.text_norm.czech_number_normalizer import (
        CzechWordToDigitsNumberNormalizer,
    )

    normalize = CzechWordToDigitsNumberNormalizer()
    examples = {
        "nula": "0",
        "dva": "2",
        "dvě": "2",
        "tři": "3",
        "čtyři": "4",
        "jedenáct": "11",
        "čtrnáct": "14",
        "devatenáct": "19",
        "dvacet jedna": "21",
        "devadesát devět": "99",
        "sto jedna": "101",
        "dvě stě": "200",
        "tři sta": "300",
        "čtyři sta": "400",
        "pět set": "500",
        "devět set devadesát devět": "999",
        "tisíc": "1000",
        "tisíc jedna": "1001",
        "dva tisíce": "2000",
        "čtyři tisíce": "4000",
        "pět tisíc": "5000",
        "sto tisíc": "100000",
        "dvacet jedna tisíc": "21000",
        "milion": "1000000",
        "dva miliony": "2000000",
        "pět milionů": "5000000",
        "miliarda": "1000000000",
        "dvě miliardy": "2000000000",
        "pět miliard": "5000000000",
        "milion tři sta padesát osm tisíc čtyři sta dvacet tři": "1358423",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("Mám pět knih a tři časopisy.") == "Mám 5 knih a 3 časopisy."
    assert normalize("jedna") == "jedna"
    assert normalize("sto") == "sto"
    assert normalize("dvacet a jedna") == "dvacet a jedna"
    assert normalize("dva tři") == "dva tři"
    assert normalize("dvě set") == "dvě set"
    assert normalize("pět sta") == "pět sta"
    assert normalize("dvacet jedna, třicet dva") == "21, 32"
    assert normalize("dvacet jedna. třicet dva") == "21. 32"
    assert normalize("c\u030ctyr\u030cicet") == "40"


def test_polish_forward_parser_uses_explicit_cardinal_grammar():
    from hyperion.text_norm.polish_number_normalizer import (
        PolishWordToDigitsNumberNormalizer,
    )

    normalize = PolishWordToDigitsNumberNormalizer()
    examples = {
        "zero": "0",
        "dwa": "2",
        "cztery": "4",
        "pięć": "5",
        "dziesięć": "10",
        "jedenaście": "11",
        "czternaście": "14",
        "dziewiętnaście": "19",
        "dwadzieścia jeden": "21",
        "dwadzieścia dziewięć": "29",
        "dziewięćdziesiąt": "90",
        "sto jeden": "101",
        "sto dwadzieścia trzy": "123",
        "dwieście": "200",
        "trzysta": "300",
        "czterysta": "400",
        "pięćset": "500",
        "dziewięćset dziewięćdziesiąt dziewięć": "999",
        "tysiąc": "1000",
        "tysiąc jeden": "1001",
        "dwa tysiące": "2000",
        "pięć tysięcy": "5000",
        "dwanaście tysięcy pięćset dziewiętnaście": "12519",
        "milion": "1000000",
        "dwa miliony": "2000000",
        "pięć milionów": "5000000",
        "miliard": "1000000000",
        (
            "miliard dwieście trzydzieści cztery miliony pięćset "
            "sześćdziesiąt siedem tysięcy osiemset dziewięćdziesiąt"
        ): "1234567890",
    }
    for words, digits in examples.items():
        assert normalize(words) == digits, words

    assert normalize("Mam pięć książek i trzy zeszyty.") == (
        "Mam 5 książek i 3 zeszyty."
    )
    for ambiguous in ("jeden", "jedna", "jedno", "sto"):
        assert normalize(ambiguous) == ambiguous
    for untouched in (
        "dwa trzy",
        "jeden dwadzieścia",
        "dwanaście złotych",
        "sto PLN",
        "dwadzieścia jeden euro",
        "dwa tysiące, pięć euro",
    ):
        assert normalize(untouched) == untouched, untouched
    assert normalize("dwadzieścia jeden, trzydzieści dwa") == "21, 32"
    assert normalize("dwadzieścia jeden. trzydzieści dwa") == "21. 32"
    assert normalize("dwadzieścia jeden. pięćset") == "21. 500"
    assert normalize("pie\u0328c\u0301") == "5"


def test_hungarian_cardinals_use_compound_spelling():
    from hyperion.text_norm.hungarian_number_normalizer import (
        HungarianDigitsToWordsNumberNormalizer,
    )

    normalize = HungarianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nulla",
        "1": "egy",
        "2": "kettő",
        "3": "három",
        "4": "négy",
        "5": "öt",
        "6": "hat",
        "7": "hét",
        "8": "nyolc",
        "9": "kilenc",
        "10": "tíz",
        "11": "tizenegy",
        "12": "tizenkettő",
        "13": "tizenhárom",
        "19": "tizenkilenc",
        "20": "húsz",
        "21": "huszonegy",
        "22": "huszonkettő",
        "29": "huszonkilenc",
        "30": "harminc",
        "31": "harmincegy",
        "40": "negyven",
        "50": "ötven",
        "60": "hatvan",
        "70": "hetven",
        "80": "nyolcvan",
        "90": "kilencven",
        "99": "kilencvenkilenc",
        "100": "száz",
        "124": "százhuszonnégy",
        "200": "kétszáz",
        "651": "hatszázötvenegy",
        "1000": "ezer",
        "1001": "ezeregy",
        "2000": "kétezer",
        "2232": "kétezer-kétszázharminckettő",
        "16501": "tizenhatezer-ötszázegy",
        "1000000": "egymillió",
        "1000000000": "egymilliárd",
        "1000000000000": "egybillió",
        "1900000000000": "egybillió-kilencszázmilliárd",
        "24656451324564987566": (
            "huszonnégytrillió-hatszázötvenhatbilliárd-"
            "négyszázötvenegybillió-háromszázhuszonnégymilliárd-"
            "ötszázhatvannégymillió-kilencszáznyolcvanhétezer-"
            "ötszázhatvanhat"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert HungarianTextNormalizer()("2232 alma") == (
        "kétezer kétszázharminckettő alma"
    )
    assert normalize("1.5 -2 2024-01-02") == "1.5 mínusz kettő 2024-01-02"
    assert normalize("100000000000000000000") == "100000000000000000000"


def test_hungarian_numeric_extensions():
    from hyperion.text_norm.hungarian_number_normalizer import (
        HungarianDigitsToWordsNumberNormalizer,
    )

    normalize = HungarianDigitsToWordsNumberNormalizer()
    cases = {
        "38,6": "harmincnyolc egész hat tized",
        "1,23": "egy egész huszonhárom század",
        "0,05": "nulla egész öt század",
        "-12,5": "mínusz tizenkettő egész öt tized",
        "−2%": "mínusz kettő százalék",
        "+3%": "plusz három százalék",
        "12,5%": "tizenkettő egész öt tized százalék",
        "2500 Ft": "kétezer-ötszáz forint",
        "2 forint": "két forint",
        "HUF 1 250,50": "ezerkétszázötven egész ötven század forint",
        "1,25 HUF": "egy egész huszonöt század forint",
    }
    for source, expected in cases.items():
        assert normalize(source) == expected, source

    for source in (
        "1.234",
        "1,234",
        "01,5",
        "2024-01-02",
        "12:30",
        "$12",
    ):
        assert normalize(source) == source, source
    assert normalize("1e3") == "egyszer tíz a harmadiken"

    full_normalize = HungarianTextNormalizer()
    assert full_normalize("-12,5%") == "mínusz tizenkettő egész öt tized százalék"
    assert full_normalize("2500 Ft") == "kétezer ötszáz forint"
    assert full_normalize("1,234") == "1,234"


def test_bulgarian_cardinals_use_standalone_neuter_forms():
    from hyperion.text_norm.bulgarian_number_normalizer import (
        BulgarianDigitsToWordsNumberNormalizer,
    )

    normalize = BulgarianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "нула",
        "1": "едно",
        "2": "две",
        "3": "три",
        "4": "четири",
        "5": "пет",
        "6": "шест",
        "7": "седем",
        "8": "осем",
        "9": "девет",
        "10": "десет",
        "11": "единадесет",
        "12": "дванадесет",
        "19": "деветнадесет",
        "20": "двадесет",
        "21": "двадесет и едно",
        "22": "двадесет и две",
        "30": "тридесет",
        "40": "четиридесет",
        "50": "петдесет",
        "60": "шестдесет",
        "70": "седемдесет",
        "80": "осемдесет",
        "90": "деветдесет",
        "99": "деветдесет и девет",
        "100": "сто",
        "101": "сто и едно",
        "200": "двеста",
        "205": "двеста и пет",
        "318": "триста и осемнадесет",
        "420": "четиристотин и двадесет",
        "536": "петстотин тридесет и шест",
        "999": "деветстотин деветдесет и девет",
        "1000": "хиляда",
        "1001": "хиляда и едно",
        "2000": "две хиляди",
        "2005": "две хиляди и пет",
        "3015": "три хиляди и петнадесет",
        "5127": "пет хиляди сто двадесет и седем",
        "20000": "двадесет хиляди",
        "20005": "двадесет хиляди и пет",
        "40028": "четиридесет хиляди двадесет и осем",
        "62892": "шестдесет и две хиляди осемстотин деветдесет и две",
        "100000": "сто хиляди",
        "1000000": "един милион",
        "3000000": "три милиона",
        "1000000000": "един милиард",
        "5000000000": "пет милиарда",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert BulgarianTextNormalizer()("Имам 21 книги.") == ("имам двадесет и едно книги")
    text_normalize = BulgarianTextNormalizer()
    assert text_normalize("Имам двайсет и едно книги.") == (
        "имам двадесет и едно книги"
    )
    assert text_normalize("дванайсет") == "дванадесет"
    assert text_normalize("едно ябълка") == "едно ябълка"
    assert text_normalize("двайсет и едно лева") == "двайсет и едно лева"
    assert text_normalize("1.5 -2 2024-01-02") == "1.5 минус две 2024-01-02"
    assert normalize("1.5 -2 2024-01-02") == "1.5 минус две 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_bulgarian_decimals_signs_percentages_and_euro_amounts():
    from hyperion.text_norm.bulgarian_number_normalizer import (
        BulgarianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.bulgarian_text_normalizer import BulgarianTextNormalizer

    normalize = BulgarianDigitsToWordsNumberNormalizer()
    assert normalize("3,4; 1,25; 0,05; 1,00") == (
        "три цяло и четири десети; едно цяло и двадесет и пет стотни; "
        "нула цяло и пет стотни; едно цяло и нула стотни"
    )
    assert normalize("-2,5; −12") == "минус две цяло и пет десети; минус дванадесет"
    assert normalize("+2,5; +12") == "плюс две цяло и пет десети; плюс дванадесет"
    assert normalize("1%; 11%; 21%; -5%; 1,5%") == (
        "един процент; единадесет процента; двадесет и един процента; "
        "минус пет процента; едно цяло и пет десети процента"
    )
    assert normalize("+5%; +1,5%") == (
        "плюс пет процента; плюс едно цяло и пет десети процента"
    )
    assert normalize("€1,01; 2,50 EUR; EUR 2,50; -0,01 EUR") == (
        "едно евро и един евроцент; две евро и петдесет евроцента; "
        "две евро и петдесет евроцента; "
        "минус нула евро и един евроцент"
    )
    assert normalize("+€1,01; 1,2345; 2024-01-02; €1,001") == (
        "плюс едно евро и един евроцент; 1,2345; 2024-01-02; €1,001"
    )
    assert normalize("2 + 3; 2+3") == "2 + 3; 2+3"
    assert normalize("1,2345; +2024-01-02") == ("1,2345; +2024-01-02")
    assert normalize("BGN 1,50; 1,50 BGN; BGN 2") == ("BGN 1,50; 1,50 BGN; BGN 2")
    assert BulgarianTextNormalizer()("Цената е 2,50 € и е с 5% по-ниска.") == (
        "цената е две евро и петдесет евроцента и е с пет процента по ниска"
    )
    assert BulgarianTextNormalizer()("Цената беше BGN 1,50.") == (
        "цената беше bgn 1,50"
    )


def test_bulgarian_scientific_notation_preserves_signed_exponents():
    from hyperion.text_norm.bulgarian_number_normalizer import (
        BulgarianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.bulgarian_text_normalizer import BulgarianTextNormalizer

    normalize = BulgarianDigitsToWordsNumberNormalizer()
    examples = {
        "1e3": "едно умножено по десет на степен три",
        "1,25e-3": (
            "едно цяло и двадесет и пет стотни умножено по десет на степен минус три"
        ),
        "−2×10^+5": "минус две умножено по десет на степен плюс пет",
        "1×10**3": "едно умножено по десет на степен три",
        "+3,4E2": ("плюс три цяло и четири десети умножено по десет на степен две"),
        "+3,4": "плюс три цяло и четири десети",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "1e",
        "1e3.4",
        "0001e3",
        "1,2345e2",
        "1e3%",
        "2e4 EUR",
        "2024-01-02",
    ):
        assert normalize(unsupported) == unsupported

    assert BulgarianTextNormalizer()("Дължината е 1,25e-3 метра.") == (
        "дължината е едно цяло и двадесет и пет стотни умножено по десет на "
        "степен минус три метра"
    )


def test_bulgarian_forward_parser_uses_gendered_cardinal_composition():
    from hyperion.text_norm.bulgarian_number_normalizer import (
        BulgarianWordToDigitsNumberNormalizer,
    )

    normalize = BulgarianWordToDigitsNumberNormalizer()
    examples = {
        "нула": "0",
        "едно": "едно",
        "две": "2",
        "единадесет": "11",
        "единайсет": "11",
        "дванайсет": "12",
        "двайсет": "20",
        "трийсет": "30",
        "четирийсет": "40",
        "шейсет": "60",
        "двайсет и едно": "21",
        "двайсет и две": "22",
        "сто и едно": "101",
        "двеста и пет": "205",
        "триста и осемнадесет": "318",
        "четиристотин и двадесет": "420",
        "петстотин тридесет и шест": "536",
        "деветстотин деветдесет и девет": "999",
        "хиляда": "1000",
        "хиляда и едно": "1001",
        "две хиляди и пет": "2005",
        "пет хиляди сто двадесет и седем": "5127",
        "двадесет хиляди и пет": "20005",
        "четиридесет хиляди двадесет и осем": "40028",
        "шестдесет и две хиляди осемстотин деветдесет и две": "62892",
        "един милион": "1000000",
        "три милиона": "3000000",
        "един милиард": "1000000000",
        "пет милиарда": "5000000000",
        "Имам двадесет и едно книги.": "Имам 21 книги.",
        "едно ябълка": "едно ябълка",
        "едно двадесет": "едно двадесет",
        "двадесет двадесет": "двадесет двадесет",
        "два милиона пет": "два милиона пет",
        "две милиона": "две милиона",
        "единадесет и сто": "единадесет и сто",
        "първи": "първи",
        "1.5 -2 2024-01-02": "1.5 -2 2024-01-02",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source


def test_slovenian_cardinals_use_standalone_forms_and_scale_inflection():
    from hyperion.text_norm.slovenian_number_normalizer import (
        SlovenianDigitsToWordsNumberNormalizer,
    )

    normalize = SlovenianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nič",
        "1": "ena",
        "2": "dve",
        "3": "tri",
        "4": "štiri",
        "5": "pet",
        "6": "šest",
        "7": "sedem",
        "8": "osem",
        "9": "devet",
        "10": "deset",
        "11": "enajst",
        "12": "dvanajst",
        "19": "devetnajst",
        "20": "dvajset",
        "21": "enaindvajset",
        "22": "dvaindvajset",
        "29": "devetindvajset",
        "30": "trideset",
        "40": "štirideset",
        "50": "petdeset",
        "60": "šestdeset",
        "70": "sedemdeset",
        "80": "osemdeset",
        "90": "devetdeset",
        "99": "devetindevetdeset",
        "100": "sto",
        "101": "sto ena",
        "102": "sto dve",
        "200": "dvesto",
        "300": "tristo",
        "400": "štiristo",
        "500": "petsto",
        "900": "devetsto",
        "1000": "tisoč",
        "1001": "tisoč ena",
        "2000": "dva tisoč",
        "4000": "štiri tisoč",
        "101000": "sto en tisoč",
        "1000000": "milijon",
        "2000000": "dva milijona",
        "3000000": "trije milijoni",
        "4000000000": "štiri milijarde",
        "5000000000": "pet milijard",
        "1803603801": (
            "milijarda osemsto trije milijoni šeststo tri tisoč " "osemsto ena"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert SlovenianTextNormalizer()("Imam 21 knjig.") == ("imam enaindvajset knjig")
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus dve 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_slovenian_digit_to_word_numeric_expressions():
    from hyperion.text_norm.slovenian_number_normalizer import (
        SlovenianDigitsToWordsNumberNormalizer,
    )

    normalize = SlovenianDigitsToWordsNumberNormalizer()
    examples = {
        "-2": "minus dve",
        "−2,5": "minus dve celi pet",
        "1,5": "ena cela pet",
        "2,354": "dve celi tristo štiriinpetdeset",
        "1,50": "ena cela pet nič",
        "25%": "petindvajset odstotkov",
        "101%": "sto en odstotek",
        "1,5%": "ena cela pet odstotka",
        "€1,50": "en evro in petdeset centov",
        "1,50 EUR": "en evro in petdeset centov",
        "101 EUR": "sto en evro",
        "1,2e-3": "ena cela dve krat deset na potenco minus tri",
        "1,2 × 10^3": "ena cela dve krat deset na potenco tri",
    }
    for numeral, words in examples.items():
        assert normalize(numeral) == words, numeral
    for unsupported in (
        "2024-01-02",
        "1.5",
        "01,5",
        "1,1234567890123456789",
        "1,2e",
        "1000000000000",
    ):
        assert normalize(unsupported) == unsupported


def test_swedish_cardinals_use_ett_and_preserve_ambiguous_articles():
    from hyperion.text_norm.swedish_number_normalizer import (
        SwedishDigitsToWordsNumberNormalizer,
    )

    normalize = SwedishDigitsToWordsNumberNormalizer()
    examples = {
        "0": "noll",
        "1": "ett",
        "2": "två",
        "10": "tio",
        "11": "elva",
        "19": "nitton",
        "20": "tjugo",
        "21": "tjugoett",
        "31": "trettioett",
        "40": "fyrtio",
        "99": "nittionio",
        "100": "etthundra",
        "101": "etthundraett",
        "200": "tvåhundra",
        "1000": "ett tusen",
        "1001": "ett tusen ett",
        "10000": "tio tusen",
        "100000": "etthundra tusen",
        "1000000": "en miljon",
        "2000000": "två miljoner",
        "1000000000": "en miljard",
        # ISOF's spelling answer gives this exact phrase for numbers over
        # one million: tjugosex miljarder femhundraåttiosju miljoner.
        "26587000000": "tjugosex miljarder femhundraåttiosju miljoner",
    }
    _assert_sourced_number_examples(normalize, examples)


def test_swedish_numeric_ordinals_compose_through_nine_hundred_ninety_nine():
    """Use the Swedish last-element ordinal rule and colon abbreviations."""
    from hyperion.text_norm.swedish_number_normalizer import (
        SwedishDigitsToWordsNumberNormalizer,
    )

    normalize = SwedishDigitsToWordsNumberNormalizer()
    examples = {
        "32:a": "trettioandra",
        "42:a": "fyrtioandra",
        "44:e": "fyrtiofjärde",
        "57:e": "femtiosjunde",
        "99:e": "nittionionde",
        "100:e": "hundrade",
        "101:a": "hundraförsta",
        "225:e": "tvåhundratjugofemte",
        "999:e": "niohundranittionionde",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    # ISOF's suffix rule is lexical: a mismatched suffix is not a cardinal,
    # and values outside the validated ordinal renderer stay untouched.
    for unsupported in ("44:a", "099:e", "1000:e", "1000000000000:e"):
        assert normalize(unsupported) == unsupported, unsupported


def test_swedish_signed_decimals_percent_and_currency():
    from hyperion.text_norm.swedish_number_normalizer import (
        SwedishDigitsToWordsNumberNormalizer,
    )

    normalize = SwedishDigitsToWordsNumberNormalizer()
    examples = {
        "-2": "minus två",
        "+2": "plus två",
        "−12": "minus tolv",
        "+2,5": "plus två komma fem",
        "10,85": "tio komma åttiofem",
        "0,45": "noll komma fyrtiofem",
        "1,05": "ett komma noll fem",
        "50 %": "femtio procent",
        "+50 %": "plus femtio procent",
        "-2,5 %": "minus två komma fem procent",
        "1 234,5": "ett tusen tvåhundratrettiofyra komma fem",
        "1,234": "1,234",
        "1.234": "1.234",
        "2024-01-02": "2024-01-02",
        "1e-6": "ett gånger tio upphöjt till minus sex",
        "1,5×10^-27": "ett komma fem gånger tio upphöjt till minus tjugosju",
        "9,08E-03": "nio komma noll åtta gånger tio upphöjt till minus tre",
        "+2,05E+3": "plus två komma noll fem gånger tio upphöjt till plus tre",
        "1.2e3": "1.2e3",
        "01,2e3": "01,2e3",
        "SEK 1e3": "SEK 1e3",
        "1e3 SEK": "1e3 SEK",
        "1e9999999999999": "1e9999999999999",
        "+SEK 12,50": "plus tolv kronor och femtio öre",
        "+12,50 SEK": "plus tolv kronor och femtio öre",
        "2 + 3": "2 + 3",
        "2+3": "2+3",
        "SEK -12,50": "minus tolv kronor och femtio öre",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert SwedishTextNormalizer()("Resultatet blev −2,5 %.") == (
        "resultatet blev minus två komma fem procent"
    )
    assert SwedishTextNormalizer()("Resultatet blev +2,5 %.") == (
        "resultatet blev plus två komma fem procent"
    )
    assert SwedishTextNormalizer()("Summan är 2 + 3.") == "summan är 2 + 3"
    assert SwedishTextNormalizer()("Resultatet är 1,5×10^-27.") == (
        "resultatet är ett komma fem gånger tio upphöjt till minus tjugosju"
    )


def test_hindi_cardinals_use_indian_scales_and_preserve_unsupported_forms():
    from hyperion.text_norm.hindi_number_normalizer import (
        HindiDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.hindi_text_normalizer import HindiTextNormalizer

    normalize = HindiDigitsToWordsNumberNormalizer()
    examples = {
        "0": "शून्य",
        "1": "एक",
        "9": "नौ",
        "10": "दस",
        "11": "ग्यारह",
        "19": "उन्नीस",
        "20": "बीस",
        "21": "इक्कीस",
        "29": "उनतीस",
        "30": "तीस",
        "40": "चालीस",
        "50": "पचास",
        "60": "साठ",
        "70": "सत्तर",
        "80": "अस्सी",
        "90": "नब्बे",
        "99": "निन्यानवे",
        "100": "एक सौ",
        "101": "एक सौ एक",
        "200": "दो सौ",
        "999": "नौ सौ निन्यानवे",
        "1000": "एक हज़ार",
        "1234": "एक हज़ार दो सौ चौंतीस",
        "100000": "एक लाख",
        "113345": "एक लाख तेरह हज़ार तीन सौ पैंतालीस",
        "10000000": "एक करोड़",
        "8901234": "नवासी लाख एक हज़ार दो सौ चौंतीस",
        "567890123": ("छप्पन करोड़ अठहत्तर लाख नब्बे हज़ार एक सौ तेईस"),
        "1000000000": "एक अरब",
        "100000000000": "एक ख़रब",
        "1000000000000": "दस ख़रब",
        "१२३४": "एक हज़ार दो सौ चौंतीस",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert normalize("लड़की12") == "लड़की12"
    assert normalize("12लड़की") == "12लड़की"
    assert normalize("लड़की 12") == "लड़की बारह"
    assert HindiTextNormalizer()("मेरे पास 21 किताबें हैं।") == (
        "मेरे पास इक्कीस किताबें हैं"
    )
    # Sourced alternate spellings accepted by the forward parser are rendered
    # with the same canonical vocabulary as digit input.
    assert HindiTextNormalizer()("मेरे पास पांच किताबें हैं।") == (
        "मेरे पास पाँच किताबें हैं"
    )
    assert HindiTextNormalizer()("एक हजार दो सौ चौंतीस") == ("एक हज़ार दो सौ चौंतीस")
    assert HindiTextNormalizer()("एक आदमी घर आया") == "एक आदमी घर आया"
    assert HindiTextNormalizer()("एक") == "एक"
    assert HindiTextNormalizer()("+5 and +₹1,250.50") == (
        "धनात्मक पाँच and धनात्मक एक हज़ार दो सौ पचास रुपये पचास पैसे"
    )
    assert normalize("+INR 1") == "धनात्मक एक रुपया"
    assert normalize("INR +2") == "धनात्मक दो रुपये"
    assert HindiTextNormalizer()("+INR 1 and INR +2") == (
        "धनात्मक एक रुपया and धनात्मक दो रुपये"
    )
    assert HindiTextNormalizer()("2 +3 and 2+3") == "2 +3 and 2+3"
    # The parser's guards keep unsupported year and arithmetic expressions
    # intact instead of canonicalizing their component cardinals.
    assert HindiTextNormalizer()("सन उन्नीस सौ सैंतालीस") == ("सन उन्नीस सौ सैंतालीस")
    assert HindiTextNormalizer()("दो जमा तीन") == "दो जमा तीन"
    assert normalize("1.5 -2 2024-01-02") == ("एक दशमलव पाँच माइनस दो 2024-01-02")
    assert normalize("1.2e3") == "एक दशमलव दो गुणा दस की घात तीन"
    assert normalize("1e+3") == "एक गुणा दस की घात धनात्मक तीन"
    assert normalize("−3.05E−4") == (
        "माइनस तीन दशमलव शून्य पाँच गुणा दस की घात ऋणात्मक चार"
    )
    assert normalize("+5 +1.05 +5% +1.2e+3") == (
        "धनात्मक पाँच धनात्मक एक दशमलव शून्य पाँच धनात्मक पाँच प्रतिशत "
        "धनात्मक एक दशमलव दो गुणा दस की घात धनात्मक तीन"
    )
    assert normalize("2 × 10^5 and 7*10⁻⁶") == (
        "दो गुणा दस की घात पाँच and सात गुणा दस की घात ऋणात्मक छः"
    )
    assert normalize("१.५×१०^३") == "एक दशमलव पाँच गुणा दस की घात तीन"
    assert normalize("1e3% and 1e99999999999999") == "1e3% and 1e99999999999999"
    assert normalize("1e3 INR and 1e3-5") == ("एक गुणा दस की घात तीन रुपये and 1e3-5")
    assert HindiTextNormalizer()("मात्रा 3.2 × 10^4 है।") == (
        "मात्रा तीन दशमलव दो गुणा दस की घात चार है"
    )
    assert normalize("INR 0.50") == "शून्य रुपये पचास पैसे"
    assert normalize("−INR 0.50") == "माइनस शून्य रुपये पचास पैसे"
    assert normalize("NPR 0.50") == "शून्य नेपाली रुपये पचास पैसे"
    assert normalize("+NPR 0.50") == "धनात्मक शून्य नेपाली रुपये पचास पैसे"
    british_currency_examples = {
        "GBP 1": "एक ब्रिटिश पाउंड स्टर्लिंग",
        "GBP 2.05": "दो ब्रिटिश पाउंड स्टर्लिंग पाँच पेंस",
        "0.01 GBP": "शून्य ब्रिटिश पाउंड स्टर्लिंग एक पेनी",
        "−GBP 1.50": "माइनस एक ब्रिटिश पाउंड स्टर्लिंग पचास पेंस",
        "+GBP 2.00": "धनात्मक दो ब्रिटिश पाउंड स्टर्लिंग",
        "GBP 1.005": "GBP 1.005",
        "£1.50": "£1.50",
    }
    for source, expected in british_currency_examples.items():
        assert normalize(source) == expected, source
    assert HindiTextNormalizer()("क़ीमत GBP 2.05") == (
        "क़ीमत दो ब्रिटिश पाउंड स्टर्लिंग पाँच पेंस"
    )
    assert normalize("+₹1,250.50 ₹+0.50") == (
        "धनात्मक एक हज़ार दो सौ पचास रुपये पचास पैसे " "धनात्मक शून्य रुपये पचास पैसे"
    )
    assert normalize("2 +3 and 2+3") == "2 +3 and 2+3"
    assert normalize("10000000000000") == "10000000000000"


def test_estonian_cardinals_follow_eki_compounding_and_spacing():
    from hyperion.text_norm.estonian_number_normalizer import (
        EstonianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.estonian_text_normalizer import EstonianTextNormalizer

    normalize = EstonianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "null",
        "1": "üks",
        "2": "kaks",
        "9": "üheksa",
        "10": "kümme",
        "11": "üksteist",
        "12": "kaksteist",
        "19": "üheksateist",
        "20": "kakskümmend",
        "21": "kakskümmend üks",
        "29": "kakskümmend üheksa",
        "30": "kolmkümmend",
        "40": "nelikümmend",
        "50": "viiskümmend",
        "60": "kuuskümmend",
        "70": "seitsekümmend",
        "80": "kaheksakümmend",
        "90": "üheksakümmend",
        "99": "üheksakümmend üheksa",
        "100": "sada",
        "101": "sada üks",
        "200": "kakssada",
        "416": "nelisada kuusteist",
        "1000": "tuhat",
        "1001": "tuhat üks",
        "2000": "kaks tuhat",
        "1000000": "üks miljon",
        "5000000": "viis miljonit",
        "100000000": "sada miljonit",
        "1000000000": "üks miljard",
        "27605344": (
            "kakskümmend seitse miljonit kuussada viis tuhat "
            "kolmsada nelikümmend neli"
        ),
        "100000000000": "sada miljardit",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert EstonianTextNormalizer()("Mul on 21 raamatut.") == (
        "mul on kakskümmend üks raamatut"
    )
    assert normalize("1.5 -2 2024-01-02") == "1.5 miinus kaks 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_estonian_decimals_signs_percentages_and_euro_amounts():
    from hyperion.text_norm.estonian_number_normalizer import (
        EstonianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.estonian_text_normalizer import EstonianTextNormalizer

    normalize = EstonianDigitsToWordsNumberNormalizer()
    assert normalize("3,14; 0,05; -2,5; −12") == (
        "kolm koma neliteist; null koma null viis; miinus kaks koma viis; "
        "miinus kaksteist"
    )
    assert normalize("+5; +2,5") == "pluss viis; pluss kaks koma viis"
    assert normalize("1%; 45%; 1,5%") == (
        "üks protsent; nelikümmend viis protsenti; üks koma viis protsenti"
    )
    assert normalize("+5%; +1,5%") == (
        "pluss viis protsenti; pluss üks koma viis protsenti"
    )
    assert normalize("6,45 €; € 6.45; 1 EUR; 1,01 EUR") == (
        "kuus eurot nelikümmend viis senti; kuus eurot nelikümmend viis senti; "
        "üks euro; üks euro üks sent"
    )
    assert normalize("EUR 1; EUR 1,05; EUR 1.05") == (
        "üks euro; üks euro viis senti; üks euro viis senti"
    )
    assert normalize("+€1.01; € +1.01; 2024-01-02; €1,001; 6,456 EUR") == (
        "pluss üks euro üks sent; pluss üks euro üks sent; "
        "2024-01-02; €1,001; 6,456 EUR"
    )
    assert normalize("2 + 3; 2+3") == "2 + 3; 2+3"
    assert normalize("1,23e10; 1.23E+10; 1,02 × 10^-3; -1,5e+2") == (
        "üks koma kakskümmend kolm korrutatud kümnega astmes kümme; "
        "üks koma kakskümmend kolm korrutatud kümnega astmes pluss kümme; "
        "üks koma null kaks korrutatud kümnega astmes miinus kolm; "
        "miinus üks koma viis korrutatud kümnega astmes pluss kaks"
    )
    assert normalize("1e-6; 1,2e9999999999999; 01E+10; 1e3%; 1e3 EUR") == (
        "üks korrutatud kümnega astmes miinus kuus; "
        "1,2e9999999999999; 01E+10; 1e3%; 1e3 EUR"
    )
    assert EstonianTextNormalizer()("Hind on 6,45 € ja langus on 5%.") == (
        "hind on kuus eurot nelikümmend viis senti ja langus on viis protsenti"
    )
    assert EstonianTextNormalizer()("Arv on 1,23 × 10^4.") == (
        "arv on üks koma kakskümmend kolm korrutatud kümnega astmes neli"
    )


def test_lithuanian_cardinals_use_standalone_masculine_forms_and_scale_cases():
    from hyperion.text_norm.lithuanian_number_normalizer import (
        LithuanianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.lithuanian_text_normalizer import LithuanianTextNormalizer

    normalize = LithuanianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nulis",
        "1": "vienas",
        "2": "du",
        "9": "devyni",
        "10": "dešimt",
        "11": "vienuolika",
        "12": "dvylika",
        "19": "devyniolika",
        "20": "dvidešimt",
        "21": "dvidešimt vienas",
        "29": "dvidešimt devyni",
        "30": "trisdešimt",
        "40": "keturiasdešimt",
        "50": "penkiasdešimt",
        "60": "šešiasdešimt",
        "70": "septyniasdešimt",
        "80": "aštuoniasdešimt",
        "90": "devyniasdešimt",
        "99": "devyniasdešimt devyni",
        "100": "vienas šimtas",
        "101": "vienas šimtas vienas",
        "200": "du šimtai",
        "999": "devyni šimtai devyniasdešimt devyni",
        "1000": "vienas tūkstantis",
        "1001": "vienas tūkstantis vienas",
        "2012": "du tūkstančiai dvylika",
        "1234": "vienas tūkstantis du šimtai trisdešimt keturi",
        "1000000": "vienas milijonas",
        "2000000": "du milijonai",
        "1000000000": "vienas milijardas",
        "1234567890": (
            "vienas milijardas du šimtai trisdešimt keturi milijonai "
            "penki šimtai šešiasdešimt septyni tūkstančiai aštuoni šimtai "
            "devyniasdešimt"
        ),
        "215461407892039002157189883901676": (
            "du šimtai penkiolika naintilijonų keturi šimtai šešiasdešimt "
            "vienas oktilijonas keturi šimtai septyni septilijonai aštuoni "
            "šimtai devyniasdešimt du sikstilijonai trisdešimt devyni "
            "kvintilijonai du kvadrilijonai vienas šimtas penkiasdešimt "
            "septyni trilijonai vienas šimtas aštuoniasdešimt devyni "
            "milijardai aštuoni šimtai aštuoniasdešimt trys milijonai "
            "devyni šimtai vienas tūkstantis šeši šimtai "
            "septyniasdešimt šeši"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert LithuanianTextNormalizer()("Turiu 21 knygą.") == (
        "turiu dvidešimt vienas knygą"
    )
    assert LithuanianTextNormalizer()(
        "Du tūkstančiai dvidešimt šeštų metų gegužės dvidešimt trečia diena"
    ) == ("du tūkstančiai dvidešimt šeštų metų gegužės dvidešimt trečia diena")
    assert normalize("1.5 -2 2024-01-02") == "1.5 minus du 2024-01-02"
    assert normalize("3,15 -0,05") == (
        "trys kablelis vienas penki minus nulis kablelis nulis penki"
    )
    assert normalize("1% 3% 10% 21%") == (
        "vienas procentas trys procentai dešimt procentų " "dvidešimt vienas procentas"
    )
    assert normalize("1,23%") == "vienas kablelis du trys procento"
    assert normalize("€1,01; 2 EUR; 5,50 EUR") == (
        "vienas euras vienas centas; du eurai; " "penki eurai penkiasdešimt centų"
    )
    assert normalize("-€0,05") == "minus penki euro centai"
    assert normalize("1 234,50 EUR") == (
        "vienas tūkstantis du šimtai trisdešimt keturi eurai " "penkiasdešimt centų"
    )
    assert normalize("1.234,50 EUR") == "1.234,50 EUR"
    assert normalize("1e3 +5 2024-01-02") == (
        "vienas kart dešimt pakelta laipsniu trys +5 2024-01-02"
    )
    assert normalize("+5 +2,5 +2,5% +EUR 2,50 +€2,50 +2,50€") == (
        "plius penki plius du kablelis penki "
        "plius du kablelis penki procento plius du eurai penkiasdešimt centų "
        "plius du eurai penkiasdešimt centų plius du eurai penkiasdešimt centų"
    )
    assert normalize("2 +3") == "du +3"
    assert normalize("1000000000000000000000000000000000") == (
        "1000000000000000000000000000000000"
    )

    assert LithuanianTextNormalizer()("Kaina 1,50 EUR ir pokytis −2,5%.") == (
        "kaina vienas euras penkiasdešimt centų ir pokytis "
        "minus du kablelis penki procento"
    )


def test_lithuanian_scientific_notation_uses_sourced_power_reading():
    from hyperion.text_norm.lithuanian_number_normalizer import (
        LithuanianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.lithuanian_text_normalizer import LithuanianTextNormalizer

    normalize = LithuanianDigitsToWordsNumberNormalizer()
    # The OpenLab Science Lithuanian example gives 6.63 × 10⁻²⁴ and reads
    # it as ``6.63 kart dešimt pakelta laipsniu minus dvidešimt keturi``.
    examples = {
        "6,63e-24": (
            "šeši kablelis šeši trys kart dešimt pakelta laipsniu "
            "minus dvidešimt keturi"
        ),
        "1e3": "vienas kart dešimt pakelta laipsniu trys",
        "1,23×10^4": ("vienas kablelis du trys kart dešimt pakelta laipsniu " "keturi"),
        "+2E+3": "plius du kart dešimt pakelta laipsniu plius trys",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    for unsupported in (
        "01e3",
        "1e",
        "1e3%",
        "1e3 EUR",
        "1e10000000000000000000000000000000000",
    ):
        assert normalize(unsupported) == unsupported, unsupported

    assert LithuanianTextNormalizer()("Masė 6,63e-24 kg.") == (
        "masė šeši kablelis šeši trys kart dešimt pakelta laipsniu "
        "minus dvidešimt keturi kg"
    )


def test_korean_sino_cardinals_and_confident_native_forms():
    """Check NIKL sourced Sino groups and Monash sourced native counters."""
    from hyperion.text_norm.korean_number_normalizer import (
        KoreanDigitsToWordsNumberNormalizer,
        KoreanWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.korean_text_normalizer import KoreanTextNormalizer

    normalize = KoreanDigitsToWordsNumberNormalizer()
    examples = {
        "0": "영",
        "1": "일",
        "9": "구",
        "10": "십",
        "11": "십일",
        "19": "십구",
        "20": "이십",
        "21": "이십일",
        "99": "구십구",
        "100": "백",
        "101": "백일",
        "110": "백십",
        "999": "구백구십구",
        "1000": "천",
        "10000": "만",
        "12345": "만 이천삼백사십오",
        "100000000": "일억",
        "123456789": "일억 이천삼백사십오만 육천칠백팔십구",
        "1234567890123": ("일조 이천삼백사십오억 육천칠백팔십구만 백이십삼"),
        "9601234500789": ("구조 육천십이억 삼천사백오십만 칠백팔십구"),
    }
    _assert_sourced_number_examples(normalize, examples)
    # Khan Academy's Korean scientific-notation lesson gives positive and
    # negative exponent examples in the form ``a 곱하기 10의 n제곱``.
    scientific_examples = {
        "9.1e6": "구 점 일 곱하기 십의 육 제곱",
        "1.05E-3": "일 점 영 오 곱하기 십의 마이너스 삼 제곱",
        "2 × 10^+5": "이 곱하기 십의 플러스 오 제곱",
    }
    for digits, words in scientific_examples.items():
        assert normalize(digits) == words
    for unsupported in ("1,5e3", "1e3%", "₩1e3", "KRW 1e3", "01.2e3"):
        assert normalize(unsupported) == unsupported
    decimal_percent_examples = {
        "3.14": "삼 점 일 사",
        "0.05": "영 점 영 오",
        "12.00%": "십이 점 영 영 퍼센트",
        "50%": "오십 퍼센트",
        "12.75%": "십이 점 칠 오 퍼센트",
        "12.75%는": "십이 점 칠 오 퍼센트는",
        "12.75%입니다": "십이 점 칠 오 퍼센트입니다",
        "-2.5%": "마이너스 이 점 오 퍼센트",
        "−12": "마이너스 십이",
        "1,234.50": "천이백삼십사 점 오 영",
        "2024-01-02": "2024-01-02",
        "01.5": "01.5",
        ".5": ".5",
        "+5.5": "+5.5",
        "KRW 12.5": "KRW 12.5",
        "₩12.5": "₩12.5",
    }
    for digits, words in decimal_percent_examples.items():
        assert normalize(digits) == words, digits
    currency_examples = {
        "₩12": "십이 원",
        "KRW 12": "십이 원",
        "12 KRW": "십이 원",
        "12원": "십이 원",
        "₩1,000": "천 원",
        "1,000원": "천 원",
        "KRW -5,000": "마이너스 오천 원",
        "-₩5,000": "마이너스 오천 원",
    }
    for digits, words in currency_examples.items():
        assert normalize(digits) == words
    # KPW is explicit, so it can use the same Korean unit words without
    # treating the shared won symbol as a currency selector. One won is 100
    # chon; fractional digits therefore form an exact two-place subunit value.
    kpw_examples = {
        "KPW 12": "십이 원",
        "KPW 12.5": "십이 원 오십 전",
        "KPW 12.05": "십이 원 오 전",
        "KPW -1,234.50": "마이너스 천이백삼십사 원 오십 전",
        "KPW 12.00": "십이 원",
        "KPW 0.01": "영 원 일 전",
    }
    for digits, words in kpw_examples.items():
        assert normalize(digits) == words, digits
    for preserved_currency in (
        "¥12",
        "KRW 12.5",
        "₩12,34",
        "+KRW 10",
        "KRW 1000000000000",
        "KPW 01.50",
        "KPW 12.345",
        "KPW 1,23.50",
    ):
        assert normalize(preserved_currency) == preserved_currency
    for attached_word in ("12Ж", "12অ"):
        assert normalize(attached_word) == attached_word
    assert normalize("12개") == "십이개"
    native_reverse_examples = {
        "열다섯": "십오",
        "스물한 개": "이십일 개",
        "서른두 살": "삼십이 살",
        "스무 명": "이십 명",
        "한 개": "일 개",
        "두 명": "이 명",
        "세 권": "삼 권",
        "스물한 살": "이십일 살",
        "예순여섯": "육십육",
        "열 개": "십 개",
    }
    for native, sino in native_reverse_examples.items():
        assert normalize(native) == sino
    assert normalize("열.") == "열."
    assert normalize("스무") == "스무"
    for malformed in (
        "하나 개",
        "둘 명",
        "셋 권",
        "넷 마리",
        "스무두 살",
        "한 세",
        "두 개월",
        "스무 층",
    ):
        assert normalize(malformed) == malformed
    forward = KoreanWordToDigitsNumberNormalizer()
    forward_examples = {
        "영": "0",
        "일": "일",
        "십일": "11",
        "이십일": "21",
        "백십오": "115",
        "천": "1000",
        "만": "10000",
        "일억": "100000000",
        "이십억 삼천만": "2030000000",
        "삼천이백사십삼조 칠천팔백육십칠억 팔천구백이십칠만 육천삼백오십사": (
            "3243786789276354"
        ),
        "한 개": "1 개",
        "두 명": "2 명",
        "세 시": "세 시",
        "네 권": "4 권",
        "다섯 개": "5 개",
        "라떼 하나랑 샌드위치 두 개 맞아요?": "라떼 1랑 샌드위치 2 개 맞아요?",
        "열아홉 살": "19 살",
        "스물한 개": "21 개",
        "스무 개": "20 개",
        "스물두 살": "22 살",
        "한 해": "1 해",
        "두 해": "2 해",
        "한해": "1해",
        "두해": "2해",
        "일곱해": "7해",
        "아흔여덟": "98",
        "열 개": "10 개",
    }
    for words, digits in forward_examples.items():
        assert forward(words) == digits, words

    assert forward("일반, 이상, 사람, 해") == "일반, 이상, 사람, 해"
    assert forward("하나 둘 셋 넷") == "하나 둘 셋 넷"
    assert forward("하나랑 샌드위치 두 개") == "하나랑 샌드위치 2 개"
    assert forward("스무") == "스무"
    for malformed in (
        "하나 개",
        "둘 명",
        "셋 권",
        "넷 마리",
        "스무두 살",
        "한 세",
        "두 개월",
        "스무 층",
    ):
        assert forward(malformed) == malformed
    # ``열`` is ten in a number phrase, but it also means heat or fever.
    assert forward("열.") == "열."
    assert forward("이이") == "이이"
    assert forward("십일, 이십일") == "11, 21"
    assert forward("사과 이십일개와 스물한 개") == "사과 21개와 21 개"
    assert forward("이십일.오") == "이십일.오"
    assert forward("열다섯.오") == "열다섯.오"
    assert forward("열다섯 점 오") == "열다섯 점 오"
    assert forward("삼분의 일") == "삼분의 일"
    assert forward("삼 분의 일") == "삼 분의 일"
    assert forward("삼 번째") == "삼 번째"
    assert forward("마이너스 열다섯") == "마이너스 열다섯"
    assert forward("삼 원") == "삼 원"
    # The currency subunit 전 is ambiguous with the ordinary word meaning
    # "before"; preserve it as currency when it follows an amount in 원.
    assert forward("삼 원 오십 전") == "삼 원 오십 전"
    assert forward("삼원 오십전") == "삼원 오십전"
    assert forward("삼 원 오십 전입니다") == "삼 원 오십 전입니다"
    assert forward("삼 원 오십 전은 비싸다") == "삼 원 오십 전은 비싸다"
    assert forward("오십 전 일") == "50 전 일"
    # NIKL dates use year-month-day; the official policy guide confirms
    # numeric date/time notation. Korean dates and complete clock expressions
    # remain outside this cardinal parser, including attached unit forms.
    for date in (
        "2024년 3월 14일",
        "이천이십사 년 삼월 십사 일",
        "이천이십사년 삼월 십사일",
    ):
        assert forward(date) == date
    assert forward("3일") == "3일"
    assert forward("14일") == "14일"
    assert forward("삼 일") == "3 일"
    for time in ("세 시", "오후 세 시 이십 분", "십오 시 삼십 분"):
        assert forward(time) == time
    assert forward("세 시간") == "3 시간"

    assert normalize("하나 둘 셋 넷") == "하나 둘 셋 넷"
    assert normalize("한 개 두 명 세 시 네 권") == ("일 개 이 명 삼 시 사 권")
    assert normalize("한개를 두명은") == "일개를 이명은"
    korean_text_normalizer = KoreanTextNormalizer()
    assert korean_text_normalizer("가격은 ₩1,000입니다.") == "가격은 천 원입니다"
    assert korean_text_normalizer("KRW 1,000") == "천 원"
    assert korean_text_normalizer("1,000원") == "천 원"
    assert korean_text_normalizer("정답률은 12.75%입니다.") == (
        "정답률은 십이 점 칠 오 퍼센트입니다"
    )
    assert korean_text_normalizer("온도는 −2.5도입니다.") == (
        "온도는 마이너스 이 점 오도입니다"
    )
    assert korean_text_normalizer("질량은 1.5×10^-3이다.") == (
        "질량은 일 점 오 곱하기 십의 마이너스 삼 제곱이다"
    )
    assert korean_text_normalizer("사과 21개와 스물한 개") == (
        "사과 이십일개와 이십일 개"
    )
    native_count = "라떼 하나랑 샌드위치 두 개 맞아요?"
    digit_count = "라떼 1랑 샌드위치 2 개 맞아요?"
    assert korean_text_normalizer(native_count) == korean_text_normalizer(digit_count)
    text_normalize = KoreanTextNormalizer()
    for date in (
        "2024년 10월 22일",
        "2024년 10월",
        "7월 22일",
        "이천이십사 년 오 월",
        "오 월 이십이 일",
    ):
        assert text_normalize(date) == date
    for time in ("오후 3시 20분", "3시 20분"):
        assert text_normalize(time) == time
    assert normalize("1.5 -2 2024-01-02") == ("일 점 오 마이너스 이 2024-01-02")
    assert normalize("1" + "0" * 52) == "1" + "0" * 52


def test_azerbaijani_cardinals_use_sourced_omissions_and_scale_words():
    from hyperion.text_norm.azerbaijani_number_normalizer import (
        AzerbaijaniDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.azerbaijani_text_normalizer import AzerbaijaniTextNormalizer

    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    examples = {
        "0": "sıfır",
        "1": "bir",
        "2": "iki",
        "3": "üç",
        "4": "dörd",
        "5": "beş",
        "6": "altı",
        "7": "yeddi",
        "8": "səkkiz",
        "9": "doqquz",
        "10": "on",
        "11": "on bir",
        "19": "on doqquz",
        "20": "iyirmi",
        "21": "iyirmi bir",
        "30": "otuz",
        "40": "qırx",
        "50": "əlli",
        "60": "altmış",
        "70": "yetmiş",
        "80": "səksən",
        "90": "doxsan",
        "98": "doxsan səkkiz",
        "99": "doxsan doqquz",
        "100": "yüz",
        "101": "yüz bir",
        "123": "yüz iyirmi üç",
        "200": "iki yüz",
        "285": "iki yüz səksən beş",
        "999": "doqquz yüz doxsan doqquz",
        "1000": "min",
        "1234": "min iki yüz otuz dörd",
        "2000": "iki min",
        "10000": "on min",
        "100000": "yüz min",
        "1000000": "bir milyon",
        "5000000": "beş milyon",
        "30453708": "otuz milyon dörd yüz əlli üç min yeddi yüz səkkiz",
        "550900042": "beş yüz əlli milyon doqquz yüz min qırx iki",
        "941837526": (
            "doqquz yüz qırx bir milyon səkkiz yüz otuz yeddi min "
            "beş yüz iyirmi altı"
        ),
        "1000000000": "bir milyard",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert AzerbaijaniTextNormalizer()("Məndə 21 kitab var.") == (
        "məndə iyirmi bir kitab var"
    )
    assert AzerbaijaniTextNormalizer()("həştad") == "səksən"
    assert AzerbaijaniTextNormalizer()("bir kitab") == "bir kitab"
    assert AzerbaijaniTextNormalizer()("iyun iki") == "iyun iki"
    expanded = {
        "2,34": "iki tam yüzdə otuz dörd",
        "5,03": "beş tam yüzdə sıfır üç",
        "-2": "mənfi iki",
        "−2,5": "mənfi iki tam onda beş",
        "+2": "müsbət iki",
        "+2,5": "müsbət iki tam onda beş",
        "25%": "iyirmi beş faiz",
        "3,25%": "üç tam yüzdə iyirmi beş faiz",
        "+25%": "müsbət iyirmi beş faiz",
        "1,2e3": "bir tam onda iki vurulsun on üstü üç",
        "+1,2e3": "müsbət bir tam onda iki vurulsun on üstü üç",
        "2,8×10^-7": "iki tam onda səkkiz vurulsun on üstü mənfi yeddi",
        "₼1,50": "bir manat əlli qəpik",
        "+₼1,50": "müsbət bir manat əlli qəpik",
        "₼+1,50": "müsbət bir manat əlli qəpik",
        "2 AZN": "iki manat",
        "+AZN 2": "müsbət iki manat",
        "-0,05 AZN": "mənfi sıfır manat beş qəpik",
        "IRR 12": "on iki IRR",
        "+IRR 12": "müsbət on iki IRR",
        "-250 IRR": "mənfi iki yüz əlli IRR",
        "RUB 12": "on iki RUB",
        "−1 000 RUB": "mənfi min RUB",
        "IRR ١٢٣": "yüz iyirmi üç IRR",
    }
    for source, expected in expanded.items():
        assert normalize(source) == expected
    assert AzerbaijaniTextNormalizer()("2,34") == "iki tam yüzdə otuz dörd"
    assert AzerbaijaniTextNormalizer()("+2") == "müsbət iki"
    assert AzerbaijaniTextNormalizer()("Qiymət: RUB 12.") == "qiymət on iki RUB"
    for unchanged in (
        "1.5",
        "2,345",
        "01,5",
        "2024-01-02",
        "12:30",
        "10e3",
        "$12",
        "2,50 EUR",
        "₼2,345",
        "IRR 12,50",
        "IRR 12.50",
        "RUB 1,50",
        "RUB 01",
        "IRR 012",
        "+2 + 3",
        "2 + 3",
        "1000000000000",
    ):
        assert normalize(unchanged) == unchanged
    assert normalize("1000000000000") == "1000000000000"


def test_kazakh_cardinals_follow_cyrillic_standalone_forms():
    from hyperion.text_norm.kazakh_number_normalizer import (
        KazakhDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.kazakh_text_normalizer import KazakhTextNormalizer

    normalize = KazakhDigitsToWordsNumberNormalizer()
    examples = {
        "0": "нөл",
        "1": "бір",
        "2": "екі",
        "9": "тоғыз",
        "10": "он",
        "11": "он бір",
        "19": "он тоғыз",
        "20": "жиырма",
        "21": "жиырма бір",
        "30": "отыз",
        "40": "қырық",
        "50": "елу",
        "60": "алпыс",
        "70": "жетпіс",
        "80": "сексен",
        "90": "тоқсан",
        "99": "тоқсан тоғыз",
        "100": "жүз",
        "101": "жүз бір",
        "200": "екі жүз",
        "999": "тоғыз жүз тоқсан тоғыз",
        "1000": "мың",
        "2021": "екі мың жиырма бір",
        "1000000": "миллион",
        "1000000000": "миллиард",
        "234567": "екі жүз отыз төрт мың бес жүз алпыс жеті",
    }
    _assert_sourced_number_examples(normalize, examples)
    assert KazakhTextNormalizer()("Менде 21 кітап бар.") == (
        "менде жиырма бір кітап бар"
    )
    assert KazakhTextNormalizer()("Бағасы +KZT 1,50") == (
        "бағасы плюс бір теңге елу тиын"
    )
    assert KazakhTextNormalizer()("5-ші сынып") == "бесінші сынып"
    assert KazakhTextNormalizer()("он бесінші күн") == "он бесінші күн"
    expanded = {
        "5-ші": "бесінші",
        "21-ші": "жиырма бірінші",
        "57-інші": "елу жетінші",
        "240-шы": "екі жүз қырқыншы",
        "1000-шы": "мыңыншы",
        "7,2": "жеті бүтін оннан екі",
        "0,01": "нөл бүтін жүзден бір",
        "5,03": "бес бүтін жүзден үш",
        "-2": "теріс екі",
        "−2,5": "теріс екі бүтін оннан бес",
        "25%": "жиырма бес пайыз",
        "3,25%": "үш бүтін жүзден жиырма бес пайыз",
        "₸1,50": "бір теңге елу тиын",
        "+₸1,50": "плюс бір теңге елу тиын",
        "2 KZT": "екі теңге",
        "KZT +2,02": "плюс екі теңге екі тиын",
        "-0,05 KZT": "теріс нөл теңге бес тиын",
        "KZT 0,00": "нөл теңге",
        "CNY 1": "бір қытай юані",
        "2 CNY": "екі қытай юані",
        "-CNY 5": "теріс бес қытай юані",
        "CNY +1": "плюс бір қытай юані",
        "UZS 1,25": "бір өзбекстан сомы жиырма бес тиын",
        "+UZS 1,25": "плюс бір өзбекстан сомы жиырма бес тиын",
        "0,50 UZS": "нөл өзбекстан сомы елу тиын",
        "-UZS 0,05": "теріс нөл өзбекстан сомы бес тиын",
        "5.0×10^-9": ("бес бүтін нөл көбейтілген онның минус тоғызыншы дәрежесі"),
        "+5,0 × 10^4": ("плюс бес бүтін нөл көбейтілген онның төртінші дәрежесі"),
        "1e+21": "бір көбейтілген онның плюс жиырма бірінші дәрежесі",
        "1e3": "бір көбейтілген онның үшінші дәрежесі",
    }
    for source, expected in expanded.items():
        assert normalize(source) == expected
    assert KazakhTextNormalizer()("7,2") == "жеті бүтін оннан екі"
    for unchanged in (
        "1.5",
        "0-ші",
        "01-ші",
        "1000000000000-шы",
        "2024-01-02",
        "+2 + 3",
        "2 + 3",
        "2,1234",
        "01,5",
        "2024-01-02",
        "12:30",
        "$12",
        "2,50 EUR",
        "KZT 01,00",
        "-KZT -2,00",
        "₸2,345",
        "CNY 1,25",
        "1,25 CNY",
        "UZS 1,234",
        "UZS 01,00",
        "CNY 01",
        "+KZT +2,00",
        "¥2",
        "01e3",
        "1e100",
        "1e",
        "KZT 5e3",
        "1000000000000",
    ):
        assert normalize(unchanged) == unchanged
    assert normalize("1.5 -2 2024-01-02") == "1.5 теріс екі 2024-01-02"
    assert normalize("1000000000000") == "1000000000000"


def test_slovak_cardinals_follow_compounding_and_scale_agreement():
    from hyperion.text_norm.slovak_number_normalizer import (
        SlovakDigitsToWordsNumberNormalizer,
        SlovakWordToDigitsNumberNormalizer,
    )
    from hyperion.text_norm.slovak_text_normalizer import SlovakTextNormalizer

    normalize = SlovakDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nula",
        "1": "jeden",
        "2": "dva",
        "9": "deväť",
        "10": "desať",
        "11": "jedenásť",
        "19": "devätnásť",
        "20": "dvadsať",
        "21": "dvadsaťjeden",
        "30": "tridsať",
        "40": "štyridsať",
        "50": "päťdesiat",
        "60": "šesťdesiat",
        "70": "sedemdesiat",
        "80": "osemdesiat",
        "90": "deväťdesiat",
        "99": "deväťdesiatdeväť",
        "100": "sto",
        "101": "stojeden",
        "110": "stodesať",
        "115": "stopätnásť",
        "123": "stodvadsaťtri",
        "200": "dvesto",
        "1000": "tisíc",
        "1001": "tisícjeden",
        "2000": "dvetisíc",
        "2012": "dvetisícdvanásť",
        "1000000": "milión",
        "2000000": "dva milióny",
        "1000000000": "miliarda",
        "1234567890": (
            "miliarda dvestotridsaťštyri miliónov "
            "päťstošesťdesiatsedemtisícosemstodeväťdesiat"
        ),
        "215461407892039002157189883901676": (
            "dvestopätnásť kvintiliónov štyristošesťdesiatjeden kvadriliárd "
            "štyristosedem kvadriliónov osemstodeväťdesiatdva triliárd "
            "tridsaťdeväť triliónov dve biliardy stopäťdesiatsedem biliónov "
            "stoosemdesiatdeväť miliárd osemstoosemdesiattri miliónov "
            "deväťstojedentisícšesťstosedemdesiatšesť"
        ),
        "719094234693663034822824384220291": (
            "sedemstodevätnásť kvintiliónov deväťdesiatštyri kvadriliárd "
            "dvestotridsaťštyri kvadriliónov šesťstodeväťdesiattri triliárd "
            "šesťstošesťdesiattri triliónov tridsaťštyri biliárd "
            "osemstodvadsaťdva biliónov osemstodvadsaťštyri miliárd "
            "tristoosemdesiatštyri miliónov "
            "dvestodvadsaťtisícdvestodeväťdesiatjeden"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    forward = SlovakWordToDigitsNumberNormalizer()
    for numeral, words in examples.items():
        if numeral == "1":
            assert forward(words) == words
        else:
            assert forward(words) == numeral
    assert forward("jeden človek") == "jeden človek"
    assert forward("dvadsaťjeden kníh") == "21 kníh"
    assert forward("dvetisíc") == "2000"
    assert forward("dva milióny") == "2000000"
    assert forward("dve miliardy") == "2000000000"
    assert forward("dva miliónov") == "dva miliónov"
    assert forward("jeden dva") == "jeden dva"
    assert forward("dva, tri") == "2, 3"
    assert forward("prvý a druhý") == "prvý a druhý"
    assert SlovakTextNormalizer()("Mám 21 kníh.") == ("mám dvadsaťjeden kníh")
    assert normalize("1.5 -2 2024-01-02") == "1.5 mínus dva 2024-01-02"
    assert normalize("1" + "0" * 33) == "1" + "0" * 33


def test_slovak_digits_to_words_supports_decimals_percent_signs_and_eur():
    from hyperion.text_norm.slovak_number_normalizer import (
        SlovakDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.slovak_text_normalizer import SlovakTextNormalizer

    normalize = SlovakDigitsToWordsNumberNormalizer()
    examples = {
        "1,25": "jedna celá dvadsaťpäť stotín",
        "2,05": "dve celé päť stotín",
        "41,2": "štyridsaťjeden celých dve desatiny",
        "1,20": "jedna celá dvadsať stotín",
        "-2,5": "mínus dve celé päť desatín",
        "+5": "plus päť",
        "+2,5": "plus dve celé päť desatín",
        "1%": "jedno percento",
        "2 %": "dve percentá",
        "5%": "päť percent",
        "55,5 %": "päťdesiatpäť celých päť desatín percenta",
        "EUR 1": "jedno euro",
        "2 €": "dve eurá",
        "5 EUR": "päť eur",
        "1,02 EUR": "jedno euro a dva centy",
        "+€1,50": "plus jedno euro a päťdesiat centov",
        "68,50 €": "šesťdesiatosem eur a päťdesiat centov",
        "−0,01 EUR": "mínus jeden cent",
        "1 234,56 EUR": "tisícdvestotridsaťštyri eur a päťdesiatšesť centov",
        "١,٢٥": "jedna celá dvadsaťpäť stotín",
        "1e3": "jeden krát desať na exponent tri",
        "3,2×10^4": "tri celé dve desatiny krát desať na exponent štyri",
        "−2,05E−3": ("mínus dve celé päť stotín krát desať na exponent mínus tri"),
        "+1,25e+2": (
            "plus jedna celá dvadsaťpäť stotín krát desať na exponent plus dva"
        ),
    }
    for source, expected in examples.items():
        assert normalize(source) == expected, source

    assert SlovakTextNormalizer()("Cena: 2,05 €; zvýšenie 2,5 %.") == (
        "cena dve eurá a päť centov zvýšenie dve celé päť desatín percenta"
    )
    assert SlovakTextNormalizer()("Hmotnosť +3,2×10^-4 kg.") == (
        "hmotnosť plus tri celé dve desatiny krát desať na exponent mínus štyri kg"
    )
    for unsupported in (
        "1.234",
        "1,2345",
        "1.234,56",
        "0005",
        "10:30",
        "2024-01-02",
        "1-2",
        "1.",
        "1. miesto",
        "$5",
        "€1,234",
        "€2024-01-02",
        "1-2 EUR",
        "EUR 1+2",
        "EUR 1-2",
        "1+2 EUR",
        "1-2 EUR",
        "+EUR +2",
        "EUR 1e3",
        "1e3 EUR",
        "01,2e3",
        "1e1000000000000000000000000000000000",
        "1000000000000000000000000000000000",
    ):
        assert normalize(unsupported) == unsupported, unsupported


def test_latvian_cardinals_follow_hundreds_and_scale_inflection():
    from hyperion.text_norm.latvian_number_normalizer import (
        LatvianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.latvian_text_normalizer import LatvianTextNormalizer

    normalize = LatvianDigitsToWordsNumberNormalizer()
    examples = {
        "0": "nulle",
        "1": "viens",
        "2": "divi",
        "9": "deviņi",
        "10": "desmit",
        "11": "vienpadsmit",
        "19": "deviņpadsmit",
        "20": "divdesmit",
        "21": "divdesmit viens",
        "30": "trīsdesmit",
        "40": "četrdesmit",
        "50": "piecdesmit",
        "60": "sešdesmit",
        "70": "septiņdesmit",
        "80": "astoņdesmit",
        "90": "deviņdesmit",
        "99": "deviņdesmit deviņi",
        "100": "simts",
        "101": "simtu viens",
        "109": "simtu deviņi",
        "110": "simts desmit",
        "115": "simts piecpadsmit",
        "123": "simts divdesmit trīs",
        "200": "divi simti",
        "999": "deviņi simti deviņdesmit deviņi",
        "1000": "tūkstotis",
        "1001": "tūkstotis viens",
        "2012": "divi tūkstoši divpadsmit",
        "1000000": "miljons",
        "1000000000": "miljards",
        "1234567890": (
            "miljards divi simti trīsdesmit četri miljoni pieci simti "
            "sešdesmit septiņi tūkstoši astoņi simti deviņdesmit"
        ),
        "215461407892039002157189883901676": (
            "divi simti piecpadsmit nontiljoni četri simti sešdesmit "
            "viens oktiljons četri simti septiņi septiljoni astoņi "
            "simti deviņdesmit divi sikstiljoni trīsdesmit deviņi "
            "kvintiljoni divi kvadriljoni simts piecdesmit septiņi "
            "triljoni simts astoņdesmit deviņi miljardi astoņi simti "
            "astoņdesmit trīs miljoni deviņi simti viens tūkstotis "
            "seši simti septiņdesmit seši"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    assert LatvianTextNormalizer()("Man ir 21 vārds.") == (
        "man ir divdesmit viens vārds"
    )
    assert LatvianTextNormalizer()("Temperatūra +5.") == "temperatūra plus pieci"
    assert normalize("1.5 -2 2024-01-02") == ("1.5 mīnus divi 2024-01-02")
    assert normalize("+5") == "plus pieci"
    assert normalize("+2,50") == "plus divi komats piecdesmit"
    assert normalize("+10%") == "plus desmit procentu"
    assert normalize("+25,33 EUR") == (
        "plus divdesmit pieci eiro un trīsdesmit trīs centi"
    )
    assert normalize("€25,33") == "divdesmit pieci eiro un trīsdesmit trīs centi"
    assert normalize("25,33 €") == "divdesmit pieci eiro un trīsdesmit trīs centi"
    assert normalize("EUR 0,01") == "nulle eiro un viens cents"
    assert normalize("1,00 €") == "viens eiro un nulle centu"
    assert normalize("EUR 1 EUR") == "EUR 1 EUR"
    assert normalize("€1,5") == "€1,5"
    assert LatvianTextNormalizer()("Cena ir €25,33.") == (
        "cena ir divdesmit pieci eiro un trīsdesmit trīs centi"
    )
    assert normalize("2 + 3") == "divi + trīs"
    assert normalize("1" + "0" * 33) == "1" + "0" * 33
    assert SwedishTextNormalizer()("Jag har 21 böcker och en hund") == (
        "jag har tjugoett böcker och en hund"
    )
    assert SwedishTextNormalizer()("tjugoen dagar och en katt") == (
        "tjugoett dagar och en katt"
    )
    assert SwedishTextNormalizer()("hundraen") == "etthundraett"
    assert SwedishTextNormalizer()("en hund") == "en hund"


def test_latvian_scientific_notation_preserves_mantissa_and_signed_exponent():
    from hyperion.text_norm.latvian_number_normalizer import (
        LatvianDigitsToWordsNumberNormalizer,
    )
    from hyperion.text_norm.latvian_text_normalizer import LatvianTextNormalizer

    normalize = LatvianDigitsToWordsNumberNormalizer()
    assert normalize("3,65·10^3") == (
        "trīs komats seši pieci reizināts ar desmit pakāpē trīs"
    )
    assert normalize("−4,7 × 10^-8") == (
        "mīnus četri komats septiņi reizināts ar desmit pakāpē mīnus astoņi"
    )
    assert normalize("1,2e+3") == (
        "viens komats divi reizināts ar desmit pakāpē plus trīs"
    )
    assert normalize("1,000e3") == (
        "viens komats nulle nulle nulle reizināts ar desmit pakāpē trīs"
    )
    for text in (
        "01,2e3",
        "1e",
        "1e3.4",
        "EUR 1e3",
        "1,2e1000000000000000000000000000000000",
    ):
        assert normalize(text) == text
    assert LatvianTextNormalizer()("Attālums 3,65·10^3 metri") == (
        "attālums trīs komats seši pieci reizināts ar desmit pakāpē trīs metri"
    )


def test_khmer_cardinals_follow_modern_decimal_number_words():
    from hyperion.text_norm.khmer_number_normalizer import (
        KhmerDigitsToWordsNumberNormalizer,
    )

    normalize = KhmerDigitsToWordsNumberNormalizer()
    examples = {
        "0": "សូន្យ",
        "1": "មួយ",
        "2": "ពីរ",
        "5": "ប្រាំ",
        "6": "ប្រាំមួយ",
        "9": "ប្រាំបួន",
        "10": "ដប់",
        "11": "ដប់មួយ",
        "15": "ដប់ប្រាំ",
        "19": "ដប់ប្រាំបួន",
        "20": "ម្ភៃ",
        "21": "ម្ភៃមួយ",
        "29": "ម្ភៃប្រាំបួន",
        "30": "សាមសិប",
        "40": "សែសិប",
        "50": "ហាសិប",
        "60": "ហុកសិប",
        "70": "ចិតសិប",
        "80": "ប៉ែតសិប",
        "90": "កៅសិប",
        "99": "កៅសិបប្រាំបួន",
        "100": "មួយរយ",
        "200": "ពីររយ",
        "101": "មួយរយមួយ",
        "999": "ប្រាំបួនរយកៅសិបប្រាំបួន",
        "1000": "មួយពាន់",
        "10000": "មួយម៉ឺន",
        "100000": "មួយសែន",
        "1000000": "មួយលាន",
        "10000000": "ដប់លាន",
        "9999999": (
            "ប្រាំបួនលានប្រាំបួនសែនប្រាំបួនម៉ឺនប្រាំបួនពាន់" "ប្រាំបួនរយកៅសិបប្រាំបួន"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    # The forward parser remains limited to ten million. Fresh News uses
    # 115 million, 1.51 billion, and 12.03 billion financial amounts; CLDR
    # independently uses ``ប៊ីលាន`` for 1,000,000,000.
    large_examples = {
        "100000000": "មួយរយលាន",
        "115000000": "មួយរយដប់ប្រាំលាន",
        "1000000000": "មួយប៊ីលាន",
        "1510000000": "មួយប៊ីលានប្រាំរយដប់លាន",
        "12030000000": "ដប់ពីរប៊ីលានសាមសិបលាន",
        "440000000000": "បួនរយសែសិបប៊ីលាន",
        "999999999999": (
            "ប្រាំបួនរយកៅសិបប្រាំបួនប៊ីលាន"
            "ប្រាំបួនរយកៅសិបប្រាំបួនលាន"
            "ប្រាំបួនសែនប្រាំបួនម៉ឺនប្រាំបួនពាន់"
            "ប្រាំបួនរយកៅសិបប្រាំបួន"
        ),
    }
    for numeral, words in large_examples.items():
        assert normalize(numeral) == words
    for attached_word in ("ជំរាប12", "12ជំរាប", "Ж12", "12Ж"):
        assert normalize(attached_word) == attached_word

    assert normalize("១២៣") == "មួយរយម្ភៃបី"
    assert normalize("1.5 -2 2024-10-22 10000000") == (
        "មួយ ចុច ប្រាំ ដក ពីរ 2024-10-22 ដប់លាន"
    )
    assert normalize("KHR 440000000000") == "បួនរយសែសិបប៊ីលាន រៀល"
    assert normalize("USD 1000000000") == "មួយប៊ីលាន ដុល្លារ"
    assert normalize("USD 1.51 billion") == "មួយប៊ីលានប្រាំរយដប់លាន ដុល្លារ"
    assert normalize("USD 12.03 billion") == "ដប់ពីរប៊ីលានសាមសិបលាន ដុល្លារ"
    assert KhmerTextNormalizer()("440000000000 រៀល") == ("បួនរយសែសិបប៊ីលាន រៀល")
    assert KhmerTextNormalizer()("ខ្ញុំមាន ២១ សៀវភៅ។") == "ខ្ញុំមាន ម្ភៃមួយ សៀវភៅ"
    scientific_examples = {
        # The official Grade 8 mathematics text reads 5^2 as
        # ``5 ស្វ័យគុណ 2`` and defines scientific notation as A × 10^n.
        "5×10^2": "ប្រាំ គុណ ដប់ ស្វ័យគុណ ពីរ",
        "1e3": "មួយ គុណ ដប់ ស្វ័យគុណ បី",
        "1.2e-3": "មួយ ចុច ពីរ គុណ ដប់ ស្វ័យគុណ ដក បី",
        "−2×10^4": "ដក ពីរ គុណ ដប់ ស្វ័យគុណ បួន",
        "1e3%": "មួយ គុណ ដប់ ស្វ័យគុណ បី ភាគរយ",
        "1.2e-3%": "មួយ ចុច ពីរ គុណ ដប់ ស្វ័យគុណ ដក បី ភាគរយ",
        "−2×10^4%": "ដក ពីរ គុណ ដប់ ស្វ័យគុណ បួន ភាគរយ",
    }
    for numeral, words in scientific_examples.items():
        assert normalize(numeral) == words
    for unsupported in (
        "+1e3",
        "0.5e2",
        "10e3",
        "1e",
        "1e3.4",
        "1e1000000000000000000000000000000000",
        "01e3%",
        "1e3%%",
        "USD 1e3%",
        "1e3% USD",
        "USD 1e3",
        "KHR 1.25",
        "1.25 KHR",
    ):
        assert normalize(unsupported) == unsupported
    assert KhmerTextNormalizer()("អត្រា 1e3%។") == (
        "អត្រា មួយ គុណ ដប់ ស្វ័យគុណ បី ភាគរយ"
    )


def test_gujarati_cardinals_use_attested_irregular_forms_and_scales():
    from hyperion.text_norm.gujarati_number_normalizer import (
        GujaratiDigitsToWordsNumberNormalizer,
    )

    normalize = GujaratiDigitsToWordsNumberNormalizer()
    examples = {
        "0": "શૂન્ય",
        "1": "એક",
        "2": "બે",
        "9": "નવ",
        "10": "દસ",
        "11": "અગિયાર",
        "18": "અઢાર",
        "19": "ઓગણિસ",
        "20": "વીસ",
        "21": "એકવીસ",
        "29": "ઓગણત્રીસ",
        "30": "ત્રીસ",
        "37": "સડત્રીસ",
        "40": "ચાલીસ",
        "50": "પચાસ",
        "60": "સાઈઠ",
        "69": "અગણોસિત્તેર",
        "70": "સિત્તેર",
        "80": "એંસી",
        "90": "નેવું",
        "99": "નવ્વાણું",
        "100": "સો",
        "101": "એકસો એક",
        "200": "બસો",
        "999": "નવસો નવ્વાણું",
        "1000": "હજાર",
        "2000": "બે હજાર",
        "10000": "દસ હજાર",
        "100000": "લાખ",
        "1000000": "દસ લાખ",
        "10000000": "કરોડ",
        "100000000": "દસ કરોડ",
        "1000000000": "અબજ",
        "10000000000": "ખર્વ",
        "100000000000": "નિખર્વ",
        "999999999999": "નવ નિખર્વ નવ ખર્વ નવ અબજ નવ્વાણું કરોડ નવ્વાણું લાખ નવ્વાણું હજાર નવસો નવ્વાણું",
        "999999999": "નવ્વાણું કરોડ નવ્વાણું લાખ નવ્વાણું હજાર નવસો નવ્વાણું",
    }
    _assert_sourced_number_examples(normalize, examples)

    assert normalize("૧૨૩") == "એકસો તેવીસ"
    assert normalize("1.5 -2 2024-10-22") == ("એક દશાંશચિહ્ન પાંચ ઋણ બે 2024-10-22")
    assert normalize("7.05 50% -12.30%") == (
        "સાત દશાંશચિહ્ન શૂન્ય પાંચ પચાસ ટકા ઋણ બાર દશાંશચિહ્ન ત્રણ શૂન્ય ટકા"
    )
    assert normalize("+7.05 +50%") == ("ધન સાત દશાંશચિહ્ન શૂન્ય પાંચ ધન પચાસ ટકા")
    assert normalize("₹5.75 INR 1,23,456.50") == (
        "પાંચ રૂપિયા પંચોતેર પૈસા લાખ તેવીસ હજાર ચારસો છપ્પન રૂપિયા પચાસ પૈસા"
    )
    assert normalize("+₹5.75 +PKR 5") == (
        "ધન પાંચ રૂપિયા પંચોતેર પૈસા ધન પાંચ પાકિસ્તાની રૂપિયા"
    )
    assert normalize("₹1.234 2024-10-22") == "₹1.234 2024-10-22"
    assert normalize("ઘર12") == "ઘર12"
    assert normalize("12ઘર") == "12ઘર"
    assert normalize("ઘર 12") == "ઘર બાર"
    assert GujaratiTextNormalizer()("મારી પાસે ૨૧ પુસ્તકો છે.") == (
        "મારી પાસે એકવીસ પુસ્તકો છે"
    )
    assert GujaratiTextNormalizer()("માપ 7.05 અને 50%, ₹5.75.") == (
        "માપ સાત દશાંશચિહ્ન શૂન્ય પાંચ અને પચાસ ટકા પાંચ રૂપિયા પંચોતેર પૈસા"
    )
    assert GujaratiTextNormalizer()("+7.05 +₹5.75 +PKR 5") == (
        "ધન સાત દશાંશચિહ્ન શૂન્ય પાંચ ધન પાંચ રૂપિયા પંચોતેર પૈસા "
        "ધન પાંચ પાકિસ્તાની રૂપિયા"
    )
    assert GujaratiTextNormalizer()("₹1.234 અને -5.") == "₹1.234 અને ઋણ પાંચ"
    assert GujaratiTextNormalizer()("ઓગણીસ પુસ્તકો") == "ઓગણિસ પુસ્તકો"
    assert GujaratiTextNormalizer()("પચીસ પુસ્તકો") == "પચ્ચીસ પુસ્તકો"
    assert GujaratiTextNormalizer()("એક પુસ્તક") == "એક પુસ્તક"
    assert GujaratiTextNormalizer()("બે ડૉલર") == "બે ડૉલર"
    assert GujaratiTextNormalizer()("યુરો બે") == "યુરો બે"


def test_malagasy_cardinals_use_reverse_place_order_and_sourced_connectors():
    from hyperion.text_norm.malagasy_number_normalizer import (
        MalagasyDigitsToWordsNumberNormalizer,
    )

    normalize = MalagasyDigitsToWordsNumberNormalizer()
    examples = {
        "0": "aotra",
        "1": "iray",
        "2": "roa",
        "9": "sivy",
        "10": "folo",
        "11": "iraika ambin'ny folo",
        "111": "iraika ambin'ny folo amby zato",
        "211": "iraika ambin'ny folo sy roanjato",
        "12": "roa ambin'ny folo",
        "19": "sivy ambin'ny folo",
        "20": "roapolo",
        "21": "iraika amby roapolo",
        "29": "sivy amby roapolo",
        "30": "telopolo",
        "40": "efapolo",
        "50": "dimampolo",
        "60": "enimpolo",
        "70": "fitopolo",
        "80": "valopolo",
        "90": "sivifolo",
        "99": "sivy amby sivifolo",
        "100": "zato",
        "101": "iraika amby zato",
        "110": "folo amby zato",
        "120": "roapolo amby zato",
        "137": "fito amby telopolo amby zato",
        "200": "roanjato",
        "300": "telonjato",
        "400": "efajato",
        "500": "dimanjato",
        "600": "eninjato",
        "700": "fitonjato",
        "800": "valonjato",
        "900": "sivinjato",
        "817": "fito ambin'ny folo sy valonjato",
        "1000": "arivo",
        "1978": "valo amby fitopolo sy sivinjato sy arivo",
        "2000": "roa arivo",
        "10000": "iray alina",
        "100000": "iray hetsy",
        "1000000": "iray tapitrisa",
        "1000000000": "arivo tapitrisa",
        "15968": "valo amby enimpolo sy sivinjato sy dimy arivo sy iray alina",
        "99573": "telo amby fitopolo sy dimanjato sy sivy arivo sy sivy alina",
        "80638": "valo amby telopolo sy eninjato sy valo alina",
        "2026": "enina amby roapolo sy roa arivo",
        "3568942": (
            "roa amby efapolo sy sivinjato sy valo arivo sy enina alina "
            "sy dimy hetsy sy telo tapitrisa"
        ),
        "999999999999": (
            "sivy amby sivifolo sy sivinjato sy sivy arivo sy sivy alina "
            "sy sivy hetsy sy sivy amby sivifolo sy sivinjato sy sivy "
            "arivo sy sivy alina sy sivy hetsy tapitrisa"
        ),
    }
    _assert_sourced_number_examples(normalize, examples)
    for attached_word in ("Ж12", "12Ж", "অ12", "12অ"):
        assert normalize(attached_word) == attached_word

    assert normalize("1.5 -2 2024-10-22 1000000000000") == (
        "1.5 isa miiba roa 2024-10-22 1000000000000"
    )
    sourced_expressions = {
        "3,14": "telo faingo efatra ambin'ny folo",
        "3,05": "telo faingo aotra dimy",
        "-2": "isa miiba roa",
        "−3,5": "isa miiba telo faingo dimy",
        "-1,0%": "isa miiba iray faingo aotra isan-jato",
        "+25": "isa miabo dimy amby roapolo",
        "+0,5": "isa miabo aotra faingo dimy",
        "+25%": "isa miabo dimy amby roapolo isan-jato",
        "25%": "dimy amby roapolo isan-jato",
        "MGA 100000": "iray hetsy ariary",
        "Ar 100000": "iray hetsy ariary",
        "100000 MGA": "iray hetsy ariary",
        "-Ar 100": "isa miiba zato ariary",
        "MGA −2": "isa miiba roa ariary",
        "+Ar 1,2": "isa miabo iray ariary sy iray iraimbilanja",
        "MGA +1,2": "isa miabo iray ariary sy iray iraimbilanja",
        "Ar 1,2": "iray ariary sy iray iraimbilanja",
        "MGA 1,20": "iray ariary sy iray iraimbilanja",
        "0,40 Ar": "aotra ariary sy roa iraimbilanja",
        "−Ar 2,8": "isa miiba roa ariary sy efatra iraimbilanja",
        "Ar 1,00": "iray ariary",
    }
    for written, spoken in sourced_expressions.items():
        assert normalize(written) == spoken
    for unsupported in (
        "3.14",  # period notation is ambiguous with Malagasy grouping
        "3,141",  # three-digit fraction may be grouping
        "Ar 1,1",  # Cannot be expressed as an integer count of iraimbilanja.
        "Ar 1,3",
        "Ar 1,5",
        "Ar 1,50",  # Half an iraimbilanja cannot be represented exactly.
        "Ar 1,234",
    ):
        assert normalize(unsupported) == unsupported
    for addition in ("2 + 3", "2 + 3 + 4", "2,5 + 3,5", "2 +3", "2+3"):
        assert normalize(addition) == addition
    assert MalagasyTextNormalizer()("Manana boky 21 aho.") == (
        "manana boky iraika amby roapolo aho"
    )
    assert MalagasyTextNormalizer()("Vidiny: Ar 1,2") == (
        "vidiny iray ariary sy iray iraimbilanja"
    )
    assert MalagasyTextNormalizer()("Vidiny: Ar 1,1") == "vidiny ar 1,1"
    assert MalagasyTextNormalizer()("Fiovana: +25%.") == (
        "fiovana isa miabo dimy amby roapolo isan jato"
    )


def test_malagasy_scientific_notation_uses_sourced_math_vocabulary():
    from hyperion.text_norm.malagasy_number_normalizer import (
        MalagasyDigitsToWordsNumberNormalizer,
    )

    normalize = MalagasyDigitsToWordsNumberNormalizer()
    assert normalize("1e3") == "iray ampitomboina folo toraka telo"
    assert normalize("1,25e-3") == (
        "iray faingo roa dimy ampitomboina folo toraka isa miiba telo"
    )
    assert normalize("−2,5×10^+2") == (
        "isa miiba roa faingo dimy ampitomboina folo toraka isa miabo roa"
    )
    assert normalize("1e") == "1e"
    assert normalize("1e1000000000000") == "1e1000000000000"
    assert MalagasyTextNormalizer()("1e3") == "iray ampitomboina folo toraka telo"
