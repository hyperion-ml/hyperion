"""Faroese cardinal normalization for independently sourced values."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_FAROESE_DECIMAL_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"(?P<sign>[+\-−]?)(?P<integer>(?:\d{1,3}(?:[ .\u00a0\u202f]\d{3})+|\d+))"
    r"(?:,(?P<fraction>\d+))?(?:[ \u00a0\u202f]*(?P<percent>[%％]))?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\d)"
)
_FAROESE_DKK_AMOUNT = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"(?P<sign>[+\-−]?)(?:(?P<prefix_currency>DKK|FOK|kr\.?)\s*(?P<prefix_amount>\d+(?:,\d{1,2})?)|"
    r"(?P<suffix_amount>\d+(?:,\d{1,2})?)\s*(?P<suffix_currency>DKK|FOK|kr\.?))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\d)",
    flags=regex.IGNORECASE,
)
_FAROESE_ARITHMETIC_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
    r"\s*(?:\+|×|x|X|÷|/|\s+[-−]\s+)\s*"
    r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)

_FAROESE_FORMS = {
    0: "null",
    1: "eitt",
    2: "tvey",
    3: "trý",
    4: "fýra",
    5: "fimm",
    6: "seks",
    7: "sjey",
    8: "átta",
    9: "níggju",
    10: "tíggju",
    11: "ellivu",
    12: "tólv",
    13: "trettan",
    14: "fjórtan",
    15: "fimmtan",
    16: "sekstan",
    17: "seytjan",
    18: "átjan",
    19: "nítjan",
    20: "tjúgu",
    21: "ein og tjúgu",
    22: "tvey og tjúgu",
    23: "tríggir og tjúgu",
    24: "fýra og tjúgu",
    25: "fimm og tjúgu",
    26: "seks og tjúgu",
    27: "sjey og tjúgu",
    28: "átta og tjúgu",
    29: "níggju og tjúgu",
    30: "tríati",
    40: "fýrati",
    50: "fimmti",
    60: "seksti",
    70: "sjeyti",
    80: "áttati",
    90: "níti",
    100: "eitt hundrað",
    200: "tvey hundrað",
    300: "trý hundrað",
    1_000: "eitt túsund",
    2_000: "tvey túsund",
    100_000: "hundrað túsund",
    1_000_000: "ein millión",
    2_000_000: "tveir milliónir",
    1_000_000_000: "ein milliard",
    1_000_000_000_000: "ein billión",
}

_FAROESE_ALIASES = {
    "einogtjúgu": 21,
    "tveyogtjúgu": 22,
    "tveir": 2,
    "tvær": 2,
    "tríggir": 3,
    "tríggjar": 3,
    "fjúrtan": 14,
    "fimtan": 15,
    "tredivu": 30,
    "fjøruti": 40,
    "hálvtrýss": 50,
    "trýss": 60,
    "hálvfjers": 70,
    "hálvfjerðs": 70,
    "fýrs": 80,
    "hálvfems": 90,
    "hundrað": 100,
    "tveir og tjúgu": 22,
    "tvær og tjúgu": 22,
    "trý og tjúgu": 23,
    "tríggjar og tjúgu": 23,
    "tveir milliónir": 2_000_000,
}

# GiellaLT's independently maintained digit-to-text lexc grammar composes
# tens and units in compact order (tens+unit) and also has a legacy
# unit+``og``+tens path. Keep these two source-defined patterns explicit; do
# not generalize the same composition to hundreds or scale phrases here.
_FAROESE_COMPOUND_TENS = {
    20: ("tjúgu",),
    30: ("tríati",),
    40: ("fýrati",),
    50: ("fimmti",),
    60: ("seksti",),
    70: ("sjeyti",),
    80: ("áttati", "fýrs"),
    90: ("níti",),
}
_FAROESE_OLD_TENS = {
    20: ("tjúgu",),
    30: ("tríati",),
    40: ("fýrati",),
    50: ("fimmti", "hálvtrýss"),
    60: ("seksti", "trýss"),
    70: ("sjeyti", "hálvfjerðs", "hálvfjers"),
    80: ("áttati", "fýrs"),
    90: ("níti", "hálvfems"),
}
_FAROESE_OLD_UNIT_PREFIXES = {
    1: ("einog",),
    2: ("tveirog", "tveyog", "tværog"),
    3: ("trýog", "tríggirog", "tríggjarog"),
    4: ("fýraog",),
    5: ("fimmog",),
    6: ("seksog",),
    7: ("sjeyog",),
    8: ("áttaog",),
    9: ("níggjuog",),
}


def _build_faroese_compound_forms() -> dict[str, int]:
    """Build the compact under-100 forms licensed by GiellaLT's lexc rules."""
    forms: dict[str, int] = {}
    units = {value: _FAROESE_FORMS[value] for value in range(1, 10)}
    for tens, tens_forms in _FAROESE_COMPOUND_TENS.items():
        for tens_form in tens_forms:
            for unit, unit_form in units.items():
                forms[f"{tens_form}{unit_form}"] = tens + unit
    for unit, prefixes in _FAROESE_OLD_UNIT_PREFIXES.items():
        for prefix in prefixes:
            for tens, tens_forms in _FAROESE_OLD_TENS.items():
                for tens_form in tens_forms:
                    forms[f"{prefix}{tens_form}"] = unit + tens
    return forms


_FAROESE_COMPOUND_FORMS = _build_faroese_compound_forms()


class FaroeseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell cardinal integers with canonical standalone Faroese forms.

    The current table intentionally covers only values with independently
    attested canonical forms; other integer cardinals are left unchanged.
    Supported decimals use comma notation, ``komma``, and digit-by-digit
    fractional reading. Negative values use ``minus`` and percentages use
    ``prosent``. Periods and spaces group thousands; comma is the decimal mark.
    Explicit DKK codes and the unofficial FOK alias are supported without a
    locale. Ambiguous ``kr`` and ``kr.`` markers require a Faroese locale for
    the Faroe Islands or Denmark.
    Each major/minor count must occur in the independently sourced Faroese
    form table.

    Attributes:
        max_value: Largest tabled value (one trillion).
    """

    max_value = 1_000_000_000_000
    forms = _FAROESE_FORMS
    _forms = forms  # Retain the previous internal attribute for compatibility.
    aliases = _FAROESE_ALIASES

    def __init__(self, currency_locale: str | None = None) -> None:
        """Initialize Faroese currency handling.

        Args:
            currency_locale: Optional Faroese language-country locale. ``fo``
                and ``fao`` locales for the Faroe Islands or Denmark resolve
                the otherwise ambiguous ``kr`` marker as DKK, the official
                accounting code for the Faroese króna.
        """
        parts = (currency_locale or "").lower().replace("_", "-").split("-")
        self._accept_kr_symbol = (
            len(parts) >= 2
            and parts[0] in {"fo", "fao"}
            and parts[-1] in {"fo", "fro", "dk", "dnk"}
        )

    def _replace_dkk_amounts(self, text: str) -> str:
        """Expand explicit DKK amounts within the attested Faroese lexicon."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            marker = match.group("prefix_currency") or match.group("suffix_currency")
            if marker.lower().startswith("kr") and not self._accept_kr_symbol:
                return match.group()
            major_text, separator, minor_text = amount.partition(",")
            if len(major_text) > 1 and major_text.startswith("0"):
                return match.group()
            try:
                major = int("".join(str(unicodedata.decimal(c)) for c in major_text))
                minor = (
                    int(
                        "".join(str(unicodedata.decimal(c)) for c in minor_text).ljust(
                            2, "0"
                        )
                    )
                    if separator
                    else 0
                )
            except (ValueError, TypeError):
                return match.group()
            if major not in self.forms or minor not in self.forms:
                return match.group()

            if major == 1:
                parts = ["ein króna"]
            elif major == 2:
                parts = ["tvær krónur"]
            elif major == 3:
                parts = ["tríggjar krónur"]
            else:
                parts = [f"{self.forms[major]} krónur"]
            if minor:
                minor_word = "eitt" if minor == 1 else self.forms[minor]
                minor_unit = "oyra" if minor == 1 else "oyru"
                parts.append(f"{minor_word} {minor_unit}")
            result = " og ".join(parts)
            sign = match.group("sign") or ""
            if sign in {"-", "−"}:
                return "minus " + result
            return "pluss " + result if sign == "+" else result

        return _FAROESE_DKK_AMOUNT.sub(replace, text)

    @classmethod
    def _supported_numeric_expression(cls, token: str) -> bool:
        """Return whether the Faroese renderer can spell a complete token."""
        scientific = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if scientific is not None:
            _, integer, fraction, _, exponent = scientific
            return (
                (len(integer) == 1 or not integer.startswith("0"))
                and int(integer) in cls.forms
                and int(exponent) in cls.forms
                and all(int(digit) in cls.forms for digit in fraction)
            )
        match = _FAROESE_DECIMAL_PATTERN.fullmatch(token)
        if match is None:
            return False
        integer = match.group("integer")
        groups = regex.split(r"[ .\u00a0\u202f]", integer)
        if len(groups) > 1 and (
            len(groups[0]) > 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        digits = "".join(groups)
        try:
            value = int("".join(str(unicodedata.decimal(char)) for char in digits))
        except (ValueError, TypeError):
            return False
        if value not in cls.forms:
            return False
        fraction = match.group("fraction")
        return fraction is None or all(
            int(unicodedata.decimal(char)) in cls.forms for char in fraction
        )

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Keep unsupported numeric syntax intact through text cleanup."""
        text = self._replace_dkk_amounts(text)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._supported_numeric_expression,
            additional_pattern=_FAROESE_ARITHMETIC_PATTERN,
        )

    def __call__(self, text: str) -> str:
        """Expand independently sourced cardinal integer tokens.

        Args:
            text: Faroese text containing integer tokens.

        Returns:
            Text with tabled integers spelled in Faroese.
        """
        text = self._replace_dkk_amounts(text)
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._supported_numeric_expression,
            additional_pattern=_FAROESE_ARITHMETIC_PATTERN,
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._supported_numeric_expression(token):
                return token
            parsed = _FAROESE_DECIMAL_PATTERN.fullmatch(token)
            assert parsed is not None
            integer = regex.sub(r"[ .\u00a0\u202f]", "", parsed.group("integer"))
            value = int("".join(str(unicodedata.decimal(char)) for char in integer))
            words = self.forms[value]
            fraction = parsed.group("fraction")
            if fraction is not None:
                words += " komma " + " ".join(
                    self.forms[int(unicodedata.decimal(char))] for char in fraction
                )
            if parsed.group("percent") is not None:
                words += " prosent"
            sign = parsed.group("sign") or ""
            if sign in {"-", "−"}:
                words = "minus " + words
            elif sign == "+":
                words = "pluss " + words
            return words

        text = _FAROESE_DECIMAL_PATTERN.sub(replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_scientific_expression(cls, match: regex.Match[str]) -> str:
        """Render sourced Faroese scientific notation without evaluating it."""
        parsed = BaseNumberNormalizer._parse_scientific_components(
            match.group(), decimal_separator=",", max_value=cls.max_value
        )
        if parsed is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parsed
        if (
            (len(integer) > 1 and integer.startswith("0"))
            or int(integer) not in cls.forms
            or int(exponent) not in cls.forms
            or any(int(digit) not in cls.forms for digit in fraction)
        ):
            return match.group()
        mantissa = cls.forms[int(integer)]
        if fraction:
            mantissa += " komma " + " ".join(
                cls.forms[int(digit)] for digit in fraction
            )
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "pluss " + mantissa
        exponent_words = cls.forms[int(exponent)]
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "pluss " + exponent_words
        return f"{mantissa} faldað við tíggju í {exponent_words}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self.forms.get(value, match.group())


class FaroeseWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Recognize Faroese cardinals in sourced phrases and under-100 forms.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest independently attested value in the phrase table.
    """

    digits_to_words_normalizer_class = FaroeseDigitsToWordsNumberNormalizer
    max_value = 1_000_000_000_000
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+")
    _phrase_to_value = {phrase: value for value, phrase in _FAROESE_FORMS.items()}
    _phrase_to_value.update(
        {phrase: value for phrase, value in _FAROESE_ALIASES.items()}
    )
    _phrase_to_value.update(_FAROESE_COMPOUND_FORMS)
    _number_words = {word for phrase in _phrase_to_value for word in phrase.split()}
    _number_words.add("og")

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize only case and canonical Unicode composition."""
        return unicodedata.normalize("NFC", word.lower())

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Match the longest complete phrase in the independently attested table."""
        phrase_end = start
        while phrase_end < len(words) and cls._is_number_word(words[phrase_end]):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            phrase = " ".join(words[start:end])
            value = cls._phrase_to_value.get(phrase)
            if value is not None:
                # Bare ``eitt`` and ``ein`` are also articles; scale and
                # compound phrases provide enough context to identify a value.
                if end == start + 1 and phrase in {"eitt", "ein", "einar"}:
                    return None
                return value, end
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token occurs in a supported Faroese phrase."""
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        """Do not treat the list conjunction as a number-expression start."""
        return word != "og" and super()._can_start_number(word)

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Treat ``og`` as a list boundary except in unparsed scale phrases."""
        if end >= len(words) or words[end] != "og":
            return False
        return not any(
            word in {"hundrað", "túsund", "millión"} for word in words[start:end]
        )
