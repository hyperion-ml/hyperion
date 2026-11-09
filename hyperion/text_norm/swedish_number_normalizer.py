"""Swedish cardinal integers with canonical ``ett`` forms.

References:
https://frageladan.isof.se/faqs/21216
https://frageladan.isof.se/faqs/27138
https://products.innovativelanguage.com/books/findaway_PDFs/Swedish/swedish_2_1_audiobook.pdf
https://soedi.se/filer/pdf/Swedish__A_Comprehensive_Grammar.pdf
https://en.wikipedia.org/wiki/Swedish_grammar#Numerals
https://www.uu.se/institution/fysik-och-astronomi/samverkan/fraga-en-forskare/arkiv/2018-05-18-hur-stort-ar-ett-svart-hal-i-genomsnitt
https://proffs.tarkett.se/sv_SE/node/hur-laser-jag-en-epd-12972
https://frageladan.isof.se/faqs/24030
https://www.svenska.se/SAG.pdf
https://www.isof.se/download/18.17dda5f1791cdbd2873a99/1620030264840/Mynd-skrivreg2014-1.pdf
https://frageladan.isof.se/faqs/21726
https://frageladan.isof.se/faqs/21402
https://www.uu.se/institution/fysik-och-astronomi/samverkan/fraga-en-forskare/arkiv/2018-05-18-hur-stort-ar-ett-svart-hal-i-genomsnitt
https://proffs.tarkett.se/sv_SE/node/hur-laser-jag-en-epd-12972

Parses cardinal integers up to 999,999,999,999, signed values, comma
decimals, percentages, explicit EUR and SEK-code amounts with up to two
fractional digits, and scientific notation. ``kr`` amounts are accepted as SEK
only with an explicit Swedish locale. Decimals with nonzero fractional groups
use cardinal readings; groups containing zero are read digitwise to preserve
precision.
Independent grammar examples validate cardinal forms through 26,587,000,000.
Scientific percentages append ``procent`` to the existing deterministic
scientific-notation reading without evaluating the exponent.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class SwedishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Swedish numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _units = ("noll", "ett", "två", "tre", "fyra", "fem", "sex", "sju", "åtta", "nio")
    _teens = (
        "tio",
        "elva",
        "tolv",
        "tretton",
        "fjorton",
        "femton",
        "sexton",
        "sjutton",
        "arton",
        "nitton",
    )
    _tens = {
        2: "tjugo",
        3: "trettio",
        4: "fyrtio",
        5: "femtio",
        6: "sextio",
        7: "sjuttio",
        8: "åttio",
        9: "nittio",
    }
    _NUMERIC_ORDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<value>\p{Nd}{1,2}):"
        r"(?P<suffix>[ae])(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _NUMERIC_ORDINAL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:(?:SEK|EUR|€|kr\.?|krona|kronor)\s+)?"
        r"\p{Nd}{1,3}:[\p{L}]"
        r"(?:\s*(?:SEK|EUR|€|kr\.?|krona|kronor))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_WORDS = {
        1: "första",
        2: "andra",
        3: "tredje",
        4: "fjärde",
        5: "femte",
        6: "sjätte",
        7: "sjunde",
        8: "åttonde",
        9: "nionde",
        10: "tionde",
        11: "elfte",
        12: "tolfte",
        13: "trettonde",
        14: "fjortonde",
        15: "femtonde",
        16: "sextonde",
        17: "sjuttonde",
        18: "artonde",
        19: "nittonde",
        20: "tjugonde",
        21: "tjugoförsta",
        22: "tjugoandra",
        23: "tjugotredje",
        24: "tjugofjärde",
        25: "tjugofemte",
        26: "tjugosjätte",
        27: "tjugosjunde",
        28: "tjugoåttonde",
        29: "tjugonionde",
        30: "trettionde",
        31: "trettioförsta",
    }

    _SEK_AMOUNT_PATTERN = re.compile(
        r"(?<![\w\d])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>SEK)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)\s*(?P<suffix>SEK))"
        r"(?![\w\d])",
        flags=re.IGNORECASE,
    )
    _KR_AMOUNT_PATTERN = re.compile(
        r"(?<![\w\d])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>kr)\.?\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
        r"(?:[.,:]\d{1,2})?)\s*(?P<suffix>kr)\.?)"
        r"(?![\w\d])",
        flags=re.IGNORECASE,
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"\s*\+\s*\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = (
        BaseNumberNormalizer.scientific_currency_percent_candidate_pattern(
            r"(?:SEK|EUR|€|kr\.?|kronor?)"
        )
    )

    def __init__(self, currency_locale: str | None = None) -> None:
        """Initialize the Swedish number normalizer.

        Args:
            currency_locale: Optional Swedish language-country locale that
                resolves the otherwise ambiguous ``kr`` symbol as SEK.
        """
        parts = (currency_locale or "").lower().replace("_", "-").split("-")
        self._accept_kr_symbol = (
            len(parts) >= 2 and parts[0] in {"sv", "swe"} and parts[-1] in {"se", "swe"}
        )

    def __call__(self, text: str) -> str:
        """Convert supported Swedish numeric expressions in text.

        Args:
            text: Text containing Swedish numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Swedish.
        """
        text = self._replace_numeric_ordinals(text)
        currency_identifiers = r"SEK|EUR|€|krona|kronor"
        if self._accept_kr_symbol:
            currency_identifiers += r"|kr\.?"
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            currency_identifiers,
            scale_pattern=r"miljon(?:er)?|miljard(?:er)?",
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._ARITHMETIC_PATTERN.pattern}|"
                rf"{self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{self._NUMERIC_ORDINAL_CANDIDATE_PATTERN.pattern})",
                flags=(
                    self._ARITHMETIC_PATTERN.flags
                    | self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags
                    | self._NUMERIC_ORDINAL_CANDIDATE_PATTERN.flags
                ),
            ),
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scientific_percentages(text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="plus",
        )
        text = self._replace_sek_amounts(text)
        if self._accept_kr_symbol:
            text = self._replace_kr_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            negative_word="minus",
            decimal_word="komma",
            percent_words=" procent",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=True,
            positive_word="plus",
        )
        return self.restore_protected_numbers(text, protected)

    def _replace_numeric_ordinals(self, text: str) -> str:
        """Expand Swedish numeric ordinals explicitly marked with ``:a``/``:e``."""

        def replace(match: regex.Match[str]) -> str:
            raw_value = match.group("value")
            value = int(raw_value)
            if value == 0 or (len(raw_value) > 1 and raw_value.startswith("0")):
                return match.group()
            ordinal = self._ORDINAL_WORDS.get(value)
            if ordinal is None or ordinal[-1] != match.group("suffix"):
                return match.group()
            prefix = text[: match.start()]
            suffix = text[match.end() :]
            if regex.search(
                r"(?:SEK|EUR|€|kr\.?|krona|kronor)\s*$", prefix, regex.IGNORECASE
            ):
                return match.group()
            if regex.match(
                r"\s*(?:SEK|EUR|€|kr\.?|krona|kronor)\b", suffix, regex.IGNORECASE
            ):
                return match.group()
            return ordinal

        return self._NUMERIC_ORDINAL_PATTERN.sub(replace, text)

    def _is_supported_numeric_expression(self, token: str) -> bool:
        """Check explicit currency or well-formed Swedish numeric syntax."""
        scientific_percent = self._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            parts = self._scientific_components(scientific_percent.group("number"))
            return parts is not None and not (
                len(parts[1]) > 1 and parts[1].startswith("0")
            )
        scientific = self._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            return True
        if self._is_supported_currency_amount(token):
            return True
        if self._accept_kr_symbol and self._is_supported_kr_amount(token):
            return True
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=self.max_value,
            decimal_separators=(",",),
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=True,
            allow_positive_sign=True,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Swedish scientific notation using the comma decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Swedish scientific notation without evaluating the power."""
        rendered = self._render_scientific(match.group())
        return rendered if rendered is not None else match.group()

    @classmethod
    def _render_scientific(cls, token: str) -> str | None:
        """Render one validated scientific literal, or return ``None``."""
        parts = cls._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            if "0" in fraction_digits:
                fraction_words = " ".join(
                    cls._units[int(digit)] for digit in fraction_digits
                )
            else:
                fraction_words = normalizer._spell(int(fraction_digits))
            mantissa += " komma " + fraction_words
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{mantissa} gånger tio upphöjt till {exponent}"

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Append Swedish ``procent`` to scientific readings."""

        def replace(match: regex.Match[str]) -> str:
            rendered = cls._render_scientific(match.group("number"))
            return f"{rendered} procent" if rendered is not None else match.group()

        return cls._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Check whether an explicit EUR or SEK amount is supported."""
        if BaseNumberNormalizer._is_supported_euro_amount(
            token,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
        ):
            return True
        match = cls._SEK_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_sek_amount(amount) is not None

    @classmethod
    def _parse_sek_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse a Swedish krona amount without rounding."""
        # Swedish TTS references accept comma, period, or colon as a decimal
        # marker for currency. A period followed by three digits is grouping.
        normalized = amount.replace(":", ",")
        if re.search(r"\.\d{3}(?:$|[.,:])", normalized):
            normalized = normalized.replace(".", "")
        elif "." in normalized:
            normalized = normalized.replace(".", ",")
        return BaseNumberNormalizer._parse_euro_amount(
            normalized,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
        )

    @classmethod
    def _replace_sek_amounts(cls, text: str) -> str:
        """Expand amounts marked with the unambiguous ISO code ``SEK``."""

        def replace(match: re.Match[str]) -> str:
            if not cls._is_supported_currency_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_sek_amount(amount)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return cls._render_currency_amount(
                value,
                fraction,
                sign in {"-", "−"},
                "krona",
                "kronor",
                "öre",
                positive=sign == "+",
            )

        return cls._SEK_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_kr_amount(cls, token: str) -> bool:
        """Check one amount marked with the locale-qualified ``kr`` symbol."""
        match = cls._KR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_sek_amount(amount) is not None

    @classmethod
    def _replace_kr_amounts(cls, text: str) -> str:
        """Expand amounts marked with ``kr`` when Swedish locale is explicit."""

        def replace(match: re.Match[str]) -> str:
            if not cls._is_supported_kr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = cls._parse_sek_amount(amount)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return cls._render_currency_amount(
                value,
                fraction,
                sign in {"-", "−"},
                "krona",
                "kronor",
                "öre",
                positive=sign == "+",
            )

        return cls._KR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _render_euro_amount(
        cls, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render a Swedish EUR amount using uninflected euro and cent."""
        return cls._render_currency_amount(
            value, fraction, negative, "euro", "euro", "cent"
        )

    @classmethod
    def _render_currency_amount(
        cls,
        value: int,
        fraction: str | None,
        negative: bool,
        singular: str,
        plural: str,
        minor: str,
        positive: bool = False,
    ) -> str:
        """Render Swedish major and minor currency units."""
        # Swedish uses the common-gender form ``en`` before krona/euro; the
        # cardinal renderer's canonical ``ett`` remains unchanged elsewhere.
        normalizer = cls()
        minor_value = int(fraction.ljust(2, "0")) if fraction is not None else 0
        if value == 0 and minor_value:
            text = ""
        else:
            major = "en" if value == 1 else normalizer._spell(value)
            unit = singular if value == 1 else plural
            text = f"{major} {unit}"
        if fraction is not None:
            if minor_value:
                minor_words = (
                    "ett" if minor_value == 1 else normalizer._spell(minor_value)
                )
                connector = " och " if text else ""
                text += f"{connector}{minor_words} {minor}"
        if negative:
            return f"minus {text}"
        return f"plus {text}" if positive else text

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Allow supported Swedish numeric expressions through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._ARITHMETIC_PATTERN,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value < 20:
            return self._teens[value - 10]
        tens, units = divmod(value, 10)
        return self._tens[tens] + (self._units[units] if units else "")

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = "etthundra" if hundreds == 1 else self._units[hundreds] + "hundra"
        return prefix + (self._under_hundred(remainder) if remainder else "")

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "ett tusen"
                if thousands == 1
                else self._under_thousand(thousands) + " tusen"
            )
            return (
                prefix
                if not remainder
                else prefix + " " + self._under_thousand(remainder)
            )
        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = (
                "en miljon"
                if millions == 1
                else self._under_thousand(millions) + " miljoner"
            )
            if remainder:
                prefix += " " + self._spell(remainder)
            return prefix
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "en miljard"
            if billions == 1
            else self._under_thousand(billions) + " miljarder"
        )
        return prefix if not remainder else prefix + " " + self._spell(remainder)


class SwedishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Swedish cardinal compounds and separated large-number scales.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = SwedishDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["noll"])
    max_value = SwedishDigitsToWordsNumberNormalizer.max_value

    _units = {
        "noll": 0,
        "ett": 1,
        "en": 1,
        "två": 2,
        "tre": 3,
        "fyra": 4,
        "fem": 5,
        "sex": 6,
        "sju": 7,
        "åtta": 8,
        "nio": 9,
    }
    _teens = {
        "tio": 10,
        "elva": 11,
        "tolv": 12,
        "tretton": 13,
        "fjorton": 14,
        "femton": 15,
        "sexton": 16,
        "sjutton": 17,
        "arton": 18,
        "nitton": 19,
    }
    _tens = {
        "tjugo": 20,
        "trettio": 30,
        "tretti": 30,
        "fyrtio": 40,
        "fyrti": 40,
        "femtio": 50,
        "femti": 50,
        "sextio": 60,
        "sexti": 60,
        "sjuttio": 70,
        "sjutti": 70,
        "åttio": 80,
        "åtti": 80,
        "nittio": 90,
        "nitti": 90,
    }
    _scales = {
        "miljon": (1_000_000, True),
        "miljoner": (1_000_000, False),
        "miljard": (1_000_000_000, True),
        "miljarder": (1_000_000_000, False),
    }
    _number_words = (
        set(_units)
        | set(_teens)
        | set(_tens)
        | set(_scales)
        | {
            "hundra",
            "tusen",
            "biljon",
            "biljoner",
            "triljon",
            "triljoner",
        }
    )
    _unsupported_context = {
        "minus",
        "plus",
        "komma",
        "gånger",
        "halv",
        "halvt",
        "halva",
        "hälft",
        "hälften",
        "fjärdedel",
        "fjärdedelar",
        "tredjedel",
        "tredjedelar",
        "femtedel",
        "femtedelar",
        "procent",
        "procenten",
        "krona",
        "kronor",
        "öre",
        "euron",
        "euro",
        "dollar",
        "dollars",
        "pund",
        "klockan",
        "timme",
        "timmar",
        "minut",
        "minuter",
        "sekund",
        "sekunder",
        "år",
        "datum",
        "januari",
        "februari",
        "mars",
        "april",
        "maj",
        "juni",
        "juli",
        "augusti",
        "september",
        "oktober",
        "november",
        "december",
        "biljon",
        "biljoner",
        "triljon",
        "triljoner",
    }

    @classmethod
    def _parse_under_hundred(cls, text: str) -> int | None:
        """Parse Swedish units, teens, and unit-before-tens compounds."""
        if text in cls._units:
            return cls._units[text]
        if text in cls._teens:
            return cls._teens[text]
        for prefix, tens in cls._tens.items():
            if text == prefix:
                return tens
            if text.startswith(prefix):
                suffix = text[len(prefix) :]
                unit = cls._units.get(suffix)
                if unit is not None and unit > 0:
                    return tens + unit
        return None

    @classmethod
    def _parse_under_thousand(cls, text: str) -> int | None:
        """Parse compact Swedish hundreds and their lower remainder."""
        if text in {"hundra", "etthundra"}:
            return 100
        for unit_word, hundreds in cls._units.items():
            if hundreds < 2:
                continue
            prefix = f"{unit_word}hundra"
            if text == prefix:
                return hundreds * 100
            if text.startswith(prefix):
                remainder = cls._parse_under_hundred(text[len(prefix) :])
                if remainder is not None and remainder > 0:
                    return hundreds * 100 + remainder
        for prefix in ("etthundra", "hundra"):
            if text.startswith(prefix):
                remainder = cls._parse_under_hundred(text[len(prefix) :])
                if remainder is not None and remainder > 0:
                    return 100 + remainder
        return cls._parse_under_hundred(text)

    @classmethod
    def _parse_below_million(cls, text: str) -> int | None:
        """Parse fused Swedish thousand groups below one million."""
        if text == "tusen":
            return 1_000
        marker = text.find("tusen")
        if marker < 0:
            return cls._parse_under_thousand(text)
        prefix = text[:marker]
        if prefix in {"", "ett"}:
            coefficient = 1
        else:
            coefficient = cls._parse_under_thousand(prefix)
            if coefficient == 1:
                return None
        suffix = text[marker + len("tusen") :]
        remainder = cls._parse_under_thousand(suffix) if suffix else 0
        if coefficient is None or coefficient <= 0 or remainder is None:
            return None
        return coefficient * 1_000 + remainder

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a Swedish cardinal."""
        return (
            word in cls._number_words
            or cls._parse_under_hundred(word) is not None
            or cls._parse_below_million(word) is not None
        )

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Swedish fused groups and descending million/billion scales."""
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            scale_index = next(
                (i for i in range(index, len(words)) if words[i] in cls._scales),
                None,
            )
            if scale_index is None:
                parsed_end = None
                remainder = None
                for end in range(len(words), index, -1):
                    candidate = cls._parse_below_million("".join(words[index:end]))
                    if candidate is not None:
                        parsed_end, remainder = end, candidate
                        break
                if parsed_end is None or remainder is None:
                    break
                if saw_scale and (remainder == 0 or remainder >= previous_scale):
                    return None
                total += remainder
                index = parsed_end
                break

            if scale_index == index:
                return None
            coefficient_text = "".join(words[index:scale_index])
            coefficient = cls._parse_below_million(coefficient_text)
            if coefficient is None or coefficient <= 0:
                return None
            scale_word = words[scale_index]
            scale, singular = cls._scales[scale_word]
            if (
                scale >= previous_scale
                or (coefficient == 1) != singular
                or (coefficient == 1 and coefficient_text != "en")
                or coefficient >= 1_000_000
            ):
                return None
            total += coefficient * scale
            previous_scale = scale
            saw_scale = True
            index = scale_index + 1

        if index == start or total > cls.max_value:
            return None
        return total, index

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Keep ambiguous one forms and unsupported numeric constructions."""
        prefix = text[: matches[start].start()]
        suffix = text[matches[end - 1].end() :]
        if re.search(r"[$€£¥₹]\s*$", prefix) or re.match(r"\s*%", suffix):
            return False
        span_words = [
            cls._normalize_word(match.group()) for match in matches[start:end]
        ]
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if span_words in (["en"], ["ett"]):
            neighbors = []
            if previous is not None:
                neighbors.append(previous)
            if following is not None:
                neighbors.append(following)
            if not any(cls._is_number_word(word) for word in neighbors):
                return False
        context = []
        if previous is not None:
            context.append(previous)
        if following is not None:
            context.append(following)
        if (
            end + 1 < len(matches)
            and following == "och"
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and cls._normalize_word(matches[end + 1].group())
            in {"halv", "halvt", "halva", "hälft", "hälften"}
        ):
            return False
        if (
            end + 2 < len(matches)
            and following == "och"
            and cls._tokens_share_sentence(text, matches, end - 1, end + 2)
            and cls._normalize_word(matches[end + 1].group()) in {"en", "ett"}
            and cls._normalize_word(matches[end + 2].group())
            in {"halv", "halvt", "halva", "hälft", "hälften"}
        ):
            return False
        return not any(word in cls._unsupported_context for word in context)
