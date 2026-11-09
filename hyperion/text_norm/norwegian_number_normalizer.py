"""Norwegian numeric expressions in Bokmål or Nynorsk.

References:
https://ordbokene.no/bm%2Cnn/tjueen%7Ctjueein
https://ihs.ordnett.no/sprakverktoy/minigrammatikker/norsk-minigrammatikk-nynorsk-tradisjonell-norm/
https://www.omniglot.com/language/numbers/norwegian.htm
https://www.riksmalsforbundet.no/grammatikk/kapittel-7-tallord/
https://snl.no/potens_-_matematikk
https://ordbokene.no/nob/nn/gonge%7Cgong
https://sprakradet.no/spraksporsmal-og-svar/kronebelop-rekkefolje-komma-og-strek/
https://sprakradet.no/godt-og-korrekt-sprak/rettskriving-og-grammatikk/forkortelser/

Supports cardinal integers through 999,999,999,999, comma decimals, signed
values, percentages, scientific notation, explicitly identified NOK amounts,
and ``kr`` amounts when an explicit Norwegian locale is configured. Marked NOK
amounts support up to two fractional digits and exact decimal coefficients for
million/milliard scales when they resolve to a whole krone.
The output standard is configurable as Bokmål or Nynorsk. Other currencies and
ambiguous numeric forms are preserved.
"""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_NORWEGIAN_UNITS = {
    "bokmal": ("null", "én", "to", "tre", "fire", "fem", "seks", "sju", "åtte", "ni"),
    "nynorsk": ("null", "éin", "to", "tre", "fire", "fem", "seks", "sju", "åtte", "ni"),
}
_NORWEGIAN_TEENS = (
    "ti",
    "elleve",
    "tolv",
    "tretten",
    "fjorten",
    "femten",
    "seksten",
    "sytten",
    "atten",
    "nitten",
)
_NORWEGIAN_TENS = {
    2: "tjue",
    3: "tretti",
    4: "førti",
    5: "femti",
    6: "seksti",
    7: "sytti",
    8: "åtti",
    9: "nitti",
}
_NORWEGIAN_SCALE_VALUES = {
    "tusen": 1_000,
    "million": 1_000_000,
    "millioner": 1_000_000,
    "millionar": 1_000_000,
    "milliard": 1_000_000_000,
    "milliarder": 1_000_000_000,
    "milliardar": 1_000_000_000,
}
_NORWEGIAN_SCALE_VALUES.update({"hundre": 100})
_NORWEGIAN_MAJOR_SCALE_VALUES = {
    word: value for word, value in _NORWEGIAN_SCALE_VALUES.items() if word != "hundre"
}
_NORWEGIAN_OLD_TENS = {
    "tjue": 20,
    "tyve": 20,
    "tretti": 30,
    "tredve": 30,
    **{word: value * 10 for value, word in _NORWEGIAN_TENS.items()},
}
_NORWEGIAN_UNIT_SPELLINGS = {
    1: ("en", "én", "ein", "éin"),
    2: ("to",),
    3: ("tre",),
    4: ("fire",),
    5: ("fem",),
    6: ("seks",),
    7: ("sju", "syv"),
    8: ("åtte",),
    9: ("ni",),
}
_NORWEGIAN_COMPOUND_VALUES = {
    tens_word + unit_word: tens * 10 + unit
    for tens, tens_word in _NORWEGIAN_TENS.items()
    for unit, unit_words in _NORWEGIAN_UNIT_SPELLINGS.items()
    for unit_word in (
        ("en", "ein") if unit == 1 else ("sju", "syv") if unit == 7 else unit_words
    )
}
_NORWEGIAN_COMPOUND_VALUES.update(
    {
        unit_word + "og" + tens_word: unit + tens
        for tens_word, tens in _NORWEGIAN_OLD_TENS.items()
        for unit, unit_words in _NORWEGIAN_UNIT_SPELLINGS.items()
        for unit_word in unit_words
    }
)
_NORWEGIAN_CONTEXT_WORDS = {
    "minus",
    "pluss",
    "komma",
    "prosent",
    "halv",
    "halvparten",
    "fjerdedel",
    "tredjedel",
    "krone",
    "kroner",
    "øre",
    "euro",
    "dollar",
    "pund",
    "dato",
    "dag",
    "januar",
    "februar",
    "mars",
    "april",
    "mai",
    "juni",
    "juli",
    "august",
    "september",
    "oktober",
    "november",
    "desember",
    "klokka",
    "klokken",
    "time",
    "timer",
    "minutt",
    "minutter",
    "sekund",
    "sekunder",
}


class NorwegianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Norwegian numbers using Bokmål or Nynorsk orthography.

    Attributes:
        dialect: Selected written standard (``bokmal`` or ``nynorsk``).
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _units = _NORWEGIAN_UNITS
    _teens = _NORWEGIAN_TEENS
    _tens = _NORWEGIAN_TENS
    _NOK_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>NOK|kr)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\d{1,2})?)\s*(?P<suffix>NOK|kr))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _NOK_SCALED_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>NOK|kr)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\p{Nd}{1,6})?)\s+"
        r"(?P<prefix_scale>million(?:er|ar)?|milliard(?:er|ar)?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
        r"(?:,\p{Nd}{1,6})?)\s+"
        r"(?P<suffix_scale>million(?:er|ar)?|milliard(?:er|ar)?)\s*"
        r"(?P<suffix>NOK|kr))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _NOK_SCALED_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?(?:NOK|kr)\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?\s+"
        r"(?:million(?:er|ar)?|milliard(?:er|ar)?|billion(?:s|er|ar)?)|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?\s+"
        r"(?:million(?:er|ar)?|milliard(?:er|ar)?|billion(?:s|er|ar)?)"
        r"\s*(?:NOK|kr))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _AMBIGUOUS_KR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"kr\s*[+\-−]?\s*\d+(?:[,.]\d+)?|"
        r"[+\-−]?\s*\d+(?:[,.]\d+)?\s*kr)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    # Norwegian orthography separates binary operators with spaces, while a
    # unary sign is attached to its number. Shield additions before conversion.
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"\s*\+\s*\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _UNSUPPORTED_EXPRESSION_PATTERN = regex.compile(
        rf"(?:{_NOK_SCALED_CANDIDATE_PATTERN.pattern}|"
        rf"{_AMBIGUOUS_KR_AMOUNT_PATTERN.pattern}|{_ARITHMETIC_PATTERN.pattern})",
        flags=_AMBIGUOUS_KR_AMOUNT_PATTERN.flags | _ARITHMETIC_PATTERN.flags,
    )

    def __init__(
        self, dialect: str | None = None, currency_locale: str | None = None
    ) -> None:
        """Initialize a Norwegian number normalizer.

        Args:
            dialect: ``bokmal``/``nob`` or ``nynorsk``/``nno``. Defaults to
                Bokmål; locale forms such as ``no-NO`` also select Bokmål.
            currency_locale: Optional Norwegian locale that resolves the
                otherwise ambiguous ``kr`` symbol as NOK.
        """
        value = (dialect or "bokmal").lower().replace("_", "-")
        if value in {
            "bokmal",
            "bokmål",
            "nob",
            "no",
            "no-no",
            "no-nor",
            "nb",
            "nb-no",
            "nob-nor",
            "nor-nor",
        }:
            self.dialect = "bokmal"
        elif value in {"nynorsk", "nno", "nn", "nn-no", "nno-nor"}:
            self.dialect = "nynorsk"
        else:
            raise ValueError(f"Unsupported Norwegian dialect: {dialect}")
        currency_locale = currency_locale or (
            dialect if dialect and "-" in dialect else None
        )
        locale_parts = (currency_locale or "").lower().replace("_", "-").split("-")
        self._accept_kr_symbol = (
            len(locale_parts) >= 2
            and locale_parts[0] in {"no", "nb", "nn", "nor", "nob", "nno"}
            and locale_parts[-1] in {"no", "nor"}
        )

    def __call__(self, text: str) -> str:
        """Convert supported Norwegian numeric expressions in text.

        Args:
            text: Text containing Norwegian numeric expressions.

        Returns:
            Text with supported expressions spelled in the selected standard.
        """
        currency_identifiers = r"NOK|EUR"
        if self._accept_kr_symbol:
            currency_identifiers += r"|kr"
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            currency_identifiers,
            scale_pattern=r"million(?:er|ar)?|milliard(?:er|ar)?",
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._UNSUPPORTED_EXPRESSION_PATTERN,
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_scaled_nok_amounts(text)
        text = self._replace_nok_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="komma",
            negative_word="minus",
            percent_words=" prosent",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=True,
            ambiguous_single_grouping_separator=True,
            positive_word="pluss",
        )
        return self.restore_protected_numbers(text, protected)

    def _is_supported_nok_amount(self, token: str) -> bool:
        """Check one explicitly marked Norwegian krone amount."""
        match = self._NOK_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        currency = match.group("prefix") or match.group("suffix")
        if currency.lower() == "kr" and not self._accept_kr_symbol:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return (
            BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            is not None
        )

    def _is_supported_numeric_expression(self, token: str) -> bool:
        """Check whether a complete Norwegian numeric expression is supported."""
        if self._is_supported_scaled_nok_amount(token):
            return True
        scientific = self._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return False
            return True
        return self._is_supported_nok_amount(token) or (
            BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=self.max_value,
                decimal_separators=(",",),
                grouping_separators=(" ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=True,
                ambiguous_single_grouping_separator=True,
                allow_positive_sign=True,
            )
        )

    def _is_supported_scaled_nok_amount(self, token: str) -> bool:
        """Validate exact integer-scaled NOK amounts within the cardinal bound."""
        match = self._NOK_SCALED_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        currency = match.group("prefix") or match.group("suffix")
        if currency.lower() == "kr" and not self._accept_kr_symbol:
            return False
        raw = match.group("prefix_amount") or match.group("suffix_amount")
        scale = match.group("prefix_scale") or match.group("suffix_scale")
        integer, comma, fraction = raw.partition(",")
        integer = integer.replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
        if len(integer) > 1 and integer.startswith("0"):
            return False
        try:
            coefficient_digits = "".join(
                str(unicodedata.decimal(char)) for char in integer + fraction
            )
            coefficient = int(coefficient_digits)
        except ValueError:
            return False
        multiplier = (
            1_000_000 if scale.casefold().startswith("million") else 1_000_000_000
        )
        denominator = 10 ** len(fraction) if comma else 1
        return coefficient * multiplier % denominator == 0 and (
            coefficient * multiplier // denominator <= self.max_value
        )

    def _replace_scaled_nok_amounts(self, text: str) -> str:
        """Render explicit NOK amounts with million or milliard scale words."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scaled_nok_amount(token):
                return token
            raw = match.group("prefix_amount") or match.group("suffix_amount")
            scale = match.group("prefix_scale") or match.group("suffix_scale")
            integer, comma, fraction = raw.partition(",")
            integer = (
                integer.replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
            )
            coefficient_digits = "".join(
                str(unicodedata.decimal(char)) for char in integer + fraction
            )
            coefficient = int(coefficient_digits)
            multiplier = (
                1_000_000 if scale.casefold().startswith("million") else 1_000_000_000
            )
            denominator = 10 ** len(fraction) if comma else 1
            amount = coefficient * multiplier // denominator
            currency_unit = "krone" if amount == 1 else "kroner"
            words = f"{self._spell(amount)} {currency_unit}"
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                return f"minus {words}"
            if sign == "+":
                return f"pluss {words}"
            return words

        return self._NOK_SCALED_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Norwegian scientific notation using the comma decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation in the configured Norwegian standard."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " komma " + " ".join(
                self._unit(int(digit)) for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "pluss " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "pluss " + exponent
        times_word = "ganger" if self.dialect == "bokmal" else "gonger"
        raised_word = "opphøyd" if self.dialect == "bokmal" else "opphøgd"
        return f"{mantissa} {times_word} ti {raised_word} i {exponent}"

    def _replace_nok_amounts(self, text: str) -> str:
        """Expand explicit NOK amounts using the configured written standard."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_nok_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=self.max_value,
                decimal_separator=",",
                grouping_separators=(" ", "\u00a0", "\u202f"),
            )
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return self._render_nok_amount(
                value, fraction, sign in {"-", "−"}, sign == "+"
            )

        return self._NOK_AMOUNT_PATTERN.sub(replace, text)

    def _render_nok_amount(
        self, value: int, fraction: str | None, negative: bool, positive: bool
    ) -> str:
        """Render krone and øre units in Bokmål or Nynorsk."""
        one_krone = "en" if self.dialect == "bokmal" else "ei"
        one_ore = "ett" if self.dialect == "bokmal" else "eitt"
        ore_value = int(fraction.ljust(2, "0")) if fraction is not None else 0
        if value == 0 and ore_value:
            words = ""
        else:
            major = one_krone if value == 1 else self._spell(value)
            currency = "krone" if value == 1 else "kroner"
            words = f"{major} {currency}"
        if ore_value:
            ore = one_ore if ore_value == 1 else self._spell(ore_value)
            words = f"{words} og {ore} øre" if words else f"{ore} øre"
        if negative:
            return f"minus {words}"
        return f"pluss {words}" if positive else words

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Protect unsupported numeric syntax in the Norwegian text pipeline."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._UNSUPPORTED_EXPRESSION_PATTERN,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _unit(self, value: int) -> str:
        return self._units[self.dialect][value]

    def _under_thousand(self, value: int) -> str:
        parts: list[str] = []
        hundreds, remainder = divmod(value, 100)
        if hundreds:
            one_hundred = "ett" if self.dialect == "bokmal" else "eitt"
            parts.append(
                f"{one_hundred} hundre"
                if hundreds == 1
                else f"{self._unit(hundreds)} hundre"
            )
        if remainder:
            if hundreds and remainder < 100:
                parts.append("og")
            if remainder < 10:
                parts.append(self._unit(remainder))
            elif remainder < 20:
                parts.append(self._teens[remainder - 10])
            else:
                tens, units = divmod(remainder, 10)
                word = self._tens[tens]
                if units:
                    if units == 1:
                        word += "en" if self.dialect == "bokmal" else "ein"
                    else:
                        word += self._unit(units)
                parts.append(word)
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._unit(0)
        if value < 1000:
            return self._under_thousand(value)

        thousand_group, remainder = divmod(value, 1000)
        if value < 1_000_000:
            if thousand_group == 1:
                one = "ett" if self.dialect == "bokmal" else "eitt"
                prefix = f"{one} tusen"
            else:
                prefix = self._spell(thousand_group) + " tusen"
            if not remainder:
                return prefix
            joiner = " og " if remainder < 100 else " "
            return prefix + joiner + self._spell(remainder)

        if value >= 1_000_000_000:
            group, remainder = divmod(value, 1_000_000_000)
            group_words = self._spell(group)
            if group == 1:
                group_words = "en" if self.dialect == "bokmal" else "ein"
            prefix = group_words + " milliard"
            if group != 1:
                prefix += "er"
            return prefix if not remainder else prefix + " " + self._spell(remainder)

        million_group, remainder = divmod(value, 1_000_000)
        group_words = self._spell(million_group)
        if million_group == 1:
            group_words = "en" if self.dialect == "bokmal" else "ein"
        prefix = group_words + " million"
        if million_group != 1:
            prefix += "er" if self.dialect == "bokmal" else "ar"
        if not remainder:
            return prefix
        return prefix + " " + self._spell(remainder)


class NorwegianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Bokmål and Nynorsk cardinal expressions into digits.

    Attributes:
        dialect: Configured reverse-rendering standard.
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest cardinal integer accepted by this parser.
    """

    digits_to_words_normalizer_class = NorwegianDigitsToWordsNumberNormalizer
    max_value = NorwegianDigitsToWordsNumberNormalizer.max_value
    _SMALL_VALUES = {
        "null": 0,
        "én": 1,
        "éin": 1,
        "to": 2,
        "tre": 3,
        "fire": 4,
        "fem": 5,
        "seks": 6,
        "sju": 7,
        "syv": 7,
        "åtte": 8,
        "ni": 9,
        **{word: 10 + value for value, word in enumerate(_NORWEGIAN_TEENS)},
        **{word: value * 10 for value, word in _NORWEGIAN_TENS.items()},
        "tyve": 20,
        "tredve": 30,
    }
    _COMPOUND_VALUES = _NORWEGIAN_COMPOUND_VALUES
    _SCALE_WORDS = set(_NORWEGIAN_SCALE_VALUES) | {"hundre"}
    _NUMBER_WORDS = (
        set(_SMALL_VALUES)
        | set(_COMPOUND_VALUES)
        | _SCALE_WORDS
        | {"og", "ett", "eitt", "en", "ein"}
    )

    def __init__(self, dialect: str | None = None) -> None:
        """Initialize the parser with a Bokmål/Nynorsk output setting.

        Args:
            dialect: ``bokmal``/``nob`` or ``nynorsk``/``nno``. Either
                standard's documented input forms are accepted.
        """
        self.dialect = NorwegianDigitsToWordsNumberNormalizer(dialect).dialect

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]

        if word in {"en", "ein"} and start + 2 < len(words):
            tens = cls._SMALL_VALUES.get(words[start + 2])
            if words[start + 1] == "og" and tens is not None and tens >= 20:
                return tens + 1, start + 3
        if start + 2 < len(words):
            unit = cls._SMALL_VALUES.get(word)
            tens = cls._SMALL_VALUES.get(words[start + 2])
            if (
                unit is not None
                and 1 <= unit <= 9
                and words[start + 1] == "og"
                and tens is not None
                and tens >= 20
            ):
                return unit + tens, start + 3

        value = cls._SMALL_VALUES.get(word)
        if value is not None:
            return value, start + 1
        value = cls._COMPOUND_VALUES.get(word)
        if value is not None:
            return value, start + 1
        return None

    @classmethod
    def _parse_group_under_ten_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        has_hundred = False
        if (
            word in {"ett", "eitt", "en", "ein"}
            and start + 1 < len(words)
            and words[start + 1] in _NORWEGIAN_SCALE_VALUES
        ):
            if words[start + 1] == "hundre":
                value, end, has_hundred = 100, start + 2, True
            else:
                return 1, start + 1
        elif word == "hundre":
            value, end = 100, start + 1
            has_hundred = True
        else:
            parsed = cls._parse_under_hundred(words, start)
            if parsed is None:
                return None
            value, end = parsed
            if end < len(words) and words[end] == "hundre":
                if not 1 <= value <= 99:
                    return None
                value *= 100
                end += 1
                has_hundred = True

        if has_hundred and end < len(words) and words[end] == "og":
            remainder = cls._parse_under_hundred(words, end + 1)
            if remainder is not None and 0 < remainder[0] < 100:
                return value + remainder[0], remainder[1]
        return value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        total = 0
        previous_scale = float("inf")
        position = start
        saw_scale = False

        while position < len(words):
            if words[position] == "og":
                if not saw_scale:
                    return None
                remainder = cls._parse_group_under_ten_thousand(words, position + 1)
                if remainder is None or remainder[0] <= 0 or remainder[0] >= 100:
                    return None
                return total + remainder[0], remainder[1]

            if words[position] == "tusen":
                value, end, scale = 1, position + 1, 1_000
            else:
                group = cls._parse_group_under_ten_thousand(words, position)
                if group is None:
                    return None
                value, end = group
                if saw_scale and value == 0:
                    return None
                if end >= len(words) or words[end] not in _NORWEGIAN_MAJOR_SCALE_VALUES:
                    if saw_scale:
                        return total + value, end
                    return value, end
                scale = _NORWEGIAN_MAJOR_SCALE_VALUES[words[end]]
                end += 1

            if value <= 0 or scale >= previous_scale:
                return None
            total += value * scale
            previous_scale = scale
            position = end
            saw_scale = True

        return (total, position) if saw_scale else None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        words = [cls._normalize_word(match.group()) for match in matches]
        previous = cls._previous_word_in_sentence(text, matches, start) or ""
        following = cls._following_word_in_sentence(text, matches, end) or ""
        # ``N på/over/før N`` are clock readings (for example, ``ti på to``
        # and ``fem over to``). Treat those prepositions as context only when
        # a second number makes the time reading clear. In ordinary phrases,
        # such as ``to seiere på rad`` or ``tre før pause``, normalize the
        # cardinal normally.
        clock_prepositions = {"på", "over", "før"}
        if end + 1 < len(words) and words[end] in clock_prepositions:
            hour_start = end + 1
            if words[hour_start] == "halv":
                hour_start += 1
            if (
                hour_start < len(words)
                and cls._parse_under_hundred(words, hour_start) is not None
            ):
                return False
        if (
            start >= 2
            and words[start - 1] in clock_prepositions
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            preceding_number = cls._parse_under_hundred(words, start - 2)
            if preceding_number is not None and preceding_number[1] == start - 1:
                return False
        if (
            previous in _NORWEGIAN_CONTEXT_WORDS
            or following in _NORWEGIAN_CONTEXT_WORDS
        ):
            return False
        if (
            matches[start].group().lower() == "tusen"
            and end == start + 1
            and following == "takk"
        ):
            return False
        span_start = matches[start].start()
        span_end = matches[end - 1].end()
        if span_start and (
            text[span_start - 1].isdigit()
            or text[span_start - 1] in {"+", "-", "−", "–"}
        ):
            return False
        if span_end < len(text) and text[span_end].isdigit():
            return False
        if span_end < len(text) and text[span_end] in {"+", "-", "−", "–"}:
            return False
        return True
