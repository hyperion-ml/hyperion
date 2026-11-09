"""Basque cardinal integers following standard vigesimal composition.

References:
https://www.omniglot.com/language/numbers/basque.htm
https://www.etxepare.eus/media/uploads/euskera/relacionados/irudi_bidezko_hiztegia1.pdf
https://www.euskadi.eus/web01-s2oga/es/contenidos/informacion/agiri_ereduak_24_zoragiria/es_zora/agiri_ereduak_b4_zoragaria7.html
https://www.ehu.eus/documents/2430735/0/A-brief-grammar-of-euskara.pdf
https://www.ivap.euskadi.eus/contenidos/informacion/bibl_digital/eu_documen/adjuntos/LIBURUAehuei10.pdf
https://www.euskadi.eus/contenidos/informacion/itzulpen_irizpideak/eu_def/adjuntos/itzulpen-eta-berrikusketa-irizpideak_azken-bertsioa.pdf
https://www.euskadi.eus/contenidos/informacion/dia6_sigma/eu_sigma/adjuntos/sigma_22/5_Oinarrizko_Eragiketa.pdf
https://www.euskadi.eus/contenidos/informacion/eima_estilo_liburu/eu_def/adjuntos/Zientzia_22_06.pdf
https://www.euskaltzaindia.eus/dok/arauak/Araua_0203.pdf

Supports cardinal integers through 999,999,999,999, comma decimals, signed values,
percentages, explicitly identified EUR amounts with up to two fractional
digits, and normalized scientific notation with a mantissa from 1 through 9.
Fractions are read digitwise. Negative values use the sourced ``minus`` prefix;
percent uses Basque's prefix construction ``ehuneko``. Scientific notation is
read as ``<mantissa> bider hamar ber <signed exponent>``.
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

_BASQUE_PERCENT_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−%])(?P<sign>[\-−]?)"
    r"(?:%[ \u00a0\u202f]*(?P<prefix_number>"
    r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)(?:,\d+)?)|"
    r"(?P<suffix_number>(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
    r"(?:,\d+)?)\s*%)(?![\p{L}\p{M}\p{N}\p{Pc}%]|[.,]\d)"
)
_BASQUE_PERCENT_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)"
    r"(?:%[ \u00a0\u202f]*[+\-−]?[\p{Nd}][\p{Nd}.,:/ \u00a0\u202f]*|"
    r"[\p{Nd}][\p{Nd}.,:/ \u00a0\u202f]*\s*%)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
)
_BASQUE_ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"\p{Nd}[\p{Nd}.,]*[ \u00a0\u202f]+"
    r"[+\-−*/×÷][ \u00a0\u202f]+\p{Nd}[\p{Nd}.,]*"
    r"(?:[ \u00a0\u202f]*[=<>≤≥][ \u00a0\u202f]*\p{Nd}[\p{Nd}.,]*)*"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)
_BASQUE_SCIENTIFIC_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    r"(?P<mantissa_sign>[+\-−]?)(?P<mantissa>[1-9](?:,\p{Nd}+)?)"
    r"(?:[eE]|\s*[xX×·*]\s*10(?:\^|\*\*))"
    r"(?P<exponent_sign>[+\-−]?)(?P<exponent>\p{Nd}+)"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪\p{Sc}]|[.,:/+\-−]\p{Nd})"
)
_BASQUE_SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
    r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
    r"(?:[eE]|\s*[xX×·*]\s*10(?:\^|\*\*))"
    r"[+\-−]?(?:\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*)?"
    r"(?:%|‰|٪|\p{Sc})?"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
)
_BASQUE_SCIENTIFIC_NUMBER = (
    r"[+\-−]?[1-9](?:,\p{Nd}+)?"
    r"(?:[eE]|\s*[xX×·*]\s*10(?:\^|\*\*))"
    r"[+\-−]?\p{Nd}+"
)
_BASQUE_SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
_BASQUE_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:(?:(?i:[A-Z]{3})|\p{Sc})\s*"
    rf"{_BASQUE_SCIENTIFIC_NUMBER}\s*[%％]|"
    rf"{_BASQUE_SCIENTIFIC_NUMBER}\s*[%％]\s*(?:(?i:[A-Z]{{3}})|\p{{Sc}}))"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
)


class BasqueDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Basque cardinal, decimal, percent, EUR, and scientific tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _units = (
        "zero",
        "bat",
        "bi",
        "hiru",
        "lau",
        "bost",
        "sei",
        "zazpi",
        "zortzi",
        "bederatzi",
        "hamar",
        "hamaika",
        "hamabi",
        "hamahiru",
        "hamalau",
        "hamabost",
        "hamasei",
        "hamazazpi",
        "hemezortzi",
        "hemeretzi",
    )
    _twenties = ("", "hogei", "berrogei", "hirurogei", "laurogei")
    _hundreds = (
        "",
        "ehun",
        "berrehun",
        "hirurehun",
        "laurehun",
        "bostehun",
        "seiehun",
        "zazpiehun",
        "zortziehun",
        "bederatziehun",
    )

    def __call__(self, text: str) -> str:
        """Convert supported cardinal, decimal, percent, and EUR expressions.

        Args:
            text: Text containing supported Basque numeric expressions.

        Returns:
            Text with supported numeric expressions spelled in Basque.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{_BASQUE_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{_BASQUE_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{_BASQUE_ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
                rf"{_BASQUE_SCIENTIFIC_CANDIDATE_PATTERN.pattern})"
            ),
        )
        text = self._replace_scientific_percentages(text)
        text = _BASQUE_SCIENTIFIC_PATTERN.sub(self._replace_scientific, text)
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        )
        text = _BASQUE_PERCENT_PATTERN.sub(self._replace_percent, text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="koma",
            negative_word="minus",
            percent_words="",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate explicit EUR amounts and locale-configured decimals/percents."""
        scientific_percent = _BASQUE_SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent:
            scientific = _BASQUE_SCIENTIFIC_PATTERN.fullmatch(
                scientific_percent.group("number")
            )
            return scientific is not None and cls._is_supported_scientific_parts(
                scientific
            )
        if _BASQUE_SCIENTIFIC_PATTERN.fullmatch(token):
            match = _BASQUE_SCIENTIFIC_PATTERN.fullmatch(token)
            return cls._is_supported_scientific_parts(match)
        if BaseNumberNormalizer._is_supported_euro_amount(
            token,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
        ):
            return True
        percent_match = _BASQUE_PERCENT_PATTERN.fullmatch(token)
        if percent_match:
            number = percent_match.group("prefix_number") or percent_match.group(
                "suffix_number"
            )
            return cls._is_supported_basque_decimal(number)
        return cls._is_supported_basque_decimal(token)

    @classmethod
    def _is_supported_scientific_parts(cls, match: regex.Match[str]) -> bool:
        """Check normalized mantissa and bounded exponent syntax."""
        mantissa = match.group("mantissa")
        integer, separator, fraction = mantissa.partition(",")
        if separator and (not fraction or len(fraction) > 18):
            return False
        if int(integer) > 9:
            return False
        if len(match.group("exponent")) > 9:
            return False
        try:
            return int(match.group("exponent")) <= cls.max_value
        except ValueError:
            return False

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        if not self._is_supported_scientific_parts(match):
            return match.group()
        mantissa = match.group("mantissa")
        integer, separator, fraction = mantissa.partition(",")
        mantissa_words = self._spell(int(integer))
        if separator:
            digits = " ".join(
                self._units[unicodedata.decimal(digit)] for digit in fraction
            )
            mantissa_words += " koma " + digits
        mantissa_sign = match.group("mantissa_sign")
        exponent_sign = match.group("exponent_sign")
        exponent_value = int(match.group("exponent"))
        exponent_words = self._spell(exponent_value)
        if mantissa_sign in {"-", "−"}:
            mantissa_words = "minus " + mantissa_words
        elif mantissa_sign == "+":
            mantissa_words = "plus " + mantissa_words
        if exponent_sign in {"-", "−"}:
            exponent_words = "minus " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "plus " + exponent_words
        return f"{mantissa_words} bider hamar ber {exponent_words}"

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render scientific percentages using the sourced Basque prefix."""

        def replace(match: regex.Match[str]) -> str:
            scientific = _BASQUE_SCIENTIFIC_PATTERN.fullmatch(match.group("number"))
            if scientific is None or not self._is_supported_scientific_parts(
                scientific
            ):
                return match.group()
            words = self._replace_scientific(scientific)
            sign = ""
            if scientific.group("mantissa_sign") in {"-", "−"}:
                sign = "minus "
                words = words.removeprefix(sign)
            elif scientific.group("mantissa_sign") == "+":
                sign = "plus "
                words = words.removeprefix(sign)
            return f"{sign}ehuneko {words}"

        return _BASQUE_SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_basque_decimal(cls, token: str) -> bool:
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )

    def _replace_percent(self, match: regex.Match[str]) -> str:
        number = match.group("prefix_number") or match.group("suffix_number")
        if not self._is_supported_basque_decimal(number):
            return match.group()
        rendered = BaseNumberNormalizer._replace_decimal_percent_expressions(
            number,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="koma",
            negative_word="",
            percent_words="",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        sign = "minus " if match.group("sign") else ""
        return f"{sign}ehuneko {rendered}"

    def _render_euro_amount(
        self, value: int, fraction: str | None, negative: bool
    ) -> str:
        """Render an explicitly identified EUR amount using Basque currency forms."""
        if value == 1:
            words = "euro bat"
        else:
            words = f"{self._spell(value)} euro"

        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = (
                    "zentimo bat" if cents == 1 else f"{self._spell(cents)} zentimo"
                )
                words = f"{words} eta {cents_words}" if value else cents_words
        return f"minus {words}" if negative else words

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Allow validated Basque decimals, percents, and EUR through cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=BasqueDigitsToWordsNumberNormalizer._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{_BASQUE_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{_BASQUE_PERCENT_CANDIDATE_PATTERN.pattern}|"
                rf"{_BASQUE_ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
                rf"{_BASQUE_SCIENTIFIC_CANDIDATE_PATTERN.pattern})"
            ),
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 20:
            return self._units[value]
        twenties, remainder = divmod(value, 20)
        prefix = self._twenties[twenties]
        if not remainder:
            return prefix
        return prefix + "ta " + self._units[remainder]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not hundreds:
            return self._under_hundred(remainder)
        prefix = self._hundreds[hundreds]
        if not remainder:
            return prefix
        return prefix + " eta " + self._under_hundred(remainder)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._units[0]
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "mila" if thousands == 1 else self._under_thousand(thousands) + " mila"
            )
            if not remainder:
                return prefix
            remainder_words = self._under_thousand(remainder)
            joiner = " " if " eta " in remainder_words else " eta "
            return prefix + joiner + remainder_words

        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = (
                "milioi bat"
                if millions == 1
                else self._under_thousand(millions) + " milioi"
            )
        else:
            milliards, remainder = divmod(value, 1_000_000_000)
            prefix = (
                "mila milioi"
                if milliards == 1
                else self._under_thousand(milliards) + " mila milioi"
            )
        if not remainder:
            return prefix
        remainder_words = self._spell(remainder)
        joiner = " " if " eta " in remainder_words else " eta "
        return prefix + joiner + remainder_words


class BasqueWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Basque vigesimal cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = BasqueDigitsToWordsNumberNormalizer
    max_value = BasqueDigitsToWordsNumberNormalizer.max_value
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+")

    _units = {
        "zero": 0,
        "huts": 0,
        "bat": 1,
        "bi": 2,
        "hiru": 3,
        "lau": 4,
        "bost": 5,
        "sei": 6,
        "zazpi": 7,
        "zortzi": 8,
        "bederatzi": 9,
        "hamar": 10,
        "hamaika": 11,
        "hamabi": 12,
        "hamahiru": 13,
        # The University of the Basque Country grammar lists ``hamairu``;
        # other references use ``hamahiru`` as the canonical form.
        "hamairu": 13,
        "hamalau": 14,
        "hamabost": 15,
        "hamasei": 16,
        "hamazazpi": 17,
        "hemezortzi": 18,
        # ``hamazortzi`` is also attested in the University grammar and
        # standard number tables, alongside ``hemezortzi``.
        "hamazortzi": 18,
        "hemeretzi": 19,
    }
    _twenties = {
        "hogei": 20,
        "berrogei": 40,
        "hirurogei": 60,
        "laurogei": 80,
    }
    _twenties_compound = {
        "hogeita": 20,
        "berrogeita": 40,
        "hirurogeita": 60,
        "laurogeita": 80,
    }
    _hundreds = {
        "ehun": 100,
        "berrehun": 200,
        "hirurehun": 300,
        "laurehun": 400,
        "bostehun": 500,
        "seiehun": 600,
        "zazpiehun": 700,
        "zortziehun": 800,
        "bederatziehun": 900,
    }
    _fused_thousands = {"bimila": 2_000, "hirumila": 3_000, "laumila": 4_000}
    _number_words = (
        set(_units)
        | set(_twenties)
        | set(_twenties_compound)
        | set(_hundreds)
        | set(_fused_thousands)
        | {"eta", "mila", "milioi", "miliar"}
    )
    _ambiguous_singletons = {"bat"}
    _currency_words = {"euro", "zentimo"}

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        """Do not treat the additive conjunction as a malformed numeral."""
        return word in cls._number_words and word != "eta"

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        """Defer ``huts`` score-context checks until source offsets are available."""
        return True

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if words[start] == "huts":
            preceded_by_score = (
                start >= 2
                and words[start - 1] == "eta"
                and cls._is_number_word(words[start - 2])
                and cls._tokens_share_sentence(text, matches, start - 2, start)
            )
            followed_by_score = (
                start + 2 < len(words)
                and words[start + 1] == "eta"
                and cls._is_number_word(words[start + 2])
                and cls._tokens_share_sentence(text, matches, start, start + 2)
            )
            return preceded_by_score or followed_by_score
        return True

    @classmethod
    def _is_number_boundary(cls, words: list[str], start: int, end: int) -> bool:
        """Separate numeric score components joined with ``eta`` and ``huts``."""
        return (
            end + 1 < len(words)
            and words[end] == "eta"
            and (words[start] == "huts" or words[end + 1] == "huts")
        )

    @classmethod
    def _parse_under_hundred(cls, words: list[str], start: int, end: int) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            value = cls._units.get(words[start])
            if value is not None:
                return value
            return cls._twenties.get(words[start])
        base = cls._twenties_compound.get(words[start])
        if base is None:
            return None
        remainder = cls._parse_under_hundred(words, start + 1, end)
        if remainder is None or not 1 <= remainder <= 19:
            return None
        return base + remainder

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> int | None:
        if start >= end:
            return None
        if words[start] not in cls._hundreds:
            return cls._parse_under_hundred(words, start, end)
        hundreds = cls._hundreds[words[start]]
        if start + 1 == end:
            return hundreds
        if words[start + 1] != "eta":
            return None
        remainder = cls._parse_under_hundred(words, start + 2, end)
        if remainder is None or remainder == 0:
            return None
        return hundreds + remainder

    @classmethod
    def _parse_below_million(cls, words: list[str], start: int, end: int) -> int | None:
        if end - start == 1 and words[start] in cls._fused_thousands:
            return cls._fused_thousands[words[start]]
        thousand_markers = [
            index for index in range(start, end) if words[index] == "mila"
        ]
        if not thousand_markers:
            return cls._parse_under_thousand(words, start, end)
        if len(thousand_markers) != 1:
            return None
        marker = thousand_markers[0]
        if marker == start:
            thousands = 1
        else:
            thousands = cls._parse_under_thousand(words, start, marker)
            if thousands is None or thousands == 0:
                return None
            if thousands == 1:
                return None
        remainder_start = marker + 1
        if remainder_start == end:
            return thousands * 1_000
        has_conjunction = words[remainder_start] == "eta"
        if has_conjunction:
            remainder_start += 1
        remainder = cls._parse_under_thousand(words, remainder_start, end)
        if remainder is None or remainder == 0:
            return None
        # Basque uses one ``eta`` between a scale and its remainder: either
        # directly after ``mila`` or inside the remainder's hundred group.
        # The Government's amount examples contrast ``mila eta berrehun``
        # (1,200) with ``mila berrehun eta bi`` (1,202).
        has_internal_conjunction = "eta" in words[remainder_start:end]
        if has_conjunction == has_internal_conjunction:
            return None
        return thousands * 1_000 + remainder

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int, allow_ambiguous_singleton: bool = False
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        # A score is expressed as two separate values (for example,
        # ``bost eta huts``). Split at the conjunction immediately before
        # score-zero ``huts`` so the two components are not added as a single
        # cardinal. Ordinary ``bi eta hiru`` remains unparsed as ambiguous.

        # The Basque language authority attests score expressions such as
        # ``bost eta huts`` and ``huts eta huts``. Split only the final ``eta``
        # before score-zero ``huts``; ordinary ``bi eta hiru`` remains
        # ambiguous and is preserved.
        if end - start >= 3 and words[end - 1] == "huts":
            for separator in range(end - 2, start, -1):
                if words[separator] != "eta":
                    continue
                left = cls._parse_number_words(words[:separator], start)
                if left is not None and left[1] == separator:
                    return left[0], separator

        miliar_markers = [
            index for index in range(start, end) if words[index] == "miliar"
        ]
        if len(miliar_markers) > 1:
            return None
        if miliar_markers:
            marker = miliar_markers[0]
            if marker == start:
                if marker + 1 >= end or words[marker + 1] != "bat":
                    return None
                milliards = 1
                remainder_start = marker + 2
            else:
                milliards = cls._parse_below_million(words, start, marker)
                if milliards is None or milliards == 0:
                    return None
                remainder_start = marker + 1
            value = milliards * 1_000_000_000
            if remainder_start < end:
                has_conjunction = words[remainder_start] == "eta"
                if has_conjunction:
                    remainder_start += 1
                remainder = cls._parse_number_words(
                    words, remainder_start, allow_ambiguous_singleton=True
                )
                if remainder is None or remainder[1] != end:
                    return None
                if remainder[0] == 0 or remainder[0] >= 1_000_000_000:
                    return None
                has_internal_conjunction = "eta" in words[remainder_start:end]
                if has_conjunction == has_internal_conjunction:
                    return None
                value += remainder[0]
        else:
            million_markers = [
                index for index in range(start, end) if words[index] == "milioi"
            ]
            compound_billion_markers = [
                marker
                for marker in million_markers
                if marker > start and words[marker - 1] == "mila"
            ]
            if compound_billion_markers:
                marker = compound_billion_markers[0]
                coefficient_end = marker - 1
                if coefficient_end == start:
                    milliards = 1
                else:
                    milliards = cls._parse_below_million(words, start, coefficient_end)
                    if milliards is None or milliards == 0:
                        return None
                value = milliards * 1_000_000_000
                remainder_start = marker + 1
                if remainder_start < end:
                    has_conjunction = words[remainder_start] == "eta"
                    if has_conjunction:
                        remainder_start += 1
                    remainder = cls._parse_number_words(
                        words, remainder_start, allow_ambiguous_singleton=True
                    )
                    if remainder is None or remainder[1] != end:
                        return None
                    if remainder[0] == 0 or remainder[0] >= 1_000_000_000:
                        return None
                    has_internal_conjunction = "eta" in words[remainder_start:end]
                    if has_conjunction == has_internal_conjunction:
                        return None
                    value += remainder[0]
            elif len(million_markers) > 1:
                return None
            elif million_markers:
                marker = million_markers[0]
                if marker == start:
                    remainder_start = marker + 1
                    if remainder_start >= end:
                        return None
                    if words[remainder_start] == "bat":
                        millions = 1
                        remainder_start += 1
                    elif words[remainder_start] == "bi" and remainder_start + 1 == end:
                        # The EHU grammar §5.1.3 also attests ``milioi bi`` for
                        # two million, alongside ``bi milioi``.
                        return 2_000_000, end
                    else:
                        return None
                else:
                    millions = cls._parse_below_million(words, start, marker)
                    if millions is None or millions == 0:
                        return None
                    if millions == 1:
                        return None
                    remainder_start = marker + 1
                if remainder_start == end:
                    value = millions * 1_000_000
                else:
                    has_conjunction = words[remainder_start] == "eta"
                    if has_conjunction:
                        remainder_start += 1
                    remainder = cls._parse_below_million(words, remainder_start, end)
                    if remainder is None or remainder == 0:
                        return None
                    has_internal_conjunction = "eta" in words[remainder_start:end]
                    if has_conjunction == has_internal_conjunction:
                        return None
                    value = millions * 1_000_000 + remainder
            else:
                value = cls._parse_below_million(words, start, end)
                if value is None:
                    return None
                if (
                    not allow_ambiguous_singleton
                    and end - start == 1
                    and words[start] in cls._ambiguous_singletons
                ):
                    return None

        if value > cls.max_value:
            return None
        return value, end

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Leave currency amounts intact instead of converting their groups."""
        cursor = end
        while cursor < len(matches):
            gap = text[matches[cursor - 1].end() : matches[cursor].start()]
            if not gap or any(
                not (character.isspace() or character == ",") for character in gap
            ):
                break
            word = cls._normalize_word(matches[cursor].group())
            if word in cls._currency_words:
                return False
            if not cls._is_number_word(word):
                break
            cursor += 1
        return True
