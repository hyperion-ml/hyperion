"""Italian nonnegative cardinal integers, checked against num2words.

Reference implementation and independent examples:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_IT.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_it.py

Digit-to-words supports cardinals through 999,999,999,999, negative cardinals,
comma decimals, percentages, scientific notation, and explicitly marked EUR
and CHF amounts. Explicit CHF amounts also accept the decimal-point form used
in the Italian Federal Chancellery's Swiss examples. Nonzero
fractional groups are read as cardinals; groups containing zeros are read
digitwise to retain written precision. Word-to-digits remains separately
bounded and does not parse currencies or other numeric types.
Italian public-administration guidance uses ``per cento`` for percentages;
the Italian numeric convention uses comma decimals and the spoken separator
``virgola``.
Scientific notation uses ``per dieci elevato a``; signed values use ``più``
and ``meno``.
https://it.khanacademy.org/math/cc-eighth-grade-math/cc-8th-numbers-operations/cc-8th-scientific-notation/v/scientific-notation-i
https://vecchiosito.comprensivo5colettitv.edu.it/wp-content/uploads/2019/05/Numeri-relativi.pdf
https://docs.italia.it/italia/designers-italia/writing-toolkit/it/bozza/suggerimenti-di-scrittura/numeri-e-date.html
https://www.cambridge.org/core/books/abs/using-italian/numerals-and-telephone-conventions/95198162C99D16353A769E90758A5202
https://www.bk.admin.ch/dam/bk/it/dokumente/sprachdienste/Sprachdienst_it/sprachdienst_it/istruzioni_dellacancelleriafederaleperlaredazionedeitestiufficia.pdf.download.pdf/Istruzioni%20CaF%20per%20la%20redazione%20di%20testi%20ufficiali.pdf
https://www.borsaitaliana.it/notizie/sotto-la-lente/francosvizzero.htm
The range mode uses the documented Italian ``da ... a ...`` construction;
https://cweb.middlebury.edu/italian%20resources/progetto/grammar/topics/numeri_cardinali.htm
uses examples such as ``da 1 a 30``.

Clock readings support the common 12-hour forms and 24-hour schedule forms,
including ``tre e un quarto``, ``quattro meno un quarto``, and ``quattordici
e trenta``. Only the time phrase is emitted so surrounding sentence grammar
can remain intact. The Open University documents ``e mezzo/mezza`` and ``un quarto``;
Treccani notes that everyday Italian counts hours from 1 to 24, with a
separate 1-to-12 pattern also common:
https://www.open.edu/openlearn/mod/oucontent/view.php?id=112505&section=_unit2.6
https://www.treccani.it/vocabolario/ora/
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
from .normalization_diagnostics import record_event

_ITALIAN_UNITS = (
    "zero",
    "uno",
    "due",
    "tre",
    "quattro",
    "cinque",
    "sei",
    "sette",
    "otto",
    "nove",
    "dieci",
    "undici",
    "dodici",
    "tredici",
    "quattordici",
    "quindici",
    "sedici",
    "diciassette",
    "diciotto",
    "diciannove",
)
_ITALIAN_TENS = {
    2: "venti",
    3: "trenta",
    4: "quaranta",
    5: "cinquanta",
    6: "sessanta",
    7: "settanta",
    8: "ottanta",
    9: "novanta",
}


class ItalianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Italian cardinals, ranges, and supported numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.

    ``range_mode="to"`` uses the sourced ``da ... a ...`` construction,
    attested in examples such as ``da 1 a 30``:
    https://cweb.middlebury.edu/italian%20resources/progetto/grammar/topics/numeri_cardinali.htm.
    """

    max_value = 999_999_999_999
    _implemented_structured_modes = frozenset({"range_mode", "time_mode"})
    _units = _ITALIAN_UNITS
    _tens = _ITALIAN_TENS
    _RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/])"
        r"(?P<left>[+\-−]?\p{Nd}+(?:[. \u00a0\u202f]\p{Nd}{3})*(?:,\p{Nd}+)?)"
        r"[ \t]*(?P<separator>[-‐‑‒–—―])[ \t]*"
        r"(?P<right>[+\-−]?\p{Nd}+(?:[. \u00a0\u202f]\p{Nd}{3})*(?:,\p{Nd}+)?)"
        r"(?P<unit>[ \t]*(?:%|‰|°[cCfF]|mg|kg|km|m))?"
        r"(?P<suffix>[\p{L}\p{M}\p{N}_-]+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd}|[ \u00a0\u202f]\p{Nd}{3})",
        flags=regex.IGNORECASE,
    )
    _TIME_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<hour>\p{Nd}+)(?P<separator>[:.])(?P<minute>\p{Nd}+)"
        r"(?P<seconds>:\p{Nd}+(?::\p{Nd}+)*)?"
        r"(?P<suffix>(?:[ \t]+(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}|"
        r"[A-Za-z]{2,5}|[A-Za-z_]+/[A-Za-z_]+|a\.?m\.?|p\.?m\.?|"
        r"di mattina|del mattino|del pomeriggio|di sera|di notte)|"
        r"Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}|[-/]?[\p{L}\p{M}\p{N}_]+))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _TIME_RANGE_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"\p{Nd}+[:.]\p{Nd}+[ \t]*[-‐‑‒–—―][ \t]*\p{Nd}+[:.]\p{Nd}+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _DATE_TIME_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:\p{Nd}{4}-\p{Nd}{1,2}-\p{Nd}{1,2}|"
        r"\p{Nd}{1,2}[./-]\p{Nd}{1,2}[./-]\p{Nd}{4})"
        r"(?:[ T]+\p{Nd}{1,2}[:.]\p{Nd}{2}(?::\p{Nd}{2})?"
        r"(?:[ \t]*(?:Z|UTC|GMT|[+\-]\p{Nd}{2}:?\p{Nd}{2}))?)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_NUMBER = (
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:EUR|€|CHF)\s*"
        rf"[+\-−]?\s*{_SCIENTIFIC_NUMBER}|[+\-−]?{_SCIENTIFIC_NUMBER}\s*"
        r"(?:EUR|€|CHF))%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _CHF_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:CHF))\s*"
        r"(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|"
        r"\p{Nd}+)(?:[,.]\p{Nd}{1,2})?)\s*(?P<suffix>(?i:CHF)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪]|[.,:/]\p{Nd})"
    )
    _SCALED_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>EUR|€|CHF)\s*"
        r"(?P<amount>(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:[,.]\p{Nd}+)?)\s*(?P<prefix_scale>milione|milioni|miliardo|miliardi)|"
        r"(?P<suffix_amount>(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:[,.]\p{Nd}+)?)\s*(?P<suffix_scale>milione|milioni|miliardo|miliardi)"
        r"\s*(?P<of>di\s+)?(?P<suffix>EUR|€|CHF|euro|franco\s+svizzero|"
        r"franchi\s+svizzeri))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCALED_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?(?:EUR|€|CHF)\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-− \u00a0\u202f]\p{Nd}+)*"
        r"\s+(?:milione|milioni|miliardo|miliardi)(?:\s+(?:di\s*)?"
        r"(?:EUR|€|CHF|euro|franco\s+svizzero|franchi\s+svizzeri))?|"
        r"[+\-−]?\p{Nd}+(?:[.,:/+\-− \u00a0\u202f]\p{Nd}+)*\s+"
        r"(?:milione|milioni|miliardo|miliardi)\s*(?:di\s*)?"
        r"(?:EUR|€|CHF|euro|franco\s+svizzero|franchi\s+svizzeri))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _POSITIVE_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"\+\s*(?:EUR|€|CHF)\s*\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*|"
        r"(?:EUR|€|CHF)\s*\+\s*\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*|"
        r"\+\s*\p{Nd}+(?:[.,:/\-−]\p{Nd}+)*\s*(?:EUR|€|CHF))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing integer tokens.

        Returns:
            Text with supported integer tokens spelled in Italian.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"EUR|€|CHF", scale_pattern=r"milione|milioni|miliardo|miliardi"
        )
        text = self._replace_scaled_currency_amounts(text)
        text = self._replace_times(text)
        text = self._replace_ranges(text)
        text, protected = self.protect_unsupported_numbers(
            text,
            time_mode=self.time_mode,
            additional_pattern=regex.compile(
                rf"(?:{self._RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{self._TIME_CANDIDATE_PATTERN.pattern}|"
                rf"{self._TIME_RANGE_CANDIDATE_PATTERN.pattern}|"
                rf"{self._DATE_TIME_CANDIDATE_PATTERN.pattern})",
                flags=(
                    self._RANGE_CANDIDATE_PATTERN.flags
                    | self._TIME_CANDIDATE_PATTERN.flags
                    | self._TIME_RANGE_CANDIDATE_PATTERN.flags
                    | self._DATE_TIME_CANDIDATE_PATTERN.flags
                ),
            ),
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_euro_amounts(
            text,
            self._render_euro_amount,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            allow_positive_sign=True,
            positive_word="più",
        )
        text = self._replace_chf_amounts(text)
        text = self._replace_scientific_percentages(text)
        text = self._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="virgola",
            negative_word="meno",
            positive_word="più",
            percent_words=" per cento",
            fractional_reading="cardinal",
            grouping_separators=(".",),
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_range(cls, token: str) -> bool:
        """Validate full Italian range endpoints under comma-decimal rules."""
        match = cls._RANGE_CANDIDATE_PATTERN.fullmatch(token)
        if match is None or match.group("unit") or match.group("suffix"):
            return False
        return all(
            BaseNumberNormalizer._is_supported_decimal_percent_expression(
                endpoint,
                max_value=cls.max_value,
                decimal_separators=(",",),
                grouping_separators=(".", " ", "\u00a0", "\u202f"),
                ambiguous_three_digit_fraction=False,
                ambiguous_single_grouping_separator=False,
                allow_positive_sign=True,
            )
            for endpoint in (match.group("left"), match.group("right"))
        )

    def _replace_ranges(self, text: str) -> str:
        """Read supported ranges with Italian ``da ... a ...`` wording."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if self.range_mode != "to" or not self._is_supported_range(token):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "italian_digits_to_words",
                    "range_preserved",
                    token,
                    reason=(
                        "The range is disabled, malformed, out of range, or "
                        "contains an unsupported unit."
                    ),
                )
                return token
            left = self(match.group("left"))
            right = self(match.group("right"))
            if regex.search(r"\p{Nd}", left) or regex.search(r"\p{Nd}", right):
                record_event(
                    "ambiguous_expression_preserved",
                    "italian_digits_to_words",
                    "ambiguous_range_endpoint",
                    token,
                    reason="At least one endpoint could not be verbalized completely.",
                )
                return token
            replacement = f"da {left} a {right}"
            record_event(
                "numeric_expression_normalized",
                "italian_digits_to_words",
                "numeric_range",
                token,
                replacement,
                reason="Read a supported Italian numeric range.",
            )
            return replacement

        return self._RANGE_CANDIDATE_PATTERN.sub(replace, text)

    @classmethod
    def _scaled_currency_components(
        cls, token: str
    ) -> tuple[regex.Match[str], int, str | None, str] | None:
        """Validate an explicitly marked EUR/CHF amount with a scale."""
        match = cls._SCALED_CURRENCY_PATTERN.fullmatch(token)
        if match is None:
            return None
        raw_currency = match.group("prefix") or match.group("suffix")
        normalized_currency = raw_currency.lower()
        currency = "EUR" if normalized_currency in {"eur", "€", "euro"} else "CHF"
        has_currency_name = normalized_currency in {
            "euro",
            "franco svizzero",
            "franchi svizzeri",
        }
        if has_currency_name and match.group("of") is None:
            return None
        amount = match.group("amount") or match.group("suffix_amount")
        scale_word = (
            match.group("prefix_scale") or match.group("suffix_scale")
        ).lower()
        if currency == "CHF" and "." in amount and "," not in amount:
            if regex.fullmatch(r"\p{Nd}{1,3}\.\p{Nd}{3}", amount):
                return None
            decimal_separator = "."
            grouping_separators = (" ", "\u00a0", "\u202f")
        else:
            decimal_separator = ","
            grouping_separators = (".", " ", "\u00a0", "\u202f")
        parsed = BaseNumberNormalizer._parse_euro_amount(
            amount,
            max_value=cls.max_value,
            decimal_separator=decimal_separator,
            grouping_separators=grouping_separators,
            max_fraction_digits=12,
        )
        if parsed is None:
            return None
        coefficient, fraction = parsed
        scale = 1_000_000 if scale_word.startswith("milion") else 1_000_000_000
        exact_one = coefficient == 1 and (
            fraction is None or not any(digit != "0" for digit in fraction)
        )
        singular_scale = scale_word in {"milione", "miliardo"}
        if singular_scale != exact_one:
            return None
        denominator = 10 ** len(fraction or "")
        coefficient_numerator = coefficient * denominator + int(fraction or "0")
        minor_numerator = coefficient_numerator * scale * 100
        if minor_numerator % denominator:
            return None
        total_minor = minor_numerator // denominator
        major, minor = divmod(total_minor, 100)
        if major > cls.max_value:
            return None
        return match, major, f"{minor:02d}" if minor else None, currency

    def _replace_scaled_currency_amounts(self, text: str) -> str:
        """Expand exact scaled EUR/CHF amounts without floating-point math."""

        def replace(match: regex.Match[str]) -> str:
            components = self._scaled_currency_components(match.group())
            if components is None:
                return match.group()
            parsed_match, value, fraction, currency = components
            negative = parsed_match.group("sign") in {"-", "−"}
            positive = parsed_match.group("sign") == "+"
            if currency == "EUR":
                return self._render_euro_amount(value, fraction, negative, positive)
            return self._render_chf_amount(value, fraction, negative, positive)

        return self._SCALED_CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Italian scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            number = match.group("number")
            scientific = regex.fullmatch(rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", number)
            if scientific is None:
                return token
            return f"{self._replace_scientific(scientific)} per cento"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_chf_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse Italian or Swiss decimal notation for an explicit CHF amount."""
        if regex.fullmatch(r"\p{Nd}{1,3}\.\p{Nd}{3}", amount):
            # A single dot with three following digits can be either Italian
            # grouping or Swiss decimal notation with unsupported precision.
            return None
        for decimal_separator, grouping_separators in (
            (",", (".", " ", "\u00a0", "\u202f")),
            (".", (" ", "\u00a0", "\u202f")),
        ):
            parsed = BaseNumberNormalizer._parse_euro_amount(
                amount,
                max_value=cls.max_value,
                decimal_separator=decimal_separator,
                grouping_separators=grouping_separators,
            )
            if parsed is not None:
                return parsed
        return None

    @classmethod
    def _is_supported_chf_amount(cls, token: str) -> bool:
        """Validate a complete CHF-coded amount and its sign syntax."""
        match = cls._CHF_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before and sign_after:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_chf_amount(amount) is not None

    def _replace_chf_amounts(self, text: str) -> str:
        """Render explicitly identified Swiss franc values in Italian."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_chf_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_chf_amount(amount)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            return self._render_chf_amount(
                value,
                fraction,
                sign in {"-", "−"},
                sign == "+",
            )

        return self._CHF_AMOUNT_PATTERN.sub(replace, text)

    def _render_chf_amount(
        self,
        value: int,
        fraction: str | None,
        negative: bool,
        positive: bool = False,
    ) -> str:
        """Render CHF with Italian singular, minor-unit, and scale forms."""
        parts = []
        if value or fraction is None or int(fraction.ljust(2, "0")) == 0:
            major = (
                "un franco svizzero"
                if value == 1
                else self._spell(value).replace(",", "")
            )
            if value >= 1_000_000:
                major += " di franchi svizzeri"
            elif value != 1:
                major += " franchi svizzeri"
            parts.append(major)
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_words = (
                    "un centesimo" if cents == 1 else f"{self._spell(cents)} centesimi"
                )
                parts.append(cents_words)
        if not parts:
            parts.append("zero franchi svizzeri")
        words = " e ".join(parts)
        if not value and fraction is not None and int(fraction.ljust(2, "0")):
            words += " di franco svizzero"
        if negative:
            return f"meno {words}"
        return f"più {words}" if positive else words

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="virgola",
            negative_word="",
            percent_words="",
            fractional_reading="cardinal",
            grouping_separators=(".",),
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
        )
        exponent_words = self._spell(int(exponent))
        if sign in {"-", "−"}:
            words = "meno " + words
        elif sign == "+":
            words = "più " + words
        if exponent_sign in {"-", "−"}:
            exponent_words = "meno " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "più " + exponent_words
        return f"{words} per dieci elevato a {exponent_words}"

    def _render_euro_amount(
        self,
        value: int,
        fraction: str | None,
        negative: bool,
        positive: bool = False,
    ) -> str:
        """Render one explicit euro amount in Italian words."""
        words = ""
        if value:
            words = (
                "un euro"
                if value == 1
                else f"{self._spell(value).replace(',', '')} euro"
            )
            if value >= 1_000_000:
                words = f"{self._spell(value).replace(',', '')} di euro"
        if fraction is not None:
            cents = int(fraction.ljust(2, "0"))
            if cents:
                cents_word = (
                    "un centesimo" if cents == 1 else f"{self._spell(cents)} centesimi"
                )
                words = f"{words} e {cents_word}" if words else cents_word
        if not words:
            words = "zero euro"
        if negative:
            return f"meno {words}"
        return f"più {words}" if positive else words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    @staticmethod
    def _is_supported_time(token: str, time_mode: str) -> bool:
        match = ItalianDigitsToWordsNumberNormalizer._TIME_CANDIDATE_PATTERN.fullmatch(
            token
        )
        if match is None or match.group("seconds") or match.group("suffix"):
            return False
        hour_text, minute_text = match.group("hour"), match.group("minute")
        if len(hour_text) > 2 or len(minute_text) != 2:
            return False
        hour = int("".join(str(unicodedata.decimal(char)) for char in hour_text))
        minute = int("".join(str(unicodedata.decimal(char)) for char in minute_text))
        return time_mode in {"12_hour", "24_hour"} and hour <= 23 and minute <= 59

    def _replace_times(self, text: str) -> str:
        """Read supported Italian clock times using the selected clock style."""
        date_time_spans = [
            match.span() for match in self._DATE_TIME_CANDIDATE_PATTERN.finditer(text)
        ]
        time_ranges = list(self._TIME_RANGE_CANDIDATE_PATTERN.finditer(text))

        def contained(match: regex.Match[str], spans) -> bool:
            return any(
                start <= match.start() and match.end() <= end for start, end in spans
            )

        for match in time_ranges:
            if not contained(match, date_time_spans):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "italian_digits_to_words",
                    "time_range_unsupported",
                    match.group(),
                    reason="Clock-time ranges are not in the supported time-reading subset.",
                )

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if contained(match, date_time_spans) or contained(
                match, [item.span() for item in time_ranges]
            ):
                return token
            if self.time_mode == "preserve":
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "italian_digits_to_words",
                    "time_mode_required",
                    token,
                    reason="Preserved the clock time because time reading is disabled.",
                )
                return token
            if match.group("seconds") or match.group("suffix"):
                record_event(
                    "unsupported_numeric_expression_preserved",
                    "italian_digits_to_words",
                    "time_seconds_zone_or_period_unsupported",
                    token,
                    reason=(
                        "Seconds, time zones, AM/PM, and day-part suffixes are "
                        "outside the supported Italian time subset."
                    ),
                )
                return token

            def as_int(value: str) -> int:
                return int("".join(str(unicodedata.decimal(char)) for char in value))

            hour_text, minute_text = match.group("hour"), match.group("minute")
            if len(hour_text) > 2 or len(minute_text) != 2:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "italian_digits_to_words",
                    "invalid_clock_time_width",
                    token,
                    reason="Clock times require a one- or two-digit hour and two-digit minute.",
                )
                return token
            hour, minute = as_int(hour_text), as_int(minute_text)
            if hour > 23 or minute > 59:
                record_event(
                    "invalid_numeric_expression_preserved",
                    "italian_digits_to_words",
                    "invalid_clock_time",
                    token,
                    reason="Italian clock times require hours 00–23 and minutes 00–59.",
                )
                return token

            def hour_phrase(value: int) -> str:
                if value == 0:
                    return "mezzanotte"
                if value == 12:
                    return "mezzogiorno"
                return "una" if value == 1 else self._spell(value)

            def announce(phrase: str) -> str:
                return phrase

            if self.time_mode == "24_hour":
                current = hour_phrase(hour)
                if minute == 0:
                    replacement = announce(current)
                else:
                    minute_words = "un minuto" if minute == 1 else self._spell(minute)
                    replacement = f"{announce(current)} e {minute_words}"
            else:
                if hour in {0, 12}:
                    current = hour_phrase(hour)
                    if minute == 0:
                        replacement = announce(current)
                    elif minute == 15:
                        replacement = f"{announce(current)} e un quarto"
                    elif minute == 30:
                        replacement = f"{announce(current)} e mezza"
                    elif minute < 30:
                        minute_words = (
                            "un minuto" if minute == 1 else self._spell(minute)
                        )
                        replacement = f"{announce(current)} e {minute_words}"
                    else:
                        following = "l'una"
                        minutes_to = 60 - minute
                        minute_words = (
                            "un minuto" if minutes_to == 1 else self._spell(minutes_to)
                        )
                        replacement = f"{announce(following)} meno {minute_words}"
                else:
                    spoken_hour = hour % 12 or 12
                    current = hour_phrase(spoken_hour)
                    if minute == 0:
                        replacement = announce(current)
                    elif minute == 15:
                        replacement = f"{announce(current)} e un quarto"
                    elif minute == 30:
                        replacement = f"{announce(current)} e mezza"
                    elif minute == 45:
                        next_hour = spoken_hour % 12 + 1
                        if next_hour == 12:
                            following = "mezzanotte" if hour >= 12 else "mezzogiorno"
                        else:
                            following = hour_phrase(next_hour)
                        replacement = f"{announce(following)} meno un quarto"
                    elif minute < 30:
                        minute_words = (
                            "un minuto" if minute == 1 else self._spell(minute)
                        )
                        replacement = f"{announce(current)} e {minute_words}"
                    else:
                        next_hour = spoken_hour % 12 + 1
                        if next_hour == 12:
                            following = "mezzanotte" if hour >= 12 else "mezzogiorno"
                        else:
                            following = hour_phrase(next_hour)
                        minutes_to = 60 - minute
                        minute_words = (
                            "un minuto" if minutes_to == 1 else self._spell(minutes_to)
                        )
                        replacement = f"{announce(following)} meno {minute_words}"
            record_event(
                "numeric_expression_normalized",
                "italian_digits_to_words",
                "clock_time",
                token,
                replacement,
                reason=f"Read a supported Italian clock time using {self.time_mode} mode.",
            )
            return replacement

        return self._TIME_CANDIDATE_PATTERN.sub(replace, text)

    @staticmethod
    def protect_unsupported_numbers(
        text: str,
        additional_pattern: regex.Pattern[str] | None = None,
        *,
        time_mode: str = "preserve",
    ) -> tuple[str, list[str]]:
        """Allow scaled amounts and shield unsupported expressions atomically."""
        normalizer = ItalianDigitsToWordsNumberNormalizer()
        text = normalizer._replace_scaled_currency_amounts(text)
        protected_patterns = [
            ItalianDigitsToWordsNumberNormalizer._SCALED_CURRENCY_CANDIDATE_PATTERN,
            ItalianDigitsToWordsNumberNormalizer._POSITIVE_CURRENCY_CANDIDATE_PATTERN,
            ItalianDigitsToWordsNumberNormalizer._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN,
        ]
        if additional_pattern is not None:
            protected_patterns.append(additional_pattern)
        combined_flags = 0
        for pattern in protected_patterns:
            combined_flags |= pattern.flags
        combined_pattern = regex.compile(
            "(?:" + "|".join(pattern.pattern for pattern in protected_patterns) + ")",
            flags=combined_flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=lambda token: (
                ItalianDigitsToWordsNumberNormalizer._scientific_components(token)
                is not None
                or ItalianDigitsToWordsNumberNormalizer._is_supported_scientific_percentage(
                    token
                )
                or ItalianDigitsToWordsNumberNormalizer._is_supported_time(
                    token, time_mode
                )
                or ItalianDigitsToWordsNumberNormalizer._is_supported_chf_amount(token)
                or BaseNumberNormalizer._is_supported_euro_amount(
                    token,
                    max_value=ItalianDigitsToWordsNumberNormalizer.max_value,
                    decimal_separator=",",
                    grouping_separators=(".", " ", "\u00a0", "\u202f"),
                    allow_positive_sign=True,
                )
                or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=ItalianDigitsToWordsNumberNormalizer.max_value,
                    decimal_separators=(",",),
                    grouping_separators=(".",),
                    ambiguous_three_digit_fraction=False,
                    allow_positive_sign=True,
                )
            ),
            additional_pattern=combined_pattern,
        )

    def _under_hundred(self, value: int) -> str:
        if value < 20:
            return self._units[value]
        tens, unit = divmod(value, 10)
        word = self._tens[tens]
        if unit in (1, 8):
            word = word[:-1]
        if unit:
            word += "tré" if unit == 3 else self._units[unit]
        return word

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if hundreds == 0:
            return self._under_hundred(remainder)
        prefix = "" if hundreds == 1 else self._units[hundreds]
        if remainder == 8 or 80 <= remainder < 90:
            prefix += "cent"
        else:
            prefix += "cento"
        return prefix + (self._under_hundred(remainder) if remainder else "")

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        if value < 1_000_000:
            thousands, remainder = divmod(value, 1000)
            prefix = (
                "mille" if thousands == 1 else self._under_thousand(thousands) + "mila"
            )
            return prefix + (self._under_thousand(remainder) if remainder else "")
        if value < 1_000_000_000:
            millions, remainder = divmod(value, 1_000_000)
            prefix = (
                "un milione"
                if millions == 1
                else self._under_thousand(millions) + " milioni"
            )
            if remainder:
                joiner = " e " if remainder < 100 else ", "
                prefix += joiner + self._spell(remainder)
            return prefix
        billions, remainder = divmod(value, 1_000_000_000)
        prefix = (
            "un miliardo"
            if billions == 1
            else self._under_thousand(billions) + " miliardi"
        )
        if remainder:
            joiner = " e " if remainder < 100 else ", "
            prefix += joiner + self._spell(remainder)
        return prefix


def _italian_under_thousand(value: int) -> str:
    """Compose an Italian cardinal below one thousand from lexical tables."""
    units = _ITALIAN_UNITS
    tens = _ITALIAN_TENS
    if value < 20:
        return units[value]
    if value < 100:
        ten, unit = divmod(value, 10)
        prefix = tens[ten]
        if unit in (1, 8):
            prefix = prefix[:-1]
        suffix = "tré" if unit == 3 else units[unit] if unit else ""
        return prefix + suffix
    hundreds, remainder = divmod(value, 100)
    prefix = ("" if hundreds == 1 else units[hundreds]) + "cento"
    if remainder == 8 or 80 <= remainder < 90:
        prefix = prefix[:-1]
    return prefix + (_italian_under_thousand(remainder) if remainder else "")


class ItalianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert Italian cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = ItalianDigitsToWordsNumberNormalizer
    # Treccani gives million-scale cardinals followed by ``e`` and another
    # cardinal when the value is not an exact million. The parser accepts a
    # residual below one million, matching the paired renderer's ceiling.
    max_value = 999_999_999
    _unsupported_number_prefix_words = frozenset(
        {"meno", "negativo", "negativa", "negativi", "negative"}
    )
    _unsupported_number_context_words = frozenset(
        {
            "virgola",
            "punto",
            "cento",
            "percento",
            "percentuale",
            "euro",
            "centesimo",
            "centesimi",
            "cent",
            "dollaro",
            "dollari",
            "terzo",
            "terzi",
            "metà",
            "mezzo",
            "quarto",
            "quarti",
            "lira",
            "lire",
            "ora",
            "ore",
            "minuto",
            "minuti",
            "secondo",
            "secondi",
            "mezza",
            "mezzo",
            "quarto",
            "quarti",
            "gennaio",
            "febbraio",
            "marzo",
            "aprile",
            "maggio",
            "giugno",
            "luglio",
            "agosto",
            "settembre",
            "ottobre",
            "novembre",
            "dicembre",
        }
    )

    _UNDER_THOUSAND = {_italian_under_thousand(value): value for value in range(1000)}
    _UNDER_THOUSAND.update(
        {word.replace("tré", "tre"): value for word, value in _UNDER_THOUSAND.items()}
    )
    _NUMBER_WORDS = set(_UNDER_THOUSAND) | {
        "mille",
        "milione",
        "milioni",
    }
    _MONTH_WORDS = frozenset(
        {
            "gennaio",
            "febbraio",
            "marzo",
            "aprile",
            "maggio",
            "giugno",
            "luglio",
            "agosto",
            "settembre",
            "ottobre",
            "novembre",
            "dicembre",
        }
    )
    _UNO_ARTICLE_ONSET = re.compile(r"^(?:[zxy]|gn|ps|pn|pt|s[^aeiou])")
    _ORDINAL_WORDS = frozenset(
        {
            "primo",
            "prima",
            "primi",
            "prime",
            "secondo",
            "seconda",
            "secondi",
            "seconde",
            "terzo",
            "terza",
            "terzi",
            "terze",
            "quarto",
            "quarta",
            "quarti",
            "quarte",
            "centesimo",
            "centesima",
            "centesimi",
            "centesime",
        }
    )
    _MILLION_COMMA = re.compile(
        r"(?i)(?<!\w)[\wÀ-ÖØ-öø-ÿ]+\s+milion[ei]\s*,\s*[\wÀ-ÖØ-öø-ÿ]+"
    )

    @classmethod
    def _is_ordinal_word(cls, word: str) -> bool:
        """Identify common Italian ordinal forms adjacent to cardinal words."""
        return word in cls._ORDINAL_WORDS or word.endswith(
            ("esimo", "esima", "esimi", "esime")
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep supported cardinal fragments out of dates, ordinals, and times."""
        words = [cls._normalize_word(match.group()) for match in matches]

        preceding = []
        for index in range(start - 1, max(-1, start - 5), -1):
            if not cls._tokens_share_sentence(text, matches, index, start):
                break
            preceding.insert(0, words[index])
        following = []
        for index in range(end, min(len(words), end + 4)):
            if not cls._tokens_share_sentence(text, matches, end - 1, index):
                break
            following.append(words[index])

        # Treccani notes that a phrase such as ``mille e sei`` can denote
        # 1,600 when the context makes clear that ``sei`` counts hundreds,
        # while the same words can also be read as 1,006. Without that
        # context, preserve both components instead of converting ``mille``
        # and then partially converting the final unit.
        small_hundred_coefficient = set(_ITALIAN_UNITS[2:10])
        if (
            following[:1] == ["e"]
            and len(following) > 1
            and following[1] in small_hundred_coefficient
            and words[end - 1] == "mille"
        ):
            return False
        if (
            preceding[-2:] == ["mille", "e"]
            and end == start + 1
            and words[start] in small_hundred_coefficient
        ):
            return False

        # ``uno`` is also the masculine indefinite article before z, x, y,
        # gn, pn, ps, pt, and s + consonant (Treccani). Preserve these
        # ambiguous article phrases instead of treating the article as a
        # standalone cardinal.
        if (
            end == start + 1
            and words[start] == "uno"
            and following
            and cls._UNO_ARTICLE_ONSET.match(following[0])
        ):
            return False

        if preceding and preceding[-1] in cls._MONTH_WORDS:
            return False
        if (
            len(preceding) >= 2
            and preceding[-1] in {"del", "di"}
            and preceding[-2] in cls._MONTH_WORDS
        ):
            return False
        if following and (
            following[0] in cls._MONTH_WORDS or cls._is_ordinal_word(following[0])
        ):
            return False
        if tuple(following[:3]) in {
            ("e", "un", "quarto"),
            ("e", "mezzo"),
            ("e", "mezza"),
        }:
            return False

        # Preserve bare clock expressions (``alle due`` / ``sono le due``)
        # while allowing ordinary quantities such as ``alle due porte``.
        has_clock_intro = bool(preceding and preceding[-1] in {"alle", "dalle"})
        if preceding[-2:] == ["sono", "le"]:
            has_clock_intro = True
        if preceding == ["le"]:
            has_clock_intro = True
        if has_clock_intro:
            tail = following[:2]
            if (
                not following
                or tail[:1] == ["ora"]
                or tail[:1] == ["ore"]
                or (
                    tail[:1] == ["alle"]
                    and len(tail) == 2
                    and cls._is_number_word(tail[1])
                )
                or (
                    len(tail) == 2
                    and tail[0] in {"e", "meno"}
                    and (cls._is_number_word(tail[1]) or tail[1] in cls._ORDINAL_WORDS)
                )
                or tail[:2]
                in (["e", "mezza"], ["e", "mezzo"], ["e", "quarto"], ["e", "un"])
            ):
                return False

        # The minute numeral after ``e`` belongs to the same clock phrase.
        if (
            len(preceding) >= 3
            and preceding[-1] == "e"
            and cls._is_number_word(preceding[-2])
            and preceding[-3] == "alle"
        ):
            return False
        if (
            len(preceding) >= 4
            and preceding[-1] == "e"
            and cls._is_number_word(preceding[-2])
            and preceding[-3] == "le"
            and preceding[-4] == "sono"
        ):
            return False
        if (
            len(preceding) >= 3
            and preceding[-1] == "e"
            and cls._is_number_word(preceding[-2])
            and preceding[-3] == "le"
        ):
            return False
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
        """Keep unsupported Italian arithmetic and symbol expressions intact."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        preceding = []
        for index in range(start - 1, max(-1, start - 8), -1):
            if not cls._tokens_share_sentence(text, matches, index, start):
                break
            preceding.insert(0, words[index])
        following = []
        for index in range(end, min(len(words), end + 3)):
            if not cls._tokens_share_sentence(text, matches, end - 1, index):
                break
            following.append(words[index])

        before = preceding[-1] if preceding else ""
        after = following[0] if following else ""
        arithmetic_words = {"più", "meno", "per", "diviso", "uguale", "eguale"}

        # Protect an operator only in a numeric construction. ``per`` also
        # signals percentages in ``per cento``; elsewhere it remains ordinary
        # prose and should not block a cardinal.
        if after in arithmetic_words and len(following) > 1:
            if after == "uguale" or after == "eguale":
                if cls._is_number_word(following[1]):
                    return False
            elif cls._is_number_word(following[1]):
                return False
        if before in arithmetic_words and len(preceding) > 1:
            if cls._is_number_word(preceding[-2]):
                return False
        if after == "per" and len(following) > 1 and following[1] == "cento":
            return False
        if before == "per" and len(preceding) > 1 and preceding[-2] == "cento":
            return False

        # A result follows ``uguale (a)`` or the colloquial ``fa/fanno``.
        if before in {"uguale", "eguale", "a", "fa", "fanno"}:
            if any(word in arithmetic_words for word in preceding):
                return False
        if after in {"uguale", "eguale"} and len(following) > 1:
            if cls._is_number_word(following[1]):
                return False
        if after == "è" and len(following) > 2:
            if following[1] in {
                "uguale",
                "eguale",
            }:
                return False

        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True

    def __call__(self, text: str) -> str:
        """Normalize unambiguous Italian spans and retain comma-ambiguous ones."""
        protected: dict[str, str] = {}
        occupied = set(text)
        markers = (chr(code) for code in range(0xE000, 0xF900))

        def protect(match: re.Match[str]) -> str:
            marker = next((item for item in markers if item not in occupied), None)
            if marker is None:
                return match.group()
            occupied.add(marker)
            protected[marker] = match.group()
            return marker

        shielded = self._MILLION_COMMA.sub(protect, text)
        normalized = super().__call__(shielded)
        return normalized.translate(
            {ord(marker): original for marker, original in protected.items()}
        )

    @classmethod
    def _parse_compact_cardinal(cls, word: str) -> int | None:
        """Parse Italian closed compounds through 999,999,999."""
        if word in cls._UNDER_THOUSAND:
            return cls._UNDER_THOUSAND[word]
        if word.startswith("mille"):
            suffix = word[len("mille") :]
            remainder = 0 if not suffix else cls._UNDER_THOUSAND.get(suffix)
            return None if remainder is None else 1000 + remainder
        for marker in ("mila",):
            position = word.find(marker)
            if position <= 0:
                continue
            coefficient = cls._UNDER_THOUSAND.get(word[:position])
            suffix = word[position + len(marker) :]
            remainder = 0 if not suffix else cls._UNDER_THOUSAND.get(suffix)
            if coefficient is not None and coefficient >= 2 and remainder is not None:
                return coefficient * 1000 + remainder
        return None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        word = words[start]
        if start + 1 < len(words) and words[start + 1] in {"milione", "milioni"}:
            # ``un`` is the required apocopated form before a masculine
            # singular scale noun; keep it contextual so the article is safe.
            coefficient = 1 if word == "un" else cls._UNDER_THOUSAND.get(word)
            if coefficient is None or coefficient < 1:
                return None
            if (words[start + 1] == "milione") != (coefficient == 1):
                return None
            value = coefficient * 1_000_000
            end = start + 2
            # Italian joins a non-round million value to its residual with
            # ``e``. Do not consume the conjunction unless it introduces a
            # complete, validated cardinal below one million.
            if end < len(words) and words[end] == "e":
                if end + 1 >= len(words):
                    return None
                residual = cls._parse_compact_cardinal(words[end + 1])
                if residual is None or not 0 < residual < 1_000_000:
                    return None
                value += residual
                end += 2
            return (value, end) if value <= cls.max_value else None

        compact_value = cls._parse_compact_cardinal(word)
        if compact_value is not None:
            return compact_value, start + 1
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS or word.startswith("mille") or "mila" in word
