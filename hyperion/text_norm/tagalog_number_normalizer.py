"""Filipino/Tagalog native cardinal integers.

References:
https://elon.io/grammar/filipino/numbers/counting-and-quantity/native-cardinal-numbers
https://learningtagalog.com/grammar/other_describing_words/expressing_quantity_or_distribution/cardinal_numbers.html
https://www.unicode.org/cldr/charts/47/verify/numbers/fil.html
https://cc2.pinhok.com/cdn/kbpdf/english/tagalog/numbers-in-tagalog.pdf
https://zorc.net/RDZorc/TAGALOG/Schachter-Otanes_1972_Tagalog%20Reference%20Grammar.pdf
https://www.bsp.gov.ph/Coins%20and%20Notes/Educational%20Campaign/Philippine%20Currency%20Guide.pdf
https://fsi-languages.yojik.eu/languages/oldfsi/languages/Tagalog/Headstart/headstart%20for%20the%20philippines.pdf
https://elon.io/grammar/filipino/numbers/counting-and-quantity/fractions-decimals-and-percentages
https://www.rcsdk12.org/cms/lib/NY01001156/Centricity/Domain/4194/intermediate_level_6-8_math_tagalog-12p.pdf
https://docs.steinhardt.nyu.edu/pdfs/metrocenter/atn293/elemath/elementary_math_3-5_tagalog.pdf
https://tl.eferrit.com/paggamit-ng-mga-mahahalagang-numero-sa-tumpak-na-pagsukat/
https://www.abs.gov.au/articles/cultural-diversity-australia
https://unicode.org/cldr/charts/49/summary/fil.html
https://education.nsw.gov.au/content/dam/main-education/teaching-and-learning/curriculum/multicultural-education/eald/eald-bilingual-dictionary-filipino.pdf
https://www.legislation.gov.au/C1965A00095/2016-10-21/2016-10-21/text/original/epub/OEBPS/document_1/document_1.html
https://www.stats.govt.nz/infographics/detailed-ethnicity-infographics-from-2023-census/people-of-asian-ethnicities-living-in-aotearoa-new-zealand/
https://www.rbnz.govt.nz/statistics/series/reserve-bank/bank-notes-in-the-hands-of-the-public
https://www.agc.gov.bn/AGC%20Images/LOB/Order/ABC/C/Currency%20and%20Monetary%20Order%2C%202004.pdf

Uses contemporary native cardinal forms through 999,999,999,999. This emits
standalone numerals and uses linkers only where they belong inside compounds.
Scientific percentages append the sourced ``porsiyento`` term to the scientific
reading without evaluating the exponent; currency-attached combinations remain
unchanged.
Explicit PHP/Philippine peso amounts also support comma grouping and up to two
decimal digits, rendered as piso and sentimo without rounding.
Explicit AED and SAR amounts use the Tagalog currency names and minor-unit
forms ``UAE dirham``/``fils`` and ``riyal ng Saudi Arabia``/``halala``.
Explicit AUD/A$ amounts use CLDR Filipino ``dolyar ng Australya`` and
``sentimo`` for Australian cents.
Explicit NZD/NZ$ amounts use CLDR Filipino ``dolyar ng New Zealand`` and
``sentimo`` for New Zealand cents.
Explicit BND/B$ amounts use CLDR Filipino ``dolyar ng Brunei`` and
``sentimo`` for Brunei cents. Bare ``$`` remains unchanged because it is
ambiguous.
Scientific notation is read as a coefficient multiplied by ten to the
specified power; the exponent is spoken and never evaluated.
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


class TagalogDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Filipino cardinals and supported numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_NUMBER = (
        r"\p{Nd}+(?:\.\p{Nd}+)?"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:(?:PHP|₱|P|CAD|Can\$|C\$|"
        rf"USD|US\$|SGD|S\$|HKD|HK\$|AUD|A\$|NZD|NZ\$|BND|B\$|AED|SAR|د\.إ)"
        rf"\s*[+\-−]?\s*{_SCIENTIFIC_NUMBER}[%％]|"
        rf"[+\-−]?{_SCIENTIFIC_NUMBER}\s*(?:PHP|₱|CAD|USD|SGD|HKD|AUD|NZD|BND|AED|SAR)"
        r"[%％]|"
        rf"[+\-−]?{_SCIENTIFIC_NUMBER}[%％]\s*(?:PHP|₱|CAD|USD|SGD|HKD|AUD|NZD|BND|AED|SAR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ones = (
        "sero",
        "isa",
        "dalawa",
        "tatlo",
        "apat",
        "lima",
        "anim",
        "pito",
        "walo",
        "siyam",
    )
    _teens = (
        "sampu",
        "labing-isa",
        "labindalawa",
        "labintatlo",
        "labing-apat",
        "labinlima",
        "labing-anim",
        "labimpito",
        "labingwalo",
        "labinsiyam",
    )
    _tens = (
        "",
        "",
        "dalawampu",
        "tatlumpu",
        "apatnapu",
        "limampu",
        "animnapu",
        "pitumpu",
        "walumpu",
        "siyamnapu",
    )
    _scales = ("", "libo", "milyon", "bilyon")
    _PHP_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)" r"(?:\.\p{Nd}{1,2})?"
    _PHP_SCALE_TEXT = r"milyong?|bilyong?"
    _PHP_SCALE_CANDIDATE_TEXT = r"(?:milyong?|bilyong?|millions?|billions?)"
    _PHP_SCALED_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>PHP|₱|P)\s*"
        rf"(?P<prefix_amount>\p{{Nd}}+(?:\.\p{{Nd}}+)?)\s*"
        rf"(?P<prefix_scale>{_PHP_SCALE_TEXT})|"
        rf"(?P<suffix_amount>\p{{Nd}}+(?:\.\p{{Nd}}+)?)\s*"
        rf"(?P<suffix_scale>{_PHP_SCALE_TEXT})\s*(?P<suffix>PHP|₱))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_SCALED_PHP_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"[+\-−]?(?:(?:PHP|₱|P)\s*\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*"
        rf"\s*{_PHP_SCALE_CANDIDATE_TEXT}|\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*"
        rf"\s*{_PHP_SCALE_CANDIDATE_TEXT}\s*(?:PHP|₱))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _PHP_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>PHP|₱|P)\s*(?P<prefix_amount>{_PHP_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_PHP_NUMBER_TEXT})\s*(?P<suffix>PHP|₱))"
        rf"(?!\s*{_PHP_SCALE_CANDIDATE_TEXT})"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_PHP_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:PHP|₱|P)\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:PHP|₱)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _CAD_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)" r"(?:\.\p{Nd}{1,2})?"
    _CAD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>CAD|Can\$|C\$)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>CAD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _USD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>USD|US\$)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>USD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _SGD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>SGD|S\$)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>SGD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _HKD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>HKD|HK\$)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>HKD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _AUD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>AUD|A\$)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>AUD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _NZD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>NZD|NZ\$)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>NZD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _BND_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>BND|B\$)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>BND))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _AED_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>AED|د\.إ)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>AED))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _SAR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:(?P<prefix>SAR)\s*"
        rf"(?P<prefix_amount>{_CAD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CAD_NUMBER_TEXT})\s*(?P<suffix>SAR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_REGIONAL_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?P<sign>[+\-−]?)(?:(?:AED|SAR|د\.إ)\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:AED|SAR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CAD_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:CAD|Can\$|C\$)\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*CAD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_USD_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:USD|US\$)\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*USD))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_REGIONAL_DOLLAR_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:(?P<sign>[+\-−]?)(?:(?:SGD|S\$|HKD|HK\$|AUD|A\$|NZD|NZ\$|BND|B\$)\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?:SGD|HKD|AUD|NZD|BND)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"\p{Nd}+(?:[.,]\p{Nd}+)?\s+[+\-−]\s*\p{Nd}+"
        r"(?:[.,]\p{Nd}+)?(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    def __call__(self, text: str) -> str:
        """Convert supported Tagalog numeric expressions in text.

        Args:
            text: Text containing cardinals, scientific notation, decimals,
                percentages, or PHP amounts.

        Returns:
            Text with supported Filipino numeric expressions spelled out.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_cad_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_regional_dollar_amounts(text)
        text = self._replace_bnd_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = self._replace_positive_expressions(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="punto",
            negative_word="negatibong",
            percent_words=" porsiyento",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_php_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse comma-grouped, period-decimal peso notation exactly."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        if decimal_mark and len(fraction_text) not in {1, 2}:
            return None
        groups = integer_text.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit != ","
            )
            fraction = (
                "".join(str(unicodedata.decimal(digit)) for digit in fraction_text)
                if decimal_mark
                else None
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits[0] == "0":
            return None
        value = int(integer_digits)
        return (value, fraction) if value <= cls.max_value else None

    @classmethod
    def _is_supported_php_amount(cls, token: str) -> bool:
        """Check a marked peso amount against the supported syntax."""
        match = cls._PHP_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_php_amount(amount) is not None

    @classmethod
    def _parse_php_scaled_amount(
        cls, amount: str, scale: int
    ) -> tuple[int, int] | None:
        """Return exact whole-peso and centavo values for a scaled amount."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        if len(integer_text) > 1 and integer_text.startswith("0"):
            return None
        if decimal_mark and not fraction_text:
            return None
        fraction_text = fraction_text.rstrip("0")
        max_integer_digits = len(str(cls.max_value // scale))
        max_fraction_digits = len(str(scale)) - 1 + 2
        if (
            len(integer_text) > max_integer_digits
            or len(fraction_text) > max_fraction_digits
        ):
            return None
        try:
            digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text + fraction_text
            )
            numerator = int(digits) * scale * 100
        except (TypeError, ValueError):
            return None
        denominator = 10 ** len(fraction_text) if decimal_mark else 1
        if numerator % denominator:
            return None
        value, centavos = divmod(numerator // denominator, 100)
        if value > cls.max_value:
            return None
        return value, centavos

    @classmethod
    def _is_supported_scaled_php_amount(cls, token: str) -> bool:
        """Validate an explicit PHP amount written with a million/billion scale."""
        match = cls._PHP_SCALED_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        scale_name = match.group("prefix_scale") or match.group("suffix_scale")
        scale = 1_000_000 if scale_name.lower().startswith("milyon") else 1_000_000_000
        return cls._parse_php_scaled_amount(amount, scale) is not None

    def _replace_scaled_php_amounts(self, text: str) -> str:
        """Expand explicit peso amounts expressed with Tagalog scale words."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scaled_php_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            scale_name = match.group("prefix_scale") or match.group("suffix_scale")
            scale = (
                1_000_000 if scale_name.lower().startswith("milyon") else 1_000_000_000
            )
            value, centavos = self._parse_php_scaled_amount(amount, scale)
            expanded_amount = f"{value}.{centavos:02d}"
            return self._render_php_amount(expanded_amount, match.group("sign") or "")

        return self._PHP_SCALED_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_cad_amount(cls, token: str) -> bool:
        """Check explicit Canadian dollar amounts with exact cent precision."""
        match = cls._CAD_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_php_amount(amount) is not None

    @classmethod
    def _is_supported_usd_amount(cls, token: str) -> bool:
        """Check explicit USD amounts with the same exact cent parser."""
        match = cls._USD_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_php_amount(amount) is not None

    @classmethod
    def _is_supported_regional_dollar_amount(cls, token: str) -> bool:
        """Check explicit SGD or HKD amounts using exact cent precision."""
        for pattern in (
            cls._SGD_AMOUNT_PATTERN,
            cls._HKD_AMOUNT_PATTERN,
            cls._AUD_AMOUNT_PATTERN,
            cls._NZD_AMOUNT_PATTERN,
            cls._BND_AMOUNT_PATTERN,
        ):
            match = pattern.fullmatch(token)
            if match is not None:
                amount = match.group("prefix_amount") or match.group("suffix_amount")
                return cls._parse_php_amount(amount) is not None
        return False

    @classmethod
    def _is_supported_regional_currency_amount(cls, token: str) -> bool:
        """Check explicit AED and SAR amounts using exact minor-unit precision."""
        for pattern in (cls._AED_AMOUNT_PATTERN, cls._SAR_AMOUNT_PATTERN):
            match = pattern.fullmatch(token)
            if match is not None:
                amount = match.group("prefix_amount") or match.group("suffix_amount")
                return cls._parse_php_amount(amount) is not None
        return False

    def _replace_cad_amounts(self, text: str) -> str:
        """Render explicitly marked Canadian dollar amounts in Tagalog."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_cad_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_php_amount(amount)
            return self._render_dollar_amount(
                value, fraction, match.group("sign") or "", "Canada"
            )

        return self._CAD_AMOUNT_PATTERN.sub(replace, text)

    def _replace_usd_amounts(self, text: str) -> str:
        """Render USD with the distinct Tagalog name for United States dollars."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_usd_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            value, fraction = self._parse_php_amount(amount)
            return self._render_dollar_amount(
                value, fraction, match.group("sign") or "", "Estados Unidos"
            )

        return self._USD_AMOUNT_PATTERN.sub(replace, text)

    def _replace_regional_dollar_amounts(self, text: str) -> str:
        """Render explicit SGD and HKD amounts in Tagalog."""
        for pattern, country in (
            (self._SGD_AMOUNT_PATTERN, "Singapore"),
            (self._HKD_AMOUNT_PATTERN, "Hong Kong"),
            (self._AUD_AMOUNT_PATTERN, "Australya"),
            (self._NZD_AMOUNT_PATTERN, "New Zealand"),
        ):

            def replace(match: regex.Match[str], country: str = country) -> str:
                amount = match.group("prefix_amount") or match.group("suffix_amount")
                parsed = self._parse_php_amount(amount)
                if parsed is None:
                    return match.group()
                value, fraction = parsed
                return self._render_dollar_amount(
                    value, fraction, match.group("sign") or "", country
                )

            text = pattern.sub(replace, text)
        return text

    def _replace_bnd_amounts(self, text: str) -> str:
        """Render explicitly marked Brunei-dollar amounts in Tagalog."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_php_amount(amount)
            if parsed is None:
                return match.group()
            value, fraction = parsed
            return self._render_dollar_amount(
                value, fraction, match.group("sign") or "", "Brunei"
            )

        return self._BND_AMOUNT_PATTERN.sub(replace, text)

    def _replace_regional_currency_amounts(self, text: str) -> str:
        """Render explicit UAE-dirham and Saudi-riyal amounts in Tagalog."""
        for pattern, major, minor in (
            (self._AED_AMOUNT_PATTERN, "UAE dirham", "fils"),
            (self._SAR_AMOUNT_PATTERN, "riyal ng Saudi Arabia", "halala"),
        ):

            def replace(
                match: regex.Match[str],
                major: str = major,
                minor: str = minor,
            ) -> str:
                amount = match.group("prefix_amount") or match.group("suffix_amount")
                parsed = self._parse_php_amount(amount)
                if parsed is None:
                    return match.group()
                value, fraction = parsed
                cents = int(fraction.ljust(2, "0")) if fraction else 0
                parts = [f"{self._link_currency_count(self._spell(value))} {major}"]
                if cents:
                    minor_form = minor
                    if minor == "halala" and cents != 1:
                        minor_form = "halalas"
                    parts.append(
                        f"{self._link_currency_count(self._spell(cents))} {minor_form}"
                    )
                words = " at ".join(parts)
                sign = match.group("sign") or ""
                if sign in {"-", "−"}:
                    return f"negatibong {words}"
                return f"positibong {words}" if sign == "+" else words

            text = pattern.sub(replace, text)
        return text

    def _render_dollar_amount(
        self, value: int, fraction: str | None, sign: str, country: str
    ) -> str:
        """Render a country-identified dollar amount using Tagalog forms."""
        cents = int(fraction.ljust(2, "0")) if fraction else 0
        parts = []
        # Keep the country-qualified major unit even for subunit-only values.
        # Otherwise CAD and USD both collapse to the same unqualified
        # ``sentimo`` phrase and their explicit currency identifier is lost.
        parts.append(
            f"{self._link_currency_count(self._spell(value))} dolyar ng {country}"
        )
        if cents:
            parts.append(f"{self._link_currency_count(self._spell(cents))} sentimo")
        words = " at ".join(parts)
        if sign in {"-", "−"}:
            return f"negatibong {words}"
        return f"positibong {words}" if sign == "+" else words

    def _link_currency_count(self, phrase: str) -> str:
        """Apply the Tagalog linker before a currency noun."""
        if phrase.endswith(("a", "e", "i", "o", "u")):
            return phrase + "ng"
        if phrase.endswith("n"):
            return phrase + "g"
        return phrase + " na"

    def _render_php_amount(self, amount: str, sign: str) -> str:
        """Render pesos and centavos as piso and sentimo without rounding."""
        value, fraction = self._parse_php_amount(amount)
        centavos = int(fraction.ljust(2, "0")) if fraction is not None else 0

        if value == 1:
            major = "piso"
        else:
            major = f"{self._link_currency_count(self._spell(value))} piso"

        minor = (
            f"{self._link_currency_count(self._spell(centavos))} sentimo"
            if centavos
            else ""
        )
        words = " at ".join(part for part in (major, minor) if part)
        if sign in {"-", "−"}:
            return f"negatibong {words}"
        return f"positibong {words}" if sign == "+" else words

    def _replace_php_amounts(self, text: str) -> str:
        """Render explicit peso code and symbol expressions."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_php_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            return self._render_php_amount(amount, match.group("sign") or "")

        return self._PHP_AMOUNT_PATTERN.sub(replace, text)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Convert supported peso values and shield unsupported expressions."""
        text = self._replace_scaled_php_amounts(text)
        text = self._replace_php_amounts(text)
        text = self._replace_cad_amounts(text)
        text = self._replace_usd_amounts(text)
        text = self._replace_regional_dollar_amounts(text)
        text = self._replace_bnd_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
                rf"{self._UNSUPPORTED_SCALED_PHP_PATTERN.pattern}|"
                rf"{self._UNSUPPORTED_PHP_PATTERN.pattern}|"
                rf"{self._UNSUPPORTED_CAD_PATTERN.pattern}|"
                rf"{self._UNSUPPORTED_USD_PATTERN.pattern}|"
                rf"{self._UNSUPPORTED_REGIONAL_DOLLAR_PATTERN.pattern}|"
                rf"{self._UNSUPPORTED_REGIONAL_CURRENCY_PATTERN.pattern}|"
                rf"{self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
                flags=self._ARITHMETIC_CANDIDATE_PATTERN.flags
                | self._UNSUPPORTED_SCALED_PHP_PATTERN.flags
                | self._UNSUPPORTED_PHP_PATTERN.flags
                | self._UNSUPPORTED_CAD_PATTERN.flags
                | self._UNSUPPORTED_USD_PATTERN.flags
                | self._UNSUPPORTED_REGIONAL_DOLLAR_PATTERN.flags
                | self._UNSUPPORTED_REGIONAL_CURRENCY_PATTERN.flags
                | self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        if cls._is_supported_php_amount(token):
            return True
        if cls._is_supported_cad_amount(token):
            return True
        if cls._is_supported_usd_amount(token):
            return True
        if cls._is_supported_regional_dollar_amount(token):
            return True
        if cls._is_supported_regional_currency_amount(token):
            return True
        if cls._is_supported_scientific_percentage(token):
            return True
        if (
            BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=".", max_value=cls.max_value
            )
            is not None
        ):
            return True
        if token.startswith("+"):
            return BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token[1:],
                max_value=cls.max_value,
                decimal_separators=(".",),
                grouping_separators=(",",),
                ambiguous_three_digit_fraction=False,
            )
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token.strip())
        if match is None:
            return False
        parts = BaseNumberNormalizer._parse_scientific_components(
            match.group("number"), decimal_separator=".", max_value=cls.max_value
        )
        return parts is not None and not (
            len(parts[1]) > 1 and parts[1].startswith("0")
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render Tagalog scientific percentages without evaluating exponents."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_scientific_percentage(token):
                return token
            scientific = regex.fullmatch(
                rf"[+\-−]?{self._SCIENTIFIC_NUMBER}", match.group("number")
            )
            if scientific is None:
                return token
            return f"{self._replace_scientific(scientific)} porsiyento"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_positive_expressions(cls, text: str) -> str:
        """Render explicit positive Tagalog cardinals, decimals, and percents."""
        pattern = regex.compile(
            r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−\p{Sc}\p{Sm}])"
            r"\+(?P<number>(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
            r"(?:\.\p{Nd}+)?)"
            r"(?P<percent>[ \u00a0\u202f]*[%％])?"
            r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−\p{Sc}\p{Sm}]|[.,]\p{Nd})"
        )

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            percent = match.group("percent") or ""
            token = number + percent
            if not cls._is_supported_numeric_expression(token):
                return match.group()
            spoken = BaseNumberNormalizer._replace_decimal_percent_expressions(
                token,
                cls()._spell,
                max_value=cls.max_value,
                decimal_separator=".",
                negative_word="negatibong",
                positive_word="positibong",
                decimal_word="punto",
                percent_words=" porsiyento",
                grouping_separators=(",",),
                fractional_reading="digits",
                ambiguous_three_digit_fraction=False,
            )
            return "positibong " + spoken

        return pattern.sub(replace, text)

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation as a coefficient times a power of ten."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            match.group(), decimal_separator=".", max_value=self.max_value
        )
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent_digits = parts
        words = self._spell(int(integer))
        if fraction:
            words += " punto " + " ".join(self._ones[int(digit)] for digit in fraction)
        if sign in {"-", "−"}:
            words = "negatibong " + words
        elif sign == "+":
            words = "positibong " + words

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "negatibong " + exponent
        elif exponent_sign == "+":
            exponent = "positibong " + exponent
        return f"{words} pinarami ng sampu sa kapangyarihan ng {exponent}"

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 10:
            return self._ones[value]
        if value < 20:
            return self._teens[value - 10]
        tens, ones = divmod(value, 10)
        if not ones:
            return self._tens[tens]
        return self._tens[tens] + "'t " + self._ones[ones]

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        hundreds, remainder = divmod(value, 100)
        if hundreds == 1:
            prefix = "isang daan"
        elif hundreds in (2, 3, 5, 7, 8):
            prefix = self._ones[hundreds] + "ng daan"
        else:
            prefix = self._ones[hundreds] + " na raan"
        return (
            prefix
            if not remainder
            else prefix + " at " + self._under_hundred(remainder)
        )

    def _linked(self, value: int) -> str:
        words = self._under_thousand(value)
        if words.endswith(("a", "e", "i", "o", "u")):
            return words + "ng"
        if words.endswith("n"):
            return words + "g"
        return words + " na"

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        chunks = []
        while value:
            chunks.append(value % 1000)
            value //= 1000
        words = []
        for index in range(len(chunks) - 1, -1, -1):
            chunk = chunks[index]
            if not chunk:
                continue
            if index:
                phrase = "isang" if chunk == 1 else self._linked(chunk)
                words.extend((phrase, self._scales[index]))
            else:
                words.append(self._under_thousand(chunk))
        return " ".join(words)


class TagalogWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced native Tagalog cardinal phrases to digits.

    The parser accepts contemporary native cardinals from zero through
    999,999,999,999. It recognizes noun-linker forms within numerals and
    preserves supported-looking spans when they are adjacent to unsupported
    currency, decimal, or fractional markers. Spanish-derived forms used for
    clock time and prices are outside this parser.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words renderer.
        max_value: Largest supported cardinal integer.
        _WORD_PATTERN: Tokenizer retaining apostrophes and hyphens inside words.
    """

    digits_to_words_normalizer_class = TagalogDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["sero"])
    max_value = TagalogDigitsToWordsNumberNormalizer.max_value
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:[-'’][\p{L}\p{M}]+)*")

    _small = {
        "sero": 0,
        "isa": 1,
        "isang": 1,
        "dalawa": 2,
        "dalawang": 2,
        "tatlo": 3,
        "tatlong": 3,
        "apat": 4,
        "lima": 5,
        "limang": 5,
        "anim": 6,
        "pito": 7,
        "pitong": 7,
        "walo": 8,
        "walong": 8,
        "siyam": 9,
    }
    _teens = {
        "sampu": 10,
        "labing-isa": 11,
        "labindalawa": 12,
        "labing-dalawa": 12,
        "labintatlo": 13,
        "labing-tatlo": 13,
        "labing-apat": 14,
        "labinlima": 15,
        "labing-lima": 15,
        "labing-anim": 16,
        "labimpito": 17,
        "labing-pito": 17,
        "labingwalo": 18,
        "labing-walo": 18,
        "labinsiyam": 19,
        "labing-siyam": 19,
    }
    _tens = {
        "dalawampu": 20,
        "tatlumpu": 30,
        "apatnapu": 40,
        "limampu": 50,
        "animnapu": 60,
        "pitumpu": 70,
        "walumpu": 80,
        "siyamnapu": 90,
    }
    _hundreds = {
        ("sandaan",): 100,
        ("isang", "daan"): 100,
        ("dalawang", "daan"): 200,
        ("tatlong", "daan"): 300,
        ("apat", "na", "daan"): 400,
        ("apat", "na", "raan"): 400,
        ("limang", "daan"): 500,
        ("anim", "na", "daan"): 600,
        ("anim", "na", "raan"): 600,
        ("pitong", "daan"): 700,
        ("walong", "daan"): 800,
        ("siyam", "na", "daan"): 900,
        ("siyam", "na", "raan"): 900,
        # Before a scale noun, the final ``daan/raan`` takes the linker ``-g``.
        ("isang", "daang"): 100,
        ("dalawang", "daang"): 200,
        ("tatlong", "daang"): 300,
        ("apat", "na", "daang"): 400,
        ("apat", "na", "raang"): 400,
        ("limang", "daang"): 500,
        ("anim", "na", "daang"): 600,
        ("anim", "na", "raang"): 600,
        ("pitong", "daang"): 700,
        ("walong", "daang"): 800,
        ("siyam", "na", "daang"): 900,
        ("siyam", "na", "raang"): 900,
    }
    _scales = {
        "libo": 1_000,
        # Pinhok's independently published number table gives 1,001 as
        # ``isang libo't-isa``; ``'t`` contracts the linker ``at``.
        "libo't": 1_000,
        "milyon": 1_000_000,
        "bilyon": 1_000_000_000,
    }
    _linked_scales = {
        # The number's final linker attaches to the scale noun before its
        # counted noun: libo + -ng, milyon/bilyon + -g.
        "libong": 1_000,
        "milyong": 1_000_000,
        "bilyong": 1_000_000_000,
    }
    _context_words = {
        "piso",
        "pesos",
        "sentimo",
        "dolyar",
        "dollar",
        "uae",
        "dirham",
        "fils",
        "riyal",
        "halala",
        "halalas",
        "saudi",
        "arabia",
        "punto",
        "bahagdan",
        "porsiyento",
        "porsyento",
        "kalahati",
        "kapat",
        "sangkapat",
        "minus",
        "negatibo",
        "negatibong",
        "alas",
        "ika",
        "enero",
        "pebrero",
        "marso",
        "abril",
        "mayo",
        "hunyo",
        "hulyo",
        "agosto",
        "setyembre",
        "oktubre",
        "nobyembre",
        "disyembre",
    }

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        return super()._normalize_word(word).replace("’", "'")

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        linked_base = word[:-2] if word.endswith("ng") else None
        return (
            word in cls._small
            or word in cls._teens
            or linked_base in cls._teens
            or word.rstrip("'") in cls._tens
            or linked_base in cls._tens
            or word.endswith("'t")
            and word[:-2] in cls._tens
            or word in cls._scales
            or word in cls._linked_scales
            or word == "sanlibo"
            or word in cls._context_words
            or word in {"daang", "raang", "raan", "daan"}
        )

    @classmethod
    def _parse_below_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._small:
            return cls._small[word], start + 1
        if word in cls._teens:
            return cls._teens[word], start + 1
        if word.endswith("ng") and word[:-2] in cls._teens:
            return cls._teens[word[:-2]], start + 1
        if word.endswith("ng") and word[:-2] in cls._tens:
            return cls._tens[word[:-2]], start + 1

        tens = word[:-2] if word.endswith("'t") else word.rstrip("'")
        if tens not in cls._tens:
            return None
        # Exact tens may be written with a terminal apostrophe in some tables.
        if word == tens or (word.endswith("'") and not word.endswith("'t")):
            return cls._tens[tens], start + 1

        # The productive unit form contracts at to 't: dalawampu't isa.
        if word.endswith("'t") and start + 1 < len(words):
            unit = cls._small.get(words[start + 1])
            if unit is not None and 1 <= unit <= 9:
                return cls._tens[tens] + unit, start + 2
        # Also accept the fully written at construction attested by the
        # grammar description as the source of the contraction.
        if start + 2 < len(words) and words[start + 1] == "at":
            unit = cls._small.get(words[start + 2])
            if unit is not None and 1 <= unit <= 9:
                return cls._tens[tens] + unit, start + 3
        return None

    @classmethod
    def _parse_below_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        for phrase, value in sorted(
            cls._hundreds.items(), key=lambda item: -len(item[0])
        ):
            if words[start : start + len(phrase)] == list(phrase):
                end = start + len(phrase)
                if end < len(words) and words[end] == "daang":
                    end += 1
                if end < len(words) and words[end] == "at":
                    remainder = cls._parse_below_hundred(words, end + 1)
                    if remainder is None:
                        return None
                    return value + remainder[0], remainder[1]
                return value, end

        # The reverse renderer forms a 400/600/etc. numeral as “apat na raan”;
        # common sourced alternatives also use “apat na daan”.
        number = cls._parse_below_hundred(words, start)
        if number is None:
            return None
        value, end = number
        if value < 100:
            return value, end
        return None

    @classmethod
    def _unsupported_following_context(cls, words: list[str], end: int) -> bool:
        if end < len(words) and words[end] in cls._context_words:
            return True
        if (
            end + 1 < len(words)
            and words[end] == "at"
            and words[end + 1] in cls._context_words
        ):
            return True
        return (
            end + 1 < len(words)
            and words[end] == "na"
            and words[end + 1] in cls._context_words
        )

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Reject a cardinal immediately preceded by unsupported context.

        Args:
            text: Original input text.
            matches: Original word-token matches with source offsets.
            words: Normalized word tokens.
            start: First token index of the candidate number.
            end: Exclusive token index after the candidate number.

        Returns:
            Whether the number span is safe to normalize.
        """
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if start == 0:
            return True
        gap = text[matches[start - 1].end() : matches[start].start()]
        if not cls._is_joinable_gap(gap):
            return True
        previous = cls._normalize_word(matches[start - 1].group())
        return previous not in cls._context_words

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or words[start] in cls._context_words:
            return None
        # ``sanlibo`` is an independently attested lexical cardinal variant
        # of ``isang libo``. Keep it as a whole-number form; the sources do not
        # establish its composition with following remainders here.
        if words[start] == "sanlibo":
            return 1_000, start + 1

        total = 0
        cursor = start
        last_scale = float("inf")
        parsed_scale = False
        while cursor < len(words):
            coefficient = cls._parse_below_thousand(words, cursor)
            if coefficient is None:
                break
            count, after_count = coefficient
            scale_at = after_count
            if scale_at < len(words) and words[scale_at] == "na":
                final_word = words[after_count - 1]
                if final_word[-1:] in "aeioun":
                    return None
                scale_at += 1
            linked_scale = (
                scale_at < len(words) and words[scale_at] in cls._linked_scales
            )
            if linked_scale:
                scale = cls._linked_scales[words[scale_at]]
                inline_remainder = 0
                # A linker-bearing scale modifies a following ordinary word.
                # Do not accept it as a bare scale or absorb another number
                # without an independently established composition form.
                if (
                    scale_at + 1 >= len(words)
                    or words[scale_at + 1] in cls._context_words
                    or cls._is_number_word(words[scale_at + 1])
                    or words[scale_at + 1] in {"at", "na"}
                ):
                    return None
            elif scale_at >= len(words) or words[scale_at] not in cls._scales:
                if (
                    scale_at < len(words)
                    and words[scale_at] == "libo't-isa"
                    and count == 1
                    and words[after_count - 1] == "isang"
                ):
                    # The cited Pinhok table writes exactly 1,001 as
                    # ``isang libo't-isa``. Its tokenizer keeps the hyphenated
                    # linker and unit in one token.
                    scale = 1_000
                    inline_remainder = 1
                else:
                    break
            else:
                scale = cls._scales[words[scale_at]]
                inline_remainder = 0
            if scale_at == after_count and not words[after_count - 1].endswith(
                ("ng", "g")
            ):
                return None
            if scale >= last_scale or count == 0 or count >= 1_000:
                return None
            total += count * scale
            total += inline_remainder
            if total > cls.max_value:
                return None
            if linked_scale:
                if cls._unsupported_following_context(words, scale_at + 1):
                    return None
                return total, scale_at + 1
            last_scale = scale
            cursor = scale_at + 1
            parsed_scale = True

        if parsed_scale:
            remainder = cls._parse_below_thousand(words, cursor)
            if remainder is not None:
                total += remainder[0]
                cursor = remainder[1]
            elif cursor < len(words) and cls._is_number_word(words[cursor]):
                return None
            if total > cls.max_value or cls._unsupported_following_context(
                words, cursor
            ):
                return None
            return total, cursor

        parsed = cls._parse_below_thousand(words, start)
        if parsed is None or cls._unsupported_following_context(words, parsed[1]):
            return None
        return parsed
