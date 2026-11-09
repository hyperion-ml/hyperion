"""Urdu cardinal and numeric-expression normalization.

Urdu decimal readings use ``اعشاریہ`` and read fractional digits separately;
negative values use ``منفی`` and percentages use ``فیصد``. Explicit PKR/INR
codes, the INR symbol, and number-plus-rupee phrases are rendered with Urdu
rupee/paisa wording. Explicit AED amounts use the CLDR Urdu currency name and
the UAE dirham's 100-fils subdivision.
Explicit BDT whole-unit amounts use CLDR's Urdu currency name. The distinct
Bangladeshi taka sign is accepted as an unambiguous BDT identifier. Fractional
BDT amounts use the Urdu-attested name ``پویشہ`` for poisha, with 100 poisha to
the taka; the exact minor-unit amount is rendered without rounding.
Currency fractions follow the attested price examples cited below; ambiguous
shared rupee symbols and unsupported currency forms remain unchanged.

References:
https://www.sbp.org.pk/our-operations/rupay-ko-pehchano
https://www.urdupod101.com/lesson/learn-urdu-in-three-minutes-9-currency
https://products.innovativelanguage.com/books/findaway_PDFs/Urdu/urdu_ugs_kobo_audiobook.pdf
https://www.urducouncil.nic.in/sites/default/files/2024-07/0462-%20Introductory%20Urdu%20Vol.2.1.pdf
https://unicode.org/cldr/charts/45/summary/ur.html
https://www.bb.org.bd/pub/special/adcodelist_extsector.pdf
https://www.benjamins.com/catalog/aral.23061.hos
https://u.ae/en/information-and-services/finance-and-investment/the-uae-national-currency
https://unicode.org/cldr/charts/49/summary/ur.html
https://www.qcb.gov.qa/LegislationFilesLaws/%D8%A7%D9%84%D9%86%D8%B5%20%D8%A7%D9%84%D8%A5%D9%86%D8%AC%D9%84%D9%8A%D8%B2%D9%8A%20%D8%A7%D9%84%D9%85%D8%B9%D8%AA%D9%85%D8%AF%20%D9%84%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D8%B1%D9%82%D9%85%2013%20%D9%84%D8%B3%D9%86%D8%A9%202012%20%D8%A8%D8%A5%D8%B5%D8%AF%D8%A7%D8%B1%20%D9%82%D8%A7%D9%86%D9%88%D9%86%20%D9%85%D8%B5%D8%B1%D9%81%20%D9%82%D8%B7%D8%B1%20%D8%A7%D9%84%D9%85%D8%B1%D9%83%D8%B2%D9%8A%20%D9%88%D8%AA%D9%86%D8%B8%D9%8A%D9%85%20%D8%A7%D9%84%D9%85%D8%A4%D8%B3%D8%B3%D8%A7%D8%AA%20%D8%A7%D9%84%D9%85%D8%A7%D9%84%D9%8A%D8%A9.pdf
https://rulebook.sama.gov.sa/sites/default/files/en_net_file_store/SAMA_EN_979_VER1.pdf
https://cbo.gov.om/Pages/Currency.aspx
https://www.fia.com/sites/default/files/pdf_saudi_media_kit-2025-english.pdf
https://www.dab.gov.af/index.php/node/7035
https://theurdudictionary.com/english-urdu/pul
https://www.cle.org.pk/Publication/papers/2014/Text%20Processing%20for%20Urdu%20TTS.pdf
https://www.urdupod101.com/urdu-vocabulary-lists/must-know-math-words-and-phrases
https://systemhealth.rbi.org.in/Scripts/FS_FAQs.aspx_Id%3D136%26fn%3D2753.html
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

_URDU_CARDINALS_0_99 = (
    "صفر",
    "ایک",
    "دو",
    "تین",
    "چار",
    "پانچ",
    "چھہ",
    "سات",
    "آٹھ",
    "نو",
    "دس",
    "گیارہ",
    "بارہ",
    "تیرہ",
    "چودہ",
    "پندرہ",
    "سولہ",
    "سترہ",
    "اٹھارہ",
    "انیس",
    "بیس",
    "اکیس",
    "بائس",
    "تیئیس",
    "چوبیس",
    "پچیس",
    "چھبیس",
    "ستائیس",
    "اٹھائیس",
    "انتیس",
    "تیس",
    "اکتیس",
    "بتیس",
    "تینتیس",
    "چونتیس",
    "پینتیس",
    "چھتیس",
    "سینتیس",
    "اڑتیس",
    "انتالیس",
    "چالیس",
    "اکتالیس",
    "بیالیس",
    "تینتالیس",
    "چوالیس",
    "پینتالیس",
    "چھیالیس",
    "سینتالیس",
    "اڑتالیس",
    "انچاس",
    "پچاس",
    "اکاون",
    "باون",
    "ترپن",
    "چون",
    "پچپن",
    "چھپن",
    "ستاون",
    "اٹھاون",
    "انسٹھ",
    "ساٹھ",
    "اکسٹھ",
    "باسٹھ",
    "ترسٹھ",
    "چوسٹھ",
    "پینسٹھ",
    "چھیاسٹھ",
    "سرسٹھ",
    "اڑسٹھ",
    "انہتر",
    "ستر",
    "اکہتر",
    "بہتر",
    "تہتر",
    "چوہتر",
    "پچہتر",
    "چھہتر",
    "ستہتر",
    "اٹھتر",
    "اناسی",
    "اسی",
    "اکاسی",
    "بیاسی",
    "تراسی",
    "چوراسی",
    "پچاسی",
    "چھیاسی",
    "ستاسی",
    "اٹھاسی",
    "نواسی",
    "نوے",
    "اکانوے",
    "بانوے",
    "ترانوے",
    "چورانوے",
    "پچانوے",
    "چھیانوے",
    "ستانوے",
    "اٹھانوے",
    "ننانوے",
)


class UrduDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Urdu cardinals, decimals, percentages, and marked rupee amounts.

    Attributes:
        max_value: Largest supported value (9 kharab minus one).
    """

    max_value = 999_999_999_999
    _small = _URDU_CARDINALS_0_99
    _digits = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _CURRENCY_AMOUNT_TEXT = (
        r"(?:\p{Nd}{1,3}(?:[,٬]\p{Nd}{3})+|"
        r"\p{Nd}{1,2}(?:[,٬]\p{Nd}{2})*[,٬]\p{Nd}{3}|\p{Nd}+)"
        r"(?:[.٫]\p{Nd}{1,2})?"
    )
    _PKR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix_code>(?i:PKR|INR)|₹)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_CURRENCY_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_CURRENCY_AMOUNT_TEXT})\s*"
        rf"(?P<suffix_code>(?i:PKR|INR)|₹)|"
        rf"(?P<urdu_amount>{_CURRENCY_AMOUNT_TEXT})\s*"
        rf"(?P<urdu_unit>روپیہ|روپے))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%٪]|[.,٫٬]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_URDU_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\s*(?:(?:PKR|INR|Rs\.?|₨|₹)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,٫٬]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,٫٬]\p{Nd}+)*\s*(?:PKR|INR|Rs\.?|₨|₹|روپیہ|روپے))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _AED_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix_code>(?i:AED))\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_CURRENCY_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_CURRENCY_AMOUNT_TEXT})\s*"
        rf"(?P<suffix_code>(?i:AED)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%٪]|[.,٫٬]\p{{Nd}})"
    )
    _UNSUPPORTED_AED_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\s*(?:(?:AED|د\.إ)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,٫٬]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,٫٬]\p{Nd}+)*\s*(?:AED|د\.إ))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _BDT_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix_code>(?i:BDT)|৳)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_CURRENCY_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_CURRENCY_AMOUNT_TEXT})\s*"
        rf"(?P<suffix_code>(?i:BDT)|৳))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%٪]|[.,٫٬]\p{{Nd}})"
    )
    _UNSUPPORTED_BDT_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\s*(?:(?:BDT|৳)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,٫٬]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,٫٬]\p{Nd}+)*\s*(?:BDT|৳))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _REGIONAL_CURRENCIES = {
        # CLDR supplies the Urdu major-unit names. Subunit names and factors
        # are independently sourced in the module references below.
        "QAR": ("قطری ریال", "درہم", 2),
        "SAR": ("سعودی ریال", "ہللہ", 2),
        "OMR": ("عمانی ریال", "بیسا", 3),
        "AFN": ("افغان افغانی", "پول", 2),
        "USD": ("امریکی ڈالر", "سینٹ", 2),
        "KWD": ("کویتی دینار", "فلس", 3),
        "BHD": ("بحرینی دینار", "فلس", 3),
        "GBP": ("برطانوی پاؤنڈ", "پنس", 2),
        "CAD": ("کینیڈین ڈالر", "سینٹ", 2),
        "AUD": ("آسٹریلین ڈالر", "سینٹ", 2),
    }
    _REGIONAL_CURRENCY_ALIASES = {"CA$": "CAD", "A$": "AUD"}
    _REGIONAL_CURRENCY_MARKERS = "|".join(
        regex.escape(marker)
        for marker in sorted(
            (*_REGIONAL_CURRENCIES, *_REGIONAL_CURRENCY_ALIASES),
            key=len,
            reverse=True,
        )
    )
    _REGIONAL_CURRENCY_AMOUNT_TEXT = (
        r"(?:\p{Nd}{1,3}(?:[,٬]\p{Nd}{3})+|"
        r"\p{Nd}{1,2}(?:[,٬]\p{Nd}{2})*[,٬]\p{Nd}{3}|\p{Nd}+)"
        r"(?:[.٫]\p{Nd}{1,3})?"
    )
    _REGIONAL_CURRENCY_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix_code>(?i:{_REGIONAL_CURRENCY_MARKERS}))\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_REGIONAL_CURRENCY_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_REGIONAL_CURRENCY_AMOUNT_TEXT})\s*"
        rf"(?P<suffix_code>(?i:{_REGIONAL_CURRENCY_MARKERS})))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%٪]|[.,٫٬]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_REGIONAL_CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"[+\-−]?\s*(?:(?:{_REGIONAL_CURRENCY_MARKERS})\s*[+\-−]?\s*"
        rf"\p{{Nd}}+(?:[.,٫٬]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,٫٬]\p{{Nd}}+)*\s*(?:{_REGIONAL_CURRENCY_MARKERS}))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])",
        flags=regex.IGNORECASE,
    )
    _DECIMAL_GROUPING = (",", "٬")
    _INDIAN_GROUPED_NUMBER_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign>[\-−]?)(?P<integer>\p{Nd}{1,2}(?:[,٬]\p{Nd}{2})+[,٬]\p{Nd}{3})"
        r"(?P<decimal>[.٫]\p{Nd}+)?(?P<percent>[%％])?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )
    _scales = (
        (100_000_000_000, "کھرب"),
        (1_000_000_000, "ارب"),
        (10_000_000, "کروڑ"),
        (100_000, "لاکھ"),
        (1_000, "ہزار"),
    )

    def __call__(self, text: str) -> str:
        """Expand supported Urdu numeric expressions, preserving other forms.

        Args:
            text: Text containing ASCII, Urdu, or Arabic-Indic digits.

        Returns:
            Text with supported numeric expressions spelled in Urdu.
        """
        text = self._replace_pkr_amounts(text)
        text = self._replace_aed_amounts(text)
        text = self._replace_regional_currency_amounts(text)
        text = self._normalize_south_asian_grouping(text)
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            alternate_decimal_separator="٫",
            decimal_word="اعشاریہ",
            negative_word="منفی",
            percent_words=" فیصد",
            grouping_separators=self._DECIMAL_GROUPING,
            fractional_reading="digits",
            word_separator=" ",
            ambiguous_three_digit_fraction=False,
        )
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _normalize_south_asian_grouping(cls, text: str) -> str:
        """Remove only validated lakh/crore grouping marks before parsing."""
        return cls._INDIAN_GROUPED_NUMBER_PATTERN.sub(
            lambda match: (
                (match.group("sign") or "")
                + match.group("integer").replace(",", "").replace("٬", "")
                + (match.group("decimal") or "")
                + (match.group("percent") or "")
            ),
            text,
        )

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, str | None] | None:
        """Parse a well-grouped PKR amount without rounding its fraction."""
        decimal_positions = [index for index, char in enumerate(amount) if char in ".٫"]
        fraction = None
        integer_text = amount
        if decimal_positions:
            if len(decimal_positions) != 1:
                return None
            index = decimal_positions[0]
            fraction_text = amount[index + 1 :]
            if len(fraction_text) not in {1, 2}:
                return None
            try:
                fraction = "".join(
                    str(unicodedata.decimal(char)) for char in fraction_text
                )
            except (TypeError, ValueError):
                return None
            integer_text = amount[:index]

        grouping_marks = {char for char in integer_text if char in ",٬"}
        if len(grouping_marks) > 1:
            return None
        separator = next(iter(grouping_marks)) if grouping_marks else None
        groups = integer_text.split(separator) if separator else [integer_text]
        if len(groups) > 1:
            western = 1 <= len(groups[0]) <= 3 and all(
                len(group) == 3 for group in groups[1:]
            )
            south_asian = (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            )
            if not (western or south_asian):
                return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for group in groups for char in group
            )
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return None
            value = int(integer_digits)
        except (TypeError, ValueError):
            return None
        if value > cls.max_value:
            return None
        return value, fraction

    @classmethod
    def _parse_regional_currency_amount(
        cls, amount: str, max_fraction_digits: int
    ) -> tuple[int, str | None] | None:
        """Parse explicit regional currency amounts without rounding."""
        parsed = cls._parse_currency_amount(amount)
        if parsed is not None:
            value, fraction = parsed
            if fraction is None or len(fraction) <= max_fraction_digits:
                return parsed

        decimal_marks = [index for index, char in enumerate(amount) if char in ".٫"]
        if len(decimal_marks) != 1:
            return None
        decimal_index = decimal_marks[0]
        fraction = amount[decimal_index + 1 :]
        if not 1 <= len(fraction) <= max_fraction_digits:
            return None
        integer_amount = amount[:decimal_index]
        value_parsed = cls._parse_currency_amount(integer_amount)
        if value_parsed is None:
            return None
        value, _ = value_parsed
        return value, "".join(str(unicodedata.decimal(char)) for char in fraction)

    @classmethod
    def _replace_regional_currency_amounts(cls, text: str) -> str:
        """Render explicitly coded regional currency amounts."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            signs = (
                match.group("sign_before") or "",
                match.group("sign_after") or "",
            )
            if sum(bool(sign) for sign in signs) > 1:
                return match.group()
            code = (match.group("prefix_code") or match.group("suffix_code")).upper()
            code = cls._REGIONAL_CURRENCY_ALIASES.get(code, code)
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            major_name, minor_name, minor_digits = cls._REGIONAL_CURRENCIES[code]
            parsed = cls._parse_regional_currency_amount(amount, minor_digits)
            if parsed is None:
                return match.group()
            value, fraction = parsed
            parts = [f"{normalizer._spell(value)} {major_name}"]
            if fraction is not None:
                minor_value = int(fraction.ljust(minor_digits, "0"))
                if minor_value:
                    parts.append(f"{normalizer._spell(minor_value)} {minor_name}")
            result = " اور ".join(parts)
            sign = next((candidate for candidate in signs if candidate), "")
            return cls._apply_currency_sign(result, sign)

        return cls._REGIONAL_CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Validate one complete explicit or Urdu-word-marked PKR amount."""
        match = cls._PKR_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        signs = (match.group("sign_before") or "", match.group("sign_after") or "")
        if sum(bool(sign) for sign in signs) > 1:
            return False
        amount = (
            match.group("prefix_amount")
            or match.group("suffix_amount")
            or match.group("urdu_amount")
        )
        return cls._parse_currency_amount(amount) is not None

    @classmethod
    def _replace_pkr_amounts(cls, text: str) -> str:
        """Render explicit PKR/INR identifiers and Urdu rupee-marked amounts."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_currency_amount(match.group()):
                return match.group()
            amount = (
                match.group("prefix_amount")
                or match.group("suffix_amount")
                or match.group("urdu_amount")
            )
            value, fraction = cls._parse_currency_amount(amount)
            currency_code = match.group("prefix_code") or match.group("suffix_code")
            if currency_code == "₹":
                currency_code = "INR"
            if currency_code is not None:
                currency_code = currency_code.upper()
            parts = []
            if (
                value
                or fraction is None
                or int(fraction.ljust(2, "0")) == 0
                or currency_code is not None
            ):
                if currency_code == "PKR":
                    unit = "پاکستانی روپیہ" if value == 1 else "پاکستانی روپے"
                elif currency_code == "INR":
                    unit = "بھارتی روپیہ" if value == 1 else "بھارتی روپے"
                else:
                    unit = "روپیہ" if value == 1 else "روپے"
                parts.append(f"{normalizer._spell(value)} {unit}")
            if fraction is not None:
                paisa = int(fraction.ljust(2, "0"))
                if paisa:
                    unit = "پیسہ" if paisa == 1 else "پیسے"
                    parts.append(f"{normalizer._spell(paisa)} {unit}")
            words = " اور ".join(parts)
            signs = (match.group("sign_before") or "", match.group("sign_after") or "")
            sign = next((candidate for candidate in signs if candidate), "")
            return cls._apply_currency_sign(words, sign)

        return cls._PKR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_aed_amounts(cls, text: str) -> str:
        """Render explicitly coded UAE dirham amounts with fils."""

        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            signs = (
                match.group("sign_before") or "",
                match.group("sign_after") or "",
            )
            if sum(bool(sign) for sign in signs) > 1:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_currency_amount(amount)
            if parsed is None:
                return match.group()
            value, fraction = parsed
            parts = [f"{normalizer._spell(value)} متحدہ عرب اماراتی درہم"]
            if fraction is not None:
                fils = int(fraction.ljust(2, "0"))
                if fils:
                    parts.append(f"{normalizer._spell(fils)} فلس")
            result = " اور ".join(parts)
            sign = next((candidate for candidate in signs if candidate), "")
            return cls._apply_currency_sign(result, sign)

        return cls._AED_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _replace_bdt_amounts(cls, text: str) -> str:
        """Spell BDT amounts with Urdu CLDR and independently attested names."""
        normalizer = cls()

        def replace(match: regex.Match[str]) -> str:
            signs = (
                match.group("sign_before") or "",
                match.group("sign_after") or "",
            )
            if sum(bool(sign) for sign in signs) > 1 or "+" in signs:
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = cls._parse_currency_amount(amount)
            if parsed is None:
                return match.group()
            value, fraction = parsed
            words = f"{normalizer._spell(value)} بنگلہ دیشی ٹکا"
            if fraction is not None:
                poisha = int(fraction.ljust(2, "0"))
                if poisha:
                    words += f" {normalizer._spell(poisha)} پویشہ"
            sign = next((candidate for candidate in signs if candidate), "")
            return cls._apply_currency_sign(words, sign)

        return cls._BDT_AMOUNT_PATTERN.sub(replace, text)

    @staticmethod
    def _apply_currency_sign(words: str, sign: str) -> str:
        """Prefix an Urdu currency phrase with its explicit unary sign."""
        if sign in {"-", "−"}:
            return "منفی " + words
        if sign == "+":
            return "مثبت " + words
        return words

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate a complete Urdu decimal, signed value, or percentage."""
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".", "٫"),
            grouping_separators=cls._DECIMAL_GROUPING,
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(
        cls, token: str
    ) -> tuple[str, str, str, str, str] | None:
        """Parse Urdu scientific notation, including the Arabic decimal mark."""
        token = token.replace("٫", ".")
        components = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )
        if components is None:
            return None
        _, integer_digits, _, _, _ = components
        if len(integer_digits) != 1 or integer_digits == "0":
            return None
        return components

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate supported Urdu scientific, decimal, or percentage forms."""
        return cls._scientific_components(
            token
        ) is not None or cls._is_supported_decimal_percent(token)

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        """Render a scientific literal with Urdu multiplication and power words."""
        components = cls._scientific_components(match.group())
        if components is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = (
            components
        )
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " اعشاریہ " + " ".join(
                normalizer._spell(int(digit)) for digit in fraction_digits
            )
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "منفی " + exponent
        elif exponent_sign == "+":
            exponent = "مثبت " + exponent
        if sign in {"-", "−"}:
            mantissa = "منفی " + mantissa
        elif sign == "+":
            mantissa = "مثبت " + mantissa
        return f"{mantissa} ضرب دس کی قوت {exponent}"

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Convert supported currencies and protect unsupported expressions."""
        text = UrduDigitsToWordsNumberNormalizer._replace_pkr_amounts(text)
        text = UrduDigitsToWordsNumberNormalizer._replace_aed_amounts(text)
        text = UrduDigitsToWordsNumberNormalizer._replace_bdt_amounts(text)
        text = UrduDigitsToWordsNumberNormalizer._replace_regional_currency_amounts(
            text
        )
        currency_candidates = regex.compile(
            rf"(?:{UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_URDU_CURRENCY_PATTERN.pattern}|"
            rf"{UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_AED_CURRENCY_PATTERN.pattern}|"
            rf"{UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_BDT_CURRENCY_PATTERN.pattern}|"
            rf"{UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_REGIONAL_CURRENCY_PATTERN.pattern})",
            flags=UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_URDU_CURRENCY_PATTERN.flags
            | UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_AED_CURRENCY_PATTERN.flags
            | UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_BDT_CURRENCY_PATTERN.flags
            | UrduDigitsToWordsNumberNormalizer._UNSUPPORTED_REGIONAL_CURRENCY_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=UrduDigitsToWordsNumberNormalizer._is_supported_numeric_expression,
            additional_pattern=currency_candidates,
        )

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group().translate(self._digits))
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        parts = []
        if hundreds:
            parts.extend((self._small[hundreds], "سو"))
        if remainder:
            parts.append(self._small[remainder])
        return " ".join(parts) if parts else self._small[0]

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._small[value]
        parts = []
        for scale, word in self._scales:
            count, value = divmod(value, scale)
            if count:
                parts.extend((self._spell(count), word))
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class UrduWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Urdu cardinal expressions into digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        digits_to_words_normalizer: Paired renderer retained for API compatibility.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = UrduDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["صفر"])
    max_value = UrduDigitsToWordsNumberNormalizer.max_value
    _SMALL_VALUES = {word: value for value, word in enumerate(_URDU_CARDINALS_0_99)}
    # Accept independently listed spellings from UrduWord and contemporary
    # Urdu number tables without folding letters or marks globally.
    _SMALL_VALUES.update(
        {
            "چھ": 6,  # UrduWord and contemporary tables; DLI canonical: چھہ
            "بائیس": 22,  # Contemporary spelling; DLI canonical: بائس
            "تئیس": 23,  # Contemporary spelling; DLI canonical: تیئیس
            "اکیاون": 51,  # Contemporary spelling; DLI canonical: اکاون
            "چوّن": 54,  # Contemporary spelling; DLI canonical: چون
            "تریسٹھ": 63,  # Contemporary spelling; DLI canonical: ترسٹھ
            "چونسٹھ": 64,  # Contemporary spelling; DLI canonical: چوسٹھ
            "سڑسٹھ": 67,  # Contemporary spelling; DLI canonical: سرسٹھ
            "پچھتر": 75,  # Contemporary spelling; DLI canonical: پچہتر
            "ستتر": 77,  # Contemporary spelling; DLI canonical: ستہتر
            "اٹھہتر": 78,  # Contemporary spelling; DLI canonical: اٹھتر
            "اسّی": 80,  # Shadda spelling; DLI canonical: اسی
        }
    )
    # Retain DLI's distinct spelling for 74; do not globally fold ھ into ہ.
    _SMALL_VALUES["چوھتر"] = 74
    _SCALES = {
        "ہزار": 1_000,
        "ھزار": 1_000,
        "لاکھ": 100_000,
        "کروڑ": 10_000_000,
        "ارب": 1_000_000_000,
        "کھرب": 100_000_000_000,
    }
    _UNSUPPORTED_MARKERS = {
        "اعشاریہ",
        "اعشاری",
        "نقطہ",
        "فیصد",
        "فی",
        "منفی",
        "مثبت",
        "پلس",
        # Urdu fractional constructions use a numerator-linking word or a
        # dedicated fraction term; keep the complete expression intact.
        "بٹا",
        "بٹے",
        "تہائی",
        "چوتھائی",
        "پاؤ",
        "ڈیڑھ",
        "ڈھائی",
        "پونے",
        "سوا",
        "ساڑھے",
        # Spoken clock expressions and durations have their own grammar.
        "بجے",
        "بجکر",
        "گھنٹہ",
        "گھنٹے",
        "گھنٹوں",
        "منٹ",
        "منٹوں",
        "سیکنڈ",
        "سیکنڈوں",
        "پہلے",
        # Month names license date readings such as پانچ اکتوبر.
        "جنوری",
        "فروری",
        "مارچ",
        "اپریل",
        "مئی",
        "جون",
        "جولائی",
        "اگست",
        "ستمبر",
        "اکتوبر",
        "نومبر",
        "دسمبر",
        # Ordinals are outside this cardinal parser.
        "پہلا",
        "پہلی",
        "پہلے",
        "دوسرا",
        "دوسری",
        "دوسرے",
        "تیسرا",
        "تیسری",
        "تیسرے",
        "چوتھا",
        "چوتھی",
        "چوتھے",
        "چھٹا",
        "چھٹی",
        "چھٹے",
        "چھٹھا",
        "چھٹھی",
        "چھٹھے",
        # Currency phrases need their own grammar (including unit agreement
        # and rupee/paisa composition), so preserve the entire phrase instead
        # of converting its cardinal pieces independently.
        "روپیہ",
        "روپے",
        "روپئے",
        "پیسہ",
        "پیسے",
    }
    _NUMBER_WORDS = set(_SMALL_VALUES) | set(_SCALES) | {"سو"} | _UNSUPPORTED_MARKERS

    def __init__(self) -> None:
        """Retain the paired renderer attribute provided by the old API."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._NUMBER_WORDS

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        word = words[start]
        if word == "سو":
            if start + 1 >= len(words) or not cls._is_number_word(words[start + 1]):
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
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if end == start + 1 and words[start] == "ایک":

            def word_at(index: int) -> str:
                if index < 0 or index >= len(matches):
                    return ""
                return cls._normalize_word(matches[index].group())

            def gap_at(left: int, right: int) -> str:
                gap = text[matches[left].end() : matches[right].start()]
                return "" if cls._contains_sentence_boundary(gap) else gap

            commas = (",", "،")
            next_word = word_at(start + 1)
            if next_word and cls._is_number_word(next_word):
                if any(mark in gap_at(start, start + 1) for mark in commas):
                    return True

            previous_word = word_at(start - 1)
            following_gap = (
                text[matches[start].end() : matches[start + 1].start()]
                if start + 1 < len(matches)
                else ""
            )
            is_final_list_item = start + 1 == len(
                matches
            ) or cls._contains_sentence_boundary(following_gap)
            if (
                previous_word
                and cls._is_number_word(previous_word)
                and any(mark in gap_at(start - 1, start) for mark in commas)
                and is_final_list_item
            ):
                return True
            return False
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        return (
            previous not in cls._UNSUPPORTED_MARKERS
            and following not in cls._UNSUPPORTED_MARKERS
        )

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start < len(words) and words[start] in cls._SMALL_VALUES:
            return cls._SMALL_VALUES[words[start]], start + 1
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "سو":
            hundreds, index = 1, start + 1
        elif (
            start + 1 < len(words)
            and words[start] in cls._SMALL_VALUES
            and 1 <= cls._SMALL_VALUES[words[start]] <= 9
            and words[start + 1] == "سو"
        ):
            hundreds, index = cls._SMALL_VALUES[words[start]], start + 2
        else:
            return cls._parse_under_hundred(words, start)

        remainder = cls._parse_under_hundred(words, index)
        if remainder is None:
            return hundreds * 100, index
        value, end = remainder
        if not 1 <= value <= 99:
            return None
        return hundreds * 100 + value, end

    @classmethod
    def _parse_year_hundreds(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse the attested 10–99-hundreds style used for years and dates."""
        coefficient = cls._parse_under_hundred(words, start)
        if coefficient is None:
            return None
        count, index = coefficient
        if not 10 <= count <= 99 or index >= len(words) or words[index] != "سو":
            return None
        index += 1
        remainder = cls._parse_under_hundred(words, index)
        if remainder is None:
            return count * 100, index
        value, end = remainder
        if not 1 <= value <= 99:
            return None
        return count * 100 + value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or not cls._is_number_word(words[start]):
            return None
        if words[start] in cls._UNSUPPORTED_MARKERS:
            return None

        # The DLI grammar attests colloquial year-style forms such as
        # انیس سو سینتالیس (1947), in addition to regular thousands.
        year_form = cls._parse_year_hundreds(words, start)
        if year_form is not None:
            return year_form

        index = start
        total = 0
        previous_scale = cls.max_value + 1
        consumed_scale = False
        while index < len(words):
            if words[index] in cls._SCALES:
                # A bare scale can denote one scale only at the beginning
                # (``ہزار`` = 1,000). Later descending groups need an
                # explicit coefficient, as in ``ایک لاکھ ایک ہزار``; do not
                # infer an omitted one in malformed sequences such as
                # ``لاکھ ہزار``.
                if consumed_scale:
                    return None
                scale = cls._SCALES[words[index]]
                if scale >= previous_scale:
                    return None
                total += scale
                previous_scale = scale
                index += 1
                consumed_scale = True
                continue

            group = cls._parse_under_thousand(words, index)
            if group is None:
                break
            group_value, group_end = group
            if group_end < len(words) and words[group_end] in cls._SCALES:
                scale = cls._SCALES[words[group_end]]
                if scale >= previous_scale or not 1 <= group_value <= 99:
                    return None
                total += group_value * scale
                previous_scale = scale
                index = group_end + 1
                consumed_scale = True
                continue

            if consumed_scale:
                total += group_value
                index = group_end
            elif index == start:
                return group_value, group_end
            else:
                return None
            break

        if not consumed_scale or total > cls.max_value:
            return None
        if index < len(words):
            remainder = cls._parse_under_thousand(words, index)
            if remainder is not None:
                group_value, index = remainder
                total += group_value
        if total > cls.max_value:
            return None
        return total, index

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep symbol-marked unsupported expressions intact."""
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True
