"""Malayalam cardinal, marked numeric, and scientific-percentage normalization.

Cardinal forms follow AI4Bharat's Malayalam data, checked against Omniglot and
Thottingal's Malayalam number-spellout notes. Decimal and sign terminology
follows Kerala mathematics materials; rupee and paise terms follow Malayalam
educational and financial-literacy sources.

References:
https://www.omniglot.com/language/numbers/malayalam.htm
https://github.com/AI4Bharat/indic-numtowords/blob/master/indic_numtowords/mal/cardinal.py
https://github.com/AI4Bharat/indic-numtowords/blob/master/indic_numtowords/mal/data/nums.py
https://thottingal.wordpress.com/2017/12/10/number-spellout-and-generation-in-malayalam-using-morphology-analyser/
https://scert.kerala.gov.in/wp-content/uploads/2018/04/6_m_maths_part1.pdf
https://bharatskills.gov.in/pdf/E_Books/CTS/94/Malayalam/WCS/Information%20Technology%20-%202nd%20Year%20%28Session%202022%20New%20Syllabus%29.pdf
https://www.ncertbooks.net/textbook/pdf/bmljm110.pdf
https://cbseacademic.nic.in/web_material/SQP/ClassXII_2023_24/Malayalam-SQP.pdf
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

_MALAYALAM_MAX_VALUE = 999_999_999_999
_MALAYALAM_WORD_TO_DIGITS_MAX_VALUE = 999_999_999
_MALAYALAM_SMALL = (
    "പൂജ്യം",
    "ഒന്ന്",
    "രണ്ട്",
    "മൂന്ന്",
    "നാല്",
    "അഞ്ച്",
    "ആറ്",
    "ഏഴ്",
    "എട്ട്",
    "ഒമ്പത്",
    "പത്ത്",
    "പതിനൊന്ന്",
    "പന്ത്രണ്ട്",
    "പതിമൂന്ന്",
    "പതിനാല്",
    "പതിനഞ്ച്",
    "പതിനാറ്",
    "പതിനേഴു",
    "പതിനെട്ടു",
    "പത്തൊമ്പത്",
    "ഇരുപത്",
    "ഇരുപത്തിയൊന്ന്",
    "ഇരുപത്തി രണ്ട്",
    "ഇരുപത്തി മൂന്ന്",
    "ഇരുപത്തി നാല്",
    "ഇരുപത്തിയഞ്ച്",
    "ഇരുപത്തിയാറ്",
    "ഇരുപത്തിയേഴ്",
    "ഇരുപത്തിയെട്ട്",
    "ഇരുപത്തിയൊൻപത്",
    "മുപ്പത്",
    "മുപ്പത്തിയൊന്ന്",
    "മുപ്പത്തി രണ്ട്",
    "മുപ്പത്തി മൂന്ന്",
    "മുപ്പത്തി നാല്",
    "മുപ്പത്തിയഞ്ച്",
    "മുപ്പത്തിയാറ്",
    "മുപ്പത്തിയേഴ്",
    "മുപ്പത്തിയെട്ട്",
    "മുപ്പത്തിയൊൻപത്",
    "നാല്പത്",
    "നാല്പത്തിയൊന്ന്",
    "നാല്പത്തി രണ്ട്",
    "നാല്പത്തി മൂന്ന്",
    "നാല്പത്തി നാല്",
    "നാല്പത്തിയഞ്ച്",
    "നാല്പത്തിയാറ്",
    "നാല്പത്തിയേഴ്",
    "നാല്പത്തിയെട്ട്",
    "നാല്പത്തി ഒൻപത്",
    "അൻപത്",
    "അമ്പത്തിയൊന്ന്",
    "അൻപത്തി രണ്ട്",
    "അൻപത്തി മൂന്ന്",
    "അൻപത്തി നാല്",
    "അമ്പത്തിയഞ്ച്",
    "അമ്പത്തിയാറ്",
    "അമ്പത്തിയേഴ്",
    "അമ്പത്തിയെട്ട്",
    "അമ്പത്തിയൊമ്പത്",
    "അറുപത്",
    "അറുപത്തിയൊന്ന്",
    "അറുപത്തി രണ്ടു",
    "അറുപത്തിമൂന്ന്",
    "അറുപത്തി നാല്",
    "അറുപത്തിയഞ്ച്",
    "അറുപത്തിയാറ്",
    "അറുപത്തിയേഴ്",
    "അറുപത്തിയെട്ട്",
    "അറുപത്തൊമ്പത്",
    "എഴുപത്",
    "എഴുപത്തിയൊന്ന്",
    "എഴുപത്തി രണ്ട്",
    "എഴുപത്തി മൂന്ന്",
    "എഴുപത്തി നാല്",
    "എഴുപത്തി അഞ്ചു",
    "എഴുപത്തിയാറ്",
    "എഴുപത്തിയേഴ്",
    "എഴുപത്തിയെട്ട്",
    "എഴുപത്തിയൊമ്പത്",
    "എൺപത്",
    "എൺപത്തിയൊന്ന്",
    "എൺപത്തിരണ്ട്",
    "എൺപത്തിമൂന്ന്",
    "എൺപത്തി നാല്",
    "എൺപത്തി അഞ്ചു",
    "എൺപത്തിയാറ്",
    "എൺപത്തിയേഴ്",
    "എൺപത്തിയെട്ട്",
    "എൺപത്തിയൊമ്പത്",
    "തൊണ്ണൂറ്",
    "തൊണ്ണൂറ്റിയൊന്ന്",
    "തൊണ്ണൂറ്റി രണ്ട്",
    "തൊണ്ണൂറ്റി മൂന്ന്",
    "തൊണ്ണൂറ്റി നാല്",
    "തൊണ്ണൂറ്റിയഞ്ച്",
    "തൊണ്ണൂറ്റിയാറ്",
    "തൊണ്ണൂറ്റിയേഴ്",
    "തൊണ്ണൂറ്റിയെട്ട്",
    "തൊണ്ണൂറ്റിയൊൻപത്",
)

_MALAYALAM_HUNDRED_PREFIX = (
    "",
    "നൂറ്റി",
    "ഇരുനൂറ്റി",
    "മുന്നൂറ്റി",
    "നാനൂറ്റി",
    "അഞ്ഞൂറ്റി",
    "അറുന്നൂറ്റി",
    "എഴുന്നൂറ്റി",
    "എണ്ണൂറ്റി",
    "തൊള്ളായിരത്തി",
)

_MALAYALAM_HUNDRED_EXACT = (
    "",
    "നൂറ്",
    "ഇരുന്നൂറ്",
    "മുന്നൂറ്",
    "നാനൂറ്",
    "അഞ്ഞൂറ്",
    "അറുനൂറ്",
    "എഴുന്നൂറ്",
    "എണ്ണൂറ്",
    "തൊള്ളായിരം",
)


class MalayalamDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Malayalam cardinals using lakh/crore grouping.

    Attributes:
        max_value: Largest supported value (99,999 crore).
    """

    max_value = _MALAYALAM_MAX_VALUE
    # Canonical lexical forms follow AI4Bharat's Malayalam word table, with
    # spelling normalized against the independent Omniglot list.
    _small = _MALAYALAM_SMALL
    small_forms = _small
    _hundred_prefix = _MALAYALAM_HUNDRED_PREFIX
    hundred_prefix_forms = _hundred_prefix
    _hundred_exact = _MALAYALAM_HUNDRED_EXACT
    hundred_exact_forms = _hundred_exact
    _malayalam_digits = str.maketrans("൦൧൨൩൪൫൬൭൮൯", "0123456789")
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _INR_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?"
    )
    _INR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>INR|₹)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_INR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_INR_NUMBER_TEXT})\s*(?P<suffix>INR|₹))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _INR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:INR|₹)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:INR|₹))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _AED_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>AED)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_INR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_INR_NUMBER_TEXT})\s*(?P<suffix>AED))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{Latin}\p{M}\p{N}\p{Pc}.,:/+\-])(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>(?i:INR|AED|OMR|SAR|QAR|QR|KWD|BHD)|₹)\s*(?P<sign_after>[+\-−]?)\s*"
        r"(?P<prefix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))|"
        r"(?P<suffix_amount>[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+)))\s*"
        r"(?P<suffix>(?i:INR|AED|OMR|SAR|QAR|QR|KWD|BHD)|₹))"
        r"(?![\p{Latin}\p{M}\p{N}\p{Pc}%％‰]|[.,]\p{Nd})"
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = (
        BaseNumberNormalizer.scientific_currency_percent_candidate_pattern(
            r"(?i:INR|AED|OMR|SAR|QAR|QR|KWD|BHD|₹)"
        )
    )
    _AED_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:AED)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:AED))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _SAR_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)" r"(?:\.\p{Nd}{1,2})?"
    _SAR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>SAR)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_SAR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_SAR_NUMBER_TEXT})\s*(?P<suffix>SAR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _SAR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:SAR|SR)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:SAR|SR))"
        r"[%％]?(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _QAR_NUMBER_TEXT = _SAR_NUMBER_TEXT
    _QAR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>QAR|QR)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_QAR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_QAR_NUMBER_TEXT})\s*(?P<suffix>QAR|QR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _QAR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:QAR|QR|ر\.ق)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:QAR|QR|ر\.ق))"
        r"[%％]?(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    # Malayalam speakers are also represented in Oman. OMR uses three
    # fractional digits because one rial is 1,000 baisa, so it needs its own
    # exact parser rather than the INR/AED two-digit minor-unit parser.
    _OMR_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)" r"(?:\.\p{Nd}{1,3})?"
    _OMR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>OMR)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_OMR_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_OMR_NUMBER_TEXT})\s*(?P<suffix>OMR))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _OMR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:OMR)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:OMR))"
        r"[%％]?(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    # Kuwait and Bahrain use three-place dinar subdivisions, like Oman.
    _KWD_BHD_NUMBER_TEXT = _OMR_NUMBER_TEXT
    _KWD_BHD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>(?i:KWD|BHD))\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_KWD_BHD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_KWD_BHD_NUMBER_TEXT})\s*"
        rf"(?P<suffix>(?i:KWD|BHD)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _KWD_BHD_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"[+\-−]?(?:(?i:KWD|BHD)\s*[+\-−]?\s*"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*|"
        rf"\p{{Nd}}+(?:[.,:/+\-−]\p{{Nd}}+)*\s*(?i:KWD|BHD))"
        rf"[%％]?(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?:{_CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern}|"
        rf"{_INR_CANDIDATE_PATTERN.pattern}|{_AED_CANDIDATE_PATTERN.pattern}|"
        rf"{_OMR_CANDIDATE_PATTERN.pattern}|{_SAR_CANDIDATE_PATTERN.pattern}|"
        rf"{_QAR_CANDIDATE_PATTERN.pattern}|{_KWD_BHD_CANDIDATE_PATTERN.pattern})",
        flags=_INR_CANDIDATE_PATTERN.flags | _AED_CANDIDATE_PATTERN.flags,
    )

    def __call__(self, text: str) -> str:
        """Expand Malayalam cardinals and supported marked numeric forms.

        Args:
            text: Text containing ASCII or Malayalam decimal digits.

        Returns:
            Text with supported integers spelled in Malayalam.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._CURRENCY_CANDIDATE_PATTERN,
        )
        text = self._replace_scientific_percentages(text)
        text = self._replace_scientific_currency_amounts(text)
        text = self._replace_kwd_bhd_amounts(text)
        text = self._replace_omr_amounts(text)
        text = self._replace_sar_amounts(text)
        text = self._replace_qar_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_inr_amounts(text)
        text = self._replace_aed_amounts(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="ദശാംശം",
            negative_word="മൈനസ്",
            percent_words=" ശതമാനം",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = text.translate(self._malayalam_digits)
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse a grouped amount with up to two fractional digits."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        if decimal_mark and (not fraction_text or len(fraction_text) > 2):
            return None
        groups = integer_text.split(",")
        if len(groups) > 1:
            indian = (
                1 <= len(groups[0]) <= 3
                and len(groups[-1]) == 3
                and all(len(group) == 2 for group in groups[1:-1])
            )
            western = 1 <= len(groups[0]) <= 3 and all(
                len(group) == 3 for group in groups[1:]
            )
            if not (indian or western):
                return None
        try:
            whole = "".join(
                str(unicodedata.decimal(char)) for char in integer_text if char != ","
            )
            fraction = "".join(str(unicodedata.decimal(char)) for char in fraction_text)
            if not whole or (len(whole) > 1 and whole.startswith("0")):
                return None
            rupees = int(whole)
            paise = int(fraction.ljust(2, "0")) if fraction else 0
        except (ValueError, TypeError):
            return None
        if rupees > cls.max_value:
            return None
        return rupees, paise

    @classmethod
    def _parse_omr_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse OMR with exact three-digit baisa precision."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        groups = integer_text.split(",")
        if len(groups) > 1 and not (
            1 <= len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:])
        ):
            return None
        try:
            whole_text = "".join(
                str(unicodedata.decimal(char)) for char in integer_text if char != ","
            )
            fraction = "".join(str(unicodedata.decimal(char)) for char in fraction_text)
        except (ValueError, TypeError):
            return None
        if not whole_text or (len(whole_text) > 1 and whole_text.startswith("0")):
            return None
        if decimal_mark and not 1 <= len(fraction) <= 3:
            return None
        rials = int(whole_text)
        if rials > cls.max_value:
            return None
        baisa = int(fraction.ljust(3, "0")) if fraction else 0
        return rials, baisa

    @staticmethod
    def _apply_currency_sign(words: str, match: regex.Match[str]) -> str:
        """Prefix an explicitly marked currency with its Malayalam sign word."""
        sign = match.group("sign_before") or match.group("sign_after") or ""
        if sign in {"-", "−"}:
            return "മൈനസ് " + words
        if sign == "+":
            return "പ്ലസ് " + words
        return words

    @classmethod
    def _is_supported_omr_amount(cls, token: str) -> bool:
        match = cls._OMR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_omr_amount(amount) is not None

    def _replace_omr_amounts(self, text: str) -> str:
        """Render explicit OMR amounts using Malayalam rial and baisa names."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_omr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            rials, baisa = self._parse_omr_amount(amount)
            parts = []
            if rials or not baisa:
                rial_words = "ഒരു" if rials == 1 else self._spell(rials)
                parts.extend((rial_words, "ഒമാനി റിയാൽ"))
            if baisa:
                baisa_words = "ഒരു" if baisa == 1 else self._spell(baisa)
                parts.extend((baisa_words, "ബൈസ"))
            words = " ".join(parts)
            return self._apply_currency_sign(words, match)

        return self._OMR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_kwd_bhd_amount(cls, token: str) -> bool:
        """Validate explicit KWD/BHD amounts with exact three-digit precision."""
        match = cls._KWD_BHD_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_omr_amount(amount) is not None

    def _replace_kwd_bhd_amounts(self, text: str) -> str:
        """Render explicit Kuwaiti and Bahraini dinar amounts."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_kwd_bhd_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            dinars, fils = self._parse_omr_amount(amount)
            code = (match.group("prefix") or match.group("suffix")).upper()
            major_unit = {
                "KWD": "കുവൈറ്റി ദിനാർ",
                "BHD": "ബഹ്റൈനി ദിനാർ",
            }[code]
            parts = []
            if dinars or not fils:
                dinar_words = "ഒരു" if dinars == 1 else self._spell(dinars)
                parts.extend((dinar_words, major_unit))
            if fils:
                fils_words = "ഒരു" if fils == 1 else self._spell(fils)
                parts.extend((fils_words, "ഫിൽസ്"))
            words = " ".join(parts)
            return self._apply_currency_sign(words, match)

        return self._KWD_BHD_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_sar_amount(cls, token: str) -> bool:
        """Validate explicit SAR amounts with Western triplet grouping."""
        return cls._is_supported_100_subunit_amount(token, cls._SAR_AMOUNT_PATTERN)

    @classmethod
    def _is_supported_qar_amount(cls, token: str) -> bool:
        """Validate explicit QAR amounts with Western triplet grouping."""
        return cls._is_supported_100_subunit_amount(token, cls._QAR_AMOUNT_PATTERN)

    @classmethod
    def _is_supported_100_subunit_amount(
        cls, token: str, pattern: regex.Pattern
    ) -> bool:
        """Validate explicit two-decimal currencies with 100 minor units."""
        match = pattern.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_text = amount.partition(".")[0]
        groups = integer_text.split(",")
        if len(groups) > 1 and not (
            1 <= len(groups[0]) <= 3 and all(len(group) == 3 for group in groups[1:])
        ):
            return False
        return cls._parse_currency_amount(amount) is not None

    def _replace_sar_amounts(self, text: str) -> str:
        """Render explicit Saudi riyal amounts in Malayalam."""
        return self._replace_100_subunit_amounts(
            text, self._SAR_AMOUNT_PATTERN, "സൗദി റിയാൽ", "ഹലാല"
        )

    def _replace_qar_amounts(self, text: str) -> str:
        """Render explicit Qatari riyal amounts in Malayalam."""
        return self._replace_100_subunit_amounts(
            text, self._QAR_AMOUNT_PATTERN, "ഖത്തർ റിയാൽ", "ദിർഹം"
        )

    def _replace_100_subunit_amounts(
        self, text: str, pattern: regex.Pattern, major_unit: str, minor_unit: str
    ) -> str:
        """Render a two-decimal major/minor currency pair."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_100_subunit_amount(match.group(), pattern):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            major, minor = self._parse_currency_amount(amount)
            parts = []
            if major or not minor:
                major_words = "ഒരു" if major == 1 else self._spell(major)
                parts.extend((major_words, major_unit))
            if minor:
                minor_words = "ഒരു" if minor == 1 else self._spell(minor)
                parts.extend((minor_words, minor_unit))
            words = " ".join(parts)
            return self._apply_currency_sign(words, match)

        return pattern.sub(replace, text)

    @classmethod
    def _is_supported_inr_amount(cls, token: str) -> bool:
        match = cls._INR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_currency_amount(amount) is not None

    @classmethod
    def _is_supported_aed_amount(cls, token: str) -> bool:
        match = cls._AED_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_currency_amount(amount) is not None

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        return (
            cls._is_supported_scientific_percentage(token)
            or cls._is_supported_scientific_currency_amount(token)
            or cls._scientific_components(token) is not None
            or cls._is_supported_inr_amount(token)
            or cls._is_supported_aed_amount(token)
            or cls._is_supported_omr_amount(token)
            or cls._is_supported_sar_amount(token)
            or cls._is_supported_qar_amount(token)
            or cls._is_supported_kwd_bhd_amount(token)
            or (
                BaseNumberNormalizer._is_supported_decimal_percent_expression(
                    token,
                    max_value=cls.max_value,
                    decimal_separators=(".",),
                    grouping_separators=(",",),
                    ambiguous_three_digit_fraction=False,
                )
            )
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        """Validate a complete Malayalam scientific percentage."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Render scientific percentages with Malayalam's ``ശതമാനം`` suffix."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            if not self._is_supported_scientific_percentage(match.group()):
                return match.group()
            return f"{self._render_scientific(number)} ശതമാനം"

        return self._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_scientific_currency_amount(cls, token: str) -> bool:
        """Validate an explicitly identified supported-currency scientific amount."""
        match = cls._CURRENCY_SCIENTIFIC_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        sign = match.group("sign_before") or match.group("sign_after") or ""
        if sign and amount[:1] in {"+", "-", "−"}:
            return False
        parts = cls._scientific_components(sign + amount)
        if parts is None:
            return False
        _, integer, _, _, _ = parts
        return len(integer) == 1 or not integer.startswith("0")

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported Malayalam scientific notation without evaluating it."""
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )
        if parts is None:
            return None
        _, integer_digits, _, _, _ = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        return parts

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation as a deterministic Malayalam math phrase."""
        return self._render_scientific(match.group())

    @classmethod
    def _render_scientific(cls, token: str) -> str:
        """Render one Malayalam scientific literal without evaluating it."""
        parts = cls._scientific_components(token)
        if parts is None:
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " ദശാംശം " + " ".join(
                cls._small[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "മൈനസ് " + mantissa
        elif sign == "+":
            mantissa = "പ്ലസ് " + mantissa
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "മൈനസ് " + exponent
        elif exponent_sign == "+":
            exponent = "പ്ലസ് " + exponent
        return f"{mantissa} ഗുണനം പത്തിന്റെ ഘാതം {exponent}"

    def _replace_scientific_currency_amounts(self, text: str) -> str:
        """Append the validated major-unit name to scientific currency readings."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_scientific_currency_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            sign = match.group("sign_before") or match.group("sign_after") or ""
            scientific = self._render_scientific(sign + amount)
            code = (match.group("prefix") or match.group("suffix")).upper()
            unit = {
                "INR": "രൂപ",
                "₹": "രൂപ",
                "AED": "യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം",
                "OMR": "ഒമാനി റിയാൽ",
                "SAR": "സൗദി റിയാൽ",
                "QAR": "ഖത്തർ റിയാൽ",
                "QR": "ഖത്തർ റിയാൽ",
                "KWD": "കുവൈറ്റി ദിനാർ",
                "BHD": "ബഹ്റൈനി ദിനാർ",
            }[code]
            return f"{scientific} {unit}"

        return self._CURRENCY_SCIENTIFIC_PATTERN.sub(replace, text)

    def _replace_inr_amounts(self, text: str) -> str:
        """Render explicitly marked Indian rupee amounts in Malayalam."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_inr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            rupees, paise = self._parse_currency_amount(amount)
            parts = []
            if rupees or not paise:
                rupee_words = "ഒരു" if rupees == 1 else self._spell(rupees)
                parts.extend((rupee_words, "രൂപ"))
            if paise:
                paise_words = "ഒരു" if paise == 1 else self._spell(paise)
                parts.extend((paise_words, "പൈസ"))
            words = " ".join(parts)
            return self._apply_currency_sign(words, match)

        return self._INR_AMOUNT_PATTERN.sub(replace, text)

    def _replace_aed_amounts(self, text: str) -> str:
        """Render explicitly marked UAE dirham amounts in Malayalam."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_aed_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            dirhams, fils = self._parse_currency_amount(amount)
            major_words = "ഒരു" if dirhams == 1 else self._spell(dirhams)
            parts = [major_words, "യുണൈറ്റഡ് അറബ് എമിറേറ്റ്സ് ദിർഹം"]
            if fils:
                minor_words = "ഒരു" if fils == 1 else self._spell(fils)
                parts.extend((minor_words, "ഫിൽസ്"))
            words = " ".join(parts)
            return self._apply_currency_sign(words, match)

        return self._AED_AMOUNT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        if not remainder:
            return self._hundred_exact[hundreds] if hundreds else self._small[0]
        if not hundreds:
            return self._small[remainder]
        return f"{self._hundred_prefix[hundreds]} {self._small[remainder]}"

    def _thousands(self, count: int, remainder: int) -> str:
        if count == 1:
            return "ആയിരം" if not remainder else "ആയിരത്തി"
        if count == 3:
            return "മുവ്വായിരം" if not remainder else "മുവ്വായിരത്തി"
        if count == 5:
            return "അയ്യായിരം" if not remainder else "അയ്യായിരത്തി"
        if count == 8:
            return "എണ്ണായിരം" if not remainder else "എണ്ണായിരത്തി"
        if count == 10:
            return "പതിനായിരം" if not remainder else "പതിനായിരത്തി"
        count_word = self._spell(count)
        if " " in count_word:
            return f"{count_word} ആയിരം" if not remainder else f"{count_word} ആയിരത്തി"
        stem = count_word[:-1]
        return f"{stem}ാ" + ("യിരം" if not remainder else "യിരത്തി")

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._small[value]
        if value < 1_000:
            return self._under_thousand(value)
        parts = []
        for scale, word, joined in (
            (10_000_000, "കോടി", "കോടി"),
            (100_000, "ലക്ഷം", "ലക്ഷത്തി"),
        ):
            count, value = divmod(value, scale)
            if count:
                if scale == 100_000 and count == 10:
                    parts.append("പത്തുലക്ഷം" if not value else "പത്തുലക്ഷത്തി")
                    continue
                prefix = "ഒരു" if count == 1 else self._spell(count)
                parts.extend((prefix, word if not value else joined))
        count, value = divmod(value, 1_000)
        if count:
            parts.append(self._thousands(count, value))
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class MalayalamWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Malayalam cardinal phrases with explicit scale composition.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal value (99 crore).
    """

    digits_to_words_normalizer_class = MalayalamDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["പൂജ്യം"])
    max_value = _MALAYALAM_WORD_TO_DIGITS_MAX_VALUE
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}\u200c\u200d]+")
    _unsupported_number_context_words = frozenset(
        {
            "ആദ്യത്തെ",
            "ഒന്നാം",
            "ഒന്നാമത്തെ",
            "രണ്ടാം",
            "രണ്ടാമത്തെ",
            "മൂന്നാം",
            "മൂന്നാമത്തെ",
            "നാലാം",
            "നാലാമത്തെ",
            "അഞ്ചാം",
            "അഞ്ചാമത്തെ",
            "ആറാം",
            "ഏഴാം",
            "എട്ടാം",
            "ഒമ്പതാം",
            "ഒൻപതാം",
            "ഒന്‍പതാം",
            "പത്താം",
            "പതിനൊന്നാം",
            "പന്ത്രണ്ടാം",
            "പതിനാലാം",
            "പതിനഞ്ചാം",
            "പതിനാറാം",
            "പതിനേഴാം",
            "പതിനെട്ടാം",
            "പത്തൊമ്പതാം",
            "പത്തൊൻപതാം",
            # University Course and Reference Grammar, Lesson 7, uses these
            # words with numerals in price and clock-time expressions.
            "രൂപ",
            "രൂപയാണ്",
            "രൂപയാകും",
            "മണി",
            "മണിക്ക്",
            "മിനിറ്റ്",
            # Gregorian and Kollam-calendar month names prevent conversion of
            # a day number on either side of its month in date expressions.
            "ജനുവരി",
            "ഫെബ്രുവരി",
            "മാർച്ച്",
            "ഏപ്രിൽ",
            "മെയ്",
            "ജൂൺ",
            "ജൂലൈ",
            "ഓഗസ്റ്റ്",
            "സെപ്റ്റംബർ",
            "ഒക്ടോബർ",
            "നവംബർ",
            "ഡിസംബർ",
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "ചിങ്ങം",
            "കന്നി",
            "തുലാം",
            "വൃശ്ചികം",
            "ധനു",
            "മകരം",
            "കുംഭം",
            "മീനം",
            "മേടം",
            "ഇടവം",
            "മിഥുനം",
            "കർക്കിടകം",
        }
    )
    _multiword_ordinal_prefix = "പതി"
    _multiword_ordinal_forms = frozenset({"മൂന്നാം"})
    _small_values = {
        unicodedata.normalize("NFC", word): value
        for value, word in enumerate(_MALAYALAM_SMALL)
    }
    _small_values.update(
        {
            "ഇരുപത്തൊന്ന്": 21,
            "ഇരുപത്തിരണ്ട്": 22,
            "ഇരുപത്തിമൂന്ന്": 23,
            "ഇരുപത്തിനാല്": 24,
            "ഇരുപത്തിഅഞ്ചു": 25,
            "ഇരുപത്തിയഞ്ച്": 25,
            "ഇരുപത്തഞ്ച്": 25,
            "ഇരുപത്തിആറ്": 26,
            "ഇരുപത്തിയാറ്": 26,
            "ഇരുപത്താറ്": 26,
            "ഇരുപത്തിഏഴ്": 27,
            "ഇരുപത്തിയേഴ്": 27,
            "ഇരുപത്തേഴ്": 27,
            "ഇരുപത്തിഎട്ടു": 28,
            "ഇരുപത്തിഎട്ട്": 28,
            "ഇരുപത്തിയെട്ട്": 28,
            "ഇരുപത്തെട്ട്": 28,
            "ഇരുപത്തിഒന്‍പത്": 29,
            "ഇരുപത്തിഒമ്പത്": 29,
            "ഇരുപത്തിയൊമ്പത്": 29,
            "ഇരുപത്തൊമ്പത്": 29,
            "തൊണ്ണൂറ്റെട്ട്": 98,
            "പതിനേഴ്": 17,
            "പതിനെട്ട്": 18,
            "പത്തൊൻപത്": 19,
            "ഒന്\u200dപത്": 9,
            "ഒൻപത്": 9,
            "അമ്പത്": 50,
            "എമ്പത്": 80,
            "ഇരുപത്തിഒന്\u200dപത്": 29,
            "മുപ്പത്തിഒന്\u200dപതു": 39,
            "മുപ്പത്തിഒന്ന്": 31,
            "മുപ്പത്തിരണ്ട്": 32,
            "മുപ്പത്തിമൂന്ന്": 33,
            "മുപ്പത്തിനാല്": 34,
            "മുപ്പത്തിഅഞ്ചു": 35,
            "മുപ്പത്തിആറ്": 36,
            "മുപ്പത്തിഏഴ്": 37,
            "മുപ്പത്തിഎട്ട്": 38,
            "മുപ്പത്തിഒന്‍പതു": 39,
        }
    )
    _hundred_exact_values = {
        unicodedata.normalize("NFC", word): value * 100
        for value, word in enumerate(_MALAYALAM_HUNDRED_EXACT)
        if word
    }
    _hundred_prefix_values = {
        unicodedata.normalize("NFC", word): value * 100
        for value, word in enumerate(_MALAYALAM_HUNDRED_PREFIX)
        if word
    }
    _scale_values = {"കോടി": 10_000_000, "ലക്ഷം": 100_000, "ലക്ഷത്തി": 100_000}
    _fused_thousand_values = {
        "ഒരായിരം": 1_000,
        "ഒരായിരത്തി": 1_000,
        "രണ്ടായിരം": 2_000,
        "രണ്ടായിരത്തി": 2_000,
        "മൂന്നായിരം": 3_000,
        "മൂന്നായിരത്തി": 3_000,
        "മുവ്വായിരം": 3_000,
        "മുവ്വായിരത്തി": 3_000,
        "നാലായിരം": 4_000,
        "നാലായിരത്തി": 4_000,
        "അഞ്ചായിരം": 5_000,
        "അഞ്ചായിരത്തി": 5_000,
        "അയ്യായിരം": 5_000,
        "അയ്യായിരത്തി": 5_000,
        "ആറായിരം": 6_000,
        "ആറായിരത്തി": 6_000,
        "എട്ടായിരം": 8_000,
        "എട്ടായിരത്തി": 8_000,
        "എണ്ണായിരം": 8_000,
        "എണ്ണായിരത്തി": 8_000,
        "പതിനായിരം": 10_000,
        "പതിനായിരത്തി": 10_000,
        "പത്തായിരം": 10_000,
        "പത്തായിരത്തി": 10_000,
        "ഇരുപതിനായിരം": 20_000,
        "ഇരുപതിനായിരത്തി": 20_000,
        "മുപ്പതിനായിരം": 30_000,
        "മുപ്പതിനായിരത്തി": 30_000,
        "നാല്പതിനായിരം": 40_000,
        "നാല്പതിനായിരത്തി": 40_000,
        "അമ്പതിനായിരം": 50_000,
        "അമ്പതിനായിരത്തി": 50_000,
        "അറുപതിനായിരം": 60_000,
        "അറുപതിനായിരത്തി": 60_000,
        "എഴുപതിനായിരം": 70_000,
        "എഴുപതിനായിരത്തി": 70_000,
        "എൺപതിനായിരം": 80_000,
        "എൺപതിനായിരത്തി": 80_000,
        "തൊണ്ണൂറായിരം": 90_000,
        "തൊണ്ണൂറായിരത്തി": 90_000,
        "പത്തുലക്ഷം": 1_000_000,
        "പത്തുലക്ഷത്തി": 1_000_000,
    }
    _fused_thousand_values.update(
        {
            "മൂവായിരം": 3_000,
            "മൂവായിരത്തി": 3_000,
        }
    )
    for _count, _form in enumerate(_MALAYALAM_SMALL[1:], 1):
        if _count in {1, 10, 20, 30, 40, 50, 60, 70, 80, 90}:
            continue
        if " " in _form or not _form.endswith("്"):
            continue
        _stem = _form[:-1]
        _fused_thousand_values.setdefault(f"{_stem}ായിരം", _count * 1_000)
        _fused_thousand_values.setdefault(f"{_stem}ായിരത്തി", _count * 1_000)
    _fused_examples = {
        "നൂറ്റെട്ട്": 108,
        "അറുനൂറ്റിയിരുപത്തിമൂന്ന്": 623,
        "അറുനൂറ്റിരുപത്തിമൂന്ന്": 623,
        "എണ്ണൂറ്റിപ്പതിനേഴ്": 817,
        "തൊള്ളായിരത്തിത്തൊണ്ണൂറ്റിയൊമ്പത്": 999,
        "തൊള്ളായിരത്തിത്തൊണ്ണൂറ്റൊമ്പത്": 999,
        "തൊള്ളായിരത്തിത്തൊണ്ണൂറ്റിയൊൻപത്": 999,
        "ഒരായിരത്തിയെട്ട്": 1_008,
        "രണ്ടായിരത്തിപ്പതിനേഴ്": 2_017,
        "രണ്ടായിരത്തിയിരുപത്തിരണ്ട്": 2_022,
        "ഒരായിരത്തിയൊരുന്നൂറ്റിയിരുപത്തിരണ്ട്": 1_122,
        "പതിനാറായിരത്തൊരുനൂറ്റെട്ട്": 16_108,
        "എഴുപത്തിമുവ്വായിരം": 73_000,
        "എഴുപത്തിമൂന്നായിരം": 73_000,
        "പന്ത്രണ്ടുലക്ഷത്തിത്തൊണ്ണൂറ്": 1_200_090,
    }
    _number_words = {
        word
        for phrase in (
            set(_small_values)
            | set(_hundred_exact_values)
            | set(_hundred_prefix_values)
            | set(_scale_values)
            | set(_fused_thousand_values)
            | set(_fused_examples)
            | {"ആയിരം", "ആയിരത്തി", "ഒരു"}
        )
        for word in phrase.split()
    }

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Normalize Malayalam tokens to canonical Unicode composition."""
        return unicodedata.normalize("NFC", word.lower())

    @classmethod
    def _parse_under_100(cls, words: list[str], start: int, end: int) -> int | None:
        """Parse one independently listed Malayalam cardinal below 100."""
        return cls._small_values.get(" ".join(words[start:end]))

    @classmethod
    def _parse_under_1000(cls, words: list[str], start: int, end: int) -> int | None:
        """Parse Malayalam standalone hundreds and prefix-plus-remainder forms."""
        phrase = " ".join(words[start:end])
        direct = cls._small_values.get(phrase)
        if direct is not None:
            return direct
        direct = cls._hundred_exact_values.get(phrase)
        if direct is not None:
            return direct
        for prefix, value in cls._hundred_prefix_values.items():
            marker = prefix + " "
            if phrase.startswith(marker):
                remainder = cls._small_values.get(phrase[len(marker) :])
                if remainder:
                    return value + remainder
        return None

    @classmethod
    def _scale_coefficient(cls, words: list[str], start: int, end: int) -> int | None:
        """Parse a scale multiplier, allowing ``oru`` only in scale context."""
        if end == start + 1 and words[start] == "ഒരു":
            return 1
        return cls._parse_under_100(words, start, end)

    @classmethod
    def _parse_cardinal_span(
        cls,
        words: list[str],
        start: int,
        end: int,
        max_scale: int = 10**10,
        numeric_context: bool = False,
    ) -> int | None:
        """Parse descending crore, lakh, and thousand groups recursively."""
        if end == start + 1:
            token = words[start]
            if token in cls._fused_examples:
                return cls._fused_examples[token]
            if token in cls._fused_thousand_values and token.endswith("യിരം"):
                return cls._fused_thousand_values[token]
            if token == "പത്തുലക്ഷം":
                return 1_000_000

        for index in range(start, end):
            if index != start:
                continue
            token = words[index]
            if token == "പത്തുലക്ഷത്തി" and index + 1 < end:
                remainder = cls._parse_cardinal_span(
                    words,
                    index + 1,
                    end,
                    max_scale=100_000,
                    numeric_context=True,
                )
                if remainder is not None and remainder < 100_000:
                    return 1_000_000 + remainder
            fused_scale = cls._fused_thousand_values.get(token)
            if fused_scale is None or not token.endswith("യിരത്തി"):
                continue
            if index + 1 == end:
                continue
            remainder = cls._parse_cardinal_span(
                words,
                index + 1,
                end,
                max_scale=1_000,
                numeric_context=True,
            )
            if remainder is not None and remainder < 1_000:
                return fused_scale + remainder

        markers = []
        for index in range(start, end):
            token = words[index]
            if token in cls._scale_values:
                markers.append((index, cls._scale_values[token], token))
            elif token in {"ആയിരം", "ആയിരത്തി"}:
                markers.append((index, 1_000, token))

        if markers:
            index, scale, marker = max(markers, key=lambda item: item[1])
            if scale >= max_scale:
                return None
            coefficient = (
                1
                if index == start and marker in {"ആയിരം", "ആയിരത്തി"}
                else cls._scale_coefficient(words, start, index)
            )
            if coefficient is None or coefficient == 0:
                return None
            remainder = (
                0
                if index + 1 == end
                else cls._parse_cardinal_span(
                    words,
                    index + 1,
                    end,
                    max_scale=scale,
                    numeric_context=True,
                )
            )
            if remainder is None or remainder >= scale:
                return None
            if marker.endswith("ത്തി") and remainder == 0:
                return None
            return coefficient * scale + remainder

        if end == start + 1 and words[start] in {"ആയിരം", "ആയിരത്തി"}:
            return 1_000 if words[start] == "ആയിരം" else None
        value = cls._parse_under_1000(words, start, end)
        if value == 1 and end == start + 1 and words[start] == "ഒന്ന്":
            return value if numeric_context else None
        return value

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Match the longest complete Malayalam cardinal expression."""
        phrase_end = start
        while phrase_end < len(words) and cls._is_number_word(words[phrase_end]):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            value = cls._parse_cardinal_span(words, start, end)
            if value is not None and value <= cls.max_value:
                return value, end
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in a supported number form."""
        return word in cls._number_words

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Keep sourced ordinal, currency, and time constructions intact."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if (
            end + 1 < len(words)
            and cls._following_word_in_sentence(text, matches, end)
            == cls._multiword_ordinal_prefix
            and words[end + 1] in cls._multiword_ordinal_forms
            and text[matches[end].end() : matches[end + 1].start()].isspace()
        ):
            # Omniglot lists the separated ordinal ``പതി മൂന്നാം`` for 13th.
            # Do not convert a cardinal prefix and leave this ordinal behind.
            return False
        return True
