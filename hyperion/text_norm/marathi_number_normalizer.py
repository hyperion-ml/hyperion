"""Marathi cardinal, decimal, percentage, and currency normalization.

The lexical table through 100 follows the published Marathi number charts.
The forward parser uses explicitly listed cardinal and scale forms; its
language-specific grammar does not derive its vocabulary from the reverse
normalizer. Ordinals, dates, and times remain outside this converter.

References:
https://www.omniglot.com/language/numbers/marathi.htm
https://tristrumtuttle.com/Marathi-for-English-Speakers-Textbook/PART-2-GRAMMAR/08-numbers-1-to-100/
https://tristrumtuttle.com/Marathi-for-English-Speakers-Textbook/PART-2-GRAMMAR/16-conjunctions/
https://www.bmmshala.net/sites/default/files/Level_2_Full_0.pdf
https://www.unicode.org/cldr/cldr-aux/charts/29/verify/numbers/mr.html
https://github.com/AI4Bharat/indic-numtowords
https://cdn1.byjus.com/wp-content/uploads/2019/06/Maharashtra-board-class-5-Maths-Textbook-Marathi-Medium.pdf
https://www.maa.ac.in/documents/bridgecourse2023/mar/Marathi_SetuAbhyas_Std_9.pdf
https://shabdakosh.marathi.gov.in/node/69762
https://bharatskills.gov.in/pdf/E_Books/CTS/91/Marathi/WCS/Technician%20Medical%20Electronics%20-%202nd%20Year%20%28Session%202022%20New%20Syllabus%29.pdf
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

_MARATHI_SMALL_NUMBERS = (
    "शून्य",
    "एक",
    "दोन",
    "तीन",
    "चार",
    "पाच",
    "सहा",
    "सात",
    "आठ",
    "नऊ",
    "दहा",
    "अकरा",
    "बारा",
    "तेरा",
    "चौदा",
    "पंधरा",
    "सोळा",
    "सतरा",
    "अठरा",
    "एकोणीस",
    "वीस",
    "एकवीस",
    "बावीस",
    "तेवीस",
    "चोवीस",
    "पंचवीस",
    "सव्वीस",
    "सत्तावीस",
    "अठ्ठावीस",
    "एकोणतीस",
    "तीस",
    "एकतीस",
    "बत्तीस",
    "तेहेतीस",
    "चौतीस",
    "पस्तीस",
    "छत्तीस",
    "सदतीस",
    "अडतीस",
    "एकोणचाळीस",
    "चाळीस",
    "एकेचाळीस",
    "बेचाळीस",
    "त्रेचाळीस",
    "चव्वेचाळीस",
    "पंचेचाळीस",
    "सेहेचाळीस",
    "सत्तेचाळीस",
    "अठ्ठेचाळीस",
    "एकोणपन्नास",
    "पन्नास",
    "एकावन्न",
    "बावन्न",
    "त्रेपन्न",
    "चौपन्न",
    "पंचावन्न",
    "छप्पन्न",
    "सत्तावन्न",
    "अठ्ठावन्न",
    "एकोणसाठ",
    "साठ",
    "एकसष्ट",
    "बासष्ट",
    "त्रेसष्ट",
    "चौसष्ट",
    "पासष्ट",
    "सहासष्ट",
    "सदुसष्ट",
    "अडुसष्ट",
    "एकोणसत्तर",
    "सत्तर",
    "एकाहत्तर",
    "बाहत्तर",
    "त्र्याहत्तर",
    "चौऱ्याहत्तर",
    "पंच्याहत्तर",
    "शहात्तर",
    "सत्याहत्तर",
    "अठ्ठ्याहत्तर",
    "एकोणऐंशी",
    "ऐंशी",
    "एक्याऐंशी",
    "ब्याऐंशी",
    "त्र्याऐंशी",
    "चौऱ्याऐंशी",
    "पंच्याऐंशी",
    "शहाऐंशी",
    "सत्याऐंशी",
    "अठ्ठ्याऐंशी",
    "एकोणनव्वद",
    "नव्वद",
    "एक्याण्णव",
    "ब्याण्णव",
    "त्र्याण्णव",
    "चौऱ्याण्णव",
    "पंच्याण्णव",
    "शहाण्णव",
    "सत्याण्णव",
    "अठ्ठाण्णव",
    "नव्याण्णव",
    "शंभर",
)

_MARATHI_SMALL_VALUES = {
    word: value for value, word in enumerate(_MARATHI_SMALL_NUMBERS)
}
_MARATHI_SMALL_VALUES.update(
    {
        # Attested spellings in the Learn Marathi 1–100 table that differ from
        # the reverse normalizer's chosen spellings.
        "तेत्तीस": 33,
        "सत्तातीस": 37,
        "एकचाळीस": 41,
        "पंचासष्ट": 65,
        "सत्तासष्ट": 67,
        "त्रिहत्तर": 73,
        "सहाहत्तर": 76,
        "पंचाहत्तर": 75,
        "शहात्तर": 76,
        "पंच्याऐंशी": 85,
    }
)

_MARATHI_HUNDREDS = {
    "शंभर": 100,
    "एकशे": 100,
    "दोनशे": 200,
    "तीनशे": 300,
    "चारशे": 400,
    "पाचशे": 500,
    "सहाशे": 600,
    "सातशे": 700,
    "आठशे": 800,
    "नऊशे": 900,
}

_MARATHI_SCALES = {"हजार": 1_000, "लाख": 100_000, "कोटी": 10_000_000}

_MARATHI_MONTHS = frozenset(
    {
        "जानेवारी",
        "फेब्रुवारी",
        "मार्च",
        "एप्रिल",
        "मे",
        "जून",
        "जुलै",
        "ऑगस्ट",
        "सप्टेंबर",
        "ऑक्टोबर",
        "नोव्हेंबर",
        "डिसेंबर",
    }
)


class MarathiDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Marathi cardinal integer tokens.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _small = _MARATHI_SMALL_NUMBERS
    _hundreds = {
        1: "एकशे",
        2: "दोनशे",
        3: "तीनशे",
        4: "चारशे",
        5: "पाचशे",
        6: "सहाशे",
        7: "सातशे",
        8: "आठशे",
        9: "नऊशे",
    }
    _devanagari_digits = str.maketrans("०१२३४५६७८९", "0123456789")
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
    _USD_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?"
    )
    _USD_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>(?i:USD|US\$))\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_USD_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_USD_NUMBER_TEXT})\s*"
        rf"(?P<suffix>(?i:USD|US\$)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _USD_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:(?:USD|US\$)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:USD|US\$))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _ADDITIONAL_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?:{_INR_CANDIDATE_PATTERN.pattern}|{_USD_CANDIDATE_PATTERN.pattern})",
        flags=_INR_CANDIDATE_PATTERN.flags | _USD_CANDIDATE_PATTERN.flags,
    )

    def __call__(self, text: str) -> str:
        """Expand supported cardinals, decimals, signs, percentages, and currencies.

        Args:
            text: Text containing ASCII or Devanagari decimal digits.

        Returns:
            Text with supported integers spelled in Marathi.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._ADDITIONAL_CURRENCY_CANDIDATE_PATTERN,
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_usd_amounts(text)
        text = self._replace_inr_amounts(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="दशांशचिन्ह",
            negative_word="ऋण",
            positive_word="धन",
            percent_words=" टक्के",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = text.translate(self._devanagari_digits)
        text = self._number_pattern.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Validate one complete numeric, INR, or USD expression."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer, _, _, _ = scientific
            return len(integer) == 1 and integer != "0"
        return (
            cls._is_supported_usd_amount(token)
            or cls._is_supported_inr_amount(token)
            or BaseNumberNormalizer._is_supported_decimal_percent_expression(
                token,
                max_value=cls.max_value,
                decimal_separators=(".",),
                ambiguous_three_digit_fraction=False,
                allow_positive_sign=True,
            )
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse scientific notation using Marathi's period decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render normalized scientific notation as a Marathi scoring phrase."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        coefficient = int(integer)
        if not 1 <= coefficient <= 9:
            return match.group()

        mantissa = self._spell(coefficient)
        if fraction:
            mantissa += " दशांशचिन्ह " + " ".join(
                self._spell(int(digit)) for digit in fraction
            )
        if sign in {"-", "−"}:
            mantissa = "ऋण " + mantissa
        elif sign == "+":
            mantissa = "धन " + mantissa

        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "ऋण " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "धन " + exponent_words
        return f"{mantissa} गुणिले दहाचा घात {exponent_words}"

    @classmethod
    def _parse_inr_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse Indian comma grouping and exact two-digit paise amounts."""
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
            integer_digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit != ","
            )
            fractional_digits = "".join(
                str(unicodedata.decimal(digit)) for digit in fraction_text
            )
            if not integer_digits or (
                len(integer_digits) > 1 and integer_digits.startswith("0")
            ):
                return None
            rupees = int(integer_digits)
            paise = int(fractional_digits.ljust(2, "0")) if fractional_digits else 0
        except (ValueError, TypeError):
            return None
        if rupees > cls.max_value:
            return None
        return rupees, paise

    @classmethod
    def _is_supported_inr_amount(cls, token: str) -> bool:
        """Check a complete amount identified as Indian rupees."""
        match = cls._INR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_inr_amount(amount) is not None

    @classmethod
    def _parse_usd_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse explicit USD amounts exactly with Indian or Western grouping."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        if decimal_mark and (not fraction_text or len(fraction_text) > 2):
            return None
        groups = integer_text.split(",")
        if len(groups) > 1:
            western = 1 <= len(groups[0]) <= 3 and all(
                len(group) == 3 for group in groups[1:]
            )
            indian = (
                1 <= len(groups[0]) <= 3
                and len(groups[-1]) == 3
                and all(len(group) == 2 for group in groups[1:-1])
            )
            if not (western or indian):
                return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(digit))
                for digit in integer_text
                if digit != ","
            )
            fractional_digits = "".join(
                str(unicodedata.decimal(digit)) for digit in fraction_text
            )
            if not integer_digits or (
                len(integer_digits) > 1 and integer_digits.startswith("0")
            ):
                return None
            dollars = int(integer_digits)
            cents = int(fractional_digits.ljust(2, "0")) if fractional_digits else 0
        except (ValueError, TypeError):
            return None
        if dollars > cls.max_value:
            return None
        return dollars, cents

    @classmethod
    def _is_supported_usd_amount(cls, token: str) -> bool:
        """Check a complete explicitly identified USD amount."""
        match = cls._USD_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_usd_amount(amount) is not None

    def _replace_usd_amounts(self, text: str) -> str:
        """Render USD amounts with Marathi dollar and cent forms."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_usd_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            dollars, cents = self._parse_usd_amount(amount)
            if dollars == 1:
                parts = [self._spell(dollars), "यूएस डॉलर"]
            else:
                parts = [self._spell(dollars), "यूएस डॉलर्स"]
            if cents:
                parts.extend((self._spell(cents), "सेंट" if cents == 1 else "सेंट्स"))
            words = " ".join(parts)
            sign = match.group("sign_before") or match.group("sign_after")
            if sign in {"-", "−"}:
                words = "ऋण " + words
            elif sign == "+":
                words = "धन " + words
            return words

        return self._USD_AMOUNT_PATTERN.sub(replace, text)

    def _replace_inr_amounts(self, text: str) -> str:
        """Render explicitly marked INR amounts using रुपये and पैसे."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_inr_amount(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            rupees, paise = self._parse_inr_amount(amount)
            parts = []
            if rupees or not paise:
                parts.append(self._spell(rupees))
                parts.append("रुपया" if rupees == 1 else "रुपये")
            if paise:
                parts.append(self._spell(paise))
                parts.append("पैसा" if paise == 1 else "पैसे")
            words = " ".join(parts)
            sign = match.group("sign_before") or match.group("sign_after")
            if sign in {"-", "−"}:
                words = "ऋण " + words
            elif sign == "+":
                words = "धन " + words
            return words

        return self._INR_AMOUNT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._small[value]
        hundreds, remainder = divmod(value, 100)
        prefix = "शंभर" if hundreds == 1 and not remainder else self._hundreds[hundreds]
        return prefix if not remainder else f"{prefix} {self._small[remainder]}"

    def _scale(self, count: int, scale: str) -> str:
        count_words = self._spell(count)
        if scale == "crore":
            return f"{count_words} कोटी"
        if scale == "billion":
            return f"{count_words} अब्ज"
        if scale == "kharv":
            return f"{count_words} खर्व"
        if scale == "lakh":
            return f"{count_words} लाख"
        if scale == "thousand":
            return f"{count_words} हजार"
        raise ValueError(f"Unknown Marathi scale: {scale}")

    def _spell(self, value: int) -> str:
        if value < 1_000:
            return self._under_thousand(value)
        parts = []
        for scale_value, scale_name in (
            (100_000_000_000, "kharv"),
            (1_000_000_000, "billion"),
            (10_000_000, "crore"),
            (100_000, "lakh"),
            (1_000, "thousand"),
        ):
            count, value = divmod(value, scale_value)
            if count:
                parts.append(self._scale(count, scale_name))
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class MarathiWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert supported Marathi cardinal word expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = MarathiDigitsToWordsNumberNormalizer
    max_value = 10_000_000
    _number_words = set(_MARATHI_SMALL_VALUES) | set(_MARATHI_HUNDREDS)
    _number_words.update(_MARATHI_SCALES)
    _unsupported_number_prefix_words = frozenset(
        {"सन", "सन्", "संवत", "संवत्", "ईसवीसन", "ईसवी"}
    )
    _unsupported_number_context_words = (
        frozenset({"सन", "सन्", "संवत", "संवत्", "तारीख", "तारखेला", "दिनांक"})
        | _MARATHI_MONTHS
    )
    _irregular_ordinals = frozenset(
        {
            "पहिला",
            "पहिली",
            "पहिले",
            "पहिल्या",
            "दुसरा",
            "दुसरी",
            "दुसरे",
            "दुसऱ्या",
            "तिसरा",
            "तिसरी",
            "तिसरे",
            "तिसऱ्या",
            "चौथा",
            "चौथी",
            "चौथे",
            "चौथ्या",
            "प्रथम",
            "द्वितीय",
            "तृतीय",
            "चतुर्थ",
        }
    )
    # Omniglot lists -वा ordinals from five onward. Marathi ordinal adjectives
    # inflect for gender and case, so include the common corresponding endings.
    _ordinal_suffixes = (
        "ाव्या",
        "ावी",
        "ावे",
        "ावा",
        "आव्या",
        "आवी",
        "आवे",
        "आवा",
        "व्या",
        "वी",
        "वे",
        "वा",
    )
    _ordinal_stem_aliases = frozenset({"विस", "एकविस", "बाविस", "तेविस", "चोविस"})

    @classmethod
    def _is_ordinal_word(cls, word: str | None) -> bool:
        """Recognize sourced irregular ordinals and number-derived forms."""
        if not word:
            return False
        if word in cls._irregular_ordinals:
            return True
        for suffix in cls._ordinal_suffixes:
            if word.endswith(suffix):
                stem = word[: -len(suffix)]
                if stem in cls._number_words or stem in cls._ordinal_stem_aliases:
                    return True
                # Some source-listed forms shorten long ई before the ordinal
                # suffix (for example, वीस -> विसावा).
                for shortened, cardinal_ending in (
                    ("विस", "वीस"),
                    ("णिस", "णीस"),
                    ("तिस", "तीस"),
                ):
                    if (
                        stem.endswith(shortened)
                        and stem[: -len(shortened)] + cardinal_ending
                        in cls._number_words
                    ):
                        return True
        return False

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # Defer the ambiguous एक decision until source separators and adjacent
        # tokens are available in _accept_number_span_in_text.
        return True

    @classmethod
    def _is_clear_number_list(
        cls, text: str, matches: list[re.Match[str]], index: int
    ) -> bool:
        """Check whether ``एक`` is an item in a comma/conjunction number list."""

        def word_at(token_index: int) -> str:
            if token_index < 0 or token_index >= len(matches):
                return ""
            return cls._normalize_word(matches[token_index].group())

        def gap_at(left: int, right: int) -> str:
            gap = text[matches[left].end() : matches[right].start()]
            return "" if cls._contains_sentence_boundary(gap) else gap

        next_word = word_at(index + 1)
        if next_word and cls._is_number_word(next_word):
            if "," in gap_at(index, index + 1):
                return True
        if (
            next_word in {"आणि", "किंवा"}
            and cls._is_number_word(word_at(index + 2))
            and gap_at(index, index + 1)
            and gap_at(index + 1, index + 2)
        ):
            return True

        previous_word = word_at(index - 1)
        following_gap = (
            text[matches[index].end() : matches[index + 1].start()]
            if index + 1 < len(matches)
            else ""
        )
        is_final_list_item = index + 1 == len(
            matches
        ) or cls._contains_sentence_boundary(following_gap)
        if previous_word and cls._is_number_word(previous_word):
            if "," in gap_at(index - 1, index) and is_final_list_item:
                return True
        return (
            previous_word in {"आणि", "किंवा"}
            and cls._is_number_word(word_at(index - 2))
            and gap_at(index - 2, index - 1)
            and gap_at(index - 1, index)
            and is_final_list_item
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
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if (
            end == start + 1
            and words[start] == "एक"
            and not cls._is_clear_number_list(text, matches, start)
        ):
            return False
        previous = cls._previous_word_in_sentence(text, matches, start)
        if previous in {"दशांश", "टक्के"}:
            return False
        following = cls._following_word_in_sentence(text, matches, end)
        return not cls._is_ordinal_word(following)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        total = 0
        current = 0
        has_current = False
        last_scale = float("inf")
        index = start
        consumed = False
        needs_group_number = False
        while index < len(words) and cls._is_number_word(words[index]):
            word = words[index]
            if word in _MARATHI_SCALES:
                scale = _MARATHI_SCALES[word]
                if (
                    scale >= last_scale
                    or current > 999
                    or (has_current and current == 0)
                ):
                    return None
                coefficient = current if has_current else 1
                total += coefficient * scale
                current = 0
                has_current = False
                last_scale = scale
                consumed = True
                needs_group_number = True
            elif word in _MARATHI_HUNDREDS:
                if current or last_scale < 1_000:
                    return None
                current = _MARATHI_HUNDREDS[word]
                has_current = True
                consumed = True
                needs_group_number = False
            else:
                value = _MARATHI_SMALL_VALUES[word]
                if value == 0:
                    if consumed or index != start:
                        return None
                    current = 0
                    has_current = True
                elif current >= 100 and value < 100:
                    current += value
                    has_current = True
                elif current == 0 and (not consumed or needs_group_number):
                    current = value
                    has_current = True
                    needs_group_number = False
                else:
                    return None
                consumed = True
            index += 1

        if not consumed:
            return None
        return total + current, index
