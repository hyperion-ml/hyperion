"""Nepali cardinal and scientific numeric-expression normalization.

References:
https://pressbooks.bccampus.ca/nepali/chapter/chapter-1-unit-9-numerals/
https://www.omniglot.com/language/numbers/nepali.htm
https://www.nepalilanguage.org/numbers/
https://omniglot.com/language/numbers/nepali.htm
https://nepalindata.com/media/resources/items/15/bNepals_cultural_convention_for_information_technology_data_book.pdf
https://giwmscdntwo.gov.np/media/pdf_upload/47_u9b1ydv.pdf
https://docs.steinhardt.nyu.edu/pdfs/metrocenter/atn293/physics/hs_physics_nepali.pdf
https://www.nrb.org.np/forex
https://www.nrb.org.np/contents/uploads/2022/10/CBDC-for-Nepal.pdf
https://taksarnews.com/2026/10/94735/

Scientific notation uses ``गुणा दसको घाताङ्क`` (multiply by ten to the
exponent), with digitwise decimal mantissas and signed cardinal exponents.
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

_SMALL = (
    "शून्य",
    "एक",
    "दुई",
    "तीन",
    "चार",
    "पाँच",
    "छ",
    "सात",
    "आठ",
    "नौ",
    "दस",
    "एघार",
    "बाह्र",
    "तेह्र",
    "चौध",
    "पन्ध्र",
    "सोह्र",
    "सत्र",
    "अठार",
    "उन्नाइस",
)

_TWENTY_TO_NINETY_NINE = (
    "",
    "",
    "बीस",
    "तीस",
    "चालिस",
    "पचास",
    "साठी",
    "सत्तरी",
    "असी",
    "नब्बे",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "एक्काइस",
    "बाइस",
    "तेइस",
    "चौबिस",
    "पच्चिस",
    "छब्बिस",
    "सत्ताइस",
    "अट्ठाइस",
    "उनन्तिस",
    "तीस",
    "एकतिस",
    "बत्तिस",
    "तेत्तिस",
    "चौतिस",
    "पैँतिस",
    "छत्तिस",
    "सैँतिस",
    "अठतिस",
    "उनन्चालिस",
    "चालिस",
    "एकचालिस",
    "बयालिस",
    "त्रिचालिस",
    "चवालिस",
    "पैँतालिस",
    "छयालिस",
    "सतचालिस",
    "अठचालिस",
    "उनन्चास",
    "पचास",
    "एकाउन्न",
    "बाउन्न",
    "त्रिपन्न",
    "चवन्न",
    "पचपन्न",
    "छपन्न",
    "सन्ताउन्न",
    "अन्ठाउन्न",
    "उनसट्ठी",
    "साठी",
    "एकसट्ठी",
    "बयसट्ठी",
    "त्रिसट्ठी",
    "चौसट्ठी",
    "पैँसट्ठी",
    "छयसट्ठी",
    "सतसट्ठी",
    "अठसट्ठी",
    "उनन्सत्तरी",
    "सत्तरी",
    "एकहत्तर",
    "बहत्तर",
    "त्रिहत्तर",
    "चौहत्तर",
    "पचहत्तर",
    "छयहत्तर",
    "सतहत्तर",
    "अठहत्तर",
    "उनासी",
    "असी",
    "एकासी",
    "बयासी",
    "त्रियासी",
    "चौरासी",
    "पचासी",
    "छयासी",
    "सतासी",
    "अठासी",
    "उनान्नब्बे",
    "नब्बे",
    "एकान्नब्बे",
    "बयान्नब्बे",
    "त्रियान्नब्बे",
    "चौरान्नब्बे",
    "पन्चान्नब्बे",
    "छयान्नब्बे",
    "सन्तान्नब्बे",
    "अन्ठान्नब्बे",
    "उनान्सय",
)

_SCALES = (
    (100_000_000_000, "खर्ब"),
    (1_000_000_000, "अर्ब"),
    (10_000_000, "करोड"),
    (100_000, "लाख"),
    (1_000, "हजार"),
)


class NepaliDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Nepali cardinal and validated numeric expressions.

    Supports period decimals, signs, percentages, and scientific notation.
    Explicit NPR and INR amounts include rupees and paisa; explicit BTN
    whole-unit amounts use the CLDR Nepali currency name. BTN fractional
    amounts remain unchanged because a Nepali chetrum rendering is not
    validated. Explicitly coded foreign currencies listed in current Nepal
    Rastra Bank exchange-rate reporting use Nepali names attested in Nepali
    financial reporting. Fractional amounts are read digitwise rather than
    converted to minor-unit names. Explicit numeric ordinals are supported
    for 1–100 using the sourced irregular forms and suffix rules.

    Attributes:
        max_value: Largest value representable with the configured kharab scale.
    """

    max_value = 9_999_999_999_999
    _small = _SMALL
    _twenty_to_ninety_nine = _TWENTY_TO_NINETY_NINE
    _scales = _SCALES
    _npr_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>NPR|रु\.?)[ \u00a0\u202f]*"
        r"(?P<prefix_amount>\d[\d,]*(?:\.\d{1,2})?)|"
        r"(?P<suffix_amount>\d[\d,]*(?:\.\d{1,2})?)"
        r"[ \u00a0\u202f]*(?P<suffix>NPR|रु\.?))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _btn_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>BTN)[ \u00a0\u202f]*(?P<prefix_amount>\p{Nd}[\p{Nd},]*)|"
        r"(?P<suffix_amount>\p{Nd}[\p{Nd},]*)[ \u00a0\u202f]*(?P<suffix>BTN))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,/\-−–—]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _BTN_AMOUNT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*BTN\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?\s*BTN)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ORDINAL_DIGITS_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<digits>\p{Nd}+)[ \u00a0\u202f]*(?P<suffix>औँ|ौँ)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _ORDINAL_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"\p{Nd}+(?:[.,]\p{Nd}+)*[ \u00a0\u202f]*(?:औँ|ौँ)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _inr_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>INR|₹)[ \u00a0\u202f]*"
        r"(?P<prefix_amount>\p{Nd}[\p{Nd},]*(?:\.\p{Nd}{1,2})?)|"
        r"(?P<suffix_amount>\p{Nd}[\p{Nd},]*(?:\.\p{Nd}{1,2})?)"
        r"[ \u00a0\u202f]*(?P<suffix>INR|₹))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,/\-−–—]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _foreign_currency_names = {
        "USD": "अमेरिकी डलर",
        "EUR": "युरोपियन युरो",
        "GBP": "पाउण्ड स्टर्लिङ",
        "CHF": "स्विस फ्राङ्क",
        "AUD": "अष्ट्रेलियाली डलर",
        "CAD": "क्यानेडियन डलर",
        "SGD": "सिंगापुर डलर",
        "JPY": "जापानी येन",
        "CNY": "चिनियाँ युआन",
        "SAR": "साउदी रियाल",
        "QAR": "कतारी रियाल",
        "THB": "थाई भाट",
        "AED": "यूएई दिराम",
        "MYR": "मलेसियाली रिङ्गित",
        "KRW": "दक्षिण कोरियाली वोन",
        "SEK": "स्विडेनी क्रोनर",
        "DKK": "डेनिस क्रोनर",
        "HKD": "हङकङ डलर",
        "KWD": "कुवेती दिनार",
        "BHD": "बहराइनी दिनार",
        "OMR": "ओमानी रियाल",
    }
    _foreign_currency_codes = "|".join(_foreign_currency_names)
    _foreign_currency_fraction_digits = {
        "JPY": 0,
        "KRW": 0,
        "KWD": 3,
        "BHD": 3,
        "OMR": 3,
    }
    _scientific_literal = (
        r"(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*\p{Nd}{2}"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*\s*[+\-−]?\p{Nd}+))"
    )
    _foreign_currency_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign_before>[+\-−]?)"
        rf"(?:(?P<prefix>{_foreign_currency_codes})[ \u00a0\u202f]*"
        r"(?P<sign_after>[+\-−]?)[ \u00a0\u202f]*"
        r"(?P<prefix_amount>\p{Nd}[\p{Nd},]*(?:\.\p{Nd}+)?)|"
        r"(?P<suffix_amount>\p{Nd}[\p{Nd},]*(?:\.\p{Nd}+)?)"
        rf"[ \u00a0\u202f]*(?P<suffix>{_foreign_currency_codes}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,/\-−–—]\p{Nd}|[%％])",
        flags=regex.IGNORECASE,
    )
    _foreign_currency_scientific_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign_before>[+\-−]?)"
        rf"(?:(?P<prefix>{_foreign_currency_codes})[ \u00a0\u202f]*"
        r"(?P<sign_after>[+\-−]?)[ \u00a0\u202f]*"
        rf"(?P<prefix_number>{_scientific_literal})|"
        rf"(?P<suffix_number>{_scientific_literal})"
        rf"[ \u00a0\u202f]*(?P<suffix>{_foreign_currency_codes}))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％])",
        flags=regex.IGNORECASE,
    )
    _FOREIGN_CURRENCY_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        rf"[+\-−]{{0,2}}\s*(?:{_foreign_currency_codes})\s*[+\-−]{{0,2}}\s*"
        r"\p{Nd}+(?:[.,]\p{Nd}+)?(?:[\-−–—]\p{Nd}+)?(?:\s*[%％])?|"
        r"[+\-−]{0,2}\s*\p{Nd}+(?:[.,]\p{Nd}+)?"
        rf"(?:[\-−–—]\p{{Nd}}+)?\s*(?:{_foreign_currency_codes})(?:\s*[%％])?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,/\-−–—]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _INR_AMOUNT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:INR|₹)\s*[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,]\p{Nd}+)?\s*(?:INR|₹))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _NPR_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:NPR|रु\.?)\s*[+\-−]?"
        r"(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:\.\p{Nd}+)?|\.\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*(?:NPR|रु\.?))(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Expand supported Nepali numeric expressions.

        Args:
            text: Text containing Nepali cardinal expressions.

        Returns:
            Text with supported integers, decimals, percentages, negative
            values, and explicitly identified currency amounts written in
            Nepali.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            "NPR|INR|BTN|" + self._foreign_currency_codes + r"|₹|रु\.?|Nu\.?|भा\.रु\.?",
            scale_pattern=r"खरब|अर्ब|करोड|लाख|हजार|हज़ार",
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = self._replace_numeric_ordinals(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_foreign_currency_scientific(text)
        text = self._replace_btn(text)
        text = self._replace_npr(text)
        text = self._replace_inr(text)
        text = self._replace_foreign_currencies(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="दशमलव",
            negative_word="ऋणात्मक",
            percent_words=" प्रतिशत",
            grouping_separators=(",",),
            fractional_reading="digits",
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    def _replace_numeric_ordinals(self, text: str) -> str:
        """Render explicit Nepali numeric ordinals in the validated 1–100 range."""

        def replace(match: regex.Match[str]) -> str:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in match.group("digits")
            )
            if len(digits) > 3:
                return match.group()
            if len(digits) > 1 and digits.startswith("0"):
                return match.group()
            value = int(digits)
            if not 1 <= value <= 100:
                return match.group()
            return self._spell_ordinal(value)

        return self._ORDINAL_DIGITS_PATTERN.sub(replace, text)

    def _spell_ordinal(self, value: int) -> str:
        """Apply sourced Nepali ordinal forms to supported cardinal values."""
        irregular = {
            1: "पहिलो",
            2: "दोस्रो",
            3: "तेस्रो",
            4: "चौथो",
            6: "छैटौँ",
            9: "नवौँ",
            59: "उनन्साठिऔँ",
            100: "सयौँ",
        }
        if value in irregular:
            return irregular[value]
        cardinal = self._spell(value)
        if cardinal.endswith("ी"):
            return cardinal[:-1] + "िऔँ"
        return cardinal + "ौँ"

    @staticmethod
    def _valid_npr_integer(integer: str) -> bool:
        groups = integer.split(",")
        if any(not group.isdecimal() for group in groups):
            return False
        if len(groups) == 1:
            return len(groups[0]) == 1 or not groups[0].startswith(("0", "०"))
        western = 1 <= len(groups[0]) <= 3 and all(
            len(group) == 3 for group in groups[1:]
        )
        south_asian = (
            1 <= len(groups[0]) <= 2
            and all(len(group) == 2 for group in groups[1:-1])
            and len(groups[-1]) == 3
        )
        return (western or south_asian) and not groups[0].startswith(("0", "०"))

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        ordinal = cls._ORDINAL_DIGITS_PATTERN.fullmatch(token)
        if ordinal is not None:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in ordinal.group("digits")
            )
            if len(digits) > 3:
                return False
            return (len(digits) == 1 or not digits.startswith("0")) and 1 <= int(
                digits
            ) <= 100
        foreign_match = cls._foreign_currency_pattern.fullmatch(token)
        foreign_scientific_match = cls._foreign_currency_scientific_pattern.fullmatch(
            token
        )
        if foreign_scientific_match is not None:
            if foreign_scientific_match.group(
                "sign_before"
            ) and foreign_scientific_match.group("sign_after"):
                return False
            scientific = cls._scientific_components(
                foreign_scientific_match.group("prefix_number")
                or foreign_scientific_match.group("suffix_number")
            )
            if scientific is None:
                return False
            _, integer, _, _, _ = scientific
            return not (len(integer) > 1 and integer.startswith("0"))
        if foreign_match is not None:
            if foreign_match.group("sign_before") and foreign_match.group("sign_after"):
                return False
            match = foreign_match
        else:
            match = cls._npr_pattern.fullmatch(token)
            if match is None:
                match = cls._btn_pattern.fullmatch(token)
            if match is None:
                match = cls._inr_pattern.fullmatch(token)
        if match is not None:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, _, fraction = amount.partition(".")
            if not cls._valid_npr_integer(integer):
                return False
            value = int(
                "".join(
                    str(unicodedata.decimal(char)) for char in integer if char != ","
                )
            )
            fraction_limit = 2
            if foreign_match is not None:
                code = (
                    foreign_match.group("prefix") or foreign_match.group("suffix")
                ).upper()
                fraction_limit = cls._foreign_currency_fraction_digits.get(code, 2)
            return value <= cls.max_value and len(fraction) <= fraction_limit
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer, _, _, _ = scientific
            return not (len(integer) > 1 and integer.startswith("0"))
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
        )

    def _replace_inr(self, text: str) -> str:
        """Render explicitly identified Indian-rupee amounts in Nepali."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, dot, fraction = amount.partition(".")
            if not self._valid_npr_integer(integer):
                return match.group()
            try:
                value = int(
                    "".join(
                        str(unicodedata.decimal(char))
                        for char in integer
                        if char != ","
                    )
                )
            except ValueError:
                return match.group()
            if value > self.max_value:
                return match.group()
            words = self._spell(value) if value or not (dot and int(fraction)) else ""
            if value or not (dot and int(fraction)):
                words += " रुपियाँ"
            if dot and int(fraction):
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
                paisa = int(fraction_digits.ljust(2, "0"))
                words = f"{words} {self._spell(paisa)} पैसा".strip()
            if match.group("sign") in {"-", "−"}:
                words = "ऋणात्मक " + words
            elif match.group("sign") == "+":
                words = "धनात्मक " + words
            return words

        return self._inr_pattern.sub(replace, text)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Nepali period-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0"):
            return match.group()
        mantissa_text = integer + ("." + fraction if fraction else "")
        mantissa = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa_text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="दशमलव",
            negative_word="",
            percent_words="",
            fractional_reading="digits",
        )
        exponent_words = self._spell(int(exponent))
        if sign in {"-", "−"}:
            mantissa = "ऋणात्मक " + mantissa
        elif sign == "+":
            mantissa = "धनात्मक " + mantissa
        if exponent_sign in {"-", "−"}:
            exponent_words = "ऋणात्मक " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "धनात्मक " + exponent_words
        return f"{mantissa} गुणा दसको घाताङ्क {exponent_words}"

    @classmethod
    def protect_unsupported_numbers(
        cls,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern: regex.Pattern[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Protect unsupported numeric expressions and currency-scientific forms."""
        patterns = [
            cls._NPR_SCIENTIFIC_PATTERN.pattern,
            cls._INR_AMOUNT_CANDIDATE_PATTERN.pattern,
            cls._BTN_AMOUNT_CANDIDATE_PATTERN.pattern,
            cls._FOREIGN_CURRENCY_CANDIDATE_PATTERN.pattern,
            cls._ORDINAL_CANDIDATE_PATTERN.pattern,
        ]
        flags = (
            cls._NPR_SCIENTIFIC_PATTERN.flags
            | cls._INR_AMOUNT_CANDIDATE_PATTERN.flags
            | cls._BTN_AMOUNT_CANDIDATE_PATTERN.flags
            | cls._FOREIGN_CURRENCY_CANDIDATE_PATTERN.flags
            | cls._ORDINAL_CANDIDATE_PATTERN.flags
        )
        if additional_pattern is not None:
            patterns.append(additional_pattern.pattern)
            flags |= additional_pattern.flags
        additional_pattern = regex.compile(rf"(?:{'|'.join(patterns)})", flags=flags)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=supported_pattern or cls._is_supported_numeric_expression,
            currency_markers=currency_markers,
            additional_pattern=additional_pattern,
        )

    def _replace_foreign_currency_scientific(self, text: str) -> str:
        """Render explicit currency amounts in Nepali scientific notation."""

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            number = match.group("prefix_number") or match.group("suffix_number")
            number_match = regex.fullmatch(self._scientific_literal, number)
            if number_match is None:
                return match.group()
            parts = self._scientific_components(number)
            if parts is None:
                return match.group()
            _, integer, _, _, _ = parts
            if len(integer) > 1 and integer.startswith("0"):
                return match.group()
            words = self._replace_scientific(number_match)
            code = (match.group("prefix") or match.group("suffix")).upper()
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                words = f"ऋणात्मक {words}"
            elif sign == "+":
                words = f"धनात्मक {words}"
            return f"{words} {self._foreign_currency_names[code]}"

        return self._foreign_currency_scientific_pattern.sub(replace, text)

    def _replace_foreign_currencies(self, text: str) -> str:
        """Render explicitly coded currencies with validated Nepali names.

        Fractional digits use the class's generic decimal reading because a
        Nepali minor-unit form has not been validated for these currencies.
        """

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            sign = sign_before or sign_after
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, dot, fraction = amount.partition(".")
            if not self._valid_npr_integer(integer):
                return match.group()
            try:
                value = int(
                    "".join(
                        str(unicodedata.decimal(char))
                        for char in integer
                        if char != ","
                    )
                )
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
            except (TypeError, ValueError):
                return match.group()
            code = (match.group("prefix") or match.group("suffix")).upper()
            fraction_limit = self._foreign_currency_fraction_digits.get(code, 2)
            if value > self.max_value or len(fraction_digits) > fraction_limit:
                return match.group()

            words = self._spell(value)
            if dot:
                fraction_words = " ".join(
                    self._small[int(digit)] for digit in fraction_digits
                )
                words += f" दशमलव {fraction_words}"
            words += f" {self._foreign_currency_names[code]}"
            if sign in {"-", "−"}:
                words = f"ऋणात्मक {words}"
            elif sign == "+":
                words = f"धनात्मक {words}"
            return words

        return self._foreign_currency_pattern.sub(replace, text)

    def _replace_npr(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, dot, fraction = amount.partition(".")
            if not self._valid_npr_integer(integer):
                return match.group()
            try:
                value = int(
                    "".join(
                        str(unicodedata.decimal(char))
                        for char in integer
                        if char != ","
                    )
                )
            except ValueError:
                return match.group()
            if value > self.max_value:
                return match.group()
            words = self._spell(value) if value or not (dot and int(fraction)) else ""
            if value or not (dot and int(fraction)):
                words += " रुपैयाँ"
            if dot and int(fraction):
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
                paisa = int(fraction_digits.ljust(2, "0"))
                words = f"{words} {self._spell(paisa)} पैसा".strip()
            if match.group("sign") in {"-", "−"}:
                words = "ऋणात्मक " + words
            elif match.group("sign") == "+":
                words = "धनात्मक " + words
            return words

        return self._npr_pattern.sub(replace, text)

    def _replace_btn(self, text: str) -> str:
        """Render explicitly marked whole Bhutanese ngultrum amounts.

        The CLDR Nepali currency name is used without guessing a name for the
        minor unit. Decimal BTN amounts are protected and left unchanged.
        """

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            if not self._valid_npr_integer(amount):
                return match.group()
            try:
                value = int(
                    "".join(
                        str(unicodedata.decimal(char)) for char in amount if char != ","
                    )
                )
            except (TypeError, ValueError):
                return match.group()
            if value > self.max_value:
                return match.group()
            words = f"{self._spell(value)} भुटानी एन्‌गुल्ट्रुम"
            if match.group("sign") in {"-", "−"}:
                words = "ऋणात्मक " + words
            elif match.group("sign") == "+":
                words = "धनात्मक " + words
            return words

        return self._btn_pattern.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        if value < 20:
            return self._small[value]
        index = value // 10 if value % 10 == 0 else value
        return self._twenty_to_ninety_nine[index]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        parts = []
        if hundreds:
            parts.append(f"{self._small[hundreds]} सय")
        if remainder:
            parts.append(self._under_hundred(remainder))
        return " ".join(parts) if parts else self._small[0]

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._small[0]
        parts = []
        for scale, word in self._scales:
            count, value = divmod(value, scale)
            if count:
                parts.extend((self._under_hundred(count), word))
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class NepaliWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Nepali cardinal integer phrases to digits.

    The parser uses an explicit irregular table for zero through ninety-nine,
    followed by Nepali hundreds and descending South Asian scales. Its bound
    follows the reverse renderer; independent examples do not validate every
    value up to that bound.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words renderer.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = NepaliDigitsToWordsNumberNormalizer
    max_value = NepaliDigitsToWordsNumberNormalizer.max_value

    _number_values = {word: value for value, word in enumerate(_SMALL)}
    _number_values.update(
        {
            word: index * 10 if index < 10 else index
            for index, word in enumerate(_TWENTY_TO_NINETY_NINE)
            if word
        }
    )
    _number_values.update({"सुन्ना": 0, "दश": 10, "बिस": 20, "तिस": 30, "उनन्तीस": 29})
    _context_words = {
        "दशमलव",  # decimal point
        "प्रतिशत",  # percent
        "रुपैयाँ",
        "रुपया",
        "रुपैयाँको",
        "पैसा",
        "पैसे",
        "माइनस",
        "ऋण",
    }
    _unsupported_currency_words = frozenset(
        {
            "डलर",
            "डलरको",
            "युरो",
            "युरोको",
            "पाउन्ड",
            "पाउन्डको",
        }
    )
    _scale_values = {word: value for value, word in _SCALES}
    _unsupported_number_prefix_words = frozenset(
        {
            "सन",
            "सन्",
            "ईस्वी",
            "वर्ष",
            "साल",
            "संवत",
            "संवत्",
            "सम्वत",
            "सम्वत्",
        }
    )
    # Nepali Bikram Sambat month names: a cardinal beside one may be a date
    # component, which this cardinal parser does not interpret.
    _calendar_months = frozenset(
        {
            "बैसाख",
            "वैशाख",
            "जेठ",
            "जेष्ठ",
            "असार",
            "साउन",
            "श्रावण",
            "भदौ",
            "भाद्र",
            "असोज",
            "कार्तिक",
            "मंसिर",
            "पुष",
            "पौष",
            "माघ",
            "फागुन",
            "चैत",
            "चेत्र",
        }
    )
    # CDC mathematics materials name these as arithmetic operations. Keep
    # their operands intact because this parser does not evaluate expressions.
    _unsupported_number_context_words = frozenset(
        {
            "गते",
            "तारीख",
            "तारिख",
            *_calendar_months,
            "जोड",
            "जोड्नु",
            "घटाउ",
            "घटाउनु",
            "गुणन",
            "गुणा",
            "भाग",
            "बराबर",
            *_unsupported_currency_words,
        }
    )
    _classifiers = frozenset({"वटा", "जना"})
    _list_conjunctions = frozenset({"र", "वा"})
    _irregular_ordinals = frozenset(
        {"पहिलो", "प्रथम", "दोस्रो", "द्वितीय", "तेस्रो", "तृतीय", "चौथो", "चतुर्थ"}
    )
    _ordinal_suffixes = ("ौँ", "औँ")

    @classmethod
    def _is_ordinal_word(cls, word: str | None) -> bool:
        """Recognize sourced irregular and suffixed ordinal tokens."""
        return bool(
            word
            and (
                word in cls._irregular_ordinals or word.endswith(cls._ordinal_suffixes)
            )
        )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._number_values
            or word in cls._scale_values
            or word in cls._context_words
            or word == "सय"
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
        if end == start + 1 and words[start] == "एक":
            if cls._is_clear_singleton_one_context(text, matches, start):
                return True
            following = cls._following_word_in_sentence(text, matches, end)
            if following not in cls._classifiers:
                return False
        following = cls._following_word_in_sentence(text, matches, end)
        if cls._is_ordinal_word(following):
            return False
        following = cls._following_word_in_sentence(text, matches, end)
        if following in {"साल", "वर्ष"}:
            parsed = cls._parse_number_words(words, start)
            if parsed is not None and parsed[0] >= 1000:
                return False
        return True

    @classmethod
    def _is_clear_singleton_one_context(
        cls, text: str, matches: list[re.Match[str]], index: int
    ) -> bool:
        """Check whether ``एक`` is an item in an explicit numeric list."""

        def word_at(token_index: int) -> str:
            if token_index < 0 or token_index >= len(matches):
                return ""
            return cls._normalize_word(matches[token_index].group())

        def gap_at(left: int, right: int) -> str:
            gap = text[matches[left].end() : matches[right].start()]
            return "" if cls._contains_sentence_boundary(gap) else gap

        next_word = word_at(index + 1)
        if next_word in cls._number_values and "," in gap_at(index, index + 1):
            return True
        if (
            next_word in cls._list_conjunctions
            and word_at(index + 2) in cls._number_values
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
        is_final_item = index + 1 == len(matches) or cls._contains_sentence_boundary(
            following_gap
        )
        if previous_word in cls._number_values:
            if "," in gap_at(index - 1, index) and is_final_item:
                return True
        return (
            previous_word in cls._list_conjunctions
            and word_at(index - 2) in cls._number_values
            and gap_at(index - 2, index - 1)
            and gap_at(index - 1, index)
            and is_final_item
        )

    @classmethod
    def _under_hundred(cls, words: list[str], start: int) -> tuple[int, int] | None:
        value = cls._number_values.get(words[start])
        if value is None or value == 0:
            return None
        return value, start + 1

    @classmethod
    def _under_thousand(cls, words: list[str], start: int) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] == "सय":
            return 100, start + 1
        first = cls._number_values.get(words[start])
        if first is None:
            return None
        if start + 1 < len(words) and words[start + 1] == "सय":
            if not 1 <= first <= 9:
                return None
            value = first * 100
            end = start + 2
            if end < len(words):
                remainder = cls._number_values.get(words[end])
                if remainder is not None and 0 < remainder < 100:
                    return value + remainder, end + 1
                if words[end] in cls._number_values or words[end] == "सय":
                    return None
            return value, end
        return (first, start + 1) if first < 100 else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if words[start] in cls._context_words:
            return None

        # Zero is a complete expression, not a multiplier in a scale group.
        zero = cls._number_values.get(words[start])
        if zero == 0:
            return 0, start + 1

        total = 0
        cursor = start
        last_scale = float("inf")
        parsed_scale = False
        while cursor < len(words):
            if words[cursor] in cls._scale_values:
                # A bare scale denotes one scale only as an initial,
                # standalone expression (``हजार`` = 1,000). In a composed
                # numeral, every later scale needs an explicit coefficient,
                # as in ``एक लाख एक हजार``; do not infer one for
                # ``लाख हजार``.
                if parsed_scale:
                    return None
                count, scale, after_scale = (
                    1,
                    cls._scale_values[words[cursor]],
                    cursor + 1,
                )
            else:
                coefficient = cls._under_hundred(words, cursor)
                if coefficient is None:
                    break
                count, after_count = coefficient
                if (
                    after_count >= len(words)
                    or words[after_count] not in cls._scale_values
                ):
                    break
                scale = cls._scale_values[words[after_count]]
                after_scale = after_count + 1
            if scale >= last_scale or count > 99:
                return None
            total += count * scale
            if total > cls.max_value:
                return None
            last_scale = scale
            cursor = after_scale
            parsed_scale = True

        if parsed_scale:
            remainder = cls._under_thousand(words, cursor)
            if remainder is not None:
                value, cursor = remainder
                if value == 0:
                    return None
                total += value
            elif cursor < len(words) and cls._is_number_word(words[cursor]):
                return None
            return (total, cursor) if total <= cls.max_value else None

        return cls._under_thousand(words, start)
