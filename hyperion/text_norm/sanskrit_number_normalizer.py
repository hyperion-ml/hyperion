"""Sanskrit cardinal normalization for independently attested values.

The finite INR table follows Sanskrit educational examples for rupee amounts;
it does not generalize currency inflection to unlisted cardinal values.
References:
https://sanskritolympiad.in/PDF/content2/Vakyavyavahara.pdf
https://nsktu.ac.in/storage/2022/11/CDOE-Study-Dip.-Sanskrit-Paper-4.-Part-D-Abyasadarshini.pdf
https://www.rbi.org.in/Scripts/FAQDisplay.aspx?Id=136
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

_SANSKRIT_FORMS = {
    0: "शून्य",
    1: "एक",
    2: "द्वि",
    3: "त्रि",
    4: "चतुर्",
    5: "पञ्चन्",
    6: "षष्",
    7: "सप्त",
    8: "अष्ट",
    9: "नव",
    10: "दश",
    11: "एकादश",
    12: "द्वादश",
    13: "त्रयोदश",
    14: "चतुर्दश",
    15: "पञ्चदश",
    16: "षोडश",
    17: "सप्तदश",
    18: "अष्टादश",
    19: "नवदश",
    20: "विंशति",
    30: "त्रिंशति",
    40: "चत्वारिंशति",
    50: "पञ्चाशत",
    60: "षष्टि",
    70: "सप्तति",
    80: "अशीति",
    90: "नवति",
    100: "शत",
    200: "द्विशत",
    300: "त्रिशत",
    400: "चतुःशत",
    500: "पञ्चशत",
    600: "षट्शत",
    700: "सप्तशत",
    800: "अष्टशत",
    900: "नवशत",
    1_000: "सहस्र",
    2_000: "द्विसहस्र",
    3_000: "त्रिसहस्र",
    4_000: "चतुःसहस्र",
    5_000: "पञ्चसहस्र",
    6_000: "षट्सहस्र",
    7_000: "सप्तसहस्र",
    8_000: "अष्टसहस्र",
    9_000: "नवसहस्र",
    10_000: "अयुत",
    100_000: "लक्ष",
    1_000_000: "प्रयुत",
    10_000_000: "कोटि",
}

_AMBIGUOUS_CARDINAL_ORDINALS = frozenset(
    _SANSKRIT_FORMS[value] for value in range(11, 20)
)
_SANSKRIT_FORWARD_FORMS = {
    phrase: value
    for value, phrase in _SANSKRIT_FORMS.items()
    if phrase not in _AMBIGUOUS_CARDINAL_ORDINALS
}
_SANSKRIT_FORWARD_FORMS.update(
    {
        "एकविंशति": 21,
        "द्वाविंशति": 22,
        "त्रयोविंशति": 23,
        "चतुर्विंशति": 24,
        "पञ्चविंशति": 25,
        "षड्विंशति": 26,
        "सप्तविंशति": 27,
        "अष्टाविंशति": 28,
        "नवविंशति": 29,
        "एकोनविंशति": 19,
        "ऊनविंशति": 19,
        "एकान्नविंशति": 19,
        "एकोनत्रिंशत्": 29,
        "ऊनत्रिंशत्": 29,
        "एकान्नत्रिंशत्": 29,
    }
)

# Omniglot lists these cardinal forms through 99. Whitney §476 describes the
# same compound-number patterns and the common alternatives with dvā/dvi,
# trayas/tri, and ūna-/ekona- formations. Keep this a finite lexical table:
# it avoids extending the rule to declined forms or compounds not covered by
# these references.
_SANSKRIT_FORWARD_FORMS.update(
    {
        "एकत्रिंशत्": 31,
        "द्वात्रिंशत्": 32,
        "त्रयस्त्रिंशत्": 33,
        "चतुस्त्रिंशत्": 34,
        "पञ्चत्रिंशत्": 35,
        "षट्त्रिंशत्": 36,
        "सप्तत्रिंशत्": 37,
        "अष्टात्रिंशत्": 38,
        "नवत्रिंशत्": 39,
        "एकोनचत्वारिंशत्": 39,
        "ऊनचत्वारिंशत्": 39,
        "एकान्नचत्वारिंशत्": 39,
        "एकचत्वारिंशत्": 41,
        "द्वाचत्वारिंशत्": 42,
        "त्रयश्चत्वारिंशत्": 43,
        "त्रिचत्वारिंशत्": 43,
        "चतुश्चत्वारिंशत्": 44,
        "पञ्चचत्वारिंशत्": 45,
        "षट्चत्वारिंशत्": 46,
        "सप्तचत्वारिंशत्": 47,
        "अष्टाचत्वारिंशत्": 48,
        "अष्टचत्वारिंशत्": 48,
        "नवचत्वारिंशत्": 49,
        "एकोनपञ्चाशत्": 49,
        "ऊनपञ्चाशत्": 49,
        "एकान्नपञ्चाशत्": 49,
        "एकपञ्चाशत्": 51,
        "द्वापञ्चाशत्": 52,
        "द्विपञ्चाशत्": 52,
        "त्रयःपञ्चाशत्": 53,
        "त्रिपञ्चाशत्": 53,
        "चतुःपञ्चाशत्": 54,
        "पञ्चपञ्चाशत्": 55,
        "षट्पञ्चाशत्": 56,
        "सप्तपञ्चाशत्": 57,
        "अष्टापञ्चाशत्": 58,
        "अष्टपञ्चाशत्": 58,
        "नवपञ्चाशत्": 59,
        "एकोनषष्टि": 59,
        "ऊनषष्टि": 59,
        "एकान्नषष्टि": 59,
        "एकषष्टि": 61,
        "द्वाषष्टि": 62,
        "द्विषष्टि": 62,
        "त्रयःषष्टि": 63,
        "त्रिषष्टि": 63,
        "चतुष्षष्टि": 64,
        "पञ्चषष्टि": 65,
        "षट्षष्टि": 66,
        "सप्तषष्टि": 67,
        "अष्टाषष्टि": 68,
        "अष्टषष्टि": 68,
        "नवषष्टि": 69,
        "एकोनसप्तति": 69,
        "ऊनसप्तति": 69,
        "एकान्नसप्तति": 69,
        "एकसप्तति": 71,
        "द्वासप्तति": 72,
        "द्विसप्तति": 72,
        "त्रयस्सप्तति": 73,
        "त्रिसप्तति": 73,
        "चतुस्सप्तति": 74,
        "पञ्चसप्तति": 75,
        "षट्सप्तति": 76,
        "सप्तसप्तति": 77,
        "अष्टासप्तति": 78,
        "अष्टसप्तति": 78,
        "नवसप्तति": 79,
        "एकोनाशीति": 79,
        "ऊनाशीति": 79,
        "एकान्नाशीति": 79,
        "एकाशीति": 81,
        "द्व्यशीति": 82,
        "त्र्यशीति": 83,
        "चतुरशीति": 84,
        "पञ्चाशीति": 85,
        "षडशीति": 86,
        "सप्ताशीति": 87,
        "अष्टाशीति": 88,
        "नवाशीति": 89,
        "एकोननवति": 89,
        "ऊननवति": 89,
        "एकान्ननवति": 89,
        "एकनवति": 91,
        "द्वानवति": 92,
        "द्विनवति": 92,
        "त्रयोनवति": 93,
        "त्रिनवति": 93,
        "चतुर्नवति": 94,
        "पञ्चनवति": 95,
        "षण्णवति": 96,
        "सप्तनवति": 97,
        "अष्टानवति": 98,
        "अष्टनवति": 98,
        "नवनवति": 99,
        "एकोनशत": 99,
        "ऊनशत": 99,
        "एकान्नशत": 99,
    }
)


class SanskritDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell sourced Sanskrit cardinals and finite numeric expressions.

    Attributes:
        max_value: Largest value with an explicit validated lexical form.
    """

    max_value = 10_000_000
    forms = _SANSKRIT_FORMS
    _forms = forms
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％:/+\-]|[.,](?=\d))"
    )
    _signed_number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−])\s*(?P<number>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％:/+\-−]|[.,](?=\d))"
    )
    _decimal_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)[.](?P<fraction>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%％:/+\-−]|[.,](?=\p{Nd}))"
    )
    # These exact decimal readings are given in the cited Sanskrit treatment
    # of fractional place names. It does not establish a productive reverse
    # renderer for arbitrary decimal values.
    _attested_decimals = {
        ("45", "5"): "पञ्चचत्वारिंशत्-पञ्चदशांशमितम्",
        ("54", "5"): "चतुष्पञ्चाशत्-पञ्चदशांशमितम्",
    }
    _percentage_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign>[+\-−]?)(?P<number>\p{Nd}+)"
        r"[ \t\u00a0\u202f]*(?P<symbol>%|％)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _percentage_forms = {
        5: "पञ्च-प्रतिशतं",
        50: "पञ्चाशत्-प्रतिशतं",
        100: "शतप्रतिशतं",
    }
    _INR_AMOUNT_NUMBER = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
    )
    _INR_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>INR|₹)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_INR_AMOUNT_NUMBER})|"
        rf"(?P<suffix_amount>{_INR_AMOUNT_NUMBER})\s*(?P<suffix>INR|₹))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _INR_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:INR|₹)\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:INR|₹))"
        r"(?:\s*[%％])?(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _INR_CURRENCY_FORMS = {
        1: "एकं रूप्यकम्",
        2: "द्वे रूप्यके",
        4: "चत्वारि रूप्यकाणि",
        5: "पञ्च रूप्यकाणि",
        7: "सप्त रूप्यकाणि",
        10: "दश रूप्यकाणि",
        20: "विंशतिरूप्यकाणि",
        100: "शतरूप्यकाणि",
        1_000: "सहस्ररूप्यकाणि",
    }

    @classmethod
    def _inr_amount_value(cls, token: str) -> int | None:
        """Parse an explicitly marked whole INR amount in supported grouping."""
        match = cls._INR_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return None
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        groups = amount.split(",")
        if len(groups) > 1 and not (
            (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            )
            or (
                1 <= len(groups[0]) <= 3
                and all(len(group) == 3 for group in groups[1:])
            )
        ):
            return None
        digits = "".join(
            str(unicodedata.decimal(char)) for group in groups for char in group
        )
        if len(digits) > 1 and digits.startswith("0"):
            return None
        value = int(digits)
        return value if value in cls._INR_CURRENCY_FORMS else None

    @classmethod
    def _is_supported_inr_amount(cls, token: str) -> bool:
        """Return whether an INR amount has a sourced Sanskrit phrase."""
        match = cls._INR_AMOUNT_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        return cls._inr_amount_value(token) is not None

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Recognize sourced percentages, decimal examples, INR, and cardinals."""
        token = token.strip()
        if (
            cls._is_supported_percentage(token)
            or cls._is_supported_decimal(token)
            or cls._is_supported_inr_amount(token)
        ):
            return True
        signed = cls._signed_number_pattern.fullmatch(token)
        if signed is not None:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in signed.group("number")
            )
            return int(digits) in cls._forms
        match = cls._number_pattern.fullmatch(token)
        if match is None:
            return False
        value = int("".join(str(unicodedata.decimal(char)) for char in match.group()))
        return value in cls._forms

    @classmethod
    def _is_supported_decimal(cls, token: str) -> bool:
        """Check membership in the finite, source-attested decimal table."""
        match = cls._decimal_pattern.fullmatch(token)
        if match is None:
            return False
        integer = "".join(
            str(unicodedata.decimal(char)) for char in match.group("integer")
        )
        fraction = "".join(
            str(unicodedata.decimal(char)) for char in match.group("fraction")
        )
        return (
            not (len(integer) > 1 and integer.startswith("0"))
            and (integer, fraction) in cls._attested_decimals
        )

    @classmethod
    def _replace_decimals(cls, text: str) -> str:
        """Expand the independently attested Sanskrit decimal examples."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_decimal(match.group()):
                return match.group()
            integer = "".join(
                str(unicodedata.decimal(char)) for char in match.group("integer")
            )
            fraction = "".join(
                str(unicodedata.decimal(char)) for char in match.group("fraction")
            )
            words = cls._attested_decimals[(integer, fraction)]
            sign = match.group("sign")
            if sign in {"-", "−"}:
                return f"ऋण {words}"
            if sign == "+":
                return f"धन {words}"
            return words

        return cls._decimal_pattern.sub(replace, text)

    @classmethod
    def _replace_inr_amounts(cls, text: str) -> str:
        """Expand only explicitly marked whole-rupee forms in the sourced table."""

        def replace(match: regex.Match[str]) -> str:
            if match.group("sign_before") and match.group("sign_after"):
                return match.group()
            value = cls._inr_amount_value(match.group())
            if value is None:
                return match.group()
            words = cls._INR_CURRENCY_FORMS[value]
            sign = match.group("sign_before") or match.group("sign_after")
            if sign in {"-", "−"}:
                return f"ऋण {words}"
            if sign == "+":
                return f"धन {words}"
            return words

        return cls._INR_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_percentage(cls, token: str) -> bool:
        """Return whether a complete percentage has a sourced Sanskrit form."""
        match = cls._percentage_pattern.fullmatch(token)
        if match is None:
            return False
        number_text = "".join(
            str(unicodedata.decimal(char)) for char in match.group("number")
        )
        if len(number_text) > 1 and number_text.startswith("0"):
            return False
        return int(number_text) in cls._percentage_forms

    @classmethod
    def _replace_percentages(cls, text: str) -> str:
        """Expand only complete, independently attested percentage forms."""

        def replace(match: regex.Match[str]) -> str:
            if not cls._is_supported_percentage(match.group()):
                return match.group()
            number_text = "".join(
                str(unicodedata.decimal(char)) for char in match.group("number")
            )
            words = cls._percentage_forms[int(number_text)]
            sign = match.group("sign")
            if sign in {"-", "−"}:
                return f"ऋण {words}"
            if sign == "+":
                return f"धन {words}"
            return words

        return cls._percentage_pattern.sub(replace, text)

    def __call__(self, text: str) -> str:
        """Replace only numeric expressions with validated Sanskrit forms.

        Args:
            text: Sanskrit text containing numeric tokens.

        Returns:
            Text with explicit-table values spelled out.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._INR_CANDIDATE_PATTERN,
        )
        text = self._replace_inr_amounts(text)
        text = self._replace_percentages(text)
        text = self._replace_decimals(text)
        text = self._signed_number_pattern.sub(
            lambda match: (
                ("ऋण " if match.group("sign") in {"-", "−"} else "धन ")
                + self._forms[int(match.group("number"))]
            ),
            text,
        )
        text = self._number_pattern.sub(
            lambda match: self._forms.get(int(match.group()), match.group()), text
        )
        return self.restore_protected_numbers(text, protected)


class SanskritWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert independently listed Sanskrit cardinals to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest value represented by the curated lexical table.
    """

    digits_to_words_normalizer_class = SanskritDigitsToWordsNumberNormalizer
    max_value = max(_SANSKRIT_FORMS)
    _forms = _SANSKRIT_FORWARD_FORMS
    _number_words = {word for phrase in _forms for word in phrase.split()} | {
        word for phrase in _AMBIGUOUS_CARDINAL_ORDINALS for word in phrase.split()
    }

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Match one complete form from the independently sourced table."""
        phrase_end = start
        while phrase_end < len(words) and cls._is_number_word(words[phrase_end]):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            value = cls._forms.get(" ".join(words[start:end]))
            if value is not None:
                return value, end
        return None

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token occurs in a listed cardinal form."""
        return word in cls._number_words
