"""Hausa cardinal numbers and explicitly identified regional currency amounts.

Hausa currency order and composition follow the University of Wisconsin Hausa
market dialogue and Hausa Grammar's prices-and-currency examples. The Central
Bank of Nigeria establishes the NGN/naira identity and 100-kobo subdivision.
Ghana cedi wording follows Hausa ``sidi``/``kwabo`` vocabulary and CLDR's
country-qualified name; Ghana's Bank Act defines the pesewa subdivision.
Decimals use ``da digo`` with fractional digits spoken separately; published
Hausa examples include ``129.4`` and decimal percentages. Percentages use the
``kashi ... cikin ɗari`` frame, including the sourced ``kashi hamsin cikin ɗari``
example. Scientific percentages compose that frame with the documented
deterministic scientific-notation reading.

References:
https://hausadictionary.com/point
https://www.hausadictionary.com/percentage
https://gurumuda.net/ha/notasi-ilmiah.htm
https://upload.wikimedia.org/wikipedia/commons/1/1b/A_grammar_of_the_Hausa_language_%28IA_grammarofhausala00migeiala%29.pdf
https://www.researchgate.net/publication/409998738_Hausa_grammar_in_theory_and_use
https://www.isaaa.org/resources/publications/briefs/44/highlights/pdf/Brief%2044%20-%20Highlights%20-%20Hausa.pdf
https://orient.sav.sk/wp-content/uploads/aas/1989.pdf
https://www.reddit.com/r/NigerianFluency/comments/is6h65
https://github.com/kasahorow/kwl/blob/master/data/english_hausa_woaka.tsv
https://fsi-languages.yojik.eu/languages/PeaceCorps/Hausa/ED142070.pdf
https://unicode.org/cldr/charts/45/summary/ha.html
https://ir.parliament.gh/bitstream/handle/123456789/1761/BANK%20OF%20GHANA%20ACT%2C%202002%20%28ACT%20612%29.pdf?isAllowed=y&sequence=1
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


class HausaDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Hausa cardinals, decimals, percentages, and identified currencies.

    Attributes:
        max_value: Largest supported nonnegative cardinal value (999 billion).
    """

    # Nigerian Standard Hausa has sourced million and billion scale words;
    # compose them by the same descending-place ``da`` construction as
    # thousands and hundreds.
    max_value = 999_999_999_999
    _units = {
        0: "sifiri",
        1: "ɗaya",
        2: "biyu",
        3: "uku",
        4: "huɗu",
        5: "biyar",
        6: "shida",
        7: "bakwai",
        8: "takwas",
        9: "tara",
    }
    _tens = {
        2: "ashirin",
        3: "talatin",
        4: "arba’in",
        5: "hamsin",
        6: "sittin",
        7: "saba’in",
        8: "tamanin",
        9: "casa’in",
    }
    _NGN_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
    _NGN_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>NGN|₦)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_NGN_NUMBER_TEXT}"
        rf"(?:\.\p{{Nd}}{{1,2}})?)|"
        rf"(?P<suffix_amount>{_NGN_NUMBER_TEXT}(?:\.\p{{Nd}}{{1,2}})?)"
        rf"\s*(?P<suffix>NGN|₦))"
        rf"(?!\s+(?:dubu|miliyan|biliyan|triliyan|trillion)\b)"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _NGN_SCALED_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>NGN|₦)\s*"
        r"(?P<prefix_coefficient>\p{Nd}+(?:\.\p{Nd}+)?)\s*"
        r"(?P<prefix_scale>dubu|miliyan|biliyan)|"
        r"(?P<suffix_coefficient>\p{Nd}+(?:\.\p{Nd}+)?)\s*"
        r"(?P<suffix_scale>dubu|miliyan|biliyan)\s*(?P<suffix>NGN|₦))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _NGN_SCALED_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?(?:NGN|₦)\s*[+\-−]?\s*\p{Nd}+(?:\.\p{Nd}+)?\s*"
        r"(?:dubu|miliyan|biliyan|triliyan|trillion)|"
        r"[+\-−]?\p{Nd}+(?:\.\p{Nd}+)?\s*"
        r"(?:dubu|miliyan|biliyan|triliyan|trillion)\s*(?:NGN|₦))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _CFA_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
    _CFA_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>XOF|XAF)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_CFA_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CFA_NUMBER_TEXT})\s*(?P<suffix>XOF|XAF))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _GHS_NUMBER_TEXT = r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)(?:\.\p{Nd}{1,2})?"
    _GHS_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-])"
        rf"(?P<sign_before>[+\-−]?)(?:(?P<prefix>(?i:GHS|GH¢|GH₵|₵))\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_amount>{_GHS_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_GHS_NUMBER_TEXT})\s*(?P<suffix>(?i:GHS|GH¢|GH₵|₵)))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})"
    )
    _GHS_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?:[+\-−]?(?:(?i:GHS|GH¢|GH₵|₵)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?i:GHS|GH¢|GH₵|₵)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _AMBIGUOUS_CFA_AMOUNT_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])"
        rf"(?:CFA\s*[+\-−]?\s*{_CFA_NUMBER_TEXT}|"
        rf"[+\-−]?\s*{_CFA_NUMBER_TEXT}\s*CFA)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _DECIMAL_PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[\-−]?)(?P<integer>\p{Nd}+)"
        r"(?:\.(?P<fraction>\p{Nd}+))?"
        r"(?P<percent>%?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"(?:\s*[%％]|\s*(?:NGN|₦|XOF|XAF|GHS|GH¢|GH₵|₵))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN = (
        BaseNumberNormalizer.scientific_currency_percent_candidate_pattern(
            r"(?:NGN|₦|XOF|XAF|GHS|GH¢|GH₵|₵|CFA)"
        )
    )

    def __call__(self, text: str) -> str:
        """Expand supported cardinals, negative values, decimals, and percentages.

        Args:
            text: Hausa text containing number tokens or supported expressions.

        Returns:
            Text with supported numeric expressions spelled out.
        """
        text, currency_arithmetic = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"NGN|₦|XOF|XAF|GHS|GH¢|GH₵|₵"
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            currency_arithmetic, protected
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._DECIMAL_PERCENT_PATTERN.sub(self._replace_decimal_percent, text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    def protect_unsupported_numbers(self, text: str) -> tuple[str, list[str]]:
        """Convert validated currency amounts and admit sourced numeric forms."""
        text = self._replace_scaled_ngn_amounts(text)
        text = self._replace_ngn_amounts(text)
        text = self._replace_cfa_amounts(text)
        text = self._replace_ghs_amounts(text)
        currency_candidates = regex.compile(
            rf"(?:{self._AMBIGUOUS_CFA_AMOUNT_PATTERN.pattern}|"
            rf"{self._GHS_CANDIDATE_PATTERN.pattern})",
            flags=self._AMBIGUOUS_CFA_AMOUNT_PATTERN.flags
            | self._GHS_CANDIDATE_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_decimal_percent,
            additional_pattern=regex.compile(
                rf"(?:{self._NGN_SCALED_CANDIDATE_PATTERN.pattern}|"
                rf"{currency_candidates.pattern}|"
                rf"{self._SCIENTIFIC_CANDIDATE_PATTERN.pattern}|"
                rf"{self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.pattern})",
                flags=self._NGN_SCALED_CANDIDATE_PATTERN.flags
                | currency_candidates.flags
                | self._SCIENTIFIC_CANDIDATE_PATTERN.flags
                | self._CURRENCY_SCIENTIFIC_PERCENT_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate Hausa decimals, percentages, and negative numeric forms."""
        scientific_percent = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            return (
                cls._scientific_components(scientific_percent.group("number"))
                is not None
            )
        if cls._scientific_components(token) is not None:
            return True
        match = cls._DECIMAL_PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        if not (
            match.group("sign") in {"-", "−"}
            or match.group("fraction") is not None
            or match.group("percent")
        ):
            return False
        integer = match.group("integer")
        if len(integer) > 1 and integer.startswith("0"):
            return False
        return (
            int("".join(str(unicodedata.decimal(char)) for char in integer))
            <= cls.max_value
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse standard Hausa scientific notation without evaluating it.

        Period decimals follow Hausa CLDR. A comma mantissa is also accepted
        when the exponent marker disambiguates it, as in the Hausa math source.
        Explicit plus signs remain unsupported until a numeral-sign reading is
        independently established.
        """
        for decimal_separator in (".", ","):
            parts = BaseNumberNormalizer._parse_scientific_components(
                token, decimal_separator=decimal_separator, max_value=cls.max_value
            )
            if parts is None:
                continue
            sign, integer_digits, _, exponent_sign, _ = parts
            if sign == "+" or exponent_sign == "+":
                return None
            if integer_digits not in {str(value) for value in range(1, 10)}:
                return None
            return parts
        return None

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render sourced scientific notation as a deterministic Hausa phrase."""
        rendered = self._render_scientific(match.group())
        return rendered if rendered is not None else match.group()

    @classmethod
    def _render_scientific(cls, token: str) -> str | None:
        """Render a validated scientific expression without evaluating it."""
        parts = cls._scientific_components(token)
        if parts is None:
            return None
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        normalizer = cls()
        mantissa = normalizer._spell(int(integer_digits))
        if fraction_digits:
            fractional_words = " ".join(
                cls._units[int(digit)] for digit in fraction_digits
            )
            mantissa += f" da digo {fractional_words}"
        if sign in {"-", "−"}:
            mantissa = "korau " + mantissa
        exponent = normalizer._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "korau " + exponent
        return f"{mantissa} sau goma zuwa ikon {exponent}"

    @classmethod
    def _replace_scientific_percentages(cls, text: str) -> str:
        """Use Hausa's sourced ``kashi ... cikin ɗari`` percentage frame."""

        def replace(match: regex.Match[str]) -> str:
            number = match.group("number")
            parts = cls._scientific_components(number)
            rendered = cls._render_scientific(number)
            if parts is None or rendered is None:
                return match.group()
            if parts[0] in {"-", "−"}:
                rendered = rendered.removeprefix("korau ")
                return f"korau kashi {rendered} cikin ɗari"
            return f"kashi {rendered} cikin ɗari"

        return cls._SCIENTIFIC_PERCENT_PATTERN.sub(replace, text)

    def _replace_decimal_percent(self, match: regex.Match[str]) -> str:
        """Render sourced Hausa decimals, percentages, and negative values."""
        fraction = match.group("fraction")
        percent = match.group("percent")
        sign = match.group("sign")
        if fraction is None and not percent and not sign:
            return match.group()
        integer_digits = "".join(
            str(unicodedata.decimal(char)) for char in match.group("integer")
        )
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        value = int(integer_digits)
        if value > self.max_value:
            return match.group()
        words = self._spell(value)
        if fraction is not None:
            fractional_words = " ".join(
                self._units[unicodedata.decimal(char)] for char in fraction
            )
            words = f"{words} da digo {fractional_words}"
        if percent:
            words = f"kashi {words} cikin ɗari"
        if sign:
            words = f"korau {words}"
        return words

    @classmethod
    def _parse_ngn_amount(cls, amount: str) -> tuple[int, int | None] | None:
        """Parse comma-grouped naira and an optional one/two-digit fraction."""
        integer_text, decimal_mark, fraction_text = amount.partition(".")
        groups = integer_text.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in integer_text if char != ","
            )
            fraction_digits = (
                "".join(str(unicodedata.decimal(char)) for char in fraction_text)
                if decimal_mark
                else None
            )
        except (TypeError, ValueError):
            return None
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return None
        value = int(integer_digits)
        if value > cls.max_value:
            return None
        kobo = int(fraction_digits.ljust(2, "0")) if fraction_digits else None
        return value, kobo

    def _replace_ngn_amounts(self, text: str) -> str:
        """Render explicitly marked NGN/naira values using Hausa word order."""

        def replace(match: regex.Match[str]) -> str:
            sign = match.group("sign") or match.group("sign_after") or ""
            if match.group("sign") and match.group("sign_after"):
                return match.group()
            if sign == "+":
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_ngn_amount(amount)
            if parsed is None:
                return match.group()
            naira, kobo = parsed
            return self._render_ngn_amount(naira, kobo, sign)

        return self._NGN_AMOUNT_PATTERN.sub(replace, text)

    def _render_ngn_amount(self, naira: int, kobo: int | None, sign: str) -> str:
        """Render parsed naira and kobo values in Hausa order."""
        if naira:
            major_words = "dubu ɗaya" if naira == 1000 else self._spell(naira)
            words = f"naira {major_words}"
        elif kobo:
            words = ""
        else:
            words = "naira sifiri"
        if kobo:
            minor_words = f"kobo {self._spell(kobo)}"
            words = f"{words} da {minor_words}" if words else minor_words
        if sign in {"-", "−"}:
            words = f"korau {words}"
        return words

    def _replace_scaled_ngn_amounts(self, text: str) -> str:
        """Expand exact NGN coefficients followed by Hausa scale words."""
        scales = {"dubu": 1_000, "miliyan": 1_000_000, "biliyan": 1_000_000_000}

        def replace(match: regex.Match[str]) -> str:
            sign = match.group("sign") or ""
            if sign == "+":
                return match.group()
            coefficient = match.group("prefix_coefficient") or match.group(
                "suffix_coefficient"
            )
            scale_word = match.group("prefix_scale") or match.group("suffix_scale")
            integer, separator, fraction = coefficient.partition(".")
            if len(fraction) > 18 or (len(integer) > 1 and integer.startswith("0")):
                return match.group()
            try:
                numerator = int(integer) * (10 ** len(fraction)) + (
                    int(fraction) if separator else 0
                )
                scaled_kobo = numerator * scales[scale_word.casefold()] * 100
            except (KeyError, ValueError):
                return match.group()
            denominator = 10 ** len(fraction)
            if scaled_kobo % denominator:
                return match.group()
            total_kobo = scaled_kobo // denominator
            naira, kobo = divmod(total_kobo, 100)
            if naira > self.max_value:
                return match.group()
            return self._render_ngn_amount(naira, kobo or None, sign)

        return self._NGN_SCALED_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _parse_cfa_amount(cls, match: regex.Match[str]) -> tuple[int, str] | None:
        """Parse explicit CFA amounts representable in five-franc Hausa dala."""
        sign_before = match.group("sign_before") or ""
        sign_after = match.group("sign_after") or ""
        if sign_before == "+" or sign_after == "+" or (sign_before and sign_after):
            return None
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        groups = amount.split(",")
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return None
        try:
            digits = "".join(
                str(unicodedata.decimal(char)) for char in amount if char != ","
            )
            value = int(digits)
        except (TypeError, ValueError):
            return None
        if (len(digits) > 1 and digits.startswith("0")) or value > cls.max_value:
            return None
        if value % 5:
            return None
        return value // 5, sign_before or sign_after

    def _replace_cfa_amounts(self, text: str) -> str:
        """Render explicit XOF/XAF values in the sourced five-franc dala unit."""

        def replace(match: regex.Match[str]) -> str:
            parsed = self._parse_cfa_amount(match)
            if parsed is None:
                return match.group()
            dala, sign = parsed
            words = f"dala {self._spell(dala)}"
            return f"korau {words}" if sign in {"-", "−"} else words

        return self._CFA_AMOUNT_PATTERN.sub(replace, text)

    def _replace_ghs_amounts(self, text: str) -> str:
        """Render explicit Ghana cedi amounts using attested Hausa unit names."""

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before == "+" or sign_after == "+" or (sign_before and sign_after):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            parsed = self._parse_ngn_amount(amount)
            if parsed is None:
                return match.group()
            cedi, pesewas = parsed
            parts = []
            if cedi or not pesewas:
                parts.append(f"sidi na Ghana {self._spell(cedi)}")
            if pesewas:
                # The Ghana Hausa Peace Corps vocabulary glosses ``kwabo``
                # as penny/pesewa; retain that sourced local Hausa unit.
                parts.append(f"kwabo {self._spell(pesewas)}")
            words = " da ".join(parts)
            if sign_before in {"-", "−"} or sign_after in {"-", "−"}:
                words = f"korau {words}"
            return words

        return self._GHS_AMOUNT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        if value > self.max_value:
            return match.group()
        return self._spell(value)

    def _under_100(self, value: int) -> str:
        if value < 10:
            return self._units[value]
        if value == 10:
            return "goma"
        if value < 20:
            return f"goma sha {self._units[value - 10]}"
        tens, units = divmod(value, 10)
        words = self._tens[tens]
        return words if not units else f"{words} da {self._units[units]}"

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        prefix = "ɗari" if hundreds == 1 else f"ɗari {self._units[hundreds]}"
        if remainder:
            return f"{prefix} da {self._under_100(remainder)}"
        return prefix

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_1000(value)

        for scale, scale_word in (
            (1_000_000_000, "biliyan"),
            (1_000_000, "miliyan"),
            (1_000, "dubu"),
        ):
            coefficient, remainder = divmod(value, scale)
            if coefficient:
                if scale == 1_000 and coefficient == 1 and not remainder:
                    prefix = scale_word
                else:
                    prefix = f"{scale_word} {self._spell(coefficient)}"
                if remainder:
                    return f"{prefix} da {self._spell(remainder)}"
                return prefix

        raise ValueError(f"Unsupported Hausa cardinal value: {value}")


class HausaWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse contemporary Nigerian Standard Hausa cardinal expressions.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = HausaDigitsToWordsNumberNormalizer
    max_value = 999_999
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*")
    _units = {
        "sifiri": 0,
        "sifili": 0,
        "ɗaya": 1,
        # Plain ``d`` spellings occur in Hausa teaching material and informal
        # text where the hooked Boko letter is omitted.
        "daya": 1,
        "biyu": 2,
        "uku": 3,
        "huɗu": 4,
        "biyar": 5,
        "shida": 6,
        "shidda": 6,
        "bakwai": 7,
        "takwas": 8,
        "tara": 9,
    }
    _tens = {
        "ashirin": 20,
        "talatin": 30,
        "arba'in": 40,
        "hamsin": 50,
        "sittin": 60,
        "saba'in": 70,
        "tamanin": 80,
        "casa'in": 90,
    }
    _number_words = (
        set(_units)
        | set(_tens)
        | {
            "goma",
            "sha",
            "babu",
            "da",
            "gaira",
            "ɗari",
            "dubu",
            "alif",
            "dari",
        }
    )
    # Hausa references document an older/regional subtractive alternative
    # below each decade: e.g. ``ashirin biyu babu`` / ``ashirin gaira biyu``
    # for 18, and ``ɗari gaira biyu`` for 98. Keep this bounded to the
    # source-attested endings in 8 and 9 rather than generalizing subtraction.
    _subtractive_forms = {
        form: base - unit
        for base_word, base in _tens.items()
        for unit_word, unit in (("ɗaya", 1), ("daya", 1), ("biyu", 2))
        for form in (
            (base_word, unit_word, "babu"),
            (base_word, "gaira", unit_word),
        )
    }
    _subtractive_forms.update(
        {
            form: 100 - unit
            for unit_word, unit in (("ɗaya", 1), ("daya", 1), ("biyu", 2))
            for form in (
                ("ɗari", unit_word, "babu"),
                ("ɗari", "gaira", unit_word),
                ("dari", unit_word, "babu"),
                ("dari", "gaira", unit_word),
            )
        }
    )
    _unsupported_context = {
        "naira",
        "kobo",
        "ƙarfe",
        "karfe",
        "minti",
        "sakan",
        "ranar",
        "watan",
        "na",
        "ta",
        "kashi",
        "cikin",
        "bisa",
        "rabi",
        "rubu'i",
        "sulusi",
        # The digit-to-words renderer supports these larger scales, while this
        # word parser is intentionally bounded below one million. Preserve the
        # complete reverse-rendered phrase rather than converting its coefficient.
        "miliyan",
        "biliyan",
    }

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        return super()._normalize_word(word).replace("’", "'")

    @classmethod
    def _parse_under_hundred(cls, words: list[str]) -> int | None:
        if len(words) == 3:
            subtractive_value = cls._subtractive_forms.get(tuple(words))
            if subtractive_value is not None:
                return subtractive_value

        if len(words) == 1:
            if words[0] == "goma":
                return 10
            if words[0] in cls._units:
                return cls._units[words[0]]
            return cls._tens.get(words[0])

        if len(words) == 2 and words[0] == "sha":
            unit = cls._units.get(words[1])
            return 10 + unit if unit is not None and unit > 0 else None

        if len(words) == 3 and words[:2] == ["goma", "sha"]:
            unit = cls._units.get(words[2])
            return 10 + unit if unit is not None and unit > 0 else None

        if len(words) == 3 and words[1] == "da":
            tens = cls._tens.get(words[0])
            unit = cls._units.get(words[2])
            if tens is not None and unit is not None and unit > 0:
                return tens + unit
        return None

    @classmethod
    def _parse_component(cls, words: list[str]) -> tuple[int, int] | None:
        """Parse a number component without top-level ``da`` connectors."""
        if not words:
            return None
        subtractive_value = cls._subtractive_forms.get(tuple(words))
        if subtractive_value is not None:
            return subtractive_value, 10 if subtractive_value >= 10 else 1
        if words[0] in {"ɗari", "dari"}:
            if len(words) == 1:
                return 100, 100
            if len(words) == 2:
                multiplier = cls._units.get(words[1])
                if multiplier is not None and 1 <= multiplier <= 9:
                    return multiplier * 100, 100
            return None
        if words[0] == "dubu":
            return None

        value = cls._parse_under_hundred(words)
        if value is None:
            return None
        rank = 10 if value >= 10 else 1
        return value, rank

    @classmethod
    def _parse_components(cls, parts: list[list[str]]) -> int | None:
        if not parts or any(not part for part in parts):
            return None
        parsed = [cls._parse_component(part) for part in parts]
        if any(component is None for component in parsed):
            return None
        components = [component for component in parsed if component is not None]
        if len(components) > 1 and any(value == 0 for value, _ in components):
            return None
        ranks = [rank for _, rank in components]
        if any(left <= right for left, right in zip(ranks, ranks[1:])):
            return None
        # Standard Hausa forms 11–19 with ``goma sha unit``; ``da`` is for
        # adding a lower place. Do not reinterpret ``goma da ɗaya`` as eleven
        # while searching for possible thousand/remainder boundaries.
        if any(
            value == 10 and 0 < next_value < 10
            for (value, _), (next_value, _) in zip(components, components[1:])
        ):
            return None
        value = sum(number for number, _ in components)
        return value if value <= 999 else None

    @classmethod
    def _parse_phrase(cls, words: list[str]) -> int | None:
        parts = []
        current = []
        for word in words:
            if word == "da":
                if not current:
                    return None
                parts.append(current)
                current = []
            else:
                current.append(word)
        if not current:
            return None
        parts.append(current)

        scale_positions = [
            index
            for index, part in enumerate(parts)
            if part and part[0] in {"dubu", "alif"}
        ]
        if not scale_positions:
            return cls._parse_components(parts)
        if scale_positions != [0]:
            return None

        first = parts[0]
        if first == ["alif"]:
            return None
        coefficient = (1, 1) if len(first) == 1 else cls._parse_component(first[1:])
        if coefficient is None or coefficient[0] < 1:
            return None

        remainder_parts = parts[1:]
        candidates = set()
        for coefficient_end in range(len(remainder_parts) + 1):
            coefficient_parts = [
                coefficient,
                *(
                    cls._parse_component(part)
                    for part in remainder_parts[:coefficient_end]
                ),
            ]
            remainder_components = [
                cls._parse_component(part) for part in remainder_parts[coefficient_end:]
            ]
            if any(component is None for component in coefficient_parts):
                continue
            if any(component is None for component in remainder_components):
                continue

            coefficient_values = [
                component for component in coefficient_parts if component is not None
            ]
            remainder_values = [
                component for component in remainder_components if component is not None
            ]
            if any(value == 0 for value, _ in coefficient_values[1:]):
                continue
            if any(value == 0 for value, _ in remainder_values):
                continue
            coefficient_ranks = [rank for _, rank in coefficient_values]
            remainder_ranks = [rank for _, rank in remainder_values]
            if any(
                left <= right
                for left, right in zip(coefficient_ranks, coefficient_ranks[1:])
            ):
                continue
            if any(
                value == 10 and 0 < next_value < 10
                for (value, _), (next_value, _) in zip(
                    coefficient_values, coefficient_values[1:]
                )
            ):
                continue
            if any(
                left <= right
                for left, right in zip(remainder_ranks, remainder_ranks[1:])
            ):
                continue

            multiplier = sum(value for value, _ in coefficient_values)
            remainder = sum(value for value, _ in remainder_values)
            if 1 <= multiplier <= 999 and remainder <= 999:
                candidates.add(multiplier * 1_000 + remainder)

        # A spelling with more than one valid scale split is ambiguous; leave
        # it untouched instead of choosing between, for example, 20,001 and
        # 21,000 for ``dubu ashirin da ɗaya``.
        return next(iter(candidates)) if len(candidates) == 1 else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        best = None
        for end in range(start + 1, min(start + 24, len(words) + 1)):
            value = cls._parse_phrase(words[start:end])
            if value is not None:
                best = (value, end)
        return best

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word not in {"da", "sha"} and cls._is_number_word(word)

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        # A pre-nominal ``ɗaya`` before a definite noun can mean "the other".
        # Hausa marks the noun's definite form with a final -n/-r; ordinary
        # cardinal ``ɗaya`` in a predicate (for example, ``ɗaya ne``) remains
        # eligible for conversion.
        if (
            end == start + 1
            and cls._normalize_word(matches[start].group()) in {"ɗaya", "daya"}
            and end < len(matches)
            and text[matches[start].end() : matches[end].start()].isspace()
            and cls._normalize_word(matches[end].group()).endswith(("n", "r"))
        ):
            return False

        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if (
            previous in cls._unsupported_context
            or following in cls._unsupported_context
        ):
            return False
        if following == "ga":
            return False
        if start and "-" in text[matches[start - 1].end() : matches[start].start()]:
            return False
        if (
            end < len(matches)
            and "-" in text[matches[end - 1].end() : matches[end].start()]
        ):
            return False
        return True
