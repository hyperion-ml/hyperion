"""Latvian standalone cardinal integers.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_LV.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_lv.py
https://www.apgads.lu.lv/fileadmin/user_upload/lu_portal/apgads/izdevumi/2021/Latvian_Grammar-2021.pdf
https://tezaurs.lv/komats%3A1
https://www.uzdevumi.lv/p/fizika/10-klase/eksperimentalais-un-petniecibas-darbs-fizika-13281/mervienibas-normalforma-zimigie-cipari-13363/re-558ec2f9-f763-4165-946c-10ee685fd6ac

Supports nonnegative cardinal integers through 10**33 - 1. Standalone
masculine forms are used; agreement with a following noun is not inferred.
Signed scientific notation uses the Latvian comma decimal mark, speaks the
mantissa and exponent, and does not evaluate the power.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)

_LATVIAN_SCALES = (
    ("tūkstotis", "tūkstoši", "tūkstošu"),
    ("miljons", "miljoni", "miljonu"),
    ("miljards", "miljardi", "miljardu"),
    ("triljons", "triljoni", "triljonu"),
    ("kvadriljons", "kvadriljoni", "kvadriljonu"),
    ("kvintiljons", "kvintiljoni", "kvintiljonu"),
    ("sikstiljons", "sikstiljoni", "sikstiljonu"),
    ("septiljons", "septiljoni", "septiljonu"),
    ("oktiljons", "oktiljoni", "oktiljonu"),
    ("nontiljons", "nontiljoni", "nontiljonu"),
)


class LatvianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Latvian cardinals, comma decimals, percentages, and EUR amounts.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 10**33 - 1
    _RICH_NUMBER_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}.,:/+\-])(?<!\p{Nd}[ \u00a0\u202f])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix_currency>(?i:EUR)|€)\s*)?(?P<number>"
        r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?)(?P<suffix>\s*(?:%|(?i:EUR)|€))?"
        r"(?![\p{L}\p{M}\p{N}:/+\-]|[.,]\p{Nd})(?![ \u00a0\u202f]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _GROUPED_NUMBER_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}])(?:(?:EUR|€)\s*)?"
        r"\p{Nd}+(?:[ \u00a0\u202f]\p{Nd}+)"
        r"+(?:,\p{Nd}+)?(?:\s*(?:%|EUR|€))?(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _EURO_CANDIDATE = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}])(?:[+\-−]?\s*)?(?:(?:EUR|€)\s*"
        r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:[.,]\p{Nd}+)?\s*(?:EUR|€|%)?|"
        r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:[.,]\p{Nd}+)?\s*(?:EUR|€))"
        r"(?![\p{L}\p{M}\p{N}])",
        flags=regex.IGNORECASE,
    )
    _ones = (
        "nulle",
        "viens",
        "divi",
        "trīs",
        "četri",
        "pieci",
        "seši",
        "septiņi",
        "astoņi",
        "deviņi",
    )
    _teens = (
        "desmit",
        "vienpadsmit",
        "divpadsmit",
        "trīspadsmit",
        "četrpadsmit",
        "piecpadsmit",
        "sešpadsmit",
        "septiņpadsmit",
        "astoņpadsmit",
        "deviņpadsmit",
    )
    _tens = (
        "",
        "",
        "divdesmit",
        "trīsdesmit",
        "četrdesmit",
        "piecdesmit",
        "sešdesmit",
        "septiņdesmit",
        "astoņdesmit",
        "deviņdesmit",
    )
    _hundreds = ("", "simts", "simti", "simtu")
    _scales = _LATVIAN_SCALES
    scales = _scales

    def __call__(self, text: str) -> str:
        """Convert supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported integers spelled in Latvian.
        """
        text, originals = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._RICH_NUMBER_PATTERN.sub(self._replace_rich_number, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, originals)

    def protect_unsupported_numbers(
        self,
        text: str,
        supported_pattern=None,
        currency_markers=None,
        additional_pattern=None,
    ):
        """Allow researched Latvian comma-decimal, percent, and EUR forms through."""

        def is_supported(token: str) -> bool:
            scientific = self._scientific_components(token)
            if scientific is not None:
                _, integer_digits, _, _, _ = scientific
                return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
            match = self._RICH_NUMBER_PATTERN.fullmatch(token)
            if match is None:
                return False
            prefix_currency = match.group("prefix_currency")
            suffix = (match.group("suffix") or "").strip().upper()
            if prefix_currency and suffix:
                return False
            if prefix_currency or suffix in {"EUR", "€"}:
                number = match.group("number")
                if "," in number and len(number.rsplit(",", 1)[1]) != 2:
                    return False
            return True

        extra_patterns = [self._GROUPED_NUMBER_CANDIDATE, self._EURO_CANDIDATE]
        if additional_pattern is not None:
            extra_patterns.append(additional_pattern)
        extra_pattern = regex.compile(
            "(?:" + "|".join(pattern.pattern for pattern in extra_patterns) + ")",
            flags=regex.IGNORECASE,
        )

        return super().protect_unsupported_numbers(
            text,
            supported_pattern=is_supported,
            currency_markers=currency_markers,
            additional_pattern=extra_pattern,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Latvian comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating the exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = self._spell(int(integer_digits or "0"))
        if fraction_digits:
            mantissa += " komats " + " ".join(
                self._ones[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "mīnus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "mīnus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{mantissa} reizināts ar desmit pakāpē {exponent}"

    @staticmethod
    def _ascii_digits(digits: str) -> str:
        return "".join(str(int(char)) if char.isdecimal() else char for char in digits)

    def _replace_rich_number(self, match: regex.Match[str]) -> str:
        token = match.group(0)
        number = match.group("number")
        suffix = (match.group("suffix") or "").strip().upper()
        prefix_currency = match.group("prefix_currency")
        if prefix_currency and suffix:
            return token
        sign = match.group("sign")
        grouped = regex.fullmatch(
            r"\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+(?:,\p{Nd}+)?",
            number,
        )
        if " " in number and grouped is None:
            return token
        number = regex.sub(r"[ \u00a0\u202f]", "", number)
        integer, comma, fraction = number.partition(",")
        integer = self._ascii_digits(integer)
        fraction = self._ascii_digits(fraction)
        significant_integer = integer.lstrip("0") or "0"
        if (len(integer) > 1 and integer.startswith("0")) or len(
            significant_integer
        ) > 34:
            return token
        value = int(significant_integer)
        if value > self.max_value or (fraction and len(fraction) > 33):
            return token

        words = self._spell(value)
        if comma:
            # The Latvian Language Handbook gives 2,5 as “divi, komats, pieci”
            # and 10,25 as “desmit, komats, divdesmit pieci”. Preserve zero
            # places at the start of the fractional part as separate words.
            leading_zeros = len(fraction) - len(fraction.lstrip("0"))
            fractional_value = int(fraction) if fraction else 0
            fraction_words = ["nulle"] * leading_zeros
            if fractional_value or not leading_zeros:
                fraction_words.append(self._spell(fractional_value))
            words = f"{words} komats {' '.join(fraction_words)}"

        if suffix == "%":
            if comma:
                percent_form = "procenti"
            else:
                percent_form = self._counted_form(
                    value, "procents", "procenti", "procentu"
                )
            words = f"{words} {percent_form}"
        elif prefix_currency or suffix in {"EUR", "€"}:
            if comma and len(fraction) != 2:
                return token
            words = f"{words} eiro"
            if comma:
                cents = int(fraction)
                if cents == 0:
                    cent_form = "centu"
                else:
                    cent_form = self._counted_form(cents, "cents", "centi", "centu")
                words = f"{self._spell(value)} eiro un {self._spell(cents)} {cent_form}"
        if sign in {"-", "−"}:
            words = f"mīnus {words}"
        elif sign == "+":
            words = f"plus {words}"
        return words

    @staticmethod
    def _counted_form(
        value: int, singular: str, plural: str, genitive_plural: str
    ) -> str:
        if value < 0:
            return plural
        last_two = value % 100
        if value == 0 or last_two == 10 or 11 <= last_two <= 19:
            return genitive_plural
        if value % 10 == 1:
            return singular
        if value % 10 == 0 or 2 <= value % 10 <= 9:
            return plural
        return genitive_plural

    def _replace(self, match: re.Match[str]) -> str:
        token = match.group()
        if len(token) > 1 and token.startswith("0"):
            return token
        significant = token.lstrip("0") or "0"
        if len(significant) > len(str(self.max_value)):
            return token
        value = int(significant)
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        words = []
        if hundreds:
            if hundreds == 1:
                words.append("simtu" if remainder < 10 and remainder else "simts")
            else:
                words.extend((self._ones[hundreds], "simti"))
        tens, ones = divmod(remainder, 10)
        if tens == 1:
            words.append(self._teens[ones])
        else:
            if tens:
                words.append(self._tens[tens])
            if ones:
                words.append(self._ones[ones])
        return " ".join(words)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        if value % 10 == 1 and value % 100 != 11:
            return forms[0]
        if value:
            return forms[1]
        return forms[2]

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        chunks = []
        while value:
            chunks.append(value % 1000)
            value //= 1000
        words = []
        for scale_index in range(len(chunks) - 1, -1, -1):
            chunk = chunks[scale_index]
            if not chunk:
                continue
            if scale_index:
                if chunk != 1:
                    words.append(self._under_thousand(chunk))
                words.append(self._scale_form(chunk, self._scales[scale_index - 1]))
            else:
                words.append(self._under_thousand(chunk))
        return " ".join(words)


class LatvianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Latvian standalone cardinal phrases to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = LatvianDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["nulle"])
    max_value = LatvianDigitsToWordsNumberNormalizer.max_value

    _ones = {
        "viens": 1,
        "divi": 2,
        "trīs": 3,
        "četri": 4,
        "pieci": 5,
        "seši": 6,
        "septiņi": 7,
        "astoņi": 8,
        "deviņi": 9,
    }
    _small = {
        "nulle": 0,
        **_ones,
        "desmit": 10,
        "vienpadsmit": 11,
        "divpadsmit": 12,
        "trīspadsmit": 13,
        "četrpadsmit": 14,
        "piecpadsmit": 15,
        "sešpadsmit": 16,
        "septiņpadsmit": 17,
        "astoņpadsmit": 18,
        "deviņpadsmit": 19,
    }
    _tens = {
        "divdesmit": 20,
        "trīsdesmit": 30,
        "četrdesmit": 40,
        "piecdesmit": 50,
        "sešdesmit": 60,
        "septiņdesmit": 70,
        "astoņdesmit": 80,
        "deviņdesmit": 90,
    }
    _hundreds = {
        "simt": 100,
        "simts": 100,
        "simtu": 100,
        "divsimt": 200,
        "trīssimt": 300,
        "četrsimt": 400,
        "piecsimt": 500,
        "sešsimt": 600,
        "septiņsimt": 700,
        "astoņsimt": 800,
        "deviņsimt": 900,
    }
    # Latvian Grammar §2.3.20 explicitly attests ``divi desmiti`` as a
    # phrasal alternative for twenty. Keep the plural noun out of general
    # composition until other coefficients are independently validated.
    _plural_tens_alternative = ("divi", "desmiti")
    # Latvian Grammar §2.3.16 explicitly gives these fused 2,000/3,000/5,000
    # forms, and §2.3.17 gives ``astoņtūkstoš`` in a larger cardinal.
    _fused_thousands = {
        "divtūkstoš": 2_000,
        "trīstūkstoš": 3_000,
        "piectūkstoš": 5_000,
        "astoņtūkstoš": 8_000,
    }
    _scales = {
        "tūkstoš": 1_000,
        "tūkstotis": 1_000,
        "tūkstoši": 1_000,
        "tūkstošu": 1_000,
        "miljons": 1_000_000,
        "miljoni": 1_000_000,
        "miljonu": 1_000_000,
        "miljards": 1_000_000_000,
        "miljardi": 1_000_000_000,
        "miljardu": 1_000_000_000,
        **{
            form: 10 ** (12 + 3 * index)
            for index, forms in enumerate(_LATVIAN_SCALES[3:])
            for form in forms
        },
    }
    _singular_scales = {forms[0] for forms in _LATVIAN_SCALES} | {
        "tūkstoš",
        "tūkstotis",
        "miljons",
        "miljards",
    }
    _unsupported_number_words = {
        # Keep ordinal expressions and currency amounts intact instead of
        # converting only their cardinal-looking component.
        "pirmais",
        "pirmā",
        "otrais",
        "otrā",
        "trešais",
        "trešā",
        "ceturtais",
        "ceturtā",
        "piektais",
        "piektā",
        "sestais",
        "sestā",
        "septītais",
        "septītā",
        "astotais",
        "astotā",
        "devītais",
        "devītā",
        "desmitais",
        "desmitā",
        "vienpadsmitais",
        "vienpadsmitā",
        "divpadsmitais",
        "divpadsmitā",
        "eiro",
        "euro",
        "cents",
        "centi",
        "centu",
        "dolārs",
        "dolāri",
        "dolāru",
        "lats",
        "lati",
        "latu",
        "santīms",
        "santīmi",
        "santīmu",
        "komats",
        "procenti",
        "procentu",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._small
            or word in cls._tens
            or word in cls._hundreds
            or word in {"simti", "desmiti"}
            or word in cls._fused_thousands
            or word in cls._scales
            or word in cls._unsupported_number_words
        )

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Latvian unit, teen, tens, and hundred constructions."""
        if start >= len(words):
            return None
        i = start
        value = 0
        word = words[i]
        if word in cls._hundreds:
            value = cls._hundreds[word]
            i += 1
        elif (
            i + 1 < len(words)
            and words[i] in cls._ones
            and cls._ones[words[i]] > 1
            and words[i + 1] == "simti"
        ):
            value = cls._ones[word] * 100
            i += 2

        if i < len(words):
            if words[i] in cls._small and cls._small[words[i]] < 20:
                if value and cls._small[words[i]] == 0:
                    return None
                value += cls._small[words[i]]
                i += 1
            elif words[i] in cls._tens:
                value += cls._tens[words[i]]
                i += 1
                if i < len(words) and words[i] in cls._ones:
                    value += cls._ones[words[i]]
                    i += 1
        if i == start:
            return None
        return value, i

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse a complete descending-scale Latvian cardinal expression."""
        if tuple(words[start : start + 2]) == cls._plural_tens_alternative:
            return 20, start + 2
        first = words[start]
        if first == "nulle":
            return 0, start + 1
        if first in cls._fused_thousands:
            value = cls._fused_thousands[first]
            end = start + 1
            if end < len(words) and cls._is_number_word(words[end]):
                remainder = cls._parse_under_thousand(words, end)
                if remainder is None:
                    return None
                remainder_value, remainder_end = remainder
                if remainder_end < len(words) and cls._is_number_word(
                    words[remainder_end]
                ):
                    return None
                value += remainder_value
                end = remainder_end
            return value, end

        i = start
        total = 0
        previous_scale = cls.max_value + 1
        parsed_any = False
        while i < len(words):
            parsed = cls._parse_under_thousand(words, i)
            if parsed is None:
                # Latvian often omits vien- before a scale (tūkstotis, miljons).
                if words[i] in cls._scales:
                    chunk, end = 1, i
                else:
                    return None
            else:
                chunk, end = parsed

            if end < len(words) and words[end] in cls._scales:
                scale_word = words[end]
                scale = cls._scales[scale_word]
                if scale >= previous_scale or chunk == 0 or chunk > 999:
                    return None
                if scale_word == "tūkstoš" and chunk != 1:
                    return None
                singular_chunk = chunk % 10 == 1 and chunk % 100 != 11
                if (scale_word in cls._singular_scales) != singular_chunk:
                    return None
                total += chunk * scale
                previous_scale = scale
                i = end + 1
                parsed_any = True
                continue

            if chunk > 999:
                return None
            total += chunk
            i = end
            parsed_any = True
            break

        if not parsed_any or i == start:
            return None
        # Bare "viens" is also a common pronoun/determiner. Accept it only
        # inside a compound numeral, including before a scale.
        if i - start == 1 and words[start] == "viens":
            return None
        if i < len(words) and cls._is_number_word(words[i]):
            return None
        return total, i
