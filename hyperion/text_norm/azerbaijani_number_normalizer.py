"""Azerbaijani cardinal integers in the Latin alphabet.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_AZ.py
https://minio.la.utexas.edu/webeditor-files/slavic/pdf/azeri.pdf
https://en.wikibooks.org/wiki/Azerbaijani/Contents_%28Latin%29/Cardinal_numbers
https://www.trims.edu.az/noduploads/book/quot-riyaziyyat-quot-fanni-uzra-8-ci-sinif-ucun-darslik-backup.pdf
https://sherloc.unodc.org/cld/uploads/res/uncac/LegalLibrary/Iran/Laws/Monetary%20and%20banking%20law%20%281972%29.pdf
https://minnacrd.ru/index.php/activities/azerbaidzancy-3369
https://www.cbr.ru/eng/cash_circulation/

Supports nonnegative cardinal integers through 999,999,999,999, Azerbaijani decimal
expressions, AZN amounts, and whole-unit IRR amounts using the sourced name
``İran rialı``. Whole-unit RUB amounts retain their ISO code because an Azerbaijani
currency name has not been verified. IRR/RUB minor-unit readings are unsupported.
The canonical cardinal forms omit bir before yüz and min and use milyard for 10**9.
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


class AzerbaijaniDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Azerbaijani cardinals and supported numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _GROUPED_INTEGER = r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>₼|AZN|IRR|RUB)\s*(?P<prefix_sign>[+\-−]?)"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\p{{Nd}}{{1,2}})?)"
        r"\s*(?P<suffix>AZN|₼|IRR|RUB))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|,\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CURRENCY_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])(?P<sign>[+\-−]?)(?:"
        rf"(?:₼|AZN|IRR|RUB)\s*[+\-−]?\s*{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?|"
        rf"{_GROUPED_INTEGER}(?:,\p{{Nd}}+)?\s*(?:AZN|₼|IRR|RUB))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"\s*(?:\+|−|-|×|x|X|÷|/)\s*"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _RICH_NUMBER_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?P<integer>{_GROUPED_INTEGER})"
        r"(?:,(?P<fraction>\p{Nd}+))?(?:\s*(?P<percent>[%％]))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )
    _ones = (
        "sıfır",
        "bir",
        "iki",
        "üç",
        "dörd",
        "beş",
        "altı",
        "yeddi",
        "səkkiz",
        "doqquz",
    )
    _tens = (
        "",
        "on",
        "iyirmi",
        "otuz",
        "qırx",
        "əlli",
        "altmış",
        "yetmiş",
        "səksən",
        "doxsan",
    )
    _scales = (
        (1_000_000_000, "milyard", False),
        (1_000_000, "milyon", False),
        (1_000, "min", True),
    )

    def __call__(self, text: str) -> str:
        """Convert cardinals, decimals, signs, percentages, scientific notation, and AZN.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Azerbaijani.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_currency_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._RICH_NUMBER_PATTERN.sub(self._replace_rich_number, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Keep unsupported formatted values intact through text cleanup."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_rich_number,
            additional_pattern=regex.compile(
                rf"(?:{cls._CURRENCY_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ARITHMETIC_CANDIDATE_PATTERN.pattern})",
                flags=cls._CURRENCY_CANDIDATE_PATTERN.flags
                | cls._ARITHMETIC_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _is_supported_rich_number(cls, token: str) -> bool:
        scientific = cls._scientific_components(token)
        if scientific is not None:
            sign, integer_digits, fraction_digits, _, _ = scientific
            try:
                integer_value = int(integer_digits)
            except ValueError:
                return False
            # Azerbaijani school materials define standard notation with a
            # coefficient from 1 (inclusive) to 10 (exclusive). Keep the
            # mantissa's decimal precision within the sourced decimal rules.
            return (
                len(integer_digits) == 1
                and 1 <= integer_value < 10
                and len(fraction_digits) <= 2
            )
        currency_match = cls._CURRENCY_PATTERN.fullmatch(token)
        if currency_match is not None:
            return cls._is_supported_currency(currency_match)
        match = cls._RICH_NUMBER_PATTERN.fullmatch(token)
        if match is None:
            return False
        integer = regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
        if len(integer) > 1 and integer.startswith("0"):
            return False
        try:
            if cls._integer_value(integer) > cls.max_value:
                return False
        except ValueError:
            return False
        # Keep three-digit comma fractions unchanged because they are
        # ambiguous with grouped integers in the current input convention.
        return match.group("fraction") is None or len(match.group("fraction")) <= 2

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Azerbaijani comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render normalized base-ten notation without evaluating its power."""
        original = match.group()
        parts = self._scientific_components(original)
        if parts is None or not self._is_supported_rich_number(original):
            return original

        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(self._integer_value(integer_digits))
        if fraction_digits:
            denominator = "onda" if len(fraction_digits) == 1 else "yüzdə"
            numerator = (
                " ".join(self._spell(int(digit)) for digit in fraction_digits)
                if "0" in fraction_digits
                else self._spell(self._integer_value(fraction_digits))
            )
            mantissa += f" tam {denominator} {numerator}"
        if sign in {"-", "−"}:
            mantissa = f"mənfi {mantissa}"
        elif sign == "+":
            mantissa = f"müsbət {mantissa}"

        exponent = self._spell(self._integer_value(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"mənfi {exponent}"
        elif exponent_sign == "+":
            exponent = f"müsbət {exponent}"
        return f"{mantissa} vurulsun on üstü {exponent}"

    @staticmethod
    def _integer_value(digits: str) -> int:
        return int("".join(str(unicodedata.decimal(char)) for char in digits))

    def _replace_currency_amounts(self, text: str) -> str:
        """Render AZN and whole-unit IRR amounts; retain RUB codes."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_currency(match):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer_text, comma, fraction = amount.partition(",")
            integer = self._integer_value(
                regex.sub(r"[ \u00a0\u202f]", "", integer_text)
            )
            currency = (match.group("prefix") or match.group("suffix")).upper()
            sign = match.group("sign") or match.group("prefix_sign") or ""
            if currency in {"IRR", "RUB"}:
                if comma or (len(integer_text) > 1 and integer_text.startswith("0")):
                    return match.group()
                currency_name = "İran rialı" if currency == "IRR" else currency
                words = f"{self._spell(integer)} {currency_name}"
                if sign in {"-", "−"}:
                    return f"mənfi {words}"
                return f"müsbət {words}" if sign == "+" else words

            words = f"{self._spell(integer)} manat"
            if comma:
                qəpik = self._integer_value(fraction.ljust(2, "0"))
                if qəpik:
                    qepik_words = f"{self._spell(qəpik)} qəpik"
                    words += f" {qepik_words}"
            if sign in {"-", "−"}:
                return f"mənfi {words}"
            return f"müsbət {words}" if sign == "+" else words

        return self._CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_currency(cls, match: regex.Match[str]) -> bool:
        if match.group("sign") and match.group("prefix_sign"):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        currency = (match.group("prefix") or match.group("suffix")).upper()
        integer_text, _, fraction = amount.partition(",")
        groups = regex.split(r"[ \u00a0\u202f]", integer_text)
        if len(groups) > 1 and (
            not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:])
        ):
            return False
        try:
            if currency in {"IRR", "RUB"}:
                return (
                    not fraction
                    and not (len(integer_text) > 1 and integer_text.startswith("0"))
                    and cls._integer_value("".join(groups)) <= cls.max_value
                )
            return (
                cls._integer_value("".join(groups)) <= cls.max_value
                and len(fraction) <= 2
            )
        except ValueError:
            return False

    def _replace_rich_number(self, match: regex.Match[str]) -> str:
        if not self._is_supported_rich_number(match.group()):
            return match.group()
        integer = self._integer_value(
            regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
        )
        words = self._spell(integer)
        fraction = match.group("fraction")
        if fraction is not None:
            digits = "".join(str(unicodedata.decimal(char)) for char in fraction)
            denominator = "onda" if len(digits) == 1 else "yüzdə"
            numerator = (
                " ".join(self._spell(int(digit)) for digit in digits)
                if "0" in digits
                else self._spell(int(digits))
            )
            words = f"{words} tam {denominator} {numerator}"
        if match.group("percent"):
            words += " faiz"
        if match.group("sign") in {"-", "−"}:
            words = f"mənfi {words}"
        elif match.group("sign") == "+":
            words = f"müsbət {words}"
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        words = []
        if hundreds:
            if hundreds > 1:
                words.append(self._ones[hundreds])
            words.append("yüz")
        tens, ones = divmod(remainder, 10)
        if tens:
            words.append(self._tens[tens])
        if ones:
            words.append(self._ones[ones])
        return " ".join(words)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        words = []
        for scale, name, omit_one in self._scales:
            group, value = divmod(value, scale)
            if group:
                if group == 1 and omit_one:
                    words.append(name)
                else:
                    words.append(f"{self._under_thousand(group)} {name}")
        if value:
            words.append(self._under_thousand(value))
        return " ".join(words)


class AzerbaijaniWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Azerbaijani cardinal groups and descending scale words.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-word class for API metadata.
        max_value: Largest cardinal integer accepted by the parser.
    """

    digits_to_words_normalizer_class = AzerbaijaniDigitsToWordsNumberNormalizer
    max_value = AzerbaijaniDigitsToWordsNumberNormalizer.max_value

    _ones = {
        "sıfır": 0,
        "bir": 1,
        "iki": 2,
        "üç": 3,
        "dörd": 4,
        "beş": 5,
        "altı": 6,
        "yeddi": 7,
        "səkkiz": 8,
        "doqquz": 9,
    }
    _tens = {
        "on": 10,
        "iyirmi": 20,
        "otuz": 30,
        "qırx": 40,
        "əlli": 50,
        "altmış": 60,
        "yetmiş": 70,
        "səksən": 80,
        "həştad": 80,
        "doxsan": 90,
    }
    _hundred_words = {"yüz": 100}
    _scales = {
        "min": 1_000,
        "milyon": 1_000_000,
        "milyard": 1_000_000_000,
        "milyar": 1_000_000_000,
    }
    _number_words = set(_ones) | set(_tens) | set(_hundred_words) | set(_scales)
    _unsupported_context = {
        "manat",
        "manatı",
        "qəpik",
        "dollar",
        "avro",
        "funt",
        "rubl",
        "lirə",
        "dinar",
        "dirhəm",
        "faiz",
        "vergül",
        "il",
        "ildə",
        "ay",
        "gün",
        "həftə",
        "saat",
        "dəqiqə",
        "saniyə",
        "mənfi",
        "müsbət",
        "yarım",
        "dörddə",
        "üçdə",
        "birinci",
        "ikinci",
        "üçüncü",
        "trilyon",
        "katrilyon",
    }
    # Gregorian month names from CLDR's Azerbaijani locale. Dates are outside
    # this cardinal parser's scope, so preserve the adjacent day number.
    _month_names = frozenset(
        {
            "yanvar",
            "fevral",
            "mart",
            "aprel",
            "may",
            "iyun",
            "iyul",
            "avqust",
            "sentyabr",
            "oktyabr",
            "noyabr",
            "dekabr",
        }
    )
    # UT Austin's month+day date examples use genitive month forms (e.g.
    # ``iyunun on üçündə``). They also mark the day number as an ordinal.
    _genitive_month_names = frozenset(
        {
            "yanvarın",
            "fevralın",
            "martın",
            "aprelin",
            "mayın",
            "iyunun",
            "iyulun",
            "avqustun",
            "sentyabrın",
            "oktyabrın",
            "noyabrın",
            "dekabrın",
        }
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can participate in an Azerbaijani cardinal."""
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Azerbaijani tens, units, and compositional teens.

        Args:
            words: Normalized tokens in the current number expression.
            start: Index of the first candidate token.

        Returns:
            The value and exclusive end index, or ``None`` if no group starts
            at ``start``.
        """
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._ones:
            return cls._ones[word], start + 1
        if word not in cls._tens:
            return None
        value = cls._tens[word]
        # Azerbaijani forms 11–19 compositionally as ``on`` followed by a unit.
        if word == "on" and start + 1 < len(words) and words[start + 1] in cls._ones:
            if cls._ones[words[start + 1]] == 0:
                return None
            return value + cls._ones[words[start + 1]], start + 2
        if start + 1 < len(words) and words[start + 1] in cls._ones:
            if cls._ones[words[start + 1]] == 0:
                return None
            return value + cls._ones[words[start + 1]], start + 2
        return value, start + 1

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse a cardinal group below one thousand.

        Args:
            words: Normalized tokens in the current number expression.
            start: Index of the first candidate token.

        Returns:
            The value and exclusive end index, or ``None`` if no group starts
            at ``start``.
        """
        if start >= len(words):
            return None
        if words[start] == "yüz":
            value, end = 100, start + 1
        elif (
            words[start] in cls._ones
            and cls._ones[words[start]] > 0
            and words[start] != "bir"
            and start + 1 < len(words)
            and words[start + 1] == "yüz"
        ):
            value, end = cls._ones[words[start]] * 100, start + 2
        else:
            return cls._parse_under_hundred(words, start)

        remainder = cls._parse_under_hundred(words, end)
        if remainder is not None:
            if remainder[0] == 0:
                return None
            return value + remainder[0], remainder[1]
        return value, end

    @classmethod
    def _is_valid_number_span(
        cls,
        text: str,
        matches: list[re.Match[str]],
        start: int,
        end: int,
    ) -> bool:
        """Keep cardinal-like forms unchanged in unsupported numeric contexts."""
        prefix = text[: matches[start].start()]
        suffix = text[matches[end - 1].end() :]
        if re.search(r"[$€£¥₹]\s*$", prefix) or re.match(r"\s*%", suffix):
            return False
        if any(
            not text[matches[index - 1].end() : matches[index].start()].isspace()
            for index in range(start + 1, end)
        ):
            return False
        context = [
            cls._normalize_word(matches[index].group())
            for index in range(max(0, start - 3), min(len(matches), end + 3))
            if (
                index < start
                and cls._tokens_share_sentence(text, matches, index, start)
            )
            or (
                index >= end
                and cls._tokens_share_sentence(text, matches, end - 1, index)
            )
        ]
        ordinal_endings = (
            "ıncı",
            "inci",
            "uncu",
            "üncü",
            "ncı",
            "nci",
            "ncu",
            "ncü",
        )
        if any(word.endswith(ordinal_endings) for word in context):
            return False
        return not any(
            word in cls._unsupported_context
            or word in cls._month_names
            or word in cls._genitive_month_names
            for word in context
        )

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one Azerbaijani cardinal with descending scale groups.

        Args:
            words: Normalized tokens in the current punctuation-bounded span.
            start: Index of the first candidate number word.

        Returns:
            The integer and exclusive end index, or ``None`` for malformed or
            ambiguous input.
        """
        index = start
        total = 0
        previous_scale = cls.max_value + 1
        saw_scale = False
        while index < len(words):
            if words[index] in cls._scales:
                scale = cls._scales[words[index]]
                group, end = 1, index + 1
            else:
                parsed = cls._parse_under_thousand(words, index)
                if parsed is None:
                    break
                group, end = parsed
                if end < len(words) and words[end] in cls._scales:
                    scale = cls._scales[words[end]]
                    end += 1
                else:
                    scale = None

            if scale is not None:
                if group == 0 or scale >= previous_scale:
                    return None
                total += group * scale
                previous_scale = scale
                saw_scale = True
                index = end
                if index < len(words) and cls._is_number_word(words[index]):
                    # Azerbaijani cardinal groups are adjacent in the written
                    # phrase; punctuation and non-number words delimit them.
                    continue
                break

            if saw_scale:
                if group == 0 or group >= previous_scale:
                    return None
                total += group
                index = end
            elif group == 1 and end == start + 1:
                # ``bir`` is also an indefinite article; require a scale or
                # another numeric component before converting it.
                return None
            elif group == 100 and words[start] in {"yüz", "bir"}:
                # ``yüz`` also means "face"; do not rewrite the isolated
                # homograph or ``bir yüz`` without a further numeric cue.
                return None
            else:
                total += group
                index = end
            break

        if index == start or total > cls.max_value:
            return None
        return total, index
