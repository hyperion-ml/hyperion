"""Normalize Tajik cardinal and supported numeric expressions in Cyrillic.

The explicit word-to-digit parser follows Perry, *A Tajik Persian Reference
Grammar*, §§2.49–2.51 (cardinals, number phrases, and connective ``-у/-ю``).
The digits-to-words renderer also handles comma decimals, negative values,
percentages, and explicit TJS amounts. It preserves unsupported currencies,
dates, fractions, scientific notation, and times. Tajik mathematics materials
document positive values with ``плюс`` (for example, ``+2``); this reading is
also used for explicitly marked positive TJS amounts.
https://kitobkhon.net/wp-content/uploads/2024/09/kitobkhon-net-matematika-6.pdf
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


class TajikDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Tajik cardinals and researched numeric expressions.

    Attributes:
        max_value: Largest supported cardinal value.
    """

    max_value = 999_999_999_999
    _ones = (
        "сифр",
        "як",
        "ду",
        "се",
        "чор",
        "панҷ",
        "шаш",
        "ҳафт",
        "ҳашт",
        "нӯҳ",
    )
    _teens = (
        "даҳ",
        "ёздаҳ",
        "дувоздаҳ",
        "сездаҳ",
        "чордаҳ",
        "понздаҳ",
        "шонздаҳ",
        "ҳабдаҳ",
        "ҳашдаҳ",
        "нуздаҳ",
    )
    _tens = (
        "",
        "",
        "бист",
        "сӣ",
        "чил",
        "панҷоҳ",
        "шаст",
        "ҳафтод",
        "ҳаштод",
        "навад",
    )
    _hundreds = (
        "",
        "сад",
        "дусад",
        "сесад",
        "чорсад",
        "панҷсад",
        "шашсад",
        "ҳафтсад",
        "ҳаштсад",
        "нӯҳсад",
    )
    _scales = (
        (1_000_000_000, "миллиард"),
        (1_000_000, "миллион"),
        (1_000, "ҳазор"),
    )
    _word_values = {
        **{word: value for value, word in enumerate(_ones)},
        **{word: value for value, word in enumerate(_teens, 10)},
        **{word: value * 10 for value, word in enumerate(_tens) if word},
        **{word: value * 100 for value, word in enumerate(_hundreds) if word},
        "сифр": 0,
        "ноль": 0,
        "нол": 0,
        "чахор": 4,
        "чаҳор": 4,
        "сенздаҳ": 13,
        "ҳафдаҳ": 17,
        "шиш": 6,
        "чиҳил": 40,
        "чил": 40,
        "си": 30,
        "панҷох": 50,
        "панҷоҳ": 50,
        "яксад": 100,
    }
    _scale_values = {word: scale for scale, word in _scales}
    _word_re = re.compile(r"[^\W\d_]+(?:у|ю)?", re.UNICODE)
    _decimal_pattern = BaseNumberNormalizer._decimal_percent_expression_pattern((",",))
    _grouped_integer_pattern = regex.compile(
        r"\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+"
    )
    _currency_number = (
        r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)(?:,\p{Nd}+)?"
    )
    _tjs_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>(?i:TJS))\s*(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>"
        + _currency_number
        + r")|(?P<suffix_amount>"
        + _currency_number
        + r")\s*(?P<suffix>(?i:TJS)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    _tjs_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?"
        r"(?:(?i:TJS)\s*[+\-−]?\s*"
        + _currency_number
        + r"|"
        + _currency_number
        + r"\s*(?i:TJS))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _decimal_denominators = {
        1: "даҳ",
        2: "сад",
        3: "ҳазор",
        4: "даҳ ҳазор",
    }

    def __call__(self, text: str) -> str:
        """Expand digits and canonicalize unambiguous multiword cardinals.

        Args:
            text: Text containing Tajik number expressions.

        Returns:
            Text with supported numbers written in standard Tajik.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._normalize_spelled_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_tjs_amounts(text)
        text = self._replace_decimal_percent_expressions(text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+\-])\p{Nd}+(?![\w:/+\-]|[.,](?=\p{Nd}))",
            self._replace_digits,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_expression(cls, token: str) -> bool:
        """Return whether a complete supported Tajik numeric token is valid."""
        if cls._scientific_components(token) is not None:
            return True
        if cls._is_supported_tjs_amount(token):
            return True
        match = cls._decimal_pattern.fullmatch(token)
        if match is None:
            return False
        fraction = match.group("fraction")
        if fraction is not None and len(fraction) > 4:
            return False
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported scientific literals without evaluating exponents."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation with Tajik mathematical terminology."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("," + fraction if fraction else "")
        mantissa_words = self._replace_decimal_percent_expressions(mantissa)
        if sign in {"-", "−"}:
            mantissa_words = "минус " + mantissa_words
        elif sign == "+":
            mantissa_words = "плюс " + mantissa_words
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "минус " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "плюс " + exponent_words
        return f"{mantissa_words} зарб ба даҳ ба дараҷаи {exponent_words}"

    @classmethod
    def _is_supported_tjs_amount(cls, token: str) -> bool:
        """Validate an explicit TJS amount with at most two diram digits."""
        match = cls._tjs_pattern.fullmatch(token)
        if match is None:
            return False
        if match.group("sign") and match.group("prefix_sign"):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer, comma, fraction = amount.partition(",")
        if len(fraction) > 2:
            return False
        integer_digits = "".join(
            str(unicodedata.decimal(char))
            for char in regex.sub(r"[ \u00a0\u202f]", "", integer)
        )
        return (
            bool(integer_digits)
            and not (len(integer_digits) > 1 and integer_digits.startswith("0"))
            and int(integer_digits) <= cls.max_value
        )

    @staticmethod
    def protect_unsupported_numbers(text: str) -> tuple[str, list[str]]:
        """Preserve unsupported numeric syntax through text cleanup.

        Args:
            text: Text that may contain Tajik numeric expressions.

        Returns:
            Text with unsupported numeric expressions shielded and originals.
        """
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=TajikDigitsToWordsNumberNormalizer._is_supported_expression,
            additional_pattern=regex.compile(
                rf"(?:{TajikDigitsToWordsNumberNormalizer._tjs_candidate_pattern.pattern}|"
                rf"{TajikDigitsToWordsNumberNormalizer._grouped_integer_pattern.pattern})",
                flags=regex.IGNORECASE,
            ),
        )

    def _replace_tjs_amounts(self, text: str) -> str:
        """Expand only amounts explicitly marked with the Tajik currency code."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_tjs_amount(match.group(0)):
                return match.group(0)
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, comma, fraction = amount.partition(",")
            integer_digits = "".join(
                str(unicodedata.decimal(char))
                for char in regex.sub(r"[ \u00a0\u202f]", "", integer)
            )
            major_value = int(integer_digits)
            words = []
            if major_value:
                words.extend((self._spell(major_value), "сомонӣ"))
            minor_value = int(fraction.ljust(2, "0")) if comma else 0
            if minor_value:
                if major_value:
                    words[-1] = "сомонию"
                words.extend((self._spell(minor_value), "дирам"))
            if not words:
                words.extend((self._spell(0), "сомонӣ"))
            sign = match.group("sign") or match.group("prefix_sign") or ""
            if sign in {"-", "−"}:
                words.insert(0, "минус")
            elif sign == "+":
                words.insert(0, "плюс")
            return " ".join(words)

        return self._tjs_pattern.sub(replace, text)

    def _replace_decimal_percent_expressions(self, text: str) -> str:
        """Render comma decimals as Tajik whole-plus-fraction phrases."""

        def replace(match: regex.Match[str]) -> str:
            original = match.group(0)
            integer_text = match.group("integer")
            fraction = match.group("fraction")
            sign = match.group("sign")
            percent = match.group("percent")
            try:
                integer = int(
                    "".join(str(unicodedata.decimal(char)) for char in integer_text)
                )
                fraction_digits = (
                    "".join(str(unicodedata.decimal(char)) for char in fraction)
                    if fraction is not None
                    else None
                )
            except (TypeError, ValueError):
                return original
            if integer > self.max_value or (
                fraction_digits is not None and len(fraction_digits) > 4
            ):
                return original

            # Tajik school examples read the zero integer part as ``нол`` in
            # decimals (as opposed to the standalone cardinal ``сифр``).
            words = (
                "нол"
                if fraction_digits is not None and integer == 0
                else self._spell(integer)
            )
            if fraction_digits is not None:
                denominator = self._decimal_denominators.get(len(fraction_digits))
                if denominator is None:
                    return original
                numerator = self._spell(int(fraction_digits))
                words = f"{words} бутуну аз {denominator} {numerator}"
            if percent is not None:
                words += " фоиз"
            if sign:
                words = "минус " + words
            return words

        return self._decimal_pattern.sub(replace, text)

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int("".join(str(unicodedata.decimal(char)) for char in match.group()))
        return self._spell(value) if value <= self.max_value else match.group()

    def _normalize_spelled_numbers(self, text: str) -> str:
        matches = list(self._word_re.finditer(text))
        replacements = []
        index = 0
        while index < len(matches):
            best = None
            for end in range(index + 1, min(index + 16, len(matches) + 1)):
                if end > index + 1 and not re.fullmatch(
                    r"[\s-]+", text[matches[end - 2].end() : matches[end - 1].start()]
                ):
                    break
                words = [match.group().lower() for match in matches[index:end]]
                value = self._parse_words(words)
                if value is not None and (
                    len(words) > 1 or any(w in self._scale_values for w in words)
                ):
                    best = (end, value)
            if best is None:
                index += 1
                continue
            end, value = best
            replacements.append(
                (matches[index].start(), matches[end - 1].end(), self._spell(value))
            )
            index = end
        for start, end, replacement in reversed(replacements):
            text = text[:start] + replacement + text[end:]
        return text

    def _parse_words(self, words: list[str]) -> int | None:
        total = 0
        group = 0
        previous_scale = self.max_value + 1
        previous_component = self.max_value + 1
        previous_connector = False
        for word in words:
            normalized = word
            has_connector = False
            for ending in ("у", "ю"):
                if normalized.endswith(ending) and (
                    normalized[:-1] in self._word_values
                    or normalized[:-1] in self._scale_values
                ):
                    normalized = normalized[:-1]
                    has_connector = True
                    break
            if normalized in self._scale_values:
                scale = self._scale_values[normalized]
                if scale >= previous_scale:
                    return None
                total += (group or 1) * scale
                group = 0
                previous_scale = scale
                previous_component = self.max_value + 1
                previous_connector = has_connector
            elif normalized in self._word_values:
                component = self._word_values[normalized]
                if group and (
                    not previous_connector or component >= previous_component
                ):
                    return None
                if total and not group and not previous_connector:
                    return None
                group += component
                previous_component = component
                previous_connector = has_connector
            else:
                return None
        if previous_connector:
            return None
        value = total + group
        return value if value <= self.max_value else None

    @staticmethod
    def _join(left: str, right: str) -> str:
        if left == "сӣ":
            return "сию " + right
        return left + "у " + right

    def _under_thousand(self, value: int) -> str:
        if value == 0:
            return ""
        hundreds, remainder = divmod(value, 100)
        parts = [self._hundreds[hundreds]] if hundreds else []
        if remainder >= 20:
            tens, units = divmod(remainder, 10)
            part = self._tens[tens]
            if units:
                part = self._join(part, self._ones[units])
            parts.append(part)
        elif remainder >= 10:
            parts.append(self._teens[remainder - 10])
        elif remainder:
            parts.append(self._ones[remainder])
        if len(parts) == 2:
            parts[0] = self._join(parts[0], parts[1])
            return parts[0]
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        parts = []
        for scale, name in self._scales:
            group, value = divmod(value, scale)
            if group:
                prefix = self._under_thousand(group)
                omit_one = group == 1 and scale == 1_000 and value == 0
                parts.append((prefix + " " if not omit_one else "") + name)
        if value:
            parts.append(self._under_thousand(value))
        if not parts:
            return ""
        result = parts[0]
        for part in parts[1:]:
            result = self._join(result, part)
        return result


class TajikWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert standard Tajik cardinal phrases to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
    """

    digits_to_words_normalizer_class = TajikDigitsToWordsNumberNormalizer
    max_value = TajikDigitsToWordsNumberNormalizer.max_value
    _WORD_PATTERN = regex.compile(r"[\p{L}\p{M}]+(?:-[уУюЮ])?")

    _small_values = {
        "сифр": 0,
        "як": 1,
        "ду": 2,
        "се": 3,
        "чор": 4,
        "панҷ": 5,
        "шаш": 6,
        "ҳафт": 7,
        "ҳашт": 8,
        "нӯҳ": 9,
        "даҳ": 10,
        "ёздаҳ": 11,
        "дувоздаҳ": 12,
        "сездаҳ": 13,
        "чордаҳ": 14,
        "понздаҳ": 15,
        "шонздаҳ": 16,
        "ҳабдаҳ": 17,
        "ҳашдаҳ": 18,
        # Perry §2.49a notes this as an earlier written form; Wiktionary
        # independently lists it as a Tajik cardinal for eighteen.
        "ҳаждаҳ": 18,
        "нуздаҳ": 19,
        "бист": 20,
        "сӣ": 30,
        "чил": 40,
        "панҷоҳ": 50,
        "шаст": 60,
        "ҳафтод": 70,
        "ҳаштод": 80,
        "навад": 90,
        "сад": 100,
        "дусад": 200,
        "сесад": 300,
        "чорсад": 400,
        "панҷсад": 500,
        "шашсад": 600,
        "ҳафтсад": 700,
        "ҳаштсад": 800,
        "нӯҳсад": 900,
        # Alternatives explicitly identified in Perry, §§2.49a–b.
        "ноль": 0,
        "нол": 0,
        "чахор": 4,
        "чаҳор": 4,
        "шиш": 6,
        "сенздаҳ": 13,
        "ҳафдаҳ": 17,
        "чихил": 40,
        "яксад": 100,
    }
    _scale_values = {"ҳазор": 1_000, "миллион": 1_000_000, "миллиард": 1_000_000_000}
    _number_words = set(_small_values) | set(_scale_values)
    _ambiguous_single_words = {"як"}
    _unsupported_context = {
        "ним",
        "соат",
        "соати",
        "дақиқа",
        "минут",
        "сония",
        "сомонӣ",
        "дирам",
        "фоиз",
        "манфӣ",
        "минус",
        "январ",
        "феврал",
        "март",
        "апрел",
        "май",
        "июн",
        "июл",
        "август",
        "сентябр",
        "октябр",
        "ноябр",
        "декабр",
    }

    @classmethod
    def _parts(cls, words: list[str]) -> list[tuple[str, bool]]:
        """Strip a written Tajik connective from known numeral tokens."""
        parts = []
        for word in words:
            if word in {"сию", "сиву"}:
                parts.append(("сӣ", True))
                continue
            suffix = next(
                (
                    candidate
                    for candidate in ("-у", "-ю", "у", "ю")
                    if word.endswith(candidate)
                    and word[: -len(candidate)] in cls._number_words
                ),
                None,
            )
            if suffix is not None:
                parts.append((word[: -len(suffix)], True))
            else:
                parts.append((word, False))
        return parts

    @classmethod
    def _parse_under_hundred(cls, parts: list[tuple[str, bool]]) -> int | None:
        if len(parts) == 1:
            word, connected = parts[0]
            if connected:
                return None
            value = cls._small_values.get(word)
            return value if value is not None and value < 100 else None
        if (
            len(parts) == 2
            and parts[0][1]
            and not parts[1][1]
            and parts[0][0] in cls._small_values
            and 20 <= cls._small_values[parts[0][0]] < 100
            and 0 < cls._small_values.get(parts[1][0], 100) < 10
        ):
            return cls._small_values[parts[0][0]] + cls._small_values[parts[1][0]]
        return None

    @classmethod
    def _parse_under_thousand(cls, parts: list[tuple[str, bool]]) -> int | None:
        if not parts:
            return None
        if len(parts) >= 2 and parts[0] == ("як", False) and parts[1][0] == "сад":
            parts = [("сад", parts[1][1]), *parts[2:]]
        first, connected = parts[0]
        first_value = cls._small_values.get(first)
        if first_value is None or first_value < 100:
            return cls._parse_under_hundred(parts)
        if len(parts) == 1:
            return None if connected else first_value
        if not connected:
            return None
        remainder = cls._parse_under_hundred(parts[1:])
        return (
            first_value + remainder if remainder is not None and remainder > 0 else None
        )

    @classmethod
    def _parse_sequence(cls, words: list[str]) -> int | None:
        parts = cls._parts(words)
        scale_positions = [
            index for index, (word, _) in enumerate(parts) if word in cls._scale_values
        ]
        if not scale_positions:
            return cls._parse_under_thousand(parts)

        total = 0
        previous_scale = cls.max_value + 1
        segment_start = 0
        previous_scale_connected = True
        for scale_index, position in enumerate(scale_positions):
            if scale_index and not previous_scale_connected:
                return None
            coefficient_parts = parts[segment_start:position]
            coefficient = (
                cls._parse_under_thousand(coefficient_parts) if coefficient_parts else 1
            )
            scale_word = parts[position][0]
            scale = cls._scale_values[scale_word]
            if (
                coefficient is None
                or coefficient <= 0
                or scale >= previous_scale
                or coefficient >= 1_000
            ):
                return None
            total += coefficient * scale
            previous_scale = scale
            previous_scale_connected = parts[position][1]
            segment_start = position + 1

        remainder_parts = parts[segment_start:]
        if remainder_parts:
            if not previous_scale_connected:
                return None
            remainder = cls._parse_under_thousand(remainder_parts)
            if remainder is None or remainder >= previous_scale:
                return None
            total += remainder
        elif not previous_scale_connected:
            pass
        else:
            return None
        return total if total <= cls.max_value else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        best = None
        for end in range(start + 1, min(start + 33, len(words) + 1)):
            phrase = words[start:end]
            if len(phrase) == 1 and phrase[0] in cls._ambiguous_single_words:
                continue
            value = cls._parse_sequence(phrase)
            if value is not None:
                best = (value, end)
        return best

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        if word in {"сию", "сиву"}:
            return True
        if word in cls._number_words:
            return True
        return any(
            word.endswith(suffix) and word[: -len(suffix)] in cls._number_words
            for suffix in ("у", "ю", "-у", "-ю")
        )

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return cls._is_number_word(word) and word not in {"у", "ю"}

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        sentence_start = cls._sentence_start_offset(text, matches[start].start())
        previous_words = [
            cls._normalize_word(match.group())
            for match in matches[:start]
            if match.start() >= sentence_start
        ]
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        time_markers = {"соат", "соати", "дақиқа", "минут", "сония"}
        time_index = next(
            (
                index
                for index in range(len(previous_words) - 1, -1, -1)
                if previous_words[index] in time_markers
            ),
            None,
        )
        time_tail = previous_words[time_index + 1 :] if time_index is not None else []
        part_of_time_phrase = time_index is not None and all(
            word in cls._number_words or word == "ва" for word in time_tail
        )
        return (
            previous not in cls._unsupported_context
            and following not in cls._unsupported_context
            and not part_of_time_phrase
        )
