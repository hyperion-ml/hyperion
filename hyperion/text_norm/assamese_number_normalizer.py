"""Assamese cardinal and selected numeric-expression normalization.

Scientific notation uses a sourced technical scoring construction composed
from Assamese math vocabulary: ``[mantissa] পূৰণ দহৰ ঘাতাংক [exponent]``.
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

_ASSAMESE_SMALL = (
    "শূন্য",
    "এক",
    "দুই",
    "তিনি",
    "চাৰি",
    "পাঁচ",
    "ছয়",
    "সাত",
    "আঠ",
    "ন",
    "দহ",
    "এঘাৰ",
    "বাৰ",
    "তেৰ",
    "চৈধ্য",
    "পোন্ধৰ",
    "ষোল্ল",
    "সোতৰ",
    "ওঁঠৰ",
    "ঊনৈছ",
    "বিছ",
    "একৈছ",
    "বাইছ",
    "তেইছ",
    "চৌব্বিছ",
    "পঁচিছ",
    "ছাব্বিছ",
    "সাতাইছ",
    "আঁঠাইছ",
    "উনত্ৰিছ",
    "ত্ৰিছ",
    "একত্ৰিছ",
    "বত্ৰিছ",
    "তেত্ৰিছ",
    "চৌত্ৰিছ",
    "পয়ত্ৰিছ",
    "ছয়ত্ৰিছ",
    "সাতত্ৰিছ",
    "আঠত্ৰিছ",
    "ঊনচল্লিছ",
    "চল্লিছ",
    "একচল্লিছ",
    "বিয়ালিছ",
    "তিয়াল্লিছ",
    "চৌচল্লিছ",
    "পঞ্চল্লিছ",
    "ছয়চল্লিছ",
    "সাতচল্লিছ",
    "আঠচল্লিছ",
    "ঊনপঞ্চাছ",
    "পঞ্চাছ",
    "একাৱন্ন",
    "বাৱন্ন",
    "তেৱন্ন",
    "চৌৱন্ন",
    "পঁচপন্ন",
    "ছাপন্ন",
    "সাতাৱন্ন",
    "আঠাৱন্ন",
    "উন্নষাঠী",
    "ষাঠি",
    "এষষ্ঠি",
    "বাষষ্ঠি",
    "তেষষ্ঠি",
    "চৌষষ্ঠি",
    "পঁষষ্ঠি",
    "ছয়ষষ্ঠি",
    "সাতষষ্ঠি",
    "আঠষষ্ঠি",
    "ঊনসত্তৰ",
    "সত্তৰ",
    "এসত্তৰ",
    "বাসত্তৰ",
    "তেসত্তৰ",
    "চৌসত্তৰ",
    "পঁসত্তৰ",
    "ছয়সত্তৰ",
    "সাতসত্তৰ",
    "আঠসত্তৰ",
    "ঊনাশী",
    "আশী",
    "একাশী",
    "বিয়াশী",
    "তিৰাশী",
    "চৌৰাশী",
    "পঁচাশী",
    "ছিয়াশী",
    "সাতাশী",
    "আঠাশী",
    "ঊননবৈ",
    "নব্বৈ",
    "একান্নব্বৈ",
    "বিয়ান্নব্বৈ",
    "তিৰান্নব্বৈ",
    "চৌৰান্নব্বৈ",
    "পঁচানব্বৈ",
    "ছয়ান্নব্বৈ",
    "সাতান্নব্বৈ",
    "আঠান্নব্বৈ",
    "নিৰান্নব্বৈ",
)
_ASSAMESE_HUNDREDS = (
    "",
    "এশ",
    "দুশ",
    "তিনিশ",
    "চাৰিশ",
    "পাঁচশ",
    "ছয়শ",
    "সাতশ",
    "আঠশ",
    "নশ",
)
_ASSAMESE_SCALES = ((10_000_000, "কোটি"), (100_000, "লাখ"), (1_000, "হাজাৰ"))
_SMALL_VALUES = {
    unicodedata.normalize("NFC", word): value
    for value, word in enumerate(_ASSAMESE_SMALL)
}
_SMALL_VALUES["শূণ্য"] = 0
_SMALL_VALUES["তেইশ"] = 23
_SMALL_VALUES["সাতচল্লিশ"] = 47
_HUNDRED_VALUES = {
    unicodedata.normalize("NFC", word): value * 100
    for value, word in enumerate(_ASSAMESE_HUNDREDS)
    if value
}
_SCALE_VALUES = {word: value for value, word in _ASSAMESE_SCALES}
_LEGACY_SCALE_ALIASES = {"অযুত": 10_000, "নিযুত": 1_000_000}
_ASSAMESE_GREGORIAN_MONTHS = frozenset(
    {
        "জানুৱাৰী",
        "জানু",
        "ফেব্ৰুৱাৰী",
        "ফেব্ৰু",
        "মাৰ্চ",
        "এপ্ৰিল",
        "মে",
        "জুন",
        "জুলাই",
        "আগষ্ট",
        "ছেপ্টেম্বৰ",
        "অক্টোবৰ",
        "নৱেম্বৰ",
        "ডিচেম্বৰ",
    }
)
_ASSAMESE_TRADITIONAL_MONTHS = frozenset(
    {
        "বহাগ",
        "জেঠ",
        "আহাৰ",
        "শাওণ",
        "ভাদ",
        "আহিন",
        "কাতি",
        "আঘোণ",
        "পুহ",
        "মাঘ",
        "ফাগুন",
    }
)
_ASSAMESE_DATE_MARKERS = frozenset(
    {
        "তাৰিখ",
        "তাৰিখে",
        "তাৰিখত",
        "দিনাংক",
        "দিনাংকে",
    }
)
_ASSAMESE_YEAR_MARKERS = frozenset({"চন", "চনত", "চনৰ"})
_ASSAMESE_ATTACHED_CLASSIFIERS = ("জন", "খন", "টা", "টি")
_ASSAMESE_CLASSIFIER_PATTERN = "|".join(
    regex.escape(classifier) for classifier in _ASSAMESE_ATTACHED_CLASSIFIERS
)
_ASSAMESE_REVERSE_NUMBER_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
    rf"(?=(?:{_ASSAMESE_CLASSIFIER_PATTERN})|"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d)))"
)
_UNSUPPORTED_CONTEXTS = {
    "দশমিক",
    "শতাংশ",
    "টকা",
    "পইচা",
    # Omniglot lists exact ``এক অযুত``/``এক নিযুত`` forms only. Keep these
    # tokens visible to the parser so unsupported multipliers are preserved.
    *_LEGACY_SCALE_ALIASES,
    *_ASSAMESE_GREGORIAN_MONTHS,
    *_ASSAMESE_TRADITIONAL_MONTHS,
    *_ASSAMESE_DATE_MARKERS,
    *_ASSAMESE_YEAR_MARKERS,
}


class AssameseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Assamese cardinal integers in Assamese script.

    Attributes:
        max_value: Largest supported value (99,999 crore).
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _small = _ASSAMESE_SMALL
    _hundreds = _ASSAMESE_HUNDREDS
    _scales = _ASSAMESE_SCALES
    _digits = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])[+\-−]?\p{Nd}+"
        r"(?:[.,]\p{Nd}+)?(?:\s*[%％])?"
        r"(?:\s*\+\s*[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?|"
        r"\s+[\-−]\s+\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?|"
        r"[\-−](?=\p{Nd})\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?|"
        r"\s*[*/×÷]\s*[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?(?:\s*[%％])?)+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _AMBIGUOUS_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])\p{Sc}\s*[+\-−]?\s*\p{Nd}+"
        r"(?:[.,]\p{Nd}+)*(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _currency_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}\p{Sc}.,])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>₹|৳|INR|BDT)\s*(?P<prefix_amount>\d[\d,]*(?:\.\d{1,2})?)|"
        r"(?P<suffix_amount>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<suffix>₹|৳|INR|BDT))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Expand supported cardinals and selected numeric expressions.

        Args:
            text: Text containing ASCII or Assamese digit tokens.

        Returns:
            Text with supported integers, decimals, percentages, and INR
            amounts written in Assamese.
        """
        text = self._replace_coded_currency_amounts(text)
        additional_pattern = regex.compile(
            rf"(?:{self._ARITHMETIC_PATTERN.pattern}|"
            rf"{self._AMBIGUOUS_CURRENCY_PATTERN.pattern})",
            flags=self._ARITHMETIC_PATTERN.flags
            | self._AMBIGUOUS_CURRENCY_PATTERN.flags,
        )
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="দশমিক",
            negative_word="ঋণাত্মক",
            positive_word="ধনাত্মক",
            percent_words=" শতাংশ",
            grouping_separators=(",",),
            fractional_reading="digits",
        )
        text = _ASSAMESE_REVERSE_NUMBER_PATTERN.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        if cls._is_supported_scientific_percentage(token):
            return True
        if cls._scientific_components(token) is not None:
            return True
        match = cls._currency_pattern.fullmatch(token)
        if match is not None:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, _, fraction = amount.partition(".")
            if not cls._valid_inr_integer(integer):
                return False
            digits = "".join(
                str(unicodedata.decimal(char)) for char in integer if char != ","
            )
            return bool(digits) and int(digits) <= cls.max_value and len(fraction) <= 2
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            allow_positive_sign=True,
        )

    @classmethod
    def _is_supported_scientific_percentage(cls, token: str) -> bool:
        """Check scientific percentages against Assamese notation limits."""
        match = cls._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        return (
            match is not None
            and cls._scientific_components(match.group("number")) is not None
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Assamese ``শতাংশ`` to validated scientific readings."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_scientific_percentage,
            self._render_scientific_token,
            " শতাংশ",
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Assamese scientific notation without evaluating its power."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render a scientific expression using sourced Assamese math terms."""
        return self._render_scientific_token(match.group())

    def _render_scientific_token(self, token: str) -> str:
        """Render an Assamese scientific literal without evaluating it."""
        parts = self._scientific_components(token)
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("." + fraction if fraction else "")
        mantissa_words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="দশমিক",
            negative_word="",
            positive_word="",
            percent_words="",
            grouping_separators=(",",),
            fractional_reading="digits",
        )
        if sign in {"-", "−"}:
            mantissa_words = "ঋণাত্মক " + mantissa_words
        elif sign == "+":
            mantissa_words = "ধনাত্মক " + mantissa_words
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "ঋণাত্মক " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "ধনাত্মক " + exponent_words
        return f"{mantissa_words} পূৰণ দহৰ ঘাতাংক {exponent_words}"

    def _replace_coded_currency_amounts(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            currency = match.group("prefix") or match.group("suffix")
            integer, dot, fraction = amount.partition(".")
            if not self._valid_inr_integer(integer):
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
            words = self._spell(value)
            currency_name = (
                "ভাৰতীয় ৰুপী" if currency.upper() in {"INR", "₹"} else "বাংলাদেশী টকা"
            )
            words += f" {currency_name}"
            if dot and int(fraction):
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
                paisa = int(fraction_digits.ljust(2, "0"))
                words += " " + self._spell(paisa) + " পইচা"
            if match.group("sign") in {"-", "−"}:
                words = "ঋণাত্মক " + words
            elif match.group("sign") == "+":
                words = "ধনাত্মক " + words
            return words

        return self._currency_pattern.sub(replace, text)

    @staticmethod
    def _valid_inr_integer(integer: str) -> bool:
        groups = integer.split(",")
        if any(not group.isdigit() for group in groups):
            return False
        if len(groups) == 1:
            return len(groups[0]) == 1 or not groups[0].startswith(("0", "০"))
        western = 1 <= len(groups[0]) <= 3 and all(
            len(group) == 3 for group in groups[1:]
        )
        indian = (
            1 <= len(groups[0]) <= 2
            and all(len(group) == 2 for group in groups[1:-1])
            and len(groups[-1]) == 3
        )
        return (western or indian) and not groups[0].startswith(("0", "০"))

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group().translate(self._digits))
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        return self._small[value]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        words = []
        if hundreds:
            words.append(self._hundreds[hundreds])
        if remainder:
            words.append(self._under_hundred(remainder))
        return " ".join(words)

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        words = []
        for scale, name in self._scales:
            count, value = divmod(value, scale)
            if count:
                if scale == 1_000 and count == 1:
                    words.append("এহাজাৰ")
                else:
                    words.extend((self._spell(count), name))
        if value:
            words.append(self._under_thousand(value))
        return " ".join(words)


class AssameseWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Assamese cardinal expressions using the Assamese lexical tables.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest accepted cardinal integer (99 crore).
    """

    digits_to_words_normalizer_class = AssameseDigitsToWordsNumberNormalizer
    max_value = 999_999_999
    _attached_number_classifiers = ("জন",)
    _unsupported_number_prefix_words = frozenset({"চন"})
    _unsupported_number_context_words = (
        _ASSAMESE_GREGORIAN_MONTHS
        | _ASSAMESE_TRADITIONAL_MONTHS
        | _ASSAMESE_DATE_MARKERS
        | _ASSAMESE_YEAR_MARKERS
    )
    _ordinal_words = frozenset(
        unicodedata.normalize("NFC", word)
        for word in {
            "প্ৰথম",
            "দ্বিতীয়",
            "তৃতীয়",
            "চতুৰ্থ",
            "পঞ্চম",
            "ষষ্ঠ",
            "সপ্তম",
            "অষ্টম",
            "নৱম",
            "দশম",
            "একাদশ",
            "দ্বাদশ",
            "ত্ৰয়োদশ",
        }
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in _SMALL_VALUES
            or word in _HUNDRED_VALUES
            or word in _SCALE_VALUES
            or word in _LEGACY_SCALE_ALIASES
            or word in _UNSUPPORTED_CONTEXTS
            or word == "এহাজাৰ"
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
        if end < len(words) and words[end] in cls._ordinal_words:
            # Preserve unsupported ordinal phrases as a whole instead of
            # converting a preceding cardinal such as ``এশ`` by itself.
            return False
        if end == start + 1 and words[start] == "এক":

            def word_at(index: int) -> str:
                if index < 0 or index >= len(matches):
                    return ""
                return cls._normalize_word(matches[index].group())

            def gap_at(left: int, right: int) -> str:
                gap = text[matches[left].end() : matches[right].start()]
                return "" if cls._contains_sentence_boundary(gap) else gap

            next_word = word_at(start + 1)
            if next_word and cls._is_number_word(next_word):
                if "," in gap_at(start, start + 1):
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
                and "," in gap_at(start - 1, start)
                and is_final_list_item
            ):
                return True
            return False
        # The traditional month চ’ত contains an apostrophe, so the shared
        # word tokenizer splits it into two tokens. Recognize that exact
        # adjacent month context without making apostrophes generally joinable.
        for index in (start - 2, start - 1, end, end + 1):
            if not 0 <= index < len(matches) - 1:
                continue
            gap = text[matches[index].end() : matches[index + 1].start()]
            if gap in {"'", "’", "ʼ"}:
                joined = "".join(
                    char
                    for char in gap.join(
                        (matches[index].group(), matches[index + 1].group())
                    )
                    if unicodedata.category(char).startswith("L")
                )
                if joined == "চত":
                    return False
        return True

    @classmethod
    def _parse_component(cls, words: list[str], start: int) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        if word in _SMALL_VALUES:
            return _SMALL_VALUES[word], start + 1
        value = _HUNDRED_VALUES.get(word)
        if value is None:
            return None
        end = start + 1
        if end < len(words) and words[end] in _SMALL_VALUES:
            remainder = _SMALL_VALUES[words[end]]
            if 0 < remainder < 100:
                value += remainder
                end += 1
            elif remainder == 0:
                return None
        return value, end

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if (
            start + 1 < len(words)
            and words[start] == "এক"
            and words[start + 1] in _LEGACY_SCALE_ALIASES
        ):
            return _LEGACY_SCALE_ALIASES[words[start + 1]], start + 2

        # এক can also be an indefinite determiner, so bare uses are preserved.
        # Bare ন can function as a negative prefix; its nine reading is clear
        # before a scale, or within an unambiguous compound such as নশ.
        if words[start] == "ন" and (
            start + 1 >= len(words) or words[start + 1] not in _SCALE_VALUES
        ):
            return None

        total = 0
        previous_scale = float("inf")
        position = start
        if words[position] == "এহাজাৰ":
            total = 1_000
            previous_scale = 1_000
            position += 1
            if position == len(words):
                return total, position

        while position < len(words):
            component = cls._parse_component(words, position)
            if component is None:
                if position == start or words[position] in _UNSUPPORTED_CONTEXTS:
                    return None
                return (total, position) if total else None
            value, after_component = component
            next_word = words[after_component] if after_component < len(words) else None
            if next_word in _SCALE_VALUES:
                scale = _SCALE_VALUES[next_word]
                if scale >= previous_scale or value == 0:
                    return None
                total += value * scale
                previous_scale = scale
                position = after_component + 1
                continue
            if value >= previous_scale:
                return None
            if (
                after_component < len(words)
                and words[after_component] in _UNSUPPORTED_CONTEXTS
            ):
                return None
            if total and value == 0:
                return None
            total += value
            return total, after_component
        return (total, position) if position > start else None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Reject partial conversion before a sourced attached classifier."""
        if not super()._is_valid_number_span(text, matches, start, end):
            return False
        if end >= len(matches):
            return True

        following = cls._normalize_word(matches[end].group())
        for classifier in cls._attached_number_classifiers:
            if not following.endswith(classifier):
                continue
            stem = following[: -len(classifier)]
            if stem in _SMALL_VALUES or stem in _HUNDRED_VALUES:
                return False
        return True
