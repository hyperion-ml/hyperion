"""Bengali cardinal integer, decimal, negative, and percent normalization.

Canonical spellings follow the Bangladesh Bengali forms listed by Omniglot
and the AI4Bharat Indic number-to-words implementation. The converter uses
the South Asian thousand/lakh/crore grouping system. Scientific notation is
read using ``গুণ দশের ... ঘাত``; Bengali mathematics sources describe scientific
form as a coefficient multiplied by a power of ten and document positive and
negative exponents.
https://www.ebookbou.edu.bd/Books/Text/OS/SSC/Physics/Unit-02.pdf
https://www.scerttripura.org/pdf/class8/VIIIMathBengaliVersionworkbook.pdf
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


def _normalize_bengali_currency_locale(currency_locale: str | None) -> str | None:
    """Validate an optional Bengali country locale.

    Args:
        currency_locale: Optional Bengali locale identifying India or Bangladesh.

    Returns:
        The normalized territory (``in`` or ``bd``), or ``None``.
    """
    if currency_locale is None:
        return None
    locale = currency_locale.strip().lower().replace("_", "-")
    if locale not in {"ben-bd", "bn-bd", "ben-in", "bn-in"}:
        raise ValueError(
            "Bengali currency_locale must identify Bangladesh or India "
            "(ben-BD/bn-BD or ben-IN/bn-IN)"
        )
    return "bd" if locale.endswith("-bd") else "in"


_BENGALI_SMALL = (
    "শূন্য",
    "এক",
    "দুই",
    "তিন",
    "চার",
    "পাঁচ",
    "ছয়",
    "সাত",
    "আট",
    "নয়",
    "দশ",
    "এগারো",
    "বারো",
    "তেরো",
    "চৌদ্দ",
    "পনেরো",
    "ষোল",
    "সতেরো",
    "আঠারো",
    "ঊনিশ",
    "বিশ",
    "একুশ",
    "বাইশ",
    "তেইশ",
    "চব্বিশ",
    "পঁচিশ",
    "ছাব্বিশ",
    "সাতাশ",
    "আঠাশ",
    "ঊনত্রিশ",
    "ত্রিশ",
    "একত্রিশ",
    "বত্রিশ",
    "তেত্রিশ",
    "চৌত্রিশ",
    "পঁয়ত্রিশ",
    "ছত্রিশ",
    "সাইত্রিশ",
    "আটত্রিশ",
    "ঊনচল্লিশ",
    "চল্লিশ",
    "একচল্লিশ",
    "বিয়াল্লিশ",
    "তেতাল্লিশ",
    "চুয়াল্লিশ",
    "পঁয়তাল্লিশ",
    "ছেচল্লিশ",
    "সাতচল্লিশ",
    "আটচল্লিশ",
    "ঊনপঞ্চাশ",
    "পঞ্চাশ",
    "একান্ন",
    "বাহান্ন",
    "তিপ্পান্ন",
    "চুয়ান্ন",
    "পঞ্চান্ন",
    "ছাপ্পান্ন",
    "সাতান্ন",
    "আটান্ন",
    "ঊনষাট",
    "ষাট",
    "একষট্টি",
    "বাষট্টি",
    "তেষট্টি",
    "চৌষট্টি",
    "পঁয়ষট্টি",
    "ছেষট্টি",
    "সাতষট্টি",
    "আটষট্টি",
    "ঊনসত্তর",
    "সত্তর",
    "একাত্তর",
    "বাহাত্তর",
    "তিয়াত্তর",
    "চুয়াত্তর",
    "পঁচাত্তর",
    "ছিয়াত্তর",
    "সাতাত্তর",
    "আটাত্তর",
    "ঊনআশি",
    "আশি",
    "একাশি",
    "বিরাশি",
    "তিরাশি",
    "চুরাশি",
    "পঁচাশি",
    "ছিয়াশি",
    "সাতাশি",
    "আটাশি",
    "ঊননব্বই",
    "নব্বই",
    "একানব্বই",
    "বিরানব্বই",
    "তিরানব্বই",
    "চুরানব্বই",
    "পঁচানব্বই",
    "ছিয়ানব্বই",
    "সাতানব্বই",
    "আটানব্বই",
    "নিরানব্বই",
)
_SMALL_VALUES = {
    unicodedata.normalize("NFC", word): value
    for value, word in enumerate(_BENGALI_SMALL)
}
_SMALL_VALUES.update(
    {
        unicodedata.normalize("NFC", word): value
        for word, value in {
            "শুন্য": 0,
            # The short form ``দু`` is attested with classifiers, but is not
            # accepted as a bare cardinal (see _parse_component).
            "দু": 2,
            "কুড়ি": 20,
            "ছয়": 6,
            "নয়": 9,
            "পঁয়ত্রিশ": 35,
            "চুয়াল্লিশ": 44,
            "পঁয়তাল্লিশ": 45,
            "পঁয়ষট্টি": 65,
        }.items()
    }
)
_SCALES = {"হাজার": 1_000, "লাখ": 100_000, "লক্ষ": 100_000, "কোটি": 10_000_000}
_CLASSIFIERS = {"টা", "টি", "জন", "খানা"}
_ATTACHED_CLASSIFIER_PATTERN = "|".join(
    regex.escape(classifier)
    for classifier in sorted(_CLASSIFIERS, key=len, reverse=True)
)
_BENGALI_REVERSE_NUMBER_PATTERN = regex.compile(
    r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
    rf"(?=(?:{_ATTACHED_CLASSIFIER_PATTERN})|"
    r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d)))"
)
_UNSUPPORTED_CONTEXTS = {"দশমিক", "শতাংশ", "শতকরা", "টাকা", "পয়সা", "পয়সা"}
_MONTHS = {
    "বৈশাখ",
    "জ্যৈষ্ঠ",
    "আষাঢ়",
    "আষাঢ়",
    "শ্রাবণ",
    "ভাদ্র",
    "আশ্বিন",
    "কার্তিক",
    "অগ্রহায়ণ",
    "অগ্রহায়ণ",
    "পৌষ",
    "মাঘ",
    "ফাল্গুন",
    "চৈত্র",
    "জানুয়ারি",
    "জানুয়ারি",
    "ফেব্রুয়ারি",
    "ফেব্রুয়ারি",
    "মার্চ",
    "এপ্রিল",
    "মে",
    "জুন",
    "জুলাই",
    "আগস্ট",
    "অগাস্ট",
    "সেপ্টেম্বর",
    "অক্টোবর",
    "নভেম্বর",
    "ডিসেম্বর",
}
_DATE_MARKERS = {"সাল", "সালে", "সালের", "সন", "তারিখ", "তারিখে"}
_TIME_FRACTION_WORDS = {"সাড়ে", "সাড়ে", "পৌনে", "সোয়া", "সোয়া"}
# Ordinal forms attested in the cited Bengali grammar and FSI lesson. They are
# outside this cardinal parser's scope; keep a preceding cardinal span intact
# rather than turning only its prefix into digits.
_ORDINAL_WORDS = frozenset(
    {
        "প্রথম",
        "দ্বিতীয়",
        "দ্বিতীয়",
        "তৃতীয়",
        "তৃতীয়",
        "চতুর্থ",
        "পঞ্চম",
        "ষষ্ঠ",
        "সপ্তম",
        "অষ্টম",
        "নবম",
        "দশম",
        "একাদশ",
        "দ্বাদশ",
        "ত্রয়োদশ",
        "ত্রয়োদশ",
        "চতুর্দশ",
        "পঞ্চদশ",
        "ষোড়শ",
        "ষোড়শ",
        "সপ্তদশ",
        "অষ্টাদশ",
        "ঊনবিংশ",
        "বিংশ",
        "একবিংশ",
    }
)
_NUMBER_ATOMS = [*_SMALL_VALUES]
_NUMBER_ATOMS.extend(
    f"{_BENGALI_SMALL[multiplier]}{suffix}"
    for multiplier in range(1, 10)
    for suffix in ("শো", "শত")
)
_NUMBER_ATOMS.append("শত")
_NUMBER_ATOM_PATTERN = (
    "(?:"
    + "|".join(
        regex.escape(word) for word in sorted(_NUMBER_ATOMS, key=len, reverse=True)
    )
    + ")"
)


class BengaliDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Bengali numeric and explicitly identified currency expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
        currency_locale: Optional Bengali country locale retained as context.
    """

    max_value = 999_999_999_999
    _SCIENTIFIC_PERCENT_PATTERN = BaseNumberNormalizer._SCIENTIFIC_PERCENT_PATTERN
    _small = _BENGALI_SMALL
    _scales = ((10_000_000, "কোটি"), (100_000, "লাখ"), (1_000, "হাজার"))
    _digits = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    _CURRENCY_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?"
    )
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>INR|BDT|USD|US\$|CAD|CA\$|AUD|A\$|GBP|EUR|€|₹|৳)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_CURRENCY_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CURRENCY_NUMBER_TEXT})\s*"
        rf"(?P<suffix>INR|BDT|USD|US\$|CAD|CA\$|AUD|A\$|GBP|EUR|€|₹|৳))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}]|[.,]\p{{Nd}})",
        flags=regex.IGNORECASE,
    )
    _UNSUPPORTED_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"(?P<sign>[+\-−]?)(?:(?:INR|BDT|USD|US\$|CAD|CA\$|AUD|A\$|GBP|EUR|€|₹|৳)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:INR|BDT|USD|US\$|CAD|CA\$|AUD|A\$|GBP|EUR|€|₹|৳))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"\s*(?:\+|×|x|X|÷|/|\s+[-−]\s+)\s*"
        r"[+\-−]?(?:\p{Nd}+(?:[.,]\p{Nd}+)?|[.,]\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    def __init__(self, currency_locale: str | None = None) -> None:
        """Create the Bengali renderer.

        Args:
            currency_locale: Optional ``ben-BD`` or ``ben-IN`` context. Explicit
                currency symbols and ISO codes determine the currency and are
                never reinterpreted based on this locale.
        """
        self.currency_locale = self._normalize_currency_locale(currency_locale)

    @staticmethod
    def _normalize_currency_locale(currency_locale: str | None) -> str | None:
        return _normalize_bengali_currency_locale(currency_locale)

    def _currency_for_marker(self, marker: str) -> str | None:
        marker = marker.upper()
        if marker == "INR":
            return "INR"
        if marker == "BDT":
            return "BDT"
        if marker in {"USD", "US$"}:
            return "USD"
        if marker in {"CAD", "CA$"}:
            return "CAD"
        if marker in {"AUD", "A$"}:
            return "AUD"
        if marker == "GBP":
            return "GBP"
        if marker in {"EUR", "€"}:
            return "EUR"
        if marker == "₹":
            return "INR"
        if marker == "৳":
            return "BDT"
        return None

    def __call__(self, text: str) -> str:
        """Expand supported cardinals, decimals, negatives, and percentages.

        Args:
            text: Text that may contain ASCII or Bengali digits.

        Returns:
            Text with supported integers spelled in Bengali.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=regex.compile(
                rf"(?:{self._UNSUPPORTED_CURRENCY_PATTERN.pattern}|"
                rf"{self._ARITHMETIC_CANDIDATE_PATTERN.pattern})",
                flags=self._UNSUPPORTED_CURRENCY_PATTERN.flags
                | self._ARITHMETIC_CANDIDATE_PATTERN.flags,
            ),
        )
        text = self._replace_scientific_percentages(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_currency_amounts(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="দশমিক",
            negative_word="ঋণাত্মক",
            positive_word="ধনাত্মক",
            percent_words=" শতাংশ",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = _BENGALI_REVERSE_NUMBER_PATTERN.sub(self._replace, text)
        return self.restore_protected_numbers(text, protected)

    def _is_supported_numeric_expression(self, token: str) -> bool:
        """Check the complete supported decimal, percent, or currency token."""
        scientific_percent = self._SCIENTIFIC_PERCENT_PATTERN.fullmatch(token)
        if scientific_percent is not None:
            return self._is_supported_numeric_expression(
                scientific_percent.group("number")
            )
        return (
            self._scientific_components(token) is not None
            or self._is_supported_decimal_percent(token)
            or self._is_supported_currency_amount(token)
        )

    def _replace_scientific_percentages(self, text: str) -> str:
        """Append Bengali ``শতাংশ`` to supported scientific readings."""
        return BaseNumberNormalizer._replace_scientific_percent_expressions(
            text,
            self._is_supported_numeric_expression,
            self._render_scientific_token,
            " শতাংশ",
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse supported scientific notation without evaluating its exponent."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def _replace_scientific(cls, match: regex.Match[str]) -> str:
        """Render a Bengali scientific-notation expression."""
        return cls._render_scientific_token(match.group())

    @classmethod
    def _render_scientific_token(cls, token: str) -> str:
        """Render a Bengali scientific literal without evaluating its power."""
        parts = cls._scientific_components(token)
        if parts is None:
            return token
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = integer + ("." + fraction if fraction else "")
        words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            cls()._spell,
            max_value=cls.max_value,
            decimal_separator=".",
            decimal_word="দশমিক",
            negative_word="",
            percent_words="",
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        exponent_words = cls()._spell(int(exponent))
        if sign in {"-", "−"}:
            words = "ঋণাত্মক " + words
        elif sign == "+":
            words = "ধনাত্মক " + words
        if exponent_sign in {"-", "−"}:
            exponent_words = "ঋণাত্মক " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "ধনাত্মক " + exponent_words
        return f"{words} গুণ দশের {exponent_words} ঘাত"

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse an explicitly marked currency amount exactly."""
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
            fraction_digits = "".join(
                str(unicodedata.decimal(digit)) for digit in fraction_text
            )
            if not integer_digits or (
                len(integer_digits) > 1 and integer_digits.startswith("0")
            ):
                return None
            value = int(integer_digits)
            paise = int(fraction_digits.ljust(2, "0")) if fraction_digits else 0
        except (ValueError, TypeError):
            return None
        if value > cls.max_value:
            return None
        return value, paise

    @classmethod
    def _is_supported_currency_amount(cls, token: str) -> bool:
        """Validate one complete explicitly marked amount."""
        match = cls._CURRENCY_PATTERN.fullmatch(token)
        if match is None or (match.group("sign_before") and match.group("sign_after")):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return cls._parse_currency_amount(amount) is not None

    def _replace_currency_amounts(self, text: str) -> str:
        """Convert explicitly marked amounts into Bengali currency phrases."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_currency_amount(token):
                return token
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            rupees, paise = self._parse_currency_amount(amount)
            marker = match.group("prefix") or match.group("suffix")
            currency = self._currency_for_marker(marker)
            # The Bengali currency sign has locale-dependent meaning. Keep it
            # intact when no country locale was supplied.
            if currency is None:
                return token
            major_unit = {
                "INR": "ভারতীয় রুপি",
                "BDT": "বাংলাদেশী টাকা",
                "USD": "মার্কিন ডলার",
                "CAD": "কানাডিয়ান ডলার",
                "AUD": "অস্ট্রেলিয়ান ডলার",
                "GBP": "ব্রিটিশ পাউন্ড",
                "EUR": "ইউরো",
            }[currency]
            parts = []
            # Keep the explicitly identified currency visible even for an
            # amount smaller than one major unit (for example, INR 0.05).
            parts.extend((self._spell(rupees), major_unit))
            if paise:
                if currency == "GBP":
                    minor_unit = "পেনি" if paise == 1 else "পেন্স"
                elif currency in {"USD", "CAD", "AUD", "EUR"}:
                    minor_unit = "সেন্ট"
                else:
                    minor_unit = "পয়সা"
                parts.extend((self._spell(paise), minor_unit))
            words = " ".join(parts)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                words = "ঋণাত্মক " + words
            elif sign == "+":
                words = "ধনাত্মক " + words
            return words

        return self._CURRENCY_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Validate one Bengali decimal or percent literal."""
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=True,
        )

    def _replace(self, match: re.Match[str]) -> str:
        # A numeral followed by টা is also a conventional spoken clock form
        # when followed by বাজে/বেজে; retain the complete time expression.
        if re.match(r"টা\s*(?:বাজে|বেজে)(?![\w])", match.string[match.end() :]):
            return match.group()
        value = int(match.group().translate(self._digits))
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int) -> str:
        return self._small[value]

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        parts = []
        if hundreds:
            parts.append(f"{self._small[hundreds]}শো")
        if remainder:
            parts.append(self._under_hundred(remainder))
        return " ".join(parts)

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._under_hundred(value)
        parts = []
        for scale, word in self._scales:
            count, value = divmod(value, scale)
            if count:
                parts.extend((self._spell(count), word))
        if value:
            parts.append(self._under_thousand(value))
        return " ".join(parts)


class BengaliWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse Bengali cardinal expressions in the lakh/crore system.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest accepted cardinal integer (less than 100 crore).
    """

    digits_to_words_normalizer_class = BengaliDigitsToWordsNumberNormalizer
    # This parser intentionally retains its independently validated 99-crore
    # limit. The reverse renderer supports larger crore coefficients, but the
    # parser does not yet validate those multi-scale word expressions.
    max_value = 999_999_999

    def __init__(self, currency_locale: str | None = None) -> None:
        """Create the Bengali parser with a compatible locale option.

        Args:
            currency_locale: Accepted for parity with the paired reverse
                renderer; it does not affect cardinal word parsing.
        """
        _normalize_bengali_currency_locale(currency_locale)

    _WORD_PATTERN = regex.compile(
        rf"{_NUMBER_ATOM_PATTERN}(?=(?:টা|টি|জন|খানা)(?![\p{{L}}\p{{M}}]))"
        rf"|(?:টা|টি|জন|খানা)(?![\p{{L}}\p{{M}}])|[\p{{L}}\p{{M}}]+"
    )

    @classmethod
    def _is_joinable_gap(cls, gap: str) -> bool:
        # Classifiers may be attached to the number; the tokenizer separates
        # them into adjacent spans so the classifier remains outside the parse.
        return not gap or (gap.isspace() and not cls._contains_sentence_boundary(gap))

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in _SMALL_VALUES
            or word in _SCALES
            or word == "শত"
            or word in _UNSUPPORTED_CONTEXTS
            or any(
                word.endswith(suffix) and word[: -len(suffix)] in _SMALL_VALUES
                for suffix in ("শো", "শত", "শ")
            )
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
        """Preserve Bengali signed values and unsupported math expressions."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        # Ordinals are not cardinal expressions. If one follows a parsed
        # cardinal (``একশো প্রথম``), preserve both words as a single phrase.
        if end < len(words) and words[end] in _ORDINAL_WORDS:
            return False

        before = cls._previous_word_in_sentence(text, matches, start) or ""
        after = cls._following_word_in_sentence(text, matches, end) or ""
        operators = {
            "যোগ",
            "বিয়োগ",
            "বিয়োগ",
            "গুণ",
            "ভাগ",
            "প্লাস",
            "মাইনাস",
        }

        # A word such as ``যোগ`` can occur in ordinary prose. Treat it as an
        # operator only when a number word occurs on both sides.
        if (
            after in operators
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            if cls._is_number_word(words[end + 1]):
                return False
        if (
            before in operators
            and start >= 2
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            if cls._is_number_word(words[start - 2]):
                return False
        if before in {"মাইনাস", "ঋণাত্মক"}:
            return False

        # Do not partially rewrite spelled calendar dates or clock readings.
        # Bengali uses both Gregorian and Bengali calendar month names, and a
        # clock hour can attach the classifier ``টা`` to its number word.
        if before in _MONTHS | _DATE_MARKERS or after in _MONTHS | _DATE_MARKERS:
            return False
        if (
            after == "টা"
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
            and words[end + 1]
            in {
                "বাজে",
                "বেজে",
            }
        ):
            return False
        if before in _TIME_FRACTION_WORDS and after == "টা":
            return False

        # Preserve a spoken equality when it connects two numeric expressions,
        # including the result after the arithmetic operator.
        if (
            after == "সমান"
            and end + 1 < len(words)
            and cls._tokens_share_sentence(text, matches, end - 1, end + 1)
        ):
            if cls._is_number_word(words[end + 1]):
                return False
        if (
            before == "সমান"
            and start >= 2
            and cls._tokens_share_sentence(text, matches, start - 2, start)
        ):
            if cls._is_number_word(words[start - 2]) or any(
                word in operators
                and cls._tokens_share_sentence(text, matches, index, start)
                for index, word in enumerate(
                    words[max(0, start - 6) : start - 1], max(0, start - 6)
                )
            ):
                return False

        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        return True

    @classmethod
    def _parse_component(cls, words: list[str], start: int) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        word = words[start]
        value = _SMALL_VALUES.get(word)
        if value is not None:
            if word == "দু" and (
                start + 1 >= len(words) or words[start + 1] not in _CLASSIFIERS
            ):
                return None
            if 1 <= value <= 9 and start + 1 < len(words) and words[start + 1] == "শত":
                value *= 100
                end = start + 2
                if end < len(words):
                    remainder = _SMALL_VALUES.get(words[end])
                    if remainder is not None and 0 < remainder < 100:
                        value += remainder
                        end += 1
                return value, end
            return value, start + 1
        for suffix in ("শো", "শত", "শ"):
            if word.endswith(suffix):
                multiplier = _SMALL_VALUES.get(word[: -len(suffix)])
                if multiplier is not None and 1 <= multiplier <= 9:
                    value = multiplier * 100
                    end = start + 1
                    remainder_word = words[end] if end < len(words) else None
                    if remainder_word in _SMALL_VALUES:
                        remainder = _SMALL_VALUES[remainder_word]
                        # A written zero after the hundred is ambiguous with
                        # an adjacent independent cardinal. Do not fold it
                        # into the hundred as an empty remainder.
                        if 0 < remainder < 100:
                            value += remainder
                            end += 1
                    return value, end
        return None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        # এক is also an indefinite determiner, including in one+classifier
        # phrases such as একটি বই. Convert it only before a scale or hundred.
        if words[start] == "এক" and (
            start + 1 >= len(words)
            or (words[start + 1] not in _SCALES and words[start + 1] != "শত")
        ):
            return None

        total = 0
        previous_scale = float("inf")
        position = start
        while position < len(words):
            component = cls._parse_component(words, position)
            if component is None:
                if position == start or words[position] in _UNSUPPORTED_CONTEXTS:
                    return None
                return (total, position) if total else None
            value, after_component = component
            next_word = words[after_component] if after_component < len(words) else None
            if next_word in _SCALES:
                scale = _SCALES[next_word]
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
            if value == 0 and total:
                # Preserve an explicit zero following a scale as a separate
                # or ambiguous cardinal instead of folding it into the scale.
                return None
            total += value
            return total, after_component
        return (total, position) if position > start else None
