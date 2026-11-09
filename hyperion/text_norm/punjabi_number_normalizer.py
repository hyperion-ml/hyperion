"""Punjabi cardinal normalization for Gurmukhi and Shahmukhi."""

import re
import unicodedata

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


def _parse_punjabi_country(dialect: str | None) -> str | None:
    """Resolve Punjabi locales used to disambiguate currency symbols."""
    if dialect is None:
        return None
    value = dialect.strip().lower().replace("_", "-")
    if value in {"pa-in", "pan-ind", "india", "ind", "in"}:
        return "IN"
    if value in {"pa-pk", "pan-pak", "pakistan", "pak", "pk"}:
        return "PK"
    if value in {"pa-gb", "pan-gbr", "united kingdom", "gbr", "gb"}:
        return "GB"
    if value.startswith(("pa-", "pan-")):
        return None
    raise ValueError(f"unsupported Punjabi locale: {dialect!r}")


_PUNJABI_GURMUKHI = (
    "ਸਿਫਰ",
    "ਇੱਕ",
    "ਦੋ",
    "ਤਿੰਨ",
    "ਚਾਰ",
    "ਪੰਜ",
    "ਛੇ",
    "ਸੱਤ",
    "ਅੱਠ",
    "ਨੌਂ",
    "ਦਸ",
    "ਗਿਆਰਾਂ",
    "ਬਾਰਾਂ",
    "ਤੇਰਾਂ",
    "ਚੌਦਾਂ",
    "ਪੰਦਰਾਂ",
    "ਸੋਲ਼ਾਂ",
    "ਸਤਾਰਾਂ",
    "ਅਠਾਰਾਂ",
    "ਉੱਨੀ",
    "ਵੀਹ",
    "ਇੱਕੀ",
    "ਬਾਈ",
    "ਤੇਈ",
    "ਚੌਵੀ",
    "ਪੱਚੀ",
    "ਛੱਬੀ",
    "ਸਤਾਈ",
    "ਅਠਾਈ",
    "ਉਣੱਤੀ",
    "ਤੀਹ",
    "ਇਕੱਤੀ",
    "ਬੱਤੀ",
    "ਤੇਤੀ",
    "ਚੌਂਤੀ",
    "ਪੈਂਤੀ",
    "ਛੱਤੀ",
    "ਸੈਂਤੀ",
    "ਅਠੱਤੀ",
    "ਉਣਤਾਲੀ",
    "ਚਾਲੀ",
    "ਇਕਤਾਲੀ",
    "ਬਿਆਲੀ",
    "ਤਿਰਤਾਲੀ",
    "ਚੁਤਾਲੀ",
    "ਪੰਤਾਲੀ",
    "ਛਿਆਲੀ",
    "ਸੰਤਾਲੀ",
    "ਅਠਤਾਲੀ",
    "ਉਣਿੰਜਾ",
    "ਪੰਜਾਹ",
    "ਇਕਵੰਜਾ",
    "ਬਵੰਜਾ",
    "ਤਰਵੰਜਾ",
    "ਚੁਰੰਜਾ",
    "ਪਚਵੰਜਾ",
    "ਛਪੰਜਾ",
    "ਸਤਵੰਜਾ",
    "ਅਠਵੰਜਾ",
    "ਉਣਾਹਠ",
    "ਸੱਠ",
    "ਇਕਾਹਠ",
    "ਬਾਹਠ",
    "ਤਰੇਹਠ",
    "ਚੌਂਹਠ",
    "ਪੈਂਹਠ",
    "ਛਿਆਹਠ",
    "ਸਤਾਹਠ",
    "ਅਠਾਹਠ",
    "ਉਣੱਤਰ",
    "ਸੱਤਰ",
    "ਇਕਹੱਤਰ",
    "ਬਹੱਤਰ",
    "ਤਿਹੱਤਰ",
    "ਚੌਹੱਤਰ",
    "ਪੰਝੱਤਰ",
    "ਛਿਹੱਤਰ",
    "ਸਤੱਤਰ",
    "ਅਠੱਤਰ",
    "ਉਣਾਸੀ",
    "ਅੱਸੀ",
    "ਇਕਾਸੀ",
    "ਬਿਆਸੀ",
    "ਤਿਰਾਸੀ",
    "ਚੁਰਾਸੀ",
    "ਪਚਾਸੀ",
    "ਛਿਆਸੀ",
    "ਸਤਾਸੀ",
    "ਅਠਾਸੀ",
    "ਉਣਾਨਵੇਂ",
    "ਨੱਬੇ",
    "ਇਕਾਨਵੇਂ",
    "ਬਿਆਨਵੇਂ",
    "ਤਰਾਨਵੇਂ",
    "ਚੁਰਾਨਵੇਂ",
    "ਪਚਾਨਵੇਂ",
    "ਛਿਆਨਵੇਂ",
    "ਸਤਾਨਵੇਂ",
    "ਅਠਾਨਵੇਂ",
    "ਨੜਿੰਨਵੇਂ",
)

_PUNJABI_SHAHMUKHI = (
    "صفر",
    "اِکّ",
    "دو",
    "تِنّ",
    "چار",
    "پنج",
    "چھے",
    "سَتّ",
    "اَٹھ",
    "نَوں",
    "دس",
    "گیاراں",
    "باراں",
    "تیراں",
    "چوداں",
    "پندراں",
    "سولاں",
    "ستاراں",
    "اٹھاراں",
    "اُنّی",
    "ویہ",
    "اِکّی",
    "بائی",
    "تئی",
    "چووی",
    "پچّی",
    "چھبّی",
    "ستائی",
    "اٹھائی",
    "اُنّتّی",
    "تیہہ",
    "اِکتّی",
    "بتّی",
    "تیتی",
    "چونتی",
    "پینتی",
    "چھتّی",
    "سینتی",
    "اٹھتّی",
    "اُنتالی",
    "چالی",
    "اِکتالی",
    "بیالی",
    "ترتالی",
    "چُتالی",
    "پنتالی",
    "چھیالی",
    "سنتالی",
    "اٹھتالی",
    "اُنِنجا",
    "پنجاہ",
    "اِکوَنجا",
    "بَوَنجا",
    "تروَنجا",
    "چُرنجا",
    "پچوَنجا",
    "چھپنجا",
    "ستوَنجا",
    "اٹھوَنجا",
    "اُناہٹھ",
    "سَٹھّ",
    "اِکاہٹھ",
    "باہٹھ",
    "تریہٹھ",
    "چونہٹھ",
    "پینہٹھ",
    "چھیاہٹھ",
    "ستاہٹھ",
    "اٹھاہٹھ",
    "اُنتّر",
    "ستّر",
    "اِکہتّر",
    "بہتّر",
    "تہتّر",
    "چوہتّر",
    "پنجھتّر",
    "چھہتّر",
    "ستتّر",
    "اٹھتّر",
    "اُناسی",
    "اسّی",
    "اِکاسی",
    "بیاسی",
    "تراسی",
    "چُراسی",
    "پچاسی",
    "چھیاسی",
    "ستاسی",
    "اٹھاسی",
    "اُنانَویں",
    "نَبّے",
    "اِکانَویں",
    "بیانَویں",
    "ترانَویں",
    "چُرانَویں",
    "پچانَویں",
    "چھیانَویں",
    "ستانَویں",
    "اٹھانَویں",
    "نڑِنّویں",
)

_PUNJABI_SCALE_VALUES = {
    "ਸੌ": 100,
    "سَو": 100,
    "ਹਜ਼ਾਰ": 1000,
    "ہزار": 1000,
    "ਲੱਖ": 100000,
    "لکھ": 100000,
    "ਕਰੋੜ": 10000000,
    "کروڑ": 10000000,
    "ਅਰਬ": 1000000000,
    "ارب": 1000000000,
    "عرب": 1000000000,
    "ਖਰਬ": 100000000000,
    "کھرب": 100000000000,
}
_PUNJABI_ALIASES = {
    "ਇਕ": 1,
    "اِک": 1,
    "اک": 1,
    # Omniglot lists ``ਦੱਸ`` as an alternative for ten. It is also the common
    # imperative ``tell``, so forward and reverse parsing require a following
    # scale before treating this spelling as numeric.
    "ਦੱਸ": 10,
    # Omniglot lists this marked form for eight; the unmarked spelling is also
    # used as the imperative ``get up``.
    "اَٹھ": 8,
    "ਤਿੱਨ": 3,
    # The Reference Grammar's cardinal table uses these forms for 71 and 75;
    # the paired renderer uses the also-attested forms ਇਕਹੱਤਰ and ਪੰਝੱਤਰ.
    "ਇਕੱਤਰ": 71,
    "ਪੰਜੰਤਰ": 75,
    "ਪੰਝਤਰ": 75,
    # The Reference Grammar uses this form in its 8,500 example; Punjabi
    # number charts also attest the spelling with ਜ for eighty-five.
    "ਪੰਚਾਸੀ": 85,
    "ਪੰਜਾਸੀ": 85,
    "تِن": 3,
    "تین": 3,
    # Omniglot lists both چھ and چھے for six; the renderer uses چھے.
    "چھ": 6,
    # Omniglot lists unmarked ``ست`` for seven. Since short-vowel marks are
    # often omitted in Shahmukhi, accept it only before a number scale; bare
    # ``ست`` is too ambiguous to rewrite safely.
    "ست": 7,
    "ਤ੍ਰੈ": 3,
    "ترَے": 3,
    "تْرَے": 3,
    "ترے": 3,
    "ਦਾਹ": 10,
    "دَہ": 10,
    "داہ": 10,
    "ਦਹ": 10,
    "نَو": 9,
    "نو": 9,
    "ਨੌੰ": 9,
    "ਨੌ": 9,
    "ਸਿਫ਼ਰ": 0,
    # Omniglot's Shahmukhi column records these orthographic forms for
    # 21–90. They differ from the canonical table in vowel marks, gemination,
    # or regional spelling; accept them as targeted numeric aliases.
    "اِکی": 21,
    "تیی": 23,
    "چوویہ": 24,
    "پنجھی": 25,
    "چھبی": 26,
    "اُنتی": 29,
    "اِکتیی": 31,
    "بتی": 32,
    "چھتی": 36,
    "اٹھتی": 38,
    "سٹھ": 60,
    "ستر": 70,
    # Unmarked ``اسی`` is also the 1pl pronoun “we” (Bashir & Kazmi,
    # Pronoun and Adjective Charts, p. 645), so the parser accepts it only in
    # a clear numeric list or before a number scale.
    "اسی": 80,
    "نوے": 90,
    "نبے": 90,
}

_PUNJABI_AMBIGUOUS_EIGHTY = frozenset({"اسی", "اَسی", "اِسی", "اُسی"})


def _punjabi_word_key(word: str) -> str:
    """Normalize Punjabi numeric tokens without transliterating their script."""
    word = unicodedata.normalize("NFKC", word).casefold()
    if any("\u0600" <= char <= "\u06ff" for char in word):
        # Preserve the pesh in the imperative ``اُٹھ`` (get up). Removing it
        # would collide with Omniglot's fatha-marked cardinal ``اَٹھ`` (eight).
        if word == "اُٹھ":
            return word
        word = "".join(
            char
            for char in unicodedata.normalize("NFKD", word)
            # Unmarked Shahmukhi spellings omit short-vowel marks. Keep shadda
            # and other marks that can distinguish lexical spellings.
            if char not in "\u064b\u064c\u064d\u064e\u064f\u0650\u0652"
        )
    return word


_PUNJABI_LIST_CONJUNCTIONS = frozenset(
    {_punjabi_word_key(word) for word in ("ਅਤੇ", "ਤੇ")}
)


_SHAHMUKHI_TELL_OBJECTS = frozenset(
    {
        "مینوں",
        "تینوں",
        "سانوں",
        "توانوں",
        "اونوں",
        "اوہنوں",
        "انہاں",
        "انہاںنوں",
    }
)


def _is_shahmukhi_tell_context(matches: list[re.Match[str]], index: int) -> bool:
    """Recognize common object-pronoun contexts for ambiguous ``دس``.

    Unmarked Shahmukhi ``دس`` can mean either ``ten`` or the imperative
    ``tell``. Object-pronoun + verb order (for example, ``مینوں دس``) is a
    common imperative construction. Preserve it in both conversion
    directions, while leaving scale compounds such as ``دس لکھ`` parseable.
    """
    if matches[index].group() != "دس":
        return False
    if (
        index
        and _punjabi_word_key(matches[index - 1].group()) in _SHAHMUKHI_TELL_OBJECTS
    ):
        return True
    return (
        index + 1 < len(matches)
        and _punjabi_word_key(matches[index + 1].group()) in _SHAHMUKHI_TELL_OBJECTS
    )


def _is_clear_punjabi_number_list(
    text: str, matches: list[re.Match[str]], index: int
) -> bool:
    """Check whether an ambiguous one occurs in a separated number list."""

    def is_numeric_token(token_index: int) -> bool:
        if token_index < 0 or token_index >= len(matches):
            return False
        key = _punjabi_word_key(matches[token_index].group())
        return key in _PUNJABI_WORD_VALUES or key in _PUNJABI_SCALE_VALUES

    def gap_is_same_sentence(left: int, right: int) -> str:
        gap = text[matches[left].end() : matches[right].start()]
        if BaseNumberNormalizer._contains_sentence_boundary(gap):
            return ""
        return gap

    def has_list_comma(gap: str) -> bool:
        return "," in gap or "،" in gap

    if index + 1 < len(matches) and is_numeric_token(index + 1):
        gap = gap_is_same_sentence(index, index + 1)
        if has_list_comma(gap):
            return True
    if (
        index + 2 < len(matches)
        and _punjabi_word_key(matches[index + 1].group()) in _PUNJABI_LIST_CONJUNCTIONS
        and is_numeric_token(index + 2)
        and gap_is_same_sentence(index, index + 1)
        and gap_is_same_sentence(index + 1, index + 2)
    ):
        return True

    following_gap = (
        text[matches[index].end() : matches[index + 1].start()]
        if index + 1 < len(matches)
        else ""
    )
    is_final_list_item = index + 1 == len(matches) or (
        BaseNumberNormalizer._contains_sentence_boundary(following_gap)
    )
    if index > 0 and is_numeric_token(index - 1):
        gap = gap_is_same_sentence(index - 1, index)
        if has_list_comma(gap) and is_final_list_item:
            return True
    return (
        index > 1
        and _punjabi_word_key(matches[index - 1].group()) in _PUNJABI_LIST_CONJUNCTIONS
        and is_numeric_token(index - 2)
        and gap_is_same_sentence(index - 2, index - 1)
        and gap_is_same_sentence(index - 1, index)
        and is_final_list_item
    )


class PunjabiDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Punjabi numbers and explicitly identified regional currency amounts.

    Attributes:
        max_value: Largest supported cardinal value.
        script: Canonical output script, ``gurmukhi`` or ``shahmukhi``.
        country: Locale country code used to resolve the ambiguous ``₨`` symbol.
    """

    max_value = 999_999_999_999
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _gurmukhi = _PUNJABI_GURMUKHI
    _shahmukhi = _PUNJABI_SHAHMUKHI
    _scale_values = _PUNJABI_SCALE_VALUES
    _scales = (
        (100_000_000_000, "ਖਰਬ", "کھرب"),
        (1_000_000_000, "ਅਰਬ", "ارب"),
        (10_000_000, "ਕਰੋੜ", "کروڑ"),
        (100_000, "ਲੱਖ", "لکھ"),
        (1_000, "ਹਜ਼ਾਰ", "ہزار"),
        (100, "ਸੌ", "سَو"),
    )
    _digits = str.maketrans(
        "੦੧੨੩੪੫੬੭੮੯٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
        "012345678901234567890123456789",
    )
    _token_re = regex.compile(r"[\p{L}\p{M}]+")
    _aliases = _PUNJABI_ALIASES
    _decimal_pattern = BaseNumberNormalizer._decimal_percent_expression_pattern(
        (".",), (",",)
    )
    _CURRENCY_NUMBER_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|"
        r"\p{Nd}{1,3}(?:,\p{Nd}{3})+|\p{Nd}+)"
        r"(?:\.\p{Nd}+)?"
    )
    _CURRENCY_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,])"
        rf"(?P<sign_before>[+\-−]?)(?:"
        rf"(?P<prefix>(?i:INR|PKR|CAD|AUD|USD|NZD|GBP|CA\$|A\$|US\$|NZ\$)|₹|₨|£)\s*(?P<sign_after>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_CURRENCY_NUMBER_TEXT})|"
        rf"(?P<suffix_amount>{_CURRENCY_NUMBER_TEXT})\s*"
        rf"(?P<suffix>(?i:INR|PKR|CAD|AUD|USD|NZD|GBP|CA\$|A\$|US\$|NZ\$)|₹|₨|£))"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}%％]|[.,]\p{{Nd}})"
    )
    _UNSUPPORTED_CURRENCY_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?(?:(?:INR|PKR|CAD|AUD|USD|NZD|GBP|CA\$|A\$|US\$|NZ\$|Rs\.?|₹|₨|£)\s*[+\-−]?\s*"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*(?:INR|PKR|CAD|AUD|USD|NZD|GBP|CA\$|A\$|US\$|NZ\$|Rs\.?|₹|₨|£))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:\.\p{Nd}+)?\s*[+*/×÷]\s*"
        r"[+\-−]?\p{Nd}+(?:\.\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )

    def __init__(self, script: str = "gurmukhi", dialect: str | None = None) -> None:
        """Initialize the Punjabi number normalizer.

        Args:
            script: Canonical output script, ``gurmukhi`` or ``shahmukhi``.
            dialect: Optional Punjabi locale, such as ``pa-IN`` or ``pa-PK``;
                used to resolve ambiguous ``₨`` and ``£`` symbols.

        Raises:
            ValueError: If ``script`` is unsupported.
        """
        if script not in ("gurmukhi", "shahmukhi"):
            raise ValueError("script must be 'gurmukhi' or 'shahmukhi'")
        self.script = script
        self.country = _parse_punjabi_country(dialect)
        self._decimal_pattern = (
            BaseNumberNormalizer._decimal_percent_expression_pattern(
                (".",), (","), allow_positive_sign=script == "gurmukhi"
            )
        )
        self._words = self._build_word_map()
        self._normalized_scales = {
            self._key(word): value for word, value in self._scale_values.items()
        }

    def __call__(self, text: str) -> str:
        """Expand supported digits and canonicalize recognized number words.

        Args:
            text: Punjabi text containing numeric expressions.

        Returns:
            Text with supported numbers and marked currencies written in the
            configured script.
        """
        text = self._replace_currency_amounts(text)
        unsupported_contexts = regex.compile(
            rf"(?:{self._UNSUPPORTED_CURRENCY_PATTERN.pattern}|"
            rf"{self._ARITHMETIC_PATTERN.pattern})",
            flags=self._UNSUPPORTED_CURRENCY_PATTERN.flags,
        )
        text, protected = self.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_expression,
            additional_pattern=unsupported_contexts,
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="ਦਸ਼ਮਲਵ" if self.script == "gurmukhi" else "دشملو",
            negative_word="ਮਾਈਨਸ" if self.script == "gurmukhi" else "مائنس",
            positive_word="ਪਲੱਸ" if self.script == "gurmukhi" else None,
            percent_words=" ਪ੍ਰਤੀਸ਼ਤ" if self.script == "gurmukhi" else " پرتیشت",
            grouping_separators=(",",),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._normalize_words(text)
        text = self._number_pattern.sub(self._replace_digits, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse a supported Punjabi scientific literal without evaluating it."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_expression(cls, token: str) -> bool:
        """Return whether a complete scientific literal is within the renderer's range."""
        return cls._scientific_components(token) is not None

    def _is_supported_expression(self, token: str) -> bool:
        """Validate supported Punjabi decimals, signs, percentages, and scientific forms."""
        if self._is_supported_scientific_expression(token):
            return True
        if self._is_supported_currency_amount(token):
            return True
        if not BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=self.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            ambiguous_three_digit_fraction=False,
            allow_positive_sign=self.script == "gurmukhi",
        ):
            return False
        match = self._decimal_pattern.fullmatch(token)
        return match is not None and len(match.group("fraction") or "") <= 18

    @classmethod
    def _parse_currency_amount(cls, amount: str) -> tuple[int, int] | None:
        """Parse a rupee amount exactly, accepting Indian or Western grouping."""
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
                str(unicodedata.decimal(char)) for char in integer_text if char != ","
            )
            fraction_digits = "".join(
                str(unicodedata.decimal(char)) for char in fraction_text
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

    def _currency_for_match(self, match: regex.Match[str]) -> str | None:
        marker = (match.group("prefix") or match.group("suffix")).upper()
        if marker == "INR" or marker == "₹":
            return "INR"
        if marker == "PKR":
            return "PKR"
        if marker == "CA$":
            return "CAD"
        if marker == "A$":
            return "AUD"
        if marker == "US$":
            return "USD"
        if marker == "NZ$":
            return "NZD"
        if marker == "GBP" or marker == "£":
            return "GBP" if marker == "GBP" or self.country == "GB" else None
        if marker in {"CAD", "AUD", "USD", "NZD", "GBP"}:
            return marker
        return {"IN": "INR", "PK": "PKR"}.get(self.country)

    def _is_supported_currency_amount(self, token: str) -> bool:
        match = self._CURRENCY_PATTERN.fullmatch(token)
        if (
            match is None
            or self._currency_for_match(match) is None
            or (
                self.script == "shahmukhi"
                and self._currency_for_match(match)
                in {"CAD", "AUD", "USD", "NZD", "GBP"}
            )
            or (match.group("sign_before") and match.group("sign_after"))
            or (
                self.script != "gurmukhi"
                and (
                    match.group("sign_before") == "+"
                    or match.group("sign_after") == "+"
                )
            )
        ):
            return False
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        return self._parse_currency_amount(amount) is not None

    def _replace_currency_amounts(self, text: str) -> str:
        """Expand explicit INR/PKR amounts and locale-resolved rupee symbols."""

        def replace(match: regex.Match[str]) -> str:
            token = match.group()
            if not self._is_supported_currency_amount(token):
                return token
            currency = self._currency_for_match(match)
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            rupees, paise = self._parse_currency_amount(amount)
            if currency in {"CAD", "AUD"}:
                if self.script != "gurmukhi":
                    return token
                qualifier = "ਕੇਨੇਡਿਆਈ" if currency == "CAD" else "ਆਸਟ੍ਰੇਲੀਆਈ"
                major_singular = major_plural = "ਡਾਲਰ"
                minor_singular = minor_plural = "ਸੈਂਟ"
            elif currency == "USD":
                if self.script != "gurmukhi":
                    return token
                qualifier = "ਯੂ.ਐਸ."
                major_singular = major_plural = "ਡਾਲਰ"
                minor_singular = minor_plural = "ਸੈਂਟ"
            elif currency == "NZD":
                if self.script != "gurmukhi":
                    return token
                qualifier = "ਨਿਊਜ਼ੀਲੈਂਡ"
                major_singular = major_plural = "ਡਾਲਰ"
                minor_singular = minor_plural = "ਸੈਂਟ"
            elif currency == "GBP":
                if self.script != "gurmukhi":
                    return token
                qualifier = "ਬ੍ਰਿਟਿਸ਼"
                major_singular = major_plural = "ਪੌਂਡ"
                minor_singular, minor_plural = "ਪੈਨੀ", "ਪੈਸੇ"
            elif self.script == "gurmukhi":
                qualifier = "ਭਾਰਤੀ" if currency == "INR" else "ਪਾਕਿਸਤਾਨੀ"
                rupee_singular, rupee_plural = "ਰੁਪਿਆ", "ਰੁਪਏ"
                paisa_singular, paisa_plural = "ਪੈਸਾ", "ਪੈਸੇ"
                major_singular, major_plural = rupee_singular, rupee_plural
                minor_singular, minor_plural = paisa_singular, paisa_plural
            else:
                qualifier = "بھارتی" if currency == "INR" else "پاکستانی"
                rupee_singular, rupee_plural = "روپیا", "روپے"
                paisa_singular, paisa_plural = "پیسہ", "پیسے"
                major_singular, major_plural = rupee_singular, rupee_plural
                minor_singular, minor_plural = paisa_singular, paisa_plural
            parts = []
            major_word = major_singular if rupees == 1 else major_plural
            parts.extend((self._spell(rupees), qualifier, major_word))
            if paise:
                minor_word = minor_singular if paise == 1 else minor_plural
                parts.extend((self._spell(paise), minor_word))
            words = " ".join(parts)
            sign = match.group("sign_before") or match.group("sign_after") or ""
            if sign in {"-", "−"}:
                minus = "ਮਾਈਨਸ" if self.script == "gurmukhi" else "مائنس"
                words = f"{minus} {words}"
            elif sign == "+" and self.script == "gurmukhi":
                words = f"ਪਲੱਸ {words}"
            return words

        return self._CURRENCY_PATTERN.sub(replace, text)

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Punjabi scientific notation using sourced mathematical wording."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        mantissa = self._spell(int(integer))
        if fraction:
            decimal_word = "ਦਸ਼ਮਲਵ" if self.script == "gurmukhi" else "دشملو"
            mantissa += (
                " "
                + decimal_word
                + " "
                + " ".join(self._spell(int(digit)) for digit in fraction)
            )
        minus_word = "ਮਾਈਨਸ" if self.script == "gurmukhi" else "مائنس"
        plus_word = "ਪਲੱਸ" if self.script == "gurmukhi" else "پلس"
        if sign in {"-", "−"}:
            mantissa = minus_word + " " + mantissa
        elif sign == "+":
            mantissa = plus_word + " " + mantissa
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = minus_word + " " + exponent_words
        elif exponent_sign == "+":
            exponent_words = plus_word + " " + exponent_words
        if self.script == "gurmukhi":
            power_phrase = "ਗੁਣਾ ਦਸ ਦੀ"
            power_word = "ਘਾਤ"
        else:
            power_phrase = "گنا دس دی"
            power_word = "گھات"
        return f"{mantissa} {power_phrase} {exponent_words} {power_word}"

    @classmethod
    def _key(cls, word: str) -> str:
        return _punjabi_word_key(word)

    @classmethod
    def _build_word_map(cls) -> dict[str, int]:
        words = {cls._key(word): value for value, word in enumerate(cls._gurmukhi)}
        words.update(
            {cls._key(word): value for value, word in enumerate(cls._shahmukhi)}
        )
        words.update({cls._key(word): value for word, value in cls._aliases.items()})
        return words

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int(match.group().translate(self._digits))
        return self._spell(value) if value <= self.max_value else match.group()

    def _normalize_words(self, text: str) -> str:
        matches = list(self._token_re.finditer(text))
        words = [self._key(match.group()) for match in matches]
        replacements = []
        index = 0
        while index < len(matches):
            # A sequence of adjacent numeric lexemes is one candidate run.
            # If the Punjabi cardinal grammar cannot parse the whole run,
            # leave it intact instead of converting its valid-looking pieces
            # independently (for example, ``ਦੋ ਤਿੰਨ``).
            run_end = index + 1
            while (
                run_end < len(matches)
                and words[run_end] in _PUNJABI_WORD_VALUES | _PUNJABI_SCALE_VALUES
                and re.fullmatch(
                    r"[\s-]+",
                    text[matches[run_end - 1].end() : matches[run_end].start()],
                )
            ):
                run_end += 1
            if run_end > index + 1 and self._parse_words(words[index:run_end]) is None:
                index = run_end
                continue

            best = None
            for end in range(index + 1, min(index + 12, len(matches) + 1)):
                if end > index + 1 and not re.fullmatch(
                    r"[\s-]+", text[matches[end - 2].end() : matches[end - 1].start()]
                ):
                    break
                candidate_words = words[index:end]
                # These unmarked Shahmukhi spellings are homographs of common
                # nonnumeric forms (``تن`` body, ``اٹھ`` get up, and ``دس``
                # the imperative ``tell``). Keep them when no numeric context
                # is available, while allowing scale compounds.
                if end == index + 1 and matches[index].group() in {
                    "تن",
                    "اٹھ",
                    "ست",
                    "ਦੱਸ",
                }:
                    continue
                if (
                    end == index + 1
                    and len(matches) == 1
                    and matches[index].group() == "دس"
                ):
                    continue
                if end == index + 1 and _is_shahmukhi_tell_context(matches, index):
                    continue
                value = self._parse_words(candidate_words)
                if (
                    value is not None
                    and not PunjabiWordToDigitsNumberNormalizer._accept_number_span_in_text(
                        text, matches, words, index, end
                    )
                ):
                    value = None
                if (
                    value is None
                    and end == index + 1
                    and self._words.get(candidate_words[0]) == 1
                    and _is_clear_punjabi_number_list(text, matches, index)
                ):
                    value = 1
                if value is not None:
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
        if len(words) == 1:
            value = self._words.get(words[0])
            if value == 1:
                return None
            return value
        # The reference grammar (§5.9) identifies ``chhattī sau`` (36 × 100)
        # as a conventional vague expression meaning roughly “far too many,”
        # rather than as an exact cardinal. Do not turn that idiom into 3,600.
        if any(
            self._words.get(words[index]) == 36
            and self._normalized_scales.get(words[index + 1]) == 100
            for index in range(len(words) - 1)
        ):
            return None
        total = 0
        group = None
        previous_scale = self.max_value + 1
        used_scale = False
        for word in words:
            if word in self._normalized_scales:
                scale = self._normalized_scales[word]
                if scale >= previous_scale or (group is not None and group > 99):
                    return None
                total += (1 if group is None else group) * scale
                group = None
                previous_scale = scale
                used_scale = True
            elif word in self._words:
                if group is not None:
                    return None
                group = self._words[word]
            else:
                return None
        if not used_scale:
            return None
        value = total + (0 if group is None else group)
        return value if value <= self.max_value else None

    def _spell(self, value: int) -> str:
        small = self._gurmukhi if self.script == "gurmukhi" else self._shahmukhi
        if value < 100:
            return small[value]
        parts = []
        for scale, gurmukhi, shahmukhi in self._scales:
            count, value = divmod(value, scale)
            if count:
                scale_word = gurmukhi if self.script == "gurmukhi" else shahmukhi
                count_words = "" if count == 1 else self._spell(count)
                parts.append(
                    " ".join(part for part in (count_words, scale_word) if part)
                )
        if value:
            parts.append(self._spell(value))
        return " ".join(parts)


def _build_punjabi_word_values() -> dict[str, int]:
    """Build unambiguous lexical values from the sourced Punjabi tables."""
    candidates: dict[str, set[int]] = {}
    for table in (_PUNJABI_GURMUKHI, _PUNJABI_SHAHMUKHI):
        for value, word in enumerate(table):
            candidates.setdefault(_punjabi_word_key(word), set()).add(value)
    for word, value in _PUNJABI_ALIASES.items():
        candidates.setdefault(_punjabi_word_key(word), set()).add(value)
    return {
        word: next(iter(values))
        for word, values in candidates.items()
        if len(values) == 1
    }


_PUNJABI_WORD_VALUES = _build_punjabi_word_values()
_PUNJABI_SCALE_VALUES = {
    _punjabi_word_key(word): value for word, value in _PUNJABI_SCALE_VALUES.items()
}


class PunjabiWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert supported Punjabi cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        max_value: Largest supported cardinal integer.
        script: Configured paired-renderer script; both scripts are recognized.
    """

    max_value = PunjabiDigitsToWordsNumberNormalizer.max_value
    digits_to_words_normalizer_class = PunjabiDigitsToWordsNumberNormalizer
    _zero_words = frozenset(["صفر", "ਸਿਫਰ", "ਸਿਫ਼ਰ"])
    _unsupported_number_prefix_words = frozenset(
        _punjabi_word_key(word)
        for word in {
            "ਸਾਢੇ",
            "ਸਵਾ",
            "ਪੌਣਾ",
            "ਪੌਣੇ",
            "آدھا",
            "سوا",
            "پونا",
            "پونے",
        }
    )
    _unsupported_number_context_words = frozenset(
        _punjabi_word_key(word)
        for word in {
            # Gregorian month names in Gurmukhi and Shahmukhi.
            "ਜਨਵਰੀ",
            "ਫ਼ਰਵਰੀ",
            "ਫਰਵਰੀ",
            "ਮਾਰਚ",
            "ਅਪ੍ਰੈਲ",
            "ਮਈ",
            "ਜੂਨ",
            "ਜੁਲਾਈ",
            "ਅਗਸਤ",
            "ਸਤੰਬਰ",
            "ਅਕਤੂਬਰ",
            "ਨਵੰਬਰ",
            "ਦਸੰਬਰ",
            "جنوری",
            "فروری",
            "مارچ",
            "اپریل",
            "مئی",
            "جون",
            "جولائی",
            "اگست",
            "ستمبر",
            "اکتوبر",
            "نومبر",
            "دسمبر",
            # Clock, duration, currency, percentage, decimal, and fraction cues.
            "ਵਜੇ",
            "ਵੱਜੇ",
            "ਘੰਟਾ",
            "ਘੰਟੇ",
            "ਮਿੰਟ",
            "ਮਿੰਟਾਂ",
            "ਸਕਿੰਟ",
            "ساعت",
            "بجے",
            "منٹ",
            "سیکنڈ",
            "ਰੁਪਇਆ",
            "ਰੁਪਏ",
            "ਰੁਪਈਆ",
            "روپیا",
            "روپئے",
            "روپے",
            "ਪੈਸਾ",
            "ਪੈਸੇ",
            "پیسے",
            "ਫ਼ੀਸਦੀ",
            "ਫੀਸਦੀ",
            "فیصد",
            "ਦਸ਼ਮਲਵ",
            "ਦਸ਼ਮਲਵ",
            "اعشاریہ",
            "ਅੱਧਾ",
            "ਅੱਧੀ",
            "ਅੱਧੇ",
            "آدھا",
            "پونا",
            "پونے",
            # Ordinals are outside cardinal conversion; preserve the sourced
            # gender and case forms after an otherwise parseable cardinal.
            "ਪਹਿਲਾ",
            "ਪਹਿਲੀ",
            "ਪਹਿਲੇ",
            "ਦੂਜਾ",
            "ਦੂਜੀ",
            "ਦੂਜੇ",
            "ਤੀਜਾ",
            "ਤੀਜੀ",
            "ਤੀਜੇ",
            "ਚੌਥਾ",
            "ਚੌਥੀ",
            "ਪੰਜਵਾਂ",
            # Omniglot's Shahmukhi ordinal column, 1–10.
            "پہلا",
            "دوسرا",
            "تیسرا",
            "چوتھا",
            "پنجواں",
            "چھےواں",
            "ستواں",
            "اٹھواں",
            "نوںواں",
            "دسواں",
        }
    )
    _vigesimal_twenty_plural = _punjabi_word_key("ਵੀਹਾਂ")
    _vigesimal_subtraction = _punjabi_word_key("ਘਟ")

    def __init__(self, script: str = "gurmukhi") -> None:
        """Initialize the forward parser.

        Args:
            script: Paired renderer's canonical script setting. Recognition
                accepts validated words in both Gurmukhi and Shahmukhi.
        """
        if script not in ("gurmukhi", "shahmukhi"):
            raise ValueError("script must be 'gurmukhi' or 'shahmukhi'")
        self.script = script

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        return _punjabi_word_key(word)

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in _PUNJABI_WORD_VALUES or word in _PUNJABI_SCALE_VALUES

    @classmethod
    def _parse_under_hundred(cls, words: list[str], start: int, end: int) -> int | None:
        if end - start != 1:
            return None
        if _PUNJABI_SCALE_VALUES.get(words[start]) == 100:
            return 100
        return _PUNJABI_WORD_VALUES.get(words[start])

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> int | None:
        if end <= start:
            return None
        if sum(_PUNJABI_SCALE_VALUES.get(word) == 100 for word in words[start:end]) > 1:
            return None
        if end - start == 1:
            return cls._parse_under_hundred(words, start, end)

        if _PUNJABI_SCALE_VALUES.get(words[start]) == 100:
            coefficient = 1
            remainder_start = start + 1
        elif start + 1 < end and _PUNJABI_SCALE_VALUES.get(words[start + 1]) == 100:
            coefficient = _PUNJABI_WORD_VALUES.get(words[start], 0)
            # The reference grammar notes that an explicit ``ik sau`` is
            # grammatical (though unusually emphatic) and is required in
            # compounds such as ``ik sau panjah`` (150).
            if not 1 <= coefficient <= 99:
                return None
            remainder_start = start + 2
        else:
            return None

        if remainder_start == end:
            return coefficient * 100
        remainder = cls._parse_under_hundred(words, remainder_start, end)
        if remainder is None or remainder == 0:
            return None
        return coefficient * 100 + remainder

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None

        # The reference grammar (§5.9) identifies ``chhattī sau`` (36 × 100)
        # as a conventional vague expression meaning roughly “far too many,”
        # rather than as an exact cardinal. Do not turn that idiom into 3,600.
        if any(
            _PUNJABI_WORD_VALUES.get(words[index]) == 36
            and _PUNJABI_SCALE_VALUES.get(words[index + 1]) == 100
            for index in range(start, end - 1)
        ):
            return None

        total = 0
        group_start = start
        previous_scale = cls.max_value + 1
        found_scale = False
        for marker in range(start, end):
            scale = _PUNJABI_SCALE_VALUES.get(words[marker])
            if scale is None or scale == 100:
                continue
            if scale >= previous_scale:
                return None
            if marker == group_start:
                coefficient = 1
            else:
                coefficient = cls._parse_under_thousand(words, group_start, marker)
                if coefficient is None or coefficient == 0:
                    return None
            total += coefficient * scale
            group_start = marker + 1
            previous_scale = scale
            found_scale = True

        if group_start < end:
            remainder = cls._parse_under_thousand(words, group_start, end)
            if remainder is None:
                return None
            total += remainder
        elif not found_scale:
            return None

        if not found_scale:
            value = cls._parse_under_thousand(words, start, end)
            if value is None:
                return None
            total = value
        if total > cls.max_value:
            return None
        return total, end

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        # ``ਦੱਸ`` is both Omniglot's listed spelling for ten and the
        # imperative ``tell``. A scale makes the numeric reading clear.
        if words[start] == _punjabi_word_key("ਦੱਸ"):
            return (
                start + 1 < len(words)
                and _PUNJABI_SCALE_VALUES.get(words[start + 1]) is not None
            )
        # Omniglot lists unmarked Shahmukhi ``ست`` for seven, but preserve a
        # standalone occurrence because the omitted gemination mark makes it
        # ambiguous. A following scale supplies numeric context.
        if words[start] == _punjabi_word_key("ست"):
            return (
                start + 1 < len(words)
                and _PUNJABI_SCALE_VALUES.get(words[start + 1]) is not None
            )
        # Bare ਇਕ/ਇੱਕ can function as an indefinite determiner.
        if _PUNJABI_WORD_VALUES.get(words[start]) != 1:
            return True
        return True

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Preserve Shahmukhi forms that are ambiguous without context."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False

        # Omniglot lists unmarked Shahmukhi ``اسی`` as 80, but Bashir and
        # Kazmi list the same spelling as the first-person plural pronoun.
        # Permit the unmarked numeral only when the number grammar itself or
        # an explicit list boundary establishes a numeric reading. Vowelled
        # forms that normalize to the same lookup key remain ordinary text.
        if matches[start].group() in _PUNJABI_AMBIGUOUS_EIGHTY:
            if matches[start].group() != "اسی":
                return False
            if end == start + 1 and not _is_clear_punjabi_number_list(
                text, matches, start
            ):
                return False

        # An ambiguous one is safe within a composed numeral, or as an item
        # in a comma/and-separated numeric list. Preserve it in ordinary noun
        # phrases, where it may be an indefinite determiner.
        if (
            end == start + 1
            and _PUNJABI_WORD_VALUES.get(words[start]) == 1
            and not _is_clear_punjabi_number_list(text, matches, start)
        ):
            return False

        # The Reference Grammar §5.11 gives non-decimal counting patterns
        # such as ``ਦੋ ਵੀਹਾਂ`` (two twenties), ``ਤਿੰਨ ਵੀਹਾਂ ਤੇ ਦਸ`` (70),
        # ``ਇਕ ਘਟ ਤਿੰਨ ਵੀਹਾਂ`` (59), and ``ਦੋ ਘਟ ਸੌ`` (98). These are outside
        # cardinal normalization, so do not convert just one of their operands.
        # Limit protection to the tokens in the pattern; a prior vigesimal
        # expression must not suppress an independent list item later in the
        # same sentence.
        def joined(left: int, right: int) -> bool:
            gap = text[matches[left].end() : matches[right].start()]
            return cls._is_joinable_gap(gap)

        for index, word in enumerate(words):
            if word == cls._vigesimal_twenty_plural and index > 0:
                if joined(index - 1, index) and cls._is_number_word(words[index - 1]):
                    pattern_end = index + 1
                    if (
                        index + 2 < len(words)
                        and words[index + 1] == "ਤੇ"
                        and joined(index, index + 1)
                        and cls._is_number_word(words[index + 2])
                        and joined(index + 1, index + 2)
                    ):
                        pattern_end = index + 3
                    if start < pattern_end and index - 1 < end:
                        return False

            if (
                word == cls._vigesimal_subtraction
                and index > 0
                and index + 1 < len(words)
                and cls._is_number_word(words[index - 1])
                and cls._is_number_word(words[index + 1])
                and joined(index - 1, index)
                and joined(index, index + 1)
            ):
                pattern_end = index + 2
                right_value = _PUNJABI_WORD_VALUES.get(
                    words[index + 1], _PUNJABI_SCALE_VALUES.get(words[index + 1])
                )
                if (
                    right_value != 100
                    and index + 2 < len(words)
                    and words[index + 2] == cls._vigesimal_twenty_plural
                    and joined(index + 1, index + 2)
                ):
                    pattern_end = index + 3
                if start < pattern_end and index - 1 < end:
                    return False
        if end != start + 1:
            return True
        source_word = matches[start].group()
        if source_word in {"تن", "اٹھ", "ਦੱਸ"}:
            return False
        return source_word != "دس" or (
            len(matches) > 1 and not _is_shahmukhi_tell_context(matches, start)
        )
