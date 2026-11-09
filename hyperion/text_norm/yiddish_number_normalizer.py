"""Yiddish numeric normalization using independently attested grammar.

References:
https://yiddishpop.com/en/kapitl5/lektsye5/nokhprotim
https://grammaire2.yiddish.paris/adjectifs-numeraux/
https://leagueforyiddish.org/en/vfdv/numbersandcounting/
https://www.omniglot.com/language/numbers/yiddish.htm
https://dictionary.dovidkatz.net/
https://unicode.org/cldr/charts/49/summary/yi.html
https://col.org.il/files/uploads/original/2018/11/15419452375be837955da35566405.pdf
https://www.leskoff.com/s02844-0
https://theswissbay.ch/pdf/Books/Linguistics/Mega%20linguistics%20pack/Indo-European/Germanic/Yiddish%20-%20A%20Survey%20and%20Grammar%20%28Birnbaum%29.pdf
https://www.iddish.co.il/LessonShow.aspx?id=96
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

_YIDDISH_FORMS = {
    0: "נול",
    1: "אײנס",
    2: "צװײ",
    3: "דרײַ",
    4: "פֿיר",
    5: "פֿינף",
    6: "זעקס",
    7: "זיבן",
    8: "אכט",
    9: "נײַן",
    10: "צען",
    11: "עלף",
    12: "צוועלף",
    13: "דרײַצן",
    14: "פערצן",
    15: "פופצן",
    16: "זעכצן",
    17: "זיבעצן",
    18: "אַכצן",
    19: "נײַנצן",
    20: "צוואַנציק",
    21: "איין און צוואנציק",
    22: "צוויי און צוואנציק",
    23: "דרײַ און צוואנציק",
    24: "פֿיר און צוואנציק",
    25: "פֿינף און צוואנציק",
    26: "זעקס און צוואנציק",
    27: "זיבן און צוואנציק",
    28: "אכט און צוואנציק",
    29: "נײַן און צוואנציק",
    30: "דרײַסיק",
    40: "פערציק",
    50: "פופציק",
    60: "זעכציק",
    70: "זיבעציק",
    80: "אַכציק",
    90: "נײַנציק",
    100: "הונדערט",
    200: "צװײ הונדערט",
    300: "דרײַ הונדערט",
    1_000: "טויזנט",
    10_000: "צען טויזנט",
    100_000: "הונדערט טויזנט",
    1_000_000: "מיליאָן",
    1_000_000_000: "ביליאָן",
    1_000_000_000_000: "טריליאָן",
}

_YIDDISH_UNIT_VALUES = {
    "איין": 1,
    "אײן": 1,
    "אײנס": 1,
    "צװײ": 2,
    "צוויי": 2,
    "דרײַ": 3,
    "דריי": 3,
    "פֿיר": 4,
    "פיר": 4,
    "פֿינף": 5,
    "פינף": 5,
    "זעקס": 6,
    "זיבן": 7,
    "אכט": 8,
    "אַכט": 8,
    "נײַן": 9,
    "ניין": 9,
}
_YIDDISH_TENS_VALUES = {
    "צוואַנציק": 20,
    "צוואנציק": 20,
    "צװאַנציק": 20,
    "דרײַסיק": 30,
    "פערציק": 40,
    "פֿערציק": 40,
    "פופציק": 50,
    "פֿופֿציק": 50,
    "זעכציק": 60,
    "זיבעציק": 70,
    "אַכציק": 80,
    "אכטציק": 80,
    "נײַנציק": 90,
    "ניינציק": 90,
}
_YIDDISH_SCALES = {
    "הונדערט": 100,
    "טויזנט": 1_000,
    "טױזנט": 1_000,
    "מיליאָן": 1_000_000,
    "מיליאָנען": 1_000_000,
}
_YIDDISH_PLURAL_SCALES = {"מיליאָנען"}
_YIDDISH_ATOMIC_ALIASES = {
    "צװעלף": 12,
}


class YiddishDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported numeric expressions in Hebrew-script Yiddish.

    Composed values are rendered through 999,999,999,999 from documented
    unit-before-tens, hundred, thousand, million, and billion patterns.
    Trillion remains supported at its sourced standalone anchor.

    Signed decimals and percentages use the sourced ``פּונקט``, ``מינוס``,
    ``פּלוס``, and ``פּראָצענט`` forms. Fractional digits are spoken
    individually to retain written precision. Decimal fractions are supported
    to 18 digits. Scientific notation is preserved unchanged: Birnbaum's
    grammar §110(f) and a Yiddish math lesson attest ``מאָל`` for
    multiplication, but the sources reviewed do not establish a reliable
    spoken exponent construction. The multiplication term alone is not enough
    to safely render a complete scientific expression.

    Explicit masculine nominative and accusative ordinal suffixes are
    supported for values 1–2,587, including sourced hundred and thousand
    compositions. Other ordinal inflections and larger values remain unchanged
    because they require grammatical context or composition rules beyond the
    independently validated range.

    Explicit USD/US$, CAD/CA$, and EUR/€ amounts with up to two decimal places
    use the sourced cent construction. CHF amounts also support up to two
    decimal places using the Yiddish Swiss guide's ``ראפן`` minor-unit form.
    Whole CAD, EUR, CHF, RUB, GBP, and ILS amounts are also supported. CAD
    accepts the unambiguous ``CAD`` code and ``CA$`` symbol. ILS accepts
    ``ILS``, ``NIS``, and ``₪`` markers and up to two fractional digits, using
    the Israeli Hebrew minor-unit loanwords ``אגורה``/``אגורות`` as an
    explicitly documented Israeli Yiddish scoring convention. Bare ``$`` and
    ``£`` remain unchanged; currency is never inferred from Yiddish text alone.

    Attributes:
        max_value: Largest supported value, including standalone anchors.
    """

    max_value = 1_000_000_000_000
    _forms = _YIDDISH_FORMS
    # Only explicit ISO codes and qualified currency symbols are accepted. A
    # bare ``$`` is ambiguous across the countries where Yiddish is used.
    # Currency words follow sourced Yiddish noun forms; USD's one/other forms
    # follow CLDR.
    _CURRENCY_NUMBER = r"\p{Nd}+(?:,\p{Nd}{3})*(?:\.\p{Nd}{1,18})?"
    _CURRENCY_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+])"
        r"(?P<sign_before>[+\-−]?)(?:"
        r"(?P<prefix>USD|US\$|CAD|CA\$|EUR|€|CHF|RUB|GBP|ILS|NIS|₪)\s*"
        rf"(?P<sign_after>[+\-−]?)\s*(?P<prefix_value>{_CURRENCY_NUMBER})|"
        rf"(?P<suffix_value>{_CURRENCY_NUMBER})\s*(?P<suffix>USD|US\$|CAD|CA\$|EUR|€|CHF|RUB|GBP|ILS|NIS|₪))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰٪؉؊]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _decimal_percent_pattern = regex.compile(
        BaseNumberNormalizer._decimal_percent_expression_pattern(
            (".",)
        ).pattern.replace(r"(?P<sign>[\-−]?)", r"(?P<sign>[+\-−]?)")
    )
    _ordinal_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}/:+\-−])"
        r"(?P<value>\p{Nd}+)(?P<suffix>סטן|סטער|טן|טער)"
        r"(?![\p{L}\p{M}\p{N}])"
    )
    _ordinal_units_and_teens = {
        1: "ערשטער",
        2: "צווייטער",
        3: "דריטער",
        4: "פֿערטער",
        5: "פֿינפֿטער",
        6: "זעקסטער",
        7: "זיבעטער",
        8: "אַכטער",
        9: "נײַנטער",
        10: "צענטער",
        11: "עלפֿטער",
        12: "צוועלפֿטער",
        13: "דרײַצנטער",
        14: "פֿערצנטער",
        15: "פֿופֿצנטער",
        16: "זעכצנטער",
        17: "זיבעצנטער",
        18: "אַכצנטער",
        19: "נײַנצנטער",
    }

    def __call__(self, text: str) -> str:
        """Expand sourced cardinals, decimal values, negatives, and percents.

        Args:
            text: Yiddish text containing integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Yiddish.
        """
        text = self._ordinal_pattern.sub(self._replace_ordinal, text)
        text, protected = self.protect_unsupported_numbers(text)
        text = self._decimal_percent_pattern.sub(self._replace_decimal_percent, text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace,
            text,
        )
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_ordinal(cls, match: regex.Match[str]) -> str:
        """Render sourced masculine ordinal notation through 2,587."""
        digits = match.group("value")
        if len(digits) > 1 and unicodedata.decimal(digits[0]) == 0:
            return match.group()
        value = int("".join(str(unicodedata.decimal(char)) for char in digits))
        suffix = match.group("suffix")
        if not 1 <= value <= 2_587:
            return match.group()
        last_two = value % 100
        uses_stem_ordinal = value > 19 and (last_two == 0 or last_two >= 20)
        nominative_suffix = "סטער" if uses_stem_ordinal else "טער"
        accusative_suffix = "סטן" if uses_stem_ordinal else "טן"
        if suffix not in {nominative_suffix, accusative_suffix}:
            return match.group()
        if value <= 19:
            ordinal = cls._ordinal_units_and_teens[value]
            return ordinal if suffix == nominative_suffix else ordinal[:-2] + "ן"
        if last_two == 0:
            cardinal = cls._spell_number(value)
            if cardinal is None:
                return match.group()
            ordinal = cardinal + "סטער"
            return ordinal if suffix == nominative_suffix else ordinal[:-2] + "ן"
        prefix_value = value - last_two if last_two <= 19 else value // 100 * 100
        prefix_words = cls._spell_number(prefix_value) if prefix_value else ""
        if prefix_value and prefix_words is None:
            return match.group()
        if last_two <= 19:
            ordinal_last = cls._ordinal_units_and_teens[last_two]
            ordinal_tail = ordinal_last
        else:
            tens = last_two // 10 * 10
            unit = last_two % 10
            tens_words = cls._spell_number(tens)
            if tens_words is None:
                return match.group()
            ordinal_tens = tens_words + "סטער"
            if unit == 0:
                ordinal_tail = ordinal_tens
            else:
                unit_words = "איין" if unit == 1 else cls._spell_number(unit)
                if unit_words is None:
                    return match.group()
                ordinal_tail = f"{unit_words} און {ordinal_tens}"
        ordinal = " ".join(part for part in (prefix_words, ordinal_tail) if part)
        return ordinal if suffix == nominative_suffix else ordinal[:-2] + "ן"

    @classmethod
    def _replace_currency_amounts(cls, text: str) -> str:
        """Expand validated CAD, USD, EUR, CHF, RUB, GBP, and ILS amounts.

        Currency names and noun-number behavior are independently attested in
        the Yiddish grammar; CLDR supplies the qualified USD name and its
        one/other forms. USD decimal amounts use an independently attested
        dollar-and-cents construction. CAD accepts explicit ``CAD`` and
        ``CA$`` markers and uses the Yiddish word for cents for up to two
        decimal places. EUR uses the grammar's plural euro form and the
        dictionary's invariant cent form. Decimal amounts for other
        currencies, and amounts with more than two fractional digits, remain
        unchanged because their Yiddish minor-unit constructions are not
        validated.
        Ambiguous currency symbols and precision above 18 decimal places remain
        unchanged.
        """

        def replace(match: regex.Match[str]) -> str:
            sign_before = match.group("sign_before") or ""
            sign_after = match.group("sign_after") or ""
            if sign_before and sign_after:
                return match.group()
            amount = match.group("prefix_value") or match.group("suffix_value")
            integer_digits, decimal_mark, fraction_digits = amount.partition(".")
            integer_digits = integer_digits.replace(",", "")
            value = int(
                "".join(str(unicodedata.decimal(char)) for char in integer_digits)
            )
            number_words = cls._spell_number(value)
            if (
                len(integer_digits) > 1 and integer_digits.startswith("0")
            ) or number_words is None:
                return match.group()
            currency = (match.group("prefix") or match.group("suffix")).upper()
            if currency == "US$":
                currency = "USD"
            if currency == "CA$":
                currency = "CAD"
            if currency == "€":
                currency = "EUR"
            if currency in {"NIS", "₪"}:
                currency = "ILS"
            if decimal_mark and (
                len(fraction_digits) > 2
                or currency not in {"USD", "CAD", "EUR", "CHF", "ILS"}
            ):
                return match.group()
            cents = 0
            if decimal_mark:
                normalized_fraction = "".join(
                    str(unicodedata.decimal(char)) for char in fraction_digits
                )
                cents = int(normalized_fraction.ljust(2, "0"))
                if cents and cls._spell_number(cents) is None:
                    return match.group()
            if currency == "USD":
                number = "איין" if value == 1 else number_words
                unit = "אמעריקאנער דאלאר" if value == 1 else "אמעריקאנער דאלארן"
            elif currency == "CAD":
                number = "איין" if value == 1 else number_words
                unit = "קאַנאַדישער דאָלאַר" if value == 1 else "קאַנאַדישע דאָלאַר"
            elif currency == "EUR":
                number = "איין" if value == 1 else number_words
                unit = "אייראָ" if value == 1 else "אייראָס"
            elif currency == "CHF":
                number = "איין" if value == 1 else number_words
                unit = "פֿראַנק"
            elif currency == "RUB":
                number = "איין" if value == 1 else number_words
                unit = "רובל"
            elif currency == "ILS":
                number = "איין" if value == 1 else number_words
                unit = "שקל" if value == 1 else "שקלים"
            else:  # GBP
                number = "איין" if value == 1 else number_words
                unit = "פֿונט שטערלינג"
            words = f"{number} {unit}"
            if decimal_mark and cents:
                cents_words = cls._spell_number(cents)
                if currency == "ILS":
                    cents_words = "איין" if cents == 1 else cents_words
                    minor_unit = "אגורה" if cents == 1 else "אגורות"
                else:
                    minor_unit = "ראפן" if currency == "CHF" else "סענט"
                if value == 0:
                    words = f"{cents_words} {minor_unit}"
                else:
                    words += f" און {cents_words} {minor_unit}"
            sign = sign_before or sign_after
            if sign in {"-", "−"}:
                words = "מינוס " + words
            elif sign == "+":
                words = "פּלוס " + words
            return words

        return cls._CURRENCY_AMOUNT_PATTERN.sub(replace, text)

    @classmethod
    def _spell_number(cls, value: int) -> str | None:
        """Render attested Yiddish cardinals with sourced scale composition.

        YiddishPOP documents unit-before-tens order, hundreds and thousands,
        and composed million values through 27,687,812. League for Yiddish
        documents composition with hundred/thousand/million/billion and notes
        that large-number coefficients usually omit a particle. These scale
        patterns support composition through 999,999,999,999; trillion remains
        supported only at its sourced standalone anchor.
        """
        if value in cls._forms and (value >= 1_000_000_000 or value < 30):
            return cls._forms[value]
        if value < 0 or value > 999_999_999_999:
            return cls._forms.get(value)
        if value in cls._forms:
            return cls._forms[value]

        def under_hundred(number: int) -> str:
            if number in cls._forms:
                return cls._forms[number]
            tens = number // 10 * 10
            ones = number % 10
            one_word = "איין" if ones == 1 else cls._forms[ones]
            return f"{one_word} און {cls._forms[tens]}"

        def under_thousand(number: int) -> str:
            if number < 100:
                return under_hundred(number)
            hundreds, remainder = divmod(number, 100)
            head = "הונדערט" if hundreds == 1 else f"{cls._forms[hundreds]} הונדערט"
            if remainder:
                head += " " + under_hundred(remainder)
            return head

        if value == 0:
            return cls._forms[0]

        parts = []
        billion_group, remainder = divmod(value, 1_000_000_000)
        if billion_group:
            parts.append(
                "ביליאָן"
                if billion_group == 1
                else f"{under_thousand(billion_group)} ביליאָן"
            )
        million_group, remainder = divmod(remainder, 1_000_000)
        if million_group:
            if million_group == 1:
                parts.append("אַ מיליאָן")
            else:
                parts.append(f"{under_thousand(million_group)} מיליאָן")
        thousand_group, remainder = divmod(remainder, 1_000)
        if thousand_group:
            parts.append(
                "טויזנט"
                if thousand_group == 1
                else f"{under_thousand(thousand_group)} טויזנט"
            )
        if remainder:
            parts.append(under_thousand(remainder))
        return " ".join(parts)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check that each part has an independently sourced Yiddish form."""
        match = cls._decimal_percent_pattern.fullmatch(token)
        if match is None:
            return False
        integer = "".join(
            str(unicodedata.decimal(char)) for char in match.group("integer")
        )
        if len(integer) > 1 and integer.startswith("0"):
            return False
        value = int(integer)
        if cls._spell_number(value) is None:
            return False
        fraction = match.group("fraction")
        return fraction is None or len(fraction) <= 18

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve numeric symbols unless the Yiddish renderer supports them."""
        text = cls._replace_currency_amounts(text)
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text, supported_pattern=cls._is_supported_numeric_expression
        )

    def _replace_decimal_percent(self, match: regex.Match[str]) -> str:
        """Render a Yiddish decimal, signed value, or percentage."""
        original = match.group()
        if not self._is_supported_numeric_expression(original):
            return original
        integer = int(
            "".join(str(unicodedata.decimal(char)) for char in match.group("integer"))
        )
        words = self._spell_number(integer)
        if words is None:
            return original
        fraction = match.group("fraction")
        if fraction is not None:
            # Omniglot explicitly gives ``נישט`` for the zero fractional digit
            # in 0.0; use that form digitwise to retain written precision.
            fractional_words = [
                (
                    "נישט"
                    if unicodedata.decimal(char) == 0
                    else self._forms[unicodedata.decimal(char)]
                )
                for char in fraction
            ]
            words += " פּונקט " + " ".join(fractional_words)
        if match.group("percent") is not None:
            words += " פּראָצענט"
        if match.group("sign") in {"-", "−"}:
            words = "מינוס " + words
        elif match.group("sign") == "+":
            words = "פּלוס " + words
        return words

    def _replace(self, match: re.Match[str]) -> str:
        digits = match.group()
        if len(digits) > 1 and unicodedata.decimal(digits[0]) == 0:
            return digits
        value = int("".join(str(unicodedata.decimal(char)) for char in digits))
        return self._spell_number(value) or match.group()


class YiddishWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Yiddish cardinal constructions to digits.

    The parser applies the independently documented unit-before-tens order,
    hundred and thousand composition, and million scale. Billion and trillion
    support remains limited to the explicitly attested standalone anchors.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words renderer.
        max_value: Largest accepted cardinal integer, including listed anchors.
    """

    digits_to_words_normalizer_class = YiddishDigitsToWordsNumberNormalizer
    _zero_words = frozenset({"נול"})
    max_value = YiddishDigitsToWordsNumberNormalizer.max_value
    _phrases = {
        tuple(
            unicodedata.normalize("NFKC", word).casefold() for word in phrase.split()
        ): value
        for value, phrase in _YIDDISH_FORMS.items()
    }
    _phrases.update(
        {
            (unicodedata.normalize("NFKC", word).casefold(),): value
            for word, value in _YIDDISH_ATOMIC_ALIASES.items()
        }
    )
    _unit_values = {
        unicodedata.normalize("NFKC", word).casefold(): value
        for word, value in _YIDDISH_UNIT_VALUES.items()
    }
    _tens_values = {
        unicodedata.normalize("NFKC", word).casefold(): value
        for word, value in _YIDDISH_TENS_VALUES.items()
    }
    _scale_values = {
        unicodedata.normalize("NFKC", word).casefold(): value
        for word, value in _YIDDISH_SCALES.items()
    }
    _plural_scale_words = {
        unicodedata.normalize("NFKC", word).casefold()
        for word in _YIDDISH_PLURAL_SCALES
    }
    _number_words = (
        {word for phrase in _phrases for word in phrase}
        | set(_unit_values)
        | set(_tens_values)
        | set(_scale_values)
        | {"אַ", "א", "מיליאַרד"}
    ) - {"און"}
    _unsupported_context_words = {"פּונקט", "האַלב", "פּראָצענט", "דאָלאַר"}

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        return unicodedata.normalize("NFKC", word).casefold()

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words or word in cls._unsupported_context_words

    @classmethod
    def _is_number_linker(cls, word: str) -> bool:
        return word == "און"

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words) or words[start] in cls._unsupported_context_words:
            return None
        # Do not search every later token in a sentence for a phrase ending.
        # Ordinary intervening text cannot be part of a Yiddish cardinal; only
        # numeral vocabulary, the conjunction און, and known unsupported
        # numeric markers can continue this candidate expression.
        phrase_end = start
        while phrase_end < len(words) and (
            cls._is_number_word(words[phrase_end])
            or cls._is_number_linker(words[phrase_end])
        ):
            phrase_end += 1
        for end in range(phrase_end, start, -1):
            phrase = tuple(words[start:end])
            value = cls._phrases.get(phrase)
            if value is None:
                value = cls._parse_composed_phrase(phrase)
            if value is not None:
                if end < len(words) and words[end] in cls._unsupported_context_words:
                    return None
                return value, end
        return None

    @classmethod
    def _parse_under_hundred(cls, words: tuple[str, ...]) -> int | None:
        if len(words) == 1:
            value = cls._phrases.get(words)
            if value is not None and value < 100:
                return value
            if words[0] in cls._unit_values:
                return cls._unit_values[words[0]]
            if words[0] in cls._tens_values:
                return cls._tens_values[words[0]]
            return None
        if len(words) == 3 and words[1] == "און":
            unit = cls._unit_values.get(words[0])
            tens = cls._tens_values.get(words[2])
            if unit is not None and tens is not None:
                return tens + unit
        return None

    @classmethod
    def _parse_under_thousand(cls, words: tuple[str, ...]) -> int | None:
        direct = cls._parse_under_hundred(words)
        if direct is not None:
            return direct
        try:
            marker = words.index("הונדערט")
        except ValueError:
            return None
        coefficient = 1 if marker == 0 else cls._parse_under_hundred(words[:marker])
        if coefficient is None or not 1 <= coefficient <= 9:
            return None
        remainder = words[marker + 1 :]
        if remainder and remainder[0] == "און":
            remainder = remainder[1:]
            if len(remainder) != 1 or cls._unit_values.get(remainder[0]) is None:
                return None
        if not remainder:
            return coefficient * 100
        value = cls._parse_under_hundred(remainder)
        if value is None or value == 0:
            return None
        return coefficient * 100 + value

    @classmethod
    def _parse_composed_phrase(cls, words: tuple[str, ...]) -> int | None:
        if words in {("אַ", "מיליאָן"), ("א", "מיליאָן")}:
            return 1_000_000
        if words in {("אַ", "מיליאַרד"), ("א", "מיליאַרד")}:
            return 1_000_000_000

        total = 0
        group_start = 0
        previous_scale = cls.max_value + 1
        found_scale = False
        for marker, word in enumerate(words):
            scale = cls._scale_values.get(word)
            if scale is None or scale == 100:
                continue
            if scale >= previous_scale:
                return None
            coefficient = (
                1
                if marker == group_start
                else cls._parse_under_thousand(words[group_start:marker])
            )
            if coefficient is None or coefficient == 0:
                return None
            if word in cls._plural_scale_words and coefficient == 1:
                # The sourced grammar distinguishes ``אַ מיליאָן`` (one
                # million) from ``צוויי מיליאָנען`` (two million).
                return None
            total += coefficient * scale
            group_start = marker + 1
            previous_scale = scale
            found_scale = True
            if group_start < len(words) and words[group_start] == "און":
                remainder = words[group_start + 1 :]
                if (
                    len(remainder) == 1
                    and cls._unit_values.get(remainder[0]) is not None
                ):
                    group_start += 1

        if group_start < len(words):
            remainder = cls._parse_under_thousand(words[group_start:])
            if remainder is None:
                return None
            total += remainder
        elif not found_scale:
            return None
        return total if total <= cls.max_value else None
