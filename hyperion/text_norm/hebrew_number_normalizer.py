"""Modern Hebrew cardinal numbers in the common counting form.

References:
https://www.teachmehebrew.com/numbers-in-hebrew.html
https://hebrewtutor.app/grammar/en/numerals
https://hebrew4christians.com/Grammar/Unit_Eight/Cardinal_Numbers/cardinal_numbers.html
https://www.safa-ivrit.org/dikduk/numbers.php
https://elon.io/grammar/hebrew/numbers/fractions-percent
https://terms.hebrew-academy.org.il/munnah/49100_2/minus
https://support.microsoft.com/he-il/excel/display-numbers-in-scientific-exponential-notation
https://stwww1.weizmann.ac.il/math-rehovot/wp-content/uploads/sites/6/2016/09/RelTb_unit2.pdf

The reverse normalizer supports integers through 1,000,000,000,000 and uses
feminine counting forms as canonical output. It also reads decimal fractions,
negative values, percentages, and explicit Israeli shekel amounts. The forward
normalizer parses sourced cardinal phrases through 99, while preserving
isolated ambiguous units and unsupported construct forms.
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


class HebrewDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Expand supported Hebrew cardinal integer expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 1_000_000_000_000
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _numeric_expression_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}+)"
        r"(?:\.(?P<fraction>\p{Nd}+))?(?P<percent>%|％)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    )
    _currency_amount_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>₪|ILS)\s*(?P<prefix_sign>[+\-−]?)\s*(?P<prefix_amount>"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)|"
        r"(?P<suffix_amount>(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d{1,2})?)\s*(?P<suffix>ILS|ש[\"״׳']ח))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _currency_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:₪\s*[+\-−]?\s*"
        r"\d[\d,.]*|[+\-−]?\d[\d,.]*\s*(?:ILS|ש[\"״׳']ח))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _arithmetic_candidate_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:\.\p{Nd}+)?\s*[+*/×÷]\s*"
        r"[+\-−]?\p{Nd}+(?:\.\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _unsupported_numeric_context_pattern = regex.compile(
        rf"(?:{_currency_candidate_pattern.pattern}|"
        rf"{_arithmetic_candidate_pattern.pattern})",
        flags=_currency_candidate_pattern.flags,
    )
    _units = ("", "אחת", "שתיים", "שלוש", "ארבע", "חמש", "שש", "שבע", "שמונה", "תשע")
    _masculine_units = (
        "",
        "אחד",
        "שניים",
        "שלושה",
        "ארבעה",
        "חמישה",
        "שישה",
        "שבעה",
        "שמונה",
        "תשעה",
    )
    _masculine_teens = (
        "עשרה",
        "אחד עשר",
        "שנים עשר",
        "שלושה עשר",
        "ארבעה עשר",
        "חמישה עשר",
        "שישה עשר",
        "שבעה עשר",
        "שמונה עשר",
        "תשעה עשר",
    )
    _teens = (
        "עשר",
        "אחת עשרה",
        "שתים עשרה",
        "שלוש עשרה",
        "ארבע עשרה",
        "חמש עשרה",
        "שש עשרה",
        "שבע עשרה",
        "שמונה עשרה",
        "תשע עשרה",
    )
    _tens = (
        "",
        "",
        "עשרים",
        "שלושים",
        "ארבעים",
        "חמישים",
        "שישים",
        "שבעים",
        "שמונים",
        "תשעים",
    )
    _hundreds = (
        "",
        "מאה",
        "מאתיים",
        "שלוש מאות",
        "ארבע מאות",
        "חמש מאות",
        "שש מאות",
        "שבע מאות",
        "שמונה מאות",
        "תשע מאות",
    )
    _scales = (
        (1_000_000_000_000, "טריליון", "שני טריליון", "טריליון"),
        (1_000_000_000, "מיליארד", "שני מיליארד", "מיליארד"),
        (1_000_000, "מיליון", "שני מיליון", "מיליון"),
        (1_000, "אלף", "אלפיים", "אלפים"),
    )
    _thousands_construct = (
        "",
        "",
        "",
        "שלושת",
        "ארבעת",
        "חמשת",
        "ששת",
        "שבעת",
        "שמונת",
        "תשעת",
        "עשרת",
    )

    def __call__(self, text: str) -> str:
        """Expand isolated Western or Hebrew-Arabic digit cardinals.

        Args:
            text: Text containing numeric expressions.

        Returns:
            Text with supported cardinal integers written in Hebrew.
        """
        text = text.translate(
            str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
        )
        text = self._replace_ils_amounts(text)
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_signed_decimals_and_percentages(text)
        text = self._number_pattern.sub(self._replace_digits, text)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported forms while passing validated Hebrew numbers."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=cls._unsupported_numeric_context_pattern,
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        currency = cls._currency_amount_pattern.fullmatch(token)
        if currency is not None:
            if currency.group("sign") and currency.group("prefix_sign"):
                return False
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            integer, _, fraction = amount.partition(".")
            if "," in integer:
                groups = integer.split(",")
                if not 1 <= len(groups[0]) <= 3 or any(
                    len(group) != 3 for group in groups[1:]
                ):
                    return False
                integer = "".join(groups)
            return (
                (len(integer) == 1 or not integer.startswith("0"))
                and int(integer) <= cls.max_value
                and len(fraction) <= 2
            )
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        numeric = cls._numeric_expression_pattern.fullmatch(token)
        if numeric is None:
            return False
        integer = numeric.group("integer")
        if len(integer) > 1 and integer.startswith("0"):
            return False
        try:
            value = int("".join(str(unicodedata.decimal(char)) for char in integer))
        except ValueError:
            return False
        return value <= cls.max_value

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Hebrew period-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render a Hebrew scientific literal without evaluating its exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa = self._spell(int(integer_digits or "0"))
        if fraction_digits:
            mantissa += " נקודה " + " ".join(
                self._units[int(digit)] or "אפס" for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "מינוס " + mantissa
        elif sign == "+":
            mantissa = "פלוס " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "מינוס " + exponent
        elif exponent_sign == "+":
            exponent = "פלוס " + exponent
        return f"{mantissa} כפול עשר בחזקת {exponent}"

    def _replace_ils_amounts(self, text: str) -> str:
        """Render explicitly identified Israeli shekel amounts and agorot."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, _, fraction = amount.partition(".")
            if "," in integer:
                groups = integer.split(",")
                if not 1 <= len(groups[0]) <= 3 or any(
                    len(group) != 3 for group in groups[1:]
                ):
                    return match.group()
                integer = "".join(groups)
            if len(integer) > 1 and integer.startswith("0"):
                return match.group()
            value = int(integer)
            if value > self.max_value:
                return match.group()
            cents = int(fraction.ljust(2, "0")) if fraction else 0
            if value == 0:
                words = "אפס שקלים" if cents == 0 else ""
            elif value == 1:
                words = "שקל אחד"
            elif value == 2:
                words = "שני שקלים"
            else:
                words = self._spell_masculine(value) + " שקלים"
            if cents:
                if cents == 1:
                    subunit = "אגורה אחת"
                elif cents == 2:
                    subunit = "שתי אגורות"
                else:
                    subunit = self._spell(cents) + " אגורות"
                words = f"{words} ו{subunit}" if words else subunit
            sign = match.group("sign") or match.group("prefix_sign")
            if sign in {"-", "−"}:
                return "מינוס " + words
            if sign == "+":
                return "פלוס " + words
            return words

        return self._currency_amount_pattern.sub(replace, text)

    def _replace_signed_decimals_and_percentages(self, text: str) -> str:
        """Render decimal, negative, and percentage expressions.

        Decimal digits are read individually after ``נקודה`` to preserve
        written precision. Percentages use masculine numeric agreement and
        the careful ``אחוזים``/``אחוז`` distinction described in the sources.
        """

        def replace(match: regex.Match[str]) -> str:
            integer_text = match.group("integer")
            fraction = match.group("fraction")
            percent = match.group("percent")
            sign = match.group("sign")
            if fraction is None and percent is None and not sign:
                return match.group()
            try:
                integer_digits = "".join(
                    str(unicodedata.decimal(char)) for char in integer_text
                )
                fraction_digits = (
                    "".join(str(unicodedata.decimal(char)) for char in fraction)
                    if fraction is not None
                    else ""
                )
            except ValueError:
                return match.group()
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            value = int(integer_digits)
            if value > self.max_value:
                return match.group()

            if percent:
                if fraction is None and value == 1:
                    words = "אחוז אחד"
                elif fraction is None and value == 2:
                    words = "שני אחוזים"
                else:
                    words = self._spell_masculine(value)
                    if fraction is not None:
                        words += " נקודה " + " ".join(
                            self._units[int(digit)] or "אפס"
                            for digit in fraction_digits
                        )
                    words += " אחוזים" if fraction or 2 <= value <= 10 else " אחוז"
            else:
                words = self._spell(value)
                if fraction is not None:
                    words += " נקודה " + " ".join(
                        self._units[int(digit)] or "אפס" for digit in fraction_digits
                    )
            if sign in {"-", "−"}:
                words = "מינוס " + words
            elif sign == "+":
                words = "פלוס " + words
            return words

        return self._numeric_expression_pattern.sub(replace, text)

    def _spell_masculine(self, value: int) -> str:
        """Render a cardinal with masculine counting forms, for example אחוז."""
        if value == 0:
            return "אפס"
        parts = []
        for scale, singular, dual, plural in self._scales:
            group, value = divmod(value, scale)
            if group:
                parts.append(self._scale_phrase(group, scale, singular, dual, plural))
        if value:
            parts.append(self._under_thousand_masculine(value))
        if len(parts) > 1:
            parts[-1] = "ו" + parts[-1]
        return " ".join(parts)

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        if value == 0:
            return ""
        hundreds, rest = divmod(value, 100)
        parts = [self._hundreds[hundreds]] if hundreds else []
        if rest:
            if rest < 10:
                tail = self._units[rest]
            elif rest < 20:
                tail = self._teens[rest - 10]
            else:
                tens, unit = divmod(rest, 10)
                tail = self._tens[tens]
                if unit:
                    tail += " ו" + self._units[unit]
            if parts and rest < 20:
                tail = "ו" + tail
            parts.append(tail)
        return " ".join(parts)

    def _scale_phrase(
        self, group: int, scale: int, singular: str, dual: str, plural: str
    ) -> str:
        if group == 1:
            return singular
        if group == 2:
            return dual
        if scale == 1_000 and 3 <= group <= 10:
            return f"{self._thousands_construct[group]} {plural}"
        if scale == 1_000:
            return f"{self._under_thousand_masculine(group)} {singular}"
        return f"{self._under_thousand_masculine(group)} {singular}"

    def _under_thousand_masculine(self, value: int) -> str:
        words = self._under_thousand(value)
        remainder = value % 100
        if 10 <= remainder < 20:
            feminine = self._teens[remainder - 10]
            masculine = self._masculine_teens[remainder - 10]
            words = re.sub(rf"{re.escape(feminine)}$", masculine, words)
        elif remainder == 10:
            words = re.sub(r"עשר$", "עשרה", words)
        elif remainder % 10:
            feminine = self._units[remainder % 10]
            masculine = self._masculine_units[remainder % 10]
            words = re.sub(rf"{re.escape(feminine)}$", masculine, words)
        return words

    def _spell(self, value: int) -> str:
        if value == 0:
            return "אפס"
        parts = []
        for scale, singular, dual, plural in self._scales:
            group, value = divmod(value, scale)
            if group:
                parts.append(self._scale_phrase(group, scale, singular, dual, plural))
        if value:
            parts.append(self._under_thousand(value))
        # Hebrew generally places conjunction ו before the final component.
        if len(parts) > 1:
            parts[-1] = "ו" + parts[-1]
        return " ".join(parts)


class HebrewWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Parse independently recognizable Hebrew cardinal phrases through 99.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words converter.
        digits_to_words_normalizer: Paired renderer retained for API compatibility.
        max_value: Largest cardinal value parsed from words.
    """

    digits_to_words_normalizer_class = HebrewDigitsToWordsNumberNormalizer
    max_value = 99
    _units = {
        "אפס": 0,
        "אחד": 1,
        "אחת": 1,
        "שניים": 2,
        "שתיים": 2,
        "שנים": 2,
        "שתים": 2,
        "שלושה": 3,
        "שלוש": 3,
        "ארבעה": 4,
        "ארבע": 4,
        "חמישה": 5,
        "חמש": 5,
        "שישה": 6,
        "שש": 6,
        "שבעה": 7,
        "שבע": 7,
        "שמונה": 8,
        "תשעה": 9,
        "תשע": 9,
        "עשרה": 10,
        "עשר": 10,
    }
    _tens = {
        "עשרים": 20,
        "שלושים": 30,
        "ארבעים": 40,
        "חמישים": 50,
        "שישים": 60,
        "שבעים": 70,
        "שמונים": 80,
        "תשעים": 90,
    }
    _teens = {
        ("אחד", "עשר"): 11,
        ("אחת", "עשרה"): 11,
        ("שניים", "עשר"): 12,
        ("שנים", "עשר"): 12,
        ("שתיים", "עשרה"): 12,
        ("שתים", "עשרה"): 12,
        ("שלושה", "עשר"): 13,
        ("שלוש", "עשרה"): 13,
        ("ארבעה", "עשר"): 14,
        ("ארבע", "עשרה"): 14,
        ("חמישה", "עשר"): 15,
        ("חמש", "עשרה"): 15,
        ("שישה", "עשר"): 16,
        ("שש", "עשרה"): 16,
        ("שבעה", "עשר"): 17,
        ("שבע", "עשרה"): 17,
        ("שמונה", "עשר"): 18,
        ("שמונה", "עשרה"): 18,
        ("תשעה", "עשר"): 19,
        ("תשע", "עשרה"): 19,
    }
    _unsupported_scales = {
        "מאה",
        "מאתיים",
        "מאות",
        "אלף",
        "אלפיים",
        "אלפים",
        "מיליון",
        "מיליונים",
        "מיליארד",
        "מיליארדים",
    }
    # These constructions are outside this parser's cardinal-only scope.
    # Keep the whole phrase unchanged instead of converting a cardinal that
    # participates in an operation, decimal, fraction, percentage, or amount.
    _unsupported_number_prefix_words = frozenset({"מינוס", "פחות", "פלוס"})
    _unsupported_number_context_words = frozenset(
        {
            "ועוד",
            "פחות",
            "מינוס",
            "פלוס",
            "כפול",
            "חלקי",
            "נקודה",
            "פסיק",
            "אחוז",
            "אחוזים",
            "שקל",
            "שקלים",
            "דולר",
            "דולרים",
            "אירו",
            "חצי",
            "חצאים",
            "שליש",
            "שלישים",
            "רבע",
            "רבעים",
            "שמינית",
            "שמיניות",
            "וחצי",
            "ומחצה",
            "ושליש",
            "ושלישים",
            "ורבע",
            "ורבעים",
            "ושמינית",
            "ושמיניות",
            "לחודש",
            "בחודש",
            "בינואר",
            "בפברואר",
            "במרץ",
            "באפריל",
            "במאי",
            "ביוני",
            "ביולי",
            "באוגוסט",
            "בספטמבר",
            "באוקטובר",
            "בנובמבר",
            "בדצמבר",
            "בניסן",
            "באייר",
            "בסיון",
            "בתמוז",
            "באב",
            "באלול",
            "בתשרי",
            "בחשון",
            "בכסלו",
            "בטבת",
            "בשבט",
            "באדר",
        }
    )

    def __init__(self) -> None:
        """Initialize the explicit parser and retain the paired renderer."""
        self.digits_to_words_normalizer = self.digits_to_words_normalizer_class()

    @classmethod
    def _normalize_word(cls, word: str) -> str:
        """Remove optional Hebrew vowel points for lexical lookup."""
        return "".join(
            char
            for char in unicodedata.normalize("NFD", word)
            if unicodedata.category(char) != "Mn"
        )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        """Return whether a token can occur in a supported Hebrew cardinal."""
        if word in cls._units or word in cls._tens or word in cls._unsupported_scales:
            return True
        if word.startswith("ו"):
            return (
                word[1:] in cls._units
                or word[1:] in cls._tens
                or word[1:] in cls._unsupported_scales
            )
        return False

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Hebrew teens, tens, and tens-plus-unit cardinals."""
        if start >= len(words):
            return None
        first = words[start]
        # The conjunction vav is written as a proclitic on the following word.
        # It can therefore precede an independent cardinal (``ושלושה ספרים``)
        # as well as link the final unit inside a compound (``עשרים ואחד``).
        # Keep the proclitic outside the numeric value; _replacement_offsets
        # preserves it in the output.
        if first.startswith("ו") and first[1:] in cls._units | cls._tens:
            first = first[1:]
        if start + 1 < len(words):
            second = words[start + 1]
            teen_value = cls._teens.get((first, second))
            if teen_value is not None:
                return teen_value, start + 2
            if first in cls._tens and second.startswith("ו"):
                unit = cls._units.get(second[1:])
                if unit is not None and 1 <= unit <= 9:
                    return cls._tens[first] + unit, start + 2
        if first in cls._tens:
            return cls._tens[first], start + 1
        if first in cls._units:
            return cls._units[first], start + 1
        return None

    @classmethod
    def _replacement_offsets(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> tuple[int, int]:
        """Preserve an attached conjunction before a parsed cardinal.

        Hebrew vav is a proclitic. When a number begins with it, leave the
        complete original grapheme (including any vowel mark) in place and
        replace only the cardinal word span with digits.
        """
        replace_start, replace_end = super()._replacement_offsets(
            text, matches, start, end
        )
        first_word = cls._normalize_word(matches[start].group())
        if first_word.startswith("ו") and first_word[1:] in cls._units | cls._tens:
            first_grapheme = regex.match(r"\X", matches[start].group())
            if first_grapheme is not None:
                replace_start += first_grapheme.end()
        return replace_start, replace_end

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Require context for ambiguous one-through-nine words.

        Hebrew unit forms can be ordinary words or refer to ``shiva``. A unit
        is accepted when it modifies following text directly; a bare unit or
        one separated from the next word by punctuation is preserved.
        """
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        first = words[start]
        has_conjunctive_vav = first.startswith("ו") and first[1:] in (
            cls._units | cls._tens
        )
        if has_conjunctive_vav and start > 0:
            previous = cls._previous_word_in_sentence(text, matches, start)
            gap = text[matches[start - 1].end() : matches[start].start()]
            # Do not canonicalize one side of an additive/list-like sequence
            # such as ``שלוש ואחד עשר`` as though vav were merely a prefix.
            if (
                previous is not None
                and cls._is_joinable_gap(gap)
                and cls._is_number_word(previous)
            ):
                return False
        first_value = cls._units.get(first, cls._units.get(first[1:], 0))
        if end != start + 1 or first_value not in range(1, 10):
            return True
        if end >= len(matches):
            return False
        gap = text[matches[end - 1].end() : matches[end].start()]
        if not cls._is_joinable_gap(gap):
            return False
        following = cls._normalize_word(matches[end].group())
        if following.startswith("ו"):
            # Vav joins the final component of a Hebrew compound cardinal
            # (``עשרים ואחת``), but after a standalone unit it can also
            # coordinate an independent number (``שלוש וארבע``). This parser
            # does not interpret additive lists or arithmetic, so preserve
            # that ambiguous pair rather than converting only its first item.
            following_number = following[1:]
            if (
                following_number in cls._units
                or following_number in cls._tens
                or following_number in cls._unsupported_scales
            ):
                return False
        return following not in {"של"}
