"""Lithuanian standalone cardinal and numeric-expression normalization.

References:
https://github.com/savoirfairelinux/num2words/blob/master/num2words/lang_LT.py
https://github.com/savoirfairelinux/num2words/blob/master/tests/test_lt.py

Supports nonnegative cardinal integers through 10**33 - 1. The canonical
standalone form is masculine; inflection for an accompanying noun is unknown.
Comma decimals use ``kablelis`` and digitwise fractional readings. Explicit
EUR amounts and integer/decimal percentages have separate noun-agreement rules.
Scientific notation is read compositionally as ``kart dešimt pakelta laipsniu``;
its exponent is spoken as a cardinal, following the cited Lithuanian science
example. Malformed or out-of-range expressions remain unchanged.

Decimal readings: https://lt.wikibooks.org/wiki/Matematika/De%C5%A1imtain%C4%97s_trupmenos
Euro forms: https://kiekis.lt/suma-zodziais
Currency subdivision: https://www.lb.lt/lt/euru-monetos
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


class LithuanianDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell Lithuanian cardinals, decimals, percentages, and EUR amounts.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 10**33 - 1
    _ones = (
        "",
        "vienas",
        "du",
        "trys",
        "keturi",
        "penki",
        "šeši",
        "septyni",
        "aštuoni",
        "devyni",
    )
    _tens = (
        "dešimt",
        "vienuolika",
        "dvylika",
        "trylika",
        "keturiolika",
        "penkiolika",
        "šešiolika",
        "septyniolika",
        "aštuoniolika",
        "devyniolika",
    )
    _twenties = (
        "",
        "",
        "dvidešimt",
        "trisdešimt",
        "keturiasdešimt",
        "penkiasdešimt",
        "šešiasdešimt",
        "septyniasdešimt",
        "aštuoniasdešimt",
        "devyniasdešimt",
    )
    _scales = (
        ("tūkstantis", "tūkstančiai", "tūkstančių"),
        ("milijonas", "milijonai", "milijonų"),
        ("milijardas", "milijardai", "milijardų"),
        ("trilijonas", "trilijonai", "trilijonų"),
        ("kvadrilijonas", "kvadrilijonai", "kvadrilijonų"),
        ("kvintilijonas", "kvintilijonai", "kvintilijonų"),
        ("sikstilijonas", "sikstilijonai", "sikstilijonų"),
        ("septilijonas", "septilijonai", "septilijonų"),
        ("oktilijonas", "oktilijonai", "oktilijonų"),
        ("naintilijonas", "naintilijonai", "naintilijonų"),
    )
    _PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])(?P<sign>[\-−]?)"
        r"(?P<integer>(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+))"
        r"(?:,(?P<fraction>\p{Nd}+))?[ \u00a0\u202f]*%"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})"
    )
    _POSITIVE_EXPRESSION_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])\+"
        r"(?P<expression>(?:(?:EUR|€)\s*)?"
        r"(?:\p{Nd}{1,3}(?:[ \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,\p{Nd}+)?(?:\s*(?:EUR|€|%))?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,:/+\-−]\p{Nd})",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert supported Lithuanian numeric expressions in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported expressions spelled in Lithuanian.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text, r"EUR|€|euras|eurai|eurų"
        )
        text = self._replace_positive_signs(text)
        text, protected = self.protect_unsupported_numbers(
            text, supported_pattern=self._is_supported_numeric_expression
        )
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._replace_euro_amounts(text)
        text = self._replace_percentages(text)
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="kablelis",
            negative_word="minus",
            percent_words="",
            grouping_separators=(" ", "\u00a0", "\u202f"),
            fractional_reading="digits",
            ambiguous_three_digit_fraction=False,
        )
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def _replace_positive_signs(cls, text: str) -> str:
        """Speak explicit positive signs without changing arithmetic sums."""

        def replace(match: regex.Match[str]) -> str:
            expression = match.group("expression")
            prefix = text[: match.start()]
            # A plus following another number is likely a binary addition
            # operator (``2 +3``), not the sign of a standalone value.
            if regex.search(r"\p{Nd}\s*$", prefix) and not regex.search(
                r"\+(?:(?:EUR|€)\s*)?\p{Nd}+(?:,\p{Nd}+)?\s*$",
                prefix,
                flags=regex.IGNORECASE,
            ):
                return match.group()
            if not cls._is_supported_numeric_expression(expression):
                return match.group()
            return f"plius {expression}"

        return cls._POSITIVE_EXPRESSION_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Check whether a complete rich expression has a Lithuanian renderer."""
        scientific = cls._scientific_components(token)
        if scientific is not None:
            _, integer_digits, _, _, _ = scientific
            return not (len(integer_digits) > 1 and integer_digits.startswith("0"))
        if BaseNumberNormalizer._is_supported_euro_amount(
            token,
            max_value=cls.max_value,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
        ):
            return True
        if cls._PERCENT_PATTERN.fullmatch(token):
            match = cls._PERCENT_PATTERN.fullmatch(token)
            if match.group("fraction") and len(match.group("fraction")) > 18:
                return False
            integer = regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
            if len(integer) > len(str(cls.max_value)):
                return False
            try:
                return int(integer) <= cls.max_value
            except ValueError:
                return False
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(",",),
            grouping_separators=(" ", "\u00a0", "\u202f"),
            ambiguous_three_digit_fraction=False,
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Lithuanian comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render supported scientific notation without evaluating its power."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()

        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " kablelis " + " ".join(
                self._spell(int(digit)) for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plius " + mantissa

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plius " + exponent
        return f"{mantissa} kart dešimt pakelta laipsniu {exponent}"

    def _replace_euro_amounts(self, text: str) -> str:
        """Render explicitly marked EUR amounts in Lithuanian forms."""

        def render(value: int, fraction: str | None, negative: bool) -> str:
            words: list[str] = []
            if value or fraction is None or int((fraction + "0")[:2]) == 0:
                words.append(
                    f"{self._spell(value)} {self._currency_form(value, 'euras')}"
                )
            if fraction is not None:
                cents = int((fraction + "0")[:2])
                if cents:
                    unit = self._currency_form(cents, "centas")
                    qualifier = "euro " if not value else ""
                    words.append(f"{self._spell(cents)} {qualifier}{unit}")
            result = " ".join(words)
            return f"minus {result}" if negative else result

        return BaseNumberNormalizer._replace_euro_amounts(
            text,
            render,
            max_value=self.max_value,
            decimal_separator=",",
            grouping_separators=(" ", "\u00a0", "\u202f"),
        )

    @staticmethod
    def _currency_form(value: int, noun: str) -> str:
        """Select the Lithuanian nominative currency form after a cardinal."""
        last_two = value % 100
        last = value % 10
        if 11 <= last_two <= 19 or last == 0:
            ending = "ų"
        elif last == 1:
            ending = "as"
        else:
            ending = "ai"
        return noun[:-2] + ending

    def _replace_percentages(self, text: str) -> str:
        """Render percentages with Lithuanian noun agreement."""

        def replace(match: regex.Match[str]) -> str:
            integer_text = regex.sub(r"[ \u00a0\u202f]", "", match.group("integer"))
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in integer_text
            )
            if len(integer_digits) > 1 and integer_digits.startswith("0"):
                return match.group()
            if len(integer_digits) > len(str(self.max_value)):
                return match.group()
            value = int(integer_digits)
            if value > self.max_value:
                return match.group()
            fraction = match.group("fraction")
            words = self._spell(value)
            if fraction:
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
                if len(fraction_digits) > 18:
                    return match.group()
                words += " kablelis " + " ".join(
                    self._spell(int(digit)) for digit in fraction_digits
                )
                suffix = "procento"
            else:
                suffix = self._currency_form(value, "procentas")
            if match.group("sign"):
                words = "minus " + words
            return f"{words} {suffix}"

        return self._PERCENT_PATTERN.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        token = match.group()
        significant = token.lstrip("0") or "0"
        if len(significant) > len(str(self.max_value)):
            return token
        value = int(significant)
        return self._spell(value) if value <= self.max_value else token

    def _under_thousand(self, value: int) -> str:
        hundreds, remainder = divmod(value, 100)
        words = []
        if hundreds:
            words.extend(
                (self._ones[hundreds], "šimtas" if hundreds == 1 else "šimtai")
            )
        tens, ones = divmod(remainder, 10)
        if tens == 1:
            words.append(self._tens[ones])
        else:
            if tens:
                words.append(self._twenties[tens])
            if ones:
                words.append(self._ones[ones])
        return " ".join(words)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        ones, tens = value % 10, value % 100 // 10
        if tens == 1 or ones == 0:
            return forms[2]
        if ones == 1:
            return forms[0]
        return forms[1]

    def _spell(self, value: int) -> str:
        if value == 0:
            return "nulis"
        groups = []
        chunks = []
        while value:
            chunks.append(value % 1000)
            value //= 1000
        for index in range(len(chunks) - 1, -1, -1):
            chunk = chunks[index]
            if not chunk:
                continue
            words = [self._under_thousand(chunk)]
            if index:
                words.append(self._scale_form(chunk, self._scales[index - 1]))
            groups.append(" ".join(words))
        return " ".join(groups)


class LithuanianWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Lithuanian nominative cardinal phrases to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = LithuanianDigitsToWordsNumberNormalizer
    max_value = LithuanianDigitsToWordsNumberNormalizer.max_value
    _ones = {
        "vienas": 1,
        "viena": 1,
        "du": 2,
        "dvi": 2,
        "trys": 3,
        "keturi": 4,
        "keturios": 4,
        "penki": 5,
        "penkios": 5,
        "šeši": 6,
        "šešios": 6,
        "septyni": 7,
        "septynios": 7,
        "aštuoni": 8,
        "aštuonios": 8,
        "devyni": 9,
        "devynios": 9,
    }
    _teens = {
        "nulis": 0,
        "dešimt": 10,
        "vienuolika": 11,
        "dvylika": 12,
        "trylika": 13,
        "keturiolika": 14,
        "penkiolika": 15,
        "šešiolika": 16,
        "septyniolika": 17,
        "aštuoniolika": 18,
        "devyniolika": 19,
    }
    _tens = {
        "dvidešimt": 20,
        "trisdešimt": 30,
        "keturiasdešimt": 40,
        "penkiasdešimt": 50,
        "šešiasdešimt": 60,
        "septyniasdešimt": 70,
        "aštuoniasdešimt": 80,
        "devyniasdešimt": 90,
    }
    _hundred_words = {"šimtas", "šimtai", "šimtų"}
    _scales = {
        "tūkstantis": (1_000, "one"),
        "tūkstančiai": (1_000, "plural"),
        "tūkstančių": (1_000, "genitive"),
        "milijonas": (1_000_000, "one"),
        "milijonai": (1_000_000, "plural"),
        "milijonų": (1_000_000, "genitive"),
        "milijardas": (1_000_000_000, "one"),
        "milijardai": (1_000_000_000, "plural"),
        "milijardų": (1_000_000_000, "genitive"),
        "trilijonas": (1_000_000_000_000, "one"),
        "trilijonai": (1_000_000_000_000, "plural"),
        "trilijonų": (1_000_000_000_000, "genitive"),
        "kvadrilijonas": (1_000_000_000_000_000, "one"),
        "kvadrilijonai": (1_000_000_000_000_000, "plural"),
        "kvadrilijonų": (1_000_000_000_000_000, "genitive"),
        "kvintilijonas": (1_000_000_000_000_000_000, "one"),
        "kvintilijonai": (1_000_000_000_000_000_000, "plural"),
        "kvintilijonų": (1_000_000_000_000_000_000, "genitive"),
        "sikstilijonas": (1_000_000_000_000_000_000_000, "one"),
        "sikstilijonai": (1_000_000_000_000_000_000_000, "plural"),
        "sikstilijonų": (1_000_000_000_000_000_000_000, "genitive"),
        "septilijonas": (1_000_000_000_000_000_000_000_000, "one"),
        "septilijonai": (1_000_000_000_000_000_000_000_000, "plural"),
        "septilijonų": (1_000_000_000_000_000_000_000_000, "genitive"),
        "oktilijonas": (1_000_000_000_000_000_000_000_000_000, "one"),
        "oktilijonai": (1_000_000_000_000_000_000_000_000_000, "plural"),
        "oktilijonų": (1_000_000_000_000_000_000_000_000_000, "genitive"),
        "naintilijonas": (1_000_000_000_000_000_000_000_000_000_000, "one"),
        "naintilijonai": (1_000_000_000_000_000_000_000_000_000_000, "plural"),
        "naintilijonų": (1_000_000_000_000_000_000_000_000_000_000, "genitive"),
    }
    _number_words = (
        set(_ones) | set(_teens) | set(_tens) | _hundred_words | set(_scales)
    )
    _ambiguous_singletons = {"vienas", "viena"}
    _ordinal_words = {
        "pirmas",
        "pirma",
        "antras",
        "antra",
        "vienuoliktas",
        "vienuolikta",
        "dvyliktas",
        "dvylikta",
        "tryliktas",
        "trylikta",
        "keturioliktas",
        "keturiolikta",
        "penkioliktas",
        "penkiolikta",
        "šešioliktas",
        "šešiolikta",
        "septynioliktas",
        "septyniolikta",
        "aštuonioliktas",
        "aštuoniolikta",
        "devynioliktas",
        "devyniolikta",
        "trečias",
        "trečia",
        "ketvirtas",
        "ketvirta",
        "penktas",
        "penkta",
        "šeštas",
        "šešta",
        "septintas",
        "septinta",
        "aštuntas",
        "aštunta",
        "devintas",
        "devinta",
        "dešimtas",
        "dešimta",
        "dvidešimtas",
        "dvidešimta",
        "trisdešimtas",
        "keturiasdešimtas",
        "penkiasdešimtas",
        "šešiasdešimtas",
        "septyniasdešimtas",
        "aštuoniasdešimtas",
        "devyniasdešimtas",
        "šimtasis",
        "tūkstantasis",
        "milijonasis",
        "milijardasis",
    }
    # Ordinals inflect like adjectives. These stems and endings cover the
    # common case forms used in dates and years (e.g. ``pirmąją`` and
    # ``šeštų``), so a preceding cardinal is not normalized by itself.
    _ordinal_stems = {
        (
            word[:-4]
            if word.endswith("asis")
            else (
                word[:-3]
                if word.endswith("ias")
                else (
                    word[:-2]
                    if word.endswith("ia")
                    else (
                        word[:-2]
                        if word.endswith("as")
                        else word[:-1] if word.endswith("a") else word
                    )
                )
            )
        )
        for word in _ordinal_words
    }
    _ordinal_case_endings = frozenset(
        {
            "o",
            "am",
            "ą",
            "u",
            "ame",
            "ojo",
            "ajam",
            "ąjį",
            "uoju",
            "ajame",
            "i",
            "ų",
            "iems",
            "us",
            "ais",
            "uose",
            "ųjų",
            "iesiems",
            "uosius",
            "aisiais",
            "uosiuose",
            "os",
            "ai",
            "a",
            "oje",
            "oji",
            "osios",
            "ajai",
            "ąją",
            "ią",
            "iame",
            "ąjame",
            "ąsias",
            "omis",
            "ose",
            "osiomis",
        }
    )
    _month_words = {
        "sausis",
        "vasaris",
        "kovas",
        "balandis",
        "gegužė",
        "birželis",
        "liepa",
        "rugpjūtis",
        "rugsėjis",
        "spalis",
        "lapkritis",
        "gruodis",
        "sausio",
        "vasario",
        "kovo",
        "balandžio",
        "gegužės",
        "birželio",
        "liepos",
        "rugpjūčio",
        "rugsėjo",
        "spalio",
        "lapkričio",
        "gruodžio",
    }
    _currency_words = {
        "litas",
        "litai",
        "litų",
        "euras",
        "eurai",
        "eurų",
        "doleris",
        "doleriai",
        "dolerių",
        "rublis",
        "rubliai",
        "rublių",
    }
    _percent_words = {"procentas", "procentai", "procentų"}
    _fraction_words = {"pusė", "trečdalis", "ketvirtis", "penktadalis"}
    _fraction_words |= {"trečdaliai", "ketvirtadaliai", "penktadaliai"}
    _inflected_number_forms = {
        "vieną",
        "vieno",
        "vienai",
        "vienos",
        "vienam",
        "vienu",
        "dviejų",
        "dviem",
        "tris",
        "trijų",
        "trims",
        "trimis",
        "keturių",
        "keturiems",
        "keturioms",
        "keturias",
        "keturiais",
        "keturiomis",
        "penkių",
        "šešių",
        "septynių",
        "aštuonių",
        "devynių",
    }
    _decimal_words = {"kablelis"}
    _multiplicative_words = {"kartą", "kartu", "kartus", "kartų"}
    _date_time_words = {
        "metai",
        "metų",
        "valanda",
        "valandą",
        "valandų",
        "valandos",
        "valandomis",
        "minutė",
        "minutę",
        "minučių",
        "minutės",
        "minutėmis",
        "sekundė",
        "sekundę",
        "sekundžių",
        "sekundės",
        "sekundėmis",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _parse_under_hundred(cls, words: list[str], start: int, end: int) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            word = words[start]
            return cls._ones.get(word, cls._teens.get(word, cls._tens.get(word)))
        if (
            end - start == 2
            and words[start] in cls._tens
            and words[start + 1] in cls._ones
        ):
            return cls._tens[words[start]] + cls._ones[words[start + 1]]
        return None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int
    ) -> int | None:
        if start >= end:
            return None
        if words[start] == "šimtas":
            hundred, remainder_start = 100, start + 1
        elif (
            start + 1 < end
            and words[start] in cls._ones
            and words[start + 1] in cls._hundred_words
        ):
            coefficient = cls._ones[words[start]]
            form = words[start + 1]
            if (coefficient == 1 and form != "šimtas") or (
                coefficient > 1 and form != "šimtai"
            ):
                return None
            hundred, remainder_start = coefficient * 100, start + 2
        elif words[start] in cls._hundred_words:
            return None
        else:
            return cls._parse_under_hundred(words, start, end)

        if remainder_start == end:
            return hundred
        remainder = cls._parse_under_hundred(words, remainder_start, end)
        return None if remainder is None or remainder == 0 else hundred + remainder

    @staticmethod
    def _scale_form(value: int) -> str:
        ones, last_two = value % 10, value % 100
        if 11 <= last_two <= 19 or ones == 0:
            return "genitive"
        return "one" if ones == 1 else "plural"

    @classmethod
    def _parse_cardinal(cls, words: list[str], start: int, end: int) -> int | None:
        markers = [index for index in range(start, end) if words[index] in cls._scales]
        if not markers:
            return cls._parse_under_thousand(words, start, end)

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        for marker in markers:
            scale, form = cls._scales[words[marker]]
            if scale >= previous_scale:
                return None
            coefficient = (
                1
                if marker == cursor and form == "one"
                else cls._parse_under_thousand(words, cursor, marker)
            )
            if coefficient is None or coefficient == 0:
                return None
            if form != cls._scale_form(coefficient):
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale

        if cursor < end:
            remainder = cls._parse_under_thousand(words, cursor, end)
            if remainder is None or remainder == 0:
                return None
            total += remainder
        return total if total <= cls.max_value else None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        stop = start
        while stop < len(words) and cls._is_number_word(words[stop]):
            stop += 1
        for end in range(stop, start, -1):
            value = cls._parse_cardinal(words, start, end)
            if value is not None:
                return value, end
        return None

    @classmethod
    def _is_inflected_ordinal(cls, word: str) -> bool:
        """Return whether a token is a common inflected ordinal form."""
        return any(
            word == stem + ending
            for stem in cls._ordinal_stems
            for ending in cls._ordinal_case_endings
        )

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        previous = cls._previous_word_in_sentence(text, matches, start)
        if previous is not None:
            if previous in {"minus", "plius"}:
                return False
            if (
                start >= 2
                and previous == "ir"
                and cls._tokens_share_sentence(text, matches, start - 2, start - 1)
                and cls._normalize_word(matches[start - 2].group())
                in cls._currency_words | cls._percent_words
            ):
                return False
        following = cls._following_word_in_sentence(text, matches, end)
        if following is not None:
            if following in (
                cls._ordinal_words
                | cls._month_words
                | cls._currency_words
                | cls._percent_words
                | cls._fraction_words
                | cls._date_time_words
                | cls._inflected_number_forms
                | cls._decimal_words
                | cls._multiplicative_words
            ) or cls._is_inflected_ordinal(following):
                return False
        if previous in cls._decimal_words:
            return False
        if (
            end - start == 1
            and cls._normalize_word(matches[start].group()) in cls._ambiguous_singletons
        ):
            return False
        return True
