"""Czech cardinal integers, decimals, percentages, koruna, and scientific forms.

References:
https://jakobson.korpus.cz/~rosen/public/GGG/Czech_essent_grammar.pdf
https://www.czechonline.org/upload/Downloads/files/table/19/item/28/50/g-10-cislovky-zakladni.pdf?v=1691417256
https://km.aifb.kit.edu/projects/numbers/web/n21597
https://support.microsoft.com/cs-cz/office/zobrazen%C3%AD-%C4%8D%C3%ADsel-ve-v%C4%9Bdeck%C3%A9m-exponenci%C3%A1ln%C3%ADm-z%C3%A1pisu-f85a96c0-18a1-4249-81c3-e934cd2aae25
https://www.cnb.cz/cs/verejnost/servis-pro-media/autorske-clanky-rozhovory-s-predstaviteli-cnb/Konec-halerove-historie-00001
https://www.cjv.muni.cz/media/3408160/czkey_01_lekce_cestina-pro-preziti.pdf
https://uat.slovnikcestiny.cz/heslo/hal%C3%A9%C5%99/0/heslo/halenka/0/heslo/hal%C3%A9%C5%99/0/32091

Supports cardinal integers through 999,999,999,999, comma decimals, signed
values, percentages, and explicitly marked CZK/``Kč`` amounts with up to two
haléř digits. Currency agreement follows the Czech number forms ``jedna
koruna``, ``dvě koruny``, and ``pět korun``. Haléř amounts are retained for
accounting and electronic payments; the Czech National Bank records the 100:1
subdivision and the withdrawal of haléř coins from circulation. Scientific
notation uses a technical ``na exponent`` construction without evaluating the
exponent; currency-attached scientific expressions remain unchanged.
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


class CzechDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Czech numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer.
    """

    max_value = 999_999_999_999
    _ones = (
        "nula",
        "jedna",
        "dva",
        "tři",
        "čtyři",
        "pět",
        "šest",
        "sedm",
        "osm",
        "devět",
    )
    _teens = (
        "deset",
        "jedenáct",
        "dvanáct",
        "třináct",
        "čtrnáct",
        "patnáct",
        "šestnáct",
        "sedmnáct",
        "osmnáct",
        "devatenáct",
    )
    _tens = (
        "",
        "",
        "dvacet",
        "třicet",
        "čtyřicet",
        "padesát",
        "šedesát",
        "sedmdesát",
        "osmdesát",
        "devadesát",
    )
    _hundreds = (
        "",
        "sto",
        "dvě stě",
        "tři sta",
        "čtyři sta",
        "pět set",
        "šest set",
        "sedm set",
        "osm set",
        "devět set",
    )

    def __call__(self, text: str) -> str:
        """Convert supported Czech integers and marked numeric expressions.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported numeric expressions spelled in Czech.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = self._CZECH_NUMERIC_EXPRESSION.sub(self._replace_expression, text)
        text = self._CZECH_GROUPED_INTEGER.sub(self._replace_grouped, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    _NUMBER = r"(?:\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+|\p{Nd}+)" r"(?:,\p{Nd}+)?"
    _CZECH_NUMERIC_EXPRESSION = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>CZK|Kč)\s*)?"
        rf"(?P<number>{_NUMBER})(?:\s*(?P<suffix>Kč|CZK|%))?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _CZECH_GROUPED_INTEGER = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<number>\p{Nd}{1,3}(?:[. \u00a0\u202f]\p{Nd}{3})+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
    )
    _CZECH_CURRENCY_SCIENTIFIC = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:CZK|Kč)\s*[+\-−]?"
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*(?:CZK|Kč))(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    @staticmethod
    def _ascii_digits(value: str) -> str:
        return "".join(str(unicodedata.decimal(char)) for char in value)

    @classmethod
    def _parse_czech_number(cls, token: str) -> tuple[int, str] | None:
        """Parse Czech comma decimals and correctly grouped integers."""
        integer, comma, fraction = token.partition(",")
        separators = {char for char in integer if char in ". \u00a0\u202f"}
        if len(separators) > 1:
            return None
        if separators:
            separator = next(iter(separators))
            groups = integer.split(separator)
            if not (1 <= len(groups[0]) <= 3) or any(
                len(group) != 3 for group in groups[1:]
            ):
                return None
            integer = "".join(groups)
        integer = cls._ascii_digits(integer)
        fraction = cls._ascii_digits(fraction) if comma else ""
        if not integer or (len(integer) > 1 and integer[0] == "0"):
            return None
        value = int(integer)
        if value > cls.max_value or len(fraction) > 18:
            return None
        return value, fraction

    @staticmethod
    def _agreement_form(value: int, singular: str, few: str, many: str) -> str:
        if value == 1:
            return singular
        if 2 <= value <= 4:
            return few
        return many

    def _feminine_cardinal(self, value: int) -> str:
        if value == 1:
            return "jedna"
        if value == 2:
            return "dvě"
        words = self._spell(value)
        if words.endswith(" dva"):
            words = words[:-4] + " dvě"
        elif words == "dva":
            words = "dvě"
        return words

    def _spell_decimal(self, value: int, fraction: str) -> str:
        whole_words = self._feminine_cardinal(value)
        last_two = value % 100
        if value == 0 or value == 1:
            whole_form = "celá"
        elif 2 <= value % 10 <= 4 and not 12 <= last_two <= 14:
            whole_form = "celé"
        else:
            whole_form = "celých"

        if len(fraction) <= 3:
            denominator = {
                1: ("desetina", "desetiny", "desetin"),
                2: ("setina", "setiny", "setin"),
                3: ("tisícina", "tisíciny", "tisícin"),
            }[len(fraction)]
            numerator = int(fraction)
            fraction_words = self._feminine_cardinal(numerator)
            denominator_word = self._agreement_form(numerator, *denominator)
            fraction_words = f"{fraction_words} {denominator_word}"
        else:
            # Czech TTS guidance reads long decimal fractions digit by digit;
            # this also preserves leading and trailing fractional zeroes.
            fraction_words = " ".join(self._ones[int(digit)] for digit in fraction)
        return f"{whole_words} {whole_form} {fraction_words}"

    def _spell_currency(self, value: int, fraction: str) -> str:
        words = self._spell(value)
        if value == 1:
            words += " koruna"
        elif value in {2, 3, 4}:
            words = self._feminine_cardinal(value) + " koruny"
        else:
            words += " korun"
        if fraction:
            if len(fraction) > 2:
                raise ValueError("CZK amounts support at most two minor-unit digits")
            minor_value = int(fraction.ljust(2, "0"))
            if minor_value:
                minor_words = self._spell(minor_value)
                if minor_value == 1:
                    minor_words += " haléř"
                elif minor_value in {2, 3, 4}:
                    minor_words = self._feminine_cardinal(minor_value) + " haléře"
                else:
                    minor_words += " haléřů"
            else:
                minor_words = "nula haléřů"
            words += " " + minor_words
        return words

    def _replace_expression(self, match: regex.Match[str]) -> str:
        sign = match.group("sign")
        prefix = match.group("prefix")
        suffix = match.group("suffix")
        is_currency = bool(prefix or suffix and suffix.lower() != "%")
        is_percent = suffix == "%"
        if prefix and suffix:
            return match.group()
        parsed = self._parse_czech_number(match.group("number"))
        if parsed is None:
            return match.group()
        value, fraction = parsed
        if is_currency:
            if fraction and len(fraction) > 2:
                return match.group()
            words = self._spell_currency(value, fraction)
        elif fraction:
            words = self._spell_decimal(value, fraction)
            if is_percent:
                words += " procenta"
        elif is_percent:
            if value == 1:
                words = "jedno procento"
            elif value in {2, 3, 4}:
                words = self._feminine_cardinal(value) + " procenta"
            else:
                words = self._spell(value) + " procent"
        else:
            words = self._spell(value)
        if sign in {"-", "−"}:
            words = "minus " + words
        elif sign == "+":
            words = "plus " + words
        return words

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Czech comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        match = cls._CZECH_NUMERIC_EXPRESSION.fullmatch(token)
        if match is not None:
            if match.group("prefix") and match.group("suffix"):
                return False
            parsed = cls._parse_czech_number(match.group("number"))
            if parsed is None:
                return False
            _, fraction = parsed
            is_currency = bool(
                match.group("prefix")
                or (match.group("suffix") and match.group("suffix").lower() != "%")
            )
            return not (is_currency and len(fraction) > 2)
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, fraction_digits, _, _ = parts
        return not (len(integer_digits) > 1 and integer_digits.startswith("0"))

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent.

        Czech technical descriptions of exponential notation read the value as
        a mantissa multiplied by ten to an exponent. ``na exponent`` is used as
        a deterministic, number-neutral spoken label so large exponents do not
        require unsupported ordinal inflection.
        """
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        if len(integer_digits) > 1 and integer_digits.startswith("0"):
            return match.group()
        mantissa_value = int(integer_digits)
        mantissa = (
            self._spell_decimal(mantissa_value, fraction_digits)
            if fraction_digits
            else self._spell(mantissa_value)
        )
        if sign in {"-", "−"}:
            mantissa = "minus " + mantissa
        elif sign == "+":
            mantissa = "plus " + mantissa
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "minus " + exponent
        elif exponent_sign == "+":
            exponent = "plus " + exponent
        return f"{mantissa} krát deset na exponent {exponent}"

    def _replace_grouped(self, match: regex.Match[str]) -> str:
        parsed = self._parse_czech_number(match.group("number"))
        if parsed is None:
            return match.group()
        value, fraction = parsed
        return (
            self._spell(value) if not fraction else self._spell_decimal(value, fraction)
        )

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect numeric forms outside the validated Czech rendering rules.

        Args:
            text: Czech text containing numeric expressions.

        Returns:
            The protected text and its original expressions for restoration.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=cls._CZECH_CURRENCY_SCIENTIFIC,
        )
        return text, protected

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        if value == 0:
            return ""
        words = []
        hundreds, value = divmod(value, 100)
        if hundreds:
            words.extend(self._hundreds[hundreds].split())
        if value >= 20:
            tens, ones = divmod(value, 10)
            words.append(self._tens[tens])
            if ones:
                words.append(self._ones[ones])
        elif value >= 10:
            words.append(self._teens[value - 10])
        elif value:
            words.append(self._ones[value])
        return " ".join(words)

    @staticmethod
    def _scale_form(value: int, forms: tuple[str, str, str]) -> str:
        if value == 1:
            return forms[0]
        last_two = value % 100
        if 2 <= value % 10 <= 4 and not 12 <= last_two <= 14:
            return forms[1]
        return forms[2]

    def _spell(self, value: int) -> str:
        if value == 0:
            return self._ones[0]
        groups = []
        scales = (
            (1_000_000_000, ("miliarda", "miliardy", "miliard")),
            (1_000_000, ("milion", "miliony", "milionů")),
            (1_000, ("tisíc", "tisíce", "tisíc")),
        )
        for divisor, forms in scales:
            group, value = divmod(value, divisor)
            if not group:
                continue
            if group == 1:
                group_words = ""
            elif divisor == 1_000_000_000 and group == 2:
                # Miliarda is feminine, so the standalone coefficient is
                # dvě (the ordinary compound form remains dva: dvacet dva).
                group_words = "dvě"
            else:
                group_words = self._under_thousand(group)
            scale = self._scale_form(group, forms)
            groups.append(" ".join(part for part in (group_words, scale) if part))
        if value:
            groups.append(self._under_thousand(value))
        return " ".join(groups)


class CzechWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Czech nominative cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = CzechDigitsToWordsNumberNormalizer
    max_value = CzechDigitsToWordsNumberNormalizer.max_value
    # In compound ordinals, cardinal hundreds/thousands can precede ordinal
    # tens and units (e.g. ``pět set dvacátý první``). Keep the full expression
    # intact rather than converting the cardinal prefix.
    _ordinal_stems = (
        "prvn",
        "druh",
        "třet",
        "čtvrt",
        "pát",
        "šest",
        "sedm",
        "osm",
        "devát",
        "desát",
        "jedenáct",
        "dvanáct",
        "třináct",
        "čtrnáct",
        "patnáct",
        "šestnáct",
        "sedmnáct",
        "osmnáct",
        "devatenáct",
        "dvacát",
        "třicát",
        "čtyřicát",
        "padesát",
        "šedesát",
        "sedmdesát",
        "osmdesát",
        "devadesát",
        "st",
        "dvoust",
        "tříst",
        "čtyřst",
        "pětist",
        "šestist",
        "sedmist",
        "osmist",
        "devítist",
        "tisíc",
    )
    _ordinal_endings = (
        "í",
        "ího",
        "ímu",
        "ím",
        "ích",
        "ími",
        "ý",
        "á",
        "é",
        "ého",
        "ému",
        "ém",
        "ých",
        "ými",
        "ou",
    )
    _units = {
        "nula": 0,
        "jeden": 1,
        "jedna": 1,
        "jedno": 1,
        "dva": 2,
        "dvě": 2,
        "tři": 3,
        "čtyři": 4,
        "pět": 5,
        "šest": 6,
        "sedm": 7,
        "osm": 8,
        "devět": 9,
    }
    _teens = {
        "deset": 10,
        "jedenáct": 11,
        "dvanáct": 12,
        "třináct": 13,
        "čtrnáct": 14,
        "patnáct": 15,
        "šestnáct": 16,
        "sedmnáct": 17,
        "osmnáct": 18,
        "devatenáct": 19,
    }
    _tens = {
        "dvacet": 20,
        "třicet": 30,
        "čtyřicet": 40,
        "padesát": 50,
        "šedesát": 60,
        "sedmdesát": 70,
        "osmdesát": 80,
        "devadesát": 90,
    }
    _hundreds = {
        "sto": (100, 1),
        "dvě": (200, 2),
        "tři": (300, 2),
        "čtyři": (400, 2),
        "pět": (500, 2),
        "šest": (600, 2),
        "sedm": (700, 2),
        "osm": (800, 2),
        "devět": (900, 2),
    }
    _scales = {
        "tisíc": (1_000, "thousand-many"),
        "tisíce": (1_000, "thousand-few"),
        "milion": (1_000_000, "million-one"),
        "miliony": (1_000_000, "million-few"),
        "milionů": (1_000_000, "million-many"),
        "miliarda": (1_000_000_000, "billion-one"),
        "miliardy": (1_000_000_000, "billion-few"),
        "miliard": (1_000_000_000, "billion-many"),
    }
    _number_words = (
        set(_units)
        | set(_teens)
        | set(_tens)
        | set(_scales)
        | {
            # Treat the ordinary conjunction as a blocker inside a candidate
            # span, but never let it begin a numeral of its own.
            "a",
            "set",
            "sta",
            "stě",
            "sto",
        }
    )
    _ambiguous_singletons = {"jeden", "jedna", "jedno", "sto"}
    _unsupported_number_context_words = frozenset(
        {
            # Arithmetic constructions.
            "plus",
            "minus",
            "krát",
            "děleno",
            # Percentages, fractions, and decimal readings.
            "procento",
            "procenta",
            "procent",
            "polovina",
            "poloviny",
            "třetina",
            "třetiny",
            "čtvrtina",
            "čtvrtiny",
            "pětina",
            "pětiny",
            "šestina",
            "šestiny",
            "sedmina",
            "sedminy",
            "osmina",
            "osminy",
            "devítina",
            "devítiny",
            "desetina",
            "desetiny",
            "setina",
            "setiny",
            "tisícina",
            "tisíciny",
            "celá",
            "celé",
            "celých",
            "celou",
            # Clock and calendar expressions. Nominative cardinals after
            # these prepositions are also preserved because Czech uses them
            # for ordinary spoken clock readings (e.g. ``v deset``).
            "v",
            "ve",
            "na",
            "za",
            "hodina",
            "hodiny",
            "hodin",
            "minuta",
            "minuty",
            "minut",
            "sekunda",
            "sekundy",
            "sekund",
            "ledna",
            "února",
            "března",
            "dubna",
            "května",
            "června",
            "července",
            "srpna",
            "září",
            "října",
            "listopadu",
            "prosince",
        }
    )
    # Czech Essential Grammar §6.1 uses these counted-currency examples to
    # illustrate that a cardinal plus its currency noun is a larger quantity
    # expression, not a bare cardinal suitable for this integer-only parser.
    _currency_words = {
        "koruna",
        "koruny",
        "korun",
        "korunu",
        "koruně",
        "korunám",
        "korunách",
        "korunami",
        "libra",
        "libry",
        "liber",
        "libru",
        "libře",
        "librám",
        "librách",
        "librami",
        "euro",
        "eura",
        "eur",
        "dolar",
        "dolary",
        "dolarů",
        "dolaru",
        "dolarům",
        "dolarem",
        "dolarech",
        "dolary",
    }

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word != "a" and cls._is_number_word(word)

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Reject cardinal prefixes followed by common inflected ordinals."""
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        return end >= len(words) or not cls._is_ordinal_form(words[end])

    @classmethod
    def _is_ordinal_form(cls, word: str) -> bool:
        """Return whether a token matches a sourced common ordinal form."""
        return any(
            word == stem + ending
            for stem in cls._ordinal_stems
            for ending in cls._ordinal_endings
        )

    @classmethod
    def _unit_value(cls, word: str, gender: str | None) -> int | None:
        value = cls._units.get(word)
        if value is None or gender is None or value not in {1, 2}:
            return value
        allowed = {
            "m": {"jeden", "dva"},
            "f": {"jedna", "dvě"},
            "n": {"jedno", "dvě"},
        }[gender]
        return value if word in allowed else None

    @classmethod
    def _parse_under_hundred(
        cls, words: list[str], start: int, end: int, gender: str | None = None
    ) -> int | None:
        if start >= end:
            return None
        if end - start == 1:
            word = words[start]
            unit = cls._unit_value(word, gender)
            if unit is not None:
                return unit
            if word in cls._teens:
                return cls._teens[word]
            return cls._tens.get(word)
        tens = cls._tens.get(words[start])
        if tens is None or end - start != 2:
            return None
        # The final ``jedna`` in 21–99 is fixed in ordinary Czech cardinal
        # compounds even when the whole coefficient precedes a masculine
        # scale noun (for example, ``dvacet jedna tisíc``).
        unit = cls._unit_value(words[start + 1], None)
        if unit is None or not 1 <= unit <= 9:
            return None
        return tens + unit

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int, gender: str | None = None
    ) -> int | None:
        if start >= end:
            return None
        hundreds = None
        consumed = 0
        if words[start] == "sto":
            hundreds, consumed = 100, 1
        elif start + 1 < end and words[start] == "dvě" and words[start + 1] == "stě":
            hundreds, consumed = 200, 2
        elif (
            start + 1 < end
            and words[start] in {"tři", "čtyři"}
            and words[start + 1] == "sta"
        ):
            hundreds, consumed = cls._hundreds[words[start]][0], 2
        elif (
            start + 1 < end
            and words[start] in {"pět", "šest", "sedm", "osm", "devět"}
            and words[start + 1] == "set"
        ):
            hundreds, consumed = cls._hundreds[words[start]][0], 2
        if hundreds is None:
            return cls._parse_under_hundred(words, start, end, gender)
        if start + consumed == end:
            return hundreds
        remainder = cls._parse_under_hundred(words, start + consumed, end, gender)
        return None if remainder in {None, 0} else hundreds + remainder

    @classmethod
    def _scale_form_is_valid(cls, coefficient: int, word: str) -> bool:
        form = cls._scales[word][1]
        last_two = coefficient % 100
        last_digit = coefficient % 10
        few = 2 <= last_digit <= 4 and not 12 <= last_two <= 14
        one = coefficient == 1
        expected = {
            "thousand-many": not few,
            "thousand-few": few,
            "million-one": one,
            "million-few": few,
            "million-many": not one and not few,
            "billion-one": one,
            "billion-few": few,
            "billion-many": not one and not few,
        }[form]
        return expected

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None
        markers = [index for index in range(start, end) if words[index] in cls._scales]
        if not markers:
            value = cls._parse_under_thousand(words, start, end)
            if value is None or (
                end - start == 1 and words[start] in cls._ambiguous_singletons
            ):
                return None
            return value, end

        total = 0
        cursor = start
        previous_scale = cls.max_value + 1
        for marker in markers:
            scale, form = cls._scales[words[marker]]
            if scale >= previous_scale:
                return None
            gender = "f" if scale == 1_000_000_000 else "m"
            coefficient = (
                1
                if marker == cursor
                else cls._parse_under_thousand(words, cursor, marker, gender)
            )
            if coefficient is None or coefficient == 0:
                return None
            if not cls._scale_form_is_valid(coefficient, words[marker]):
                return None
            total += coefficient * scale
            cursor = marker + 1
            previous_scale = scale

        if cursor < end:
            remainder = cls._parse_under_thousand(words, cursor, end)
            if remainder is None or remainder == 0:
                return None
            total += remainder
        return (total, end) if total <= cls.max_value else None

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep unsupported numeric constructions intact.

        Czech cardinal phrases combine with separate currency nouns, symbols,
        and surrounding words to form amounts. Preserve adjacent signs and
        percent/currency symbols here; word-based contexts are handled by the
        shared explicit-parser boundary check.
        """
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False
        if end < len(matches):
            gap = text[matches[end - 1].end() : matches[end].start()]
            if (
                gap.isspace()
                and cls._normalize_word(matches[end].group()) in cls._currency_words
            ):
                return False
        return True
