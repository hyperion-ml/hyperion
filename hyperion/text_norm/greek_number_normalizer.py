"""Modern Greek number normalization with neuter standalone cardinals.

References:
https://moderngreek.eirmosonline.com/foundation-vocabulary-shorts/numbers/
https://learninggreek.net/2021/06/13/cardinal-and-ordinal-greek-numbers/
https://ebooks.edu.gr/ebooks/v/html/8547/2354/Orthografiko-Lexiko_D-E-ST-Dimotikou_html-apli/indexd_03.html
https://www.ma8imatikos.gr/wp-content/uploads/2020/03/biblio-gym-a-mathiti.pdf
https://www.teach4integration.gr/wp-content/uploads/2019/08/Mathematical-Dictionary-FINAL.pdf
https://eclass.sch.gr/modules/document/file.php/G21104/3.-MATHIMATIKA_BIBLIO-MATHITI.pdf
https://www.ecb.europa.eu/euro/coins/html/gr.el.html
https://www.ebooks.edu.gr/ebooks/v/html/8547/2748/Mathimatika_A-Gymnasiou_html-empl/indexA3_6.html

Supports cardinal integers through 999,999,999,999, signed comma-decimal and
percentage expressions, scientific notation, and explicitly marked EUR amounts
with up to two fractional digits. The standalone cardinal form is neuter;
number forms agree with the feminine ``χιλιάδες`` scale inside thousands
groups. Noun agreement is not inferred. Currency output uses the Greek-Greece
forms ``ευρώ`` and ``λεπτό/λεπτά``; Cyprus-specific ``σεντ`` output is not
configured.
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


class GreekDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Modern Greek numeric expressions.

    Attributes:
        max_value: Largest supported cardinal integer component.
    """

    max_value = 999_999_999_999
    _ones = (
        "μηδέν",
        "ένα",
        "δύο",
        "τρία",
        "τέσσερα",
        "πέντε",
        "έξι",
        "εφτά",
        "οχτώ",
        "εννιά",
    )
    _ones_f = (
        "μηδέν",
        "μία",
        "δύο",
        "τρεις",
        "τέσσερις",
        "πέντε",
        "έξι",
        "εφτά",
        "οχτώ",
        "εννιά",
    )
    _teens = (
        "δέκα",
        "έντεκα",
        "δώδεκα",
        "δεκατρία",
        "δεκατέσσερα",
        "δεκαπέντε",
        "δεκαέξι",
        "δεκαεφτά",
        "δεκαοχτώ",
        "δεκαεννιά",
    )
    _teens_f = (
        "δέκα",
        "έντεκα",
        "δώδεκα",
        "δεκατρείς",
        "δεκατέσσερις",
        "δεκαπέντε",
        "δεκαέξι",
        "δεκαεφτά",
        "δεκαοχτώ",
        "δεκαεννιά",
    )
    _tens = (
        "",
        "",
        "είκοσι",
        "τριάντα",
        "σαράντα",
        "πενήντα",
        "εξήντα",
        "εβδομήντα",
        "ογδόντα",
        "ενενήντα",
    )
    _hundreds = (
        "",
        "εκατό",
        "διακόσια",
        "τριακόσια",
        "τετρακόσια",
        "πεντακόσια",
        "εξακόσια",
        "εφτακόσια",
        "οχτακόσια",
        "εννιακόσια",
    )
    _hundreds_f = (
        "",
        "εκατό",
        "διακόσιες",
        "τριακόσιες",
        "τετρακόσιες",
        "πεντακόσιες",
        "εξακόσιες",
        "εφτακόσιες",
        "οχτακόσιες",
        "εννιακόσιες",
    )
    _scales = (
        ("χιλιάδες", "χιλιάδες"),
        ("εκατομμύριο", "εκατομμύρια"),
        ("δισεκατομμύριο", "δισεκατομμύρια"),
    )
    _GROUPED_INTEGER = r"(?:\d{1,3}(?:[. \u00a0\u202f]\d{3})+|\d+)"
    _NUMERIC_EXPRESSION_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])"
        rf"(?P<sign>[+\-−]?)(?P<integer>{_GROUPED_INTEGER})"
        rf"(?:,(?P<fraction>\d+))?(?P<percent>%|％)?"
        rf"(?![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}:/+\-−]|[.,]\d)"
    )
    _EUR_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}.,:/+\-−])(?P<sign>[+\-−]?)"
        rf"(?:(?P<prefix>€|EUR)\s*(?P<prefix_sign>[+\-−]?)\s*"
        rf"(?P<prefix_amount>{_GROUPED_INTEGER}(?:,\d{{1,2}})?)|"
        rf"(?P<suffix_amount>{_GROUPED_INTEGER}(?:,\d{{1,2}})?)\s*"
        r"(?P<suffix>EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _EUR_CANDIDATE_PATTERN = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?:"
        rf"€\s*[+\-−]?\s*\d[\d., \u00a0\u202f]*|"
        rf"(?:EUR\s*)?[+\-−]?\d[\d., \u00a0\u202f]*\s*(?:EUR|€))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:,\p{Nd}+)?\s*[+\-−*/×÷]\s*"
        r"[+\-−]?\p{Nd}+(?:,\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _EUR_SCIENTIFIC_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?\s*(?:EUR|€)\s*[+\-−]?"
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10"
        r"(?:\^\s*[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))"
        r"\s*(?:EUR|€))(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Convert standalone supported integer tokens in text.

        Args:
            text: Text containing cardinal integer tokens.

        Returns:
            Text with supported Modern Greek cardinal forms.
        """
        text, arithmetic_protected = BaseNumberNormalizer.protect_currency_arithmetic(
            text,
            r"EUR|€|ευρώ|ευρώ?",
            scale_pattern=r"εκατομμύριο|εκατομμύρια|δισεκατομμύριο|δισεκατομμύρια",
        )
        text, protected = self.protect_unsupported_numbers(text)
        protected = BaseNumberNormalizer.merge_protected_numbers(
            arithmetic_protected, protected
        )
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._EUR_PATTERN.sub(self._replace_eur, text)
        text = self._NUMERIC_EXPRESSION_PATTERN.sub(self._replace_numeric, text)
        text = self._replace_standalone_cardinal_digits(text, self._replace)
        return self.restore_protected_numbers(text, protected)

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Protect unsupported expressions while admitting validated Greek forms."""
        additional_pattern = regex.compile(
            rf"(?:{cls._EUR_CANDIDATE_PATTERN.pattern}|"
            rf"{cls._EUR_SCIENTIFIC_PATTERN.pattern}|"
            rf"{cls._ARITHMETIC_CANDIDATE_PATTERN.pattern})",
            flags=cls._EUR_CANDIDATE_PATTERN.flags
            | cls._EUR_SCIENTIFIC_PATTERN.flags
            | cls._ARITHMETIC_CANDIDATE_PATTERN.flags,
        )
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_numeric_expression,
            additional_pattern=additional_pattern,
        )

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        currency = cls._EUR_PATTERN.fullmatch(token)
        if currency is not None:
            if currency.group("sign") and currency.group("prefix_sign"):
                return False
            amount = currency.group("prefix_amount") or currency.group("suffix_amount")
            integer, _, fraction = amount.partition(",")
            value = cls._parse_grouped_integer(integer)
            return value is not None and value <= cls.max_value and len(fraction) <= 2
        parts = cls._scientific_components(token)
        if parts is not None:
            _, integer, fraction, _, _ = parts
            return not (
                (len(integer) > 1 and integer.startswith("0")) or len(fraction) > 12
            )
        match = cls._NUMERIC_EXPRESSION_PATTERN.fullmatch(token)
        if match is None:
            return False
        value = cls._parse_grouped_integer(match.group("integer"))
        fraction = match.group("fraction")
        return (
            value is not None
            and value <= cls.max_value
            and (fraction is None or len(fraction) <= 12)
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse Greek comma-decimal scientific notation exactly."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation without evaluating its exponent."""
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer, fraction, exponent_sign, exponent = parts
        if len(integer) > 1 and integer.startswith("0") or len(fraction) > 12:
            return match.group()
        mantissa = integer + ("," + fraction if fraction else "")
        if sign in {"-", "−"}:
            mantissa = "-" + mantissa
        mantissa_words = BaseNumberNormalizer._replace_decimal_percent_expressions(
            mantissa,
            self._spell,
            max_value=self.max_value,
            decimal_separator=",",
            decimal_word="κόμμα",
            negative_word="μείον",
            percent_words="",
            grouping_separators=(".", " ", "\u00a0", "\u202f"),
            fractional_reading="cardinal",
            ambiguous_three_digit_fraction=False,
            ambiguous_single_grouping_separator=False,
        )
        if sign == "+":
            mantissa_words = "συν " + mantissa_words
        exponent_words = self._spell(int(exponent))
        if exponent_sign in {"-", "−"}:
            exponent_words = "μείον " + exponent_words
        elif exponent_sign == "+":
            exponent_words = "συν " + exponent_words
        return (
            f"{mantissa_words} επί δέκα με εκθέτη ίσο με τον αριθμό "
            f"{exponent_words}"
        )

    @staticmethod
    def _parse_grouped_integer(text: str) -> int | None:
        separators = set(text) & {".", " ", "\u00a0", "\u202f"}
        if len(separators) > 1:
            return None
        if separators:
            separator = next(iter(separators))
            groups = text.split(separator)
            if not 1 <= len(groups[0]) <= 3 or any(
                len(group) != 3 or not group.isdecimal() for group in groups[1:]
            ):
                return None
            text = "".join(groups)
        if not text.isdecimal() or (len(text) > 1 and text.startswith("0")):
            return None
        try:
            return int(text)
        except ValueError:
            return None

    def _replace_numeric(self, match: regex.Match[str]) -> str:
        integer = self._parse_grouped_integer(match.group("integer"))
        if integer is None or integer > self.max_value:
            return match.group()
        fraction = match.group("fraction")
        percent = match.group("percent")
        sign = match.group("sign")
        if fraction is None and percent is None:
            if sign in {"-", "−"}:
                return "μείον " + self._spell(integer)
            if sign == "+":
                return "συν " + self._spell(integer)
            if any(
                separator in match.group("integer")
                for separator in (".", " ", "\u00a0", "\u202f")
            ):
                return self._spell(integer)
            return match.group()
        words = self._spell(integer)
        if fraction is not None:
            try:
                digits = "".join(str(unicodedata.decimal(char)) for char in fraction)
            except ValueError:
                return match.group()
            if "0" in digits:
                fraction_words = " ".join(self._spell(int(digit)) for digit in digits)
            else:
                fraction_words = self._spell(int(digits))
            words += " κόμμα " + fraction_words
        if percent:
            words += " τοις εκατό"
        if sign in {"-", "−"}:
            return "μείον " + words
        if sign == "+":
            return "συν " + words
        return words

    def _replace_eur(self, match: regex.Match[str]) -> str:
        amount = match.group("prefix_amount") or match.group("suffix_amount")
        integer_text, _, fraction = amount.partition(",")
        value = self._parse_grouped_integer(integer_text)
        if value is None or value > self.max_value or len(fraction) > 2:
            return match.group()
        words = self._spell(value) + " ευρώ"
        if fraction:
            cents = int(fraction.ljust(2, "0"))
            cents_words = "ένα λεπτό" if cents == 1 else self._spell(cents) + " λεπτά"
            words += " και " + cents_words
        sign = match.group("sign") or match.group("prefix_sign")
        if sign in {"-", "−"}:
            return "μείον " + words
        if sign == "+":
            return "συν " + words
        return words

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_hundred(self, value: int, feminine: bool = False) -> str:
        ones = self._ones_f if feminine else self._ones
        teens = self._teens_f if feminine else self._teens
        if value < 10:
            return ones[value]
        if value < 20:
            return teens[value - 10]
        tens, unit = divmod(value, 10)
        return self._tens[tens] if not unit else f"{self._tens[tens]} {ones[unit]}"

    def _under_thousand(self, value: int, feminine: bool = False) -> str:
        if value < 100:
            return self._under_hundred(value, feminine)
        hundreds, remainder = divmod(value, 100)
        forms = self._hundreds_f if feminine else self._hundreds
        prefix = forms[hundreds]
        if hundreds == 1 and remainder:
            prefix = "εκατόν"
        return (
            prefix
            if not remainder
            else prefix + " " + self._under_hundred(remainder, feminine)
        )

    def _spell(self, value: int) -> str:
        if value < 1000:
            return self._under_thousand(value)
        groups = []
        while value:
            groups.append(value % 1000)
            value //= 1000
        words = []
        for index in range(len(groups) - 1, -1, -1):
            group = groups[index]
            if not group:
                continue
            if index == 1:
                if group == 1:
                    words.append("χίλια")
                    continue
                words.append(self._under_thousand(group, feminine=True) + " χιλιάδες")
            elif index:
                scale = self._scales[index - 1]
                numeral = self._under_thousand(group)
                if group == 1:
                    numeral = "ένα"
                words.append(numeral + " " + (scale[0] if group == 1 else scale[1]))
            else:
                words.append(self._under_thousand(group))
        return " ".join(words)


class GreekWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Modern Greek cardinal expressions to digits.

    Attributes:
        digits_to_words_normalizer_class: Paired reverse converter for API metadata.
        max_value: Largest supported cardinal integer.
    """

    digits_to_words_normalizer_class = GreekDigitsToWordsNumberNormalizer
    max_value = GreekDigitsToWordsNumberNormalizer.max_value
    _ones_neuter = {
        "μηδέν": 0,
        "ένα": 1,
        "δύο": 2,
        "τρία": 3,
        "τέσσερα": 4,
        "πέντε": 5,
        "έξι": 6,
        "εφτά": 7,
        "επτά": 7,
        "οχτώ": 8,
        "οκτώ": 8,
        "εννιά": 9,
        "εννέα": 9,
    }
    _ones_mf = {"ένας": 1, "μία": 1, "μια": 1, "τρεις": 3, "τέσσερις": 4}
    _teens_neuter = {
        "δέκα": 10,
        "έντεκα": 11,
        "δώδεκα": 12,
        "δεκατρία": 13,
        "δεκατέσσερα": 14,
        "δεκαπέντε": 15,
        "δεκαέξι": 16,
        "δεκαεφτά": 17,
        "δεκαεπτά": 17,
        "δεκαοχτώ": 18,
        "δεκαοκτώ": 18,
        "δεκαεννιά": 19,
        "δεκαεννέα": 19,
    }
    _teens_mf = {"δεκατρείς": 13, "δεκατέσσερις": 14}
    _tens = {
        "είκοσι": 20,
        "τριάντα": 30,
        "σαράντα": 40,
        "πενήντα": 50,
        "εξήντα": 60,
        "εβδομήντα": 70,
        "ογδόντα": 80,
        "ενενήντα": 90,
    }
    _hundreds_neuter = {
        "εκατό": (100, "exact"),
        "εκατόν": (100, "compound"),
        "διακόσια": (200, "exact"),
        "τριακόσια": (300, "exact"),
        "τετρακόσια": (400, "exact"),
        "πεντακόσια": (500, "exact"),
        "εξακόσια": (600, "exact"),
        "εφτακόσια": (700, "exact"),
        "επτακόσια": (700, "exact"),
        "οχτακόσια": (800, "exact"),
        "οκτακόσια": (800, "exact"),
        "εννιακόσια": (900, "exact"),
    }
    _hundreds_mf = {
        "εκατό": (100, "exact"),
        "εκατόν": (100, "compound"),
        "διακόσιοι": (200, "exact"),
        "διακόσιες": (200, "exact"),
        "τριακόσιοι": (300, "exact"),
        "τριακόσιες": (300, "exact"),
        "τετρακόσιοι": (400, "exact"),
        "τετρακόσιες": (400, "exact"),
        "πεντακόσιοι": (500, "exact"),
        "πεντακόσιες": (500, "exact"),
        "εξακόσιοι": (600, "exact"),
        "εξακόσιες": (600, "exact"),
        "εφτακόσιοι": (700, "exact"),
        "εφτακόσιες": (700, "exact"),
        "επτακόσιοι": (700, "exact"),
        "επτακόσιες": (700, "exact"),
        "οχτακόσιοι": (800, "exact"),
        "οχτακόσιες": (800, "exact"),
        "οκτακόσιοι": (800, "exact"),
        "οκτακόσιες": (800, "exact"),
        "εννιακόσιοι": (900, "exact"),
        "εννιακόσιες": (900, "exact"),
    }
    _scales = {
        "χίλια": (1_000, "thousand-one"),
        "χιλιάδες": (1_000, "thousand-many"),
        "εκατομμύριο": (1_000_000, "million-one"),
        "εκατομμύρια": (1_000_000, "million-many"),
        "δισεκατομμύριο": (1_000_000_000, "billion-one"),
        "δισεκατομμύρια": (1_000_000_000, "billion-many"),
    }
    _blocker_words = {"τοις", "κόμμα"}
    _number_words = (
        set(_ones_neuter)
        | set(_ones_mf)
        | set(_teens_neuter)
        | set(_teens_mf)
        | set(_tens)
        | set(_hundreds_neuter)
        | set(_hundreds_mf)
        | set(_scales)
        | _blocker_words
    )
    _ambiguous_singletons = {"ένα", "ένας", "μία", "μια"}
    _currency_words = {
        "ευρώ",
        "λεπτό",
        "λεπτά",
        "λεπτών",
        "δραχμή",
        "δραχμές",
        "δραχμών",
    }
    _month_words = {
        "ιανουάριος",
        "ιανουαρίου",
        "φεβρουάριος",
        "φεβρουαρίου",
        "μάρτιος",
        "μαρτίου",
        "απρίλιος",
        "απριλίου",
        "μάιος",
        "μαΐου",
        "ιούνιος",
        "ιουνίου",
        "ιούλιος",
        "ιουλίου",
        "αύγουστος",
        "αυγούστου",
        "σεπτέμβριος",
        "σεπτεμβρίου",
        "οκτώβριος",
        "οκτωβρίου",
        "νοέμβριος",
        "νοεμβρίου",
        "δεκέμβριος",
        "δεκεμβρίου",
    }
    _clock_prepositions = {"στη", "στην", "στις"}
    _time_of_day_words = {"πρωί", "μεσημέρι", "απόγευμα", "βράδυ", "νύχτα"}

    @classmethod
    def _has_clock_tail(cls, words: list[str], start: int) -> bool:
        """Check for common time-of-day phrases after a cardinal span."""
        tail = tuple(words[start : start + 3])
        return (
            tail[:2] in {("η", "ώρα"), ("και", "μισή"), ("και", "τέταρτο")}
            or tail[:2] == ("παρά", "τέταρτο")
            or (
                len(tail) > 1
                and tail[0] in {"το", "τη"}
                and tail[1] in cls._time_of_day_words
            )
        )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word not in cls._blocker_words and cls._is_number_word(word)

    @classmethod
    def _unit_value(cls, word: str, gender: str | None) -> int | None:
        neutral = cls._ones_neuter.get(word)
        gendered = cls._ones_mf.get(word)
        if gender == "n":
            return neutral
        if gender in {"m", "f"}:
            if gendered is not None:
                return gendered
            return neutral if neutral is not None and neutral not in {1, 3, 4} else None
        return neutral if neutral is not None else gendered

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
            # Exact tens are valid standalone forms (είκοσι, τριάντα, ...).
            tens = cls._tens.get(word)
            if tens is not None:
                return tens
            value = cls._teens_neuter.get(word)
            if value is not None:
                return value
            return cls._teens_mf.get(word) if gender != "n" else None
        tens = cls._tens.get(words[start])
        if tens is None or end - start != 2:
            return None
        unit = cls._unit_value(words[start + 1], gender)
        return tens + unit if unit is not None and 1 <= unit <= 9 else None

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int, end: int, gender: str | None = None
    ) -> int | None:
        if start >= end:
            return None
        if gender in {"m", "f"}:
            hundreds = cls._hundreds_mf
        elif gender is None:
            hundreds = {**cls._hundreds_neuter, **cls._hundreds_mf}
        else:
            hundreds = cls._hundreds_neuter
        marker = hundreds.get(words[start])
        if marker is None:
            return cls._parse_under_hundred(words, start, end, gender)
        value, form = marker
        if start + 1 == end:
            return value if form == "exact" else None
        if form == "compound":
            remainder = cls._parse_under_hundred(words, start + 1, end, gender)
            return None if remainder in {None, 0} else value + remainder
        if value < 200:
            return None
        remainder_gender = gender
        if gender is None and words[start] in cls._hundreds_mf:
            if words[start].endswith("ες"):
                remainder_gender = "f"
            elif words[start].endswith("οι"):
                remainder_gender = "m"
        remainder = cls._parse_under_hundred(words, start + 1, end, remainder_gender)
        return None if remainder in {None, 0} else value + remainder

    @classmethod
    def _scale_form_is_valid(cls, coefficient: int, word: str) -> bool:
        form = cls._scales[word][1]
        if form == "thousand-one":
            return coefficient == 1
        if form == "thousand-many":
            return coefficient > 1
        if form.endswith("-one"):
            return coefficient == 1
        return coefficient > 1

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        end = start
        while end < len(words) and cls._is_number_word(words[end]):
            end += 1
        if end == start:
            return None
        markers = [i for i in range(start, end) if words[i] in cls._scales]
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
            if form == "thousand-one" and marker != cursor:
                return None
            gender = "f" if form.startswith("thousand") else "n"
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
        """Preserve cardinal-looking fragments of unsupported dates and amounts."""
        words = [cls._normalize_word(match.group()) for match in matches]
        previous = cls._previous_word_in_sentence(text, matches, start)
        following = cls._following_word_in_sentence(text, matches, end)
        if previous == "μείον":
            return False
        if previous in cls._month_words:
            return False
        if cls._has_adjacent_unsupported_number_symbol(text, matches, start, end):
            return False

        # A bare hour after the standard clock preposition is a clock time;
        # number-plus-period-of-day and the common ``and half/quarter`` forms
        # are also clock expressions. Keep both numbers in ``στις δύο και
        # δέκα`` intact rather than converting only one side.
        if following is not None and cls._has_clock_tail(words, end):
            return False
        if previous in cls._clock_prepositions:
            if end == len(words) or cls._has_clock_tail(words, end):
                return False
            if (
                end + 1 < len(words)
                and words[end] == "και"
                and cls._is_number_word(words[end + 1])
            ):
                return False
        if (
            start >= 3
            and not any(
                mark in text[matches[start - 3].end() : matches[start].start()]
                for mark in ".!?;\r\n"
            )
            and words[start - 3] in cls._clock_prepositions
            and words[start - 1] == "και"
            and cls._is_number_word(words[start - 2])
        ):
            return False

        cursor = end
        while cursor < len(matches):
            gap = text[matches[cursor - 1].end() : matches[cursor].start()]
            if not gap or any(not (char.isspace() or char == ",") for char in gap):
                break
            word = cls._normalize_word(matches[cursor].group())
            if word in cls._currency_words or word in cls._month_words:
                return False
            if not cls._is_number_word(word):
                break
            cursor += 1
        return True
