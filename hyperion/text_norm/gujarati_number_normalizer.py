"""Gujarati cardinal and numeric-expression normalization.

The digits-to-words renderer supports cardinals through 999,999,999,999,
period decimals, signed values, percentages, scientific notation, and
explicitly identified INR, PKR, and USD amounts. INR, PKR, and USD accept up
to two fractional digits and use their respective paise or cent terms; currency
is never inferred from Gujarati. The configured cardinal limit is broader
than the independently sourced examples and is not validated at every
composition boundary. Sources and precise limitations are documented in
``docs/text_norm_language_support.rst`` under Gujarati.
"""

import re

import regex

from .base_number_normalizer import (
    BaseNumberNormalizer,
    DigitsToWordsNumberNormalizer,
    WordToDigitsNumberNormalizer,
    WordTokenToDigitsNumberNormalizer,
)


class GujaratiDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Spell supported Gujarati cardinal integers and selected numeric forms.

    The irregular forms from one to ninety-nine are stored explicitly; larger
    values use the sourced hundred, thousand, lakh, and crore constructions.

    Attributes:
        max_value: Largest supported cardinal value (99,99,99,99,999).
    """

    max_value = 999_999_999_999
    _small = (
        "શૂન્ય",
        "એક",
        "બે",
        "ત્રણ",
        "ચાર",
        "પાંચ",
        "છ",
        "સાત",
        "આઠ",
        "નવ",
        "દસ",
        "અગિયાર",
        "બાર",
        "તેર",
        "ચૌદ",
        "પંદર",
        "સોળ",
        "સત્તર",
        "અઢાર",
        "ઓગણિસ",
        "વીસ",
        "એકવીસ",
        "બાવીસ",
        "તેવીસ",
        "ચોવીસ",
        "પચ્ચીસ",
        "છવીસ",
        "સત્તાવીસ",
        "અઠ્ઠાવીસ",
        "ઓગણત્રીસ",
        "ત્રીસ",
        "એકત્રીસ",
        "બત્રીસ",
        "તેત્રીસ",
        "ચોત્રીસ",
        "પાંત્રીસ",
        "છત્રીસ",
        "સડત્રીસ",
        "અડત્રીસ",
        "ઓગણચાલીસ",
        "ચાલીસ",
        "એકતાલીસ",
        "બેતાલીસ",
        "ત્રેતાલીસ",
        "ચુંમાલીસ",
        "પિસ્તાલીસ",
        "છેતાલીસ",
        "સુડતાલીસ",
        "અડતાલીસ",
        "ઓગણપચાસ",
        "પચાસ",
        "એકાવન",
        "બાવન",
        "ત્રેપન",
        "ચોપન",
        "પંચાવન",
        "છપ્પન",
        "સત્તાવન",
        "અઠ્ઠાવન",
        "ઓગણસાઠ",
        "સાઈઠ",
        "એકસઠ",
        "બાસઠ",
        "ત્રેસઠ",
        "ચોસઠ",
        "પાંસઠ",
        "છાસઠ",
        "સડસઠ",
        "અડસઠ",
        "અગણોસિત્તેર",
        "સિત્તેર",
        "એકોતેર",
        "બોતેર",
        "તોતેર",
        "ચુમોતેર",
        "પંચોતેર",
        "છોતેર",
        "સિત્યોતેર",
        "ઇઠ્યોતેર",
        "ઓગણાએંસી",
        "એંસી",
        "એક્યાસી",
        "બ્યાસી",
        "ત્યાસી",
        "ચોર્યાસી",
        "પંચાસી",
        "છ્યાસી",
        "સિત્યાસી",
        "ઈઠ્યાસી",
        "નેવ્યાસી",
        "નેવું",
        "એકાણું",
        "બાણું",
        "ત્રાણું",
        "ચોરાણું",
        "પંચાણું",
        "છન્નું",
        "સત્તાણું",
        "અઠ્ઠાણું",
        "નવ્વાણું",
    )
    _hundreds = (
        "",
        "એકસો",
        "બસો",
        "ત્રણસો",
        "ચારસો",
        "પાંચસો",
        "છસો",
        "સાતસો",
        "આઠસો",
        "નવસો",
    )
    _scales = (
        (100_000_000_000, "નિખર્વ"),
        (10_000_000_000, "ખર્વ"),
        (1_000_000_000, "અબજ"),
        (10_000_000, "કરોડ"),
        (100_000, "લાખ"),
        (1_000, "હજાર"),
    )
    _digits = str.maketrans("૦૧૨૩૪૫૬૭૮૯", "0123456789")
    _number_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])\d+"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-]|[.,](?=\d))"
    )
    _inr_pattern = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)"
        r"(?:(?P<prefix>₹|૱|INR)\s*(?P<prefix_amount>\d[\d,]*(?:\.\d{1,2})?)|"
        r"(?P<suffix_amount>\d[\d,]*(?:\.\d{1,2})?)\s*(?P<suffix>₹|૱|INR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\d)",
        flags=regex.IGNORECASE,
    )
    _USD_AMOUNT_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{3})+|"
        r"\p{Nd}{1,2}(?:,\p{Nd}{2})*,\p{Nd}{3}|\p{Nd}+)"
        r"(?:\.\p{Nd}{1,2})?"
    )
    _usd_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>(?i:USD|US\$))\s*(?P<prefix_amount>{_USD_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_USD_AMOUNT_TEXT})\s*(?P<suffix>(?i:USD|US\$)))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})"
    )
    # Gujarati is also spoken in Pakistan. PKR is explicit because generic
    # rupee symbols are ambiguous between several currencies. The explicit
    # PKR code allows decimal accounting amounts in rupees and paisa even
    # though Pakistan no longer issues paisa coins.
    _PKR_AMOUNT_TEXT = (
        r"(?:\p{Nd}{1,3}(?:,\p{Nd}{2})*,\p{Nd}{3}|\p{Nd}+)" r"(?:\.\p{Nd}{1,2})?"
    )
    _pkr_pattern = regex.compile(
        rf"(?<![\p{{L}}\p{{M}}\p{{N}}\p{{Pc}}])(?P<sign>[+\-−]?)(?:"
        rf"(?P<prefix>PKR)\s*(?P<prefix_amount>{_PKR_AMOUNT_TEXT})|"
        rf"(?P<suffix_amount>{_PKR_AMOUNT_TEXT})\s*(?P<suffix>PKR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    # ``Rs`` is used for several rupee currencies; without a country code it
    # does not identify INR or PKR reliably.
    _additional_currency_pattern = regex.compile(
        rf"(?:{_pkr_pattern.pattern}|{_usd_pattern.pattern}|"
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])Rs\.?\s*[+\-−]?"
        r"\p{Nd}+(?:[,.]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]))",
        flags=regex.IGNORECASE,
    )

    def __call__(self, text: str) -> str:
        """Expand supported Gujarati numeric expressions conservatively.

        Args:
            text: Text containing ASCII or Gujarati digit tokens.

        Returns:
            Text with supported integers, decimals, percentages, and INR
            amounts spelled in Gujarati.
        """
        text, protected = BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=self._is_supported_numeric_expression,
            additional_pattern=self._additional_currency_pattern,
        )
        text = self._replace_pkr(text)
        text = self._replace_usd(text)
        text = self._replace_inr(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific_expression
        )
        text = BaseNumberNormalizer._replace_decimal_percent_expressions(
            text,
            self._spell,
            max_value=self.max_value,
            decimal_separator=".",
            decimal_word="દશાંશચિહ્ન",
            negative_word="ઋણ",
            positive_word="ધન",
            percent_words=" ટકા",
            grouping_separators=(",",),
            fractional_reading="digits",
        )
        text = self._number_pattern.sub(self._replace, text)
        return BaseNumberNormalizer.restore_protected_numbers(text, protected)

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse scientific notation using Gujarati's period decimal mark."""
        return BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=".", max_value=cls.max_value
        )

    @classmethod
    def _is_supported_scientific_expression(cls, token: str) -> bool:
        """Validate a normalized scientific mantissa and bounded exponent."""
        parts = cls._scientific_components(token)
        if parts is None:
            return False
        _, integer_digits, fraction_digits, _, _ = parts
        return (
            not (len(integer_digits) > 1 and integer_digits.startswith("0"))
            and 1 <= int(integer_digits) <= 9
            and len(fraction_digits) <= 18
        )

    def _replace_scientific_expression(self, match: regex.Match[str]) -> str:
        """Render Gujarati scientific notation without evaluating its power."""
        token = match.group()
        if not self._is_supported_scientific_expression(token):
            return token
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = (
            self._scientific_components(token)
        )
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            mantissa += " દશાંશચિહ્ન " + " ".join(
                self._small[int(digit)] for digit in fraction_digits
            )
        if sign in {"-", "−"}:
            mantissa = "ઋણ " + mantissa
        elif sign == "+":
            mantissa = "ધન " + mantissa

        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = "ઋણ " + exponent
        elif exponent_sign == "+":
            exponent = "ધન " + exponent
        return f"{mantissa} ગુણ્યા દસની ઘાત {exponent}"

    @classmethod
    def _is_supported_numeric_expression(cls, token: str) -> bool:
        """Recognize Gujarati decimals, percentages, currencies and scientific forms."""
        if cls._is_supported_scientific_expression(token):
            return True
        match = cls._inr_pattern.fullmatch(token)
        if match is not None:
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer = amount.partition(".")[0]
            groups = integer.split(",")
            if len(groups) > 1 and not (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            ):
                return False
            try:
                return int("".join(groups)) <= cls.max_value
            except ValueError:
                return False
        pkr = cls._pkr_pattern.fullmatch(token)
        if pkr is not None:
            amount = pkr.group("prefix_amount") or pkr.group("suffix_amount")
            integer = amount.translate(cls._digits).partition(".")[0]
            groups = integer.split(",")
            if len(groups) > 1 and not (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            ):
                return False
            if any(len(group) > 1 and group.startswith("0") for group in groups):
                return False
            try:
                return int("".join(groups)) <= cls.max_value
            except ValueError:
                return False
        usd = cls._usd_pattern.fullmatch(token)
        if usd is not None:
            amount = usd.group("prefix_amount") or usd.group("suffix_amount")
            integer, _, fraction = amount.partition(".")
            groups = integer.split(",")
            if len(groups) > 1:
                western = 1 <= len(groups[0]) <= 3 and all(
                    len(group) == 3 for group in groups[1:]
                )
                indian = (
                    1 <= len(groups[0]) <= 2
                    and len(groups[-1]) == 3
                    and all(len(group) == 2 for group in groups[1:-1])
                )
                if not (western or indian):
                    return False
            if any(len(group) > 1 and group.startswith("0") for group in groups):
                return False
            try:
                return int("".join(groups)) <= cls.max_value and len(fraction) <= 2
            except ValueError:
                return False
        return BaseNumberNormalizer._is_supported_decimal_percent_expression(
            token,
            max_value=cls.max_value,
            decimal_separators=(".",),
            grouping_separators=(",",),
            allow_positive_sign=True,
        )

    def _replace_pkr(self, text: str) -> str:
        """Render explicit Pakistani-rupee amounts in Gujarati."""

        def replace(match: regex.Match[str]) -> str:
            sign = match.group("sign")
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, decimal_mark, fraction = amount.translate(self._digits).partition(
                "."
            )
            groups = integer.split(",")
            if len(groups) > 1 and not (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            ):
                return match.group()
            if any(len(group) > 1 and group.startswith("0") for group in groups):
                return match.group()
            value = int("".join(groups))
            if value > self.max_value:
                return match.group()
            currency = "પાકિસ્તાની રૂપિયો" if value == 1 else "પાકિસ્તાની રૂપિયા"
            words = f"{self._spell(value)} {currency}"
            if decimal_mark and int(fraction):
                paisa = int(fraction.ljust(2, "0"))
                words += f" {self._spell(paisa)} પૈસા"
            if sign in {"-", "−"}:
                return f"ઋણ {words}"
            return f"ધન {words}" if sign == "+" else words

        return self._pkr_pattern.sub(replace, text)

    def _replace_usd(self, text: str) -> str:
        """Expand explicit USD/US$ amounts using sourced Gujarati forms."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_numeric_expression(match.group()):
                return match.group()
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, dot, fraction = amount.partition(".")
            groups = integer.split(",")
            value = int("".join(groups))
            words = f"{self._spell(value)} અમેરિકી ડોલર"
            if dot and int(fraction):
                cents = int(fraction.ljust(2, "0"))
                words += f" {self._spell(cents)} સેન્ટ"
            sign = match.group("sign")
            if sign in {"-", "−"}:
                words = "ઋણ " + words
            elif sign == "+":
                words = "ધન " + words
            return words

        return self._usd_pattern.sub(replace, text)

    def _replace_inr(self, text: str) -> str:
        def replace(match: regex.Match[str]) -> str:
            sign = match.group("sign")
            amount = match.group("prefix_amount") or match.group("suffix_amount")
            integer, dot, fraction = amount.partition(".")
            groups = integer.split(",")
            if len(groups) > 1 and not (
                1 <= len(groups[0]) <= 2
                and all(len(group) == 2 for group in groups[1:-1])
                and len(groups[-1]) == 3
            ):
                return match.group()
            value = int("".join(groups))
            if value > self.max_value:
                return match.group()
            words = self._spell(value)
            if value == 1:
                words += " રૂપિયો"
            elif value or not (dot and int(fraction)):
                words += " રૂપિયા"
            if dot and int(fraction):
                paise = int(fraction.ljust(2, "0"))
                words += " " + self._spell(paise) + " પૈસા"
            if sign in {"-", "−"}:
                words = "ઋણ " + words
            elif sign == "+":
                words = "ધન " + words
            return words

        return self._inr_pattern.sub(replace, text)

    def _replace(self, match: re.Match[str]) -> str:
        value = int(match.group().translate(self._digits))
        return self._spell(value) if value <= self.max_value else match.group()

    def _under_thousand(self, value: int) -> str:
        if value < 100:
            return self._small[value]
        hundreds, remainder = divmod(value, 100)
        if remainder == 0 and hundreds == 1:
            return "સો"
        words = [self._hundreds[hundreds]]
        if remainder:
            words.append(self._small[remainder])
        return " ".join(words)

    def _spell(self, value: int) -> str:
        if value < 100:
            return self._small[value]
        words = []
        for scale, name in self._scales:
            count, value = divmod(value, scale)
            if count:
                if count == 1:
                    words.append(name)
                else:
                    words.extend((self._under_thousand(count), name))
        if value:
            words.append(self._under_thousand(value))
        return " ".join(words)


class GujaratiWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert sourced Gujarati cardinal phrases to digits.

    Attributes:
        digits_to_words_normalizer_class: Reverse converter supplying canonical forms.
    """

    digits_to_words_normalizer_class = GujaratiDigitsToWordsNumberNormalizer
    max_value = GujaratiDigitsToWordsNumberNormalizer.max_value

    # The irregular cardinal vocabulary is listed independently by Omniglot.
    # Pearson's Gujarati specification supplies the fused hundreds and scale
    # examples. Aliases below are limited to forms explicitly listed there.
    _small = {
        word: value
        for value, word in enumerate(
            (
                "શૂન્ય",
                "એક",
                "બે",
                "ત્રણ",
                "ચાર",
                "પાંચ",
                "છ",
                "સાત",
                "આઠ",
                "નવ",
                "દસ",
                "અગિયાર",
                "બાર",
                "તેર",
                "ચૌદ",
                "પંદર",
                "સોળ",
                "સત્તર",
                "અઢાર",
                "ઓગણિસ",
                "વીસ",
                "એકવીસ",
                "બાવીસ",
                "તેવીસ",
                "ચોવીસ",
                "પચ્ચીસ",
                "છવીસ",
                "સત્તાવીસ",
                "અઠ્ઠાવીસ",
                "ઓગણત્રીસ",
                "ત્રીસ",
                "એકત્રીસ",
                "બત્રીસ",
                "તેત્રીસ",
                "ચોત્રીસ",
                "પાંત્રીસ",
                "છત્રીસ",
                "સડત્રીસ",
                "અડત્રીસ",
                "ઓગણચાલીસ",
                "ચાલીસ",
                "એકતાલીસ",
                "બેતાલીસ",
                "ત્રેતાલીસ",
                "ચુંમાલીસ",
                "પિસ્તાલીસ",
                "છેતાલીસ",
                "સુડતાલીસ",
                "અડતાલીસ",
                "ઓગણપચાસ",
                "પચાસ",
                "એકાવન",
                "બાવન",
                "ત્રેપન",
                "ચોપન",
                "પંચાવન",
                "છપ્પન",
                "સત્તાવન",
                "અઠ્ઠાવન",
                "ઓગણસાઠ",
                "સાઈઠ",
                "એકસઠ",
                "બાસઠ",
                "ત્રેસઠ",
                "ચોસઠ",
                "પાંસઠ",
                "છાસઠ",
                "સડસઠ",
                "અડસઠ",
                "અગણોસિત્તેર",
                "સિત્તેર",
                "એકોતેર",
                "બોતેર",
                "તોતેર",
                "ચુમોતેર",
                "પંચોતેર",
                "છોતેર",
                "સિત્યોતેર",
                "ઇઠ્યોતેર",
                "ઓગણાએંસી",
                "એંસી",
                "એક્યાસી",
                "બ્યાસી",
                "ત્યાસી",
                "ચોર્યાસી",
                "પંચાસી",
                "છ્યાસી",
                "સિત્યાસી",
                "ઈઠ્યાસી",
                "નેવ્યાસી",
                "નેવું",
                "એકાણું",
                "બાણું",
                "ત્રાણું",
                "ચોરાણું",
                "પંચાણું",
                "છન્નું",
                "સત્તાણું",
                "અઠ્ઠાણું",
                "નવ્વાણું",
            )
        )
    }
    _aliases = {
        "ઓગણીસ": 19,
        "ત્રેવીસ": 23,
        "પચીસ": 25,
        "સત્યાવીસ": 27,
        "સાડત્રીસ": 37,
        "આડત્રીસ": 38,
    }
    _hundreds = {
        "સો": 100,
        "એકસો": 100,
        "બસો": 200,
        "ત્રણસો": 300,
        "ચારસો": 400,
        "પાંચસો": 500,
        "છસો": 600,
        "સાતસો": 700,
        "આઠસો": 800,
        "નવસો": 900,
    }
    _extended_hundreds = {"અગિયારસો": 1_100, "બારસો": 1_200}
    _scales = {
        "નિખર્વ": 100_000_000_000,
        "ખર્વ": 10_000_000_000,
        "અબજ": 1_000_000_000,
        "કરોડ": 10_000_000,
        "લાખ": 100_000,
        "હજાર": 1_000,
    }
    _months = frozenset(
        {
            "જાન્યુઆરી",
            "ફેબ્રુઆરી",
            "માર્ચ",
            "એપ્રિલ",
            "મે",
            "જૂન",
            "જુલાઈ",
            "ઓગસ્ટ",
            "સપ્ટેમ્બર",
            "ઓક્ટોબર",
            "નવેમ્બર",
            "ડિસેમ્બર",
        }
    )
    _unsupported_context = {
        "રૂપિયો",
        "રૂપિયા",
        "રૂપિયે",
        "પૈસા",
        "ડોલર",
        "ડૉલર",
        "ડોલરમાં",
        "ડૉલરમાં",
        "યુરો",
        "યુરોમાં",
        "પાઉન્ડ",
        "સેન્ટ",
        "ટકા",
        "પ્રતિશત",
        "દશાંશ",
        "બિંદુ",
        "તારીખ",
        "તારીખે",
        "તારીખના",
        "સન",
        "સંવત",
        "વિક્રમ",
        "વાગ્યે",
    } | _months
    _unsupported_number_prefix_words = frozenset({"સન", "સંવત", "વિક્રમ"})
    _unsupported_number_context_words = frozenset(_unsupported_context)
    # Ordinals listed in Omniglot's Gujarati table and Pearson Edexcel's
    # Gujarati specification. Reject a cardinal span immediately before one
    # so an unsupported ordinal phrase is not partly changed.
    _ordinal_words = frozenset(
        {
            "પહેલું",
            "પ્રથમ",
            "બીજું",
            "ત્રીજું",
            "ત્રીજા",
            "ચોથું",
            "ચોથા",
            "પાંચમું",
            "પાંચમી",
            "પાંચમાં",
            "છઠ્ઠું",
            "છઠ્ઠા",
            "સાતમું",
            "સાતમાં",
            "આઠમું",
            "આઠમાં",
            "નવમું",
            "નવમાં",
            "દસમું",
            "દસમાં",
            "અગિયારમું",
            "અગિયારમાં",
            "બારમું",
            "બારમાં",
            "તેરમું",
            "તેરમાં",
            "ચૌદમો",
            "પંદરમી",
            "સોળમા",
            "સત્તરમી",
            "અઢારમું",
            "ઓગણીસમી",
            "વીસમી",
            "એકવીસમું",
        }
    )

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return (
            word in cls._small
            or word in cls._aliases
            or word in cls._hundreds
            or word in cls._extended_hundreds
            or word in cls._scales
            or word == "ને"
            or word in cls._unsupported_context
        )

    @classmethod
    def _can_start_number(cls, word: str) -> bool:
        return word != "ને" and cls._is_number_word(word)

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        """Keep bare ``એક`` unless a comma list makes its numeric use clear.

        Gujarati ``એક`` can individualize a noun much like an indefinite
        article, so a one-token match before a noun is ambiguous. Longer
        cardinal compounds remain eligible. A comma-delimited numeric list
        supplies numeric context for the one-token form.
        """
        if not super()._accept_number_span_in_text(text, matches, words, start, end):
            return False
        if end < len(words) and words[end] in cls._ordinal_words:
            return False
        if end != start + 1 or words[start] != "એક":
            return True

        previous_is_number = start and cls._is_number_word(words[start - 1])
        previous_gap = (
            text[matches[start - 1].end() : matches[start].start()] if start else ""
        )
        following_gap = (
            text[matches[start].end() : matches[start + 1].start()]
            if start + 1 < len(matches)
            else ""
        )
        is_final_list_item = start + 1 == len(
            matches
        ) or cls._contains_sentence_boundary(following_gap)
        if (
            previous_is_number
            and "," in previous_gap
            and not previous_gap.replace(",", "").strip()
            and is_final_list_item
        ):
            return True
        if end < len(matches):
            gap = text[matches[end - 1].end() : matches[end].start()]
            if (
                cls._is_number_word(cls._normalize_word(matches[end].group()))
                and "," in gap
                and not gap.replace(",", "").strip()
            ):
                return True
        return False

    @classmethod
    def _parse_under_thousand(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse one attested Gujarati sub-thousand group."""
        if start >= len(words):
            return None
        word = words[start]
        if word in cls._hundreds:
            value, end = cls._hundreds[word], start + 1
            if end < len(words) and (
                words[end] in cls._small or words[end] in cls._aliases
            ):
                remainder = cls._small.get(words[end], cls._aliases.get(words[end]))
                if not 1 <= remainder < 100:
                    return None
                value += remainder
                end += 1
            return value, end

        if word in cls._extended_hundreds:
            return cls._extended_hundreds[word], start + 1

        if word in cls._small or word in cls._aliases:
            return cls._small.get(word, cls._aliases.get(word)), start + 1
        return None

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        """Parse Gujarati cardinal groups with descending Indian scales."""
        total = 0
        previous_scale = cls.max_value + 1
        i = start
        parsed_any = False
        while i < len(words):
            if words[i] in cls._scales:
                if i != start:
                    # Bare scale words are valid cardinals on their own, but
                    # two adjacent scales do not establish a multiplier for
                    # the later one (for example, ``કરોડ લાખ``). Require an
                    # expressed coefficient for every scale after the first.
                    return None
                chunk, end = 1, i
            else:
                parsed = cls._parse_under_thousand(words, i)
                if parsed is None:
                    return None
                chunk, end = parsed
                if total and chunk == 0:
                    return None

            if end < len(words) and words[end] in cls._scales:
                scale = cls._scales[words[end]]
                if scale >= previous_scale or not 1 <= chunk <= 999:
                    return None
                total += chunk * scale
                previous_scale = scale
                i = end + 1
                parsed_any = True
                if i < len(words) and words[i] == "ને":
                    if scale != 1_000:
                        return None
                    i += 1
                    if i >= len(words):
                        return None
                if i < len(words) and not cls._is_number_word(words[i]):
                    break
                continue

            total += chunk
            i = end
            parsed_any = True
            break

        if not parsed_any or i == start or total > cls.max_value:
            return None
        if i < len(words) and words[i] in cls._unsupported_context:
            return None
        return total, i
