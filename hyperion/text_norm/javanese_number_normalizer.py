"""Javanese cardinal normalization across Ngoko and Krama registers.

Javanese rupiah subunit vocabulary is supported by KBJI's ``sen`` entry and
Poerwadarminta's *Bausastra Jawa* entry for ``rupiyah``. Monetary input follows
the explicit IDR period-grouping/comma-decimal convention documented by EYD V.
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


class JavaneseDigitsToWordsNumberNormalizer(DigitsToWordsNumberNormalizer):
    """Normalize Javanese cardinal expressions to a selected register.

    Attributes:
        register: Canonical number register, either ``ngoko`` or ``krama``.
        max_value: Largest supported nonnegative cardinal value.
    """

    max_value = 999_999_999_999
    _units = {
        "ngoko": {
            0: "das",
            1: "siji",
            2: "loro",
            3: "telu",
            4: "papat",
            5: "lima",
            6: "enem",
            7: "pitu",
            8: "wolu",
            9: "sanga",
        },
        "krama": {
            0: "das",
            1: "setunggal",
            2: "kalih",
            3: "tiga",
            4: "sekawan",
            5: "gangsal",
            6: "nem",
            7: "pitu",
            8: "wolu",
            9: "sanga",
        },
    }
    _teens = {
        "ngoko": {
            11: "sewelas",
            12: "rolas",
            13: "telulas",
            14: "patbelas",
            15: "limalas",
            16: "nembelas",
            17: "pitulas",
            18: "wolulas",
            19: "sangalas",
        },
        "krama": {
            11: "sewelas",
            12: "kalih welas",
            13: "tiga welas",
            14: "sekawan welas",
            15: "gangsal welas",
            16: "nembelas",
            17: "pitulas",
            18: "wolulas",
            19: "sangalas",
        },
    }
    _tens = {
        "ngoko": {
            2: "rong puluh",
            3: "telung puluh",
            4: "patang puluh",
            5: "sèket",
            6: "sewidak",
            7: "pitung puluh",
            8: "wolung puluh",
            9: "sangang puluh",
        },
        "krama": {
            2: "kalih dasa",
            3: "tigang dasa",
            4: "kawan dasa",
            5: "sèket",
            6: "sewidak",
            7: "pitung dasa",
            8: "wolung dasa",
            9: "sangang dasa",
        },
    }
    # Javanese-language examples attest amounts in rupiah (``... ewu rupiah``).
    # Accept only explicit IDR markers: Javanese is spoken across regions and
    # the language alone must not select a currency.
    _IDR_AMOUNT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-])"
        r"(?P<sign>[+\-−]?)(?:(?P<prefix>Rp|IDR)\s*(?P<prefix_sign>[+\-−]?)\s*"
        r"(?P<amount>\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)(?:,(?P<fraction>\p{Nd}{1,2}))?|"
        r"(?P<suffix_amount>\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)(?:,(?P<suffix_fraction>\p{Nd}{1,2}))?\s*"
        r"(?P<suffix>IDR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}]|[.,]\p{Nd})",
        flags=regex.IGNORECASE,
    )
    _IDR_AMOUNT_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?P<sign>[+\-−]?)(?:"
        r"(?:Rp|IDR)\s*[+\-−]?\s*\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*|"
        r"\p{Nd}+(?:[.,:/+\-−]\p{Nd}+)*\s*IDR)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )
    _NEGATIVE_CARDINAL_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[-−])(?P<digits>\p{Nd}+)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}:/+\-−]|[.,]\p{Nd})"
    )
    _DECIMAL_PERCENT_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}.,:/+\-−])"
        r"(?P<sign>[+\-−]?)(?P<integer>\p{Nd}{1,3}(?:\.\p{Nd}{3})+|\p{Nd}+)"
        r"(?:,(?P<fraction>\p{Nd}+))?\s*(?P<percent>%?)"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}%‰\-−]|[.,:]\p{Nd})"
    )
    _ARITHMETIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])"
        r"[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?\s*"
        r"(?:\+|−|-|×|x|X|÷|/)\s*[+\-−]?\p{Nd}+(?:[.,]\p{Nd}+)?"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])"
    )
    _IDR_SCIENTIFIC_CANDIDATE_PATTERN = regex.compile(
        r"(?<![\p{L}\p{M}\p{N}\p{Pc}])(?:"
        r"[+\-−]?(?:Rp|IDR)\s*[+\-−]?\s*"
        r"(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))|"
        r"[+\-−]?(?:\p{Nd}+(?:,\p{Nd}+)?|,\p{Nd}+)"
        r"(?:[eE][+\-−]?\p{Nd}+|\s*[xX×*·⋅]\s*10(?:\^[+\-−]?\p{Nd}+|\*\*[+\-−]?\p{Nd}+))\s*(?:Rp|IDR))"
        r"(?![\p{L}\p{M}\p{N}\p{Pc}])",
        flags=regex.IGNORECASE,
    )

    def __init__(self, register: str = "ngoko") -> None:
        """Initialize with the output register used for both scripts.

        Args:
            register: ``ngoko`` or ``krama``; defaults to ``ngoko``.

        Raises:
            ValueError: If the register is unsupported.
        """
        if register not in self._units:
            raise ValueError("register must be 'ngoko' or 'krama'")
        self.register = register

    def __call__(self, text: str) -> str:
        """Canonicalize recognized word expressions and expand digit tokens.

        Args:
            text: Javanese text containing numbers.

        Returns:
            Text with recognized cardinals rendered in the selected register.
        """
        text, protected = self.protect_unsupported_numbers(text)
        text = self._replace_idr_amounts(text)
        text = BaseNumberNormalizer._replace_scientific_expressions(
            text, self._replace_scientific
        )
        text = self._replace_decimal_percentages(text)
        # Use the language-specific parser to canonicalize validated number
        # words before expanding digit spans. This keeps both register inputs
        # and larger scales in sync with the same ambiguity and context rules.
        text = JavaneseWordToDigitsNumberNormalizer(register=self.register)(text)
        text = self._replace_negative_cardinals(text)
        text = self._unicode_sub(
            r"(?<![\w.,:/+-])\d+(?![\w:/+-]|[.,](?=\d))",
            self._replace_digits,
            text,
        )
        return BaseNumberNormalizer.restore_protected_numbers(text, protected)

    def _replace_decimal_percentages(self, text: str) -> str:
        """Render comma decimals and percentages using Javanese conventions."""

        def replace(match: regex.Match[str]) -> str:
            fraction = match.group("fraction")
            percent = bool(match.group("percent"))
            sign = match.group("sign")
            if fraction is None and not percent and not sign:
                return match.group()
            integer_text = match.group("integer")
            integer_digits = "".join(
                str(unicodedata.decimal(char)) for char in integer_text if char != "."
            )
            if (len(integer_digits) > 1 and integer_digits.startswith("0")) or int(
                integer_digits
            ) > self.max_value:
                return match.group()
            words = self._spell(int(integer_digits))
            if fraction is not None:
                fraction_digits = "".join(
                    str(unicodedata.decimal(char)) for char in fraction
                )
                if len(fraction_digits) > 18:
                    return match.group()
                digit_words = " ".join(
                    self._units[self.register][int(digit)] for digit in fraction_digits
                )
                words = f"{words} koma {digit_words}"
            if percent:
                words = f"{words} persen"
            if sign in {"-", "−"}:
                words = f"minus {words}"
            elif sign == "+":
                words = f"positif {words}"
            return words

        return self._DECIMAL_PERCENT_PATTERN.sub(replace, text)

    @classmethod
    def _is_supported_idr_amount(cls, token: str) -> bool:
        """Validate an explicitly marked amount, including negative IDR."""
        match = cls._IDR_AMOUNT_PATTERN.fullmatch(token)
        if match is None:
            return False
        if match.group("sign") and match.group("prefix_sign"):
            return False
        amount = match.group("amount") or match.group("suffix_amount")
        try:
            value = int(
                "".join(str(unicodedata.decimal(c)) for c in amount if c != ".")
            )
        except (TypeError, ValueError):
            return False
        digits = amount.replace(".", "")
        return value <= cls.max_value and not (
            len(digits) > 1 and digits.startswith("0")
        )

    @classmethod
    def _is_supported_negative_cardinal(cls, token: str) -> bool:
        """Return whether a signed standalone integer has a supported value."""
        match = cls._NEGATIVE_CARDINAL_PATTERN.fullmatch(token)
        if match is None:
            return False
        digits = "".join(
            str(unicodedata.decimal(char)) for char in match.group("digits")
        )
        return (len(digits) == 1 or not digits.startswith("0")) and int(
            digits
        ) <= cls.max_value

    @classmethod
    def _is_supported_decimal_percent(cls, token: str) -> bool:
        """Return whether a decimal or percentage can be rendered safely."""
        match = cls._DECIMAL_PERCENT_PATTERN.fullmatch(token)
        if match is None:
            return False
        integer_digits = "".join(
            str(unicodedata.decimal(char))
            for char in match.group("integer")
            if char != "."
        )
        fraction = match.group("fraction")
        sign = match.group("sign") or ""
        if (len(integer_digits) > 1 and integer_digits.startswith("0")) or int(
            integer_digits
        ) > cls.max_value:
            return False
        if fraction is not None and len(fraction) > 18:
            return False
        return (
            fraction is not None
            or bool(match.group("percent"))
            or sign in {"-", "−", "+"}
        )

    @classmethod
    def _is_supported_number(cls, token: str) -> bool:
        """Check supported IDR, negative cardinal, decimal, and percent forms."""
        return (
            cls._scientific_components(token) is not None
            or cls._is_supported_idr_amount(token)
            or cls._is_supported_negative_cardinal(token)
            or cls._is_supported_decimal_percent(token)
        )

    @classmethod
    def protect_unsupported_numbers(cls, text: str) -> tuple[str, list[str]]:
        """Preserve unsupported forms but admit supported Javanese numbers."""
        return BaseNumberNormalizer.protect_unsupported_numbers(
            text,
            supported_pattern=cls._is_supported_number,
            additional_pattern=regex.compile(
                rf"(?:{cls._IDR_AMOUNT_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._ARITHMETIC_CANDIDATE_PATTERN.pattern}|"
                rf"{cls._IDR_AMOUNT_PATTERN.pattern}|"
                rf"{cls._IDR_SCIENTIFIC_CANDIDATE_PATTERN.pattern})",
                flags=cls._IDR_AMOUNT_CANDIDATE_PATTERN.flags
                | cls._ARITHMETIC_CANDIDATE_PATTERN.flags
                | cls._IDR_AMOUNT_PATTERN.flags
                | cls._IDR_SCIENTIFIC_CANDIDATE_PATTERN.flags,
            ),
        )

    @classmethod
    def _scientific_components(cls, token: str):
        """Parse standard Javanese scientific literals without evaluating them.

        The Javanese comma is the decimal separator. Scientific notation uses
        a normalized coefficient from 1 through (but not including) 10.
        Explicit positive signs use ``positif`` as the conventional math term.
        """
        parts = BaseNumberNormalizer._parse_scientific_components(
            token, decimal_separator=",", max_value=cls.max_value
        )
        if parts is None:
            return None
        sign, integer_digits, _, _, _ = parts
        if integer_digits not in {str(value) for value in range(1, 10)}:
            return None
        return parts

    def _replace_scientific(self, match: regex.Match[str]) -> str:
        """Render scientific notation using a documented Javanese math convention."""
        if regex.search(r"(?i)(?:Rp|IDR)\s*$", match.string[: match.start()]):
            return match.group()
        parts = self._scientific_components(match.group())
        if parts is None:
            return match.group()
        sign, integer_digits, fraction_digits, exponent_sign, exponent_digits = parts
        mantissa = self._spell(int(integer_digits))
        if fraction_digits:
            fraction_words = " ".join(
                self._units[self.register][int(digit)] for digit in fraction_digits
            )
            mantissa += f" koma {fraction_words}"
        if sign in {"-", "−"}:
            mantissa = f"minus {mantissa}"
        elif sign == "+":
            mantissa = f"positif {mantissa}"
        exponent = self._spell(int(exponent_digits))
        if exponent_sign in {"-", "−"}:
            exponent = f"minus {exponent}"
        elif exponent_sign == "+":
            exponent = f"positif {exponent}"
        return f"{mantissa} ping sepuluh pangkat {exponent}"

    def _replace_negative_cardinals(self, text: str) -> str:
        """Render supported negative integers using the sourced minus term."""

        def replace(match: regex.Match[str]) -> str:
            if not self._is_supported_negative_cardinal(match.group()):
                return match.group()
            value = int(
                "".join(
                    str(unicodedata.decimal(char)) for char in match.group("digits")
                )
            )
            return f"minus {self._spell(value)}"

        return self._NEGATIVE_CARDINAL_PATTERN.sub(replace, text)

    def _replace_idr_amounts(self, text: str) -> str:
        """Render explicitly marked rupiah amounts in the selected register."""

        def replace(match: regex.Match[str]) -> str:
            amount = match.group("amount") or match.group("suffix_amount")
            fraction = match.group("fraction") or match.group("suffix_fraction")
            integer_text = amount.replace(".", "")
            try:
                digits = "".join(
                    str(unicodedata.decimal(char)) for char in integer_text
                )
                value = int(digits)
            except (TypeError, ValueError):
                return match.group()
            sign = match.group("sign") or match.group("prefix_sign") or ""
            if not self._is_supported_idr_amount(match.group()):
                return match.group()
            sen = int(fraction.ljust(2, "0")) if fraction is not None else 0
            words = f"{self._spell(value)} rupiah"
            if sen:
                words = f"{words} {self._spell(sen)} sen".strip()
            if sign in {"-", "−"}:
                words = f"minus {words}"
            elif sign == "+":
                words = f"positif {words}"
            return words

        return self._IDR_AMOUNT_PATTERN.sub(replace, text)

    def _replace_digits(self, match: re.Match[str]) -> str:
        value = int(match.group())
        return match.group() if value > self.max_value else self._spell(value)

    def _under_100(self, value: int) -> str:
        units = self._units[self.register]
        if value < 10:
            return units[value]
        if value == 10:
            return "sepuluh" if self.register == "ngoko" else "sedasa"
        if value < 20:
            return self._teens[self.register][value]
        if 21 <= value < 30:
            remainder = value - 20
            if value == 21:
                return "selikur"
            if value == 22 and self.register == "ngoko":
                return "rolikur"
            if value == 24:
                return "patlikur" if self.register == "ngoko" else "kawan likur"
            if value == 26:
                return "nem likur"
            if value == 25:
                return "selawé" if self.register == "ngoko" else "selangkung"
            prefix = units[remainder]
            if self.register == "ngoko" and remainder == 2:
                prefix = "rong"
            if self.register == "krama" and value == 23:
                # TUFS lists ``tiga likur`` for 23; ``tigang`` is used in
                # forms such as ``tigang dasa`` but is not the cited 23 form.
                prefix = "tiga"
            elif self.register == "krama" and remainder == 3:
                prefix = "tigang"
            return f"{prefix} likur"
        tens, remainder = divmod(value, 10)
        phrase = self._tens[self.register][tens]
        return phrase if not remainder else f"{phrase} {units[remainder]}"

    def _scale_multiplier(self, value: int) -> str:
        """Render the attested combining form before a named scale."""
        if value in range(2, 10):
            forms = {
                "ngoko": {
                    2: "rong",
                    3: "telung",
                    4: "patang",
                    5: "limang",
                    6: "nem",
                    7: "pitung",
                    8: "wolung",
                    9: "sangang",
                },
                "krama": {
                    2: "kalih",
                    3: "tigang",
                    4: "kawan",
                    5: "gangsal",
                    6: "nem",
                    7: "pitung",
                    8: "wolu",
                    9: "sanga",
                },
            }
            return forms[self.register][value]
        return self._under_1000(value)

    def _under_1000(self, value: int) -> str:
        if value < 100:
            return self._under_100(value)
        hundreds, remainder = divmod(value, 100)
        if hundreds == 1:
            prefix = "satus" if self.register == "ngoko" else "setunggal atus"
        else:
            prefix = f"{self._scale_multiplier(hundreds)} atus"
        return prefix if not remainder else f"{prefix} {self._under_100(remainder)}"

    def _spell(self, value: int) -> str:
        if value >= 1_000_000_000:
            billions, remainder = divmod(value, 1_000_000_000)
            if billions == 1:
                prefix = "samilyar" if self.register == "ngoko" else "setunggal milyar"
            else:
                prefix = f"{self._scale_multiplier(billions)} milyar"
            return prefix if not remainder else f"{prefix} {self._spell(remainder)}"
        if value >= 1_000_000:
            millions, remainder = divmod(value, 1_000_000)
            if millions == 1:
                prefix = "sayuta" if self.register == "ngoko" else "setunggal yuta"
            else:
                multiplier = self._scale_multiplier(millions)
                prefix = f"{multiplier} yuta"
            if remainder:
                return f"{prefix} {self._spell(remainder)}"
            return prefix
        if value < 1000:
            return self._under_1000(value)
        thousands, remainder = divmod(value, 1000)
        if thousands == 1 and self.register == "ngoko":
            prefix = "sèwu"
        elif thousands == 1:
            prefix = "setunggal èwu"
        elif thousands == 100:
            # TUFS lists ``satus èwu`` for 100,000 in both registers.
            prefix = "satus èwu"
        else:
            prefix = f"{self._scale_multiplier(thousands)} èwu"
        if remainder:
            return f"{prefix} {self._under_1000(remainder)}"
        return prefix


class JavaneseWordToDigitsNumberNormalizer(WordTokenToDigitsNumberNormalizer):
    """Convert validated Ngoko and Krama cardinal phrases to digits.

    The parser uses explicit register variants and place-value rules. Its
    ``register`` option is retained for consistent configuration with the
    paired reverse renderer; both registers remain valid parser inputs.

    Attributes:
        digits_to_words_normalizer_class: Paired digit-to-words renderer.
        max_value: Largest supported nonnegative cardinal value.
        register: Configured output register used by the paired renderer.
    """

    digits_to_words_normalizer_class = JavaneseDigitsToWordsNumberNormalizer
    max_value = JavaneseDigitsToWordsNumberNormalizer.max_value
    # The TUFS grammar gives these as introductions to date and clock
    # expressions. A cardinal after them is not normalized in isolation.
    _unsupported_number_prefix_words = frozenset(
        {
            "jam",
            "pukul",
            "taun",
            "tahun",
            "tanggal",
            "kaping",
            "plus",
            "minus",
            "negatif",
        }
    )
    _unsupported_number_context_words = frozenset(
        {
            "luwih",
            "langkung",
            "kurang",
            "kirang",
            "setengah",
            "saprapat",
            "saprasekawan",
            "koma",
            "plus",
            "tambah",
            "ditambah",
            "dikurangi",
            "dibagi",
            "kali",
            "persen",
            "percent",
            "rupiah",
            "ringgit",
            "dolar",
            "dollar",
            "yen",
            "euro",
            "pound",
            "dhuwit",
            "januari",
            "januwari",
            "fébruari",
            "pèbruari",
            "maret",
            "april",
            "mèi",
            "mei",
            "juni",
            "juli",
            "agustus",
            "september",
            "oktober",
            "novèmber",
            "nopèmber",
            "désèmber",
        }
    )
    _units = {
        # KBJI lists ``das`` as the zero sign (angka nol); Omniglot records
        # ``nul`` as the spoken zero form in both registers.
        "das": 0,
        "nul": 0,
        "siji": 1,
        "setunggal": 1,
        "loro": 2,
        "kalih": 2,
        "telu": 3,
        "tiga": 3,
        "tigang": 3,
        "papat": 4,
        "kawan": 4,
        "sekawan": 4,
        "sakawan": 4,
        "lima": 5,
        "gangsal": 5,
        "enem": 6,
        "nem": 6,
        "pitu": 7,
        "wolu": 8,
        "sanga": 9,
        "ro": 2,
        "rong": 2,
        "telung": 3,
        "pat": 4,
        "patang": 4,
        "limang": 5,
        "pitung": 7,
        "wolung": 8,
        "sangang": 9,
    }
    _small_phrases = {
        ("sepuluh",): 10,
        ("sapuluh",): 10,
        ("sedasa",): 10,
        ("sadasa",): 10,
        ("sewelas",): 11,
        ("sawelas",): 11,
        ("satunggal", "welas"): 11,
        ("rolas",): 12,
        ("ro", "welas"): 12,
        ("kalih", "welas"): 12,
        ("kalihwelas",): 12,
        ("telulas",): 13,
        ("telu", "welas"): 13,
        ("tiga", "welas"): 13,
        ("tigangwelas",): 13,
        ("patbelas",): 14,
        ("pat", "welas"): 14,
        ("sekawan", "welas"): 14,
        ("sakawan", "welas"): 14,
        ("sekawanwelas",): 14,
        ("limalas",): 15,
        ("lima", "welas"): 15,
        ("gangsal", "welas"): 15,
        ("gangsalwelas",): 15,
        ("nem", "belas"): 16,
        ("nembelas",): 16,
        ("enem", "welas"): 16,
        ("pitulas",): 17,
        ("pitu", "welas"): 17,
        ("wolulas",): 18,
        ("wolu", "welas"): 18,
        ("sangalas",): 19,
        ("sanga", "welas"): 19,
        ("rong", "puluh"): 20,
        ("kalih", "dasa"): 20,
        ("rongpuluh",): 20,
        ("kalihdasa",): 20,
        ("salikur",): 21,
        ("selikur",): 21,
        ("setunggallikur",): 21,
        ("ro", "likur"): 22,
        ("rong", "likur"): 22,
        ("kalih", "likur"): 22,
        ("kalihlikur",): 22,
        ("rolikur",): 22,
        ("rorikur",): 22,
        ("telung", "likur"): 23,
        ("telu", "likur"): 23,
        ("tiga", "likur"): 23,
        ("telulikur",): 23,
        ("tiganglikur",): 23,
        ("patang", "likur"): 24,
        ("pat", "likur"): 24,
        ("patlikur",): 24,
        ("kawan", "likur"): 24,
        ("sekawan", "likur"): 24,
        ("sekawanlikur",): 24,
        ("salawe",): 25,
        ("salawé",): 25,
        ("selawé",): 25,
        ("salangkung",): 25,
        ("nem", "likur"): 26,
        ("enem", "likur"): 26,
        ("nemlikur",): 26,
        ("pitung", "likur"): 27,
        ("pitu", "likur"): 27,
        ("pitulikur",): 27,
        ("wolung", "likur"): 28,
        ("wolu", "likur"): 28,
        ("wolulikur",): 28,
        ("sangang", "likur"): 29,
        ("sanga", "likur"): 29,
        ("sangalikur",): 29,
        ("telung", "puluh"): 30,
        ("tigang", "dasa"): 30,
        ("telungpuluh",): 30,
        ("tigangdasa",): 30,
        ("patangpuluh",): 40,
        ("patangdasa",): 40,
        ("sèket",): 50,
        ("seket",): 50,
        ("saikĕt",): 50,
        ("sewidak",): 60,
        ("sawidak",): 60,
        ("pitung", "puluh"): 70,
        ("pitung", "dasa"): 70,
        ("pitungpuluh",): 70,
        ("pitungdasa",): 70,
        ("wolung", "puluh"): 80,
        ("wolung", "dasa"): 80,
        ("wolungpuluh",): 80,
        ("wolungdasa",): 80,
        ("sangang", "puluh"): 90,
        ("sangang", "dasa"): 90,
        ("sangangpuluh",): 90,
        ("sangangdasa",): 90,
        # The academic source documents these as rare, fixed subtractive
        # alternatives (40−5, 50−5, and 60−5).
        ("pat", "sasur"): 35,
        ("limang", "sasur"): 45,
        ("nem", "sasur"): 55,
    }
    _tens = {
        ("rong", "puluh"): 20,
        ("kalih", "dasa"): 20,
        ("telung", "puluh"): 30,
        ("tigang", "dasa"): 30,
        ("patang", "puluh"): 40,
        ("sekawan", "dasa"): 40,
        ("kawan", "dasa"): 40,
        ("sèket",): 50,
        ("seket",): 50,
        ("saikĕt",): 50,
        ("sewidak",): 60,
        ("sawidak",): 60,
        ("pitung", "puluh"): 70,
        ("pitung", "dasa"): 70,
        ("wolung", "puluh"): 80,
        ("wolung", "dasa"): 80,
        ("sangang", "puluh"): 90,
        ("sangang", "dasa"): 90,
    }
    _hundred_scales = {"atus": 100}
    _thousand_scales = {
        "ewu": 1_000,
        "èwu": 1_000,
        "sèwu": 1_000,
        "sewu": 1_000,
        "saiwu": 1_000,
    }
    _million_scales = {
        "yuta": 1_000_000,
        "sayuta": 1_000_000,
        "seyuta": 1_000_000,
    }
    _billion_scales = {
        "milyar": 1_000_000_000,
        "samilyar": 1_000_000_000,
        "semilyar": 1_000_000_000,
    }
    _single_ambiguous_words = set(_units) - {"das", "nul"}
    _count_context_words = {
        "taun",
        "tahun",
        "dina",
        "dinten",
        "jam",
        "kilo",
        "mèter",
        "meter",
    }

    def __init__(self, register: str = "ngoko") -> None:
        """Initialize the configured register while accepting both as input.

        Args:
            register: ``ngoko`` or ``krama``; defaults to ``ngoko``.

        Raises:
            ValueError: If the register is unsupported.
        """
        if register not in {"ngoko", "krama"}:
            raise ValueError("register must be 'ngoko' or 'krama'")
        self.register = register

    @classmethod
    def _is_valid_number_span(
        cls, text: str, matches: list[re.Match[str]], start: int, end: int
    ) -> bool:
        """Keep signed, percent, and currency-symbol expressions intact."""
        return not cls._has_adjacent_unsupported_number_symbol(
            text, matches, start, end
        )

    @classmethod
    def _number_words(cls) -> set[str]:
        words = set(cls._units) | {"welas", "belas", "likur", "puluh", "dasa"}
        words.update(word for phrase in cls._small_phrases for word in phrase)
        words.update(cls._hundred_scales)
        words.update(cls._thousand_scales)
        words.update(cls._million_scales)
        words.update(cls._billion_scales)
        words.update({"satus", "saatus", "sèwu", "sewu", "saiwu", "salapan"})
        return words

    @classmethod
    def _is_number_word(cls, word: str) -> bool:
        return word in cls._number_words()

    @classmethod
    def _accept_number_span_at(cls, words: list[str], start: int) -> bool:
        word = words[start]
        if word in cls._single_ambiguous_words:
            if start + 1 >= len(words):
                return False
            if words[start + 1] not in {
                "welas",
                "belas",
                "likur",
                "puluh",
                "dasa",
                "sasur",
                *cls._hundred_scales,
                *cls._thousand_scales,
                *cls._million_scales,
                *cls._billion_scales,
                *cls._count_context_words,
            }:
                return False
        if word == "salapan":
            return start + 1 < len(words) and words[start + 1] == "dina"
        return cls._is_number_word(word)

    @classmethod
    def _accept_number_span_in_text(
        cls,
        text: str,
        matches: list[re.Match[str]],
        words: list[str],
        start: int,
        end: int,
    ) -> bool:
        if words[start:end] == ["salapan"] and end < len(words):
            gap = text[matches[end - 1].end() : matches[end].start()]
            if words[end] != "dina" or not gap.isspace():
                return False
        return super()._accept_number_span_in_text(text, matches, words, start, end)

    @classmethod
    def _parse_under_100(cls, words: list[str], start: int) -> tuple[int, int] | None:
        for phrase, value in sorted(
            cls._small_phrases.items(), key=lambda item: len(item[0]), reverse=True
        ):
            end = start + len(phrase)
            if tuple(words[start:end]) == phrase:
                if (
                    value >= 20
                    and value % 10 == 0
                    and end < len(words)
                    and words[end] in cls._units
                    and cls._units[words[end]] > 0
                ):
                    return value + cls._units[words[end]], end + 1
                return value, end
        for phrase, value in sorted(
            cls._tens.items(), key=lambda item: len(item[0]), reverse=True
        ):
            end = start + len(phrase)
            if tuple(words[start:end]) != phrase:
                continue
            if (
                end < len(words)
                and words[end] in cls._units
                and cls._units[words[end]] > 0
            ):
                return value + cls._units[words[end]], end + 1
            return value, end
        unit = cls._units.get(words[start]) if start < len(words) else None
        return (unit, start + 1) if unit is not None else None

    @classmethod
    def _parse_under_1000(cls, words: list[str], start: int) -> tuple[int, int] | None:
        if start >= len(words):
            return 0, start
        if words[start] in {"satus", "saatus"}:
            if start + 1 < len(words) and words[start + 1] not in cls._thousand_scales:
                remainder = cls._parse_under_100(words, start + 1)
                if remainder is not None:
                    if remainder[0] == 0:
                        return None
                    return 100 + remainder[0], remainder[1]
            return 100, start + 1
        if words[start : start + 2] == ["satunggal", "atus"]:
            if start + 2 < len(words) and words[start + 2] not in cls._thousand_scales:
                remainder = cls._parse_under_100(words, start + 2)
                if remainder is not None:
                    if remainder[0] == 0:
                        return None
                    return 100 + remainder[0], remainder[1]
            return 100, start + 2
        for scale, multiplier in cls._hundred_scales.items():
            try:
                scale_index = words.index(scale, start)
            except ValueError:
                continue
            if scale_index == start:
                coefficient = 1
            else:
                parsed_coefficient = cls._parse_under_100(words, start)
                if parsed_coefficient is None or parsed_coefficient[1] != scale_index:
                    continue
                coefficient = parsed_coefficient[0]
            if not 1 <= coefficient <= 9:
                continue
            remainder = cls._parse_under_100(words, scale_index + 1)
            if remainder is None:
                return coefficient * multiplier, scale_index + 1
            if remainder[0] == 0:
                return None
            return coefficient * multiplier + remainder[0], remainder[1]
        return cls._parse_under_100(words, start)

    @classmethod
    def _parse_number_words(
        cls, words: list[str], start: int
    ) -> tuple[int, int] | None:
        if start >= len(words):
            return None
        if (
            words[start] == "salapan"
            and start + 1 < len(words)
            and words[start + 1] == "dina"
        ):
            # The official Javanese dictionary attests ``salapan dina`` as a
            # fixed 35-day period, not ``salapan`` as a general cardinal.
            return 35, start + 1
        if words[start] in {"satus", "saatus"} and start + 1 == len(words):
            return 100, start + 1
        if words[start : start + 2] == ["satunggal", "atus"] and start + 2 == len(
            words
        ):
            return 100, start + 2

        stop = start
        number_words = cls._number_words()
        while stop < len(words) and words[stop] in number_words:
            stop += 1
        phrase = words[start:stop]
        billion_scales = [
            i for i, word in enumerate(phrase) if word in cls._billion_scales
        ]
        if len(billion_scales) > 1:
            return None
        if billion_scales:
            index = billion_scales[0]
            if phrase[index] in {"samilyar", "semilyar"}:
                coefficient = 1 if index == 0 else None
            elif index == 0:
                # Unlike the attested fused one-billion forms, bare
                # ``milyar`` is preserved as a scale noun without a coefficient.
                return None
            else:
                coefficient = cls._parse_under_1000(phrase, 0)
            if isinstance(coefficient, tuple):
                if coefficient[1] != index:
                    return None
                coefficient = coefficient[0]
            if coefficient is None or not 1 <= coefficient < 1_000:
                return None
            if index + 1 == len(phrase):
                remainder = (0, index + 1)
            else:
                remainder = cls._parse_number_words(phrase, index + 1)
            if (
                remainder is None
                or remainder[0] >= 1_000_000_000
                or (index + 1 < len(phrase) and remainder[0] == 0)
            ):
                return None
            value = coefficient * 1_000_000_000 + remainder[0]
            end = remainder[1]
        else:
            value = None
            end = 0
        million_scales = [
            i for i, word in enumerate(phrase) if word in cls._million_scales
        ]
        if len(million_scales) > 1:
            return None
        if value is not None:
            pass
        elif million_scales:
            index = million_scales[0]
            if phrase[index] in {"sayuta", "seyuta"}:
                coefficient = 1 if index == 0 else None
            elif index == 0:
                return None
            else:
                coefficient = cls._parse_under_1000(phrase, 0)
            if isinstance(coefficient, tuple):
                if coefficient[1] != index:
                    return None
                coefficient = coefficient[0]
            if coefficient is not None and coefficient < 1:
                return None
            if index + 1 == len(phrase):
                remainder = (0, index + 1)
            else:
                remainder = cls._parse_number_words(phrase, index + 1)
            if (
                coefficient is None
                or remainder is None
                or (index + 1 < len(phrase) and remainder[0] == 0)
            ):
                return None
            if remainder[0] >= 1_000_000:
                return None
            value = coefficient * 1_000_000 + remainder[0]
            end = remainder[1]
        elif any(word in cls._thousand_scales for word in phrase):
            scales = [
                i for i, word in enumerate(phrase) if word in cls._thousand_scales
            ]
            if len(scales) > 1:
                return None
            index = scales[0]
            if index == 0:
                # ``sèwu``/``sewu`` are lexical one-thousand forms. Bare
                # ``ewu`` is only a scale noun and needs an explicit
                # coefficient (``rong ewu``, ``setunggal ewu``, etc.).
                if phrase[index] == "ewu":
                    return None
                coefficient = 1
            else:
                coefficient = cls._parse_under_1000(phrase, 0)
            if isinstance(coefficient, tuple):
                if coefficient[1] != index:
                    return None
                coefficient = coefficient[0]
            if coefficient is not None and coefficient < 1:
                return None
            remainder = cls._parse_under_1000(phrase, index + 1)
            if (
                coefficient is None
                or remainder is None
                or (index + 1 < len(phrase) and remainder[0] == 0)
            ):
                return None
            value = coefficient * 1_000 + remainder[0]
            end = remainder[1]
        else:
            parsed = cls._parse_under_1000(phrase, 0)
            if parsed is None:
                return None
            value, end = parsed
        if end != len(phrase) or value > cls.max_value:
            return None
        return value, stop
