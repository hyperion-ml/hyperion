"""Independently sourced Azerbaijani decimal, sign, percent, and currency forms.

Decimal and percent examples follow Öztopçu, *Elementary Azerbaijani*,
Unit 8's number table:
https://www.theswissbay.ch/pdf/Books/Linguistics/Mega%20linguistics%20pack/Turkic/Azerbaijani%2C%20Elementary%20%28%C3%96ztop%C3%A7u%29.pdf

Sign wording follows Azerbaijan's Grade 6 mathematics text:
https://www.trims.edu.az/noduploads/book/quot-riyaziyyat-quot-fanni-uzra-6-ci-sinif-ucun-darslik-1-ci-hissa-1753345751-492-backup.pdf

The manat/qəpik relationship follows the Central Bank of Azerbaijan:
https://www.cbar.az/page-73/questions-and-answers

The Iranian rial's Azerbaijani name is listed by Azerbaijan's State Statistical
Committee as ``İran rialı`` (IRR):
https://www.azstat.gov.az/tesnifat/cedeveller/valyuta.jsp?parm=valyuta
AZLEKS explains that Azerbaijani nouns after cardinal numerals remain singular:
https://azleks.az/index.php/en/dictionary/mueyyen-miqdar-saylari
"""

from hyperion.text_norm.azerbaijani_number_normalizer import (
    AzerbaijaniDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.azerbaijani_text_normalizer import AzerbaijaniTextNormalizer


def test_azerbaijani_decimal_conventions_through_hundredths() -> None:
    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    examples = {
        "0,1": "sıfır tam onda bir",
        "2,3": "iki tam onda üç",
        "4,25": "dörd tam yüzdə iyirmi beş",
    }
    for source, expected in examples.items():
        assert normalize(source) == expected


def test_azerbaijani_signs_and_percentages() -> None:
    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    assert normalize("+3") == "müsbət üç"
    assert normalize("−3") == "mənfi üç"
    assert normalize("10%") == "on faiz"
    assert normalize("95%") == "doxsan beş faiz"
    assert normalize("−2,5%") == "mənfi iki tam onda beş faiz"


def test_azerbaijani_manat_and_qepik_amounts() -> None:
    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    assert normalize("AZN 1,05") == "bir manat beş qəpik"
    assert normalize("₼2,50") == "iki manat əlli qəpik"
    assert normalize("AZN 0,01") == "sıfır manat bir qəpik"
    assert AzerbaijaniTextNormalizer()("Məbləğ: ₼2,50.") == (
        "məbləğ iki manat əlli qəpik"
    )


def test_azerbaijani_whole_unit_iranian_rial_amounts() -> None:
    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    assert normalize("IRR 1") == "bir İran rialı"
    assert normalize("2 IRR") == "iki İran rialı"
    assert normalize("−IRR 25") == "mənfi iyirmi beş İran rialı"


def test_azerbaijani_unsupported_precision_and_currency_stay_unchanged() -> None:
    normalize = AzerbaijaniDigitsToWordsNumberNormalizer()
    for source in (
        "2,345",
        "6,8750",
        "AZN 1,005",
        "$12",
        "IRR 1,25",
        "RUB 1,00",
    ):
        assert normalize(source) == source
