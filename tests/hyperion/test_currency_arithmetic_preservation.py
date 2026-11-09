"""Keep currency arithmetic intact instead of verbalizing one operand."""

from hyperion.text_norm.afrikaans_number_normalizer import (
    AfrikaansDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.albanian_number_normalizer import (
    AlbanianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.arabic_number_normalizer import (
    ArabicDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.armenian_number_normalizer import (
    ArmenianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.assamese_number_normalizer import (
    AssameseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.azerbaijani_number_normalizer import (
    AzerbaijaniDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.basque_number_normalizer import (
    BasqueDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.belarusian_number_normalizer import (
    BelarusianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.bosnian_number_normalizer import (
    BosnianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.bulgarian_number_normalizer import (
    BulgarianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.catalan_number_normalizer import (
    CatalanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.chinese_number_normalizer import (
    ChineseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.croatian_number_normalizer import (
    CroatianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.danish_number_normalizer import (
    DanishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.dutch_number_normalizer import (
    DutchDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.estonian_number_normalizer import (
    EstonianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.faroese_number_normalizer import (
    FaroeseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.finnish_number_normalizer import (
    FinnishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.galician_number_normalizer import (
    GalicianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.georgian_number_normalizer import (
    GeorgianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.german_number_normalizer import (
    GermanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.greek_number_normalizer import (
    GreekDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hausa_number_normalizer import (
    HausaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.hungarian_number_normalizer import (
    HungarianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.icelandic_number_normalizer import (
    IcelandicDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.italian_number_normalizer import (
    ItalianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.japanese_number_normalizer import (
    JapaneseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.khmer_number_normalizer import (
    KhmerDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.korean_number_normalizer import (
    KoreanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.latvian_number_normalizer import (
    LatvianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.lithuanian_number_normalizer import (
    LithuanianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malagasy_number_normalizer import (
    MalagasyDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.malay_number_normalizer import (
    MalayDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.maltese_number_normalizer import (
    MalteseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.maori_number_normalizer import (
    MaoriDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.nepali_number_normalizer import (
    NepaliDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.norwegian_number_normalizer import (
    NorwegianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.persian_number_normalizer import (
    PersianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.polish_number_normalizer import (
    PolishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.portuguese_number_normalizer import (
    PortugueseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.punjabi_number_normalizer import (
    PunjabiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.russian_number_normalizer import (
    RussianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.sindhi_number_normalizer import (
    SindhiDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.sinhala_number_normalizer import (
    SinhalaDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.spanish_number_normalizer import (
    SpanishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.sundanese_number_normalizer import (
    SundaneseDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.swedish_number_normalizer import (
    SwedishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tagalog_number_normalizer import (
    TagalogDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tajik_number_normalizer import (
    TajikDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tamil_number_normalizer import (
    TamilDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tatar_number_normalizer import (
    TatarDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.tibetan_number_normalizer import (
    TibetanDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.turkish_number_normalizer import (
    TurkishDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.ukrainian_number_normalizer import (
    UkrainianDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.uzbek_number_normalizer import (
    UzbekDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.welsh_number_normalizer import (
    WelshDigitsToWordsNumberNormalizer,
)
from hyperion.text_norm.yiddish_number_normalizer import (
    YiddishDigitsToWordsNumberNormalizer,
)


def test_currency_arithmetic_is_preserved_before_amount_expansion():
    cases = (
        (AfrikaansDigitsToWordsNumberNormalizer(), "ZAR 1+2"),
        (AlbanianDigitsToWordsNumberNormalizer(), "ALL 1+2"),
        (AssameseDigitsToWordsNumberNormalizer(), "INR 1+2"),
        (AzerbaijaniDigitsToWordsNumberNormalizer(), "AZN 1+2"),
        (BasqueDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (BosnianDigitsToWordsNumberNormalizer(), "BAM 1+2"),
        (BulgarianDigitsToWordsNumberNormalizer(), "BGN 1+2"),
        (CatalanDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (CroatianDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (EstonianDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (FaroeseDigitsToWordsNumberNormalizer(), "DKK 1+2"),
        (GalicianDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (HungarianDigitsToWordsNumberNormalizer(), "HUF 1+2"),
        (IcelandicDigitsToWordsNumberNormalizer(), "ISK 1+2"),
        (KhmerDigitsToWordsNumberNormalizer(), "KHR 1+2"),
        (MaoriDigitsToWordsNumberNormalizer(), "NZD 1+2"),
        (PersianDigitsToWordsNumberNormalizer(), "IRR 1+2"),
        (PunjabiDigitsToWordsNumberNormalizer(), "INR 1+2"),
        (SindhiDigitsToWordsNumberNormalizer(), "PKR 1+2"),
        (SinhalaDigitsToWordsNumberNormalizer(), "LKR 1+2"),
        (SundaneseDigitsToWordsNumberNormalizer(), "IDR 1+2"),
        (TagalogDigitsToWordsNumberNormalizer(), "PHP 1+2"),
        (TajikDigitsToWordsNumberNormalizer(), "TJS 1+2"),
        (TamilDigitsToWordsNumberNormalizer(), "INR 1+2"),
        (TatarDigitsToWordsNumberNormalizer(), "RUB 1+2"),
        (TibetanDigitsToWordsNumberNormalizer(), "CNY 1+2"),
        (UzbekDigitsToWordsNumberNormalizer(), "UZS 1+2"),
        (WelshDigitsToWordsNumberNormalizer(), "GBP 1+2"),
        (YiddishDigitsToWordsNumberNormalizer(), "ILS 1+2"),
        (DutchDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (GermanDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (FinnishDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (SwedishDigitsToWordsNumberNormalizer(), "SEK 1+2"),
        (DanishDigitsToWordsNumberNormalizer(), "DKK 1+2"),
        (DanishDigitsToWordsNumberNormalizer("da-DK"), "kr 1+2"),
        (NorwegianDigitsToWordsNumberNormalizer(), "NOK 1+2"),
        (GreekDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (JapaneseDigitsToWordsNumberNormalizer(), "JPY 1+2"),
        (ChineseDigitsToWordsNumberNormalizer(), "CNY 1+2"),
        (KoreanDigitsToWordsNumberNormalizer(), "KRW 1+2"),
        (NepaliDigitsToWordsNumberNormalizer(), "NPR 1+2"),
        (RussianDigitsToWordsNumberNormalizer(), "RUB 1+2"),
        (PolishDigitsToWordsNumberNormalizer(), "PLN 1+2"),
        (UkrainianDigitsToWordsNumberNormalizer(), "UAH 1+2"),
        (GeorgianDigitsToWordsNumberNormalizer(), "GEL 1+2"),
        (ArmenianDigitsToWordsNumberNormalizer(), "AMD 1+2"),
        (LatvianDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (LithuanianDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (BelarusianDigitsToWordsNumberNormalizer(), "BYN 1+2"),
        (SpanishDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (ItalianDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (PortugueseDigitsToWordsNumberNormalizer(), "1 milhão EUR + 2"),
        (MalayDigitsToWordsNumberNormalizer(), "MYR 1+2"),
        (HausaDigitsToWordsNumberNormalizer(), "NGN 1+2"),
        (MalagasyDigitsToWordsNumberNormalizer(), "MGA 1+2"),
        (MalteseDigitsToWordsNumberNormalizer(), "EUR 1+2"),
        (ArabicDigitsToWordsNumberNormalizer(), "SAR 1+2"),
        (TurkishDigitsToWordsNumberNormalizer(), "TRY 1+2"),
    )
    for normalize, expression in cases:
        assert normalize(expression) == expression
