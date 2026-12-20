"""Conservative Persian and English normalization shared by indexing and search."""

import re
import unicodedata

# Exact word forms only. Keep unknown Latin names, English words and SKUs intact.
_FINGLISH = {
    "کفش": "kafsh kafshe kafshh kafsha kafsham kafshaye",
    "کتونی": "katooni katoni katooniye katuni katoony katouni",
    "پیاده‌روی": "piaderavi piaderoyi piaderoy piaderaviye",
    "دویدن": "davidan davidane doidan",
    "پهن": "pahn",
    "پنجه": "panje panjeh",
    "راحت": "rahat raahat",
    "ضدآب": "zedab zedeab zedabb zedabbi",
    "ضد": "zede",
    "آب": "ab aab",
    "باران": "baroon baran baroun baruni barooni",
    "سایز": "sayz saiz saayz",
    "سفید": "sefid sefeed sefidam safid",
    "مشکی": "meshki meshky siah siyah",
    "نقره‌ای": "noghrei noghreei noghreyi",
    "قرمز": "ghermez ghermezesh qermez",
    "سرمه‌ای": "sormei sormeyi",
    "بژ": "bezh",
    "آبی": "abi aabi",
    "سبز": "sabz",
    "کوله": "koole kule kole kooleh",
    "پشتی": "poshti poshty",
    "کوله‌پشتی": "kooleposhti koleposhti kuleposhti",
    "کیف": "kif kife kifam keef",
    "سبک": "sabok saboke",
    "سفر": "safar safare",
    "روزه": "rooze ruze",
    "کت": "kot kote",
    "کاپشن": "kapshan kapshen",
    "شلوار": "shalvar shalvaar",
    "هدفون": "hadafon hadafoon headphoneha",
    "هندزفری": "handsfree hendsfree",
    "پوست": "poost pooste pust",
    "حساس": "hasas hassas",
    "عطر": "atr atre",
    "بدون": "bedoon bedune bedoone bedone bedun",
    "آفتاب": "aftab aftaab",
    "ضدآفتاب": "zedeaftab zedaftab",
    "چراغ": "cheragh cheraq",
    "میز": "miz mize",
    "مطالعه": "motalee motale",
    "نور": "noor noore nur",
    "بطری": "botri botry",
    "قمقمه": "ghomghome",
    "نشتی": "nashti",
    "چای": "chai chay chaei",
    "گرم": "garm garme",
    "شال": "shal shale",
    "شیشه": "shishe",
    "پنجره": "panjere panjereye",
    "استایل": "estayl estayle",
    "ویدیو": "vidio",
    "تست": "teste",
    "پست": "poste",
    "صدا": "seda sedaye",
    "حذف": "hazfe hazf",
    "ماشین": "mashin mashinaye",
    "دوچرخه": "docharkhe docharkheh",
    "بیمارستان": "bimarestan",
    "شیفت": "shifte",
    "درد": "dard",
    "خیس": "khis kheis",
    "توی": "tooye tuye",
    "واسه": "vase vaseye",
    "برای": "baraye bara baray",
    "میخوام": "mikham mikhaam",
    "یه": "ye",
    "اون": "oon oun",
    "روی": "rooye ruye",
}
LATIN = {form: word for word, forms in _FINGLISH.items() for form in forms.split()}
CHARS = str.maketrans("يىك٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "ییک01234567890123456789")
MARKS = re.compile(r"[\u0640\u064b-\u065f\u0670\u200e\u200f\u202a-\u202e\u2066-\u2069]")
COMPOUNDS = re.compile(
    r"\b(ضد آب|ضد آفتاب|کوله پشتی|پیاده روی|لپ تاپ|سرمه ای|نقره ای|میلی لیتر|راه راه|رینگ لایت)\b"
)
WORDS = re.compile(r"[^\W_]+")
PERSIAN = re.compile("[آ-ی]")
# Category aliases are exact, separate from free-text expansion.
CATEGORIES = {
    "shoes": "کفش کتانی کتونی shoe",
    "bags": "کیف bag",
    "jackets": "کت کاپشن ژاکت jacket",
    "pants": "شلوار",
    "lighting": "روشنایی چراغ",
    "audio": "صوتی",
    "skincare": "پوست",
    "drinkware": "نوشیدنی",
    "accessories": "اکسسوری",
}
CATEGORY = {w: key for key, words in CATEGORIES.items() for w in words.split()}
CATEGORY.update(
    {
        "لوازم جانبی": "accessories",
        "مراقبت پوست": "skincare",
        "مراقبت از پوست": "skincare",
    }
)
TERMS = {
    "نایکی": "nike",
    "نایک": "nike",
    "ایر": "air",
    "فورس": "force",
    "وان": "1",
    "سفید": "white",
    "مشکی": "black",
    "سیاه": "black",
    "قرمز": "red",
    "سرمهای": "navy",
    "نقرهای": "silver",
    "بژ": "beige",
    "آبی": "blue",
    "خاکستری": "grey",
    "طوسی": "grey",
    "زرد": "yellow",
    "ضدآب": "waterproof",
    "پهن": "wide",
    "راحت": "comfortable",
    "پیادهروی": "walking",
    "دویدن": "running",
    "بارون": "rain",
    "باران": "rain",
    "سبک": "lightweight",
    "کولهپشتی": "backpack",
    "کوله": "backpack",
    "کفش": "shoes",
    "کتونی": "shoes",
    "کتانی": "shoes",
    "کاپشن": "jackets",
    "کت": "jackets",
    "ژاکت": "jackets",
    "کیف": "bags",
    "شلوار": "pants",
    "shoe": "shoes",
    "bag": "bags",
    "jacket": "jackets",
    "headphone": "headphones",
    "earbud": "earbuds",
    "هدفون": "headphones",
    "ایرباد": "earbuds",
    "هندزفری": "earbuds",
    "نویز": "noise",
    "ضدآفتاب": "sunscreen",
    "حساس": "sensitive",
    "مات": "matte",
    "پوست": "skin",
    "لپتاپ": "laptop",
    "میلیلیتر": "ml",
    "لیتر": "l",
    "سایز": "size",
    "ویدیو": "video",
    "ویدیوی": "video",
    "ویدئو": "video",
    "فیلم": "video",
    "پست": "post",
    "کلیپ": "clip",
    "تست": "test",
    "بررسی": "review",
    "استایل": "outfit",
    "آموزش": "tutorial",
    "تور": "tour",
    "ریلز": "reel",
    "بائو": "bao",
    "لی": "lee",
}
STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "by",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "s",
        "that",
        "the",
        "this",
        "to",
        "with",
        "و",
        "یا",
        "به",
        "از",
        "برای",
        "واسه",
        "با",
        "که",
        "تو",
        "توی",
        "تویی",
        "در",
        "روی",
        "یه",
        "یک",
        "این",
        "اون",
        "آن",
        "را",
        "رو",
        "هم",
        "می",
        "میخوام",
        "دارم",
        "من",
        "های",
        "ها",
    ]
)


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold().translate(CHARS)
    return " ".join(MARKS.sub("", value).replace("\u200c", " ").split())


def rewrite(text: str) -> str:
    """Map known Latin spellings to Persian for multilingual semantic search."""
    text = normalize(text)
    text = re.sub(r"\bpiadeh? (?:ravi|roy|rooy|rovi)\b", "پیاده روی", text)
    text = re.sub(r"\bzede?[ -]a+b\b", "ضد آب", text)
    text = re.sub(r"\bzede?[ -]a+fta+b\b", "ضد آفتاب", text)
    return normalize(WORDS.sub(lambda m: LATIN.get(m[0], m[0]), text))


def category_key(value: str) -> str:
    key = COMPOUNDS.sub(lambda m: m[0].replace(" ", ""), rewrite(value))
    return CATEGORY.get(key, key)


def tokens(text: str) -> tuple[str, ...]:
    value = re.sub(r"(?<=[آ-ی])(?=[a-z0-9])|(?<=[a-z0-9])(?=[آ-ی])", " ", rewrite(text))
    value = COMPOUNDS.sub(lambda m: m[0].replace(" ", ""), value)
    value = re.sub(
        r"\b([0-9]+)\s*(ml|l|g|kg|میلیلیتر|لیتر|گرم|کیلوگرم)\b", r"\1 \2", value
    )
    value = re.sub(
        r"(?<=\d) (?:گرم|کیلوگرم)\b", lambda m: " kg" if "کیلو" in m[0] else " g", value
    )
    terms = [TERMS.get(word, word) for word in WORDS.findall(value) if word not in STOP]
    return tuple(terms)
