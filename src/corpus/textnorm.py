"""Metin normalizasyonu ve dil etiketleme. build_sample.py ve check_leakage.py ortak kullanir.

DIL ETIKETLERI
  en          >= 20 harf, lingua Ingilizce dedi
  en_short    < 20 harf, lingua VEYA kelime sikligi kurali Ingilizce dedi
  neutral     < 20 harf, sadece dile ait olmayan oyun argosu (gg, ok, goty...)
  other       >= 20 harf, Ingilizce degil
  other_short < 20 harf, Ingilizce degil
  none        hic harf yok (10/10, sadece emoji, ASCII sanati)

Korpusa girenler: en, en_short, neutral.

NEDEN BOYLE
  - langdetect kisa metinde cokuyor ("good game" -> Somalice).
  - lingua uzun metinde guvenilir ama 2-3 harflik kelimede tahmin yurutuyor.
    Adaylari Steam'in yorum dilleriyle sinirlamak yabanci yorumlarda hatayi sifirladi.
  - Kisa metinlerde ek kanit: kelimenin Ingilizcedeki sikligi diger dillerdekinden
    yuksek mi (wordfreq). Test kumesinde Ingilizce 24/28, yabanci 21/21 dogru.
"""

import re
import unicodedata
from functools import lru_cache

from lingua import Language as L
from lingua import LanguageDetectorBuilder
from wordfreq import zipf_frequency

# Steam'in yorum kabul ettigi diller. Adaylari bunlarla sinirlamak, kisa metinlerin
# Zulu, Tsonga gibi Steam'de hic gecmeyen dillere atanmasini engelliyor.
STEAM_DILLERI = [
    L.ENGLISH, L.CHINESE, L.JAPANESE, L.KOREAN, L.THAI, L.BULGARIAN, L.CZECH, L.DANISH,
    L.GERMAN, L.SPANISH, L.GREEK, L.FRENCH, L.ITALIAN, L.INDONESIAN, L.HUNGARIAN, L.DUTCH,
    L.BOKMAL, L.NYNORSK, L.POLISH, L.PORTUGUESE, L.ROMANIAN, L.RUSSIAN, L.FINNISH,
    L.SWEDISH, L.TURKISH, L.VIETNAMESE, L.UKRAINIAN, L.ARABIC,
]

# Kisa metinde Ingilizceyle karistirilabilecek Latin alfabeli diller (wordfreq kodlari)
RAKIP_DILLER = ["es", "pt", "de", "fr", "it", "pl", "nl", "tr", "cs", "da", "fi",
                "sv", "nb", "hu", "ro", "id", "vi"]

# Her dilden oyuncunun kullandigi, dile ait olmayan argo
NOTR_KELIMELER = {"gg", "ok", "goty", "w", "l", "xd", "lol", "lmao", "ez", "op", "rip",
                  "dlc", "npc", "fps", "rpg", "pvp", "pve", "mmo", "afk"}

KISA_ESIK = 20          # harf sayisi
ZIPF_ESIK = 3.0         # wordfreq: 3 ~ milyonda bir gecen kelime

KORPUSA_GIREN = {"en", "en_short", "neutral"}

_dedektor = None


def _det():
    global _dedektor
    if _dedektor is None:
        _dedektor = LanguageDetectorBuilder.from_languages(*STEAM_DILLERI).build()
    return _dedektor


def harf_sayisi(metin: str) -> int:
    return sum(c.isalpha() for c in metin)


def kelimeler(metin: str):
    return re.findall(r"[^\W\d_]+", metin.lower())


@lru_cache(maxsize=200_000)
def _zipf(kelime: str, dil: str) -> float:
    return zipf_frequency(kelime, dil)


def kelime_sikligi_ingilizce_mi(kelime_listesi) -> bool:
    n = len(kelime_listesi)
    en = sum(_zipf(w, "en") for w in kelime_listesi) / n
    if en < ZIPF_ESIK:
        return False
    rakip = max(sum(_zipf(w, d) for w in kelime_listesi) / n for d in RAKIP_DILLER)
    return en >= rakip


def dilleri_etiketle(metinler):
    """Bir metin listesi alir, her biri icin dil etiketi dondurur."""
    sonuc = [None] * len(metinler)
    harfli = []
    for i, m in enumerate(metinler):
        if harf_sayisi(m) == 0:
            sonuc[i] = "none"
        else:
            harfli.append(i)

    tahminler = _det().detect_languages_in_parallel_of([metinler[i] for i in harfli])

    for i, dil in zip(harfli, tahminler):
        m = metinler[i]
        if harf_sayisi(m) >= KISA_ESIK:
            sonuc[i] = "en" if dil == L.ENGLISH else "other"
            continue
        kalan = [w for w in kelimeler(m) if w not in NOTR_KELIMELER]
        if not kalan:
            sonuc[i] = "neutral"
        elif dil == L.ENGLISH or kelime_sikligi_ingilizce_mi(kalan):
            sonuc[i] = "en_short"
        else:
            sonuc[i] = "other_short"
    return sonuc


def normalize(metin: str) -> str:
    """Sizinti kontrolu icin: buyuk/kucuk harf, noktalama, emoji, bosluk farklarini siler.
    'Good game!!!' ve 'good game' ayni metin sayilir."""
    s = unicodedata.normalize("NFKC", str(metin)).lower()
    s = re.sub(r"[\W_]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()
