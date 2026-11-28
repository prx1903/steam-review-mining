"""
Yorum temizleme (YEDEK surum).

Ecem'in arayuzuyle ayni imza:
    clean_text(text, keep_negation=True, lemmatize=True) -> str

Ne yapar, sirayla:
  1. Bos / NaN girdiyi yakalar.
  2. Unicode'u duzler (NFKC), kivrik kesme isaretlerini (’ ‘ `) duz ' yapar.
  3. HTML etiketlerini, [b]...[/b] gibi BBCode etiketlerini ve linkleri siler
     (etiketin icindeki yazi kalir).
  4. ☐/☑ sablonlarinda isaretlenmemis (☐) secenekleri atar, isaretlenmisleri (☑) tutar.
     Ornek: "---{Graphics}--- ☐ Good ☑ Beautiful" -> "graphics beautiful"
  5. Kucuk harfe cevirir, kisaltmalari acar: don't -> do not, can't -> can not.
  6. Uzatilmis harfleri kisaltir: soooo -> soo.
  7. Harf ve rakam disindaki her seyi bosluga cevirir (yapisik cumleleri de ayirir).
  8. Etkisiz kelimeleri (the, is, a...) atar. keep_negation=True ise
     not / no / never gibi olumsuzluk kelimeleri ATILMAZ: "not good" anlamini korur.
  9. lemmatize=True ise kelimeleri koke indirir: games -> game, was -> be.
 10. Sonuc bos kalirsa asla "" dondurmez (bkz. BOS_ISARET).

Kurulum: pip install simplemma
Test:    python src/preprocess/clean.py
"""

import html
import re
import unicodedata
from functools import lru_cache

import simplemma
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Temizlik sonrasi hicbir sey kalmazsa donen isaret. Bos metin modelleri bozar.
BOS_ISARET = "empty_review"

# Olumsuzluk kelimeleri: duygu analizinde anlami tersine cevirir, atilmamali.
OLUMSUZLUK = {
    "not", "no", "nor", "never", "none", "nothing", "nobody", "nowhere",
    "neither", "cannot", "without", "against", "but",
}

# sklearn'in hazir Ingilizce etkisiz kelime listesi
ETKISIZ_TUM = frozenset(ENGLISH_STOP_WORDS)
ETKISIZ_OLUMSUZSUZ = frozenset(ENGLISH_STOP_WORDS - OLUMSUZLUK)

# ---- Duzenli ifadeler (bir kez derlenir, hiz icin) ----
KIVRIK = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"'})
HTML_ETIKET = re.compile(r"<[^>]{1,200}>")
BBCODE = re.compile(r"\[/?[a-zA-Z*][a-zA-Z0-9*]{0,9}(=[^\]]{0,100})?\]")
LINK = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
# Isaretlenmemis secenek: ☐ ile baslayip bir sonraki kutuya, "---" ya da "{" isaretine kadar
BOS_KUTU = re.compile(r"[☐□][^☐□☑✅✔{}]*?(?=[☐□☑✅✔{]|---|$)")
DOLU_KUTU = re.compile(r"[☑✅✔]")

# Kisaltmalar. Sira onemli: ozel durumlar (won't, can't) genel "n't" kuralindan once.
KISALTMALAR = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"'s\b"), ""),          # it's / game's: iyelik mi "is" mi ayirt edilemez, atilir
    # Kesme isareti unutulmus yaygin yazimlar
    (re.compile(r"\b(dont|doesnt|didnt|isnt|wasnt|arent|werent|havent|hasnt|wouldnt|shouldnt|couldnt)\b"),
     lambda m: m.group(1)[:-2] + " not"),
    (re.compile(r"\bcant\b"), "can not"),
    (re.compile(r"\bwont\b"), "will not"),
]
UZATMA = re.compile(r"(.)\1{2,}")       # 3+ ayni karakter -> 2
HARF_RAKAM_DISI = re.compile(r"[^a-z0-9]+")


# simplemma sozlugunun bilinen hatalari (ornegin playing -> "playe"). Yeni hata gorursen buraya ekle.
KOK_DUZELTME = {"playing": "play"}


@lru_cache(maxsize=200_000)
def _kok(kelime: str) -> str:
    """Kelimeyi kokune indirir. Ayni kelime tekrar tekrar gelir, sonucu onbellege alinir."""
    if kelime in KOK_DUZELTME:
        return KOK_DUZELTME[kelime]
    return simplemma.lemmatize(kelime, lang="en").lower()


def clean_text(text, keep_negation: bool = True, lemmatize: bool = True,
               remove_stopwords: bool = True) -> str:
    # 1. Bos girdi
    if text is None or (isinstance(text, float) and text != text):   # NaN kontrolu
        return BOS_ISARET
    metin = str(text)

    # 2. Unicode duzleme
    metin = unicodedata.normalize("NFKC", metin).translate(KIVRIK)

    # 3. HTML / BBCode / link
    metin = html.unescape(metin)
    metin = HTML_ETIKET.sub(" ", metin)
    metin = BBCODE.sub(" ", metin)
    metin = LINK.sub(" ", metin)

    # 4. Sablon: isaretsizleri at, isaretli kutuyu bosluga cevir (yazisi kalsin)
    if "☐" in metin or "□" in metin:
        metin = BOS_KUTU.sub(" ", metin)
    metin = DOLU_KUTU.sub(" ", metin)

    # 5. Kucuk harf + kisaltmalar
    metin = metin.lower()
    for kalip, yerine in KISALTMALAR:
        metin = kalip.sub(yerine, metin)

    # 6. Uzatmalar
    metin = UZATMA.sub(r"\1\1", metin)

    # 7. Harf/rakam disi -> bosluk
    kelimeler = HARF_RAKAM_DISI.sub(" ", metin).split()

    # 8. Etkisiz kelimeler
    if remove_stopwords:
        etkisiz = ETKISIZ_OLUMSUZSUZ if keep_negation else ETKISIZ_TUM
        suzulmus = [k for k in kelimeler if k not in etkisiz]
        # Yorum tamamen etkisiz kelimeden olusuyorsa ("it is what it is") hepsini atmak
        # yerine oldugu gibi birak: bos donmektense bir seyler kalsin.
        if suzulmus:
            kelimeler = suzulmus

    # 9. Kok bulma
    if lemmatize:
        kelimeler = [_kok(k) for k in kelimeler]

    # 10. Asla bos donme
    return " ".join(kelimeler) if kelimeler else BOS_ISARET


if __name__ == "__main__":
    ornekler = [
        "This game isn't good at all, I don’t recommend it!!!",
        "TL;DR It's soooo much fun.1) it's hard.2) nothing like Battlefront",
        "---{Graphics}---☐ You forget what reality is☑ Beautiful☐Good---{Audio}---☐ Eargasm☑ Good☐ Bad",
        "[h1]Great[/h1] <br> check https://store.steampowered.com",
        "it is what it is",
        "???",
        None,
        float("nan"),
        "10/10 would buy again",
        "Can't stop playing, won't stop playing",
    ]
    for o in ornekler:
        print(f"{str(o)[:60]!r:65} -> {clean_text(o)!r}")
    print()
    print("keep_negation=False:", clean_text("This game isn't good", keep_negation=False))
    print("lemmatize=False:    ", clean_text("The games were crashing", lemmatize=False))
