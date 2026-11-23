"""ILK CALISTIRILACAK BETIK.

Veri setinin kolon adlarini bulur. Ciktisina gore build_sample.py icindeki
COLUMNS ve GAME_FIELDS eslemelerini dolduracaksin.

Calistirma:  python src/corpus/inspect_data.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.config import DATA_ROOT, OUTPUT_DIR  # noqa: E402

# Kolon adi tahmin listeleri - aradigimiz alanlar farkli veri setlerinde
# farkli adlarla geciyor, o yuzden anahtar kelimeyle ariyoruz.
ARANAN = {
    "tavsiye bayragi": ["voted_up", "recommend", "rating", "review_score", "voted", "is_positive"],
    "komik oy": ["funny"],
    "faydali oy": ["votes_up", "helpful", "weighted_vote"],
    "tarih": ["timestamp", "created", "date", "updated", "posted"],
    "oynama suresi": ["playtime", "hours", "played"],
    "dil": ["language", "lang"],
    "metin": ["review", "text", "content", "comment", "body"],
    "yorum kimligi": ["recommendationid", "review_id", "reviewid", "id"],
}


def review_csv_leri_bul(root: Path):
    """Oyun basina yorum dosyalari: adi rakamla baslayan CSV'ler (AppID_sayi.csv)."""
    hepsi = list(root.glob("**/*.csv"))
    return [p for p in hepsi if p.stem and p.stem[0].isdigit()]


def kolonlari_ara(kolonlar):
    kucuk = [k.lower() for k in kolonlar]
    sonuc = {}
    for etiket, anahtarlar in ARANAN.items():
        sonuc[etiket] = [kolonlar[i] for i, k in enumerate(kucuk)
                         if any(a in k for a in anahtarlar)]
    return sonuc


def main():
    satirlar = []

    def yaz(s=""):
        print(s)
        satirlar.append(str(s))

    yaz(f"DATA_ROOT: {DATA_ROOT}")
    if not DATA_ROOT.exists():
        yaz("HATA: bu klasor yok. .env dosyasindaki DATA_ROOT degerini kontrol et.")
        return

    # --- Yorum dosyalari ---
    csvler = review_csv_leri_bul(DATA_ROOT)
    yaz(f"Bulunan yorum dosyasi: {len(csvler)}")
    if not csvler:
        yaz("Rakamla baslayan CSV bulunamadi. Klasor yapisini kontrol et.")
        return

    # En kucugunu ac, hizli olsun
    dosya = min(csvler, key=lambda p: p.stat().st_size)
    yaz(f"Incelenen dosya: {dosya.name}  ({dosya.stat().st_size / 1e6:.2f} MB)")
    yaz(f"Tam yol: {dosya}")
    yaz()

    ornek = pd.read_csv(dosya, nrows=5)

    yaz("--- SUTUNLAR ---")
    for s in ornek.columns:
        yaz(f"  {s}  ({ornek[s].dtype})")
    yaz()

    yaz("--- ILK SATIR ---")
    yaz(ornek.iloc[0].to_string()[:1500])
    yaz()

    yaz("--- ARAMA SONUCU ---")
    for etiket, bulunan in kolonlari_ara(list(ornek.columns)).items():
        yaz(f"  {etiket:16s}: {bulunan if bulunan else 'YOK'}")
    yaz()

    # Tavsiye bayragi adayi kolonlarin benzersiz degerleri - hangisi oldugunu
    # anlamanin en kesin yolu bu. Iki farkli deger varsa aradigimiz odur.
    yaz("--- ADAY KOLONLARIN DEGERLERI (ilk 2000 satir) ---")
    genis = pd.read_csv(dosya, nrows=2000)
    for s in genis.columns:
        benzersiz = genis[s].dropna().unique()
        if 1 < len(benzersiz) <= 6:
            yaz(f"  {s}: {list(benzersiz)[:6]}")
    yaz()

    # --- games.json ---
    gj = list(DATA_ROOT.glob("**/games.json"))
    if not gj:
        yaz("games.json bulunamadi.")
    else:
        yaz(f"--- games.json ({gj[0].stat().st_size / 1e6:.1f} MB) ---")
        with open(gj[0], encoding="utf-8") as f:
            oyunlar = json.load(f)
        if isinstance(oyunlar, dict):
            ilk = next(iter(oyunlar))
            yaz(f"  Tip: sozluk, {len(oyunlar)} oyun, ornek anahtar: {ilk}")
            icerik = oyunlar[ilk]
            yaz(f"  Bir oyunun alanlari: {list(icerik.keys()) if isinstance(icerik, dict) else type(icerik)}")
            if isinstance(icerik, dict):
                yaz(f"  Ornek kayit: {json.dumps(icerik, ensure_ascii=False)[:700]}")
        elif isinstance(oyunlar, list):
            yaz(f"  Tip: liste, {len(oyunlar)} oyun")
            yaz(f"  Bir oyunun alanlari: {list(oyunlar[0].keys())}")
            yaz(f"  Ornek kayit: {json.dumps(oyunlar[0], ensure_ascii=False)[:700]}")

    rapor = OUTPUT_DIR / "inspect_report.txt"
    rapor.write_text("\n".join(satirlar), encoding="utf-8")
    print(f"\nRapor yazildi: {rapor}")


if __name__ == "__main__":
    main()
