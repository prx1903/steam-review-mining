"""Calisma ornegi olusturur: secilen oyunlarin gercek, Ingilizce yorumlari ve sizintisiz split.

Veri seti hakkinda bilinenler (inceleme 23 Kasim 2026):
  - Oyun basina bir CSV: "Game Reviews/Game Reviews/<app_id>_<yorum_sayisi>.csv"
  - Kolonlar: user, playtime, post_date, helpfulness, review, recommend, early_access_review
  - recommend: "Recommended" / "Not Recommended"
  - Dil kolonu YOK -> textnorm.dilleri_etiketle (lingua + kelime sikligi)
  - Komik oy kolonu YOK; sadece helpfulness
  - Yorum kimligi YOK -> app_id * 10^7 + kaynak dosyadaki satir no (kararli)
  - 'user' kolonu kisisel veri, hic okunmuyor

SIZINTI ONLEMLERI
  1. Normalize metni ayni olan butun yorumlar ayni bolume gider ("gg" x 300 dahil).
  2. --unseen-games K: K oyun tamamen test_unseen olur; bu oyunlarin, diger oyunlarda
     da gecen metinleri test_unseen'den cikarilir.
  3. Sonucu check_leakage.py ile dogrula.

NOT: Resmi korpus ve split'ler Ipek'in isi. Bu betik ve check_leakage.py ona da verilebilir.

Calistirma:  python src/corpus/build_sample.py --games 3 --per-game 2000
Tam korpus:  python src/corpus/build_sample.py --games 20 --per-game 5000 --unseen-games 4
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus.textnorm import KORPUSA_GIREN, dilleri_etiketle, normalize  # noqa: E402
from db.config import DATA_ROOT, SAMPLE_DIR  # noqa: E402

COLUMNS = {
    "text_raw": "review",
    "voted_up": "recommend",
    "created_at": "post_date",
    "votes_up": "helpfulness",
    "playtime_at_review": "playtime",   # saat, ondalikli
}

GAME_FIELDS = {
    "app_id": "__key__",
    "name": "name",
    "release_date": "release_date",
    "genre": "genres",
    "price": "price",
    "age_rating": "required_age",
}

ETIKET = {"recommended": True, "not recommended": False}
CARPAN = 10_000_000
ORANLAR = (("train", 0.70), ("val", 0.15), ("test", 0.15))


# ---------------------------------------------------------------- veri okuma
def review_csv_leri():
    sonuc = []
    for p in DATA_ROOT.glob("**/Game Reviews/*.csv"):
        m = re.fullmatch(r"(\d+)_(\d+)", p.stem)
        if m:
            sonuc.append((int(m.group(1)), int(m.group(2)), p))
    return sonuc


def oyun_metadatasi():
    gj = next(DATA_ROOT.glob("**/games.json"), None)
    if gj is None:
        raise SystemExit("games.json bulunamadi, DATA_ROOT'u kontrol et.")
    with open(gj, encoding="utf-8") as f:
        ham = json.load(f)

    kayitlar = []
    for anahtar, oyun in ham.items():
        if not isinstance(oyun, dict):
            continue
        satir = {b: (anahtar if o == "__key__" else oyun.get(o)) for b, o in GAME_FIELDS.items()}
        turler = satir["genre"] if isinstance(satir["genre"], list) else []
        satir["genre"] = ", ".join(turler) if turler else None
        satir["primary_genre"] = turler[0] if turler else "Unknown"
        pos, neg = oyun.get("positive") or 0, oyun.get("negative") or 0
        satir["neg_ratio"] = neg / (pos + neg) if (pos + neg) else None
        kayitlar.append(satir)

    df = pd.DataFrame(kayitlar)
    df["app_id"] = pd.to_numeric(df["app_id"], errors="coerce")
    df = df.dropna(subset=["app_id"]).astype({"app_id": "int64"})
    df["release_date"] = pd.to_datetime(df["release_date"], format="mixed", errors="coerce").dt.date
    return df


# ---------------------------------------------------------------- oyun secimi
def bant(oran):
    if oran is None or pd.isna(oran):
        return "bilinmiyor"
    return "cok_pozitif" if oran < 0.10 else ("karisik" if oran < 0.30 else "olumsuz")


def oyun_sec(adaylar, oyunlar, n, seed):
    """Olumsuz oran bantlari arasinda sirayla, her bantta farkli tur tercih ederek sec.
    Sadece cok sevilen oyunlari alirsak olumsuz yorum neredeyse hic kalmiyor."""
    bilgi = oyunlar.set_index("app_id")
    tur, oran = bilgi["primary_genre"].to_dict(), bilgi["neg_ratio"].to_dict()

    bantlar = {}
    for c in adaylar:
        bantlar.setdefault(bant(oran.get(c[0])), []).append(c)
    bantlar.pop("bilinmiyor", None)

    rng = random.Random(seed)
    for liste in bantlar.values():
        rng.shuffle(liste)
    sira = [b for b in ("olumsuz", "karisik", "cok_pozitif") if bantlar.get(b)]

    secilen, kullanilan_tur = [], set()
    while len(secilen) < n and any(bantlar[b] for b in sira):
        for b in sira:
            if not bantlar[b] or len(secilen) >= n:
                continue
            liste = bantlar[b]
            idx = next((i for i, c in enumerate(liste) if tur.get(c[0]) not in kullanilan_tur), 0)
            secim = liste.pop(idx)
            kullanilan_tur.add(tur.get(secim[0]))
            secilen.append(secim)
    return secilen, tur, oran


def gorulmeyen_sec(secilen, oran, k, seed):
    """Gorulmeyen oyunlari olumsuz oran bantlarindan sirayla sec.
    Rastgele secimde tek bir oyunun karakteri genelleme skorunu belirliyordu
    (testte tek gorulmeyen oyun %52 pozitif cikti, digerleri %81)."""
    rng = random.Random(seed)
    bantlar = {}
    for app_id, _, _ in secilen:
        bantlar.setdefault(bant(oran.get(app_id)), []).append(app_id)
    for liste in bantlar.values():
        rng.shuffle(liste)
    sira = [b for b in ("olumsuz", "karisik", "cok_pozitif") if bantlar.get(b)]
    sonuc = []
    while len(sonuc) < k and any(bantlar[b] for b in sira):
        for b in sira:
            if bantlar[b] and len(sonuc) < k:
                sonuc.append(bantlar[b].pop())
    return set(sonuc)


# ---------------------------------------------------------------- yorumlar
def oyun_yorumlari(app_id, yol, per_game, seed):
    df = pd.read_csv(yol, usecols=list(COLUMNS.values()))
    df["src_row"] = range(len(df))
    df = df.rename(columns={v: k for k, v in COLUMNS.items()})
    df = df.dropna(subset=["text_raw"])
    df["text_raw"] = df["text_raw"].astype(str)
    df = df[df["text_raw"].str.strip() != ""]

    # Hepsine dil tespiti yapmak pahali; karistirip gerektigi kadarina bakiyoruz
    df = df.sample(frac=1.0, random_state=seed)
    toplanan, sayac, baslangic, parca = [], Counter(), 0, per_game * 2
    while sum(len(t) for t in toplanan) < per_game and baslangic < len(df):
        dilim = df.iloc[baslangic:baslangic + parca].copy()
        dilim["language"] = dilleri_etiketle(dilim["text_raw"].tolist())
        sayac.update(dilim["language"])
        toplanan.append(dilim[dilim["language"].isin(KORPUSA_GIREN)])
        baslangic += parca

    sonuc = pd.concat(toplanan).head(per_game) if toplanan else df.head(0)
    sonuc = sonuc.assign(app_id=app_id, review_id=app_id * CARPAN + sonuc["src_row"])
    return sonuc.drop(columns=["src_row"]), sayac


def tarih_coz(seri):
    s = seri.astype(str)
    yilli = s.str.contains(r"\b(?:19|20)\d{2}\b", regex=True)
    return pd.to_datetime(s.where(yilli), format="mixed", errors="coerce"), int((~yilli).sum())


# ---------------------------------------------------------------- sizintisiz split
def grup_bolme(df, seed):
    """Ayni normalize metne sahip yorumlari tek parca halinde bolumlere dagitir.
    Gruplar once cogunluk etiketine gore iki katmana ayrilir (pozitif agirlikli /
    negatif agirlikli), her katman ayri bolunur: boylece 'just monika' x181 gibi
    buyuk gruplar bolumlerin pozitif oranini kaydirmaz.
    Her grup, hedefine en uzak bolume gider."""
    gruplar = df.groupby("norm").agg(n=("voted_up", "size"), pozitif=("voted_up", "mean"))
    gruplar["katman"] = gruplar["pozitif"] >= 0.5
    atama = {}
    for _, katman in gruplar.groupby("katman"):
        katman = katman.sample(frac=1.0, random_state=seed)
        toplam = katman["n"].sum()
        hedef = {ad: o * toplam for ad, o in ORANLAR}
        dolu = {ad: 0 for ad, _ in ORANLAR}
        for norm, n in katman["n"].items():
            ad = max(hedef, key=lambda a: hedef[a] - dolu[a])
            atama[norm] = ad
            dolu[ad] += n
    return df["norm"].map(atama)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--per-game", type=int, default=2000)
    ap.add_argument("--unseen-games", type=int, default=0,
                    help="egitimde hic gorulmeyecek oyun sayisi (tam korpusta 4)")
    ap.add_argument("--max-reviews", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    csvler = review_csv_leri()
    if not csvler:
        raise SystemExit(f"Yorum dosyasi bulunamadi. DATA_ROOT: {DATA_ROOT}")

    alt = args.per_game * 3
    adaylar = [c for c in csvler if alt <= c[1] <= args.max_reviews]
    print(f"{len(csvler)} oyun dosyasi, {len(adaylar)} tanesi {alt}-{args.max_reviews} yorum araliginda")

    print("games.json okunuyor...")
    oyunlar = oyun_metadatasi()
    secilen, tur, oran = oyun_sec(adaylar, oyunlar, args.games, args.seed)

    print(f"\nSecilen {len(secilen)} oyun:")
    parcalar, toplam_sayac = [], Counter()
    for app_id, _, yol in secilen:
        df, sayac = oyun_yorumlari(app_id, yol, args.per_game, args.seed)
        parcalar.append(df)
        toplam_sayac.update(sayac)
        ad = oyunlar.loc[oyunlar["app_id"] == app_id, "name"]
        ad = ad.iloc[0] if len(ad) else "?"
        print(f"  {app_id:>8}  {tur.get(app_id, '?'):<12} olumsuz %{100 * (oran.get(app_id) or 0):>4.1f}  "
              f"{len(df):>5} alindi / {sum(sayac.values()):>5} taranan  {ad}")

    taranan = sum(toplam_sayac.values())
    print("\nTaranan yorumlarin dil etiketleri:")
    for etiket, n in toplam_sayac.most_common():
        isaret = "korpusa girer" if etiket in KORPUSA_GIREN else "cikarildi"
        print(f"  {etiket:12s} {n:>6}  %{100 * n / taranan:5.1f}  {isaret}")

    yorumlar = pd.concat(parcalar, ignore_index=True).drop_duplicates(subset=["review_id"])

    yorumlar["voted_up"] = yorumlar["voted_up"].astype(str).str.strip().str.lower().map(ETIKET)
    if yorumlar["voted_up"].isna().any():
        print(f"UYARI: {int(yorumlar['voted_up'].isna().sum())} satirda etiket cozulemedi, atiliyor.")
        yorumlar = yorumlar.dropna(subset=["voted_up"])
    yorumlar["voted_up"] = yorumlar["voted_up"].astype(bool)

    yorumlar["created_at"], yilsiz = tarih_coz(yorumlar["created_at"])
    if yilsiz:
        print(f"Not: {yilsiz} yorumun tarihinde yil yok, tarih bos birakildi.")

    # ------------------------------------------------------------ sizinti
    yorumlar["norm"] = yorumlar["text_raw"].map(normalize)
    tekrar = yorumlar["norm"].duplicated(keep=False)
    print(f"\nTekrar eden metin: {int(tekrar.sum())} yorum "
          f"({yorumlar.loc[tekrar, 'norm'].nunique()} farkli metin), %{100 * tekrar.mean():.1f}")
    print("En sik tekrar edenler:", yorumlar["norm"].value_counts().head(8).to_dict())

    yorumlar["split_name"] = None
    if args.unseen_games:
        gorulmeyen = gorulmeyen_sec(secilen, oran, args.unseen_games, args.seed)
        g_maske = yorumlar["app_id"].isin(gorulmeyen)
        egitim_metinleri = set(yorumlar.loc[~g_maske, "norm"])
        sizan = g_maske & yorumlar["norm"].isin(egitim_metinleri)
        print("\nGorulmeyen oyunlar:", ", ".join(
            f"{a} ({bant(oran.get(a))})" for a in sorted(gorulmeyen)))
        print(f"  Bu oyunlarda olup diger oyunlarda da gecen {int(sizan.sum())} yorum test_unseen'den cikarildi.")
        yorumlar = yorumlar[~sizan].copy()
        g_maske = yorumlar["app_id"].isin(gorulmeyen)
        yorumlar.loc[g_maske, "split_name"] = "test_unseen"
        yorumlar.loc[~g_maske, "split_name"] = grup_bolme(yorumlar[~g_maske], args.seed)
    else:
        yorumlar["split_name"] = grup_bolme(yorumlar, args.seed)

    print("\nBolumler:")
    ozet = yorumlar.groupby("split_name").agg(yorum=("review_id", "size"),
                                              pozitif=("voted_up", "mean"))
    for ad, r in ozet.iterrows():
        print(f"  {ad:12s} {int(r.yorum):>6} yorum  pozitif %{100 * r.pozitif:.1f}")

    # ------------------------------------------------------------ yaz
    splits = yorumlar[["review_id", "split_name"]]
    yorumlar["text_clean"] = None   # Ecem'in temizleme modulu dolduracak
    yorumlar = yorumlar[["review_id", "app_id", "text_raw", "text_clean", "voted_up",
                         "created_at", "votes_up", "playtime_at_review", "language"]]
    oyun_tablosu = oyunlar[oyunlar["app_id"].isin(set(yorumlar["app_id"]))]

    yorumlar.to_csv(SAMPLE_DIR / "reviews.csv", index=False, encoding="utf-8")
    oyun_tablosu.to_csv(SAMPLE_DIR / "games.csv", index=False, encoding="utf-8")
    splits.to_csv(SAMPLE_DIR / "splits.csv", index=False, encoding="utf-8")

    print(f"\nToplam {len(yorumlar)} yorum, {len(oyun_tablosu)} oyun, "
          f"pozitif %{100 * yorumlar['voted_up'].mean():.1f}, "
          f"olumsuz {int((~yorumlar['voted_up']).sum())}")
    print(f"Yazildi: {SAMPLE_DIR}")
    print("Dogrulama icin: python src/corpus/check_leakage.py")


if __name__ == "__main__":
    main()
