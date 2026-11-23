"""Split dosyasinda veri sizintisi var mi kontrol eder. Sizinti varsa cikis kodu 1.

Kontroller:
  1. Ayni review_id birden fazla bolumde mi?
  2. Normalize metni ayni olan yorumlar farkli bolumlere dusmus mu?
     ('Good game!!' egitimde, 'good game' testte -> sizinti)
  3. test_unseen oyunlari diger bolumlerde de geciyor mu?

Herhangi bir split dosyasiyla calisir; Ipek'in resmi split'lerini de dogrulamak icin:
  python src/corpus/check_leakage.py --splits yol/ipek_splits.csv

Varsayilan:  python src/corpus/check_leakage.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corpus.textnorm import normalize  # noqa: E402
from db.config import SAMPLE_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", default=str(SAMPLE_DIR / "reviews.csv"))
    ap.add_argument("--splits", default=str(SAMPLE_DIR / "splits.csv"))
    args = ap.parse_args()

    r = pd.read_csv(args.reviews, usecols=["review_id", "app_id", "text_raw"])
    s = pd.read_csv(args.splits)
    sorun = 0

    # 1
    cift = s["review_id"].duplicated(keep=False)
    if cift.any():
        print(f"[HATA] {s.loc[cift, 'review_id'].nunique()} review_id birden fazla satirda.")
        sorun += 1
    else:
        print("[OK]   Her review_id tek bolumde.")

    m = r.merge(s, on="review_id", how="inner")
    eksik = len(s) - len(m)
    if eksik:
        print(f"[UYARI] split dosyasindaki {eksik} review_id reviews dosyasinda yok.")

    # 2
    m["norm"] = m["text_raw"].astype(str).map(normalize)
    bolum_sayisi = m.groupby("norm")["split_name"].nunique()
    sizan = bolum_sayisi[bolum_sayisi > 1]
    if len(sizan):
        etkilenen = m[m["norm"].isin(sizan.index)]
        print(f"[HATA] {len(sizan)} farkli metin birden fazla bolumde "
              f"({len(etkilenen)} yorum). Ornekler:")
        for metin in sizan.index[:10]:
            bolumler = sorted(m.loc[m["norm"] == metin, "split_name"].unique())
            print(f"         {metin[:60]!r} -> {bolumler}")
        sorun += 1
    else:
        print("[OK]   Ayni metin hicbir zaman iki bolume dusmuyor.")

    # 3
    if "test_unseen" in set(m["split_name"]):
        g = set(m.loc[m["split_name"] == "test_unseen", "app_id"])
        diger = set(m.loc[m["split_name"] != "test_unseen", "app_id"])
        ortak = g & diger
        if ortak:
            print(f"[HATA] test_unseen oyunlari diger bolumlerde de var: {sorted(ortak)}")
            sorun += 1
        else:
            print(f"[OK]   test_unseen oyunlari ({len(g)}) baska bolumde gecmiyor.")

    print("\nBolum ozeti:")
    print(m.groupby("split_name").agg(yorum=("review_id", "size"),
                                      oyun=("app_id", "nunique")).to_string())

    if sorun:
        print(f"\nSONUC: {sorun} sorun bulundu.")
        sys.exit(1)
    print("\nSONUC: sizinti yok.")


if __name__ == "__main__":
    main()
