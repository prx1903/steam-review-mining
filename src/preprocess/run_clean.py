"""
Korpustaki her yorumu clean_text ile temizler ve reviews.csv'deki text_clean kolonunu doldurur.
text_raw (ham metin) degismez. Sonra load.py calistirilirsa temiz metin veritabanina da gider.

Kullanim (repo kokunden):
    python src/preprocess/run_clean.py                    # .env'deki SAMPLE_DIR
    python src/preprocess/run_clean.py --dir data/full    # baska klasor
"""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean import BOS_ISARET, clean_text  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def klasor_bul(arg):
    if arg:
        yol = Path(arg)
    else:
        try:
            from dotenv import load_dotenv
            load_dotenv(REPO / ".env")
        except ImportError:
            pass
        yol = Path(os.getenv("SAMPLE_DIR", "data/sample"))
    return yol if yol.is_absolute() else REPO / yol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="reviews.csv'nin oldugu klasor (varsayilan: SAMPLE_DIR)")
    args = ap.parse_args()

    dosya = klasor_bul(args.dir) / "reviews.csv"
    df = pd.read_csv(dosya)
    print(f"{len(df)} yorum okundu: {dosya}")

    t0 = time.time()
    df["text_clean"] = [clean_text(t) for t in df["text_raw"]]
    print(f"Temizlendi: {time.time() - t0:.1f} sn")

    bos = (df["text_clean"] == BOS_ISARET).sum()
    uzunluk = df["text_clean"].str.split().str.len()
    print(f"Bos kalan (yerine '{BOS_ISARET}' yazildi): {bos} yorum (%{100 * bos / len(df):.2f})")
    print(f"Temiz metin kelime sayisi: ortanca {uzunluk.median():.0f}, ortalama {uzunluk.mean():.1f}")

    df.to_csv(dosya, index=False)
    print(f"Yazildi: {dosya}")

    print("\nRastgele 5 ornek:")
    for _, r in df.sample(5, random_state=1).iterrows():
        print(f"  HAM  : {str(r.text_raw)[:110]!r}")
        print(f"  TEMIZ: {r.text_clean[:110]!r}\n")


if __name__ == "__main__":
    main()
