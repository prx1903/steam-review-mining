"""On isleme karsilastirmasi (A-D): temizlik adimlarinin val macro-F1'e katkisi.

Her varyant icin ayni model kullanilir:
  TfidfVectorizer(max_features=50000, ngram_range=(1,2), min_df=2, sublinear_tf=True)
  + LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

TF-IDF SADECE train ile fit edilir; skor val bolumunde olculur. Bolunmeye dokunulmaz.

Varyantlar:
  A  text_raw.lower()                          taban cizgi
  B  clean_text(text)                          varsayilan temizlik      (B - A)
  C  clean_text(text, keep_negation=False)     olumsuzluk atiliyor      (B - C)
  D  clean_text(text, lemmatize=False)         kok bulma yok            (B - D)

Calistirma (proje kokunden):
  python src/preprocess/compare_preprocessing.py
Cikti:
  outputs/preprocessing_comparison.csv   (variant, description, val_macro_f1)
  outputs/preprocessing_bootstrap.csv    (comparison, mean_diff, ci_low, ci_high, p_diff_le_0)
    Farklar gercek mi, gurultu mu? Val ornekleri 1000 kez yeniden orneklenir
    (paired bootstrap, seed 0) ve her farkin %95 guven araligi raporlanir.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "src"))
from preprocess.clean import clean_text  # noqa: E402

VERI = KOK / "data" / "full"
CIKTI = KOK / "outputs" / "preprocessing_comparison.csv"
CIKTI_BOOT = KOK / "outputs" / "preprocessing_bootstrap.csv"
SEED = 42
BOOT_N = 1000
BOOT_SEED = 0
KARSILASTIRMALAR = [("B", "A"), ("B", "C"), ("B", "D")]

VARYANTLAR = [
    ("A", "raw text, lowercased only (baseline)", lambda t: str(t).lower()),
    ("B", "clean_text default (negation kept, lemmatized)", lambda t: clean_text(t)),
    ("C", "clean_text, negation words removed", lambda t: clean_text(t, keep_negation=False)),
    ("D", "clean_text, no lemmatization", lambda t: clean_text(t, lemmatize=False)),
]


def veriyi_oku() -> pd.DataFrame:
    reviews = pd.read_csv(VERI / "reviews.csv", dtype={"review_id": str},
                          usecols=["review_id", "text_raw", "voted_up"])
    splits = pd.read_csv(VERI / "splits.csv", dtype={"review_id": str})
    df = reviews.merge(splits, on="review_id", how="inner", validate="one_to_one")
    if len(df) != len(reviews) or len(df) != len(splits):
        raise SystemExit(f"Birlestirme satir kaybetti: reviews={len(reviews)}, "
                         f"splits={len(splits)}, birlesik={len(df)}")
    return df


def etiket(seri: pd.Series):
    # voted_up True/False ya da 1/0 olabilir
    return seri.astype(str).str.lower().map({"true": 1, "1": 1, "false": 0, "0": 0}).astype(int).values


def main():
    df = veriyi_oku()
    train = df[df["split_name"] == "train"]
    val = df[df["split_name"] == "val"]
    y_train, y_val = etiket(train["voted_up"]), etiket(val["voted_up"])
    print(f"train={len(train)}  val={len(val)}  "
          f"(train olumlu orani {y_train.mean():.3f}, val olumlu orani {y_val.mean():.3f})")

    satirlar = []
    tahminler = {}
    for kod, aciklama, donustur in VARYANTLAR:
        t0 = time.time()
        X_train_metin = train["text_raw"].map(donustur)
        X_val_metin = val["text_raw"].map(donustur)

        vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X_train = vec.fit_transform(X_train_metin)   # fit: sadece train
        X_val = vec.transform(X_val_metin)           # val: sadece transform

        model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
        model.fit(X_train, y_train)
        tahminler[kod] = model.predict(X_val)
        f1 = f1_score(y_val, tahminler[kod], average="macro")

        satirlar.append({"variant": kod, "description": aciklama, "val_macro_f1": round(f1, 4)})
        print(f"{kod}: val macro-F1 = {f1:.4f}   ({time.time() - t0:.0f} sn)")

    sonuc = pd.DataFrame(satirlar)
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    sonuc.to_csv(CIKTI, index=False)
    print("\n" + sonuc.to_string(index=False))
    b = sonuc.set_index("variant")["val_macro_f1"]
    print(f"\nB - A (temizlik)   = {b['B'] - b['A']:+.4f}")
    print(f"B - C (olumsuzluk) = {b['B'] - b['C']:+.4f}")
    print(f"B - D (kok bulma)  = {b['B'] - b['D']:+.4f}")
    print(f"\nYazildi: {CIKTI}")

    # Paired bootstrap: ayni yeniden orneklenmis val kumesinde iki varyantin farki
    rng = np.random.default_rng(BOOT_SEED)
    n = len(y_val)
    indeksler = [rng.integers(0, n, n) for _ in range(BOOT_N)]
    boot = []
    for a, b in KARSILASTIRMALAR:
        farklar = np.array([
            f1_score(y_val[i], tahminler[a][i], average="macro")
            - f1_score(y_val[i], tahminler[b][i], average="macro")
            for i in indeksler
        ])
        boot.append({
            "comparison": f"{a}-{b}",
            "mean_diff": round(farklar.mean(), 4),
            "ci_low": round(np.percentile(farklar, 2.5), 4),
            "ci_high": round(np.percentile(farklar, 97.5), 4),
            "p_diff_le_0": round(float(np.mean(farklar <= 0)), 3),
        })
    boot_df = pd.DataFrame(boot)
    boot_df.to_csv(CIKTI_BOOT, index=False)
    print(f"\nBootstrap ({BOOT_N} tekrar, %95 guven araligi):\n" + boot_df.to_string(index=False))
    print(f"\nYazildi: {CIKTI_BOOT}")


if __name__ == "__main__":
    main()
