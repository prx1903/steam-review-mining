"""Uc klasik modeli (TF-IDF + Naive Bayes / Lojistik Regresyon / Lineer SVM) egitir.

Akis:
  1. Yorumlari ve bolumleri veritabanindan okur (reviews JOIN splits).
  2. TF-IDF'i SADECE train ile fit eder, val/test/test_unseen'e sadece transform uygular.
  3. Her model icin ortak bicimde tahmin dosyasi yazar:
       outputs/predictions/<model>.csv   (review_id, model_name, y_pred, y_prob)
     Veritabanina yazma isi load.py'de: butun modellerin (Ali'nin, word2vec'in) tahminleri
     ayni yoldan yuklensin diye.
  4. Bolum bazinda skorlari outputs/baseline_scores.csv'ye yazar.

Calistirma:  python src/models_sparse/quick_baseline.py
Sonra:       python src/db/load.py --predictions
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.config import OUTPUT_DIR, connect  # noqa: E402

SEED = 42

MODELLER = {
    # fit_prior=False: Naive Bayes varsayilan olarak sinif oranini (%75 olumlu) "on bilgi"
    # olarak kullanir ve kararsiz kaldigi her yorumu olumluya iter. Sonuc: neredeyse her
    # seye "olumlu" der, olumsuz sinifi bulamaz. fit_prior=False iki sinifa esit on bilgi
    # verir; diger iki modeldeki class_weight="balanced" ile ayni amaca hizmet eder.
    "nb_tfidf": MultinomialNB(fit_prior=False),
    "logreg_tfidf": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    # LinearSVC olasilik vermez; y_prob bos kalir (ortak bicim buna izin veriyor).
    "linsvc_tfidf": LinearSVC(class_weight="balanced", random_state=SEED),
}


def veriyi_oku():
    sql = """
        SELECT r.review_id, r.text_raw, r.voted_up, s.split_name
        FROM reviews r
        JOIN splits s ON s.review_id = r.review_id
    """
    with connect() as conn:
        df = pd.read_sql(sql, conn)
    if df.empty:
        raise SystemExit("reviews/splits bos. Once 'python src/db/load.py' calistir.")
    return df


def main():
    df = veriyi_oku()
    print(f"{len(df)} yorum okundu. Dagilim: {df['split_name'].value_counts().to_dict()}")

    train = df[df["split_name"] == "train"]
    kalan = df[df["split_name"] != "train"].reset_index(drop=True)

    vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train = vec.fit_transform(train["text_raw"].astype(str))      # fit: sadece train
    X_kalan = vec.transform(kalan["text_raw"].astype(str))           # transform: digerleri
    print(f"Ozellik sayisi: {X_train.shape[1]}")

    y_train = train["voted_up"].astype(int).values
    y_kalan = kalan["voted_up"].astype(int).values

    klasor = OUTPUT_DIR / "predictions"
    klasor.mkdir(parents=True, exist_ok=True)
    skorlar = []

    for ad, model in MODELLER.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_kalan)
        y_prob = model.predict_proba(X_kalan)[:, 1] if hasattr(model, "predict_proba") else None

        pd.DataFrame({
            "review_id": kalan["review_id"],
            "model_name": ad,
            "y_pred": y_pred.astype(bool),
            "y_prob": np.round(y_prob, 6) if y_prob is not None else np.nan,
        }).to_csv(klasor / f"{ad}.csv", index=False)

        for bolum in ["val", "test", "test_unseen"]:
            m = (kalan["split_name"] == bolum).values
            if not m.any():
                continue
            satir = {
                "model": ad, "split": bolum, "n": int(m.sum()),
                "macro_f1": round(f1_score(y_kalan[m], y_pred[m], average="macro"), 4),
                "accuracy": round(accuracy_score(y_kalan[m], y_pred[m]), 4),
                # PR-AUC olumsuz sinif icin: 1 - y_prob ile
                "pr_auc_negatif": (round(average_precision_score(1 - y_kalan[m], 1 - y_prob[m]), 4)
                                   if y_prob is not None else None),
            }
            skorlar.append(satir)
        print(f"{ad:13s} yazildi: {klasor / (ad + '.csv')}")

    skor_df = pd.DataFrame(skorlar)
    print("\n" + skor_df.to_string(index=False))
    skor_df.to_csv(OUTPUT_DIR / "baseline_scores.csv", index=False)
    print(f"\nSkorlar: {OUTPUT_DIR / 'baseline_scores.csv'}")
    print("Veritabanina yuklemek icin: python src/db/load.py --predictions")


if __name__ == "__main__":
    main()
