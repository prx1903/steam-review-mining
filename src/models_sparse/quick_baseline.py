"""Uc klasik modeli egitir ve tahminleri veritabanina yazar.

Bu ilk surum kendi TF-IDF'ini uretiyor. Ecem'in matrisleri gelince
sadece ozellik uretme kismini degistireceksin, gerisi ayni kalacak.

Calistirma:  python src/models_sparse/quick_baseline.py
"""

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from psycopg2.extras import execute_values
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.config import OUTPUT_DIR, connect  # noqa: E402

SEED = 42

MODELLER = {
    "nb_tfidf": MultinomialNB(),
    "logreg_tfidf": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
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


def model_kaydet(cur, ad, aciklama):
    cur.execute(
        """
        INSERT INTO models (model_name, description, trained_at)
        VALUES (%s, %s, %s)
        ON CONFLICT (model_name) DO UPDATE
            SET description = EXCLUDED.description, trained_at = EXCLUDED.trained_at
        RETURNING model_id;
        """,
        (ad, aciklama, datetime.now()),
    )
    return cur.fetchone()[0]


def tahminleri_yaz(cur, model_id, review_ids, y_pred, y_prob):
    satirlar = [
        (model_id, int(rid), bool(p), None if pr is None else float(pr))
        for rid, p, pr in zip(review_ids, y_pred, y_prob)
    ]
    execute_values(
        cur,
        """
        INSERT INTO predictions (model_id, review_id, y_pred, y_prob) VALUES %s
        ON CONFLICT (model_id, review_id)
        DO UPDATE SET y_pred = EXCLUDED.y_pred, y_prob = EXCLUDED.y_prob
        """,
        satirlar,
        page_size=1000,
    )


def main():
    df = veriyi_oku()
    print(f"{len(df)} yorum okundu. Dagilim: {df['split_name'].value_counts().to_dict()}")

    train = df[df["split_name"] == "train"]
    kalan = df[df["split_name"] != "train"]

    vec = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train = vec.fit_transform(train["text_raw"].astype(str))
    X_kalan = vec.transform(kalan["text_raw"].astype(str))
    print(f"Ozellik sayisi: {X_train.shape[1]}")

    y_train = train["voted_up"].astype(int)
    y_kalan = kalan["voted_up"].astype(int)

    ozet = []
    with connect() as conn:
        with conn.cursor() as cur:
            for ad, model in MODELLER.items():
                model.fit(X_train, y_train)
                y_pred = model.predict(X_kalan)

                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_kalan)[:, 1]
                else:
                    # LinearSVC'de olasilik yok, karar mesafesini kullaniyoruz
                    y_prob = [None] * len(y_pred)

                val_mask = (kalan["split_name"] == "val").values
                f1 = f1_score(y_kalan[val_mask], y_pred[val_mask], average="macro")
                print(f"\n=== {ad} ===  val macro-F1: {f1:.4f}")
                print(classification_report(y_kalan[val_mask], y_pred[val_mask],
                                            target_names=["not recommended", "recommended"],
                                            zero_division=0))

                model_id = model_kaydet(cur, ad, f"TF-IDF 1-2gram, {X_train.shape[1]} ozellik")
                tahminleri_yaz(cur, model_id, kalan["review_id"].values, y_pred, y_prob)
                ozet.append({"model": ad, "val_macro_f1": round(float(f1), 4)})
        conn.commit()

    pd.DataFrame(ozet).to_csv(OUTPUT_DIR / "baseline_scores.csv", index=False)
    print(f"\nSkorlar yazildi: {OUTPUT_DIR / 'baseline_scores.csv'}")


if __name__ == "__main__":
    main()
