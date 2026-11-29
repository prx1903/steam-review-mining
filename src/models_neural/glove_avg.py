"""
Ortalama GloVe + Lojistik Regresyon / MLP (Ali'nin kismi, istege bagli GloVe satiri).

Soru: "Kendi word2vec'imizi egitmek mi, hazir vektor kullanmak mi daha iyi?"
Bunun icin src/models_dense/w2v_avg_logreg.py'deki ADIMLARIN AYNISI uygulanir, sadece
kelime vektorleri degisir:
  - Sozluk ayni: train'de en az 3 kez gecen kelimeler (kayitli word2vec modelinden alinir).
  - Vektorler: glove-wiki-gigaword-300 (Wikipedia + Gigaword, 6 milyar kelime, 300 boyut).
    GloVe'da olmayan kelime ortalamaya katilmaz.
  - LR'nin C ayari ve MLP'nin karar esigi val'de secilir; test ve test_unseen en sonda bir kez.
GloVe dis veriyle egitildigi icin sizinti yaratmaz.

Once w2v_lstm.py bir kez calismis olmali (outputs/models/w2v_train.model sozluk icin kullanilir).

Cikti:
  outputs/predictions/glove_avg_logreg.csv, glove_avg_mlp.csv  (review_id, model_name, y_pred, y_prob)
  outputs/glove_avg_scores.csv

Kullanim (repo kokunden):
    python src/models_neural/glove_avg.py --dir data/full
"""

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import KeyedVectors, Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "models_dense"))
from w2v_avg_logreg import C_ADAYLARI, SEED, klasor_bul, ortalama_vektor, skorla, veri_oku  # noqa: E402


def glove_sozluk(w2v_yol, glove_yol):
    sozluk = Word2Vec.load(str(w2v_yol)).wv.index_to_key
    glove = KeyedVectors.load_word2vec_format(str(glove_yol), binary=False)
    ortak = [k for k in sozluk if k in glove.key_to_index]
    kv = KeyedVectors(glove.vector_size)
    kv.add_vectors(ortak, glove[ortak])
    print(f"GloVe kapsami: sozlukteki {len(sozluk)} kelimenin {len(ortak)}'i (%{100 * len(ortak) / len(sozluk):.1f})")
    return kv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    ap.add_argument("--glove", default="data/external/glove-wiki-gigaword-300.gz")
    args = ap.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)

    df = veri_oku(klasor_bul(args.dir))
    cikti = REPO / os.getenv("OUTPUT_DIR", "outputs")
    g = Path(args.glove)
    wv = glove_sozluk(cikti / "models" / "w2v_train.model", g if g.is_absolute() else REPO / g)

    X, y, ids = {}, {}, {}
    for b in ["train", "val", "test", "test_unseen"]:
        p = df[df["split_name"] == b]
        if p.empty:
            continue
        X[b], bos = ortalama_vektor(p["tokens"].tolist(), wv)
        y[b], ids[b] = p["y"].values, p["review_id"].values
        print(f"  {b:12s} {len(p):6d} yorum, hic bilinen kelimesi olmayan: {bos}")

    en_iyi_c, en_iyi_f1 = None, -1
    for c in C_ADAYLARI:
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=SEED)
        f1 = f1_score(y["val"], m.fit(X["train"], y["train"]).predict(X["val"]), average="macro")
        print(f"  C={c:<5} val macro-F1 {f1:.4f}")
        if f1 > en_iyi_f1:
            en_iyi_c, en_iyi_f1 = c, f1
    lr = LogisticRegression(C=en_iyi_c, class_weight="balanced", max_iter=2000, random_state=SEED)
    lr.fit(X["train"], y["train"])

    olcek = StandardScaler().fit(X["train"])
    mlp = MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, max_iter=200, random_state=SEED)
    mlp.fit(olcek.transform(X["train"]), y["train"])
    p_val = mlp.predict_proba(olcek.transform(X["val"]))[:, 1]
    esikler = np.round(np.arange(0.30, 0.81, 0.02), 2)
    esik = max(esikler, key=lambda e: f1_score(y["val"], (p_val >= e).astype(int), average="macro"))
    print(f"Secilen C = {en_iyi_c}, MLP karar esigi = {esik}")

    (cikti / "predictions").mkdir(parents=True, exist_ok=True)
    skorlar = []
    for ad, fn, e in [("glove_avg_logreg", lambda Z: lr.predict_proba(Z)[:, 1], 0.5),
                      ("glove_avg_mlp", lambda Z: mlp.predict_proba(olcek.transform(Z))[:, 1], esik)]:
        satirlar = []
        for b in [b for b in ["val", "test", "test_unseen"] if b in X]:
            prob = fn(X[b])
            pred = (prob >= e).astype(int)
            skorlar.append({"model": ad, "split": b,
                            **{k: round(float(v), 4) for k, v in skorla(y[b], pred, prob).items()}})
            satirlar.append(pd.DataFrame({"review_id": ids[b], "model_name": ad,
                                          "y_pred": pred.astype(bool), "y_prob": prob.round(6)}))
        pd.concat(satirlar).to_csv(cikti / "predictions" / f"{ad}.csv", index=False)
    skor_df = pd.DataFrame(skorlar)
    skor_df.to_csv(cikti / "glove_avg_scores.csv", index=False)
    print(skor_df.to_string(index=False))


if __name__ == "__main__":
    main()
