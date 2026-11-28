"""
YEDEK model: ortalama word2vec + Lojistik Regresyon (ve ayni vektorlerle kucuk bir sinir agi, MLP).

Fikir:
  - word2vec her kelimeye 100 sayilik bir vektor ogrenir; benzer baglamda gecen kelimeler
    ("crash", "bug", "freeze") birbirine yakin vektor alir.
  - Bir yorumun vektoru = icindeki kelimelerin vektorlerinin ortalamasi.
  - Bu ortalama vektorle iki siniflandirici egitilir:
      w2v_avg_logreg : Lojistik Regresyon (dogrusal, plandaki model)
      w2v_avg_mlp    : 128 noronlu tek gizli katmanli sinir agi (dogrusal olmayan)
    Ortalama vektorde bilgi "dogrusal olmayan" bicimde saklandigi icin MLP belirgin daha iyi.

Sizinti kurallari:
  - word2vec SADECE train yorumlariyla egitilir.
  - Lojistik Regresyonun C ayari ve MLP'nin karar esigi SADECE val ile secilir.
    Test'e bu asamada bakilmaz.
  - Secilen ayarla model yeniden train ile egitilir, sonra test ve test_unseen bir kez olculur.

Cikti:
  outputs/predictions/w2v_avg_logreg.csv   (review_id, model_name, y_pred, y_prob)
  outputs/predictions/w2v_avg_mlp.csv      (ayni bicim)
      y_prob = olumlu (voted_up=True) olma olasiligi. val + test + test_unseen satirlari.
  outputs/w2v_avg_logreg_scores.csv        (iki modelin bolum bazinda skorlari)

Kurulum: pip install gensim simplemma
Kullanim (repo kokunden):
    python src/models_dense/w2v_avg_logreg.py                  # .env'deki SAMPLE_DIR
    python src/models_dense/w2v_avg_logreg.py --dir data/full
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "preprocess"))
from clean import BOS_ISARET, clean_text  # noqa: E402

MODEL_ADI = "w2v_avg_logreg"
MLP_ADI = "w2v_avg_mlp"
SEED = 42
C_ADAYLARI = [0.1, 1.0, 10.0]

W2V_AYAR = dict(
    vector_size=300,   # her kelime icin 300 sayi (100'e gore val'de +1.4 puan)
    window=5,          # sagdaki ve soldaki 5 kelimeye bakar
    min_count=3,       # 3'ten az gecen kelimeyi ogrenmez
    sg=1,              # skip-gram: az veride CBOW'dan genelde iyi
    epochs=10,
    workers=1,         # tek cekirdek: her calistirmada ayni sonuc icin
    seed=SEED,
)


def klasor_bul(arg):
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
    except ImportError:
        pass
    yol = Path(arg) if arg else Path(os.getenv("SAMPLE_DIR", "data/sample"))
    return yol if yol.is_absolute() else REPO / yol


def veri_oku(klasor):
    reviews = pd.read_csv(klasor / "reviews.csv")
    splits = pd.read_csv(klasor / "splits.csv")
    df = reviews.merge(splits, on="review_id", how="inner")

    # text_clean bos ise (run_clean.py calistirilmamissa) burada temizle
    eksik = df["text_clean"].isna() | (df["text_clean"].astype(str).str.strip() == "")
    if eksik.any():
        print(f"{eksik.sum()} yorumda text_clean bos, simdi temizleniyor...")
        df.loc[eksik, "text_clean"] = [clean_text(t) for t in df.loc[eksik, "text_raw"]]

    df["tokens"] = df["text_clean"].astype(str).str.split()
    df["y"] = df["voted_up"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    return df


def ortalama_vektor(token_listeleri, wv):
    """Her yorum icin, sozlukte olan kelimelerin vektor ortalamasi. Hic kelime yoksa sifir vektor."""
    X = np.zeros((len(token_listeleri), wv.vector_size), dtype=np.float32)
    bos = 0
    for i, tokens in enumerate(token_listeleri):
        bilinen = [t for t in tokens if t in wv.key_to_index and t != BOS_ISARET]
        if bilinen:
            X[i] = wv[bilinen].mean(axis=0)
        else:
            bos += 1
    return X, bos


def skorla(y, y_pred, y_prob):
    return {
        "macro_f1": f1_score(y, y_pred, average="macro"),
        "accuracy": accuracy_score(y, y_pred),
        # Olumsuz sinif icin PR-AUC: olumsuzu bulmak asil zor is, olasiligi ters cevir
        "pr_auc_negatif": average_precision_score(1 - y, 1 - y_prob),
        "n": len(y),
        "olumlu_orani": y.mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="reviews.csv ve splits.csv klasoru (varsayilan: SAMPLE_DIR)")
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)

    klasor = klasor_bul(args.dir)
    df = veri_oku(klasor)
    print(f"{len(df)} yorum. Bolumler: {df['split_name'].value_counts().to_dict()}")

    train = df[df["split_name"] == "train"]

    # 1) word2vec: sadece train
    t0 = time.time()
    w2v = Word2Vec(sentences=train["tokens"].tolist(), **W2V_AYAR)
    wv = w2v.wv
    print(f"word2vec egitildi: {len(wv)} kelime, {time.time() - t0:.0f} sn")
    for kelime in ["bug", "fun", "refund"]:
        if kelime in wv:
            print(f"  '{kelime}' kelimesine en yakin: {[k for k, _ in wv.most_similar(kelime, topn=5)]}")

    # 2) Her bolum icin yorum vektorleri
    X, y, ids = {}, {}, {}
    for bolum in ["train", "val", "test", "test_unseen"]:
        parca = df[df["split_name"] == bolum]
        if parca.empty:
            continue
        X[bolum], bos = ortalama_vektor(parca["tokens"].tolist(), wv)
        y[bolum] = parca["y"].values
        ids[bolum] = parca["review_id"].values
        print(f"  {bolum:12s} {len(parca):6d} yorum, sozlukte hic kelimesi olmayan: {bos}")

    # 3) C ayarini val ile sec
    print("\nC secimi (val macro-F1):")
    en_iyi_c, en_iyi_f1 = None, -1
    for c in C_ADAYLARI:
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=SEED)
        m.fit(X["train"], y["train"])
        f1 = f1_score(y["val"], m.predict(X["val"]), average="macro")
        print(f"  C={c:<5} {f1:.4f}")
        if f1 > en_iyi_f1:
            en_iyi_c, en_iyi_f1 = c, f1
    print(f"Secilen C = {en_iyi_c}")

    # 4) Son modeller
    lr = LogisticRegression(C=en_iyi_c, class_weight="balanced", max_iter=2000, random_state=SEED)
    lr.fit(X["train"], y["train"])

    # MLP: girdiler olceklenir (ortalama 0, sapma 1). Sinir aglari olceklenmemis girdiyle zor ogrenir.
    olcek = StandardScaler().fit(X["train"])
    mlp = MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, max_iter=200, random_state=SEED)
    t0 = time.time()
    mlp.fit(olcek.transform(X["train"]), y["train"])
    print(f"\nMLP egitildi: {time.time() - t0:.0f} sn")

    # MLP'de class_weight yok; olumsuzlari kacirmamak icin karar esigi val'de macro-F1'e gore secilir
    p_val = mlp.predict_proba(olcek.transform(X["val"]))[:, 1]
    esikler = np.round(np.arange(0.30, 0.81, 0.02), 2)
    mlp_esik = max(esikler, key=lambda e: f1_score(y["val"], (p_val >= e).astype(int), average="macro"))
    print(f"MLP karar esigi (val'de secildi): {mlp_esik}")

    modeller = [
        (MODEL_ADI, lambda Z: lr.predict_proba(Z)[:, 1], 0.5),
        (MLP_ADI, lambda Z: mlp.predict_proba(olcek.transform(Z))[:, 1], mlp_esik),
    ]

    cikti = REPO / os.getenv("OUTPUT_DIR", "outputs")
    (cikti / "predictions").mkdir(parents=True, exist_ok=True)
    skorlar = []
    for ad, olasilik, esik in modeller:
        satirlar = []
        for bolum in ["val", "test", "test_unseen"]:
            if bolum not in X:
                continue
            prob = olasilik(X[bolum])
            pred = (prob >= esik).astype(int)
            s = skorla(y[bolum], pred, prob)
            skorlar.append({"model": ad, "split": bolum, **{k: round(float(v), 4) for k, v in s.items()}})
            satirlar.append(pd.DataFrame({
                "review_id": ids[bolum], "model_name": ad,
                "y_pred": pred.astype(bool), "y_prob": prob.round(6),
            }))
        pd.concat(satirlar).to_csv(cikti / "predictions" / f"{ad}.csv", index=False)

    skor_df = pd.DataFrame(skorlar)
    print("\nSonuclar:")
    print(skor_df.to_string(index=False))
    skor_df.to_csv(cikti / f"{MODEL_ADI}_scores.csv", index=False)
    print(f"\nYazildi: {cikti / 'predictions'} ({MODEL_ADI}.csv, {MLP_ADI}.csv)")


if __name__ == "__main__":
    main()
