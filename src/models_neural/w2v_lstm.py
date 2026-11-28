"""
word2vec + cift yonlu LSTM (Ali'nin kismi).

Fikir:
  - Ortalama word2vec modeli (src/models_dense/w2v_avg_logreg.py) yorumu bir "kelime torbasi"
    gibi gorur: kelimelerin sirasini bilmez. "not good, fun" ile "good, not fun" ayni vektoru alir.
  - LSTM yorumu kelime kelime, sirayla okur ve her adimda bir "hafiza" (gizli durum) gunceller.
    Cift yonlu (bidirectional) LSTM yorumu hem bastan sona hem sondan basa okur; iki yonun
    son hafizasi birlestirilip siniflandiriciya verilir.
  - Kelimeler LSTM'e word2vec vektorleriyle girer: gomme (embedding) katmani, train ile
    egitilen word2vec vektorleriyle baslatilir. Boylece karsilastirmadaki tek fark
    "kelime sirasi" olur.

Kurulum (GRUP_PLANI.md, Bolum 4):
  - Gomme: ayni word2vec (300 boyut, skip-gram, pencere 5, min_count=3, 10 tur, tohum 42, SADECE train)
  - Tek katman cift yonlu LSTM, 128 birim, en fazla 256 kelime
  - Sinif agirlikli kayip, erken durdurma val macro-F1'e gore

Sizinti kurallari:
  - word2vec SADECE train yorumlariyla egitilir.
  - Epoch sayisi (erken durdurma), gommenin dondurulup dondurulmayacagi ve karar esigi
    SADECE val ile secilir. Test ve test_unseen en sonda bir kez olculur.
  - splits.csv'ye dokunulmaz.

Girdi metin: reviews.csv'deki text_clean kolonu (ortalama word2vec ile ayni). Bos yorum
olmaz: clean_text bos metin yerine "empty_review" doner; ayrica her dizi en az 1 uzunlukta tutulur.

Cikti:
  outputs/predictions/w2v_lstm.csv     (review_id, model_name, y_pred, y_prob)
      y_prob = olumlu (voted_up=True, tavsiye ediyor) olma olasiligi. val + test + test_unseen.
  outputs/w2v_lstm_scores.csv          (bolum bazinda skorlar)
  outputs/w2v_lstm_uzunluk.csv         (uzunluk dilimlerine gore macro-F1: uzunluk kisayolu kontrolu)
  outputs/w2v_lstm_egitim_log.csv      (her epoch'ta train kaybi ve val macro-F1)
  outputs/models/w2v_train.model       (train ile egitilen word2vec; tekrar calistirmada yeniden kullanilir)

Kurulum: pip install -r requirements.txt  ve  PyTorch (https://pytorch.org, GPU varsa CUDA surumu)
Kullanim (repo kokunden):
    python src/models_neural/w2v_lstm.py --dir data/full
    python src/models_neural/w2v_lstm.py --dir data/full --w2v-yeniden   # word2vec'i bastan egit
    python src/models_neural/w2v_lstm.py --dir data/full --vektor glove  # ayni LSTM, hazir GloVe vektorleriyle
        -> outputs/predictions/glove_lstm.csv (ve glove_lstm_*.csv). GloVe dosyasi:
           https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz
           -> data/external/ altina (394 MB)
Sure: RTX 4060 dizustu GPU'da word2vec ~2.5 dk + LSTM birkac dakika. Colab GPU'da da calisir.
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "preprocess"))
from clean import clean_text  # noqa: E402

MODEL_ADI = "w2v_lstm"
SEED = 42

# Ortalama word2vec modeliyle BIREBIR ayni ayarlar (src/models_dense/w2v_avg_logreg.py)
W2V_AYAR = dict(vector_size=300, window=5, min_count=3, sg=1, epochs=10, workers=1, seed=SEED)

MAKS_UZUNLUK = 256   # yorumun ilk 256 kelimesi okunur
LSTM_BIRIM = 128     # her yon icin gizli durum boyutu
DROPOUT = 0.3
BATCH = 64
OGRENME_ORANI = 1e-3
MAKS_EPOCH = 15
SABIR = 3            # val macro-F1 3 epoch ust uste artmazsa dur

PAD, UNK = 0, 1      # 0: dolgu, 1: sozlukte olmayan kelime


def tohum_sabitle(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    eksik = df["text_clean"].isna() | (df["text_clean"].astype(str).str.strip() == "")
    if eksik.any():
        print(f"{eksik.sum()} yorumda text_clean bos, simdi temizleniyor...")
        df.loc[eksik, "text_clean"] = [clean_text(t) for t in df.loc[eksik, "text_raw"]]
    df["tokens"] = df["text_clean"].astype(str).str.split()
    df["y"] = df["voted_up"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    # Uzunluk kisayolu kontrolu icin ham metindeki kelime sayisi
    df["ham_uzunluk"] = df["text_raw"].astype(str).str.split().str.len()
    return df


def skorla(y, y_pred, y_prob):
    """w2v_avg_logreg.py ile ayni metrikler. Ipek'in src/evaluation.py'si gelince onunla degistirilecek."""
    return {
        "macro_f1": f1_score(y, y_pred, average="macro"),
        "accuracy": accuracy_score(y, y_pred),
        "pr_auc_negatif": average_precision_score(1 - y, 1 - y_prob),
        "n": len(y),
        "olumlu_orani": y.mean(),
    }


# ---------------------------------------------------------------- word2vec + sozluk

def word2vec_al(train_tokens, yol, yeniden):
    if yol.exists() and not yeniden:
        print(f"word2vec diskten yuklendi: {yol}")
        return Word2Vec.load(str(yol)).wv
    t0 = time.time()
    w2v = Word2Vec(sentences=train_tokens, **W2V_AYAR)
    yol.parent.mkdir(parents=True, exist_ok=True)
    w2v.save(str(yol))
    print(f"word2vec egitildi (sadece train): {len(w2v.wv)} kelime, {time.time() - t0:.0f} sn")
    return w2v.wv


def gomme_matrisi(wv, hazir=None):
    """Satir 0 = dolgu (sifir), satir 1 = bilinmeyen kelime (sifir), sonra word2vec sozlugu.

    hazir verilirse (GloVe): sozluk AYNI kalir (train'de en az 3 kez gecen kelimeler), sadece
    vektorler GloVe'dan alinir. GloVe'da olmayan kelime sifir vektorle baslar. Boylece iki model
    arasindaki tek fark vektorlerin nereden geldigi olur.
    """
    kelime2id = {k: i + 2 for i, k in enumerate(wv.index_to_key)}
    if hazir is None:
        M = np.zeros((len(kelime2id) + 2, wv.vector_size), dtype=np.float32)
        M[2:] = wv.vectors
        return kelime2id, torch.tensor(M)
    M = np.zeros((len(kelime2id) + 2, hazir.vector_size), dtype=np.float32)
    bulunan = 0
    for k, i in kelime2id.items():
        if k in hazir.key_to_index:
            M[i] = hazir[k]
            bulunan += 1
    print(f"GloVe kapsami: sozlukteki {len(kelime2id)} kelimenin {bulunan}'i (%{100 * bulunan / len(kelime2id):.1f})")
    return kelime2id, torch.tensor(M)


def glove_yukle(yol):
    """gensim-data'daki glove-wiki-gigaword-300.gz: Wikipedia + Gigaword ile egitilmis, 400 bin kelime.
    Dis veriyle egitildigi icin bizim val/test yorumlarimizi gormemistir (sizinti yok)."""
    from gensim.models import KeyedVectors
    t0 = time.time()
    kv = KeyedVectors.load_word2vec_format(str(yol), binary=False)
    print(f"GloVe yuklendi: {len(kv)} kelime, {kv.vector_size} boyut, {time.time() - t0:.0f} sn")
    return kv


def diziye_cevir(token_listeleri, kelime2id):
    """Her yorum -> en fazla MAKS_UZUNLUK id. Bos kalirsa tek bir UNK: LSTM bos diziye cokmez."""
    diziler = []
    for tokens in token_listeleri:
        ids = [kelime2id.get(t, UNK) for t in tokens[:MAKS_UZUNLUK]]
        diziler.append(ids if ids else [UNK])
    return diziler


def batch_yap(diziler, idx):
    secilen = [diziler[i] for i in idx]
    uz = torch.tensor([len(d) for d in secilen])
    X = torch.full((len(secilen), int(uz.max())), PAD, dtype=torch.long)
    for j, d in enumerate(secilen):
        X[j, :len(d)] = torch.tensor(d)
    return X, uz


# ---------------------------------------------------------------- model

class BiLSTM(nn.Module):
    def __init__(self, gomme, dondur):
        super().__init__()
        self.gomme = nn.Embedding.from_pretrained(gomme, freeze=dondur, padding_idx=PAD)
        self.lstm = nn.LSTM(gomme.shape[1], LSTM_BIRIM, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.cikis = nn.Linear(2 * LSTM_BIRIM, 1)

    def forward(self, X, uzunluk):
        e = self.dropout(self.gomme(X))
        # pack: LSTM dolgu (PAD) adimlarini okumaz, her yorum kendi gercek uzunlugunda biter
        paket = pack_padded_sequence(e, uzunluk.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(paket)
        h = torch.cat([h[-2], h[-1]], dim=1)   # ileri yonun ve geri yonun son gizli durumu
        return self.cikis(self.dropout(h)).squeeze(1)  # logit


@torch.no_grad()
def olasilik(model, diziler, cihaz):
    model.eval()
    sonuc = []
    for bas in range(0, len(diziler), 512):
        X, uz = batch_yap(diziler, range(bas, min(bas + 512, len(diziler))))
        sonuc.append(torch.sigmoid(model(X.to(cihaz), uz)).cpu())
    return torch.cat(sonuc).numpy()


def egit(gomme, dondur, D, y, cihaz, log):
    """Train'de egitir, her epoch sonunda val macro-F1 olcer, en iyi epoch'un agirliklarini dondurur."""
    tohum_sabitle()
    model = BiLSTM(gomme, dondur).to(cihaz)
    opt = torch.optim.Adam(model.parameters(), lr=OGRENME_ORANI)

    # Sinif agirligi (sklearn'deki class_weight="balanced" ile ayni formul): w_c = n / (2 * n_c)
    n, n_olumlu = len(y["train"]), y["train"].sum()
    w = torch.tensor([n / (2 * (n - n_olumlu)), n / (2 * n_olumlu)], dtype=torch.float32, device=cihaz)
    kayip_fn = nn.BCEWithLogitsLoss(reduction="none")
    y_train = torch.tensor(y["train"], dtype=torch.float32)

    uretec = torch.Generator().manual_seed(SEED)
    en_iyi = {"f1": -1, "epoch": 0, "durum": None}
    for epoch in range(1, MAKS_EPOCH + 1):
        model.train()
        t0, toplam = time.time(), 0.0
        sira = torch.randperm(len(D["train"]), generator=uretec).tolist()
        for bas in range(0, len(sira), BATCH):
            idx = sira[bas:bas + BATCH]
            X, uz = batch_yap(D["train"], idx)
            hedef = y_train[idx].to(cihaz)
            kayip = kayip_fn(model(X.to(cihaz), uz), hedef)
            kayip = (kayip * w[hedef.long()]).mean()
            opt.zero_grad()
            kayip.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # LSTM'de patlayan gradyana karsi
            opt.step()
            toplam += kayip.item() * len(idx)

        p_val = olasilik(model, D["val"], cihaz)
        f1 = f1_score(y["val"], (p_val >= 0.5).astype(int), average="macro")
        log.append({"gomme": "donuk" if dondur else "ince_ayar", "epoch": epoch,
                    "train_kayip": round(toplam / len(sira), 4), "val_macro_f1": round(f1, 4)})
        print(f"  epoch {epoch:2d}  train kayip {toplam / len(sira):.4f}  val macro-F1 {f1:.4f}"
              f"  ({time.time() - t0:.0f} sn)")
        if f1 > en_iyi["f1"]:
            en_iyi = {"f1": f1, "epoch": epoch,
                      "durum": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        elif epoch - en_iyi["epoch"] >= SABIR:
            print(f"  erken durdurma: en iyi epoch {en_iyi['epoch']}")
            break

    model.load_state_dict(en_iyi["durum"])
    return model, en_iyi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="reviews.csv ve splits.csv klasoru (varsayilan: SAMPLE_DIR)")
    ap.add_argument("--w2v-yeniden", action="store_true", help="kayitli word2vec'i kullanma, bastan egit")
    ap.add_argument("--vektor", choices=["w2v", "glove"], default="w2v",
                    help="w2v: kendi word2vec'imiz (varsayilan). glove: hazir GloVe vektorleri")
    ap.add_argument("--glove", default="data/external/glove-wiki-gigaword-300.gz",
                    help="GloVe dosyasi (gensim-data, word2vec bicimi)")
    args = ap.parse_args()
    global MODEL_ADI
    MODEL_ADI = "w2v_lstm" if args.vektor == "w2v" else "glove_lstm"
    print(f"Model: {MODEL_ADI}")

    tohum_sabitle()
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {cihaz}")

    klasor = klasor_bul(args.dir)
    df = veri_oku(klasor)
    print(f"{len(df)} yorum. Bolumler: {df['split_name'].value_counts().to_dict()}")
    bolumler = [b for b in ["train", "val", "test", "test_unseen"] if (df["split_name"] == b).any()]
    parca = {b: df[df["split_name"] == b].reset_index(drop=True) for b in bolumler}

    cikti = REPO / os.getenv("OUTPUT_DIR", "outputs")
    wv = word2vec_al(parca["train"]["tokens"].tolist(), cikti / "models" / "w2v_train.model",
                     args.w2v_yeniden)
    hazir = None
    if args.vektor == "glove":
        g = Path(args.glove)
        hazir = glove_yukle(g if g.is_absolute() else REPO / g)
    kelime2id, gomme = gomme_matrisi(wv, hazir)

    D = {b: diziye_cevir(parca[b]["tokens"].tolist(), kelime2id) for b in bolumler}
    y = {b: parca[b]["y"].values for b in bolumler}
    for b in bolumler:
        kesilen = (parca[b]["tokens"].str.len() > MAKS_UZUNLUK).mean()
        print(f"  {b:12s} {len(D[b]):6d} yorum, {MAKS_UZUNLUK} kelimede kesilen: %{100 * kesilen:.1f}")

    # 1) Gomme donuk mu, ince ayarli mi? val macro-F1'e gore sec
    log = []
    adaylar = {}
    for dondur in [False, True]:
        print(f"\nLSTM egitimi, gomme {'donuk' if dondur else 'ince ayarli (egitimde guncellenir)'}:")
        adaylar[dondur] = egit(gomme, dondur, D, y, cihaz, log)
    dondur = max(adaylar, key=lambda k: adaylar[k][1]["f1"])
    model, en_iyi = adaylar[dondur]
    print(f"\nSecilen: gomme {'donuk' if dondur else 'ince ayarli'}, epoch {en_iyi['epoch']}, "
          f"val macro-F1 {en_iyi['f1']:.4f}")

    # 2) Karar esigi val'de (MLP ile ayni yontem)
    p_val = olasilik(model, D["val"], cihaz)
    esikler = np.round(np.arange(0.30, 0.81, 0.02), 2)
    esik = float(max(esikler, key=lambda e: f1_score(y["val"], (p_val >= e).astype(int), average="macro")))
    print(f"Karar esigi (val'de secildi): {esik}")

    # 3) Tahminler ve skorlar: test ve test_unseen burada bir kez olculur
    (cikti / "predictions").mkdir(parents=True, exist_ok=True)
    satirlar, skorlar, uzunluk = [], [], []
    dilimler = [0, 5, 15, 50, 200, np.inf]
    for b in [b for b in ["val", "test", "test_unseen"] if b in D]:
        prob = olasilik(model, D[b], cihaz)
        pred = (prob >= esik).astype(int)
        s = skorla(y[b], pred, prob)
        skorlar.append({"model": MODEL_ADI, "split": b, **{k: round(float(v), 4) for k, v in s.items()}})
        satirlar.append(pd.DataFrame({"review_id": parca[b]["review_id"], "model_name": MODEL_ADI,
                                      "y_pred": pred.astype(bool), "y_prob": prob.round(6)}))
        dilim = pd.cut(parca[b]["ham_uzunluk"], dilimler, right=False)
        for d in dilim.cat.categories:
            m = (dilim == d).values
            if m.sum() == 0:
                continue
            uzunluk.append({"split": b, "uzunluk_dilimi": str(d), "n": int(m.sum()),
                            "olumsuz_orani": round(1 - y[b][m].mean(), 4),
                            "macro_f1": round(f1_score(y[b][m], pred[m], average="macro"), 4),
                            "accuracy": round(accuracy_score(y[b][m], pred[m]), 4)})
    pd.concat(satirlar).to_csv(cikti / "predictions" / f"{MODEL_ADI}.csv", index=False)

    # 4) Uzunluk kisayolu referansi: SADECE log(uzunluk) ile Lojistik Regresyon ne kadar alir?
    def uz(b):
        return np.log1p(parca[b]["ham_uzunluk"].values).reshape(-1, 1)
    lr_uz = LogisticRegression(class_weight="balanced", random_state=SEED).fit(uz("train"), y["train"])
    for b in [b for b in ["val", "test", "test_unseen"] if b in D]:
        p = lr_uz.predict_proba(uz(b))[:, 1]
        s = skorla(y[b], (p >= 0.5).astype(int), p)
        skorlar.append({"model": "sadece_uzunluk_lr", "split": b,
                        **{k: round(float(v), 4) for k, v in s.items()}})

    skor_df = pd.DataFrame(skorlar)
    skor_df.to_csv(cikti / f"{MODEL_ADI}_scores.csv", index=False)
    pd.DataFrame(uzunluk).to_csv(cikti / f"{MODEL_ADI}_uzunluk.csv", index=False)
    pd.DataFrame(log).to_csv(cikti / f"{MODEL_ADI}_egitim_log.csv", index=False)
    print("\nSonuclar:")
    print(skor_df.to_string(index=False))
    print("\nUzunluk dilimleri (ham kelime sayisi):")
    print(pd.DataFrame(uzunluk).to_string(index=False))
    print(f"\nYazildi: {cikti / 'predictions' / (MODEL_ADI + '.csv')}")


if __name__ == "__main__":
    main()
