"""CSV dosyalarini Postgres'e yukler.

Tekrar calistirilabilir: ayni satir ikinci kez eklenmez, degisen alanlar guncellenir.
Once schema.sql'i calistirmis olman gerekiyor.

Calistirma:
  python src/db/load.py                 korpus: games, reviews, splits
  python src/db/load.py --predictions   outputs/predictions/*.csv -> models + predictions
  python src/db/load.py --topics        outputs/topics/topics.csv + assignments.csv
  python src/db/load.py --annotations   annotation/annotation_final.csv
  python src/db/load.py --all           hepsi (olmayan dosyalar atlanir)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.config import OUTPUT_DIR, REPO_ROOT, SAMPLE_DIR, connect  # noqa: E402


def tablolari_kontrol_et(cur):
    cur.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='public';"
    )
    var = {r[0] for r in cur.fetchall()}
    gerekli = {"games", "reviews", "splits"}
    eksik = gerekli - var
    if eksik:
        raise SystemExit(
            f"Su tablolar yok: {sorted(eksik)}\n"
            "Once schema.sql'i calistir:\n"
            '  psql -U postgres -d steam -f src/db/schema.sql'
        )


def toplu_ekle(cur, tablo, df, kolonlar, anahtar, guncelle=True):
    """INSERT ... ON CONFLICT ile toplu ekleme."""
    df = df.copy()
    for k in kolonlar:
        if k not in df.columns:
            df[k] = None
    # Once object tipine cevir: sayi kolonlarinda where(..., None) pandas'ta
    # tekrar NaN'a donusuyor ve Postgres'e 'NaN' yazisi olarak gidiyor.
    df = df[kolonlar].astype(object)
    df = df.where(pd.notna(df), None)

    satirlar = [tuple(x) for x in df.itertuples(index=False, name=None)]
    if not satirlar:
        print(f"  {tablo}: eklenecek satir yok")
        return

    guncellenecek = [k for k in kolonlar if k not in anahtar]
    if guncelle and guncellenecek:
        son = "DO UPDATE SET " + ", ".join(f"{k}=EXCLUDED.{k}" for k in guncellenecek)
    else:
        son = "DO NOTHING"

    sql = (
        f"INSERT INTO {tablo} ({', '.join(kolonlar)}) VALUES %s "
        f"ON CONFLICT ({', '.join(anahtar)}) {son}"
    )
    execute_values(cur, sql, satirlar, page_size=1000)
    print(f"  {tablo}: {len(satirlar)} satir islendi")


def korpus_yukle():
    for ad in ("games.csv", "reviews.csv", "splits.csv"):
        if not (SAMPLE_DIR / ad).exists():
            raise SystemExit(
                f"{SAMPLE_DIR / ad} yok. Once 'python src/corpus/build_sample.py' calistir."
            )

    games = pd.read_csv(SAMPLE_DIR / "games.csv")
    reviews = pd.read_csv(SAMPLE_DIR / "reviews.csv")
    splits = pd.read_csv(SAMPLE_DIR / "splits.csv")

    with connect() as conn:
        with conn.cursor() as cur:
            tablolari_kontrol_et(cur)

            print("Yukleniyor...")
            toplu_ekle(
                cur, "games", games,
                ["app_id", "name", "release_date", "genre", "primary_genre", "price", "age_rating"],
                anahtar=["app_id"],
            )
            toplu_ekle(
                cur, "reviews", reviews,
                ["review_id", "app_id", "text_raw", "text_clean", "voted_up",
                 "created_at", "votes_up", "playtime_at_review", "language"],
                anahtar=["review_id"],
            )
            toplu_ekle(
                cur, "splits", splits,
                ["review_id", "split_name"],
                anahtar=["review_id"],
            )
        conn.commit()

    # Kontrol
    with connect() as conn:
        with conn.cursor() as cur:
            for t in ("games", "reviews", "splits"):
                cur.execute(f"SELECT COUNT(*) FROM {t};")
                print(f"{t:10s}: {cur.fetchone()[0]} satir")
            cur.execute(
                "SELECT voted_up, COUNT(*) FROM reviews GROUP BY voted_up ORDER BY voted_up;"
            )
            print("Sinif dagilimi:", dict(cur.fetchall()))


def var_olan_yorumlar(cur, df, dosya_adi):
    """Veritabaninda olmayan review_id'leri ayiklar. Yabanci anahtar (FK) hatasi yerine uyari verir.
    Ornek: eski 3 oyunluk ornekten gelen bir dosya tam korpusla eslesmez."""
    cur.execute("SELECT review_id FROM reviews;")
    mevcut = {r[0] for r in cur.fetchall()}
    eslesen = df["review_id"].astype("int64").isin(mevcut)
    if (~eslesen).any():
        print(f"  UYARI {dosya_adi}: {(~eslesen).sum()} satirin review_id'si veritabaninda yok, atlandi.")
    return df[eslesen]


def tahminleri_yukle():
    """outputs/predictions/ altindaki her CSV bir model. Kolonlar: review_id, model_name, y_pred, y_prob."""
    klasor = OUTPUT_DIR / "predictions"
    dosyalar = sorted(klasor.glob("*.csv"))
    if not dosyalar:
        print(f"  {klasor} bos, tahmin yuklenmedi.")
        return
    with connect() as conn:
        with conn.cursor() as cur:
            for dosya in dosyalar:
                df = pd.read_csv(dosya)
                eksik = {"review_id", "model_name", "y_pred", "y_prob"} - set(df.columns)
                if eksik:
                    print(f"  ATLANDI {dosya.name}: eksik kolon {sorted(eksik)}")
                    continue
                df = var_olan_yorumlar(cur, df, dosya.name)
                # y_pred bazen "True"/"False" yazisi, bazen 1/0 gelir: ikisini de bool'a cevir
                df["y_pred"] = df["y_pred"].astype(str).str.lower().isin(["true", "1", "1.0"])
                for ad in df["model_name"].unique():
                    # models tablosuna ekle (varsa dokunma), model_id'yi al
                    cur.execute(
                        "INSERT INTO models (model_name) VALUES (%s) "
                        "ON CONFLICT (model_name) DO UPDATE SET model_name = EXCLUDED.model_name "
                        "RETURNING model_id;", (ad,))
                    model_id = cur.fetchone()[0]
                    parca = df[df["model_name"] == ad].copy()
                    parca["model_id"] = model_id
                    print(f"  {dosya.name} -> model '{ad}' (model_id={model_id})")
                    toplu_ekle(cur, "predictions", parca,
                               ["model_id", "review_id", "y_pred", "y_prob"],
                               anahtar=["model_id", "review_id"])
        conn.commit()


def konulari_yukle():
    """Hacer'in dosyalari: topics.csv (topic_id, label, top_terms, coherence) ve
    assignments.csv (review_id, topic_id)."""
    klasor = OUTPUT_DIR / "topics"
    t, a = klasor / "topics.csv", klasor / "assignments.csv"
    if not (t.exists() and a.exists()):
        print(f"  {klasor} icinde topics.csv / assignments.csv yok, konular yuklenmedi.")
        return
    with connect() as conn:
        with conn.cursor() as cur:
            toplu_ekle(cur, "topics", pd.read_csv(t),
                       ["topic_id", "label", "top_terms", "coherence"], anahtar=["topic_id"])
            atama = var_olan_yorumlar(cur, pd.read_csv(a), a.name)
            toplu_ekle(cur, "review_topics", atama, ["review_id", "topic_id"], anahtar=["review_id"])
        conn.commit()


def etiketleri_yukle():
    """Ipek ve Ecem'in gorusme sonrasi nihai etiketleri: review_id, joke, is_english, note."""
    dosya = REPO_ROOT / "annotation" / "annotation_final.csv"
    if not dosya.exists():
        print(f"  {dosya} yok, etiketler yuklenmedi.")
        return
    df = pd.read_csv(dosya)
    for k in ("joke", "is_english"):
        df[k] = df[k].astype(str).str.lower().isin(["true", "1", "1.0"])
    with connect() as conn:
        with conn.cursor() as cur:
            df = var_olan_yorumlar(cur, df, dosya.name)
            toplu_ekle(cur, "annotations", df, ["review_id", "joke", "is_english", "note"],
                       anahtar=["review_id"])
        conn.commit()


def ozet():
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT m.model_name, COUNT(p.review_id)
                FROM models m LEFT JOIN predictions p USING (model_id)
                GROUP BY m.model_name ORDER BY m.model_name;""")
            for ad, n in cur.fetchall():
                print(f"  tahmin  {ad:16s} {n} satir")
            for tablo in ("topics", "review_topics", "annotations"):
                cur.execute(f"SELECT COUNT(*) FROM {tablo};")
                print(f"  {tablo:22s} {cur.fetchone()[0]} satir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", action="store_true")
    ap.add_argument("--topics", action="store_true")
    ap.add_argument("--annotations", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    ekstra = args.predictions or args.topics or args.annotations
    if args.all or not ekstra:
        korpus_yukle()
    if args.all or args.predictions:
        print("Tahminler...")
        tahminleri_yukle()
    if args.all or args.topics:
        print("Konular...")
        konulari_yukle()
    if args.all or args.annotations:
        print("Etiketler...")
        etiketleri_yukle()
    if args.all or ekstra:
        print("Ozet:")
        ozet()


if __name__ == "__main__":
    main()
