"""CSV dosyalarini Postgres'e yukler.

Tekrar calistirilabilir: ayni satir ikinci kez eklenmez, degisen alanlar guncellenir.
Once schema.sql'i calistirmis olman gerekiyor.

Calistirma:  python src/db/load.py
"""

import sys
from pathlib import Path

import pandas as pd
from psycopg2.extras import execute_values

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.config import SAMPLE_DIR, connect  # noqa: E402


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


def main():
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


if __name__ == "__main__":
    main()
