"""Ortak ayarlar ve veritabani baglantisi.

Diger butun betikler buradan okur. Sifre koda yazilmaz, .env dosyasindan gelir.
"""

import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

# .env dosyasini depo kokunden yukle (bu dosya src/db/ altinda)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")

DATA_ROOT = Path(os.getenv("DATA_ROOT", "."))
SAMPLE_DIR = REPO_ROOT / os.getenv("SAMPLE_DIR", "data/sample")
OUTPUT_DIR = REPO_ROOT / "outputs"

SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def connect():
    """Postgres baglantisi acar. Kapatmayi unutma, veya 'with' ile kullan."""
    password = os.getenv("DB_PASSWORD")
    if not password:
        raise RuntimeError(
            "DB_PASSWORD bos. .env dosyasini olusturdun mu? "
            ".env.example dosyasini .env adiyla kopyala ve sifreni yaz."
        )
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "steam"),
        user=os.getenv("DB_USER", "postgres"),
        password=password,
    )


def check_connection():
    """Baglanti testi. Dogrudan calistirilabilir: python src/db/config.py"""
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            print("Baglanti tamam:", cur.fetchone()[0].split(",")[0])
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name;"
            )
            tables = [row[0] for row in cur.fetchall()]
            print("Tablolar:", tables if tables else "(hic yok - once schema.sql calistir)")


if __name__ == "__main__":
    print("DATA_ROOT :", DATA_ROOT)
    print("Var mi    :", DATA_ROOT.exists())
    print("SAMPLE_DIR:", SAMPLE_DIR)
    print()
    check_connection()
