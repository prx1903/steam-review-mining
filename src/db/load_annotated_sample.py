"""Loads the hand-checked joke / language labels into the database.

Source: the main labelling round (300 reviews) from data/sample (3 games: Undisputed,
The Quarry, Doki Doki Literature Club). These games are NOT in the 20-game corpus, so the
reviews are added under their own split name, 'annotated_sample'. For the trained models
they are reviews from unseen games.

Label provenance (also written to annotations.note):
  Two independent annotators: Ipek (checked AI pre-labels) and Ecem (blank file). Joke kappa 0.73;
  the 16 disagreements were adjudicated by Tuna (annotation/annotation_final.xlsx, sheet Adjudication).

What it does (re-runnable):
  1. Allows the split name 'annotated_sample' in the splits table.
  2. Inserts the 3 sample games, the 300 labelled reviews and their split rows.
  3. Inserts the labels into annotations.

After this:
  python src/models_sparse/quick_baseline.py     (predicts these reviews too)
  python src/db/load.py --predictions
  -> v_error_by_joke shows error rates for split 'annotated_sample'.

Usage (from the repo root):
  python src/db/load_annotated_sample.py annotation/annotation_final.xlsx
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.config import REPO_ROOT, connect  # noqa: E402
from db.load import toplu_ekle as bulk_upsert  # noqa: E402

SPLIT = "annotated_sample"
NOTE = "Two independent annotators (Ipek, Ecem), kappa 0.73; 16 disagreements adjudicated by Tuna"
SAMPLE_DIR = REPO_ROOT / "data" / "sample"
SHEET = "Ana Etiketleme"   # main round; the 30-review pilot sheet is not used


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/db/load_annotated_sample.py <labels.xlsx>")
    labels = pd.read_excel(sys.argv[1], sheet_name=SHEET)
    labels = labels[["review_id", "joke", "is_english"]].dropna()
    for c in ("joke", "is_english"):
        labels[c] = labels[c].astype(int).astype(bool)
    print(f"{len(labels)} labelled reviews read ({labels['joke'].sum()} joke, "
          f"{(~labels['is_english']).sum()} not English)")

    reviews = pd.read_csv(SAMPLE_DIR / "reviews.csv")
    games = pd.read_csv(SAMPLE_DIR / "games.csv")
    reviews = reviews[reviews["review_id"].isin(labels["review_id"])]
    missing = len(labels) - len(reviews)
    if missing:
        print(f"  WARNING: {missing} labelled review_ids not found in {SAMPLE_DIR / 'reviews.csv'}")
    games = games[games["app_id"].isin(reviews["app_id"])]
    if "primary_genre" not in games.columns:
        games["primary_genre"] = games["genre"].astype(str).str.split(",").str[0].str.strip()

    with connect() as conn:
        with conn.cursor() as cur:
            # 1) allow the new split name
            cur.execute("ALTER TABLE splits DROP CONSTRAINT IF EXISTS splits_split_name_check;")
            cur.execute("""ALTER TABLE splits ADD CONSTRAINT splits_split_name_check
                           CHECK (split_name IN ('train','val','test','test_unseen','annotated_sample'));""")
            # 2) games, reviews, splits
            bulk_upsert(cur, "games", games,
                        ["app_id", "name", "release_date", "genre", "primary_genre", "price", "age_rating"],
                        anahtar=["app_id"])
            bulk_upsert(cur, "reviews", reviews,
                        ["review_id", "app_id", "text_raw", "text_clean", "voted_up",
                         "created_at", "votes_up", "playtime_at_review", "language"],
                        anahtar=["review_id"])
            bulk_upsert(cur, "splits", reviews.assign(split_name=SPLIT),
                        ["review_id", "split_name"], anahtar=["review_id"])
            # 3) labels
            bulk_upsert(cur, "annotations", labels.assign(note=NOTE),
                        ["review_id", "joke", "is_english", "note"], anahtar=["review_id"])
        conn.commit()
    print(f"Done. Split '{SPLIT}': {len(reviews)} reviews. Next: quick_baseline.py, then load.py --predictions")


if __name__ == "__main__":
    main()
