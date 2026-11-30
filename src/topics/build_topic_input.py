"""Builds the input file for the topic model: one row per review with game, genre,
split, label and cleaned text.

Usage (from the repo root):
    python src/topics/build_topic_input.py            # writes outputs/topics/topic_input.csv
Then:
    python src/topics/topic_model.py outputs/topics/topic_input.csv outputs/topics src/topics/labels.json
    python src/db/load.py --topics
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "full"
OUT = ROOT / "outputs" / "topics" / "topic_input.csv"

reviews = pd.read_csv(DATA / "reviews.csv", dtype={"review_id": str})
splits = pd.read_csv(DATA / "splits.csv", dtype={"review_id": str})
games = pd.read_csv(DATA / "games.csv")

d = (reviews.merge(splits, on="review_id", validate="one_to_one")
            .merge(games[["app_id", "name", "primary_genre"]], on="app_id"))
d = d.rename(columns={"name": "game", "primary_genre": "genre", "split_name": "split"})
d["genre"] = d["genre"].fillna("Unknown")
d = d[["review_id", "app_id", "game", "genre", "split", "voted_up", "text_clean", "text_raw"]]

OUT.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(OUT, index=False)
print(f"{len(d)} reviews -> {OUT}")
