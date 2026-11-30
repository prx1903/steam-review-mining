"""Topic modelling (NMF) for the Steam review corpus.

Usage: python topic_k_comparison.py INPUT_CSV OUT_DIR
Fits TF-IDF + NMF on split == train only, compares k in {6,8,10,12}
before/after an extra stopword list, scores c_v coherence with gensim.
"""
import json
import sys

import numpy as np
import pandas as pd
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

INPUT, OUT = sys.argv[1], sys.argv[2]
KS = [6, 8, 10, 12]

EXTRA_STOP = [
    # sentiment / filler words (from the task sheet)
    "good", "great", "fun", "nice", "love", "like", "cool", "amazing", "awesome", "best",
    "really", "pretty", "just", "but", "not", "no", "yes", "do", "play", "game", "recommend",
    "10", "im", "piece", "make", "time", "lot", "get",
    # more generic filler found in the top terms
    "bad", "enjoy", "feel", "want", "thing", "say", "go", "know", "think", "look", "come",
    "use", "try", "need", "way", "be", "have", "let", "see", "give", "take", "actually",
    "overall", "quite", "maybe", "sure", "stuff", "bit", "little", "far", "still", "even",
    "much", "well", "also", "dont", "can", "would", "one", "2", "3", "4", "5", "1",
    "worth", "fantastic", "excellent", "perfect", "decent", "solid", "ok", "okay", "boring",
    "terrible", "awful", "trash", "garbage", "shit", "fucking", "fuck", "lol", "wow",
    "hour", "review", "recommended", "highly", "absolutely", "definitely", "super", "game",
    "games", "playing", "played", "fine", "beautiful", "masterpiece",
    # game / franchise names from the `game` column (+ common abbreviations)
    "fifa", "fallout", "tarkov", "f1", "doom", "pirate", "football",
    "eternal", "diablo", "iv", "assassin", "creed", "valhalla", "ac", "gotham", "knight",
    "batman", "kerbal", "ksp", "ksp2", "runescape", "rs", "rs3", "osrs", "idleon", "blackwake",
    "salzaar", "sands", "outer", "pirate", "warrior", "luffy", "squadron", "star", "war",
    "wars", "ranch", "simulator", "mr", "mine", "cultivation", "command", "conquer", "cnc",
    "soccer", "pso", "storm", "valhalla", "ea", "codemasters", "blizzard", "ubisoft",
    "bethesda", "obsidian", "id", "22", "2022", "eternal",
    "rip", "tear", "slayer", "arkham", "ksp1", "alert", "red",
    # one-word / meme reviews that carry no topic
    "top", "on", "gg", "bruh", "xd", "lol", "hi", "gud", "goty", "real", "2021", "2023",
    "11", "100", "wish", "interest", "especially", "probably",
]


def top_terms(model, words, n=10):
    return [[words[i] for i in comp.argsort()[::-1][:n]] for comp in model.components_]


def main():
    d = pd.read_csv(INPUT, dtype={"review_id": str})
    d["text_clean"] = d.text_clean.fillna("empty_review").astype(str)
    train = d[d.split == "train"]

    texts = [t.split() for t in train.text_clean]
    dic = Dictionary(texts)

    def coherence(topics):
        cm = CoherenceModel(topics=topics, texts=texts, dictionary=dic,
                            coherence="c_v", topn=10, processes=1)
        return cm.get_coherence_per_topic()

    results, runs = [], {}
    for variant, stop in [("baseline", None), ("extra_stop", sorted(set(EXTRA_STOP)))]:
        vec = TfidfVectorizer(min_df=5, max_df=0.5, max_features=20000, stop_words=stop)
        X_train = vec.fit_transform(train.text_clean)
        words = vec.get_feature_names_out()
        for k in KS:
            nmf = NMF(n_components=k, random_state=42, init="nndsvd", max_iter=400)
            nmf.fit(X_train)
            tops = top_terms(nmf, words)
            coh = coherence(tops)
            results.append({"variant": variant, "k": k, "mean_cv": float(np.mean(coh)),
                            "min_cv": float(np.min(coh))})
            runs[f"{variant}_k{k}"] = {"top_terms": [" ".join(t) for t in tops],
                                       "coherence": [float(c) for c in coh]}
            print(variant, k, round(np.mean(coh), 3), flush=True)
            for i, t in enumerate(tops):
                print(f"   {i:2d} {coh[i]:.2f} {' '.join(t)}", flush=True)

    pd.DataFrame(results).to_csv(f"{OUT}/k_comparison.csv", index=False)
    with open(f"{OUT}/runs.json", "w") as f:
        json.dump(runs, f, indent=1)


if __name__ == "__main__":
    main()
