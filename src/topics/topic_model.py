"""Final topic model: TF-IDF + NMF (k=10) fitted on train only, plus one extra
topic for reviews that keep no vocabulary word after the extra stopwords.

Usage: python topic_model.py INPUT_CSV OUT_DIR [labels.json]
"""
import json
import sys

import numpy as np
import pandas as pd
from collections import Counter
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from topic_k_comparison import EXTRA_STOP  # noqa: E402

INPUT, OUT = sys.argv[1], sys.argv[2]
LABELS = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
K = 10

d = pd.read_csv(INPUT, dtype={"review_id": str})
d["text_clean"] = d.text_clean.fillna("empty_review").astype(str)
train = d[d.split == "train"]

stop = sorted(set(EXTRA_STOP))
vec = TfidfVectorizer(min_df=5, max_df=0.5, max_features=20000, stop_words=stop)
X_train = vec.fit_transform(train.text_clean)
X_all = vec.transform(d.text_clean)

nmf = NMF(n_components=K, random_state=42, init="nndsvd", max_iter=400)
nmf.fit(X_train)
W = nmf.transform(X_all)

words = vec.get_feature_names_out()
tops = [[words[i] for i in c.argsort()[::-1][:10]] for c in nmf.components_]

# Reviews with zero weight on every topic (only stopwords / sentiment words left)
# go to an extra topic K. Its terms = most frequent tokens of those train reviews.
empty = W.sum(axis=1) == 0
dominant = np.where(empty, K, W.argmax(axis=1))
empty_train = empty[(d.split == "train").to_numpy()]
cnt = Counter(w for t in train.text_clean[empty_train] for w in t.split())
tops.append([w for w, _ in cnt.most_common(10)])

texts = [t.split() for t in train.text_clean]
dic = Dictionary(texts)
coh = CoherenceModel(topics=tops, texts=texts, dictionary=dic, coherence="c_v",
                     topn=10, processes=1).get_coherence_per_topic()

labels = LABELS or [f"TODO {i}" for i in range(K + 1)]
topics = pd.DataFrame({"topic_id": range(K + 1), "label": labels,
                       "top_terms": [" ".join(t) for t in tops],
                       "coherence": np.round(coh, 4)})
assign = pd.DataFrame({"review_id": d.review_id, "topic_id": dominant})
topics.to_csv(f"{OUT}/topics.csv", index=False)
assign.to_csv(f"{OUT}/assignments.csv", index=False)

# --- extras for labelling and the report ---
d["topic_id"] = dominant
d["weight"] = W.max(axis=1)
with open(f"{OUT}/examples.txt", "w") as f:
    for k in range(K + 1):
        f.write(f"\n===== topic {k}: {' '.join(tops[k])}\n")
        sub = d[(d.topic_id == k) & (d.split == "train")]
        sub = sub[sub.text_raw.str.len().between(40, 600)] if k < K else sub
        for _, r in sub.sort_values("weight", ascending=False).head(25).sample(
                min(8, len(sub)), random_state=0).iterrows():
            f.write(f"- [{r.game}|{'+' if r.voted_up else '-'}] {r.text_raw[:350]!r}\n")

share = d.topic_id.value_counts(normalize=True).sort_index()
neg = d.groupby("topic_id").voted_up.apply(lambda s: 1 - s.mean())
negshare = d[~d.voted_up].topic_id.value_counts(normalize=True).sort_index()
stats = pd.DataFrame({"label": labels, "top_terms": topics.top_terms, "coherence": topics.coherence,
                      "share_all": share, "share_of_negatives": negshare, "pct_negative_within": neg})
stats.round(4).to_csv(f"{OUT}/topic_stats.csv")
pd.crosstab(d.genre, d.topic_id, normalize="index").round(3).to_csv(f"{OUT}/topic_by_genre.csv")
pd.crosstab(d.game, d.topic_id).to_csv(f"{OUT}/topic_by_game_counts.csv")
print(stats.round(3).to_string())
print("overall negative rate", round(1 - d.voted_up.mean(), 3))
