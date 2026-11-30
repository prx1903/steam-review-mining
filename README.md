# Steam Review Mining (CMP4507 Text Mining)

Sentiment classification, error analysis and topic modelling on 88,466 English Steam reviews from 20 games, with a PostgreSQL database and a Power BI dashboard.

Team: Ecem (preprocessing), İpek (corpus, annotation), Ali Barış (word vectors, LSTM), Hacer (topic modelling, report), Tuna Akdoğan (database, classic models, error analysis, dashboard).

## Main results
- Best model: `w2v_lstm` (Word2Vec + BiLSTM), macro-F1 0.874 on test and 0.857 on 4 unseen games. `linsvc_tfidf` is 0.004 behind.
- Errors concentrate on negative, long and joke/sarcastic reviews (21.2% vs. 10.9% error for `linsvc_tfidf`).
- Annotation: 300 reviews, two independent annotators, Cohen's κ = 0.73 for joke/sarcasm.
- Topics: NMF k = 10. Crashes, bugs, price/refund and early access hold 24% of reviews but 44.5% of negative reviews.

## Repository layout
| Path | Content |
|---|---|
| `src/corpus/` | Corpus and split building, language filter, leakage check |
| `src/preprocess/` | `clean_text`, cleaning run, preprocessing ablation (A–D) |
| `src/db/` | Schema, loaders, SQL views, `run_sql.py` |
| `src/models_sparse/` | TF-IDF + Naive Bayes / logistic regression / linear SVM |
| `src/models_dense/` | Averaged Word2Vec + logistic regression / MLP |
| `src/models_neural/` | Word2Vec and GloVe BiLSTM, averaged GloVe, length-only baseline |
| `src/topics/` | Topic model input, k comparison, final NMF model, topic labels |
| `annotation/` | İpek's and Ecem's labels and the adjudicated final labels |
| `docs/steam_panel.pdf` | Power BI dashboard export (4 pages) |

`data/`, `outputs/` and `.env` are not in Git. The dataset is the public Steam game-reviews collection (one CSV per game).

## Setup
```
pip install -r requirements.txt
copy env.example .env        (then fill in the PostgreSQL password)
```
PostgreSQL 16+ with an empty database named `steam`.

## Run order (from the repo root)
```
# 1. Corpus, splits, leakage check
python src/corpus/build_sample.py --games 20 --per-game 5000 --unseen-games 4
python src/corpus/check_leakage.py

# 2. Preprocessing
python src/preprocess/run_clean.py --dir data/full
python src/preprocess/compare_preprocessing.py

# 3. Database
python src/db/run_sql.py src/db/schema.sql
python src/db/load.py

# 4. Models (each writes outputs/predictions/<model>.csv)
python src/models_sparse/quick_baseline.py
python src/models_dense/w2v_avg_logreg.py --dir data/full
python src/models_neural/w2v_lstm.py --dir data/full
python src/models_neural/w2v_lstm.py --dir data/full --vektor glove
python src/models_neural/glove_avg.py --dir data/full
python src/db/load.py --predictions

# 5. Annotated sample (300 reviews from 3 games outside the corpus)
python src/db/load_annotated_sample.py annotation/annotation_final.xlsx

# 6. Topics
python src/topics/build_topic_input.py
python src/topics/topic_k_comparison.py outputs/topics/topic_input.csv outputs/topics
python src/topics/topic_model.py outputs/topics/topic_input.csv outputs/topics src/topics/labels.json
python src/db/load.py --topics

# 7. Views used by the report and the dashboard
python src/db/run_sql.py src/db/views.sql
python src/db/run_sql.py -c "SELECT * FROM v_scores WHERE split_name='test'"
```
GloVe vectors: `glove-wiki-gigaword-300` from gensim-data (link in `src/models_neural/w2v_lstm.py`).

## Evaluation rules
- Main metric: macro-F1 (75% of reviews are positive, so accuracy alone misleads).
- Everything is fitted on train only; settings and thresholds are chosen on validation; test and test_unseen are scored once.
- All reported scores come from the SQL view `v_scores` over the same prediction files.

## AI use
Parts of the code and report were drafted with AI assistance (Claude) and checked, run and edited by the team. Each member's report section states their own AI use.
