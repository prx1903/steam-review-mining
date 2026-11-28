-- =========================================================================
-- views.sql — SQL error analysis views
-- =========================================================================
--
-- WHAT IS A VIEW?
--   A saved SELECT query. It stores no data; the query runs again every time
--   the view is read, so newly loaded predictions show up automatically.
--   Power BI reads these views like tables: all calculations stay in SQL,
--   Power BI only draws them.
--
-- RUN (re-runnable):
--   python src/db/run_sql.py src/db/views.sql
--
-- STRUCTURE: one base view (v_errors) turns every prediction into one row;
-- the slicing views are built on top of it, so the joins are written once.
--
-- "error_rate" = wrong predictions / all predictions (lower is better).
-- Main splits for the report: test (seen games) and test_unseen (unseen games).
-- val was used only for tuning; it can be filtered out in the dashboard.
-- =========================================================================

-- Dependent views are dropped first, because CREATE OR REPLACE cannot rename columns.
DROP VIEW IF EXISTS v_unseen_gap, v_scores, v_confusion, v_error_by_genre, v_error_by_year,
    v_error_by_length, v_disappointed, v_short_reviews, v_error_by_joke,
    v_language_filter, v_topics_by_genre, v_errors CASCADE;


-- -------------------------------------------------------------------------
-- 1) v_confusion — confusion matrix per model and split
-- -------------------------------------------------------------------------
-- COUNT(*) FILTER (WHERE ...) counts only the rows that meet the condition.
-- tp: recommended, predicted recommended     fp: not recommended, predicted recommended
-- fn: recommended, predicted not recommended tn: not recommended, predicted not recommended
CREATE VIEW v_confusion AS
SELECT m.model_name,
       s.split_name,
       COUNT(*) FILTER (WHERE r.voted_up     AND p.y_pred)     AS tp,
       COUNT(*) FILTER (WHERE NOT r.voted_up AND p.y_pred)     AS fp,
       COUNT(*) FILTER (WHERE r.voted_up     AND NOT p.y_pred) AS fn,
       COUNT(*) FILTER (WHERE NOT r.voted_up AND NOT p.y_pred) AS tn
FROM predictions p
JOIN models  m USING (model_id)
JOIN reviews r USING (review_id)
JOIN splits  s USING (review_id)
GROUP BY m.model_name, s.split_name;


-- -------------------------------------------------------------------------
-- 2) v_scores — accuracy and macro-F1
-- -------------------------------------------------------------------------
-- F1 of a class = 2*correct / (2*correct + false positives + false negatives).
--   positive class: 2tp / (2tp + fp + fn)
--   negative class: 2tn / (2tn + fn + fp)
-- macro-F1 = mean of the two. Both classes get equal weight, which is more
-- honest than accuracy on data that is 75% positive.
-- NULLIF(x, 0) turns 0 into NULL to avoid division by zero.
-- 2.0 (not 2) forces decimal division; 2 would do integer division.
CREATE VIEW v_scores AS
SELECT model_name,
       split_name,
       tp + fp + fn + tn                                              AS n,
       ROUND((tp + tn)::numeric / NULLIF(tp + fp + fn + tn, 0), 4)    AS accuracy,
       ROUND(2.0 * tp / NULLIF(2 * tp + fp + fn, 0), 4)               AS f1_positive,
       ROUND(2.0 * tn / NULLIF(2 * tn + fn + fp, 0), 4)               AS f1_negative,
       ROUND((2.0 * tp / NULLIF(2 * tp + fp + fn, 0)
            + 2.0 * tn / NULLIF(2 * tn + fn + fp, 0)) / 2, 4)          AS macro_f1,
       -- share of negative reviews the model caught (negative-class recall)
       ROUND(tn::numeric / NULLIF(tn + fp, 0), 4)                     AS negative_recall
FROM v_confusion;


-- -------------------------------------------------------------------------
-- 3) v_unseen_gap — seen games (test) vs. unseen games (test_unseen)
-- -------------------------------------------------------------------------
-- The same view is used twice (aliases t and u): once for test, once for test_unseen.
-- A large gap means the model memorised game-specific words and generalises poorly.
CREATE VIEW v_unseen_gap AS
SELECT t.model_name,
       t.macro_f1                        AS test_macro_f1,
       u.macro_f1                        AS unseen_macro_f1,
       ROUND(t.macro_f1 - u.macro_f1, 4) AS gap
FROM v_scores t
JOIN v_scores u ON u.model_name = t.model_name AND u.split_name = 'test_unseen'
WHERE t.split_name = 'test';


-- -------------------------------------------------------------------------
-- 4) v_errors — BASE VIEW: one row per prediction with everything needed
-- -------------------------------------------------------------------------
-- word_count: split the text on whitespace and count the pieces.
--   regexp_split_to_array(text, '\s+') = split on one or more whitespace characters.
-- LEFT JOIN annotations keeps unlabelled reviews too (joke = NULL for them).
CREATE VIEW v_errors AS
SELECT m.model_name,
       s.split_name,
       r.review_id,
       r.app_id,
       g.name                                   AS game,
       COALESCE(g.primary_genre, 'Unknown')     AS genre,
       EXTRACT(YEAR FROM g.release_date)::int   AS release_year,
       r.voted_up,
       p.y_pred,
       (p.y_pred = r.voted_up)                  AS correct,
       array_length(regexp_split_to_array(btrim(r.text_raw), '\s+'), 1) AS word_count,
       r.playtime_at_review                     AS playtime_hours,
       a.joke,
       a.is_english
FROM predictions p
JOIN models  m USING (model_id)
JOIN reviews r USING (review_id)
JOIN splits  s USING (review_id)
JOIN games   g ON g.app_id = r.app_id
LEFT JOIN annotations a ON a.review_id = r.review_id;


-- -------------------------------------------------------------------------
-- 5) v_error_by_genre — error rate by genre
-- -------------------------------------------------------------------------
-- AVG(CASE WHEN correct THEN 0 ELSE 1 END) = share of wrong predictions.
-- 9 of the 20 games are Action. In genres with one game the rate reflects that
-- single game; n_games is there to make this visible.
CREATE VIEW v_error_by_genre AS
SELECT model_name, split_name, genre,
       COUNT(DISTINCT app_id)                                  AS n_games,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN correct  THEN 0 ELSE 1 END), 4)     AS error_rate,
       ROUND(AVG(CASE WHEN voted_up THEN 0 ELSE 1 END), 4)     AS negative_share
FROM v_errors
GROUP BY model_name, split_name, genre;


-- -------------------------------------------------------------------------
-- 6) v_error_by_year — error rate by game release year
-- -------------------------------------------------------------------------
CREATE VIEW v_error_by_year AS
SELECT model_name, split_name, release_year,
       COUNT(DISTINCT app_id)                                  AS n_games,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN correct THEN 0 ELSE 1 END), 4)      AS error_rate
FROM v_errors
GROUP BY model_name, split_name, release_year;


-- -------------------------------------------------------------------------
-- 7) v_error_by_length — error rate by review length decile
-- -------------------------------------------------------------------------
-- NTILE(10) OVER (PARTITION BY ... ORDER BY word_count):
--   a window function. Within each model + split it sorts reviews from short to
--   long and splits them into 10 equal groups. 1 = shortest 10%, 10 = longest 10%.
--   Unlike GROUP BY it does not merge rows; it adds a group number to each row.
-- negative_share matters: negative reviews are longer (median 32 vs. 12 words).
-- If the model leans on length, these two columns show it together.
CREATE VIEW v_error_by_length AS
WITH ranked AS (
    SELECT *,
           NTILE(10) OVER (PARTITION BY model_name, split_name ORDER BY word_count) AS decile
    FROM v_errors
)
SELECT model_name, split_name, decile,
       MIN(word_count)                                         AS min_words,
       MAX(word_count)                                         AS max_words,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN correct  THEN 0 ELSE 1 END), 4)     AS error_rate,
       ROUND(AVG(CASE WHEN voted_up THEN 0 ELSE 1 END), 4)     AS negative_share
FROM ranked
GROUP BY model_name, split_name, decile;


-- -------------------------------------------------------------------------
-- 8) v_disappointed — long playtime but not recommended
-- -------------------------------------------------------------------------
-- "High playtime" = playtime in the top 25% of all reviews.
-- The threshold is computed from the data with PERCENTILE_CONT (about 99 hours).
-- The CTE returns one number; CROSS JOIN attaches it to every row.
-- Question: among negative reviews, are high-playtime reviews harder to classify?
CREATE VIEW v_disappointed AS
WITH threshold AS (
    SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY playtime_at_review) AS hours
    FROM reviews
)
SELECT e.model_name, e.split_name,
       CASE WHEN e.playtime_hours >= t.hours THEN 'high playtime (top 25%)'
            ELSE 'other' END                                   AS review_group,
       ROUND(MAX(t.hours)::numeric, 1)                         AS threshold_hours,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN e.correct THEN 0 ELSE 1 END), 4)    AS error_rate
FROM v_errors e
CROSS JOIN threshold t
WHERE NOT e.voted_up                       -- negative reviews only
  AND e.playtime_hours IS NOT NULL
GROUP BY e.model_name, e.split_name, review_group;


-- -------------------------------------------------------------------------
-- 9) v_short_reviews — reviews shorter than 5 words
-- -------------------------------------------------------------------------
-- "good", "trash", "10/10": the lower bound where the text alone has to be enough.
CREATE VIEW v_short_reviews AS
SELECT model_name, split_name,
       CASE WHEN word_count < 5 THEN 'short (<5 words)' ELSE 'normal' END AS review_group,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN correct  THEN 0 ELSE 1 END), 4)     AS error_rate,
       ROUND(AVG(CASE WHEN voted_up THEN 0 ELSE 1 END), 4)     AS negative_share
FROM v_errors
GROUP BY model_name, split_name, review_group;


-- -------------------------------------------------------------------------
-- 10) v_error_by_joke — error rate on joke / sarcastic reviews
-- -------------------------------------------------------------------------
-- Test reviews labelled by hand by Ipek and Ecem. Unlabelled reviews (joke NULL) excluded.
-- The sample is small (300 reviews); always read the n column.
CREATE VIEW v_error_by_joke AS
SELECT model_name, split_name,
       CASE WHEN joke THEN 'joke / sarcasm' ELSE 'literal' END AS review_group,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN correct THEN 0 ELSE 1 END), 4)      AS error_rate
FROM v_errors
WHERE joke IS NOT NULL
GROUP BY model_name, split_name, review_group;


-- -------------------------------------------------------------------------
-- 11) v_language_filter — accuracy of the language filter
-- -------------------------------------------------------------------------
-- Only reviews the filter called English entered the corpus. In the hand labels,
-- the share with is_english = 1 is how often the filter was right.
-- language column: the filter's tag (en / en_short / neutral).
CREATE VIEW v_language_filter AS
SELECT r.language                                              AS filter_label,
       COUNT(*)                                                AS n,
       ROUND(AVG(CASE WHEN a.is_english THEN 1 ELSE 0 END), 4) AS truly_english
FROM annotations a
JOIN reviews r USING (review_id)
GROUP BY ROLLUP (r.language);   -- ROLLUP: one row per tag + a total row (NULL label)


-- -------------------------------------------------------------------------
-- 12) v_topics_by_genre — complaint topics in negative reviews, by genre
-- -------------------------------------------------------------------------
-- Hacer's topic assignments. topic_id = -1 (no topic) excluded.
-- share: fraction of the genre's negative reviews in this topic.
--   SUM(COUNT(*)) OVER (PARTITION BY genre) = total for the same genre; the window
--   function runs on top of the GROUP BY result.
CREATE VIEW v_topics_by_genre AS
SELECT COALESCE(g.primary_genre, 'Unknown')                    AS genre,
       t.label                                                 AS topic,
       COUNT(*)                                                AS n,
       ROUND(COUNT(*)::numeric
             / SUM(COUNT(*)) OVER (PARTITION BY COALESCE(g.primary_genre, 'Unknown')), 4) AS share
FROM review_topics rt
JOIN topics  t USING (topic_id)
JOIN reviews r USING (review_id)
JOIN games   g ON g.app_id = r.app_id
WHERE rt.topic_id <> -1
GROUP BY COALESCE(g.primary_genre, 'Unknown'), t.label;
