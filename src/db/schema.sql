-- CMP4507 Steam Review Mining - veritabani semasi
-- Calistirma:  psql -U postgres -d steam -f src/db/schema.sql

-- =========================================================================
-- HAZIR
-- =========================================================================

CREATE TABLE IF NOT EXISTS games (
    app_id       INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    release_date DATE,
    genre         TEXT,          -- virgulle ayrilmis tum turler
    primary_genre TEXT,          -- ilk tur; panelde kirilim icin
    price        NUMERIC(10,2),
    age_rating   TEXT
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id          BIGINT PRIMARY KEY,
    app_id             INTEGER NOT NULL REFERENCES games(app_id),
    text_raw           TEXT NOT NULL,
    text_clean         TEXT,
    voted_up           BOOLEAN NOT NULL,
    created_at         TIMESTAMP,
    votes_up           INTEGER DEFAULT 0,   -- veri setindeki 'helpfulness'
    playtime_at_review REAL,                -- SAAT cinsinden, ondalikli
    language           TEXT                 -- 'en' veya 'en_short' (langdetect)
);

CREATE INDEX IF NOT EXISTS idx_reviews_app   ON reviews(app_id);
CREATE INDEX IF NOT EXISTS idx_reviews_voted ON reviews(voted_up);


-- =========================================================================
-- SENIN YAZACAGIN BES TABLO
-- Kolonlari asagida yazili, CREATE TABLE ifadelerini sen yaz.
-- Yukaridaki iki tablo ornek olarak duruyor.
-- =========================================================================

-- 1) splits
--    review_id   BIGINT, reviews(review_id)'e referans, birincil anahtar
--    split_name  TEXT, NOT NULL  -- 'train' | 'val' | 'test' | 'test_unseen'
--    Ipucu: split_name icin CHECK kisiti koyarsan yanlis deger giremez.


-- 2) models
--    model_id    SERIAL birincil anahtar
--    model_name  TEXT, NOT NULL, UNIQUE   <-- UNIQUE sart, load betigi buna gore calisiyor
--    description TEXT
--    trained_at  TIMESTAMP


-- 3) predictions
--    model_id   INTEGER, models(model_id)'e referans
--    review_id  BIGINT, reviews(review_id)'e referans
--    y_pred     BOOLEAN, NOT NULL
--    y_prob     REAL
--    DIKKAT: birincil anahtar tek kolon degil, (model_id, review_id) ikilisi.
--            Ayni yorumun dort modelden dort tahmini olacak.
--    Ipucu: PRIMARY KEY (model_id, review_id)


-- 4) topics
--    topic_id   INTEGER birincil anahtar
--    label      TEXT
--    top_terms  TEXT
--    coherence  REAL


-- 5) review_topics
--    review_id  BIGINT, reviews(review_id)'e referans
--    topic_id   INTEGER, topics(topic_id)'e referans
--    PRIMARY KEY (review_id, topic_id)


-- Yazdiktan sonra kontrol:
--   \dt            tablolari listeler
--   \d predictions  bir tablonun yapisini gosterir
