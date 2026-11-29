-- =========================================================================
-- CMP4507 Steam Review Mining — veritabani semasi
--
-- Calistirma (CMD, proje klasorunde):
--   "C:\Program Files\PostgreSQL\19\bin\psql.exe" -U postgres -d steam -f src\db\schema.sql
--
-- Dosya tekrar calistirilabilir: IF NOT EXISTS sayesinde var olan tablolara
-- dokunmaz, hata da vermez.
--
-- GENEL YAPI (yildiz sema)
--   Merkezde "olgu" tablolari: reviews ve predictions. Her satir bir olay:
--   bir yorum, bir modelin bir yorum icin tahmini.
--   Etrafinda "boyut" tablolari: games, splits, models, topics, annotations.
--   Bunlar olgulari dilimlemek icin: ture gore, bolume gore, modele gore...
--   Power BI tam olarak bu yapiyi sever.
--
-- SIRA ONEMLI
--   Bir tablo baska bir tabloya REFERENCES ile baglaniyorsa, baglandigi tablo
--   once olusturulmali. Bu yuzden: games -> reviews -> digerleri.
-- =========================================================================


-- -------------------------------------------------------------------------
-- 1) games — her oyun bir satir
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS games (
    app_id        INTEGER PRIMARY KEY,   -- Steam'in oyun numarasi; benzersiz
    name          TEXT NOT NULL,
    release_date  DATE,                  -- bos olabilir, NOT NULL yok
    genre         TEXT,                  -- "Action, Indie" gibi tum turler
    primary_genre TEXT,                  -- ilk tur; panelde kirilim icin
    price         NUMERIC(10,2),         -- para: REAL degil NUMERIC, yuvarlama hatasi olmaz
    age_rating    TEXT
);
-- PRIMARY KEY = "bu kolon her satiri tek basina tanimlar".
-- Iki kural birden getirir: tekrar edemez (UNIQUE) ve bos olamaz (NOT NULL).


-- -------------------------------------------------------------------------
-- 2) reviews — her yorum bir satir. Projenin ana tablosu.
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS reviews (
    review_id          BIGINT PRIMARY KEY,  -- app_id * 10.000.000 + satir no; INTEGER'a sigmaz
    app_id             INTEGER NOT NULL REFERENCES games(app_id),
    text_raw           TEXT NOT NULL,
    text_clean         TEXT,                -- Ecem'in modulu dolduracak
    voted_up           BOOLEAN NOT NULL,    -- etiket: tavsiye ediyor mu
    created_at         TIMESTAMP,
    votes_up           INTEGER DEFAULT 0,   -- veri setindeki 'helpfulness'
    playtime_at_review REAL,                -- SAAT, ondalikli
    language           TEXT                 -- en / en_short / neutral
);
-- REFERENCES games(app_id) = YABANCI ANAHTAR (foreign key).
-- Anlami: "app_id, games tablosunda var olan bir oyun olmak zorunda."
-- Var olmayan bir oyunun yorumunu eklemeye kalkarsan veritabani reddeder.
-- Bu yuzden load.py once games'i, sonra reviews'i yukluyor.

CREATE INDEX IF NOT EXISTS idx_reviews_app   ON reviews(app_id);
CREATE INDEX IF NOT EXISTS idx_reviews_voted ON reviews(voted_up);
-- INDEX = kitabin arkasindaki dizin. "Su oyunun yorumlari" gibi sorgular
-- butun tabloyu taramak yerine dogrudan ilgili satirlara gider.
-- Birincil anahtarlar zaten otomatik indekslenir; bunlar ek olanlar.


-- -------------------------------------------------------------------------
-- 3) splits — her yorumun hangi bolumde oldugu
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS splits (
    review_id  BIGINT PRIMARY KEY
               REFERENCES reviews(review_id) ON DELETE CASCADE,
    split_name TEXT NOT NULL
               CHECK (split_name IN ('train', 'val', 'test', 'test_unseen', 'annotated_sample'))
);
-- PRIMARY KEY review_id: bir yorum tek bir bolumde olabilir. Ayni yorumu
-- hem train'e hem test'e koymaya calisirsan veritabani reddeder —
-- sizintiya karsi ikinci bir emniyet kemeri.
--
-- CHECK = izin verilen degerler listesi. 'Train' ya da 'tset' gibi bir
-- yazim hatasi tabloya hic giremez.
--
-- ON DELETE CASCADE: bir yorum silinirse onun bolum kaydi da kendiliginden
-- silinir. Ortada sahipsiz satir kalmaz.


-- -------------------------------------------------------------------------
-- 4) models — her model bir satir
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS models (
    model_id    INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_name  TEXT NOT NULL UNIQUE,
    description TEXT,
    trained_at  TIMESTAMP
);
-- GENERATED ALWAYS AS IDENTITY = numarayi veritabani kendisi verir: 1, 2, 3...
-- Sen sadece model_name yazarsin. (Eski usulu: SERIAL. Ayni isi gorur,
-- IDENTITY SQL standardi oldugu icin tercih edildi.)
--
-- model_name UNIQUE: ayni adla iki model kaydedilemez. quick_baseline.py
-- "ON CONFLICT (model_name)" ile bu kurala dayaniyor: model yeniden
-- egitilince yeni satir acmak yerine eskisini gunceller. UNIQUE olmasa
-- o komut hata verir.


-- -------------------------------------------------------------------------
-- 5) predictions — her modelin her yorum icin tahmini
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    model_id  INTEGER NOT NULL REFERENCES models(model_id)   ON DELETE CASCADE,
    review_id BIGINT  NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
    y_pred    BOOLEAN NOT NULL,
    y_prob    REAL CHECK (y_prob BETWEEN 0 AND 1),
    PRIMARY KEY (model_id, review_id)
);
-- BILESIK BIRINCIL ANAHTAR — semanin en onemli dersi.
-- Ayni yorumun her modelden bir tahmini olacak: Naive Bayes, Logistic
-- Regression, SVM, word2vec, LSTM. Yani review_id tek basina tekrar eder,
-- model_id tek basina da tekrar eder. Benzersiz olan ikisinin CIFTI:
-- "su model, su yorum icin" yalnizca bir kez tahmin yapabilir.
-- Tek kolon birincil anahtar yapsaydik ikinci model yuklenirken hata alirdik.
--
-- y_prob CHECK: olasilik 0 ile 1 arasinda olmali. Bos (NULL) olabilir;
-- linear SVM olasilik vermiyor. NULL degerler CHECK'ten gecer.

CREATE INDEX IF NOT EXISTS idx_predictions_review ON predictions(review_id);
-- Bilesik anahtar (model_id, review_id) sirasiyla indekslenir; "su modelin
-- tahminleri" hizlidir ama "su yorumun tum tahminleri" yavas kalir.
-- Bu ek indeks ikincisi icin. Hata analizinde cok kullanacaksin.


-- -------------------------------------------------------------------------
-- 6) topics — Hacer'in buldugu sikayet konulari
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS topics (
    topic_id  INTEGER PRIMARY KEY,
    label     TEXT NOT NULL,
    top_terms TEXT,
    coherence REAL
);

INSERT INTO topics (topic_id, label) VALUES (-1, 'konu atanmadi')
ON CONFLICT (topic_id) DO NOTHING;
-- Hacer, 5 kelimeden kisa yorumlara topic_id = -1 veriyor. review_topics
-- tablosu topics'e yabanci anahtarla bagli oldugu icin -1'in burada
-- var olmasi gerekiyor, yoksa o yorumlar yuklenemez.
-- ON CONFLICT DO NOTHING: dosya ikinci kez calisirsa ayni satiri eklemeye
-- calisip hata vermez.


-- -------------------------------------------------------------------------
-- 7) review_topics — hangi olumsuz yoruma hangi konu atandi
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS review_topics (
    review_id BIGINT  PRIMARY KEY REFERENCES reviews(review_id) ON DELETE CASCADE,
    topic_id  INTEGER NOT NULL    REFERENCES topics(topic_id)
);
-- PRIMARY KEY sadece review_id: her yoruma tek bir konu (en baskin olani).
-- Hacer'in assignments.csv dosyasi da yorum basina tek satir. Ileride bir
-- yoruma birden fazla konu atamak isterseniz anahtar (review_id, topic_id)
-- olur.


-- -------------------------------------------------------------------------
-- 8) annotations — Ipek ve Ecem'in elle etiketledigi yorumlar
-- -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS annotations (
    review_id  BIGINT PRIMARY KEY REFERENCES reviews(review_id) ON DELETE CASCADE,
    joke       BOOLEAN NOT NULL,   -- saka / meme / alay mi
    is_english BOOLEAN NOT NULL,   -- dil filtresi dogru mu calismis
    note       TEXT
);
-- Sadece 300 satir olacak. Hata analizinde predictions ile JOIN'lenip
-- "modeller saka yorumlarda ne kadar yaniliyor" sorusuna cevap verecek.


-- =========================================================================
-- Kontrol icin psql'de:
--   \dt               tablolari listeler (8 tane olmali)
--   \d predictions    bir tablonun yapisini gosterir
-- =========================================================================
