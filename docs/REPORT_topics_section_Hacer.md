# Topic Modelling

## Method

We used **NMF** (scikit-learn, `init="nndsvd"`, `random_state=42`, `max_iter=400`) on **TF-IDF** vectors of `text_clean` (`min_df=5`, `max_df=0.5`, `max_features=20000`). The vectorizer and NMF were **fitted on the training split only** (50,623 reviews). All 88,466 reviews (train, val, test, test_unseen) were then mapped with `transform`, the same rule we used for the classifiers. Each review's dominant topic is the topic with the highest NMF weight.

Coherence is **c_v** (gensim `CoherenceModel`, top 10 terms, reference texts = tokenised training reviews).

**Extra stopwords.** With the default vocabulary the topics were made of sentiment words (*good, fun, love, nice, cool*) and game/franchise names (*fifa, fallout, doom, piece, runescape*). We added a topic-specific stopword list of about 150 words: (a) sentiment and filler words, plus `not`/`no`, which preprocessing keeps for the sentiment models but which carry no topic, (b) all game and franchise names from the `game` column plus common abbreviations and catch-phrases (*ksp, rs3, rip & tear, arkham, red alert*), (c) one-word meme reviews (*gg, top, bruh, xd*). The full list is in `topic_k_comparison.py`; the final model is `topic_model.py`.

**Reviews with no topic words.** 27% of the reviews have 3 tokens or fewer, and many are only "good game" or "fun". After the extra stopwords, 15.7% of the reviews keep no word from the vocabulary and get zero weight on every NMF topic. Using argmax would put all of them silently into topic 0, so we give them a separate topic (id 10, *noise / short generic praise*). Its top terms are the most frequent tokens in those reviews. It is not an NMF component, and its coherence is reported only for completeness.

## Choice of k

**Table X. Mean c_v coherence by k, before and after the extra stopwords (NMF, train split)**

| k | mean c_v, default stopwords | mean c_v, extra stopwords |
|---|---|---|
| 6 | 0.460 | 0.559 |
| 8 | 0.457 | **0.598** |
| 10 | 0.449 | 0.580 |
| 12 | 0.430 | 0.571 |

The extra stopwords raise coherence by about 0.10–0.14 at every k, and the topics change from sentiment and game names to real themes. k = 8 has the highest mean coherence. However, its largest topic is a catch-all ("update player work early access new people…") that holds 48% of the non-empty reviews. **We chose k = 10.** Its coherence is close to k = 8 (0.580 vs 0.598). It splits that catch-all into separate *early access / updates*, *crashes* and *player base / servers* topics, and all ten topics can be named clearly. At k = 12 coherence drops again, and the extra topics are near-duplicates (two "old/classic" topics, two "update/early access" topics).

## Topics

**Table Y. Final topics (k = 10 NMF topics + 1 no-topic group), share of all 88,466 reviews**

| id | label | top 10 terms | c_v | share |
|---|---|---|---|---|
| 0 | early access / updates & development | update early access work wait dev release money new content | 0.60 | 12.8% |
| 1 | price / purchase / refund | buy sale money price steam refund dead scam never abandon | 0.59 | 4.2% |
| 2 | playing with friends / multiplayer fun | friend funny chill op solo people ship experience join online | 0.46 | 2.6% |
| 3 | remaster / classic nostalgia | remaster classic original old rts graphic fan nostalgia version hope | 0.70 | 4.1% |
| 4 | bugs & glitches | bug fixe fix price break glitch issue car graphic pc | 0.60 | 2.4% |
| 5 | story / characters / combat | story character gameplay combat world graphic new level fan quest | 0.54 | 35.8% |
| 6 | city builder / roguelite mechanics | city builder building settlement rogue roguelike challenge roguelite genre resource | 0.81 | 4.9% |
| 7 | long-time players / years played | year old 15 ago life 20 steam day never school | 0.55 | 4.2% |
| 8 | crashes / unplayable | crash keep issue fix minute load start constantly race unplayable | 0.49 | 4.7% |
| 9 | player base / servers / online | player free server people single dead base bot fps online | 0.48 | 8.7% |
| 10 | noise / short generic praise (no topic words) | good game fun love rip tear nice like cool top | 0.37 | 15.7% |

Mean c_v of the ten NMF topics = 0.580. No topic holds more than 50% of the reviews; the largest is topic 5 with 35.8%. Topic 5 is the broad "general gameplay review" topic (story, characters, combat, world), and it is dominant for RPG (70%) and Action (43%) games. Some topics are strongly tied to one game, because that game's reviews are about one theme: *remaster / classic nostalgia* comes mostly from Command & Conquer Remastered (it covers 54% of Strategy reviews), *city builder / roguelite* from Against the Storm, and *long-time players* from RuneScape. *Early access / updates* covers 51% of the Indie reviews, which are all Kerbal Space Program 2 reviews. See the dashboard figure "topics by genre" (Figure Z).

## Topics in negative reviews

24.8% of all reviews are negative (`voted_up == False`). The most negative topics are all technical or commercial problems. **Crashes / unplayable** is 55% negative. **Bugs & glitches** and **price / purchase / refund** are 48% negative each, and **early access / updates** is 41% negative. Together these four topics cover 24.0% of all reviews but 44.5% of the negative reviews. Early access / updates alone accounts for 21% of all negative reviews, driven mainly by Kerbal Space Program 2. **Player base / servers / online** (35% negative) shows the "dead game" complaint for multiplayer titles such as Hired Ops and Blackwake. The topics about content and genre are mostly positive: city builder / roguelite (6% negative), remaster / nostalgia (7%) and playing with friends (13%). The no-topic group is only 6% negative, which shows that very short reviews are mostly short praise. Story / characters / combat (22%) is close to the corpus average.

**Table W. Negative reviews by topic**

| id | label | % negative within topic | share of all negative reviews |
|---|---|---|---|
| 8 | crashes / unplayable | 55.4% | 10.4% |
| 1 | price / purchase / refund | 48.0% | 8.1% |
| 4 | bugs & glitches | 48.0% | 4.6% |
| 0 | early access / updates & development | 41.5% | 21.3% |
| 9 | player base / servers / online | 34.8% | 12.3% |
| 7 | long-time players / years played | 25.8% | 4.4% |
| 5 | story / characters / combat | 22.0% | 31.7% |
| 2 | playing with friends / multiplayer fun | 13.0% | 1.4% |
| 3 | remaster / classic nostalgia | 7.2% | 1.2% |
| 6 | city builder / roguelite mechanics | 5.7% | 1.1% |
| 10 | noise / short generic praise | 5.6% | 3.5% |
