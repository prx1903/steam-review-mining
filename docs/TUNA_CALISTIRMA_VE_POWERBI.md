# Tuna — çalıştırma sırası ve Power BI rehberi

Bu dosya senin kısmını baştan sona çalıştırmak için. Kod ve SQL Claude yardımıyla yazıldı. Katkı ve yapay zekâ beyanına böyle girecek. Rapordaki yorum cümlelerini sen yazacaksın.

---

## 1. Çalıştırma sırası (CMD, repo klasöründe)

Şifre sormasın diye SQL dosyaları `src\db\run_sql.py` ile çalışır; şifreyi `.env`den alır.

| # | Komut | Ne yapar | Beklenen |
|---|---|---|---|
| 1 | `.env` dosyasını Not Defteri'nde aç | `DB_PASSWORD=` satırına şifreni yaz, `SAMPLE_DIR=data/full` yap | — |
| 2 | `python src\db\config.py` | Bağlantı testi | "Baglanti tamam" |
| 3 | `python src\db\run_sql.py src\db\schema.sql` | 8 tabloyu kurar | Hata yok |
| 4 | `python src\db\load.py` | Korpusu yükler | 20 oyun, 88.466 yorum |
| 5 | `python src\models_sparse\quick_baseline.py` | 3 klasik model, tahmin dosyaları | ~20 sn, LinSVC test macro-F1 ≈ 0,869 |
| 6 | `python src\db\load.py --predictions` | `outputs/predictions/` altındaki bütün modelleri yükler | 5 model × 37.843 satır |
| 7 | `python src\db\run_sql.py src\db\views.sql` | 12 view'u kurar | Birkaç NOTICE normal |
| 8 | `python src\db\run_sql.py -c "SELECT * FROM v_scores WHERE split_name='test'"` | Kontrol | Skorlar 5. adımla aynı |

**Sonradan gelenler** (geldikçe):

| Gelen | Nereye koy | Komut |
|---|---|---|
| Ali'nin `w2v_lstm.csv` | `outputs\predictions\` | `python src\db\load.py --predictions` |
| Hacer'in `topics.csv`, `assignments.csv` | `outputs\topics\` | `python src\db\load.py --topics` |
| İpek'in `annotation_final.csv` | `annotation\` | `python src\db\load.py --annotations` |

View'ları yeniden kurmana gerek yok; veri gelince kendiliğinden güncellenir. Power BI'da sadece **Refresh**.

Yanlış veri gelirse (örneğin eski 3 oyunluk örnekten) `load.py` o satırları atlar ve "UYARI ... veritabaninda yok" yazar. Bunu görürsen dosyayı gönderen kişiye geri dön.

---

## 2. Şu anki sonuçlar (tam korpus, macro-F1)

| Model | test | test_unseen | fark |
|---|---|---|---|
| linsvc_tfidf | 0,869 | 0,854 | 0,016 |
| logreg_tfidf | 0,866 | 0,856 | 0,010 |
| nb_tfidf | 0,855 | 0,840 | 0,015 |
| w2v_avg_mlp | 0,853 | 0,835 | 0,019 |
| w2v_avg_logreg | 0,822 | 0,793 | 0,029 |

Naive Bayes'te `fit_prior=False` kullanıldı. Nedeni kodda yazıyor; sunumda sorulursa anlatabilmelisin.

---

## 3. View'lar — ne gösteriyor, hangi SQL'i öğretiyor

| View | Soru | SQL kavramı |
|---|---|---|
| `v_confusion` | Model nerede yanılıyor (tp, fp, fn, tn) | `COUNT(*) FILTER (WHERE ...)`, `GROUP BY` |
| `v_scores` | Accuracy, macro-F1, olumsuz yakalama | Aritmetik, `NULLIF`, ondalıklı bölme |
| `v_unseen_gap` | Yeni oyunlara genelleme | Aynı view'u iki kez JOIN |
| `v_errors` | Temel: her tahmin tek satır | 5 tablo JOIN, `LEFT JOIN`, `regexp_split_to_array` |
| `v_error_by_genre` | Türe göre hata | `AVG(CASE WHEN ...)`, `COUNT(DISTINCT)` |
| `v_error_by_year` | Çıkış yılına göre hata | `EXTRACT(YEAR FROM ...)` |
| `v_error_by_length` | Uzunluğa göre hata | `NTILE(10) OVER (PARTITION BY ... ORDER BY ...)`, `WITH` |
| `v_disappointed` | Çok oynayıp beğenmeyenler | `PERCENTILE_CONT`, `CROSS JOIN` |
| `v_short_reviews` | 5 kelimeden kısa yorumlar | `CASE` ile gruplama |
| `v_error_by_joke` | Şaka/alay yorumlarda hata | Etiket tablosu, `WHERE ... IS NOT NULL` |
| `v_language_filter` | Dil filtresinin isabeti | `GROUP BY ROLLUP` |
| `v_topics_by_genre` | Türe göre şikâyet konuları | `SUM(COUNT(*)) OVER (PARTITION BY ...)` |

Sunumdan önce her view'u `views.sql` içindeki açıklamalarıyla oku ve en az birini kendin baştan yaz (önerim: `v_error_by_genre`).

---

## 4. Power BI

### Bağlanma
1. Power BI Desktop'ı Microsoft Store'dan kur (ücretsiz).
2. **Home → Get data → More… → PostgreSQL database**.
3. Server: `localhost`, Database: `steam`, Data Connectivity mode: **Import**.
4. Şifreleme hatası çıkarsa ("encrypted connection") **OK** de, şifresiz bağlansın. Kendi bilgisayarında sorun değil.
5. Kimlik: **Database** sekmesi, kullanıcı `postgres`, kendi şifren.
6. Navigator'da sadece `public.v_` ile başlayanları seç → **Load**.

Bağlantı hiç kurulmazsa yedek yol: view'ları CSV'ye dök, Power BI'da **Get data → Text/CSV** ile aç.
`PSQL -U postgres -d steam -c "\copy (SELECT * FROM v_scores) TO 'v_scores.csv' CSV HEADER"`

### Önemli kural
View'lar arasında ilişki kurmuyoruz. Her grafiğin filtresini o grafiğin kendi **Filters** panelinden ver (örneğin `split_name = test`). Bir view'dan alınan filtre diğer view'ları etkilemez.

Oran kolonlarını yüzde göster: alanı seç → **Column tools → Format → Percentage**.

### Sayfa 1 — Model karşılaştırma

| Grafik | Veri | Ayar |
|---|---|---|
| Kümelenmiş çubuk | `v_scores`: Y = model_name, X = macro_f1 | Filtre split_name = test, büyükten küçüğe sırala, veri etiketleri açık |
| Kümelenmiş sütun | `v_unseen_gap`: X = model_name, değerler = test_macro_f1, unseen_macro_f1 | Yeni oyunlarda düşüş |
| Tablo | `v_scores`: model_name, accuracy, macro_f1, f1_olumsuz, olumsuz_yakalama | Filtre split_name = test |
| Tablo | `v_confusion`: model_name, tp, fp, fn, tn | Filtre split_name = test |

### Sayfa 2 — Hata grupları (en iyi model: filtre model_name = linsvc_tfidf, split_name = test)

| Grafik | Veri | Ayar |
|---|---|---|
| Çubuk | `v_error_by_genre`: Y = tur, X = hata_orani | Tooltip'e oyun_sayisi ve n ekle |
| Çizgi + sütun | `v_error_by_length`: X = dilim, sütun = olumsuz_payi, çizgi = hata_orani | Uzunluk ile hata ilişkisi |
| Sütun | `v_short_reviews`: X = grup, Y = hata_orani | |
| Sütun | `v_disappointed`: X = grup, Y = hata_orani | |
| Sütun | `v_error_by_joke`: X = grup, Y = hata_orani | Etiketler gelince |
| %100 yığılmış çubuk | `v_topics_by_genre`: Y = tur, legend = konu, X = pay | Konular gelince |

Bir veri gelmezse (konu, etiket) o grafiği sil; plandaki kesme kuralı.

### Dışa aktarma
**File → Export → Export to PDF**. PDF rapora ve repoya girer, `.pbix` dosyası girmez.

---

## 5. Sunumda sana sorulabilecekler

- Neden yıldız şema? (predictions ortada olgu tablosu; games, splits, models etrafında boyut tabloları)
- `predictions` tablosunun birincil anahtarı neden `(model_id, review_id)`?
- macro-F1 neden accuracy'den daha dürüst? Formülü SQL'de nasıl hesapladın?
- `NTILE` ile `GROUP BY` farkı ne?
- TF-IDF neden sadece train ile fit edildi?
- Naive Bayes'te `fit_prior=False` ne değiştirdi?
