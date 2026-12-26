# v17.1 veri sözlüğü

Özelliklerin hesapları ve satır anahtarları önceki doğrulanmış fiyat tabloları üzerinden korunur. common_feature_dictionary.csv günlük lag, rolling, geçmiş kapsam ve dış kaynak alanlarını ayrıntılı açıklar. V16_RAPOR.md adı küçük harfli v16_RAPOR.md üretim arşivinde yer alıyorsa tarihsel kapsamı gösterir. Güncel politika için split_config.json esastır.

- series_id ürün serisidir. Benzer isimler birleştirilmez. product_name gösterim içindir. Kategori ve seri kimliği kategorik girdidir.
- reference_date, modelin forecast_origin alanıdır ve İstanbul saatiyle 00.00 tahmin kesimini temsil eder. label_available_at = target_available_at = hedef dönem sonu +1 gün. Bu alanlar metadata'dır.
- Günlük H1–H7, t+1–t+7. Gerçek hedefi olan satır kullanılır. Nominal tam 7 takvim günü aynı bölümde. 7 gerçek gözlem şartı yoktur.
- Haftalık H1–H4 dört ardışık 7 günlük dönemdir. Nominal tam 28 takvim günü aynı bölümde. Her hedef hafta kendi içinde ≥4 gerçek fiyat ister. ≥3 ve ≥5 alternatif. all_horizons_ge_N ek tam pencere koşuludur.
- Aylık H1–H6, origin ayından başlayan tam takvim aylarıdır. Origin ayın ilk günü, tamamlanan referans ay ondan önceki aydır. reference_year, reference_month_number, reference_month_sin ve reference_month_cos eski origin_* adlı referans alanlarının yeni adlarıdır. Yeni gerçek origin_* alanları kesim tarihinden hesaplanır ve bu geçişte X'e eklenmez. target_month, target_year, target_month_number ilgili hedef ayın bilgileridir.
- Aylık kalite = ceil(%40 × takvim günü) ve ≥3 ay içi bölüm. Bölümler 1–7, 8–14, 15–21, 22–28, 29–31. Alternatif %30/50/60 ve aynı bölüm şartı. Tam altı ay yalnız ek görünüm.
- Fiyat TL/kg. Günlük min/max gerçek gözlem. Haftalık/aylık min/max hedefi ilgili dönem gerçek günlük min/max fiyatlarının ayrı aritmetik ortalaması. Midpoint = (min + max)/2, işlem ortalaması değildir. NaN korunur.
- reference_observed_day_mask bit0 t−7, bit6 t−1. observed_horizon_mask bit0 t+1, bit6 t+7. İlk 7 günlük sınıflandırma tarih sütunları Parquet timestamp.
- Geçmiş lag/rolling tahmin kesiminde erişilen gözlemlerdir. Mevsimsel hedefe göre hizalanmış özellik geçen yılın bilinen fiyatından gelir. Aynı origin'in gerçekleşmiş kısa horizon hedefi X'e girmez.
- Haftalık ve aylık baseline alanları son geçmiş dönem ve önceki yıl değerlerini saklar. Ortak değerlendirmede aynı seri, origin ve horizon anahtarını kullanın.
- Tarih, maskeler, gözlem kalitesi, hedef, fit, bölüm ve kat bilgileri X değildir. İzinler feature_schema.json ve integration_manifest.json dosyalarındadır.
