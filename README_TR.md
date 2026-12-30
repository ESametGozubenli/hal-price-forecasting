[**English**](README.md)

# HAL Fiyat Tahmini ve İşletme Karar Destek Sistemi

## Akademik revizyon · Tamamlanan geliştirme CV'si

**180/180 regresyon fold'u tamamlandı.** Altı min/maks görevin her birinde 10 algoritma ve üç genişleyen pencere var. Günlük, haftalık ve aylık kapsam 60'ar fold. Haftalık 24 arşiv kaydı doğrulanarak yeniden kullanıldı, 36 fold yeni eğitildi. Yeni model seçimi, ana doğrulama ve retrospektif değerlendirme bekliyor. Çalışan uygulama sürümü [main dalında](https://github.com/ESametGozubenli/hal-price-forecasting/tree/main).

| Model ailesi | E0 adayları |
|---|---|
| Doğrusal ve marj tabanlı | Linear Regression, Ridge Regression, LinearSVR |
| Torbalama ve rastgele ağaçlar | Random Forest, Extra Trees |
| Gradient boosting | XGBoost, LightGBM, CatBoost |
| Sinir ağları | PyTorch MLP ve LSTM |

Sınıflandırma revizyonu bekliyor. Kümeleme özellik ve revizyon çalışması Burak koordinasyonunda. Aşağıdaki tarihsel metrikler daha önce doğrulanan uygulama modellerine aittir.

[Geliştirme sonuçları ve grafikler](academic_revision/README.md) · [180 fold'un özet metrikleri](reports/academic_revision/e0_cv_folds.csv)


Üç kişilik Makine Öğrenmesi dersi projesi. Halden alım, stok ve maliyet planlaması için TL/kg cinsinden minimum ve maksimum fiyat, bağımsız fiyat yönü ve yeterli geçmişe sahip ürünlerin fiyat davranışı profili üretilir.

- **Fiyat.** Altı global regresyon modeli Direct Multi-Step ile 7 ayrı gün, 4 haftalık ortalama ve 6 aylık ortalama tahmin eder.
- **Yön.** Üç bağımsız sınıflandırıcı düşüş, yatay ve artış sınıfları üretir. Kısa vadede tek 7 günlük etiket, diğer görevlerde vade başına etiket vardır.
- **Davranış.** Sabit K-Means kataloğu 231 ürün serisinin 90’ını kapsar.
- **Servis.** FastAPI, ortak tahmin motoru ve SQLite önbelleğini kullanır. Otomasyon aday anlık görüntüyü doğruladıktan sonra etkinleştirir.

İBB HAL arşivi 04.01.2016–26.10.2026 arasında 307.481 temiz kayıt içerir. Ayrı inference anlık görüntüsünde 309.567 HAL kaydı vardır. Üç nihai regresyon modeline TCMB USD/EUR özellikleri eklendi. Motorin, TÜFE ve Tarım-GFE koşullu araştırma deneylerinde değerlendirildi. [Veri kaynakları ve erişim](docs/DATASET.md)

Lag, rolling istatistikleri, takvim, döngüsel kodlama, orta nokta, spread, geçmiş fiyat değişimleri ve gözlem kapsamı kullanılır. Üç genişleyen CV katı ve ayrı ana doğrulama ile seçim yapılır. Tarihsel test retrospektiftir. V1 dört regresyon algoritmasını karşılaştırdı. V2/V3 log, göreli log, residual, MAE loss, zaman ağırlığı ve Optuna yöntemlerini değerlendirdi. Yön V2’de sınıf, yumuşak ve karar ağırlıkları, CatBoost ayarı, yakınsama, ensemble ve aylık E-FX denendi.

| Görev | Model / deney | MAE TL/kg | RMSE TL/kg | R² |
|---|---|---:|---:|---:|
| Günlük min | LightGBM / E0 | 13,30 | 48,69 | 0,951 |
| Günlük maks | LightGBM / E-FX | 15,03 | 55,48 | 0,957 |
| Haftalık min | LightGBM / E0 | 16,80 | 57,47 | 0,891 |
| Haftalık maks | LightGBM / E0 | 19,64 | 66,61 | 0,907 |
| Aylık min | LightGBM / E-FX | 36,70 | 136,43 | 0,239 |
| Aylık maks | CatBoost / E-FX | 29,26 | 72,77 | 0,788 |

| Yön | Model | Tarihsel Macro F1 | Dummy |
|---|---|---:|---:|
| Kısa | CatBoost E0 | 0,4946 | 0,1504 |
| Haftalık | CatBoost V2 | 0,4362 | 0,1178 |
| Aylık | Logistic Regression E0 | 0,4591 | 0,2025 |

Aylık maksimumda ortak örneklerde ML birincil hata 26,469, Naive 29,895 ve Seasonal Naive 31,417 TL/kg. Naive dört görevde daha düşük hata verdi. Tarihsel yön başarısı ana doğrulamadan düşük kaldı. K-Means 35 hareketli ve 55 görece sakin seri içerir. Gaussian Mixture, DBSCAN ve hiyerarşik kümeleme de değerlendirildi. PCA görselleştirme için kullanıldı. [Model karşılaştırmaları](docs/MODEL_RESULTS.md)

Python 3.12, pandas, NumPy, scikit-learn, LightGBM, CatBoost, XGBoost, Optuna, Joblib, FastAPI, PyArrow ve SQLite kullanıldı. Frontend kodu, gerçek ekran görüntüleri ve çalıştırma adımları teslim doğrulamasını bekliyor.

Kurulumda [İngilizce README’deki backend komutlarını](README.md#architecture-and-setup) kullan. Tahmin için güvenilir [model ve anlık görüntü paketleri](models/README.md) gerekir. [Mimari](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Yeniden üretim](docs/REPRODUCIBILITY.md)

**Ekip.** Ebubekir Samet Gözübenli deney tasarımı, model geliştirme/değerlendirme, tahmin motoru, backend ve otomasyonda çalıştı. Burak ortak veri, özellikler ve kümelemeyi hazırladı. Resul yön etiketleme verisini ve web arayüzünü geliştirdi. [Samet’in GitHub profili](https://github.com/ESametGozubenli)

Kod lisansı kararı bekliyor. Veri kaynaklarının ve model paketlerinin koşulları ayrıca ele alınır.


## Akademik revizyon ve deney kapsamı

[Akademik revizyon dalı](https://github.com/ESametGozubenli/hal-price-forecasting/tree/academic-revision), 10 algoritmalı 180/180 genişleyen pencere CV kapsamının kaynak kodunu ve güvenli özet sonuçlarını içerir. Yeni finalist seçimi, ana doğrulama ve tarihsel değerlendirme bekliyor.

| Deney | Amaç |
|---|---|
| E0 / E-FX | Fiyat ve takvim girdileri / USD ve EUR ilavesi |
| E3 / E-COST | Koşullu motorin / TÜFE ve Tarım-GFE |
| E-ALL | Aylık minimum için birleşik girdi deneyi. Geliştirme kabul eşiğini geçmedi. |
| V1–V3 | İlk algoritma kıyası, aylık dönüşümler, residual ve aday sistem geliştirmesi |

E3 ve E-COST için ilk yayın ve revizyon geçmişi eksik. Sonuçlar kullanılan erişilebilirlik varsayımlarına bağlıdır. Akademik CV sonuçları, çalışan sürümün aşağıdaki kaynaklarda belgelenen retrospektif sonuçlarından ayrıdır.

## Performans ve kullanım notları

| Nihai fiyat görevi | MAE | RMSE | R² | Macro MAE |
|---|---:|---:|---:|---:|
| Günlük minimum | 13.30 | 48.69 | 0.951 | 16.36 |
| Günlük maksimum | 15.03 | 55.48 | 0.957 | 18.99 |
| Haftalık minimum | 16.80 | 57.47 | 0.891 | 19.61 |
| Haftalık maksimum | 19.64 | 66.61 | 0.907 | 23.05 |
| Aylık minimum | 36.70 | 136.43 | 0.239 | 50.15 |
| Aylık maksimum | 29.26 | 72.77 | 0.788 | 39.20 |

Hata birimi TL/kg. Yön tahmininde tarihsel Macro F1 / Accuracy kısa vade 0,4946 / 0,5185, hafta 0,4362 / 0,5313, ay 0,4591 / 0,5761. Sabit K-Means için Silhouette 0,335, Davies–Bouldin 1,144, Calinski–Harabasz 50,557. Kayan pencerede ARI 0,068. Baseline üstünlükleri ve kapsam farkları [sonuç sayfasında](docs/MODEL_RESULTS.md).

```mermaid
flowchart LR
    S[HAL ve kur kaynakları] --> C[Veri toplama] --> Q[Doğrulama]
    Q --> P[Ön işleme ve özellikler]
    P --> M[Fiyat, yön ve kümeleme]
    M --> I[Ortak tahmin motoru] --> SQ[SQLite] --> A[FastAPI] --> F[Harici frontend]
```

app/ API, automation/ veri güncelleme, common/ ortak altyapı, regression/, classification/ ve clustering/ deney kaynakları, configs/ tarifler ve reports/ özet kanıtlardır. Arayüz ayrı geliştirilir. Python 3.12 kurulum ve kullanım adımları [yeniden üretim rehberinde](docs/REPRODUCIBILITY.md). Eğitim giriş noktası `python -m common.training.cli --help`. Tam eğitim ve tahmin için [onaylı veri ve çalışma artefaktları](docs/DATASET.md) gerekir.

Aylık minimum hata, yatay sınıf başarısı, küme kararlılığı ve dış kaynağın gerçek yayın tarihi önemli sınırlılıklardır. Eski 2025–2026 veri dönemi retrospektiftir. Kalıcı scheduler kurulumu ve sonraki gerçek yayının otomatik etkinleştirilmesi operasyonel doğrulama bekler.
