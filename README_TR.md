[**English**](README.md)

# HAL Fiyat Tahmini ve İşletme Karar Destek Sistemi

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
