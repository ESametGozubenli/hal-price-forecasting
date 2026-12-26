# Ortak model eğitim altyapısı kullanım kılavuzu

Üç tahmin çözünürlüğü aynı veri doğrulayıcı, kronolojik fold, model kayıt ve değerlendirme altyapısını kullanır. Proje kapsamı `configs/project_scope.json`, gerçek eğitim anahtarları `configs/training_config.json`, çözünürlük kuralları `configs/*_config.json` ve algoritma adları `configs/model_configs.json` içindedir.

## Modüller

| Modül | İşlev |
| --- | --- |
| common/data/dataset.py | DatasetSchema, seçmeli CSV/Parquet okuma, metin kimlikleri, şema, izin listesi, hedef takvimi ve dış verinin erişimi |
| common/splitting/temporal.py | Hedef tarihleri, tam pencere veya horizon üyeliği, genişleyen fold ve fit kesimi |
| common/preprocessing/pipeline_factory.py | Eğitimden öğrenilen medyan/gösterge/ölçekleme, One-Hot Encoder, CatBoost native kategoriler |
| common/training/model_registry.py | Altı regresyon ve altı sınıflandırma algoritması, CPU ve tohum ayarları |
| common/training/training_runner.py | Fold sırasıyla doğrulama, fit, tahmin, puanlama, kayıt ve yeniden yükleme |
| common/training/artifacts.py | Benzersiz çalışma dizini, Joblib Pipeline, JSON, uygun algoritmalarda native model biçimi |
| common/evaluation/metrics.py | Regresyon ve sınıflandırma ölçüleri, horizon/ürün/kategori, fold özeti, maske uyumlu günlükten haftalık kıyas, ham çıktı kontrolleri |
| common/evaluation/baselines.py | Erişilebilir geçmiş fiyat referansları ve eğitimden öğrenilen çoğunluk sınıfı |
| common/utils/resources.py | Kaynak, süreç RSS/CPU anlık ölçümleri ve sürüm kaydı |

## Çalıştırma

Proje kökünde:

~~~powershell
.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests/common_training
.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests/test_final_clustering.py
~~~

`run_training(config, frame=synthetic_dataframe)` arayüzüne ait çalıştırılabilir örnekler test dosyasında. Test modu 1–500 satırlık bellek içi kontrollü örnekler alır. Fit edilen örnek Pipeline geçici dizine kaydedilir, yeniden yüklenerek tahmini karşılaştırılır ve geçici dizin kapanırken temizlenir. Test modu dosya yolu ve model çıktı dizini kabul etmez.

## Eğitimden önce

Veri şemasına kimlik, hedef ve erişim tarihlerini, zorunlu değerlendirme alanlarını, sayısal ve kategorik izin listelerini gir. Hedef pencerelerinin gerçek tarihlerini kontrol et. Sütun adları veri sözlüğüne göre eşlenir. Takvim özellikleri açıkça tanımlanıp hedef günle karşılaştırılır. Gözlem maskesini metadata olarak kaydet. Dış değişkenler için uyumlu kaynak sürümü ve her sütunun as-of alanı gerekir.

Kronolojik fold ilk fiilî değerlendirme başlangıcından ileri olmayan bir fit kesimi kullanır. Ön işlemciler her defasında yeni Pipeline içine kurulur. Fit kesiminden sonra erişilebilir olacak etiketler eğitimden çıkarılır. Eksik hedefler doldurulmaz. Boş veya tamamı eksik özellikler raporlanan bir hata oluşturur.

Her foldda ölçüler ve tahminler CSV, parametreler ve kaynak kullanımı JSON olarak kaydedilir. Eğitim sınıfları ve sabit [0, 1, 2] olasılık sırası açıklanır. Bulunmayan sınıflara sıfır olasılık verilir. Ölçümde üç sınıf sabit tutulur ve tanımsız sınıf oranlarında sıfır bölme sonucu 0 kullanılır. Boş gruplarda özet skorlar tanımsızdır. R² sabit hedefte tanımsızdır. Fold standart sapması ddof=0 ile hesaplanır. Baseline karşılaştırmalarında iki tahmini de bulunan aynı hedefler kullanılır.

Gerçek eğitim, disk üzerindeki varsayılan kilitle kapalıdır. Teslim, veri hash’i, strateji, çözünürlük tarihleri, hedef pencere politikası, özellik şeması ve deney grubu onaylandıktan sonra kullanıcı açıkça eğitimi başlatmalıdır. Kronolojik test için nihai seçimin ayrıca sabitlenmesi gerekir. Onay adımları [entegrasyon kontrol listesinde](../reports/stage_06_training_infrastructure/DATA_INTEGRATION_CHECKLIST.md) yer alır.

## 3 Aralık 2026 güncel kullanım

`common/data/audit_delivery.py` veri dosyasını ve teslim manifestini salt okunur denetler. Manifestte `schema` DatasetSchema alanları, `dataset_sha256` teslim dosyası özeti ve `data_contract` teslim sözleşmesi yer alır. Sözleşme `hal_source_sha256`, `common_source_sha256`, `counterpart_source_sha256`, aylık görevlerde `monthly_origin_policy` içerir. Şema `observation_columns` ve `membership_columns` eşlemelerini içerir. Nominal üyelik için beklenen normalize değerler `train`, `evaluation` ve `excluded`. Gerçek sütunlar nihai teslim üzerinden eşlenir.

~~~powershell
.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q tests/common_training tests/test_final_clustering.py
.venv\Scripts\python.exe -m common.training.execution_plan
.venv\Scripts\python.exe -m common.training.execution_plan --include-conditional
.venv\Scripts\python.exe -m common.data.audit_delivery --help
.venv\Scripts\python.exe -m common.data.audit_delivery '<teslim-dosyasi.csv-veya-parquet>' '<teslim-manifesti.json>'
~~~

Son komuttaki yer tutucular gerçek teslim ve manifest yollarıyla değiştirilecektir. Denetim fold, ana doğrulama, test öncesi kesim ve elenen hedef sayılarını üretir. Eğitim açıldığında `run_training` değerlendirme modeli üretir. Ayrı `refit_application` yalnızca açık manuel istek, nihai model seçimi ve onaylı veri sözleşmesiyle çalışır. Uygulama çıktısı ayrı dizine yazılır ve bağımsız test metriği taşımaz.
