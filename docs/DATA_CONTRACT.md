# Veri sözleşmesi

Aşağıdaki alanlar ve kurallar planlanan teslim sözleşmesini tanımlar. Fiziksel sütun adları ve türleri teslimde veri sözlüğüyle doğrulanacaktır. Ham kaynak, teslim ZIP dosyası ve içerik özetleri teslim doğrulamasında kaydedilir. Temiz HAL verisi ortak fiyat özellikleri ve kümeleme EDA için temel girdidir. Regresyon ve sınıflandırma tablolarını sırasıyla Burak ve Resul hazırlar. Kronolojik dönem ve üç CV sınırı PROJECT_STRATEGY.md belgesinde yer alır.

## Ortak veri seti

- Tarih aralıkları.
- Gerçek HAL kayıt sayısı.
- Ürün serisi sayısı.
- Veri tipleri.
- Tekrarlanan kayıtlar.
- Minimum ve maksimum fiyat tutarlılığı.
- Eksik değer oranları.
- Lag ve rolling hesaplamaları.
- Ortak dosya SHA-256 değerleri.
- Ürün serisi anahtarlarının uyumu.

## Regresyon veri seti

- `series_id + forecast_origin + horizon` anahtarının tekilliği.
- Horizon değerlerinin 1–7 arasında olması.
- Minimum ve maksimum hedef fiyatların doğruluğu.
- Dış değişkenli ve dış değişkensiz tablo uyumu.
- Haftalık hedeflerin doğruluğu.
- Gerçek gözlem günü maskeleri.
- Ana veri ayrımları.
- CV ayrımları.
- Hedef erişilebilirliği.
- Veri sızıntısı.

## Sınıflandırma veri seti

- `series_id + forecast_origin` anahtarının tekilliği.
- Geçmiş haftanın `t−7…t−1` olarak hesaplanması.
- Gelecek haftanın `t+1…t+7` olarak hesaplanması.
- %2, %3 ve %5 etiketlerinin doğruluğu.
- Tam eşik değerlerinin yatay sınıfına ait olması.
- 3/4/5 gözlem uygunluk bayrakları.
- Ana veri ayrımları.
- CV ayrımları.
- Hedef erişilebilirliği.
- Dış değişken izinleri.
- Veri sızıntısı.

## Zaman erişilebilirliği kuralı

Tahmin başlangıcı İstanbul saatiyle 00.00 olarak kabul edilmektedir.

HAL, döviz ve motorin için gerçek tarihsel yayın saatlerinin tamamı doğrulanmamıştır. Mevcut +1 günlük erişilebilirlik varsayımı korunmalı ve belgelenmelidir.

Tahmin anında t gününün HAL fiyatı henüz bilinmiyor kabul edilmektedir.

Günlük regresyon hedefi:

`target_date = forecast_origin + horizon`

Günlük hedef erişim tarihi:

`target_available_date = target_date + 1 gün`

Haftalık hedef erişim tarihi:

`weekly_target_available_date = forecast_origin + 8 gün`

Model eğitimi sırasında yalnızca modelin fit edildiği anda erişilebilir hedefler kullanılmalıdır.

Ana doğrulama, bağımsız test ve her CV fold'u için bu kontrol gerçekleştirilmelidir.

Tam yedi günlük hedef penceresinin bölüm sınırını aşmaması kuralı da korunmalıdır.

Bu bilgiler model girdisi olarak kullanılmamalıdır.

Veri setinde kritik hata tespit edilirse ilgili modelleme aşamasını durdur ve düzeltme raporu oluştur.

## 2 Aralık 2026 çok vadeli teslim sözleşmesi

Temiz kaynak `data/common/hal_fiyatlari_clean.csv` SHA-256 `2183a68d76773e2fc632b04980271facc196f85485eda88bde4570192121f4fe`. Kümeleme metadata kaydıyla eşleşti. Veri 04.01.2016–26.10.2026 arasında 307.481 kg fiyat kaydı, 231 seri ve 220 ürün kimliği içerir.

Her teslim, gerçek sütun adlarıyla seri kimliği, başlangıç, hedef başlangıcı/bitişi, etiket erişim günü ve hedef alanını eşlemeli. Horizon kullanan görevlerde anahtar seri + başlangıç + horizon. Tek yönlü günlük sınıflandırmada seri + başlangıç. Model girdileri sayısal/kategorik izin listesinden gelir. Etiketler, gerçek gelecek gözlemleri, hedef yeterlilik alanları, gözlem maskeleri ve bölüm üyeliği değerlendirme metadata alanlarıdır. Hedef takvimi önceden bilinen özellikler ayrı ve doğrulanabilir biçimde tanımlanabilir.

- Günlük fiyat hedefi ilgili t+h gününe aittir. Yedi günlük sınıflandırma t+1…t+7; geçmiş referans t−7…t−1.
- Haftalık horizon 1–4, referanstan sonraki birbirini izleyen yedi günlük bloklardır. Aylık horizon 1–6 gerçek takvime göre sonraki tam aylardır.
- Etiket erişimi dönem bitişi +1 takvim günü kabul edilir. Bu, İstanbul 00.00 varsayımıdır. Gerçek tarihsel yayın saatleri henüz doğrulanmamıştır.
- Önerilen aylık eğitim sonu 30.09.2024, doğrulama Ekim 2024–Eylül 2025, test Ekim 2025–Eylül 2026. Ocak 2016 ve Ekim 2026 eksik kaynak ayları olarak inceleme bekler. Aylık tarihler ve fold'lar onaylanmadı.

[Bekleyen teslimler](PENDING_DATA_DELIVERIES.md) · [Altyapı kılavuzu](TRAINING_INFRASTRUCTURE_GUIDE.md)


## 3 Aralık 2026 onaylı takvim ve teslim kontrolleri

Önceki aylık takvim önerisi onaylı hale geldi. Ana eğitim Şubat 2016–Eylül 2024, doğrulama Ekim 2024–Eylül 2025, tarihsel kronolojik test Ekim 2025–Eylül 2026. İlk ve son kısmi kaynak ayları hedef kapsamı dışındadır. Aylık ana üyelik horizon bazlı, tam altı ay ek kapsamdır. Günlük ve haftalık tam hedef pencereleri sırasıyla 7 ve 28 takvim günüdür.

Teslim, gözlem sütunlarını ve her fold, ana doğrulama ve test için nominal üyelik sütunlarını eşlemelidir. Altyapı bu üyelikleri tarihlerden tekrar hesaplar. Etiket erişimi ve uygunluk daha sonra uygulanır. Aylık bölüm sayıları 1–7, 8–14, 15–21, 22–28 ve varsa 29–31 tarih aralıklarından gelir. Gelecek gözlem sayısı, uygunluk maskesi ve üyelik alanları yalnızca denetim/değerlendirme metadatasıdır. Yetersiz referans ya da hedefte etkin sınıflandırma etiketi boştur.

Temiz HAL hash’i ve ortak Burak/Resul türev kaynak hash’i ayrı kayıtlar olarak doğrulanır. Aylık başlangıç ile H1 eşlemesi teslim sözleşmesinden alınır. Ayın ilk gününde mevcut ayın H1 sayıldığı sözleşmede 01.05.2024 başlangıcının H6 hedefi Ekim 2024 olur. Bu senaryo doğrulamada test edildi.
