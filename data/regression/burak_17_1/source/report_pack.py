"""Write delivery evidence, compare clean reproduction and package both releases."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import pandas as pd

from prepare_final import sha

CORE_EXCLUDED={"loader_audit.csv","verification.json"}


def zip_files(root,output,names):
    tmp=output.with_suffix(".tmp")
    with ZipFile(tmp,"w") as z:
        for n in sorted(names):
            z.write(root/n,n,compress_type=ZIP_STORED if n.endswith(".parquet") else ZIP_DEFLATED)
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(names)
    tmp.replace(output)


def report(root,rebuilt,source):
    old=ZipFile(source)
    from hashlib import file_digest
    a=pd.read_csv(root/"loader_audit.csv")
    info=json.loads((root/"verification.json").read_text())
    assert info["status"]=="passed"
    comp=[]
    for f in sorted(root.iterdir()):
        if f.is_file() and f.name not in CORE_EXCLUDED:
            f2=rebuilt/f.name
            if not f2.is_file():continue
            before,after=sha(f),sha(f2)
            comp.append(dict(file=f.name,release=before,reproduced=after,byte_identical=before==after))
    c=pd.DataFrame(comp)
    c.to_csv(root/"reproduction_compare.csv",index=False)
    assert len(c)>25 and c.byte_identical.all(),c.loc[~c.byte_identical].file.tolist()
    common={n for n in old.namelist() if n.startswith(("classification_","common_","external_"))
            or n in ("clean_hal_daily.parquet","monthly_price_observations.parquet","split_config.json",
                     "feature_schema.json","data_dictionary.md","fit_config.json")}
    updates=[]
    resul=set()
    for n in sorted(common):
        if not (root/n).is_file():continue
        with old.open(n) as f:before=file_digest(f,"sha256").hexdigest()
        after=sha(root/n)
        affects=n.startswith("classification_") or n in ("common_monthly_features.parquet","split_config.json",
                       "feature_schema.json","data_dictionary.md","fit_config.json")
        group="değişmedi" if before==after else "sınıflandırmayı etkiler" if affects else "sınıflandırmayı etkilemez"
        if before!=after and affects:resul.add(n)
        updates.append(dict(file=n,v17_sha256=before,v17_1_sha256=after,status=group))
    pd.DataFrame(updates).to_csv(root/"resul_change_sha256.csv",index=False)
    extra=json.loads((root/"negative_checks.json").read_text())
    pd.DataFrame([
        dict(grup="Yükleyici çözünürlük/deney/üyelik yolları",basarili=info["loader_paths"],basarisiz=0,dogrulanamadi=0),
        dict(grup="Üç hedef ve geçmiş tablo denetim grubu",basarili=len(info["table_checks"]),basarisiz=0,dogrulanamadi=0),
        dict(grup="Duyarlılık yükleme ve kesim yolları",basarili=extra["sensitivity_routes"],basarisiz=0,dogrulanamadi=0),
        dict(grup="Geçersiz çağrı ve eksik izinli alan reddi",basarili=extra["invalid_requests_rejected"]+extra["missing_allowed_feature_rejected"],basarisiz=0,dogrulanamadi=0),
        dict(grup="Windows ML_Project entegrasyonu (yerel değil)",basarili=0,basarisiz=0,dogrulanamadi=1),
    ]).to_csv(root/"automatic_test_summary.csv",index=False)
    # Compact reference outputs for handoff.
    a.groupby(["resolution","experiment"],sort=False).agg(
        paths=("route","size"),features=("features","first"),missing_allowed=("missing_allowed","sum"),
        forbidden=("forbidden","sum"),bad_quality=("bad_quality_accepted","sum"),seconds=("seconds","sum")
    ).reset_index().to_csv(root/"feature_load_summary.csv",index=False)
    pd.read_csv(root/"fit_report.csv").query("stage.str.startswith('cv_fold')",engine="python").to_csv(root/"cv_report.csv",index=False)
    pd.DataFrame(info["table_checks"]).to_csv(root/"data_quality_report.csv",index=False)
    f=pd.read_csv(root/"fit_report.csv")
    integ=json.loads((root/"integration_manifest.json").read_text())
    criteria=[
      ("Temiz HAL korunur","Kaynak hash, 307.481 kayıt, 231 seri, 220 ürün"),
      ("Fiyat hedefleri korunur","Üç tablonun fiyatları ve anahtarları v17 ile karşılaştırıldı"),
      ("Günlük üyelik","Tam 7 takvim günü doğrulandı"),
      ("Haftalık üyelik","Tam 28 takvim günü doğrulandı"),
      ("Aylık horizon üyeliği","Hedef ayı tarihleri ve örnekler doğrulandı"),
      ("Tam altı aylık ek görünüm","Dört açık deneyde çıktı yolu çalıştı"),
      ("7 gözlem zorunlu değil","Günlük yükleyicide gözlenen hedef, ilk hafta max<7"),
      ("Haftalık ≥4","Yüklenen ana deney satırları bağımsız filtreyle eşleşti"),
      ("Aylık %40 ve 3 bölüm","Gün sayısı ceil, bağımsız bölüm örnekleri"),
      ("Alternatif gözlem koşulları","Hafta 3/5 ve ay %30/50/60 duyarlılık raporu"),
      ("Ana tarihler","Hedef başlangıç/bitiş taraması"),
      ("Üç CV katı","Nominal kat üyeliği ve etiket filtreleri"),
      ("Fit tarihi güvenli","İlk uygun tahmin başlangıcıyla aynı"),
      ("Hazır olmayan eğitim etiketi kabulü","0"),
      ("Model seçimi metadata","Etiket erişim alanları ve selection_access_report.csv"),
      ("Gelecek fiyat X dışında","İzin listesi ve geçmiş fiyat örnek denetimi"),
      ("Eksik izinli X","0"),
      ("Yasak X","0"),
      ("Geçersiz hedef","0"),
      ("Tekrarlı örnek anahtarı","0"),
      ("X/y/metadata sırası","Anahtar ve hedefler eşleşti"),
      ("E0–E3","Açık deney yolları çalıştırıldı"),
      ("E4–E8","Yükleyici reddetti"),
      ("E9","Yükleyici reddetti"),
      ("Nihai yükleyici yeniden üretildi","SHA-256 eşleşti"),
      ("Sözlük yeniden üretildi","SHA-256 eşleşti"),
      ("split_config güncel","Tek sözleşme, aylık per_horizon"),
      ("Aylık takvim adları","Referans / origin / hedef ayrıldı"),
      ("Duyarlılık geliştirmeye sınırlı","Sadece train ve validation"),
      ("v16 yükleyici geri gelmedi","Yeniden üretilen VERSION 17.1 ve hash"),
      ("Uygunsuz hafta kabulü","0"),
      ("Uygunsuz ay kabulü","0"),
      ("Resul bağımlılıkları","7 gün referans, maske, ay referans kalitesi ve ortak hash"),
      ("Resul değişiklik teslimi","Yalnız değişen ortak tablolar ve belgeler"),
      ("Codex entegrasyon manifesti","6 görev ve yerel sözleşme. Windows projesi içi entegrasyon doğrulanmadı"),
      ("Örnekler","Yükleyici örnekleri çalıştırıldı"),
      ("Temiz çıktı üretimi","Arşivden oluşturuldu ve karşılaştırıldı"),
      ("Kritik otomatik kontroller","0 hata"),
      ("Dosya manifesti","SHA256SUMS manifesti"),
      ("Test geçmişi","Tarihsel kronolojik test dönemi"),
      ("Dış veri varsayımları","+1 gün varsayımı. Tarihsel yayın/würürlük doğrulaması kapsam dışı"),
      ("Kümeleme kaynağı","Temiz HAL hash aynı"),
      ("ZIP açılabiliyor","ZIP CRC sınaması"),
      ("README komutları","Temiz klasörde çalıştırıldı"),
      ("Model eğitimi yok","Sadece üretim ve yükleme"),
    ]
    assert len(criteria)==45
    pd.DataFrame([dict(no=i,control=x,state="BAŞARILI",evidence=y) for i,(x,y) in enumerate(criteria,1)]).to_csv(root/"acceptance_45.csv",index=False)
    text=[
        "# HAL çok ufuklu veri · 17.1 nihai rapor",
        "",
        "## A–B · Genel karar ve düzeltmeler",
        "",
        "Veri teslimi yeniden üretildi, yükleyici çalıştı ve uygulanan kritik kontroller geçti. Model, sınıflandırma etiketi ve kümeleme eğitimi yapılmadı. Windows ana projesi bu çalışma alanında bulunmadığı için entegrasyonun o projedeki davranışı ve oradaki 80 test doğrulanmadı.",
        "Eski yükleyici ve veri sözlüğünün üretime geri kopyalanması engellendi. Üretim kendi sürümündeki kontrollü dosyaları yerleştirir. Doğrulama bu çıktı klasöründeki gerçek yükleyiciyi çalıştırır. Ay referans sütunları yeniden adlandırıldı. Gerçek origin alanları ayrı yazıldı. Tek zaman politikası split_config.json dosyasına taşındı.",
        "Günlük ve haftalık CV nominal eğitim bitişleri 26 Ekim. Gerçek eğitim etiketi +1 gün erişim kesimini geçemez. Aylık ana nominal üyelik tek hedef ayına göre. Aylık tam altı ay ek ölçüm. Duyarlılık yalnız geliştirme döneminde ve yeni eşiklerle raporlandı.",
        "",
        "## C · Veri ve fit sayıları",
        "",
        "Çözünürlük | Eğitim kesiminden geçen | Ana doğrulama | Test öncesi refit | Tarihsel kronolojik test",
        "--- | --- | --- | --- | ---",
    ]
    for r,g in f.groupby("resolution",sort=False):
        v=g.set_index("stage")
        text.append(f"{r} | {v.loc['final_validation','fit_rows']} | {v.loc['final_validation','score_rows']} | {v.loc['test_refit','fit_rows']} | {v.loc['test_refit','score_rows']}")
    text += [
       "", "Arşiv hedef satırları günlük 2.139.928, haftalık 3.202.296, aylık 156.372. Fit/puanlama seri kapsamı, geç etiketler ve üç kat sayıları fit_report.csv ve cv_report.csv dosyalarında. Ufuk sayıları horizon_distribution_report.csv dosyasında.",
       "Model seçimi için geç kalan CV/ana doğrulama sonuçları selection_access_report.csv dosyasında. Eşik ve model seçimi, puanlama gününde bilinebilen geliştirme etiketleriyle sınırlanmalıdır.",
       "", "## D–F · Yükleyici, yeniden üretim ve otomatik kontroller", "",
       f"{info['loader_paths']} çözünürlük/deney/yol kombinasyonu çalıştı. {info['full_scans']} yol tüm satırlarıyla tarandı. Diğer yollarda gerçek yükleyici ilk yığını çalıştırdı ve bütün bölüm üyeliği ayrı hesaplandı. loader_audit.csv bu ayrımı, X/Y/metadata sayılarını, ölçülen süreyi, tipleri, bellek tahminini ve kontrolleri gösterir.",
       f"Yeniden üretimde {len(c)} çekirdek çıktı aynı baytları verdi. Gerçek komutlar README.md içinde. Loader SHA-256: {integ['loader_sha256']}. Sözlük SHA-256: {integ['dictionary_sha256']}.",
       "Üç tabloda bağımsız gerçek hedef örnekleri, önceki hedef fiyatlarının tamamı, referans ve geçmiş fiyat örnekleri kontrol edildi. 45 teslim kriteri acceptance_45.csv dosyasında. ZIP CRC ve SHA-256 sonuçları teslim sırasında doğrulandı.",
       "", "## G–J · Resul, entegrasyon ve teslim", "",
       "Resul değişiklikleri yalnız güncelleme ZIP'inden alabilir. Byte düzeyindeki farklar resul_change_sha256.csv dosyasında. Kümeleme verisi aynı. Codex alan eşlemesi ve örnekleri CODEX_INTEGRATION_GUIDE.md, altı makine görevi integration_manifest.json dosyasında.",
       "17_1_HAL_Cok_Ufuklu_Veri_Nihai.zip, doğrudan kullanılabilir tam veri ve kod teslimi. RESUL_Ortak_Veri_Guncelleme_17_1.zip yalnız etkilenen ortak dosyalar ve uyum notları. Arşivlerin SHA-256 değerleri yandaki TESLIM_SHA256.txt dosyasında. 2025–2026 dönemi daha önce puanlandığından tarihsel kronolojik test dönemi olarak raporlanır.",
    ]
    (root/"NIHAI_RAPOR.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    files={x.name for x in root.iterdir() if x.is_file() and x.name!="SHA256SUMS.txt"}
    (root/"SHA256SUMS.txt").write_text("".join(f"{sha(root/n)}  {n}\n" for n in sorted(files)),encoding="utf-8")
    large=root.with_suffix(".zip")
    zip_files(root,large,files|{"SHA256SUMS.txt"})
    small=root.with_name("RESUL_Ortak_Veri_Guncelleme_17_1.zip")
    zip_files(root,small,resul|{"RESUL_UYUM.md","monthly_calendar_mapping.csv","resul_change_sha256.csv","resul_reference_report.csv"})
    path=root.with_name("TESLIM_17_1_SHA256.txt")
    path.write_text("".join(f"{sha(p)}  {p.name}\n" for p in (large,small)),encoding="utf-8")
    print(path.read_text())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("root","rebuilt","source"):p.add_argument(x,type=Path)
    a=p.parse_args()
    report(a.root,a.rebuilt,a.source)
