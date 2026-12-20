# Türkçe Ulaşım Şikayetlerinde Olay Türü Sınıflandırma ve Konum Çıkarımı

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?logo=scikitlearn&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-BERTurk-FFD21E?logo=huggingface&logoColor=black)
![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)
![Gradio](https://img.shields.io/badge/Demo-Gradio-FF7C00)

Vatandaşın yazdığı bir ulaşım şikayetini okuyup **ne olduğunu** (olay türü) ve **nerede olduğunu** (konum) otomatik olarak çıkaran bir doğal dil işleme sistemi.

> *“Sabahtan beri Söğütlüçeşme'de metrobüs gelmiyor, 40 dakikadır duraktayız!”*
> → **Olay türü:** toplu taşıma · **Konum:** Söğütlüçeşme

İBB verilerine göre Beyaz Masa'ya gelen başvuruların yarısından fazlası ulaşımla ilgili. Bu metinleri otomatik ayırmak, şikayetleri ilgili birime daha hızlı yönlendirmeyi ve sorunlu noktaları haritada görmeyi sağlayabilir.

Projenin asıl sorusu şuydu: **Haber diliyle eğitilen bir model, gerçek vatandaş şikayetlerini ne kadar anlayabilir?**

<p align="center"><img src="assets/demo.png" width="85%" alt="Gradio demo arayüzü"></p>
<p align="center"><sub>Gradio demosu: BERTurk ve SVM olay türünü tahmin ediyor, NER modeli konumları metin üzerinde işaretliyor.</sub></p>

---

## Öne çıkanlar

- **Uçtan uca bir NLP projesi:** veri toplama → temizlik → etiketleme → modelleme → değerlendirme → hata analizi → demo.
- **Kendi veri setim:** Google Haberler RSS'ten 22 sorguyla toplanan, 7 sınıfa elle düzeltilerek etiketlenen **1371 haber başlığı**; test için elle toplanan **113 gerçek şikayet** ve içlerinde işaretlenen **248 konum**.
- **Klasik yöntemler ile transformer karşılaştırması:** TF-IDF + Lojistik Regresyon / SVM ve BERTurk ince ayarı.
- **Gerçekçi değerlendirme:** veri sızıntısını önleyen gruplu çapraz doğrulama, dengesiz veriye uygun Macro F1 ve modelin hiç görmediği gerçek şikayetlerde dış test.
- **Ana bulgu:** Haberlerde 0.96'ya ulaşan modellerin başarısı gerçek şikayetlerde **yaklaşık yarıya düştü**. Konum çıkarımı ise **0.89 F1** ile bu kaymadan çok daha az etkilendi.

## Sistem akışı

```mermaid
flowchart LR
    A["Google Haberler RSS<br/>22 sorgu"] --> B["Temizlik<br/>regex, gürültü filtresi"]
    B --> C["Etiketleme<br/>zayıf etiket → kural → elle düzeltme"]
    C --> D["Sınıflandırma<br/>TF-IDF + LR / SVM<br/>BERTurk"]
    E["113 gerçek şikayet<br/>elle toplandı"] --> F["Dış test"]
    D --> F
    E --> G["Konum çıkarımı<br/>hazır Türkçe NER"]
    F --> H["Gradio demosu"]
    G --> H
```

## Veri

| Veri | Kaynak | Boyut | Kullanım |
|---|---|---|---|
| Haber başlıkları | Google Haberler RSS | 1371 başlık, 7 sınıf | Eğitim ve doğrulama |
| Gerçek şikayetler | Şikayetvar, tarayıcıda elle | 113 şikayet, 248 konum | Yalnızca test |

**Sınıflar:** kaza (456) · toplu_tasima (287) · yol_calismasi (174) · trafik_yogunlugu (150) · surucu_davranisi (145) · altyapi (100) · diger (59)

**Veri toplama ve etik:** Şikayetvar'ın `robots.txt` dosyası otomatik erişime izin vermediği için eğitim verisi, programların okuması için yayınlanan Google Haberler RSS kaynağından, istekler arasında bekleyerek toplandı. Gerçek şikayetler tarayıcıda tek tek okunarak toplandı; plaka, isim, telefon ve PNR gibi kişisel bilgiler gizlendi. Bu test verisi site içeriği olduğu için depoda paylaşılmamıştır.

**Etiketleme üç adımda yapıldı:**
1. **Zayıf etiket:** her habere geldiği arama sorgusunun sınıfı verildi.
2. **Kurallar:** kelime köklerine göre düzeltme (ör. `devril` → kaza).
3. **Elle kontrol:** başlıklar tek tek okunarak ~200 etiket düzeltildi.

## Yöntem ve teknik kararlar

| Karar | Neden |
|---|---|
| **Gruplu çapraz doğrulama** (`StratifiedGroupKFold`, 5 kat) | Aynı olay farklı sitelerde neredeyse aynı başlıkla çıkıyor. Biri eğitime, diğeri teste düşerse skor yapay olarak yükselir. Benzer başlıklar gruplanıp hep aynı tarafa kondu. |
| **Macro F1** | Sınıflar dengesiz (kaza 456, diger 59). Accuracy büyük sınıfları iyi bilen bir modeli ödüllendirir; Macro F1 her sınıfı eşit sayar. Rastgele tahmin ≈ 0.14. |
| **Karakter n-gram TF-IDF** (`char_wb`, 2–5) | Türkçe eklemeli bir dil: kelime bazlı yöntem “kaza”, “kazası”, “kazada”yı üç ayrı kelime sayar; karakter parçaları ortak kökü yakalar. |
| **`class_weight="balanced"`** | Küçük sınıflardaki hatalar daha ağır cezalandırılır, model büyük sınıfa kaçamaz. |
| **Trafik yoğunluğu sınıfında örnekleme** | 345 haberin çoğu aynı kalıptaydı (“trafik yoğunluğu yüzde 85”); model kalıbı ezberliyordu. Rastgele 150 haber tutuldu. |
| **BERTurk ince ayarı** (`dbmdz/bert-base-turkish-cased`) | Kelimeleri saymak yerine bağlamı temsil eden önceden eğitilmiş bir Türkçe dil modeli. İlk denemede 4 epoch yetmedi, 10 epoch ile eğitildi. |
| **Hazır NER modelleri** | Konum için model eğitilmedi; farklı verilerle eğitilmiş üç Türkçe NER modeli gerçek şikayetlerde karşılaştırıldı. |

## Sonuçlar

<p align="center"><img src="assets/sonuclar.png" width="80%" alt="Haber ve gerçek şikayet Macro F1 karşılaştırması"></p>
<p align="center"><sub>Grafikte dört model için aynı haber doğrulama bölmesi kullanıldı; tablodaki haber sütunu 5 katlı çapraz doğrulama ortalamasıdır.</sub></p>

**Olay türü sınıflandırma (Macro F1)**

| Model | Haber (5 katlı gruplu CV) | Gerçek şikayet başlığı | Gerçek şikayet tam metni |
|---|---|---|---|
| Kelime TF-IDF + LR | 0.882 ± 0.023 | 0.461 | 0.317 |
| Karakter TF-IDF + LR | 0.896 ± 0.018 | 0.499 | 0.425 |
| **Karakter TF-IDF + SVM** | **0.904 ± 0.024** | **0.543** | **0.492** |
| BERTurk (10 epoch) | 0.959¹ | 0.52 – 0.54² | 0.34 – 0.57² |

¹ Haber doğrulama bölmesi. Epoch sayısı aynı bölmeye bakılarak seçildiği için bir miktar iyimserdir.
² Aynı ayarlarla yapılan farklı eğitimlerde elde edilen aralık. Klasik modeller her çalıştırmada aynı sonucu verir.

**Konum çıkarımı (113 gerçek şikayet, 248 konum)**

| NER modeli | Eğitildiği veri | Precision | Recall | F1 |
|---|---|---|---|---|
| **busecarik/berturk-sunlp-ner-turkish** | Tweet'ler (gayriresmi) | 0.86 | 0.92 | **0.89** |
| akdeniz27/bert-base-turkish-cased-ner | Haberler | 0.83 | 0.92 | 0.87 |
| savasy/bert-base-turkish-ner-cased | Vikipedi | 0.82 | 0.79 | 0.81 |

<p align="center"><img src="assets/karisiklik_matrisi.png" width="95%" alt="Haber ve gerçek şikayet karışıklık matrisleri"></p>

## Temel bulgular

1. **Alan kayması:** Haberlerde 0.88–0.96 alan sınıflandırıcıların başarısı gerçek şikayetlerde yaklaşık yarıya düştü. Haberde en iyi olan BERTurk, şikayet başlıklarında karakter SVM ile başa baş kaldı; üstelik sonucu eğitimden eğitime değişti.
2. **Konum çıkarımı dayanıklı:** Yer adları her metin türünde aynı yazılır ve büyük harfle başlar, bu yüzden NER bu kaymadan çok az etkilendi. Gayriresmi dille (tweet) eğitilen model en iyisi oldu: eğitim verisi şikayet diline ne kadar yakınsa sonuç o kadar iyi.
3. **Türkçeye uygun temsil:** Haberlerde kelime ve karakter TF-IDF arasındaki fark ~0.02 iken, dağınık yazılmış şikayet metinlerinde skor kelime TF-IDF ile 0.317, karakter TF-IDF + SVM ile 0.492 oldu.

**Hata analizinden örnekler**

| Hata kalıbı | Örnek | Açıklama |
|---|---|---|
| Kelimeye bakıyor, konuya değil | “Marmaray vagonlarında scooter…” → toplu_tasima | Haberlerde “Marmaray” hep arızayla geçtiği için “Marmaray” içeren 6 *diger* şikayetin 6'sı yanlış sınıflandı. |
| Kelime dağarcığı farkı | “Trafik sıkışıklığı” → diger | Haber “yoğunluk”, vatandaş “sıkışıklık” diyor. BERTurk anlamdan yola çıkarak doğru bildi. |
| Kavram kayması | Sürücü davranışı | Haberde kavga ve trafik terörü, şikayette “şoför durakta durmadı”. BERTurk bu sınıfta recall 0.18'de kaldı. |
| Bağlamı anlayamama | “Neredeyse kazaya yol açtı” → kaza | TF-IDF kelime çantasıdır; “neredeyse”nin anlamı değiştirdiğini göremez. |

## Depo yapısı

```
├── notebook/dogaldilisleme.ipynb   Tüm adımlar: veri toplama, temizlik, modeller, BERTurk, NER, demo
├── src/siniflandirma.py            Klasik modellerin gruplu çapraz doğrulama sonuçlarını üretir
├── data/haberler_etiketli.csv      Etiketli haber veri seti (1371 başlık)
├── assets/                         README görselleri
├── rapor/proje_raporu.pdf          Ayrıntılı proje raporu
└── requirements.txt
```

## Çalıştırma

**Klasik modellerin sonuçlarını yeniden üretmek (CPU, birkaç saniye):**

```bash
git clone https://github.com/pekiirem/turkce-ulasim-sikayetleri-nlp.git
cd turkce-ulasim-sikayetleri-nlp
pip install pandas scikit-learn==1.6.1
python src/siniflandirma.py
```

Beklenen çıktı:

```
1371 haber, 7 sınıf, 1293 olay grubu

Kelime TF-IDF + LR       Macro F1 = 0.882 ± 0.023
Karakter TF-IDF + LR     Macro F1 = 0.896 ± 0.018
Karakter TF-IDF + SVM    Macro F1 = 0.904 ± 0.024
```

**Notebook'un tamamı:** `notebook/dogaldilisleme.ipynb` dosyasını Google Colab'da açın. BERTurk bölümü için *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU* seçin. Dosya yolları Google Drive'a göre yazılmıştır; ayrıntılar notebook'un ilk hücresindedir.

## Sınırlılıklar ve geliştirme fikirleri

**Sınırlılıklar**
- Test seti küçük (113 şikayet; kaza sınıfında yalnızca 7 örnek), bu yüzden sonuçlar yön gösterici olarak yorumlanmalı.
- Etiketler tek kişi tarafından, yapay zeka destekli ön etiketleme sonrası kontrol edildi.
- BERTurk'ün gerçek şikayetlerdeki skoru eğitimden eğitime değişiyor.

**Geliştirme fikirleri**
- Eğitime az sayıda gerçek şikayet eklemek (alan uyarlaması).
- SVM ve BERTurk'ü birleştirmek (ensemble).
- Tek şikayette birden fazla konu olabildiği için çok etiketli sınıflandırma.
- Bulunan konumları coğrafi kodlayıp haritada göstermek.

## English summary

An end-to-end Turkish NLP project that classifies public-transport complaints into 7 event types and extracts locations with NER. I built the dataset myself (1,371 news headlines collected via Google News RSS and labeled in three passes, plus 113 manually collected real citizen complaints with 248 annotated locations), compared TF-IDF + Logistic Regression / SVM with a fine-tuned BERTurk model using leakage-free grouped cross-validation and Macro F1, and tested every model out-of-domain on real complaints. Models scoring 0.88–0.96 on news dropped to about 0.54 on real complaints (domain shift), while off-the-shelf NER stayed robust at 0.89 F1. Character n-grams proved more robust than word features for agglutinative Turkish. A Gradio demo shows both classifiers and highlighted locations.

## Kaynaklar

- Doha trafik olayı tespit sistemi, Qatar Foundation Annual Research Conference (QFARC), 2016.
- Xu vd. (2019), Twitter verisiyle trafik olayı tespiti, *ISPRS Annals*, IV-2/W5.
- Southern Illinois University Carbondale, yüksek lisans tezi: [opensiuc.lib.siu.edu/theses/2257](https://opensiuc.lib.siu.edu/theses/2257)
- İBB İstatistik Ofisi, Beyaz Masa başvuru istatistikleri (Ağustos 2020).
- Modeller: [dbmdz/bert-base-turkish-cased](https://huggingface.co/dbmdz/bert-base-turkish-cased), [busecarik/berturk-sunlp-ner-turkish](https://huggingface.co/busecarik/berturk-sunlp-ner-turkish), [akdeniz27/bert-base-turkish-cased-ner](https://huggingface.co/akdeniz27/bert-base-turkish-cased-ner), [savasy/bert-base-turkish-ner-cased](https://huggingface.co/savasy/bert-base-turkish-ner-cased)

---

**İrem Pek** · Yazılım Mühendisliği, Beykent Üniversitesi · *Doğal Dil İşlemeye Giriş* dersi dönem projesi
[github.com/pekiirem](https://github.com/pekiirem)

Kod MIT lisansı ile paylaşılmıştır. Haber başlıkları ilgili yayıncılara aittir ve yalnızca araştırma amacıyla kullanılmıştır.
