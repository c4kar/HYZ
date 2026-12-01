# ADR-0001: AeroGraph-3D Bütünleşik Algı ve Görsel Konumlandırma Mimarisi

* **Durum:** Kabul Edildi (Accepted)
* **Tarih:** 2026-11-24
* **İlgili Belgeler:** `CONTEXT.md`, `CONTEXT_HANDOFF.md`, `docs/markdown_dokumanlar/2026_Teknik_Sartname.md`, `docs/markdown_dokumanlar/2026_Genel_Sartname.md`, `docs/markdown_dokumanlar/Soru_Cevap_Gruplanmis_TR.md`

---

## 1. Bağlam ve Problem Tanımı

TEKNOFEST & TÜBİTAK Havacılıkta Yapay Zeka (HYZ) yarışması, İHA / Uçan Araba alt-görüş kamerasından (70°–90° eğim açısı, RGB veya 3-kanallı Termal) alınan 2250 sıralı kare üzerinde eşzamanlı üç görev talep etmektedir:
1. **Görev 1 (%25 Puan — mAP@0.50):** `Tasit` (ve `Hareketli`/`Sabit` durumu), `Insan`, `UAP` ve `UAI` (ve `Inilebilir`/`Inilemez` durumu) tespiti.
2. **Görev 2 (%40 Puan — RMSE):** GPS sağlığı (`health_status == '0'`) kesildiğinde ilk kareye göre mutlak $(X, Y, Z)$ yer değiştirmesinin metre cinsinden kestirimi.
3. **Görev 3 (%25 Puan — mAP@0.25/0.50 + Yenilikçi Yazılım Ödülü):** Oturum başında verilen ve daha önce hiç görülmemiş referans nesnelerin (farklı açı, irtifa veya RGB↔Termal çapraz modalite) ilgili kare aralığında bulunması.

Geçmiş 34 finalist raporu incelendiğinde takımların yalnızca tekil YOLO + standart SAHI + basit Hough Circle/DeepSORT kullandığı, üç görevi birbirinden bağımsız çalıştırdığı ve aşağıdaki kritik sorunlarda puan kaybettiği tespit edilmiştir:
* Kamera hareket ettiği için durağan araçların "Hareketli" sanılması (Görev 1 AP kaybı),
* Hareketli araçlar optik akışı bozduğu ve monoküler kamerada irtifa/ölçek belirsizliği (scale ambiguity) yaşandığı için Görev 2'de yüksek RMSE hatası (Sim3 uygulanmadan doğrudan RMSE hesaplanmaktadır),
* UAP/UAİ alanlarında eğitim setinde olmayan yabancı cisimlerin (mont, çanta vb.) kaçırılması,
* Çapraz modalitede (Termal referans ↔ RGB sahne veya Uydu referansı ↔ İHA sahnesi) klasik şablon eşlemenin çökmesi.

---

## 2. Şartname Uyumluluk Matrisi (Compliance Audit)

Mimari kararların Genel Şartname, Teknik Şartname ve Resmi Soru-Cevap kurallarıyla tam uyumu aşağıdaki tabloda doğrulanmıştır:

| Kural / Kısıt | Şartname Kaynağı | AeroGraph-3D Uyumluluk Tasarımı |
| :--- | :--- | :--- |
| **İnternet Yasağı** | Genel Şartname 4.1, Teknik Şartname 3 & 8 | Tüm ağırlıklar (`YOLO26`, `RF-DETR`, `DINOv3`, `LightGlue`, `Depth`) önceden indirilip yerel diskte TensorRT/ONNX olarak paketlenir. Çalışma anında dış ağ çağrısı sıfırdır (`offline-first`). |
| **Arayüz ve Rate-Limit** | `TAKIM_BAGLANTI_ARAYUZU` (`main.py`, `constants.py`) | `main.py` ve `constants.py` değiştirilmez. `MIN_FRAME_INTERVAL = 0.25s` (300 istek/dk altı) korunur. Tüm sistem `src/object_detection_model.py` içine modüler olarak bağlanır. |
| **Nedensellik (Causal Processing)** | Teknik Şartname 8, Soru-Cevap | Sunucu mevcut kareye yanıt almadan yeni kare vermez. Tüm zamansal filtreler (EKF, hareketlilik, TTA) yalnızca $[t-k, \dots, t]$ geçmiş penceresiyle çalışır; ilk 10 kare ısınma (warm-up) olarak değerlendirilir. |
| **Sim3 Yok / Mutlak Ölçek** | Soru-Cevap (Görev 2) | İlk 450 sağlıklı karede (`health_status == '1'`) kamera koordinatlarından dünya $(X, Y, Z)$ koordinatlarına dönüşüm matrisi ($SE(3)$ + ölçek faktörü $s$) kalibre edilir; GPS geri geldiği pencerelerde birikmiş sapma (drift) sıfırlanır. |
| **Motorsuz Araç & Scooter Kuralı** | Teknik Şartname 2.1.1, Soru-Cevap (Görev 1) | Bağlamsal filtre: Çekicisi olmayan tekil dorse/römorklar elenir; sürücülü scooter `Insan`, sürücüsüz scooter `Tasit` olarak sınıflandırılır; tren lokomotif ve vagonları ayrı kutulara bölünür. |
| **Bozuk / Kayıp Kare Yönetimi** | Teknik Şartname 2.1, Soru-Cevap | Ön-işleme katmanında `Frame Guard` modülü ölü piksel/bulanıklık onarımı yapar; tamamen siyah/donmuş/kayıp kare tespit edildiğinde Görev 1/3 için boş liste, Görev 2 için EKF sabit hız kestirimi gönderilir. |
| **Özgünlük ve İntihal Yasağı** | Genel Şartname 8.1 | Geçmiş 34 raporda hiç yer almayan 5 özgün mimari bileşen ve ablasyon deneyleri ÖTR/FTR raporlarında kaynakçalı olarak sunulur. |

---

## 3. Mimari Karar: AeroGraph-3D Bileşenleri

Sistem, **Python orkestrasyonu + Rust (`PyO3`) yüksek hızlı veri/geometri çekirdeği + TensorRT/ONNX GPU çıkarım motoru** üzerinde çalışan 5 entegre modülden oluşur:

```mermaid
flowchart TD
    A["Sunucu Karesi (RGB veya 3-Kanal Termal)"] --> B["Modül 0: Frame Guard & Korumalı TTA (Rust/PyO3 + EMA Norm)"]
    B --> C["Modül 1: Hibrit Nesne & Derinlik Algısı (YOLO26 + RF-DETR + Monoküler Derinlik)"]
    B --> D["Modül 2: Topolojik Sahne Grafı & Görsel Odometri (LightGlue + EKF + Sim3 Kalibratörü)"]
    
    C -- "1. Dinamik Taşıt/İnsan Maskesi\n2. Sabit Nesne Düğümleri & 3B Ölçek" --> D
    D -- "Kamera Ego-Motion Matrisi (Homografi)" --> C
    
    C --> E["Görev 1 Çıktısı:\n- Taşıt (Ego-Motion Arındırılmış Hareket Durumu)\n- İnsan\n- UAP/UAİ (Derinlik + DINOv3 Anomali İniş Kontrolü)"]
    D --> F["Görev 2 Çıktısı:\nMutlak (X, Y, Z) Pozisyon Kestirimi"]
    
    B --> G["Modül 3: Çapraz Modalite Referans Eşleyici (DINOv3 + Yapısal/Kenar Doğrulama)"]
    C -- "Aday Bölgeler (Region Proposals)" --> G
    G --> H["Görev 3 Çıktısı:\nTekil Referans Bounding Box (Yüksek Güven Eşikli)"]
```

### 3.1. Modül 0: Frame Guard, Korumalı TTA ve Rust (`PyO3`) Hızlandırma Katmanı
* **Frame Guard (Rust):** Görüntü entropisi, Laplacian varyansı ve ardışık kare farkı ($\Delta I$) ile tamamen bozuk/kayıp kareleri $<1$ ms içinde yakalar. Ölü pikselleri hızlı medyan filtre ile temizler; görüntü 3 kanallı grayscale ise ($R=G=B$) oturumun **Termal** olduğunu otomatik algılayıp Termal model ağırlıklarını devreye sokar.
* **Korumalı Continual TTA (Test-Time Adaptation):** Sis, gece veya ani ışık değişimlerinde modelin çökmesini (model collapse) önlemek için ağırlıkların tamamı yerine yalnızca normalizasyon katmanlarının (`BatchNorm`/`LayerNorm`) istatistikleri üstel hareketli ortalama (EMA) ve stokastik başlangıç geri yüklemesi (stochastic restoration) ile güncellenir.
* **Rust + PyO3 (`aerograph_core`):** Adaptive SAHI dilimleme, kutu birleştirme (WBF / NMS-free filtreleme), kamera kalibrasyon projeksiyonları ve EKF matris çarpımları Python GIL'e takılmadan Rust üzerinde koşar.

### 3.2. Modül 1: Görev 1 — Çok Ölçekli Nesne Tespiti, 3B Fiziksel Boyut Doğrulaması ve UAP/UAİ Anomali Kontrolü
* **Çift Omurgalı Tespit (Ensemble):** Hızlı ve küçük nesne odaklı **YOLO26** (STAL etiket atamalı) ile bağlam odaklı **RF-DETR / DEIMv2** çıktıları Adaptive SAHI dilimleri üzerinde birleştirilir.
* **Veri Mühendisliği Boru Hattı:** Eğitim aşamasında **SAM 3** ile çıkarılan gerçek maskeler derinlik/perspektif uyumlu olarak (`Copy-Paste`) çoğaltılır; etiketsiz uçuş videolarında SAHI ile toplanan $0.40 - 0.85$ güven aralığındaki yanlış alarmlar (klima ünitesi, rögar kapağı, gölge) **%75 pozitif / %25 Hard Negative** oranıyla eğitime geri beslenir.
* **Monoküler Derinlik ile 3B Fiziksel Boyut Filtresi:** Kamera kalibrasyon matrisi ($K$) ve monoküler derinlik tahmini kullanılarak 2B kutuların gerçek dünyadaki metre cinsinden genişlik ve yükseklik değerleri kestirilir. Yer yüzeyindeki düz gölgeler ve asfalt lekeleri sıfır yükseklik nedeniyle elenir.
* **Ego-Motion Arındırılmış Taşıt Hareketliliği (`Hareketli: "1"` / `Sabit: "0"`):** Modül 2'den gelen kamera homografi matrisi $H_{t-1 \to t}$ ile önceki karedeki taşıt merkezleri mevcut kareye izdüşürülür. Bir taşıtın gerçek yer değiştirme vektörü $\|\mathbf{p}_t - H_{t-1 \to t}\mathbf{p}_{t-1}\|$, irtifa-ölçekli eşik değerini son $k$ karelik pencerede aşıyorsa `"1"` (`Hareketli`), aşmıyorsa `"0"` (`Sabit`) atanır.
* **UAP / UAİ İniş Uygunluğu (`Inilebilir: "1"` / `Inilemez: "0"`):**
  1. *Kadraj Kuralı:* UAP/UAİ kutusu görüntü kenarına temas ediyorsa veya elips/daire bütünlüğü bozuksa doğrudan `"0"` (`Inilemez`) verilir.
  2. *Bilinen Nesne Kesişimi:* Daire alanı veya güvenlik çemberi içinde herhangi bir `Tasit` veya `Insan` kutusu varsa `"0"` verilir.
  3. *Tanımsız Yabancı Cisim (Mont, Çanta, Kutu) Anomali Tespiti:* Daire içi bölge **DINOv3 / Derinlik varyansı ve renk/doku homojenlik testinden** geçirilir; branda şablonundan sapan herhangi bir yabancı kütle varsa `"0"`, tamamen temizse `"1"` (`Inilebilir`) verilir.

### 3.3. Modül 2: Görev 2 (%40 Puan) — Dinamik Maskeli Topolojik Graf ve Sim3-Kalibreli Görsel Odometri
* **Dinamik Nesne Maskeleme:** Görev 1'de tespit edilen tüm `Tasit` ve `Insan` kutuları genişletilerek (dilation) özellik çıkarım maskesinden çıkarılır. Böylece trafikte hareket eden araçların kamerayı yanıltması önlenir.
* **Topolojik Sahne Grafı + Derin Özellik Eşleme:** Maskelenmiş sabit zeminde **SuperPoint + LightGlue** anahtar noktaları ile Görev 1'deki sabit nesne merkezlerinden (park halindeki araçlar, UAP/UAİ) bir topolojik graf kurulur.
* **İlk 450 Karede Otomatik Sim3 & Ölçek Kalibrasyonu:** `health_status == '1'` olduğu ilk 450 karede sunucudan gelen $(X_{gt}, Y_{gt}, Z_{gt})$ verisiyle monoküler görsel odometri yörüngesi arasında Umeyama / Doğrusal Olmayan En Küçük Kareler yöntemiyle kamera-dünya dönüşümü ($R_{cam}^{world}, \mathbf{t}_{cam}^{world}$) ve irtifa-bağımlı ölçek fonksiyonu $s(z)$ öğrenilir.
* **GPS Kesintisi (`health_status == '0'`) ve Yeniden Yakalama (Re-anchoring):** Sağlık `'0'` olduğunda EKF (Extended Kalman Filter) + Topolojik Graf + (güneşli RGB sahnelerde) Gölge Yönelimi Yaw Kısıtı devreye girerek kaymasız $(X, Y, Z)$ üretir. Oturum ortasında sağlık tekrar `'1'` olursa sunucunun GT değeri gönderilirken EKF durumu anında gerçek konuma sıfırlanır (drift reset).

### 3.4. Modül 3: Görev 3 (%25 Puan) — DINOv3 Çapraz Modalite (Zero-Shot) Referans Eşleyici
* **Ön-Önbellekleme (Up-Front Embedding):** Oturum başında indirilen referans nesnelerin (`ref_image_paths`) çok açılı (0°, 90°, 180°, 270° döndürülmüş ve ölçeklenmiş) **DINOv3** yoğun öznitelik vektörleri ve kenar/kontur (Canny/HOG) şablonları belleğe alınır.
* **Pencere İçi Çok Aşamalı Arama:** Yalnızca `start_img <= prediction.image_url <= end_img` koşulunu sağlayan aktif referans için çalışır:
  1. *Kaba Aday Üretimi:* Kare üzerinde hızlı kayan pencere / sınıf-bağımsız bölge önerileri (region proposals) üretilir.
  2. *RGB ↔ Termal / Uydu Çapraz Eşleme:* DINOv3 kosinüs benzerliği ile modaliteden bağımsız yapısal şekil benzerliği (Normalized Cross-Correlation on Edge Maps) birleştirilir.
  3. *Katı Yanlış Alarm (FP) Kapısı:* Soru-Cevap dokümanında belirtildiği üzere karede en fazla 1 referans nesne bulunabilir ve hiç bulunmama ihtimali vardır. Birleşik benzerlik skoru doğrulama eşiğinin ($\tau_{ref}$) altındaysa **hiç kutu gönderilmez**; üzerindeyse yalnızca en yüksek skorlu tekil kutu (`top-1`) zamansal izleme (Kalman smoothing) ile gönderilir.

---

## 4. Uygulama Yol Haritası (Fazlar)

1. **Faz 1 — Yerel Simülatör ve Baseline Test Ortamı:**
   * `veri_seti/THYZ_2026_Ornek_Veri_1.MP4` (RGB) ve `THYZ_2026_Ornek_Veri_2_Termal.MP4` (Termal) videolarını karelerine ayırıp `TAKIM_BAGLANTI_ARAYUZU` istemcisinin bağlanabileceği yerel bir **Mock Evaluation Server** (FastAPI/Flask) kurmak; Görev 1 (mAP), Görev 2 (RMSE) ve Görev 3 (mAP) yerel ölçüm betiklerini hazırlamak.
2. **Faz 2 — Görev 2 (%40 Puan) Görsel Odometri ve Sim3 Kalibrasyon Çekirdeği:**
   * `THYZ_2026_Ornek_Veri_1_translation.csv` ve `Kamera_Kalibrasyon_Parametreleri_2026.txt` üzerinde ilk 450 kare kalibrasyonu + son 1800 kare GPS-kapalı RMSE testini gerçekleştirip dinamik maskeli Topolojik VO'yu doğrulamak.
3. **Faz 3 — Görev 1 (%25 Puan) Veri Mühendisliği, YOLO26/RF-DETR ve Durum Modülleri:**
   * 2021–2026 veri setlerini birleştirmek, SAM 3 Copy-Paste ve SAHI Hard Negative Mining boru hattını çalıştırmak, Ego-Motion araç hareketlilik kararını ve UAP/UAİ anomali iniş kontrolünü entegre etmek.
4. **Faz 4 — Görev 3 (%25 Puan) DINOv3 Çapraz Modalite Referans Eşleyici:**
   * `veri_seti/referans_nesneler_2026/` içindeki 6 RGB ve 6 Termal referans nesneyi örnek videolar üzerinde test ederek $\tau_{ref}$ güven eşiğini optimize etmek.
5. **Faz 5 — Rust (`PyO3`) Hızlandırma, Korumalı TTA ve Raporlama (ÖTR / FTR):**
   * Darboğaz oluşturan CPU adımlarını Rust'a taşımak, ablasyon tablolarını üretmek ve `docs/sablonlar/2026_HYZ_OTR_Sablonu.docx` ile `2026_HYZ_FTR_Sablonu.docx` raporlarını eksiksiz doldurmak.
