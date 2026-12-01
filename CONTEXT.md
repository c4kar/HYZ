# CONTEXT: TEKNOFEST Havacılıkta Yapay Zeka (HYZ) — AeroGraph-3D

Bu belge, **c4kar/HYZ** deposunun alan sözlüğünü (ubiquitous language), yarışma kurallarından türetilen kesin sistem değişmezlerini (invariants) ve **AeroGraph-3D** mimarisinin temel kavramlarını tanımlar.

---

## 1. Alan Sözlüğü (Glossary)

| Terim | Tanım | Şartname / Kod Karşılığı |
| :--- | :--- | :--- |
| **Oturum (`Session`)** | Yarışmada 7.5 FPS ile kaydedilmiş yaklaşık 2250 sıralı görüntü karesinden (5 dakikalık uçuş) oluşan, 60 dakikalık değerlendirme periyodu. Bir oturum ya baştan sona **RGB** ya da baştan sona **Termal (3 kanallı grayscale)** olarak akar. | `session_name`, `total_frames=2250` |
| **Kare (`Frame`)** | Sunucunun sıralı olarak (`GET /frames/`) verdiği tekil görüntü (`.webp`, `.jpg`, `.png`; Full HD veya 4K). Bir kareye tahmin gönderilmeden sıradaki kare alınamaz; bir kareye **yalnızca tek bir kez** tahmin gönderilebilir (tekrar gönderim `HTTP 406` döner). | `frame_url`, `image_url` |
| **Taşıt (`Tasit`)** | Motorlu karayolu taşıtları (otomobil, motosiklet, otobüs, kamyon, traktör, ATV), raylı taşıtlar (tren lokomotifi ve her bir vagonu ayrı ayrı, tramvay, monoray, füniküler) ve tüm deniz taşıtları. Bisiklet/motosiklet sürücüsü taşıtla tek bütün olarak `Tasit` sayılır. Sürücüsüz scooter `Tasit`, sürücülü scooter `Insan` sayılır. Motorlu araca bağlı dorse/römork araçla birlikte `Tasit` sayılır; tek başına park halindeki motorsuz dorse/römork/tarım aleti **etiketlenmez**. | `classes["Tasit"] = 0` |
| **İnsan (`Insan`)** | Ayakta duran, yürüyen, oturan veya scooter süren tüm insanlar. | `classes["Insan"] = 1` |
| **UAP (`Uçan Araba Park Alanı`)** | 4.5 metre çapında dairesel mavi branda/işaret ile tanımlanan park alanı. | `classes["UAP"] = 2` |
| **UAİ (`Uçan Ambulans İniş Alanı`)** | 4.5 metre çapında dairesel kırmızı/özel işaretli ambulans iniş alanı. | `classes["UAI"] = 3` |
| **İniş Durumu (`Landing Status`)** | Yalnızca `UAP` ve `UAI` için `"1"` (`Inilebilir`) veya `"0"` (`Inilemez`); `Tasit` ve `Insan` için daima `"-1"` (`Inis Alani Degil`). Alanın `"1"` olabilmesi için **tamamının kare içinde görünmesi** ve üzerinde veya perspektif olarak sınırına taşan hiçbir nesnenin (taşıt, insan veya mont/çanta gibi etiketsiz yabancı cisim) **bulunmaması** şarttır. | `landing_statuses` |
| **Hareket Durumu (`Moving Status`)** | Yalnızca `Tasit` için `"1"` (`Hareketli`) veya `"0"` (`Sabit`); diğer tüm sınıflar (`Insan`, `UAP`, `UAI`) için daima `"-1"` (`Tasit Degil`). Kameranın kendi hareketi (ego-motion) arındırıldıktan sonra taşıtın yere göre gerçek hareketini ifade eder. | `moving_statuses` |
| **Sağlık Durumu (`Health Status`)** | Görev 2'de İHA'nın konumlandırma sisteminin durumu. `'1'` iken sunucu gerçek yer değiştirmeyi (`gt_translation_x, y, z`) verir (ilk 450 karede kesinlikle `'1'`, sonrasında rastgele kesilir veya 50–100 karelik pencerelerle geri gelebilir). `'0'` iken sunucu `None` gönderir ve modelin tahmini beklenir. | `health_status in ('0', '1', None)` |
| **Yer Değiştirme (`Translation`)** | İHA'nın ilk karedeki başlangıç merkezine ($x_0=0, y_0=0, z_0=0$) göre metre cinsinden mutlak 3B konumu ($X, Y, Z$). Sunucu Sim3 hizalaması **yapmaz**; doğrudan öklidyen RMSE hesaplar. | `DetectedTranslation(x, y, z)` |
| **Aktif Referans (`Active Reference`)** | Görev 3 kapsamında oturum başında indirilen, yalnızca belirli bir `[frame_start_image_url, frame_end_image_url]` penceresinde aranması gereken tekil hedef nesne görseli. Farklı açı, irtifa veya modaliteden (Termal, RGB, Uydu, Street View) kırpılmış doğal arka planlı görüntüdür. | `active_refs`, `ReferencePrediction` |
| **Bozuk Kare (`Corrupted Frame`)** | Alt-görüş kamerasındaki bulanıklık, ölü piksel, donma/tekrarlama veya tamamen siyah/kayıp görüntü içeren kare. Tamamen kayıp karelerde boş tahmin gönderilerek pas geçilir. | `Frame Guard` |

---

## 2. Şartname Değişmezleri ve Kırmızı Çizgiler (Compliance Invariants)

1. **Tam Çevrimdışı Çalışma (Zero-Internet Rule):** Yarışma alanında yalnızca yerel Ethernet (`EVALUATION_SERVER_URL`) bağlantısı vardır; internet kesinlikle yasaktır. Hiçbir kod çalışma anında HuggingFace, TorchHub, GitHub veya bulut API'den ağırlık/veri indiremez. Tüm ağırlıklar (`.engine`, `.onnx`, `.pt`) yerel diskte önceden derlenmiş olmalıdır.
2. **İstemci Sözleşmesi (Interface Isolation):** `github_repo/TAKIM_BAGLANTI_ARAYUZU/` içindeki `main.py`, `src/connection_handler.py` ve `src/constants.py` dosyalarının sunucu iletişim protokolü ve hız limiti (`MIN_FRAME_INTERVAL = 0.25s`, dakikada maks. 300 istek) korunmalıdır. Tüm entegrasyon `src/object_detection_model.py` içindeki `ObjectDetectionModel` sınıfı üzerinden yapılır.
3. **Tuple Kuralı:** `DetectedObject` oluşturulurken `cls = classes["Tasit"],` şeklinde tek elemanlı tuple olarak geçilmelidir (`int(cls[0])` sözleşmesi).
4. **Tekrarlanamaz Gönderim ve Sıralı Akış:** Sunucu her kare için tek bir `POST` kabul eder ve yalnızca geçmiş karelere erişilebilir (gelecek karelere bakılamaz — *causal inference*). İlk 10 kare Görev 1 hareketlilik ve Görev 2 başlangıç hafızası için değerlendirmeden muaftır.
5. **Süre ve Doğruluk Dengesi:** Hız (FPS) doğrudan puanlanmaz; tek şart 2250 karenin 60 dakika içinde (kare başına ortalama $\le 1.0 - 1.5$ saniye bütçeyle) tamamlanmasıdır. Bu nedenle kazanılan her CPU/GPU milisaniyesi doğruluğu (mAP ve RMSE) artıran çok aşamalı doğrulamaya harcanır.
6. **Görev 3 Yanlış Alarm Cezası (FP Penalty):** Aktif referans penceresi içindeki her karede referans nesne görünmeyebilir. Nesne karede yokken kutu göndermek mAP'i düşürür; yalnızca yüksek güven eşiğinin üzerindeki tekil eşleşmeler gönderilmelidir.
7. **Model, Donanım ve Lisans Serbestisi:** Sabit model, parametre sayısı, donanım veya harici veri seti/VLM kısıtı yoktur (kare başına sabit süre üst limiti de yoktur; yalnızca toplam oturum süresi geçerlidir). AGPL-3.0 (ör. Ultralytics YOLO26) dâhil açık kaynak modeller çevrimdışı koşulunu sağladığı sürece yarışmada kullanılabilir; ancak yarışma sonrası kapalı kaynak/ticari dağıtım için BSD 3-Clause, MIT veya Apache 2.0 gibi izin verici lisanslar tercih edilmelidir.
