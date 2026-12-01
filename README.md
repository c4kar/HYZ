# Havacılıkta Yapay Zeka (HYZ) Yarışması - Bilgi & Veri Seti Rehberi

Bu çalışma alanı, **TEKNOFEST ve TÜBİTAK Havacılıkta Yapay Zeka Yarışması** için resmi web siteleri, GitHub depoları ve veri kaynaklarından toplanan tüm materyalleri içermektedir.

---

## 📁 Dizin Yapısı ve İndirilen Materyaller

```
HYZ/
├── docs/                                  # Resmi Şartnameler, Rapor Şablonları ve Soru-Cevaplar
│   ├── sartnameler/
│   │   ├── 2026_Genel_Sartname.pdf        # TEKNOFEST Genel Yarışma Şartnamesi
│   │   └── 2026_Teknik_Sartname.pdf       # Havacılıkta Yapay Zeka Teknik Şartnamesi
│   ├── sablonlar/
│   │   ├── 2026_HYZ_OTR_Sablonu.docx      # Ön Tasarım Raporu (ÖTR) Şablonu
│   │   └── 2026_HYZ_FTR_Sablonu.docx      # Final Tasarım Raporu (FTR) Şablonu
│   ├── soru_cevap/
│   │   ├── Soru_Cevap_Gruplanmis_TR.pdf   # Türkçe Gruplanmış Soru ve Cevaplar
│   │   └── Questions_Answers_Grouped_EN.pdf # İngilizce Soru ve Cevaplar
│   ├── gecmis_yil_raporlari/              # Geçmiş Yılların Başarılı/Finalist ve Derece Alan Takım Raporları (34 PDF)
│   │   ├── 01_KRİTİK_TASARIM_RAPORU_Glieser_...pdf
│   │   ├── 02_KRİTİK_TASARIM_RAPORU_ADYU_AI_TEAM_...pdf
│   │   ├── 07_KRİTİK_TASARIM_RAPORU_DetectionByAI_...pdf
│   │   ├── 12_KRİTİK_TASARIM_RAPORU_springnovaAI_...pdf
│   │   ├── 16_KRİTİK_TASARIM_RAPORU_AVION_AI_...pdf
│   │   ├── 17_KRİTİK_TASARIM_RAPORU_LunAI_...pdf
│   │   ├── 21_KRİTİK_TASARIM_RAPORU_DEEP_TEACHING_...pdf
│   │   ├── 23_KRİTİK_TASARIM_RAPORU_zekAi_...pdf
│   │   ├── 25_KRİTİK_TASARIM_RAPORU_GÖKKURT-YZ_...pdf
│   │   ├── 26_KRİTİK_TASARIM_RAPORU_FEZA_...pdf
│   │   ├── 30_KRİTİK_TASARIM_RAPORU_T-KOD_SOFTWARE_...pdf
│   │   ├── 33_KRİTİK_TASARIM_RAPORU_EFLATUN_AI_...pdf
│   │   ├── 34_KRİTİK_TASARIM_RAPORU_Minik_Şef_...pdf
│   │   ├── ... (Toplam 34 adet PDF rapor)
│   │   └── gecmis_yil_raporlari_md/       # pdf2md ile dönüştürülmüş 34 Geçmiş Yıl Raporu (.md)
│   │       ├── 01_KRİTİK_TASARIM_RAPORU_Glieser_...md
│   │       └── ... (34 adet takım raporunun tam metin Markdown formatı)
│   │
│   ├── markdown_dokumanlar/               # pdf2md ile dönüştürülmüş Şartname ve Kılavuzlar (.md)
│   │   ├── 2026_Genel_Sartname.md
│   │   ├── 2026_Teknik_Sartname.md
│   │   ├── Soru_Cevap_Gruplanmis_TR.md
│   │   ├── Questions_Answers_Grouped_EN.md
│   │   ├── github_repo_sayfasi.md
│   │   └── teknofest_havacilikta_yapay_zeka_sayfasi.md
│   │
│   ├── teknofest_havacilikta_yapay_zeka_sayfasi.pdf # agent-browser ile canlı sayfa PDF çıktısı
│   ├── teknofest_sayfa_goruntusu.png      # agent-browser tam ekran görüntüsü
│   ├── github_repo_sayfasi.pdf            # agent-browser GitHub repo sayfası PDF
│   └── github_repo_goruntusu.png          # agent-browser GitHub repo ekran görüntüsü
│
├── github_repo/                           # Resmi GitHub Deposu (Tam Klon)
│   ├── Kamera_Kalibrasyon/                # 2024, 2025 ve 2026 kamera kalibrasyon matrisleri/parametreleri
│   ├── TAKIM_BAGLANTI_ARAYUZU/            # Yarışma günü sunucuyla haberleşecek Python arayüz kodu (TCP/Socket)
│   ├── nesne tespiti.gif / pozisyon kestirimi.gif
│   ├── nesnetespiti.png / referans_nesne_tespiti.png
│   └── README.md
│
├── veri_seti/                             # Veri Setleri ve Örnek Materyaller
│   ├── google_drive_dosya_indeksi.json    # TÜBİTAK/Teknofest resmi Drive'ındaki 78 dosyanın eksiksiz ID ve link listesi
│   ├── referans_nesneler_2026/            # 2026 RGB ve Termal Referans Nesne görselleri
│   ├── Kamera_Kalibrasyon_Parametreleri_2026.txt
│   ├── THYZ_2026_Ornek_Veri_1_translation.csv
│   ├── THYZ_2026_Ornek_Veri_2_Termal_translation.csv
│   ├── THYZ_2026_Ornek_Veri_1.MP4         # 2026 RGB Örnek Test/Eğitim Videosu (~1.2 GB)
│   └── THYZ_2026_Ornek_Veri_2_Termal.MP4  # 2026 Termal Örnek Test/Eğitim Videosu (~218 MB)
│
└── README.md                              # Bu rehber dokümanı
```

---

## 🎯 Yarışma Görevleri ve Değerlendirme

1. **Nesne Tespiti (Object Detection):**
   - Uçan araba / İHA kamera verilerini kullanarak taşıt (araç) ve insan tespiti.
   - **Metrik:** mAP (IoU threshold = 0.5)

2. **Pozisyon Kestirimi (Visual Positioning / Odometry):**
   - GPS sistemleri devre dışı kaldığında ardışık görsel verilerle pozisyon kestirimi yapılması.
   - **Metrik:** RMSE (Root Mean Squared Error)

3. **Referans Nesne Tespiti:**
   - İlk kez karşılaşılan referans nesnelerin kamera görüntülerinde bulunması ve bounding box tespiti.
   - **Metrik:** mAP (IoU threshold = 0.25)

---

## 💻 Donanım, İletişim ve Yarışma Ortamı Kuralları

- **Ağ Ortamı:** Yarışma anında internet bağlantısı **kesinlikle yasaktır**.
- **Bağlantı Türü:** Takımlar kendi bilgisayarlarını yarışma sunucusuna **Ethernet kablosu** ile bağlayacaktır.
- **Protokol:** `github_repo/TAKIM_BAGLANTI_ARAYUZU/` altında bulunan TCP soket istemcisi üzerinden sunucuya tahminler gerçek zamanlı gönderilecektir.

---

## 🔗 Önemli Bağlantılar

- **Resmi TEKNOFEST Sayfası:** https://teknofest.org/tr/yarismalar/havacilikta-yapay-zeka-yarismasi/
- **Resmi GitHub Deposu:** https://github.com/TEKNOFEST-YARISMALAR/havacilikta-yapay-zeka-yarismasi
- **Resmi Google Drive Veri Arşivi:** https://drive.google.com/drive/folders/18_VqLBbyTubVSWAXG_CgmuJWGCx0mcBd

---

## 🚀 Kurulum (Klonlama Sonrası)

Büyük dosyalar ve dış depolar `.gitignore` ile hariç tutulmuştur. Repoyu klonladıktan sonra:

1. **Resmi yarışma arayüzü ve kalibrasyon dosyalarını çekin:**
   ```bash
   git clone https://github.com/TEKNOFEST-YARISMALAR/havacilikta-yapay-zeka-yarismasi github_repo
   ```
2. **Örnek videoları ve veri setlerini indirin:**
   - Yukarıdaki [Resmi Google Drive Veri Arşivi](https://drive.google.com/drive/folders/18_VqLBbyTubVSWAXG_CgmuJWGCx0mcBd) bağlantısından dosyaları indirip `veri_seti/` klasörüne yerleştirin.
3. **Yapay Zeka Ajanları İçin Bağlam:**
   - Proje kuralları ve ajan yönlendirmeleri: `AGENTS.md` (ve `CLAUDE.md`)
   - Alan sözlüğü ve şartname değişmezleri: `CONTEXT.md`
   - Mimari kararlar: `docs/adr/`
