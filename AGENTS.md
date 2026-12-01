# Project Guidelines & Agents Guide

Repository: [c4kar/HYZ](https://github.com/c4kar/HYZ)

This repository contains the software, datasets, models, and documentation for the **TEKNOFEST & TÜBİTAK Havacılıkta Yapay Zeka (HYZ)** competition.

## Agent skills

### Issue tracker

Issues and specifications live in GitHub Issues (`c4kar/HYZ`). See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical triage roles mapped to standard labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context repository layout (`CONTEXT.md` + `docs/adr/`). See `docs/agents/domain.md`.

## Lisans ve Model Kullanım Politikası

- **Model / Veri Serbestisi:** Yarışmada sabit model, parametre sayısı, donanım veya harici veri seti/VLM kısıtı yoktur (ör. Ultralytics YOLO26, RF-DETR, DINOv3 serbesttir). Tek zorunlu koşul sistemin **tamamen çevrimdışı (offline)** çalışmasıdır.
- **AGPL-3.0 (Güçlü Copyleft — ör. Ultralytics YOLO):** OSI/FSF onaylı açık kaynak lisansıdır. Yarışma sırasında yazılım üçüncü taraflara dağıtılmadığı ve ağ servisi olarak sunulmadığı sürece güvenle kullanılabilir. İleride kapalı kaynak / ticari ürünleştirme hedefleniyorsa izin verici lisanslar tercih edilmelidir.
- **BSD 3-Clause / MIT / Apache 2.0 (İzin Verici / Permissive):** Özgür ve açık kaynaklıdır; telif bildirimi ve garanti reddi korunduğu sürece hem yarışmada hem kapalı/ticari ürünlerde kısıtsız kullanılabilir.
- **Özgünlük Beklentisi:** Hazır ağırlıkları olduğu gibi çalıştırmak yerine ÖTR/FTR raporlarında kendi eğitilmiş ağırlıklar, veri mühendisliği, mimari/algoritmik katkılar ve ablasyon sonuçları sunulmalıdır.

## Yarışma Sınırları ve Kritik Kurallar (2026)

- **Sıfır İnternet (Zero-Internet):** Ana oturumda internet yasaktır; tüm model ağırlıkları (`.pt`, `.onnx`, `.engine`) önceden yerel diskte hazır olmalıdır.
- **Süre ve Hız Limiti:** Kare başına ortalama üst limit (ör. 1.6s) yoktur; tek kısıt toplam oturum süresi (60 dk, ~2250 kare) ve sunucu istek aralığıdır (`MIN_FRAME_INTERVAL = 0.25s`, maks. 300 istek/dk).
- **Sıralı Akış ve Tek Gönderim:** Yalnızca geçmiş karelere bakılabilir (*causal inference*). Her kareye tek kez tahmin gönderilebilir (`HTTP 406`); bozuk/kayıp kareler boş JSON ile pas geçilebilir.
- **Görev 2 (Pozisyon Kestirimi):** İlk 450 karede `health_status='1'` ile ground truth verilir; sonrasında kesilir veya 50–100 karelik pencerelerle dönebilir. Sunucu Sim3 hizalaması yapmaz, doğrudan öklidyen RMSE hesaplar (ölçek/hizalama ve drift sıfırlama takım sorumluluğundadır).
- **Görev 3 (Referans Nesne):** Nesne karede yokken kutu göndermek (FP) mAP'i düşürür; yalnızca yüksek güven eşiği üzerindeki eşleşmeler gönderilmelidir.
- **Termal Fırsatı ve Geçmiş Yıl Raporları:** Geçmiş 34 rapor `docs/gecmis_yil_raporlari/gecmis_yil_raporlari_md/` altındadır (`README.md`'deki yol eskidir; bölüm çıkarırken `....` içeren İçindekiler satırları atlanmalıdır). Bu 34 raporun **hiçbirinde (0/34)** termal/IR kullanımı yoktur; 2026'daki 3 kanallı grayscale Termal oturumlar yüksek özgünlük alanıdır.
