# ADR-0006: Değerlendirme metrikleri backend'de hesaplanır

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Değerlendirme sonuçları (F1, PR-AUC, sabit TPR'de FPR, kalibrasyon, WER/CER, recall@k)
hem gerçek modellerden hem farklı görev tiplerinden geliyor. Bu hesaplamalar ya
değerlendirme konteynerinde ya da backend'de yapılabilir.

## Karar

Değerlendirme konteyneri **yalnızca tahmin üretir** (`predictions.jsonl`). Puanlama,
baseline karşılaştırması ve hata analizi backend'de, `app/services/metrics_compute.py`
içinde yapılır.

## Gerekçe

- **Tek yer, tek mantık:** Aynı metrik tanımı tüm görev tipleri ve tüm modeller için
  geçerli. Konteyner başına ayrı implementasyon, sessiz tutarsızlık üretirdi.
- **Test edilebilirlik:** Saf fonksiyonlar; GPU veya konteyner olmadan test edilir.
  (bkz. `backend/tests/test_metrics.py`)
- **Yeniden puanlama:** Eşik değiştiğinde veya yeni bir metrik eklendiğinde modeli
  yeniden çalıştırmaya gerek yok; kaydedilmiş tahminler yeniden puanlanır.
- **Alan-özel kurallar:** Siber güvenlikte accuracy'nin gizlenmesi, sağlıkta kalibrasyon
  ve alt grup analizi gibi kurallar proje alanına göre backend'de uygulanır.

## Sonuçlar

- Eğitim konteynerinin de aynı metriklere ihtiyacı var (örneğin ASR'de adım başına WER).
  Bu yüzden `backend/app/services/metrics_compute.py`, `scripts/sync_metrics.py` ile
  `training/common/metrics.py`'ye kopyalanır; `test_metrics_parity.py` iki dosyanın
  aynı kaldığını doğrular ve CI'da kontrol edilir.
- `predictions.jsonl` MinIO'da saklandığı için hata analizi ve drill-down her zaman
  mümkündür.
