# ADR-0006: Değerlendirme metrikleri backend'de hesaplanır

[English](0006-metrics-computed-in-backend.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Değerlendirme sonuçları (F1, PR-AUC, sabit TPR'de FPR, kalibrasyon, WER/CER, recall@k)
gerçek modellerden ve farklı görev türlerinden gelir. Bu hesaplar ya değerlendirme
konteynerinde ya da backend'de yapılabilir.

## Karar

Değerlendirme konteyneri yalnızca tahmin üretir (`predictions.jsonl`). Puanlama, bir
baseline ile karşılaştırma ve hata analizi backend'de, `app/services/metrics_compute.py`
içinde yapılır.

## Gerekçe

- Her metriğin tek bir tanımı vardır ve bu tanım bütün görev türlerinde ve bütün
  modellerde geçerlidir. Her konteynerde ayrı bir uygulama olsaydı zamanla, kimse fark
  etmeden birbirinden ayrışırdı.
- Metrikler saf fonksiyonlardır; GPU ya da konteyner olmadan test edilir
  (`backend/tests/test_metrics.py`).
- Bir eşiği değiştirmek ya da yeni bir metrik eklemek modeli yeniden çalıştırmayı
  gerektirmez: saklanan tahminler yeniden puanlanır.
- Alana özgü kurallar projenin alanına göre backend'de uygulanır; örneğin siber güvenlik
  projelerinde accuracy gizlenir, sağlık projelerinde kalibrasyon ve alt grup analizi
  eklenir.

## Sonuçlar

- Eğitim konteyneri de aynı metriklerin bir kısmına ihtiyaç duyar (örneğin ASR
  eğitiminde her adımda WER). `scripts/sync_metrics.py`,
  `backend/app/services/metrics_compute.py` dosyasını `training/common/metrics.py`
  olarak kopyalar; `test_metrics_parity.py` iki dosyanın aynı kaldığını CI'da denetler.
- `predictions.jsonl` MinIO'da saklandığı için hata analizi ve ayrıntıya inme her zaman
  mümkündür.
