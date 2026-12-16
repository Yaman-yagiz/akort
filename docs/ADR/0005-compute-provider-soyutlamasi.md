# ADR-0005: ComputeProvider arayüzü ve mock runner

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Eğitim, ayrı bir Docker konteynerinde çalışmalı. Ancak geliştirme ve test çoğu zaman
GPU'suz makinelerde yapılıyor; CI'da da GPU yok. Uzak GPU (DGX/Slurm/K8s) bu sürümün
kapsamı dışında, ama mimari onu dışlamamalı.

## Karar

`ComputeProvider` soyut arayüzü tanımlanır: `describe_node`, `launch`, `stream_logs`,
`wait`, `cancel`, `cleanup`, `sample_gpu`. İki implementasyon vardır:

- **`local-docker`** — gerçek runner. Yerel Docker daemon'ı üzerinde allowlist'teki
  image'ı çalıştırır, NVIDIA runtime'ı talep eder, `pynvml` ile telemetri okur.
- **`mock`** — gerçek runner'ın **yerine geçmez**; ayrı ve eşdeğer kalitede bir
  implementasyondur.

## Mock runner kuralları

- Önceden kaydedilmiş, **gerçek bir eğitim çalıştırmasından** alınmış olay akışını
  (fixture JSONL) zaman ölçekli oynatır. Fixture `scripts/record_mock_fixture.py` ile
  üretilir; loss değerleri gerçek gradyan inişinden ölçülür, uydurulmaz.
- Olayları gerçek konteynerle **aynı sözleşme** üzerinden gönderir:
  `POST /internal/runs/{id}/events`, Bearer job token. Metrikleri MLflow'a da yazar.
- Checkpoint'leri MinIO'ya gerçekten yazar; böylece retention, indirme ve export akışları
  da test edilebilir.
- Üretilen run'lar `is_mock=true` işaretlenir, UI'da **DEMO** rozetiyle gösterilir,
  registry'ye promote **edilemez** ve dışa aktarılamaz.
- Testlerde varsayılan sağlayıcı mock'tur.

## Sonuçlar

- GPU'suz bir makinede tüm akış (veri seti → eğitim → metrik → checkpoint → karşılaştırma)
  uçtan uca çalışır ve test edilir.
- `time.sleep()` ile sahte ilerleme veya rastgele üretilmiş metrik **yoktur**; oynatılan
  akış gerçek bir çalıştırmanın kaydıdır.
- Remote provider (DGX/Slurm/K8s) bu sürümde implement edilmez; arayüz ince tutulduğu için
  eklenebilir.
