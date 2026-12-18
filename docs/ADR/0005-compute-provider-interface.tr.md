# ADR-0005: ComputeProvider arayüzü ve mock sağlayıcı

[English](0005-compute-provider-interface.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Eğitim ayrı bir Docker konteynerinde koşmalıdır. Öte yandan geliştirme ve test çoğu zaman
GPU'suz makinelerde yapılır, CI'da da GPU yoktur. Uzak GPU'lar (DGX, Slurm, Kubernetes) bu
sürümün kapsamı dışındadır, ama mimari bu yolu kapatmamalıdır.

## Karar

Soyut bir `ComputeProvider` arayüzü şunları tanımlar: `describe_node`, `launch`,
`stream_logs`, `wait`, `cancel`, `cleanup` ve `sample_gpu`. İki uygulaması vardır:

- `local-docker` gerçek çalıştırıcıdır. İzin listesindeki bir imajı yerel Docker
  daemon'ında başlatır, NVIDIA runtime'ını ister ve telemetriyi `pynvml` ile okur.
- `mock` gerçek çalıştırıcının yerine geçmez. Aynı standartta tutulan ayrı bir
  uygulamadır.

[ADR-0008](0008-local-process-provider.tr.md) sonradan Apple Silicon için üçüncü bir
uygulama ekledi: `local-process`.

## Mock sağlayıcının kuralları

- Gerçek bir eğitim koşusundan önceden kaydedilmiş bir olay akışını (JSONL fixture)
  zamanı ölçekleyerek yeniden oynatır. Fixture'ı `scripts/record_mock_fixture.py` üretir;
  içindeki loss değerleri bir formülden değil, gerçek gradyan inişinden gelir.
- Olayları gerçek konteynerle aynı sözleşme üzerinden gönderir:
  `POST /internal/runs/{id}/events`, Bearer iş token'ıyla. MLflow açıksa metrikleri
  MLflow'a da yazar ([ADR-0019](0019-optional-mlflow.tr.md)).
- MinIO'ya gerçekten checkpoint yazar; böylece saklama, indirme ve dışa aktarım da test
  edilebilir.
- Ürettiği koşular `is_mock=true` olarak işaretlenir ve arayüzde **DEMO** rozetiyle
  görünür. Registry'de terfi ettirilemez, dışa aktarılamaz.
- Testlerde varsayılan sağlayıcı mock'tur.

## Sonuçlar

- GPU'suz bir makinede bütün akış (veri seti, eğitim, metrikler, checkpoint,
  karşılaştırma) uçtan uca çalışır ve test edilir.
- `time.sleep()` ile sahte ilerleme ve rastgele üretilmiş metrik yoktur. Yeniden
  oynatılan akış, gerçek bir koşunun kaydıdır.
- Bu sürümde uzak bir sağlayıcı (DGX, Slurm, Kubernetes) yoktur. Arayüz bir tane
  eklenebilsin diye ince tutuldu.
