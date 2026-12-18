# Reprodüksiyon paketi

[English](reproduction.md)

Her `TrainingRun`, kendisini tekrarlamak için gerekenleri kaydeder ve bunları tek bir
çıktı olarak paketler: veritabanında `TrainingRun.repro_json`, MinIO'da
`runs/{run_id}/repro/`. Koşu sayfası bunu **Reprodüksiyon paketi** olarak indirmeye
sunar.

```
repro/repro.json       all information (structure below)
repro/config.json      full resolved configuration
repro/pip-freeze.txt   pip freeze output taken inside the container
```

## `repro.json` yapısı

```json
{
  "run_id": "...", "job_id": "...",
  "template": {"key": "llm-sft-lora", "version": "1"},
  "git": {"commit": "abc123", "dirty": false, "branch": "main"},
  "image_ref": "akort/training-llm-sft-lora:1",
  "config": { "...çözümlenmiş yapılandırmanın tamamı..." },
  "seed": 42,
  "deterministic": false,
  "library_versions": {
    "python": "3.11.9", "torch": "2.5.1", "transformers": "4.47.1",
    "peft": "0.14.0", "bitsandbytes": "0.45.0", "cuda": "12.4",
    "gpu_name": "NVIDIA GeForce RTX 4060", "gpu_capability": "8.9"
  },
  "host": {"platform": "...", "cpu_count": 16, "ram_total_mb": 32768,
           "gpu_model": "NVIDIA GeForce RTX 4060", "gpu_vram_total_mb": 8188},
  "dataset": {"version_id": "...", "content_hash": "sha256",
              "split_hash": "sha256", "row_count": 200},
  "base_model": {"key": "qwen2.5-1.5b-instruct", "hf_id": "...", "license": "Apache-2.0"},
  "measurements": {"duration_seconds": 1840, "peak_vram_mb": 4120,
                   "avg_gpu_utilization": 91.4, "total_steps": 240,
                   "final_metrics": {"eval/loss": 0.59}},
  "mlflow_run_id": "...",
  "is_mock": false
}
```

Yukarıdaki değerler örnektir; sizin paketiniz kendi koşunuzun sürümlerini, donanımını ve
ölçümlerini taşır.

## Bir koşuyu tekrarlamak

1. `git checkout <commit>`. Paket `dirty: true` diyorsa çalışma ağacında commit
   edilmemiş değişiklikler vardı ve birebir tekrar garanti edilemez.
2. Aynı `image_ref` imajını `docker pull` ya da `make build-training` ile hazırlayın.
3. Aynı veri seti versiyonunu `dataset.content_hash` ve `split_hash` ile seçin. Hash'ler
   uyuşmuyorsa veri değişmiştir.
4. `config.json` dosyasını yeni bir işe olduğu gibi, `seed` dahil verin.
5. Koşu `deterministic: true` ile yapıldıysa `torch.use_deterministic_algorithms` açıktı.
   Bu, sonuçların bit düzeyinde tekrarlanma olasılığını artırır ama eğitimi yavaşlatır.

## Karşılaştırma uyarıları

Deney karşılaştırması (`GET /api/v1/runs/compare`, `services/comparison.py`) koşuların
veri hash'lerini karşılaştırır ve iki alan döndürür:

- `same_data`: bütün koşuların `content_hash` değeri aynı. `false` ise koşular farklı
  veri setleri kullanmıştır ve karşılaştırma yanıltıcıdır.
- `same_split`: `content_hash` ile `split_hash` çifti de aynı. `false` ise metrikler
  doğrudan karşılaştırılamaz.

Bir koşunun kayıtlı hash'i yoksa iki alan da `false` olur. Karşılaştırma ekranı
`same_split` değerini bir rozetle gösterir.

## Sınırlar

- GPU çekirdekleri sayıları sabit bir sırayla toplamaz; bu yüzden `deterministic`
  kapalıyken aynı seed bile bit düzeyinde aynı sonucu vermez. Tekrarlanabilirliği bit
  düzeyinde değil, metrik düzeyinde bekleyin.
- `pip freeze` konteynerin içinde alınır ve taban imaj güncellenirse sürümler
  kayabilir. Bu yüzden `image_ref` etiketleri sabittir (`:1`) ve `latest` hiç
  kullanılmaz.
