# Reprodüksiyon Paketi

Her `TrainingRun`, tek bir artifact olarak paketlenmiş şu bilgileri taşır
(`TrainingRun.repro_json` + MinIO'da `runs/{run_id}/repro/`):

```
repro/repro.json       tüm bilgiler (aşağıdaki yapı)
repro/config.json      çözümlenmiş tam konfigürasyon
repro/pip-freeze.txt   konteyner içinden alınan pip freeze çıktısı
```

## `repro.json` yapısı

```json
{
  "run_id": "...", "job_id": "...",
  "template": {"key": "llm-sft-lora", "version": "1"},
  "git": {"commit": "abc123", "dirty": false, "branch": "main"},
  "image_ref": "akort/training-llm-sft-lora:1",
  "config": { "...çözümlenmiş tam config..." },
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

## Bir run'ı yeniden üretmek

1. `git checkout <commit>` (paket `dirty: true` diyorsa çalışma ağacı temiz değildi;
   birebir yeniden üretim garanti edilemez).
2. `docker pull` / `make build-training` ile aynı `image_ref`'i hazırlayın.
3. `dataset.content_hash` ve `split_hash` ile aynı veri seti versiyonunu seçin.
   Hash'ler eşleşmiyorsa veri değişmiştir.
4. `config.json`'u yeni bir job'a aynen verin (`seed` dâhil).
5. `deterministic: true` ile çalıştırılmışsa `torch.use_deterministic_algorithms` açıktı;
   bu, sonuçların bit düzeyinde yeniden üretilebilirliğini artırır ama eğitimi yavaşlatır.

## Karşılaştırma uyarıları

Deney karşılaştırması (`GET /api/v1/runs/compare`, `services/comparison.py`)
run'ların veri hash'lerini karşılaştırır ve iki alan döndürür:

- `same_data`: bütün run'ların `content_hash`'i aynı. `false` ise run'lar farklı veri
  setleri kullanmış, karşılaştırma yanıltıcı.
- `same_split`: `content_hash` ile `split_hash` ikilisi de aynı. `false` ise metrikler
  doğrudan karşılaştırılamaz.

Hash'i kayıtlı olmayan bir run varsa ikisi de `false` döner. Karşılaştırma ekranı
`same_split` değerini bir rozetle gösterir.

## Sınırlar

- GPU kernel'lerindeki atomik toplama sırası nedeniyle, `deterministic` kapalıyken aynı
  seed bile bit düzeyinde aynı sonucu vermez. Metrik seviyesinde tekrarlanabilirlik
  beklenir, bit düzeyinde değil.
- `pip freeze` konteyner içinden alınır; base image güncellenirse sürümler kayabilir.
  Bu yüzden `image_ref` etiketleri sabittir (`:1`), `latest` kullanılmaz.
