# Akort ile saf kütüphane kıyaslaması

Platformda yapılan bir ince ayarı ve sunumu, bir AI mühendisinin aynı işi doğrudan
kütüphanelerle yapmasıyla karşılaştırır. Aynı veri, aynı tarif, aynı makine; platformun
kattığı süre ve bellek ölçülür, sonuç kalitesi platformdan bağımsız bir puanlayıcıyla
ölçülür. Sonuçlar ve yorum: [`docs/benchmarks.tr.md`](../docs/benchmarks.tr.md).

## Kollar

| Kol | Ne | Dosya |
|---|---|---|
| Platform (HF / Unsloth) | Akort eğitim işi, API üzerinden | `platform_arm.py train` |
| Düz TRL | transformers + peft + trl `SFTTrainer` | `pure_trl_sft.py` (platformun tercih imajında; TRL orada) |
| Düz Unsloth | `FastLanguageModel` + `SFTTrainer` | `pure_unsloth_sft.py` (Unsloth imajında) |
| Platform oturumu | Çıkarım oturumu (vLLM + LoRA): platformun kapasite ölçümü ve API vekili | `platform_arm.py serve` |
| Düz vLLM | `vllm serve`, LoRA'lı ve birleştirilmiş | `run.sh serve-vllm` |
| TensorRT-LLM | `trtllm-serve` (PyTorch arka ucu), birleştirilmiş | `run.sh serve-trtllm`, `trtllm_env.sh` |
| Düz transformers | `model.generate`, sunucu yok | `hf_generate.py` |

Düz kollar platformun kendi imajlarında koşar: kütüphane sürümleri aynıdır, fark yalnızca
platform katmanıdır. Hiperparametreler platform işinin çözülmüş yapılandırmasından alınır
(`run.sh` içindeki `recipe_flags`).

## Ölçüm

- **Veri** (`prepare_data.py`): `atasoglu/databricks-dolly-15k-tr` (CC BY-SA 3.0), bağlamı
  olan üç kategoriden tohum 42 ile 2.500 satır. Bölme platformun kendi işleviyle yapılır;
  platformun `split_hash`'i ile karşılaştırılır.
- **Kalite** (`score.py`): her adaptör aynı test kümesinde vLLM ile açgözlü üretim; ROUGE-L,
  kelime F1, tam eşleşme platformdan bağımsız kurallarla. Kolların her sonucu hemen yazılır.
- **Sunum** (`loadgen.py`): platformun kapasite ölçümüyle aynı protokol (eşzamanlılık 1/4/8,
  ~460 token istem, `ignore_eos` ile 128 token çıktı).
- **Özet** (`report.py`): bütün çıktıları `summary.json`'da toplar. Yayımlanan ölçümlerin özetleri
  `results/` altında saklanır.

## Çalıştırma

```bash
export BENCH=/srv/bench          # veri ve çıktıların yeri; büyük dosyalar burada
benchmarks/run.sh data
benchmarks/run.sh platform
benchmarks/run.sh pure
benchmarks/run.sh score
benchmarks/run.sh merge
benchmarks/run.sh serve-platform
benchmarks/run.sh serve-vllm
benchmarks/run.sh serve-hf
benchmarks/run.sh serve-trtllm   # ~25 GB geçici kurulum; ölçümden sonra konteyner silinir
benchmarks/run.sh report
```

Notlar:

- Platform model sürümünü en iyi doğrulama kaybının kontrol noktasından alır. Düz betikler
  son adımı kaydettiği için 2026-10-13 ölçümünde platformun son adım kontrol noktalarından da
  sürüm oluşturuldu (`POST /api/v1/model-versions` ile `source_checkpoint_id`).
- Masaüstü açıkken platformun otomatik host RAM sınırı eğitimin ihtiyacının altına düşebilir.
  Eşit koşul için GPU worker'ı geçici olarak `TRAINING_JOB_MEMORY_LIMIT_MB=6144` ile
  başlatılabilir (`.env` değiştirilmeden, kabuk değişkeniyle); düz kollar da 6 GB alır.
- Düz kollar kendi HF önbellek birimlerini kullanır (`akort-bench-hf`); iş bitince silin.
- DGX Spark'ta aynı betikler çalışır; imajlar `make build-training-spark` ile aarch64 derlenir.
  TensorRT-LLM Spark'ta NVIDIA'nın Spark imajıyla kurulmalıdır.
