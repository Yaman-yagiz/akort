# Eğitim konteyneri sözleşmesi

[English](training-container.md)

Her eğitim imajı bu sözleşmeye uyar. Sözleşmeyi elle yeniden yazmayın:
`training/common/reporter.py` (düz PyTorch) ve `training/common/callbacks.py`
(Hugging Face `Trainer`) bunu sizin için zaten yapar. Konteynerin gönderdiği olaylar
[olay sözleşmesinde](events.tr.md) anlatılır.

## Girdi

Worker `/workspace` dizinini hazırlar ve konteynere okuma-yazma (`rw`) erişimiyle
bağlar:

```
/workspace/config.json      schema-validated config produced by the platform
/workspace/data/            dataset files + the _splits.jsonl manifest
/workspace/output/          directory for writing checkpoints and artifacts
/workspace/cache/hf         Hugging Face cache (named volume)
/workspace/logs/            rotated log chunks
```

Ortam değişkenleri:

| Değişken | Açıklama |
|---|---|
| `RUN_ID` | `TrainingRun` kimliği |
| `JOB_ID` | `TrainingJob` kimliği |
| `MLFLOW_TRACKING_URI` | MLflow sunucusu |
| `MLFLOW_RUN_ID` | Önceden oluşturulan MLflow koşusu |
| `PLATFORM_API_URL` | Olayların bildirileceği backend adresi |
| `PLATFORM_JOB_TOKEN` | **Tek işe özel, kısa ömürlü** Bearer token |
| `S3_ENDPOINT`, `S3_BUCKET`, `S3_BUCKET_DATASETS`, `S3_BUCKET_CACHE` | MinIO |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | MinIO kimlik bilgileri |
| `HF_HOME` | `/workspace/cache/hf` |
| `HF_TOKEN` | Yalnızca gerekirse; **loga hiçbir zaman yazılmaz** |

### `config.json` yapısı

```json
{
  "run_id": "uuid",
  "mlflow_run_id": "hex | null",
  "template": "llm-sft-lora",
  "config": { "...doğrulanmış şablon parametreleri..." },
  "dataset": {
    "format": "instruction",
    "modality": "text",
    "content_hash": "sha256",
    "split_hash": "sha256",
    "row_count": 200,
    "files": [{ "filename": "...", "role": "raw", "rows": 200, "sha256": "..." }],
    "split_manifest": "_splits.jsonl"
  },
  "base_model": { "key": "...", "hf_id": "...", "local_path": null, "license": "..." },
  "total_steps": 25,
  "resume_from_checkpoint": "runs/<id>/checkpoints/step-120 | null",
  "init_from_weights": "runs/<id>/checkpoints/step-40 | null",
  "training_backend": "hf | unsloth",
  "output_dir": "/workspace/output",
  "data_dir": "/workspace/data",
  "artifact_bucket": "artifacts",
  "artifact_prefix": "runs/<run_id>"
}
```

### `resume_from_checkpoint` ve `init_from_weights` farkı

İki alan **farklı şeyler** anlatır ve hiçbir zaman ikisi birden dolu olmaz:

| Alan | Ne yüklenir | Şablon | Adım sayacı |
|---|---|---|---|
| `resume_from_checkpoint` | Eğitimin **durumu**: optimizer, scheduler, trainer durumu | Aynı şablon olmalı | Kaldığı yerden devam eder |
| `init_from_weights` | Yalnızca **ağırlıklar** (LoRA adaptörü) | Farklı olabilir (SFT → DPO) | 0'dan başlar |

`init_from_weights` doluysa ve ağırlıklar indirilemezse betik **hata vererek durur**.
Sessizce sıfırdan başlamak, kullanıcıya önceki eğitimin üzerine kurulduğunu sandığı
ama aslında taban modelden başlayan bir koşu verirdi.

Adaptör `is_trainable=True` ile yüklenir. Bu olmadan adaptör dondurulmuş gelir ve
eğitim hiçbir şey öğrenmez: kayıp düşüyor gibi görünür ama ağırlıklar değişmez.

### `training_backend`: Hugging Face ya da Unsloth

Hangi eğitim backend'inin kullanılacağına iş oluşturulurken platform karar verir ve
bunu işin kaydına yazar (`backend/app/services/training_backend.py`). Konteyner bu
değeri yalnızca okur:

- `hf`: Transformers `AutoModelForCausalLM`, bitsandbytes ve PEFT `get_peft_model`.
  Seçenek sunmayan bütün şablonlar bu yoldan gider.
- `unsloth`: yalnızca LLM LoRA şablonları (`llm-sft-lora`, `llm-orpo-lora`,
  `llm-continued-pretrain`). İş ayrı bir imajda koşar:
  `akort/training-<template>-unsloth:1`. Taban model Unsloth'un `FastLanguageModel`'i
  ile yüklenir, LoRA da Unsloth'un `get_peft_model`'i ile kurulur.
  - Gradient checkpointing Unsloth'unkidir; Trainer'ınki kapatılır.
  - TRL tercih trainer'ları `PatchDPOTrainer` ile yamalanır.
  - Eğitim sırasındaki üretim örneklemesi `for_inference` ile `for_training` arasında
    geçiş yapar.

İki yolda da **aynı kalanlar**:

- Tokenizer (`AutoTokenizer`; böylece tokenizasyon önizlemesi geçerli kalır) ve veri
  işleme.
- Olaylar, checkpoint'ler ve erken durdurma.
- Kaydedilen adaptörün formatı (standart PEFT). Değerlendirme ve dışa aktarım imajları
  bir Unsloth adaptörünü değiştirmeden yükler.

Unsloth için iki parametre her zaman verilir:

- `use_exact_model_name=True`: katalogdaki model başka bir depoya
  (`unsloth/…-bnb-4bit`) yönlendirilmez.
- `fix_tokenizer=False`: Unsloth tokenizer'a dokunmaz.

Bu parametreleri tanımayan bir Unsloth sürümüyle eğitim başlamaz.

Unsloth, `transformers`, `peft` ve `trl`'den **önce** içe aktarılmalıdır. LLM betikleri
bunu en başta `import common.backend_bootstrap` ile yapar. Hangi backend'in koştuğu
`output/versions.json` dosyasına yazılır (`training_backend`, `unsloth`, `unsloth_zoo`).

## Çıktı

| Kanal | Hedef |
|---|---|
| Metrikler ve parametreler | MLflow (`MLFLOW_RUN_ID`) |
| İlerleme olayları | `POST {PLATFORM_API_URL}/internal/runs/{run_id}/events` (Bearer iş token'ı) |
| Log | stdout (worker yakalar) **ve** belirli aralıklarla MinIO'ya döndürülür |
| Checkpoint | `/workspace/output/checkpoints/step-{n}/` + `manifest.json`, MinIO'ya yüklenir |
| Sürüm bilgisi | `/workspace/output/versions.json`, `/workspace/output/pip-freeze.txt` |

### Çıkış kodu

| Kod | Anlamı | Platformun yaptığı |
|---|---|---|
| `0` | Başarılı | `completed`; saklama kuralı uygulanır, taslak bir model versiyonu oluşturulur |
| `1` | Genel hata | `failed`, `error_code=runtime` |
| `2` | OOM | `failed`, `error_code=oom`; otomatik küçültülür ve **bir kez** yeniden kuyruğa alınır |
| `3` | İptal edildi (SIGTERM sonrası temiz çıkış) | `cancelled`; checkpoint saklanır |

## İptal

Worker `SIGTERM` gönderir. Konteyner o anki adımı bitirir, bir checkpoint yazar ve 3
koduyla çıkar. 120 saniye içinde çıkmazsa (`job_container_stop_grace_seconds`) `SIGKILL`
gönderilir.

`SIGTERM` **yalnızca ana sürece** gider. Bu `local-process` sağlayıcısı için de
geçerlidir; Docker `stop` zaten PID 1'e gönderir. DataLoader worker'larını kapatmak ana
sürecin işidir. Sinyal bütün süreç grubuna gitseydi önce worker'lar ölür, ana süreç de
iptal checkpoint'ini yazarken `DataLoader worker ... killed by signal` hatasıyla çökerdi.
Bekleme süresi dolarsa bütün gruba `SIGKILL` gönderilir.

İptal edilen bir iş, sürecinin nasıl bittiğini yine de bildirir:

| Durum | Sonuç |
|---|---|
| exit 3 (ya da 0) | `cancelled` (0: iş iptali görmeden bitti → `completed`) |
| Sinyalle öldürüldü (bekleme süresi doldu ya da sinyal yakalanmadı) | `cancelled`; mesaj "did not exit cleanly; the cancellation checkpoint may not have been written" der |
| Sıfırdan farklı başka bir kod | `failed` (`runtime`); mesaj "crashed during cancellation" der ve ardından betiğin kendi hatası gelir |

Betik bir hatayı `error` olayıyla (`detail.message`) bildirdiyse o metin işin
`error_message` alanına yazılır; genel "runtime error" cümlesi onun üzerine yazmaz.

## Devam ettirme

`supports_resume=True` olan her şablonun betiği `common.resume.prepare_resume(spec, reporter)`
çağırır ve sonucu `trainer.train(resume_from_checkpoint=...)`'e verir. Checkpoint
indirilemezse ya da bir Trainer checkpoint'i değilse (`trainer_state.json` yoksa) betik
sessizce sıfırdan eğitmek yerine **hata vererek durur**.
`backend/tests/test_template_script_contract.py` bu sözleşmeyi statik olarak denetler.

## Checkpoint metriği

`checkpoint.metric_value`, checkpoint'in **kendi adımında** ölçülen değerdir. O adımda
değerlendirme yapılmadıysa `null` olur; o ana kadarki en iyi değer yerine yazılmaz. Son
değerlendirme ayrıca `manifest.last_eval` içinde tutulur. Metriğin yönü (düşük olanın mı
daha iyi olduğu) `common.metric_semantics`'ten gelir; bu dosya backend'deki tek kaynağın
bir kopyasıdır (`make sync-metrics` günceller).

`Reporter.should_stop()` SIGTERM'i, `Reporter.poll_control()` ise platformda istenen bir
iptali bildirir. `PlatformCallback` ikisini de Trainer'a `control.should_training_stop`
ve `control.should_save` olarak iletir.

## Ağ

Eğitim konteyneri `akort_egress` ağında, ağ çıkışı kapalıysa `akort_isolated` ağında
koşar. Oradan yalnızca MinIO'ya, MLflow'a ve API'ye ulaşır; PostgreSQL ve kuyruk (Redis
protokolü) bu ağlarda bulunmaz. İş sırasında model indirmeye bilerek izin verilmesi
gerekir (`allow_model_download`) ve arayüz izin verildiğini gösterir. Konteyner root
olarak çalışmaz (uid 1000, `trainer`).

## En küçük örnek (düz PyTorch)

```python
from common.reporter import Reporter, ReporterConfig, load_config, EXIT_SUCCESS, EXIT_OOM

spec = load_config()
reporter = Reporter(ReporterConfig(artifact_prefix=spec["artifact_prefix"]))
reporter.stage("loading_model")
reporter.params(spec["config"])

try:
    for step in range(1, total_steps + 1):
        loss = train_one_step()
        reporter.metric("train/loss", loss, step=step)
        reporter.progress(step=step, epoch=step / steps_per_epoch, total_steps=total_steps)
        if reporter.should_stop():
            save_checkpoint(step)
            return 3
    reporter.stage("done")
    return EXIT_SUCCESS
finally:
    reporter.close()
```

## Hugging Face Trainer ile

```python
from common.callbacks import PlatformCallback

callback = PlatformCallback(
    reporter,
    artifact_prefix=spec["artifact_prefix"],
    total_steps=total_steps,
    metric_key="eval_loss",
    throughput_unit="tokens_per_sec",
    tokens_per_step=effective_batch * max_seq_length,
    sampler=build_sampler(...),            # periodic generation sampling
    sample_every_n_steps=config["sample_every_n_steps"],
)
trainer = Trainer(..., callbacks=[callback])
```

Gerisini `PlatformCallback` halleder: `logging_steps` adımlarında metrikler, ilerleme,
ETA ve hız; `save_steps` adımlarında bir checkpoint olayı ve MinIO'ya yükleme; SIGTERM
gelince temiz bir duruş; `sample_every_n_steps` adımlarında üretim örneklemesi.
