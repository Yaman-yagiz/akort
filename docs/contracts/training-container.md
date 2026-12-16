# Eğitim Konteyneri Sözleşmesi

Her training image bu sözleşmeye uyar. Sözleşmeyi elle yeniden yazmayın:
`training/common/reporter.py` (saf PyTorch) ve `training/common/callbacks.py`
(HuggingFace `Trainer`) bunu sizin için uygular.

## Girdi

**Mount:** `/workspace` (worker tarafından hazırlanır, konteyner `rw` erişir)

```
/workspace/config.json      platformun ürettiği, şema doğrulanmış config
/workspace/data/            dataset dosyaları + _splits.jsonl manifest'i
/workspace/output/          checkpoint ve artifact yazım dizini
/workspace/cache/hf         Hugging Face önbelleği (named volume)
/workspace/logs/            rotate edilen log parçaları
```

**Ortam değişkenleri:**

| Değişken | Açıklama |
|---|---|
| `RUN_ID` | `TrainingRun` kimliği |
| `JOB_ID` | `TrainingJob` kimliği |
| `MLFLOW_TRACKING_URI` | MLflow sunucusu |
| `MLFLOW_RUN_ID` | Önceden oluşturulmuş MLflow run |
| `PLATFORM_API_URL` | Olay bildirimi için backend adresi |
| `PLATFORM_JOB_TOKEN` | **Tek job'a özel, kısa ömürlü** Bearer token |
| `S3_ENDPOINT`, `S3_BUCKET`, `S3_BUCKET_DATASETS`, `S3_BUCKET_CACHE` | MinIO |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | MinIO kimlik bilgileri |
| `HF_HOME` | `/workspace/cache/hf` |
| `HF_TOKEN` | Yalnızca gerekliyse; **log'a yazılmaz** |

### `config.json` yapısı

```json
{
  "run_id": "uuid",
  "mlflow_run_id": "hex | null",
  "template": "llm-sft-lora",
  "config": { "...şablonun doğrulanmış parametreleri..." },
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

### `resume_from_checkpoint` ile `init_from_weights` farkı

İki alan **aynı şey değildir** ve aynı anda dolu gelmez:

| Alan | Ne yüklenir | Şablon | Adım sayacı |
|---|---|---|---|
| `resume_from_checkpoint` | Eğitim **durumu**: optimizer, scheduler, trainer state | Aynı şablon olmalı | Kaldığı yerden sürer |
| `init_from_weights` | Yalnızca **ağırlıklar** (LoRA adaptörü) | Farklı olabilir (SFT → DPO) | 0'dan başlar |

İkincisi istenip indirilemezse betik **hata atar**: sessizce sıfırdan
başlamak, kullanıcının zincirlediğini sandığı eğitimi baştan koşturmak
olurdu.

Adaptör `is_trainable=True` ile yüklenir; aksi halde dondurulmuş gelir
ve eğitim hiçbir şey öğrenmez — loss düşer gibi görünür, ağırlıklar
değişmez.

### `training_backend`: Hugging Face ya da Unsloth

İş oluşturulurken platform karar verir ve işin kaydına yazar
(`backend/app/services/training_backend.py`). Konteyner yalnızca okur:

- **`hf`:** Transformers `AutoModelForCausalLM`, bitsandbytes ve PEFT
  `get_peft_model`. Seçim sunmayan tüm şablonlar bu yoldadır.
- **`unsloth`:** yalnızca LLM LoRA şablonları (`llm-sft-lora`, `llm-orpo-lora`,
  `llm-continued-pretrain`). İş ayrı imajda koşar:
  `akort/training-<şablon>-unsloth:1`. Taban model Unsloth'un
  `FastLanguageModel`i ile yüklenir, LoRA onun `get_peft_model`iyle kurulur.
  - Gradient checkpointing Unsloth'undur; Trainer'ınki kapatılır.
  - TRL tercih eğiticileri `PatchDPOTrainer` ile yamanır.
  - Eğitim ortasındaki üretim örneklemesi `for_inference` / `for_training` arasında yapılır.

İki yolda **aynı** kalanlar:
- Tokenizer (`AutoTokenizer`; tokenizasyon önizlemesi geçerli) ve veri işleme.
- Olaylar, checkpoint'ler ve erken durdurma.
- Kaydedilen adaptörün biçimi (standart PEFT). Değerlendirme ve export imajları
  Unsloth adaptörünü değişmeden yükler.

Unsloth'a iki parametre zorla verilir:
- **`use_exact_model_name=True`:** katalogdaki model başka bir depoya
  (`unsloth/…-bnb-4bit`) yönlendirilmez.
- **`fix_tokenizer=False`:** Unsloth tokenizer'a dokunmaz.

Bu parametreleri tanımayan bir Unsloth sürümünde eğitim başlamaz.

Unsloth, `transformers`, `peft` ve `trl`'den **önce** import edilmelidir.
LLM betikleri bunu en üstteki `import common.backend_bootstrap` ile yapar.
Hangi arka ucun koştuğu `output/versions.json`'da yazar (`training_backend`,
`unsloth`, `unsloth_zoo`).

## Çıktı

| Kanal | Hedef |
|---|---|
| Metrik ve parametreler | MLflow (`MLFLOW_RUN_ID`) |
| İlerleme olayları | `POST {PLATFORM_API_URL}/internal/runs/{run_id}/events` (Bearer job token) |
| Log | stdout (worker yakalar) **ve** periyodik olarak MinIO'ya rotate edilir |
| Checkpoint | `/workspace/output/checkpoints/step-{n}/` + `manifest.json`, MinIO'ya yüklenir |
| Sürüm bilgisi | `/workspace/output/versions.json`, `/workspace/output/pip-freeze.txt` |

### Exit code

| Kod | Anlam | Platform davranışı |
|---|---|---|
| `0` | Başarı | `completed`, retention uygulanır, model versiyonu taslağı oluşur |
| `1` | Genel hata | `failed`, `error_code=runtime` |
| `2` | OOM | `failed`, `error_code=oom`, **bir kez** otomatik düşürülüp yeniden kuyruğa alınır |
| `3` | İptal (SIGTERM sonrası temiz çıkış) | `cancelled`, checkpoint korunur |

## İptal

Worker `SIGTERM` gönderir. Konteyner mevcut adımı bitirir, checkpoint yazar ve exit 3 ile
çıkar. 120 saniye içinde çıkmazsa `SIGKILL` uygulanır (`job_container_stop_grace_seconds`).

`SIGTERM` **yalnızca ana sürece** gider (`local-process` sağlayıcısında da; Docker `stop`
zaten PID 1'e gönderir). DataLoader işçileri ana sürecin sorumluluğundadır: eskiden sinyal
süreç grubuna gidiyor, işçiler ölüyor ve ana süreç iptal checkpoint'ini yazarken
`DataLoader worker ... killed by signal` ile çöküyordu. Süre dolarsa grubun tamamı
`SIGKILL` ile sonlandırılır.

İptal sonrası çıkış kodları GİZLENMEZ:

| Durum | Sonuç |
|---|---|
| exit 3 (ya da 0) | `cancelled` (0: iptal görülmeden bitti → `completed`) |
| Sinyalle ölüm (süre doldu / sinyal yakalanamadı) | `cancelled`, mesajda "temiz çıkış yapmadı, iptal checkpoint'i yazılmamış olabilir" |
| Diğer sıfır-dışı kod | `failed` (`runtime`), mesajda "iptal sırasında çöktü" + betiğin kendi hatası |

Betik `error` olayıyla bir hata bildirdiyse (`detail.message`), işin `error_message`
alanına o özgül metin yazılır; genel "çalışma zamanı hatası" cümlesi onu ezmez.

## Devam (resume)

`supports_resume=True` olan her şablonun betiği `common.resume.prepare_resume(spec,
reporter)` çağırır ve sonucu `trainer.train(resume_from_checkpoint=...)`a verir.
Checkpoint indirilemezse ya da bir Trainer checkpoint'i değilse (`trainer_state.json`
yok) betik DURUR; sessizce sıfırdan eğitmez. Sözleşme
`backend/tests/test_template_script_contract.py` ile statik olarak denetlenir.

## Checkpoint metriği

`checkpoint.metric_value`, checkpoint'in **kendi adımında** ölçülen değerdir. O adımda
değerlendirme yapılmadıysa `null`'dır ("şimdiye kadarki en iyi" yazılmaz); son
değerlendirme `manifest.last_eval` içinde ayrıca durur. Metrik yönü (düşük mü iyi)
`common.metric_semantics`ten gelir; bu dosya backend'deki tek kaynağın kopyasıdır
(`make sync-metrics`).

`Reporter.should_stop()` SIGTERM'i, `Reporter.poll_control()` ise platformdaki iptal
isteğini bildirir. `PlatformCallback` bunu `control.should_training_stop` ve
`control.should_save` olarak Trainer'a aktarır.

## Ağ

Eğitim konteyneri `akort_egress` ağında (ağ çıkışı kapalıysa `akort_isolated`) çalışır: yalnızca MinIO, MLflow ve API'ye erişir; Postgres ve Redis bu ağlarda yoktur.
Model indirme gerekiyorsa bu **bilinçli bir konfigürasyondur** ve UI'da gösterilir
(`allow_model_download`). Konteyner root olarak çalışmaz (uid 1000, `trainer`).

## Minimal örnek (saf PyTorch)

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

## HuggingFace Trainer ile

```python
from common.callbacks import PlatformCallback

callback = PlatformCallback(
    reporter,
    artifact_prefix=spec["artifact_prefix"],
    total_steps=total_steps,
    metric_key="eval_loss",
    throughput_unit="tokens_per_sec",
    tokens_per_step=effective_batch * max_seq_length,
    sampler=build_sampler(...),            # periyodik üretim örneklemesi
    sample_every_n_steps=config["sample_every_n_steps"],
)
trainer = Trainer(..., callbacks=[callback])
```

`PlatformCallback` şunları otomatik yapar: `logging_steps`'te metrik + ilerleme + ETA +
throughput, `save_steps`'te checkpoint olayı ve MinIO'ya yükleme, SIGTERM geldiğinde temiz
durdurma, `sample_every_n_steps`'te üretim örneklemesi.
