# Olay sözleşmesi

[English](events.md)

Eğitim konteyneri ilerlemesini `POST /internal/runs/{run_id}/events` ile, birden fazla
olayı birlikte göndermek için `/events/batch` ile bildirir. Kimlik doğrulaması işe özel
`PLATFORM_JOB_TOKEN` ile yapılır; bu token yalnızca kendi `run_id` değerine yazabilir.
Bu olayları sizin yerinize gönderen yardımcılar
[eğitim konteyneri sözleşmesinde](training-container.tr.md) anlatılır.

## Türler

```json
{"type": "progress", "step": 120, "epoch": 0.8, "total_steps": 500,
 "eta_seconds": 940,
 "throughput": {"steps_per_sec": 1.42, "tokens_per_sec": 1450,
                "measured_steps": 120, "measured_seconds": 84.5,
                "steps_per_sec_recent": 1.61, "tokens_per_sec_recent": 1648,
                "recent_window_steps": 5}}

{"type": "metric", "step": 120, "key": "train/loss", "value": 1.234}

{"type": "final_metrics", "step": 150, "best_step": 100,
 "metrics": {"eval/loss": 0.79, "eval/f1_macro": 0.88}}

{"type": "checkpoint", "step": 120, "path": "checkpoints/step-120",
 "metric_key": "eval/loss", "metric_value": 0.81, "size_bytes": 134217728}

{"type": "sample_generation", "step": 120, "artifact_key": "samples/step-120.jsonl",
 "count": 3}

{"type": "stage", "stage": "loading_model | tokenizing | preprocessing | training | evaluating | saving | done"}

{"type": "warning", "code": "high_vram_pressure", "detail": {}}

{"type": "error", "code": "oom | data_error | runtime", "detail": {}}

{"type": "log", "level": "INFO | WARNING | ERROR", "message": "..."}

{"type": "telemetry", "vram_used_mb": 4120, "vram_total_mb": 8188,
 "utilization": 92.0, "temperature_c": 67.0, "power_watts": 112.0,
 "throttling": false, "host_ram_used_mb": 9100, "host_ram_total_mb": 16384}

{"type": "heartbeat"}
```

## İşleme kuralları

| Tür | Backend'in yaptığı |
|---|---|
| `progress` | `TrainingRun.current_step/epoch/eta/throughput` güncellenir. `throughput` içindeki soneksiz anahtarlar (`steps_per_sec`, `tokens_per_sec`, …) bu sürecin kendi koştuğu adımlar üzerinden bir **ortalamadır**; `*_recent` anahtarları son log penceresini kapsar. ETA ortalamadan hesaplanır. |
| `metric` | Bir `TrainingMetric` satırı yazılır; `final_metrics_json` güncellenir |
| `final_metrics` | **Kaydedilen modelin** ölçümü; eğitimin sonunda en iyi checkpoint geri yüklendiyse (`best_step` ≠ `step`) son adımın ölçümünden farklıdır. Yalnızca `final_metrics_json` (özet, birincil metrik) güncellenir; zaman serisine nokta eklenmez, böylece grafik her adımın kendi ölçümünü göstermeye devam eder. |
| `checkpoint` | Bir `Checkpoint` satırı; en iyi checkpoint yeniden hesaplanır |
| `sample_generation` | Bir `Artifact(type="samples")` kaydı |
| `stage` | `TrainingJob.stage` güncellenir (yalnızca geçerli aşamalar) |
| `warning` / `error` | Loglanır; `error`, işin `error_code`/`error_message` alanlarını doldurur |
| `log` | `TrainingLog` (son N satır); logun tamamı MinIO'ya arşivlenir |
| `telemetry` | Bir `GpuTelemetry` satırı; `peak_vram_mb` güncellenir |
| `heartbeat` | `last_heartbeat_at` yenilenir (bağlantısı kopan işleri bulmak için) |

Her olay `last_heartbeat_at` alanını yeniler. `log`, `telemetry`, `heartbeat` ve `metric`
dışındaki olaylar, işin denetim izi olan `JobEvent` zaman çizelgesine de yazılır.

`GET /runs/{run_id}/metrics` her seri için adım başına **tek** nokta döndürür: o adımdaki
ilk ölçüm. Eski eğitim betikleri son adımda ikinci bir nokta yazıyordu (en iyi
checkpoint'in yeniden ölçümü); bu nokta grafiğe girmez, değeri koşunun özetindedir.

Bütün olaylar Redis pub/sub ile `run:{run_id}:events` kanalına yayımlanır. Arayüz
bunları `GET /api/v1/runs/{run_id}/stream` (server-sent events) üzerinden alır.

## Sırların gizlenmesi

Olay gövdesindeki metin alanları backend'de bir redaksiyon filtresinden geçer; filtre
bilinen sır değerlerini (token'lar, parolalar, anahtarlar) maskeler. Konteynerin içinde
`redact()` aynı işi stdout için yapar.

## İptal denetimi

Konteyner, iptal istenip istenmediğini `GET /internal/runs/{run_id}/control` ile
sorabilir:

```json
{"cancel_requested": true, "status": "running"}
```

Bu, SIGTERM'e ek bir güvenlik ağıdır. `PlatformCallback` her 25 adımda bir sorar.
