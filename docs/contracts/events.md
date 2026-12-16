# Olay (Event) Sözleşmesi

Eğitim konteyneri ilerlemeyi `POST /internal/runs/{run_id}/events` (veya toplu hâlde
`/events/batch`) ile bildirir. Kimlik doğrulama: job'a özel `PLATFORM_JOB_TOKEN`.
Token yalnızca kendi `run_id`'sine yazabilir.

## Tipler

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

| Tip | Backend davranışı |
|---|---|
| `progress` | `TrainingRun.current_step/epoch/eta/throughput` güncellenir. `throughput`ta etiketsiz anahtarlar (`steps_per_sec`, `tokens_per_sec`...) bu sürecin kendi koştuğu adımlar üzerinden **ortalamadır**; `*_recent` son log penceresidir. ETA ortalamadan hesaplanır. |
| `metric` | `TrainingMetric` satırı yazılır; `final_metrics_json` güncellenir |
| `final_metrics` | Eğitim sonunda en iyi checkpoint geri yüklendiyse (`best_step` ≠ `step`) **kaydedilen modelin** ölçümü. Yalnızca `final_metrics_json` (özet, birincil metrik) güncellenir; zaman serisine nokta eklenmez. Grafik her adımın kendi ölçümünü gösterir. |
| `checkpoint` | `Checkpoint` satırı; en iyi checkpoint yeniden hesaplanır |
| `sample_generation` | `Artifact(type="samples")` kaydı |
| `stage` | `TrainingJob.stage` güncellenir (yalnızca geçerli aşamalar) |
| `warning` / `error` | Loglanır; `error` job'ın `error_code`/`error_message` alanlarını doldurur |
| `log` | `TrainingLog` (son N satır); tamamı MinIO'ya arşivlenir |
| `telemetry` | `GpuTelemetry` satırı; `peak_vram_mb` güncellenir |
| `heartbeat` | `last_heartbeat_at` tazelenir (orphan tespiti için) |

Her olay `last_heartbeat_at`'i tazeler. `log`, `telemetry`, `heartbeat` ve `metric` dışındaki
olaylar ayrıca `JobEvent` zaman çizelgesine yazılır (audit).

`GET /runs/{run_id}/metrics` seri başına adım başına **tek** nokta döner (aynı adımdaki ilk
ölçüm). Eski koşucuların son adıma yazdığı ikinci nokta (en iyi checkpoint'in yeniden
ölçümü) böylece grafiğe girmez; o değer koşunun özetindedir.

Tüm olaylar Redis pub/sub ile `run:{run_id}:events` kanalına yayınlanır; frontend bunları
`GET /api/v1/runs/{run_id}/stream` (SSE) üzerinden alır.

## Sır redaksiyonu

Olay gövdesindeki metin alanları backend'de redaksiyon filtresinden geçer: bilinen sır
değerleri (token, parola, anahtar) maskelenir. Konteyner tarafında da `redact()` aynı işi
stdout için yapar.

## İptal kontrolü

Konteyner `GET /internal/runs/{run_id}/control` ile iptal isteğini sorabilir:

```json
{"cancel_requested": true, "status": "running"}
```

Bu, SIGTERM'e ek bir güvenlik ağıdır; `PlatformCallback` her 25 adımda bir sorar.
