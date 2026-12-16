# ADR-0002: Kuyruk için Celery yerine arq

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Tek makinede, tek GPU'lu bir laboratuvarda iş kuyruğuna ihtiyaç var: eğitim (aynı anda
bir tane), veri doğrulama, export ve periyodik bakım. Backend baştan sona async
(FastAPI + SQLAlchemy async + aioboto3).

## Karar

Redis + **arq** kullanılır. Kuyruklar: `gpu` (concurrency 1), `cpu`, `maintenance`.

## Gerekçe

- **Async-native:** Görevler `async def`'tir; aynı servis katmanı, aynı session yönetimi
  ve aynı S3 istemcisi hem API'de hem worker'da kullanılır. Celery ile bu kod ikiye
  ayrılır veya `asyncio.run()` köprüleriyle kirlenir.
- **Daha az hareketli parça:** Celery'nin broker + result backend + beat + (çoğu kurulumda)
  Flower kombinasyonuna karşılık arq tek bir Redis bağlantısı ve tek bir worker process.
- **Eşzamanlılık kontrolü:** `max_jobs=1` tek satırda GPU kuyruğunun eşzamanlılığını 1'e
  sabitler — bu ürünün en kritik kısıtı.
- **Cron:** Periyodik bakım (orphan taraması, GC, heartbeat) arq'ın kendi `cron`'uyla
  çözülür; ayrı bir beat servisi gerekmez.

## Sonuçlar

- Celery'nin zengin ekosisteminden (chords, canvas, rate limiting) feragat edilir; bu
  ürünün ihtiyaç duyduğu iş akışları basittir.
- arq'ın gözlemlenebilirliği zayıftır; bu yüzden kuyruk uzunluğu, job süreleri ve sonuç
  sayaçları Prometheus'a kendi kodumuzdan yazılır ve Infrastructure ekranında gösterilir.
- Redis'in kalıcılığı (`appendonly yes`) açıktır; yine de kuyruk kaybı durumunda
  `queued` job'lar veritabanında durur ve yeniden tetiklenebilir.
