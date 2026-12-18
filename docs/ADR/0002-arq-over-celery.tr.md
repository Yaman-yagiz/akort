# ADR-0002: İş kuyruğu için Celery yerine arq

[English](0002-arq-over-celery.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Akort'un eğitim (tek GPU'da aynı anda tek koşu), veri seti doğrulama, dışa aktarım ve
dönemsel bakım için bir iş kuyruğuna ihtiyacı var. Backend baştan sona asenkrondur:
FastAPI, asenkron SQLAlchemy ve aioboto3.

## Karar

İşler Redis üzerinden arq ile yürür. Üç kuyruk vardır: `gpu` (eşzamanlılık 1), `cpu` ve
`maintenance`.

## Gerekçe

- arq doğrudan asenkron çalışır. Görevler `async def` fonksiyonlarıdır; API ile
  worker'lar aynı servis katmanını, aynı oturum yönetimini ve aynı S3 istemcisini
  kullanır. Celery'de bu kod ikiye bölünür ya da `asyncio.run()` köprüleriyle dolardı.
- Daha az parçası vardır. Celery bir broker, bir sonuç deposu, beat ve çoğu kurulumda
  Flower ister; arq için tek bir Redis bağlantısı ve tek bir worker süreci yeter.
- Tek satır, `max_jobs=1`, GPU kuyruğunun eşzamanlılığını 1'e sabitler. Tek GPU'lu bir
  kurulumda ürünün en önemli kısıtı budur.
- Dönemsel bakımı (sahipsiz nesne taraması, çöp toplama, heartbeat) arq'ın kendi `cron`'u
  yürütür; ayrı bir beat servisine gerek kalmaz.

## Sonuçlar

- Celery'nin daha geniş özellik seti (chord, canvas, hız sınırlama) bırakılır. Akort'un
  ihtiyaç duyduğu iş akışları basittir.
- arq'ın kendi gözlemlenebilirliği zayıftır. Kuyruk uzunluğunu, iş sürelerini ve sonuç
  sayaçlarını Akort'un kendi kodu Prometheus'a yazar; **Altyapı** sayfası bunları
  gösterir.
- Redis kalıcılığı (`appendonly yes`) açıktır. Kuyruk kaybolsa bile `queued` durumundaki
  işler veritabanında kalır ve yeniden başlatılabilir.
- GPU yuvalarının sayısı sonradan bir ayar oldu: `GPU_WORKER_MAX_JOBS` (varsayılan 1).
  Birden fazla yuva varsa hangi işin başlayacağına bellek defteri karar verir; DGX Spark
  profili 6 yuva kullanır ([ADR-0014](0014-single-machine-and-install-profiles.tr.md)).
- Redis sunucusunun yerini sonradan Valkey aldı: Redis'in aynı protokolü konuşan, BSD
  lisanslı çatalı. Compose servisinin adı hâlâ `redis` ve kod değişmedi.
