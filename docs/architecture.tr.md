# Mimari

[English](architecture.md)

Bu sayfa Akort'un kodunu değiştirenler için yazıldı. Bir kurulumun hangi servislerden
oluştuğunu, bir eğitim işinin bu servisler arasında nasıl ilerlediğini ve güvenlik
sınırlarının nerede olduğunu gösterir. Temel tercihlerin gerekçeleri
[mimari karar kayıtlarında](ADR/) anlatılır.

## Katmanlar

| Katman | Teknoloji | Görevi |
|---|---|---|
| Arayüz | Vite, React 18, TypeScript, Tailwind, TanStack Query, Zustand | Yalnızca API ile konuşur |
| API | FastAPI, Pydantic v2, SQLAlchemy 2.1 (async) | Doğrulama, yetkilendirme, orkestrasyon |
| Kuyruk | arq ile Valkey (Redis protokolü): `gpu`, `cpu`, `maintenance` | İş dağıtımı ve pub/sub |
| Worker'lar | `ComputeProvider` kullanan arq worker'ları | İş konteynerinin yaşam döngüsü, telemetri |
| İşler | İzin listesindeki imajlardan konteynerler (macOS'ta host süreçleri) | Gerçek eğitim, değerlendirme, dışa aktarım, indeksleme |
| Depolama | pgvector ile PostgreSQL 16, MinIO (S3) | Üst veri ve vektörler / büyük dosyalar |
| İzleme | Prometheus, Alertmanager, Grafana (`monitoring` profili); isteğe bağlı MLflow aynası ([ADR-0019](ADR/0019-optional-mlflow.tr.md)) | Metrikler, alarmlar, koşuların bir kopyası |

## Veri akışı

1. Arayüz yalnızca API ile konuşur. MinIO'ya, MLflow'a ya da kuyruğa hiçbir zaman
   doğrudan erişmez. Tek istisna, API'nin verdiği imzalı indirme bağlantısıdır
   (**presigned URL**).
2. API kullanıcıları, projeleri, veri setlerini, modelleri, işleri ve koşu üst verisini
   PostgreSQL'de tutar.
3. Büyük dosyalar (veri setleri, checkpoint'ler, dışa aktarımlar, log arşivleri) MinIO'da
   durur. **PostgreSQL'e ikili (binary) veri girmez.**
4. Eğitimi başlatmak için API bir `TrainingJob` oluşturur, yapılandırmayı doğrular,
   bellek ön kontrolünü çalıştırır ve işi `gpu` kuyruğuna koyar.
5. Bir GPU worker'ı işi alır ve şablonun imajını `ComputeProvider` üzerinden başlatır;
   konteynerin yaşam döngüsünü ve GPU telemetrisini `ComputeProvider` yönetir.
6. İş konteyneri metrikleri ve olayları API'ye bildirir, checkpoint'leri ve çıktıları
   MinIO'ya yazar, açıksa metrikleri MLflow'a da aktarır.
7. Worker işin durumunu API'ye bildirir.
8. Arayüz canlı logları, ilerlemeyi, metrikleri ve GPU telemetrisini server-sent events
   (SSE) ile alır.

`ComputeProvider` bir arayüzdür ve üç gerçeklemesi vardır: `local-docker`
(konteynerler), `local-process` (macOS'ta host süreçleri) ve `mock` (kayıtlı bir koşuyu
yeniden oynatır).

```
┌────────────┐   REST + SSE    ┌──────────┐
│  Browser   │ ───────────────►│ FastAPI  │
└────────────┘                 └────┬─────┘
       ▲  presigned URL             │
       │                            ├──► PostgreSQL  (source of truth)
       │                            ├──► Valkey (arq) ──► worker-gpu ──► job container
       └────────────────────────────┼──► MinIO                       │         │
                                    └──► MLflow (optional) ◄─────────┘         │
                                                    POST /internal/runs/.../events
```

## İş durum makinesi

```
queued → preparing → running → completed
                  ↘         ↘ failed
                   ↘         ↘ cancelled
                    ↘ failed (validation)
running → failed(oom) → queued      (automatic downscale, once)
* → orphaned                        (stale heartbeat)
```

Geçerli geçişler `app/services/job_state.py` içinde listelenir; başka bir geçiş
`InvalidStateTransition` hatası verir. Bir iş `orphaned` durumundan `queued` durumuna
yalnızca bir kullanıcı onu bir checkpoint'ten devam ettirdiğinde döner. Otomatik
küçültmenin neyi değiştirdiği [işletim el kitabında](operations.tr.md#eğitimin-belleği-yetmiyor)
anlatılır.

## Model versiyonu durum makinesi

```
draft → validated → promoted → archived
  ↑         ↓           ↓
  └─────────┘      (gold set gate)
archived → draft
```

Bir modelin en fazla bir `promoted` versiyonu olur; yeni bir versiyonu terfi ettirmek
öncekini arşivler. Terfi, gold set kapısından geçmek zorundadır (uygulama içi kılavuzda
Değerlendirme bölümüne bakın).

## Kuyruklar

| Kuyruk | Worker | İçerik | Eşzamanlılık |
|---|---|---|---|
| `gpu` | worker-gpu | Eğitim, değerlendirme, VRAM gerektiren dışa aktarımlar | `GPU_WORKER_MAX_JOBS` (varsayılan 1, `spark` profilinde 6) |
| `cpu` | worker-cpu | Veri doğrulama, ses analizi, GGUF/adaptör dışa aktarımları, temizlik | 4 |
| `maintenance` | worker-cpu (cron) | Bağlantısı kopan işlerin taranması, checkpoint temizliği, yarım kalmış çok parçalı yüklemeler | — |

Tek GPU yuvası varsa ikinci GPU işi kuyrukta bekler. Daha fazla yuva varsa, konteyner
başlatan her iş önce **bellek defterinden** (`services/admission.py`,
`memory_reservations`) kendisi için tahmin edilen belleği ister. Sığan işler yan yana
koşar, diğerleri bekler. `merged-safetensors` ve `vllm-ready` dışa aktarımları VRAM
gerektirir ve `gpu` kuyruğuna gider.

### GPU kartları

Heartbeat, NVIDIA kartlarının envanterini `compute_nodes.meta_json["devices"]` alanına
yazar (`services/gpu_devices.py`). Her iş tek bir kartta koşar. Eğitim ve çıkarım
oturumları **Otomatik** ya da belirli bir kart (`device_index`) ister; değerlendirme,
dışa aktarım ve RAG işleri otomatik yerleştirilir. Defter her kart için ayrı bir bütçe
tutar ve Otomatik bir iş, sığdığı en boş karta gider. Bir konteyner yalnızca kendi
kartını görür (`DeviceRequest(device_ids=[UUID])`, içeride `cuda:0`). Bir işi birden
fazla karta bölmek ya da farklı makinelerdeki kartları birleştirmek kapsam dışıdır
([ADR-0018](ADR/0018-gpu-selection-within-a-machine.tr.md)).

## Dayanıklılık

- Worker'lar `ComputeNode.last_heartbeat_at` alanını 15 saniyede bir yazar.
- API, açılışta ve dakikada bir, heartbeat'i 90 saniyeden eski olan `running` ve
  `preparing` işlerini `orphaned` olarak işaretler ve onları son checkpoint'ten devam
  ettirmeyi önerir.
- Her servis `restart: unless-stopped` ile çalışır.
- Nesne deposuna yüklemeler ve indirmeler üstel bekleme (exponential backoff) ile yeniden
  denenir. Büyük dosyalar çok parçalı (multipart) yüklenir; yarım kalan parçalar her gün
  temizlenir.
- Async veritabanı motoru ve kuyruk bağlantıları çalışan olay döngüsüne (event loop)
  bağlıdır; bu sayede API, worker'lar ve test sunucusu aynı süreci güvenle paylaşabilir.

## Gözlemlenebilirlik

- `structlog` ile JSON loglar. Her satır `request_id` taşır; biliniyorsa `job_id` ve
  `user_id` da eklenir. Bir redaksiyon filtresi bilinen sır adlarını ve yapılandırmadaki
  sır değerlerini maskeler; konteyner log satırlarında da.
- `/metrics`: HTTP metrikleri, kuyruk uzunlukları, iş süreleri ve sonuçları, GPU
  telemetrisi, disk ve checkpoint alanı.
- GPU telemetrisi worker'daki `pynvml`'den gelir. API onu saklar; telemetri hem
  Prometheus'a hem arayüze akar. Ayrı bir exporter konteyneri yoktur.
- `/health` (canlılık) ve `/health/ready` (veritabanı, kuyruk, nesne deposu ve açıksa
  MLflow).

## Güvenlik sınırları

- Docker soketi yalnızca `docker-proxy` konteynerine (salt okunur) bağlanır. Worker'lar
  Docker'a onun üzerinden erişir (`DOCKER_HOST=tcp://docker-proxy:2375`) ve yalnızca
  konteynerleri, imajları, ağları, volume'ları ve sistem bilgisini görür; exec, build,
  swarm ve system çağrıları kapalıdır. API konteyneri Docker'a hiç erişemez.
- Bir işin çalıştırabileceği imajlar, şablon kayıt defterinden (`app/templates/`)
  üretilen sabit bir izin listesidir; `LocalDockerProvider.launch()` bunu denetler.
- İş konteynerleri `akort_egress` ağında, internet erişimi kapalıysa `internal` ağ olan
  `akort_isolated` üzerinde koşar. İki ağda da yalnızca MinIO, MLflow ve API bulunur;
  PostgreSQL ya da kuyruk hiçbir zaman bulunmaz. Her konteyner yalnızca kendi işi için
  geçerli bir `PLATFORM_JOB_TOKEN` taşır.
- Her konteynerin canlı bir gözetmeni vardır (`workers/supervision.py`). Gözetmen iptal
  edilirse (zaman aşımı, worker'ın kapanması) konteyner durdurulur. Worker'ı çöktüğü için
  kirası (lease) dolan konteynerleri bir dakika içinde worker'lardan herhangi biri
  durdurur.
- Kuyruk parola ister; arq iş kayıtları pickle değil JSON'dur.
- Yetkiler ([ADR-0017](ADR/0017-rbac.tr.md)): her route `Allow("resource:action")` ile
  yetkisini bildirir. Yetki bildirmeyen route kapalıdır (`route_permission_missing`); bir
  test bütün route'ları listeleyerek bunu zorunlu kılar. Proje erişimine o projedeki
  etkin yetki (küresel roller artı üyelik rolü) karar verir. Reddedilen istekler denetim
  kaydına `permission.denied` olarak yazılır. Arşivlenmiş projeler salt okunurdur.
- Yıkıcı işlemler, kaynağın adının yazılmasını ve silme yetkisini ister.
- Denetim kaydına yalnızca ekleme yapılır; güncelleme ya da silme endpoint'i yoktur.

Bütün korumaların ve bilinçli olarak dışarıda bırakılanların listesi
[Güvenlik modeli ve bilinen sınırlar](security.tr.md) sayfasındadır.
