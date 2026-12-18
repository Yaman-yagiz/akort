# NVIDIA DGX Spark — Kurulum ve Doğrulama Rehberi

[English](dgx-spark.md)

> **Durum (2026-10-16):** Platform bir DGX Spark'ta kurulup ekipçe kullanıldı.
> §8'deki kontrol listesinin büyük kısmı 2026-10-13/14'te gerçek makinede geçti
> (hangi adımların doğrulandığı ve açık kalanlar §8'in başındaki durum notunda);
> saf TRL/vLLM kıyası [benchmarks.tr.md](../benchmarks.tr.md)'dedir. 2026-10-14'ten beri GPU
> kuyruğu 6 yuvalıdır ve **bellek defteri** işleri bellek bütçesine göre yan yana
> koşturur (§4). Rehberin ilk sürümü (2026-09-26) yalnızca kod, birim testleri,
> `docker compose config` ve kayıt defteri sorgularıyla doğrulanmıştı. Yeni bir
> Spark kurulumunda §8 yine sırayla uygulanır; kırmızı çıkan adımda durup
> raporlayın. §10 kodda varsayım olarak duran noktaları listeler.
>
> Önce `nvidia-linux.tr.md`'yi okuyun: `local-docker` yolunun (Docker-out-
> of-Docker, soket grubu, iş dizini, HF önbelleği, MinIO) tüm mekaniği
> oradadır ve Spark'ta aynen geçerlidir. Bu belge yalnızca Spark'a özgü olanı
> anlatır.

---

## 1. Özet karar

**Docker mantıklı mı? → Koşullu evet.** Docker, NVIDIA'nın DGX Spark için
onayladığı yoldur: DGX OS'te Docker + NVIDIA Container Toolkit ön kuruludur,
NGC PyTorch/vLLM imajları arm64'tür ve resmî fine-tune playbook'u NGC
konteyneri + pip ile çalışır. Kontrol düzlemi imajlarının tamamının arm64
karşılığı var (manifest ile denetlendi).

Bu sürümde karşılanan koşullar:

| Kod | Engel | Durum |
|---|---|---|
| S1 | Eğitim tabanı yalnızca amd64 (`pytorch/pytorch`), `bitsandbytes==0.45.0`'ın aarch64 tekerleği yok | ✅ `make build-training-spark`: NGC `pytorch:25.11-py3` + `requirements-train-ngc.txt` (bnb 0.50.2) |
| S2 | vLLM export tabanı amd64, `gpu_memory_utilization=0.85` sabit | ✅ `vllm/vllm-openai:v0.28.0` (amd64 + arm64; devreye alma kılavuzunun sürümü); oran üst sınır (0.5) ile boş bellekten **hesaplanır** |
| S3 | GB10'da NVML bellek "Not Supported" → ajan GPU'yu kaybeder, telemetri `None` | ✅ alan başına deneme + birleşik bellek yedeği (ajan + worker + düğüm kaydı) |
| S4 | Birleşik bellekte OOM = host kilitlenmesi | ✅ süreç başına CUDA tavanı + CPU işlerine cgroup sınırı; earlyoom elle (§4) |
| S5 | `max_vram_mb le=80_000` (her iş 422), profil 128×1024 MB | ✅ sınır ayardan (1 TiB); profil 124 542 MiB (MemTotal, DGX OS 7.6) |
| S6 | Eğitim + GGUF/RAG aynı havuzu eşzamanlı kullanır | ✅ **tek şerit + bellek defteri**: konteyner başlatan her iş GPU kuyruğundan geçer (`UNIFIED_MEMORY_SINGLE_LANE`); kuyruk 6 yuvalıdır (`GPU_WORKER_MAX_JOBS=6`) ve her iş tahmini belleği bütçeye sığıyorsa başlar, sığmıyorsa bekler (`services/admission.py`, 2026-10-14); ayrıca başlatma kapısı (MemAvailable eşiği) |
| M6 | Ön-uçuş ve Donanım sayfası farklı kapasite kullanır | ✅ tek kaynak: ölçülen bellek × tek oran (birleşik 0.75) |

**Alternatifler:** host üzerinde `local-process` Spark'ta daha hızlı ayağa
kalkar ama izolasyon ve imaj bazlı tekrarlanabilirlik kaybolur ve aynı
birleşik bellek sorunlarını taşır → yalnızca geliştirme. k3s/Kubernetes
1–2 Spark için gereksiz karmaşık (sağlayıcı yok; GB10'da device-plugin / DRA
sürücüsünde NVML sorunları raporlu).

---

## 2. Mimari: ofis sunucusu, her şey tek Spark'ta

Platform bir ekibin kendi sunucusunda eğitim, kıyaslama, geliştirme ve dışa
aktarım için kullanılır ([ADR-0014](../ADR/0014-ofis-ici-tek-makine-ve-kurulum-profilleri.md)).
Hedef düzen tek Spark'tır: kurulum profili `spark` (`./run.sh --spark`).

```
 Ekip (ofis ağı) ──HTTPS──> [ Spark : DGX OS 7.x, Docker + NVIDIA CTK ]
   :443 web (API /api/ altından)  ·  :9443 S3 API vekili (imzalı indirme)
   :8080 yalnızca https'e yönlendirir; kurum içi CA (make certs)
                          │  api · worker-gpu / worker-cpu → docker-proxy (docker.sock, salt okunur)
                          │  postgres(pgvector) · redis · minio · mlflow   (127.0.0.1)
                          │  earlyoom (host) · host ajanı (docker0 + token)
                          └─ eğitim/değerlendirme/dışa aktarım/RAG konteynerleri
                               (NGC arm64 taban) — TEK ŞERİTTE (GPU kuyruğu, 6 yuva);
                               bellek defterine sığanlar yan yana, gerisi bekler
                               iş dizini: workspaces volume'unun koşu alt dizini
                               HF önbelleği: paylaşılan volume (/cache/hf)
                               süreç başına CUDA tavanı (0.75; çok yuvada işin
                               kendi ayırmasının 1,3 katı, hangisi küçükse)
 Bellek (124 542 MiB ölçülen): işletim sistemi payı 12 288 MB + platform tabanı
 8 192 MB düşülür; kalan ~104 062 MB işlerin ve oturumların ortak bütçesidir.
 Disk (4 TB önerilir): /srv/akort/{s3,hf-cache,workspaces,postgres}
 (.env: AKORT_DATA_DIR); yedekler DIŞARIDA (NAS/USB).
```

Ofis ağına yalnızca web konteyneri (nginx) açılır: arayüz 443, S3 API vekili 9443,
8080 yalnızca yönlendirir. MinIO'nun düz portu (9000), MLflow, MinIO konsolu,
Prometheus, Alertmanager ve Grafana yalnızca `127.0.0.1`'dedir; SSH tüneliyle erişilir. Ekip
bilgisayarlarına kurum içi CA bir kez eklenir ([install.tr.md](../install.tr.md#tls)).

**MLflow (2026-10-17'den beri kapalı):** isteğe bağlı ayna ([ADR-0019](../ADR/0019-mlflow-istege-bagli.md)); `.env`'de `MLFLOW_TRACKING_URI=` boş. Açmak: `http://mlflow:5000` yazıp `./scripts/compose.sh up -d`. Geçmiş run'lar Postgres'te durur.

**İzleme (2026-10-17'den beri açık):** `.env`'de `COMPOSE_PROFILES=monitoring` ve
`ALERT_WEBHOOK_TOKEN` var. Prometheus API'yi kazır, dört alarm kuralını değerlendirir.
Alertmanager tetiklenen alarmı platforma iletir, platform onu `alert.firing` /
`alert.resolved` webhook olayı olarak dağıtır. Bildirim almak için **Ayarlar → Webhooklar**'da
bu olaylara abone, kapsamı boş bir webhook eklenmelidir
(uygulama içi kılavuz, *Çıkarım*).

**Alternatif (gerekirse): kontrol düzlemi ayrı makinede.** Spark'ta bir bellek
kilitlenmesinin veritabanını ve kuyruğu da düşürmesi kabul edilemezse Postgres, Redis,
MinIO, MLflow ve web ayrı bir x86 makineye taşınır; Spark yalnızca GPU worker'ı olur.
Bunun için yalnızca worker servislerini içeren bir compose dosyası
(`infra/docker-compose.worker.yml`) ve servislerin ağdan TLS + kimlikle erişilebilir
olması gerekir. Bu sürümde **yoktur**. Ofis kullanımında tek şerit, bellek defteri (§4) ve
earlyoom bu riski yönetir.

**Geliştirme amaçlı çıkarım (bu sürümde var):** Çıkarım sayfasından açılan oturum
(vLLM, `akort/inference-vllm:1`) eğitimle aynı havuzu paylaşır. Oturum bellek payını
(`gpu_memory_utilization`; birleşik bellekte KV cache ihtiyaç kadar) tutar ve bu pay
bellek defterinin bütçesinden düşer: yeni oturum, koşan işlerin ayırmalarıyla birlikte
bütçeye sığmıyorsa `memory_budget_full` ile reddedilir. Oturum açıkken başlayan işlerin
CUDA tavanı `1 − pay − 0,05`'i aşamaz; kalan pay 0,15'ten azsa iş nedeniyle reddedilir.
Oturumların toplam payı birleşik bellekte defter etkinken 0,8'i (tek yuvada 0,5'i)
aşamaz. Oturum TTL sonunda kendiliğinden kapanır. Kurumlara servis (ayrı vLLM servisi, earlyoom, port 8000 düzeni) bu kapsamın
dışındadır (ADR-0014).

---

## 3. Donanım gerçekleri (kaynaklı, özet)

| Konu | Değer |
|---|---|
| CPU | 20 çekirdek Arm (10× Cortex-X925 + 10× Cortex-A725), **aarch64** |
| GPU | Blackwell GB10, compute capability **12.1 (sm_121)** |
| Bellek | 128 GB LPDDR5X **birleşik**, 273 GB/s; işletim sisteminin gördüğü ~**119.7 GiB** |
| Yazılım | DGX OS 7.x, sürücü 580.x, CUDA 13.0 (`cat /etc/os-release`, `nvidia-smi` ile doğrulanmalı) |
| NVML | `nvidia-smi` "Memory-Usage: **Not Supported**"; `nvmlDeviceGetMemoryInfo` → NotSupported; süreç başına GPU belleği listelenir |
| `cudaMemGetInfo` | "free" = MemFree; sayfa önbelleğini kullanılmış sayar → olduğundan düşük |
| OOM | `cudaMalloc` sürücüde yer kalmayana dek başarır; cgroup (`docker --memory`) CUDA'yı **sınırlamaz**; host kilitlenip güç döngüsü isteyebilir |
| sm_120 → sm_121 | 12.0 ikilileri sm_121 ile uyumlu; NGC `TORCH_CUDA_ARCH_LIST` "… 12.0+PTX" |
| Disk | 1 TB ya da 4 TB NVMe — **1 TB bu platform için dar** |

İmajlar: `nvcr.io/nvidia/pytorch:25.11-py3` (CUDA 13.0.2, PyTorch 2.10.0a0, Python 3.12;
NVIDIA'nın Spark "Fine-Tune with PyTorch" playbook'unun etiketi, DGX OS 7.5'in CUDA
13.0.2'siyle aynı) ve `vllm/vllm-openai:v0.28.0` (DGX Spark devreye alma kılavuzunun
sabitlediği motor sürümü). İkisi de linux/amd64 + linux/arm64 yayınlanır (manifest ile
denetlendi). Boyutları ilk çekimde `docker system df` ile kaydedin.

---

## 4. Birleşik bellek ve makine donması — AÇIK UYARI

> **Spark'ta belleği taşıran bir iş Python `OutOfMemoryError` üretmek yerine
> makinenin tamamını dondurabilir.** SSH dahil her şey yanıt vermez; tek çıkış
> güç döngüsüdür. Kontrol düzlemi aynı kutuda olduğu için (§2) veritabanı, kuyruk ve
> çalışan diğer işler de düşer.

Neden: GPU ve CPU aynı ~119.7 GiB'i paylaşır. `cudaMalloc` sürücüde yer
kalmayana dek başarır, cgroup (`docker --memory`, `MemoryMax`) CUDA
tahsisini saymaz; konteynerin `OOMKilled` bayrağı tetiklenmez ve platformun
OOM tespiti / otomatik düşürme döngüsü çalışmaz. vLLM'in varsayılan
`gpu_memory_utilization`'ı işletim sistemine pay bırakmaz.

Platformun uyguladığı korumalar (Spark overlay'i açar; `.env`'de aynı adla
verilen değer kazanır):

| Koruma | Ayar (Spark varsayılanı) | Etkisi |
|---|---|---|
| Süreç başına CUDA tavanı | `TRAINING_CUDA_MEMORY_FRACTION=0.75` | Her eğitim/değerlendirme/RAG/export süreci model yüklenmeden önce `torch.cuda.set_per_process_memory_fraction(0.75)` uygular (`training/common/memory_guard.py`). Aşım → `OutOfMemoryError` → exit 2 → iş `oom`, otomatik düşürme denenir |
| vLLM oranı | `VLLM_GPU_MEMORY_UTILIZATION=0.5` (üst sınır) + `TRAINING_HOST_MEMORY_RESERVE_MB=12288` | vllm-ready doğrulaması `min(0.5, CUDA tavanı, (MemAvailable − 12 GB) / MemTotal)` ister; yer yoksa başlamaz, açık hata verir |
| Başlatma kapısı | `TRAINING_MIN_MEM_AVAILABLE_MB=16384`, `TRAINING_MEMORY_WAIT_SECONDS=900` | Host'ta 16 GB boş bellek yoksa konteyner başlatılmaz; en fazla 15 dk beklenir, sonra iş nedeniyle `failed` |
| CPU işlerine cgroup sınırı | `TRAINING_CPU_JOB_MEMORY_LIMIT_MB=49152` | GPU istemeyen işler (GGUF dönüşümü tam modeli CPU belleğinde fp16 yükler, RAG gömmeleri) 48 GB'ı aşarsa konteyner `OOMKilled` olur, host kilitlenmez. Otomatik host RAM sınırının (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`, ayrık GPU'da her işe) yerine geçer; GPU işlerine birleşik bellekte cgroup sınırı konmaz |
| `cpu` kuyruğunda tek iş | `CPU_WORKER_MAX_JOBS=1` | İki GGUF dönüşümü aynı havuzu tüketmez |
| **Tek şerit** | `UNIFIED_MEMORY_SINGLE_LANE=true` | Konteyner başlatan her iş (eğitim, değerlendirme, dışa aktarım, RAG) GPU kuyruğuna gider; CPU kuyruğu defterin dışında havuzu tüketemez. Eskiden eğitim (0.75 × bellek) ile CPU kuyruğundaki GGUF dönüşümü (48 GB) aynı anda başlayabiliyor, toplamları (~140 GB) makineyi aşıyordu. Her tavan tek başına sığar (tavan + 12 GB pay ≤ 124 542 MiB) |
| **Bellek defteri** (2026-10-14) | `GPU_WORKER_MAX_JOBS=6`, `ADMISSION_PLATFORM_BASE_MB=8192` | GPU kuyruğunda en fazla 6 iş; her iş başlamadan tahmini × 1,1 kadar bellek ayırır. Koşan ayırmalar + açık oturum payları + yeni ayırma bütçeyi (124 542 − 12 288 − 8 192 = 104 062 MB) aşıyorsa iş **Bellek bekliyor** aşamasında bekler, yer açılınca kendiliğinden başlar; bütçeye hiç sığmayan iş beklemez, nedeniyle reddedilir. Her işin CUDA tavanı kendi ayırmasının 1,3 katıdır (0.75'i aşmaz): tahminini aşan iş yalnızca kendisi OOM ile düşer. |
| Ön-uçuş kapasitesi | ölçülen MemTotal × 0.75 | Tahmini ~90 GB'ı aşan konfigürasyon kuyruğa alınmaz; Donanım sayfasıyla aynı sayı |

**Tavanın sınırları (bilinçli):** yalnızca torch'un ayırıcısını kapsar.
cuBLAS/cuDNN çalışma alanları, NCCL, torch dışı kütüphaneler ve vLLM'in ayrı
motor süreci dışarıda kalır; bu yüzden oran %100'e yakın seçilmez. Tavan bir
**emniyet kemeridir**, bellek bütçesi değildir.

Host tarafında ayrıca (platform bunu yapamaz, elle kurulur):

```bash
sudo apt install earlyoom
# MemAvailable %5'in altına düşünce en büyük süreci öldür (kilitlenmeden önce)
echo 'EARLYOOM_ARGS="-m 5 -s 100 -r 60 --avoid ^(sshd|systemd|dockerd|containerd)$ --prefer ^(python|python3)$"' \
  | sudo tee /etc/default/earlyoom
sudo systemctl enable --now earlyoom
```

İşletim notları:
- Büyük model yüklemeden önce sayfa önbelleği `cudaMemGetInfo`'yu düşük
  gösterir; NVIDIA playbook'ları gerektiğinde `sync; echo 3 | sudo tee
  /proc/sys/vm/drop_caches` önerir. Kalıcı çözüm değildir.
- İlk denemelerde `max_steps` küçük ve model ≤ 8B olsun; tavanı düşürerek
  (`TRAINING_CUDA_MEMORY_FRACTION=0.2`) OOM yolunun **kilitlenmeden** exit 2
  verdiğini görmeden büyük modele geçmeyin (§8 adım 10 ve 20).

---

## 5. Adım adım kurulum (ofis sunucusu, §2)

### 5.1 Sistem

```bash
cat /etc/os-release; uname -m                       # DGX OS (Ubuntu 24.04 tabanlı), aarch64
nvidia-smi                                          # 580.x, "Memory-Usage: Not Supported" beklenir
docker version --format '{{.Server.Version}} {{.Server.APIVersion}}'   # Engine >= 26 (API >= 1.45)
docker info | grep -i -A3 runtime                   # nvidia runtime tanımlı
df -h / /var/lib/docker                             # 4 TB önerilir
sudo usermod -aG docker "$USER"                     # oturumu yenileyin
```

earlyoom'u §4'teki gibi kurun. Swap: `swapon --show` (DGX OS varsayılanını
kaydedin; birleşik bellekte swap kilitlenmeyi geciktirir ama önlemez).

### 5.2 Depo ve `.env`

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
./scripts/init_env.sh --profile spark [--host spark-01.ofis.lan]
```

Betik `.env`'i üretir (`./run.sh --spark` de ilk çalıştırmada aynısını yapar):

- `AKORT_PROFILE=spark`, `COMPUTE_PROVIDER=local-docker`, `DOCKER_GID`.
- `SECRET_KEY`, Postgres/MinIO/Grafana parolaları, `HOST_AGENT_TOKEN`,
  `ALERT_WEBHOOK_TOKEN` ve ilk yönetici parolası **rastgele**. Yönetici parolası bir kez ekrana yazılır.
- Ofis ağına açılış: `AKORT_LAN_BIND=0.0.0.0`, `AKORT_TLS=1`,
  `S3_PUBLIC_ENDPOINT=https://<sunucu>:9443`, `CORS_ORIGINS=https://<sunucu>`,
  `ENVIRONMENT=prod`. İlk başlatmada `volumes/tls/` altında CA ve sunucu sertifikası
  üretilir. `REDIS_PASSWORD` da rastgele.
  Varsayılan ya da zayıf bir sırla uygulama açılmaz.
- `SEED_DEMO_USERS=false`: bilinen parolalı demo hesaplar yok.

Kalıcı veriyi ayrı diske almak için `.env`'e `AKORT_DATA_DIR=/srv/akort` ekleyin;
katman her komutta kendiliğinden eklenir ([install.tr.md](../install.tr.md)).

İş konteynerleri MinIO root kimliğini almaz: her iş yalnızca kendi
öneklerine yetkili, süreli bir STS kimliği alır (`S3_CREDENTIAL_MODE=scoped`,
`SCOPED_CREDENTIALS_TTL_HOURS=72`, eğitim için `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS=168`;
Spark'ta günler süren eğitimler için artırın). İnternete çıkışı kapatmak için
`ALLOW_TRAINING_EGRESS=false`: işler `internal: true` olan `akort_isolated`
ağında koşar ve modeller yalnızca paylaşılan HF önbelleğinden okunur.
Ayrıntı ve doğrulama komutları: [nvidia-linux.tr.md §2.4](nvidia-linux.tr.md).

`GPU_VRAM_TOTAL_MB=8188` satırına dokunmanız gerekmez: Spark overlay'i
planlama bütçesini `SPARK_GPU_VRAM_TOTAL_MB`'den (varsayılan 93 406) alır;
ön-uçuş zaten worker'ın ölçtüğü belleği kullanır. `DEFAULT_HARDWARE_PROFILE`
boşsa overlay `dgx-spark-gb10-128gb` seçer.

### 5.3 İmajlar (Spark üzerinde derlenir)

```bash
make build-training-spark
```

Bu hedef `uname -m = aarch64` değilse durur (NGC arm64 imajlarını x86'da
emülasyonla derlemek pratik değildir). `TRAINING_BASE=ngc` ile şunları seçer:

| Değişken | Değer |
|---|---|
| `TORCH_BASE_IMAGE` | `nvcr.io/nvidia/pytorch:25.11-py3` (NVIDIA Spark fine-tune playbook'unun etiketi) |
| `TRAIN_REQUIREMENTS` | `requirements-train-ngc.txt` — torch/numpy/scipy sabitlenmez (NGC'nin), bnb **0.50.2** (GB10), transformers/peft/accelerate/datasets x86 ile aynı |
| `VLLM_BASE_IMAGE` | `vllm/vllm-openai:v0.28.0` (tüm profillerde aynı; doğrulama ve çıkarım oturumu aynı motor) |

Tabanın torch ailesi pip kısıt dosyasıyla korunur
(`training/docker/pin_base_torch.sh`): hiçbir sonraki `pip install` CUDA'lı
torch'u değiştiremez, çelişki varsa derleme açıkça düşer. NGC Ubuntu 24.04
imajlarında uid 1000 `ubuntu` kullanıcısına aittir;
`training/docker/ensure_trainer_user.sh` onu `trainer` ile değiştirir (worker
ile aynı uid; paylaşılan iş dizini ve önbellek). GGUF imajı llama.cpp'nin
dönüştürücü gereksinim dosyasını **kurmaz** (o dosya torch'u 2.2.1+cpu'ya
indiriyordu); yalnızca `gguf-py` kurulur. Kurum aynası varsa:
`make build-training-spark NGC_PYTORCH_IMAGE=... NGC_VLLM_IMAGE=...`.

Hedef bitince her `akort/*` imajının mimarisini yazdırır: hepsi `arm64` olmalı.

Derlemeden önce, herhangi bir makinede (x86 dahil): `scripts/check_arm64_wheels.sh`. pip'in çözümleyicisini aarch64 hedefiyle `--dry-run` çalıştırır; API (Python 3.11) ve NGC eğitim yığınlarının (temel, gömme, görüntü, ses, tercih, tablo; Python 3.12) her bağımlılığının aarch64 tekerleği var mı denetler. 2026-10-13'te hepsi geçti; `bitsandbytes` 0.50.2'nin aarch64 tekerleği `manylinux_2_24` etiketlidir.

**Unsloth imajları** isteğe bağlıdır. Lisans nedeniyle bu hedefe dahil değildir
(`nvidia-linux.tr.md` §5.7). Onaydan sonra `make build-training-unsloth TRAINING_BASE=ngc`
ile derlenir: `akort/training-llm-sft-lora-unsloth:1` ve diğer iki LLM şablonu.

- NVIDIA'nın DGX Spark Unsloth tarifine uygundur: NGC PyTorch tabanı, `unsloth` ve
  `unsloth_zoo` `--no-deps` ile kurulur, xformers kurulmaz.
- Tutarlılık derleme sırasında `training/docker/verify_unsloth.py` ile denetlenir.
- Formda **Eğitim arka ucu** `auto` iken Spark'ta Unsloth seçilir.
- 30B'ye kadar modellerde `quantization: none` (16-bit LoRA) + Unsloth önerilir.
  128 GB birleşik bellekte 4-bit gereksiz yavaşlıktır.
- İlk doğrulama: `make smoke-train-docker t=llm-sft-lora UNSLOTH=1`.
- Uçtan uca: `pytest tests_live/test_live_unsloth.py`.
- Ayrıntı: `nvidia-linux.tr.md` §5.7.

### 5.4 Ayağa kaldırma

```bash
./run.sh --spark         # temel + gpu + spark (+ datadir); migration ve seed dahil
make agent               # ayrı terminal/servis: docker0 adresi + token
make smoke-train-docker  # konteyner yolunu uçtan uca dene (M7)
```

Profil `.env`'e yazıldığı için sonraki `./run.sh`, `make up`, `make backup` ve
`scripts/restore.sh` aynı katmanları kullanır (`make profile` ile görün).

---

## 6. Spark overlay'inin yaptıkları (`infra/docker-compose.spark.yml`)

| Ayar | Değer | Neden |
|---|---|---|
| `platform` | `linux/arm64` (tüm servisler) | Yanlış mimaride imaj sessizce emülasyona düşmesin |
| `DEFAULT_HARDWARE_PROFILE` | `dgx-spark-gb10-128gb` (boşsa) | Ölçüm yokken kapasite GB10'a göre |
| `GPU_VRAM_TOTAL_MB` | `${SPARK_GPU_VRAM_TOTAL_MB:-93406}` | Planlama bütçesi / `max_vram_mb` varsayılanı |
| `TRAINING_CUDA_MEMORY_FRACTION` | 0.75 | §4 |
| `VLLM_GPU_MEMORY_UTILIZATION`, `TRAINING_HOST_MEMORY_RESERVE_MB` | 0.5, 12288 | §4 |
| `TRAINING_MIN_MEM_AVAILABLE_MB`, `TRAINING_MEMORY_WAIT_SECONDS` | 16384, 900 | §4 |
| `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` | 49152 | §4 |
| `CPU_WORKER_MAX_JOBS` | 1 | §4 |
| `UNIFIED_MEMORY_SINGLE_LANE` | true | Konteyner başlatan her iş (eğitim, değerlendirme, dışa aktarım, RAG) GPU kuyruğuna gider ve bellek defterinden geçer. Yukarıdaki tavanların her biri tek başına sığar (tavan + 12 GB pay ≤ 124 542 MiB); `test_every_spark_job_fits_alone_and_jobs_never_overlap` zorlar |
| `GPU_WORKER_MAX_JOBS` | 6 | GPU kuyruğunun yuva sayısı; kaç işin gerçekten yan yana koştuğunu bellek defteri belirler (§4). Bellek bekleyen işler ve oturum başlatmaları da yuva tutar |
| `COMPUTE_PROVIDER`, GPU rezervasyonu | gpu overlay'inden | worker-gpu ve worker-cpu `local-docker` |

`max_vram_mb` alanının üst sınırı `TRAINING_MAX_VRAM_MB_LIMIT` (1 048 576)
ayarıdır; eskiden sabit 80 000'di ve bütçe onu aşınca her gönderim 422
alıyordu. `GPU_VRAM_TOTAL_MB` bu sınırı aşarsa API başlangıçta nedeniyle durur.

---

## 7. Telemetri (GB10)

- **Altyapı sayfası:** GPU `NVIDIA GB10`, bellek ≈ MemTotal (~122 500 MB),
  sürücü/CUDA dolu (`13.0` biçiminde), `unified_memory=true`, `backend=cuda`.
- **VRAM göstergesi:** birleşik bellekte "kullanılan" = sistem havuzunun
  kullanımı (MemTotal − MemAvailable); kaynak `memory_source =
  unified-system-memory` olarak taşınır. NVML'in GB10'da verdiği tek bellek
  bilgisi olan süreç başına GPU belleği `process_memory_mb` alanındadır.
- Kullanım %, sıcaklık, güç bellekten **bağımsız** okunur: bellek sorgusunun
  desteklenmemesi onları artık düşürmez. Yalnızca NVML'in açıkça "Not
  Supported" demesi birleşik bellek sayılır; başka bir hata (kayıp GPU)
  bellek değerini **bilinmiyor** bırakır, uydurmaz.
- **Donanım sayfası:** ajan (docker0 + token) varsa kaynak `host-agent`,
  profil `backend=cuda`, `unified_memory=true`, compute capability `12.1`.
  API konteyneri GPU'yu görmez: ajan yoksa overlay'in seçtiği
  `dgx-spark-gb10-128gb` profili (kaynak `configured`) kullanılır.

---

## 8. Doğrulama kontrol listesi (Spark eline geçince)

Her adım bir öncekine dayanır; kırmızı çıkan adımda durup raporlayın.

> **Durum (2026-10-14, gerçek bir DGX Spark'ta):**
> - Doğrulandı: A1-A4, B6-B8, B12 (vLLM oturumu, kapasite ölçümü, rapor), C14-C19 (imajlar, `compose.sh up`, duman testi, Altyapı/Donanım, eğitim), C22 (dışa aktarım zinciri canlı testlerle: adaptör, birleştirilmiş, GGUF aarch64, vllm-ready), C24 (disk %14), C25 (yedek + tatbikat canlı yazma altında geçti, geri yükleme 94 sn), E27-E32 (`test_live_new_features` 5/5). Canlı test modüllerinin tamamı geçti (atlananlar koşula bağlı).
> - Eğitim sınırları: bf16 LoRA 1,5B → 32B (32B'de tepe ~69 GB, en düşük boş bellek 40 GB), 72B 4-bit QLoRA (tepe 56,4 GB, tahmin 56,2 GB, 107 token/s). Makine hiçbir koşuda sıkışmadı.
> - Bu turda düzeltilen Spark'a özgü sorunlar: Container Toolkit kancası (çalışma zamanı kaydı yok), NGC torchao, vLLM bellek profili (KV bayt olarak), oturum payı ihtiyaç kadar, derleme ve CUDA sürücü önbellekleri, model yüklerken CPU kopyası (`pread`), `hf_xet` tamponu, birleşik bellek tahmini, yedek anlık görüntüsü.
> - C20 OOM yolu: GPU işçisi kabuk değişkeniyle `TRAINING_CUDA_MEMORY_FRACTION=0.1` (12 GB) açıldı; 7B bf16 yüklenirken `oom` (exit 2) ile düştü, host ayakta kaldı; yeniden deneme 4-bit ile tamamlandı (bu sınamada bulunan kural: yüklemede düşen iş 4-bit'e geçer, dizi uzunluğu kısaltılmaz). İşçi sonra 0.75'e döndü; `.env` değişmedi.
> - C21: eğitim 65. adımdayken `docker restart akort-worker-gpu-1` → iş 4 sn içinde `orphaned`, mesaj ve **Devam ettir** önerisi; devam işi 50. adımdaki kontrol noktasından 400. adıma tamamlandı.
> - C23: eğitim koşarken istenen GGUF dışa aktarımı kuyrukta bekledi (3 dk 11 sn), eğitim bitince başladı ve 20 sn'de bitti; iki iş üst üste binmedi, en düşük boş bellek 112,9 GB.
> - Açık: A5 earlyoom (kurulmayacak, karar), B9-B11 elle denenmedi (bitsandbytes ve CUDA tavanı platform testlerinde çalıştı), D26 tek Spark.

**A. Sistem ve sürücü**
1. `cat /etc/os-release; uname -m` → Ubuntu 24.04 tabanlı DGX OS, `aarch64`.
2. `nvidia-smi` → sürücü 580.x, CUDA 13.0, "Memory-Usage: Not Supported" (beklenen).
   `nvidia-smi --query-gpu=name,compute_cap --format=csv` → `NVIDIA GB10, 12.1`.
3. `grep -E 'MemTotal|MemAvailable' /proc/meminfo` → toplam (~119.7 GiB) kaydedilir;
   GB10 profili (124 542 MiB, 2026-10-15 ölçümü) ve `SPARK_GPU_VRAM_TOTAL_MB` bununla güncellenir.
4. `df -h / /var/lib/docker`; `docker compose version`; `cat /etc/docker/daemon.json`;
   `docker info | grep -i -A3 runtime`; `docker version` (API ≥ 1.45); `stat -c %g /var/run/docker.sock`.
5. `swapon --show`; earlyoom kurulu ve etkin (§4).

**B. Konteyner + GPU**
6. `docker run --rm --gpus all nvcr.io/nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi`.
7. NVML davranışı (worker imajıyla, `--gpus all`): `nvmlDeviceGetMemoryInfo` →
   NotSupported **beklenir**; `GetUtilizationRates`, `GetTemperature`,
   `GetPowerUsage`, `GetComputeRunningProcesses` ne döndürüyor — kaydedin
   (`backend/app/services/nvml_telemetry.py` buna göre yazıldı; farklıysa raporlayın).
8. `docker run --rm --gpus all --ipc=host nvcr.io/nvidia/pytorch:25.11-py3 python -c "import torch;
   print(torch.__version__, torch.cuda.get_device_capability(), torch.cuda.mem_get_info());
   a=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16); print((a@a).float().norm())"`.
9. Aynı konteynerde `pip install "bitsandbytes==0.50.2"` + `python -m bitsandbytes`;
   tiny-random Llama'yı `load_in_4bit` ile yükleyip 5 adım LoRA; `pip list | grep torch`
   ile torch'un **değişmediğini** doğrulayın.
10. Bellek sınırı testi: `torch.cuda.set_per_process_memory_fraction(0.2)` ile sınırı
    aşan tahsis → `OutOfMemoryError` alınmalı, host tepkisiz **kalmamalı**.
    (Sınırsız ~400 GB tahsis denemesi **YAPMAYIN**.)
11. cgroup testi (bilgi için): `--memory=8g` konteynerde 12 GB CUDA tahsisi →
    `OOMKilled` olmuyor mu (kaynaklar olmayacağını söylüyor); sonucu kaydedin.
12. vLLM: `vllm/vllm-openai:v0.28.0` ile Qwen2.5-0.5B, `--gpu-memory-utilization 0.3`;
    başlangıç sırasında `watch -n1 grep MemAvailable /proc/meminfo`. Ardından platformdan:
    Çıkarım → Yeni oturum (Qwen2.5-0.5B, varsayılan ayar) → hazır olunca sohbet, kapasite
    ölçümü (1/4/8) ve rapor zip'i; oturum açıkken bir eğitim başlatıp CUDA tavanının
    düştüğünü (`MTP_CUDA_MEMORY_FRACTION`) iş günlüğünde görün.
13. llama.cpp: CPU `llama-quantize` derlemesi + tiny modelde `convert_hf_to_gguf.py` +
    `llama-cli` ile yanıt.

**C. Platform**
14. `make build-training-spark` → sonda listelenen tüm `akort/*` imajları `arm64`;
    `docker system df` ile toplam boyut kaydı.
15. `make up-spark`; `curl -s localhost:8000/health/ready`; kovalar oluştu mu
    (`docker compose ... logs api | grep s3.bucket`; ayrı `minio-init` yok).
16. Worker logunda `worker.docker_unreachable` **yok**; ayrıca
    `docker compose ... exec worker-gpu python -c "import docker; c=docker.from_env();
    print(c.ping(), c.api.api_version)"` → `True`, API ≥ 1.45 (aynısı `worker-cpu` için).
17. `make smoke-train-docker` → `GECTI`: iş dizini (M2) ve HF önbelleği (M3)
    gerçek daemon'da doğrulanır; 4-bit ile bitsandbytes da denenir. Çıktıda
    `Sikilastirma (P7) uygulanmis` satırı olmalı (özel IPC, `cap_drop ALL`,
    `no-new-privileges`, süreç tavanı, salt okunur kök). Bir imaj salt okunur
    kökte yazmaya çalışıp düşerse (ör. `/root/.cache`), hata ayıklarken geçici
    olarak `.env`'de `JOB_READ_ONLY_ROOTFS=false` verilebilir; diğer sıkılaştırmalar
    açık kalır. Kalıcı çözüm imajda yazılan yolu `/tmp` ya da `$HOME`'a taşımaktır.
18. Altyapı sayfası: GPU `NVIDIA GB10`, bellek ~119.7 GiB, `unified_memory=true`,
    sürücü/CUDA dolu, telemetri grafiği akıyor. Donanım sayfası profil kaynağı
    `host-agent`/`configured`, backend `cuda`, compute capability 12.1.
19. Eğitim: `llm-sft-lora`, Qwen2.5-0.5B, `4bit-nf4`, `max_steps=20`: konteyner logunda
    `[memory_guard] CUDA bellek tavani: oran 0.75`; model paylaşılan önbelleğe iniyor ve
    ikinci koşuda yeniden inmiyor; loss düşüyor, checkpoint S3'te, MLflow'da run var.
    Aynısı `none-bf16` ile; ön-uçuş kapasitesi Donanım sayfasıyla aynı.
20. OOM yolu: `.env`'de `TRAINING_CUDA_MEMORY_FRACTION=0.1`, `make up-spark`, büyük
    `max_seq_length` → exit 2, `oom`, otomatik düşürme yeniden denemesi oluşuyor;
    **host ayakta**. Sonra satırı silin (0.75'e döner).
21. İptal / checkpoint'ten devam / orphan tespiti (`docker restart <worker-gpu>`) —
    `nvidia-linux.tr.md` §5.2–5.5.
22. Export zinciri: adapter-only, merged-safetensors, gguf (Q4_K_M, `llama-cli` ile
    yanıt), vllm-ready (sonuçta `gpu_memory_utilization` ≤ 0.5 ve dayanağı, host
    kilitlenmeden), huggingface-hub hedefi YALNIZCA hazır olmayan versiyonla
    (engellenmeli), bundle-zip; RAG indeksleme.
23. Eşzamanlılık: eğitim koşarken GGUF export kuyruğa; `watch grep MemAvailable
    /proc/meminfo`. Boş bellek 16 GB'ın altındaysa worker logunda
    `local_docker.waiting_for_memory` görünmeli; GGUF konteyneri 48 GB'ı aşarsa
    `OOMKilled` ile düşmeli (host değil).
24. Disk: 5 koşu sonrası `docker system df`, `/srv/akort/*` (ya da volume) boyutları,
    %85 eşiği; çalışma alanlarının temizlendiği.
25. Yedek: `make backup` + `make restore-drill b=backups/<zaman>` (mc gerekmez).

**E. Ekim 2026'da eklenen özellikler (`make spark-check`)**

> **x86 NVIDIA'da (Arch, RTX 4060) 5/5 geçti, 2026-10-07.** Orada bulunan ve Spark'ı da etkileyen düzeltmeler: iş konteyneri tmpfs'leri `exec` ile bağlanır (Triton ve vLLM), Unsloth bağımlılıkları ortak sabitlerle kısıtlıdır, canlı testler temiz kurulumda kendi QA hesaplarını ve test modelini açar, bağımsız hesaplar imajlarda koşar. NGC tabanında doğrulanacaklar: Triton'un C derleyicisi (x86 tabanına gcc eklendi; NGC imajında olmalı), `make build-training-unsloth` sürüm denetimi ve birleşik bellekte vLLM payı.
>
> **Aynı günün ikinci turunda Arch'ta bulunan ve Spark'ı da etkileyenler:** ses sınıflandırma varsayılan ayarla hiç öğrenmiyordu (reentrant gradient checkpointing; artık bütün betikler non-reentrant). Kuantizasyonsuz Whisper CUDA'da düşüyordu (bf16 evrişim, fp32 girdi). API'de `sentencepiece` yoktu ve Mistral 7B ile eğitim başlatılamıyordu. Bellek tahmini görüntü ve ses şablonlarında `max_seq_length` (yok) kullanıyordu; gömme ve DeBERTa'da gerçeğin altındaydı. Kalibrasyon artık tahmini yalnızca yükseltir. Katalogdaki "RTX 4060'ta ölçüldü" değerleri ölçüm değildi; o kartta gerçek eğitimle yeniden ölçüldü, kurgusal kalibrasyon kayıtları migration 0029 ile silinir. İş konteynerlerine otomatik host RAM sınırı geldi; Spark'ta GPU işlerine uygulanmaz (birleşik bellek, CUDA tavanı geçerli), GPU istemeyen işlerde 48 GB sınırı önce gelir. Spark'ta doğrulanacaklar: `make smoke-train-docker UNSLOTH=1` (SmolLM2-135M ile), ses sınıflandırmanın öğrendiği (kayıp ln 4'ün altına iner), Donanım sayfasının ajan yokken GB10'u worker ölçümünden göstermesi.

`make spark-check` NVIDIA'da önce `make smoke-train-docker`'ı (adım 17), ardından `tests_live/test_live_new_features.py`'yi koşar. Modül Mac'te geçti; Spark'ta farklı olan, motorların konteyner yollarıdır. Kurulum demo hesap açmadığı için testler yöneticiyle (`.env` → `SEED_ADMIN_EMAIL` / `SEED_ADMIN_PASSWORD`) geçici `qa-live-researcher@` ve `qa-live-viewer@` hesaplarını açar. Parolaları her oturumda rastgele üretilir ve hiçbir yere yazılmaz; oturum sonunda hesaplar pasife alınır. Yönetici parolasını arayüzden değiştirdiyseniz: `AKORT_ADMIN='eposta:parola' make spark-check`. Kırmızı çıkan testte durup raporlayın:

27. **Gömme ve yeniden sıralama oturumu** (ADR-0016): `bge-m3` ve `bge-reranker-v2-m3` oturumları `akort/rag-index:1` imajında, `pooling` motoruyla açılır. Önce `make build-training-spark` bu imajı (içinde `serve_pooling.py`) yeniden derlemiş olmalı. Gömme 1024 boyutlu ve anlamca yakın metin daha benzer; yeniden sıralama ilgili belgeyi üste koyar; gömme oturumuna sohbet isteği `inference_wrong_engine` (409) alır.
28. **Belgelerle sohbet:** arayüzden bir indeks seçip soru sorun. Cevabın altında kaynaklar ve **Kaynak desteği** görünür. Sorgu vektörü, oturumda değerlendirmedekiyle aynı çıkar (Mac'te 150/150 aynı sıra).
29. **Talimat izleme sınaması** bir vLLM oturumuna karşı 12 sınamayı hatasız tamamlar. Oturum açıkken eğitim ön kontrolü `inference_sessions_reserve_memory` bilgisini verir ve oturumun payını kapasiteden düşer.
30. **Talimat izleme koruması** CUDA'da eğitim içinde üretim yapar: `eval/instruction_pass_rate` metriği tabanla (adım 0) başlar. Durursa elde korumayı geçen durumun checkpoint'i kalır. 4-bit QLoRA'da bellek kopyası LoRA ağırlıklarıdır (taban 4-bit kalır).
31. **Kaynağa dayanma:** `POST /api/v1/rag/grounding` kaynakta olmayan sayıyı işaretler. Uçtan uca RAG değerlendirmesinin **Yanıt kalitesi** panelinde **Kaynak desteği** görünür.
32. **Kuyruk önceliği:** iki eğitim kuyruktayken `priority` değeri küçük olan (API'den verilir) önce başlar; **Kuyruk sırası** bunu gösterir. Test GPU'yu bir işle tutar, arkasına öncelik 500 ve 10 olan iki iş koyar; 10'un önce başladığını denetler.

**D. İki Spark (varsa)**
26. `ibdev2netdev`, QSFP bağ hızı (200 Gb/s), NVIDIA `connect-two-sparks`
    playbook'undaki NCCL `all_reduce_perf` testi — platform entegrasyonu gelene
    kadar yalnızca bilgi amaçlı.

---

## 9. Bilinen riskler

| Risk | Olasılık | Etki | Azaltma |
|---|---|---|---|
| Birleşik bellekte host kilitlenmesi | Yüksek (büyük model / yanlış batch / vLLM) | Kritik | §4 korumaları + tek şerit ve bellek defteri + earlyoom; gerekirse kontrol düzlemini ayırmak (§2, alternatif) |
| Tavanın kapsamadığı tahsisler (cuBLAS, NCCL, vLLM motor süreci) | Orta | Kilitlenme | Oranı 0.75'in üstüne çıkarmayın; vLLM oranı ayrı hesaplanır |
| Tepe VRAM ölçümü NVML'den yok | Kesin | Kalibrasyon havuzun gürültüsüyle beslenir | Koşunun tepesi, iş başlamadan önceki havuz kullanımı düşülerek tutulur (2026-10-13); başka süreçlerin havuzdaki değişimi yine içindedir. Kalan: reporter'dan `torch.cuda.max_memory_reserved()` |
| ~~8 GB odaklı varsayılanlar (4-bit + paged optimizer)~~ | — | — | Kapandı (2026-10-09): model sığıyorsa varsayılan bf16 LoRA, sığmıyorsa QLoRA |
| 273 GB/s bant genişliği | Kesin | Büyük model eğitimi/decode yavaş | Beklenti yönetimi; servis ayrı makinede |
| Disk: NGC PyTorch ~9.6 GB + vLLM imajı (sıkıştırılmış, açılmış ~2×) + 20 imaj + HF önbelleği (Qwen3.6 NVFP4 ~20 GB) | Yüksek (1 TB varyantta) | %85 eşiği erken aşılır | 4 TB; `AKORT_DATA_DIR` ile ayrı veri dizinleri; retention |
| Sürücü/CUDA kayması: NGC etiketi host CUDA'sından yeni olabilir | Orta | JIT/özellik hataları | Playbook'un etiketini (25.11, CUDA 13.0.2) sabit tutun; yükseltmeyi önce adım 8–9 ile deneyin |
| MinIO topluluk çatalının geleceği | Kesin | Güvenlik yaması akışı belirsiz | S3 alternatiflerine geçiş (ARCH §2.3) |
| Docker'a worker'dan erişim | Düşük | Worker ele geçirilirse konteyner başlatabilir | Soket yalnızca salt okunur `docker-proxy` vekiline bağlı; exec, build ve sistem uçları kapalı. Kalan: rootless Docker / ayrı çalıştırıcı |

---

## 10. Gerçek makinede doğrulanmalı

Bu maddeler kodda varsayım olarak durur; ilk Spark oturumunda teyit edilmeli:

1. NGC 25.11 tabanında `requirements-train-ngc.txt` kurulumu çakışmasız biter;
   `pip` torch/torchvision'ı değiştirmez; `protobuf<6` düşürmesi NGC bileşenlerini bozmaz.
2. transformers 5.17.0 / peft 0.21.2 / trl 1.13.0 / accelerate 1.15, PyTorch 2.10 (NGC)
   ile eğitir; datasets 5.1.0 (Unsloth imajında 4.8.5) sorun çıkarmaz. Unsloth imajı
   (`unsloth==2026.10.2`)
   derlenir, `verify_unsloth.py` geçer, `make smoke-train-docker UNSLOTH=1` ve
   `tests_live/test_live_unsloth.py` geçer.
3. bitsandbytes 0.50.2 GB10'da 4-bit NF4 + `paged_adamw_8bit` çalışır (adım 9, 17).
4. `ensure_trainer_user.sh` NGC PyTorch ve vLLM imajlarında `ubuntu`'yu kaldırıp
   `trainer`'ı (uid 1000) yaratır; NGC giriş betiği bununla sorunsuz.
5. `torch.cuda.set_per_process_memory_fraction` GB10'da sınırı aşan tahsiste host'u
   kilitlemeden `OutOfMemoryError` verir (adım 10, 20).
6. NVML'in GB10'da kullanım/sıcaklık/güç/süreç listesini gerçekten döndürdüğü ve
   bellek hatasının `NVML_ERROR_NOT_SUPPORTED` (3) kodlu olduğu (adım 7).
7. Konteyner içindeki `/proc/meminfo` host değerini gösterir (LXCFS yok) — telemetri
   yedeği, başlatma kapısı ve vLLM oranı buna dayanır.
8. Docker volume subpath (API ≥ 1.45) DGX OS'teki Docker sürümünde çalışır; değilse `.env`'de `AKORT_DATA_DIR`.
9. `vllm/vllm-openai:v0.28.0` içinde peft 0.18.1 kurulumu; vLLM 0.28 ile `LLM(...)`
   API'si export betiğiyle, `vllm serve` bayrakları (`--moe-backend`, `--language-model-only`,
   `--speculative-config`, `--attention-backend`) çıkarım oturumunun bayrak listesiyle
   (`training/inference/serve.py`) uyumlu. Qwen3.6 hazır ayarı (kılavuz Faz 8) ile oturum
   açılır, sohbet ve kapasite ölçümü (1/4/8) geçer.
10. llama.cpp (sabit commit) aarch64'te `GGML_NATIVE=OFF` ile derlenir; GGUF çıktısı x86'da da yüklenir.
11. earlyoom ayarının eğitim süreçlerini kilitlenmeden önce öldürdüğü.
12. Bellek değerleri (0.75, 16 GB kapı, 12 GB pay, 48 GB, 0.5) ölçüme göre ayarlanır.
13. `pgsty/minio` arm64 imajının çalıştığı (kovalar, yedek, tatbikat).

---

## 11. Yol haritası (bu sürümde yapılmayanlar)

| Kod | Madde | Emek |
|---|---|---|
| S5 (kalan) | Yetenekler arka uç yerine profil/mimari bazlı (Blackwell fp8, aarch64'te flash-attn yok, GPTQ/AWQ/HQQ "doğrulanmadı"); `usable_memory_fraction` ölçümle | M |
| S4 (kalan) | Reporter periyodik `torch.cuda.max_memory_reserved()` bildirsin (NVML'den bağımsız tepe VRAM) | S–M |
| M7 (kalan) | Duman testine export (adapter/merged/gguf) ve RAG indeksleme adımları; CI'da GPU'lu çalıştırıcı | M |
| — | `infra/docker-compose.worker.yml`: yalnızca worker, uzak Postgres/Redis/S3/MLflow (TLS) — §2 alternatif; ofis kullanımında gerekmez | M |
| ~~H2~~ | ~~MLflow için küçük özel imaj~~ — yapıldı: `akort/mlflow:1` (`infra/mlflow/Dockerfile`), başlangıçta `pip install` yok | — |
| H5 | `docker buildx bake` (amd64+arm64), git-sha etiketleri, kurum registry'si | M |
| N1 | Blackwell NVFP4 / TensorRT-LLM export hedefi. Oturum motoru olarak TensorRT-LLM 2026-10-13'te geldi (`engine: auto \| vllm \| tensorrt-llm`); Spark'ta imaj NGC tabanıyla: `make build-inference-trtllm TRTLLM_BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1`. İlk iş: aynı modeli iki motorda kapasite ölçümünden geçirip `auto`'nun kararını görmek. Kalan: NVFP4 dışa aktarım hedefi | L |
| N2 | DCGM exporter + Grafana (GB10 DCGM desteği doğrulanmalı) | S–M |
| N4 | İki Spark: `torchrun`/FSDP, ConnectX-7 RoCE, NCCL. 2026-10-15 incelemesi: Spark ile Arch masaüstünü birleştirmek anlamlı değil (Wi-Fi ~28 ms / ~27 MB/s, arm64 + x86); çok düğümlü eğitim ancak iki Spark'ın ConnectX-7 ile kablolu bağlandığı kurulumda ele alınır. Makine içi kart seçimi var (ADR-0018) | L |
| N5 | ~~Geliştirme amaçlı çıkarım~~ (bu sürümde: oturum, sohbet, kapasite ölçümü, oturuma karşı değerlendirme, rapor). Kalan: kurumlara servis (ayrı, sürekli açık vLLM servisi; kota, izleme, earlyoom) — ADR-0014 | L |
