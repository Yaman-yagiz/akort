# NVIDIA DGX Spark

[English](dgx-spark.md)

Bu rehber bir NVIDIA DGX Spark'ı `spark` kurulum profiliyle bir ekibin Akort sunucusu
olarak kurar. Konteyner mekaniği (Docker-out-of-Docker, soket vekili, iş dizini, HF
önbelleği, MinIO) NVIDIA kartlı her Linux makinesindekiyle aynıdır ve
[nvidia-linux.tr.md](nvidia-linux.tr.md)'de anlatılır; önce o sayfayı okuyun. Bu sayfa
Spark'a özgü olanları anlatır: birleşik bellek ve bir işin makineyi dondurmasını önleyen
korumalar, NVIDIA'nın NGC tabanı üzerindeki arm64 imajları, sunucu düzeni ve bir doğrulama
kontrol listesi.

Buradaki her şey [Test ortamları](../test-environments.tr.md) sayfasında anlatılan DGX
Spark'ta denendi ve ölçülen sayılar o makineden gelir. Daha yeni bir DGX OS ya da sürücü
ayrıntıları değiştirebilir; bu yüzden yeni bir kurulumda §8'deki kontrol listesini
sırayla uygulayın ve ilk başarısız adımda durun. §10, kodun makine hakkında varsaydıklarını
listeler. [benchmarks.tr.md](../benchmarks.tr.md)'deki düz TRL ve vLLM kıyaslaması Spark'ta
değil, x86 referans iş istasyonunda ölçüldü.

---

## 1. Neden konteyner

Docker, NVIDIA'nın DGX Spark'ta desteklediği yoldur: DGX OS, Docker ve NVIDIA Container
Toolkit ile gelir, NGC PyTorch ve vLLM imajları arm64 için yayımlanır ve NVIDIA'nın ince
ayar playbook'u bir NGC konteynerinde pip ile çalışır. Akort'un kullandığı bütün kontrol
düzlemi imajlarının arm64 yapısı vardır (imaj manifest'lerinden denetlendi).

Spark'ın istedikleri ve Akort'un buna karşılığı:

| Spark'ta | Akort'un yaptığı |
|---|---|
| Varsayılan eğitim tabanı (`pytorch/pytorch`) yalnızca amd64'tür ve `bitsandbytes==0.45.0`'ın aarch64 tekerleği yoktur | İş imajları NGC `pytorch:25.11-py3` üzerine `requirements-train-ngc.txt` ile kurulur (bitsandbytes 0.50.2); `make build-training-spark` bunları makinede derler |
| Yalnızca amd64 olan, `gpu_memory_utilization=0.85`'i sabit bir vLLM tabanı ya çalışmaz ya da sistemin ihtiyaç duyduğu belleği alır | `vllm/vllm-openai:v0.28.0` (amd64 ve arm64; NVIDIA'nın devreye alma kılavuzundaki sürüm); oran boş bellekten, 0,5 üst sınırla **hesaplanır** |
| GB10'da NVML belleği "Not Supported" olarak bildirir | Her telemetri alanı ayrı okunur; ajan, worker ve düğüm kaydında birleşik bellek yedeği vardır (§7) |
| Birleşik bellekte belleğin tükenmesi host'u kilitleyebilir | Süreç başına CUDA tavanı, CPU işlerine cgroup sınırı ve elle kurulan earlyoom (§4) |
| Bellek bütçesi her ayrık kartınkinden büyüktür | `max_vram_mb` alanı `TRAINING_MAX_VRAM_MB_LIMIT`'e (1 TiB) kadar değer kabul eder; GB10 donanım profili 124.542 MiB'tır (DGX OS 7.6'da ölçülen MemTotal) |
| Eğitim, GGUF dönüşümü ve RAG aynı bellek havuzunu paylaşır | **Tek şerit ve bellek defteri**: konteyner başlatan her iş GPU kuyruğundan geçer (`UNIFIED_MEMORY_SINGLE_LANE`); kuyruk 6 yuvalıdır (`GPU_WORKER_MAX_JOBS=6`) ve bir iş yalnızca tahmini belleği bütçeye sığıyorsa başlar, sığmıyorsa bekler (`services/admission.py`). Üstüne MemAvailable'a bakan bir başlatma kapısı gelir (§4) |
| Ön-uçuş ve Donanım sayfası kapasitede anlaşmalıdır | Tek kaynak: ölçülen bellek × tek bir oran (birleşik bellekte 0,75) |

**Alternatifler.** Host üzerinde `local-process` Spark'ta daha hızlı açılır, ama
izolasyonu ve imaja dayalı tekrarlanabilirliği kaybedersiniz ve aynı birleşik bellek
sorunları sürer; yalnızca geliştirme için kullanın. Bir ya da iki Spark için k3s ya da
Kubernetes gereksiz karmaşıklıktır: Akort'un bunun için bir sağlayıcısı yoktur ve GB10'da
device plugin ile DRA sürücüsünde NVML sorunları bildirilmiştir.

---

## 2. Mimari: ekip sunucusu olarak tek Spark

Bir ekip tek bir Spark'ı eğitim, kıyaslama, geliştirme ve dışa aktarım için kullanır
([ADR-0014](../ADR/0014-single-machine-and-install-profiles.tr.md)); kurulum profili
`spark`'tır (`./run.sh --spark`).

```
 Ekip (yerel ağ) ──HTTPS──> [ Spark : DGX OS 7.x, Docker + NVIDIA CTK ]
   :443 web (API /api/ altında)  ·  :9443 S3 API vekili (imzalı indirme)
   :8080 yalnızca https'e yönlendirir; kurum içi CA (make certs)
                          │  api · worker-gpu / worker-cpu → docker-proxy (docker.sock, salt okunur)
                          │  postgres(pgvector) · redis · minio · mlflow   (127.0.0.1)
                          │  earlyoom (host) · host ajanı (docker0 + token)
                          └─ eğitim/değerlendirme/dışa aktarım/RAG konteynerleri
                               (NGC arm64 taban) — TEK ŞERİTTE (GPU kuyruğu, 6 yuva);
                               bellek defterine sığanlar yan yana koşar, gerisi bekler
                               iş dizini: workspaces volume'ünün koşu alt dizini
                               HF önbelleği: paylaşılan volume (/cache/hf)
                               süreç başına CUDA tavanı (0,75; çok yuvada işin
                               kendi ayırmasının 1,3 katı, hangisi küçükse)
 Bellek (124.542 MiB ölçülen): işletim sistemi payı 12.288 MB + platform tabanı
 8.192 MB düşülür; kalan ~104.062 MB işlerin ve oturumların ortak bütçesidir.
 Disk (4 TB önerilir): /srv/akort/{s3,hf-cache,workspaces,postgres}
 (.env: AKORT_DATA_DIR); yedekler makinenin DIŞINDA (NAS/USB).
```

Yerel ağa yalnızca web konteyneri (nginx) açılır: 443'te arayüz, 9443'te S3 API vekili ve
yalnızca yönlendiren 8080. MinIO'nun düz portu (9000), MLflow, MinIO konsolu, Prometheus,
Alertmanager ve Grafana yalnızca `127.0.0.1`'i dinler; bunlara SSH tüneliyle ulaşın. Kurum
içi CA'yı her ekip bilgisayarına bir kez ekleyin ([install.tr.md](../install.tr.md#tls)).

**MLflow** isteğe bağlı bir aynadır ve varsayılan olarak kapalıdır
([ADR-0019](../ADR/0019-optional-mlflow.tr.md)): `.env`'de `MLFLOW_TRACKING_URI=` boştur.
Açmak için `http://mlflow:5000` yazın ve `./scripts/compose.sh up -d` çalıştırın. Koşular
her durumda Postgres'te tutulur.

**İzleme** de isteğe bağlıdır. Prometheus, Alertmanager ve Grafana'yı platformla birlikte
çalıştırmak için `.env`'e `COMPOSE_PROFILES=monitoring` yazın (`make up-monitoring` onları
elle başlatır); `ALERT_WEBHOOK_TOKEN`'ı kurulum betiği üretir. Prometheus API'yi kazır ve
dört alarm kuralını değerlendirir. Alertmanager tetiklenen alarmı platforma iletir,
platform da onu `alert.firing` / `alert.resolved` webhook olayı olarak dağıtır. Bildirim
almak için **Ayarlar → Webhooklar**'da bu olaylara abone, kapsamı boş bir webhook ekleyin
(uygulama içi kılavuz, *Çıkarım*).

**Alternatif: kontrol düzlemi ayrı bir makinede.** Spark'taki bir bellek kilitlenmesinin
veritabanını ve kuyruğu da düşürmemesi gerekiyorsa Postgres, Redis, MinIO, MLflow ve web
servisi ayrı bir x86 makineye taşınabilir; Spark yalnızca GPU worker'ı olur. Bunun için
yalnızca worker servislerini içeren bir compose dosyası
(`infra/docker-compose.worker.yml`) gerekir ve servislere ağ üzerinden TLS ve kimlikle
ulaşılabilmelidir. Akort bunu henüz **sunmuyor**. Tek bir ekip sunucusunda tek şerit,
bellek defteri (§4) ve earlyoom bu riski yönetir.

**Geliştirme amaçlı çıkarım oturumları.** Çıkarım sayfasından açılan bir oturum (vLLM,
`akort/inference-vllm:1`) eğitimle aynı havuzu paylaşır. Oturum bellek payını tutar
(`gpu_memory_utilization`; birleşik bellekte KV önbelleği yalnızca gerektiği kadar) ve bu
pay bellek defterinin bütçesinden düşülür: yeni bir oturum, koşan işlerin ayırmalarıyla
birlikte bütçeye sığmıyorsa `memory_budget_full` ile reddedilir. Bir oturum açıkken
başlayan işin CUDA tavanı `1 − pay − 0,05`'i aşamaz; kalan pay 0,15'ten azsa iş
nedeniyle reddedilir. Birleşik bellekte defter etkinken oturumların toplam payı 0,8'i
(tek yuvada 0,5'i) aşamaz. Oturum TTL'i dolunca kendiliğinden kapanır. Modelleri bütün bir
kuruma sunmak (ayrı bir vLLM servisi, earlyoom, port 8000 düzeni) bu kapsamın dışındadır
(ADR-0014).

---

## 3. Donanım bilgileri

NVIDIA'nın belgelerinden ve test makinesinden; kendi makinenizi §8 A'daki komutlarla
denetleyin.

| Konu | Değer |
|---|---|
| CPU | 20 Arm çekirdeği (10× Cortex-X925 + 10× Cortex-A725), **aarch64** |
| GPU | Blackwell GB10, compute capability **12.1 (sm_121)** |
| Bellek | 128 GB LPDDR5X **birleşik**, 273 GB/s; işletim sisteminin gördüğü yaklaşık **119,7 GiB** |
| Yazılım | DGX OS 7.x, sürücü 580.x, CUDA 13.0 (`cat /etc/os-release`, `nvidia-smi` ile denetleyin) |
| NVML | `nvidia-smi` "Memory-Usage: **Not Supported**" gösterir; `nvmlDeviceGetMemoryInfo` → NotSupported; süreç başına GPU belleği listelenir |
| `cudaMemGetInfo` | "free" = MemFree; sayfa önbelleğini kullanılmış saydığı için gerçek değerden düşük okunur |
| OOM | `cudaMalloc` sürücüde yer kalmayana kadar başarılı olur; cgroup'lar (`docker --memory`) CUDA'yı **sınırlamaz**; host kilitlenip güç döngüsü gerektirebilir |
| sm_120 → sm_121 | 12.0 ikilileri sm_121 ile uyumludur; NGC `TORCH_CUDA_ARCH_LIST` "… 12.0+PTX" |
| Disk | 1 TB ya da 4 TB NVMe; **1 TB bu platform için dardır** |

İmajlar: `nvcr.io/nvidia/pytorch:25.11-py3` (CUDA 13.0.2, PyTorch 2.10.0a0, Python 3.12;
NVIDIA'nın Spark "Fine-Tune with PyTorch" playbook'unun etiketi, DGX OS 7.5'in CUDA
13.0.2'siyle uyumlu) ve `vllm/vllm-openai:v0.28.0` (DGX Spark devreye alma kılavuzunun
sabitlediği motor sürümü). İkisi de linux/amd64 ve linux/arm64 için yayımlanır
(manifest'lerden denetlendi). İlk çekimden sonra boyutlarını `docker system df` ile
kaydedin.

---

## 4. Birleşik bellek ve makine donmaları

> **Spark'ta belleği tüketen bir iş, Python `OutOfMemoryError` vermek yerine bütün
> makineyi dondurabilir.** SSH dahil hiçbir şey yanıt vermez; tek çıkış güç döngüsüdür.
> Kontrol düzlemi aynı makinede koştuğu için (§2) veritabanı, kuyruk ve çalışan diğer
> işler de düşer.

Nedeni: GPU ile CPU aynı ~119,7 GiB'ı paylaşır. `cudaMalloc` sürücüde yer kalmayana kadar
başarılı olur ve cgroup'lar (`docker --memory`, `MemoryMax`) CUDA tahsislerini saymaz.
Konteynerin `OOMKilled` bayrağı tetiklenmez, bu yüzden platformun OOM tespiti ve otomatik
küçültmesi de çalışmaz. vLLM'in varsayılan `gpu_memory_utilization` değeri işletim
sistemine pay bırakmaz.

Platformun uyguladığı korumalar (Spark katmanı bunları açar; `.env`'de aynı adla verilen
değer önceliklidir):

| Koruma | Ayar (Spark varsayılanı) | Etkisi |
|---|---|---|
| Süreç başına CUDA tavanı | `TRAINING_CUDA_MEMORY_FRACTION=0.75` | Her eğitim, değerlendirme, RAG ve dışa aktarım süreci model yüklenmeden önce `torch.cuda.set_per_process_memory_fraction(0.75)` çağırır (`training/common/memory_guard.py`). Aşım → `OutOfMemoryError` → exit 2 → iş `oom` olur ve otomatik küçültme denenir |
| vLLM oranı | `VLLM_GPU_MEMORY_UTILIZATION=0.5` (üst sınır) + `TRAINING_HOST_MEMORY_RESERVE_MB=12288` | vllm-ready doğrulaması `min(0.5, CUDA tavanı, (MemAvailable − 12 GB) / MemTotal)` ister; yer yoksa başlamaz ve açık bir hata verir |
| Başlatma kapısı | `TRAINING_MIN_MEM_AVAILABLE_MB=16384`, `TRAINING_MEMORY_WAIT_SECONDS=900` | Host'ta 16 GB boş bellek yoksa konteyner başlatılmaz; en fazla 15 dakika beklenir, sonra iş nedeniyle `failed` olur |
| CPU işlerine cgroup sınırı | `TRAINING_CPU_JOB_MEMORY_LIMIT_MB=49152` | GPU istemeyen bir iş (GGUF dönüşümü tam modeli CPU belleğine fp16 olarak yükler; RAG gömmeleri) 48 GB'ı aşarsa konteyneri `OOMKilled` olur ve host kilitlenmez. Otomatik host RAM sınırının (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`, ayrık GPU'da her işe uygulanır) yerine geçer; birleşik bellekte GPU işlerine cgroup sınırı konmaz |
| `cpu` kuyruğunda tek iş | `CPU_WORKER_MAX_JOBS=1` | İki GGUF dönüşümü aynı havuzu tüketmez |
| **Tek şerit** | `UNIFIED_MEMORY_SINGLE_LANE=true` | Konteyner başlatan her iş (eğitim, değerlendirme, dışa aktarım, RAG) GPU kuyruğuna gider; böylece CPU kuyruğu defterin dışında havuzu tüketemez. Bu olmasa eğitim (0,75 × bellek) ile CPU kuyruğundaki bir GGUF dönüşümü (48 GB) aynı anda başlayabilir ve toplamları (~140 GB) makineyi aşardı. Her tavan tek başına sığar (tavan + 12 GB pay ≤ 124.542 MiB) |
| **Bellek defteri** | `GPU_WORKER_MAX_JOBS=6`, `ADMISSION_PLATFORM_BASE_MB=8192` | GPU kuyruğunda en fazla 6 iş; her iş başlamadan tahmininin 1,1 katı kadar bellek ayırır. Koşan ayırmalar + açık oturum payları + yeni ayırma bütçeyi (124.542 − 12.288 − 8.192 = 104.062 MB) aşıyorsa iş **Bellek bekliyor** aşamasında bekler ve yer açılınca kendiliğinden başlar. Bütçeye hiçbir zaman sığamayacak iş beklemez, nedeniyle reddedilir. Her işin CUDA tavanı kendi ayırmasının 1,3 katıdır (0,75'i aşmaz); tahminini aşan iş yalnızca kendisini OOM ile düşürür |
| Ön-uçuş kapasitesi | ölçülen MemTotal × 0,75 | Tahmini ~90 GB'ı aşan bir konfigürasyon kuyruğa alınmaz; Donanım sayfası da aynı sayıyı gösterir |

**Tavanın sınırları (bilinçli):** yalnızca torch'un bellek ayırıcısını kapsar. cuBLAS ve
cuDNN çalışma alanları, NCCL, torch dışındaki kütüphaneler ve vLLM'in ayrı motor süreci
sayılmaz; oranın %100'e yakın seçilmemesinin nedeni budur. Tavan bir **emniyet kemeridir**,
bellek bütçesi değildir.

Host'ta earlyoom'u kendiniz kurun (platform bunu yapamaz):

```bash
sudo apt install earlyoom
# MemAvailable %5'in altına düşünce en büyük süreci öldür (kilitlenmeden önce)
echo 'EARLYOOM_ARGS="-m 5 -s 100 -r 60 --avoid ^(sshd|systemd|dockerd|containerd)$ --prefer ^(python|python3)$"' \
  | sudo tee /etc/default/earlyoom
sudo systemctl enable --now earlyoom
```

İşletim notları:

- Büyük bir model yüklenmeden önce sayfa önbelleği yüzünden `cudaMemGetInfo` düşük bir
  değer gösterir; NVIDIA'nın playbook'ları gerektiğinde
  `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` önerir. Kalıcı bir çözüm değildir.
- İlk denemelerde `max_steps`'i küçük, modeli 8B ya da daha küçük tutun. Tavanı düşürüp
  (`TRAINING_CUDA_MEMORY_FRACTION=0.2`) OOM yolunun **kilitlenmeden** exit 2 verdiğini
  görmeden büyük bir modele geçmeyin (§8 adım 10 ve 20).

---

## 5. Adım adım kurulum

### 5.1 Sistem

```bash
cat /etc/os-release; uname -m                       # DGX OS (Ubuntu 24.04 tabanlı), aarch64
nvidia-smi                                          # 580.x, "Memory-Usage: Not Supported" beklenir
docker version --format '{{.Server.Version}} {{.Server.APIVersion}}'   # Engine >= 26 (API >= 1.45)
docker info | grep -i -A3 runtime                   # nvidia kaydı olmayabilir; --gpus yine çalışır
df -h / /var/lib/docker                             # 4 TB önerilir
sudo usermod -aG docker "$USER"                     # yeni bir oturum açın
```

DGX OS'te Docker'da `nvidia` runtime kaydı olmasa da `--gpus`, NVIDIA Container Toolkit'in
kancası üzerinden çalışır; belirleyici olan §8 adım 6'daki GPU denetimidir.

earlyoom'u §4'teki gibi kurun. Swap: `swapon --show` çalıştırıp DGX OS'in varsayılanını not
edin; birleşik bellekte swap kilitlenmeyi geciktirir ama önlemez.

### 5.2 Depo ve `.env`

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
./scripts/init_env.sh --profile spark [--host spark-01.lan]
```

Betik `.env`'i üretir (`./run.sh --spark` da ilk çalıştırmada aynısını yapar):

- `AKORT_PROFILE=spark`, `COMPUTE_PROVIDER=local-docker`, `DOCKER_GID`.
- `SECRET_KEY`, Postgres, MinIO ve Grafana parolaları, `HOST_AGENT_TOKEN`,
  `ALERT_WEBHOOK_TOKEN` ve ilk yönetici parolası **rastgele** üretilir. Yönetici parolası
  bir kez ekrana yazılır.
- Yerel ağa açılma: `AKORT_LAN_BIND=0.0.0.0`, `AKORT_TLS=1`,
  `S3_PUBLIC_ENDPOINT=https://<sunucu>:9443`, `CORS_ORIGINS=https://<sunucu>`,
  `ENVIRONMENT=prod`. İlk başlatmada `volumes/tls/` altında bir CA ve sunucu sertifikası
  üretilir. `REDIS_PASSWORD` da rastgeledir. Uygulama varsayılan ya da zayıf bir sırla
  açılmaz.
- `SEED_DEMO_USERS=false`: bilinen parolalı demo hesap yoktur.

Kalıcı veriyi ayrı bir diskte tutmak için `.env`'e `AKORT_DATA_DIR=/srv/akort` ekleyin;
katman bundan sonra her komuta eklenir ([install.tr.md](../install.tr.md)).

İş konteynerleri MinIO root kimliğini almaz: her iş yalnızca kendi öneklerine yetkili,
süreli bir STS kimliği alır (`S3_CREDENTIAL_MODE=scoped`,
`SCOPED_CREDENTIALS_TTL_HOURS=72`, eğitim için
`SCOPED_CREDENTIALS_TRAINING_TTL_HOURS=168`; Spark'ta günler süren eğitimler için bu değeri
artırın). İnternet erişimini kesmek için `ALLOW_TRAINING_EGRESS=false` verin: işler
`internal: true` olan `akort_isolated` ağında koşar ve modeller yalnızca paylaşılan HF
önbelleğinden okunur. Ayrıntılar ve doğrulama komutları:
[nvidia-linux.tr.md](nvidia-linux.tr.md), §2.4.

`GPU_VRAM_TOTAL_MB=8188` satırına dokunmanız gerekmez: Spark katmanı planlama bütçesini
`SPARK_GPU_VRAM_TOTAL_MB`'den alır (varsayılan 93.406) ve ön-uçuş worker'ın ölçtüğü belleği
kullanır. `DEFAULT_HARDWARE_PROFILE` boşsa katman `dgx-spark-gb10-128gb`'yi seçer.

### 5.3 İmajlar

Bir sürümde `./run.sh --spark` hazır arm64 iş imajlarını çeker (ilk seferde yaklaşık
26 GB indirme). Bunun yerine Spark üzerinde derlemek için `./run.sh --spark --build` ya da
şunu çalıştırın:

```bash
make build-training-spark
```

Bu hedef `uname -m` `aarch64` değilse durur: NGC arm64 imajlarını x86'da emülasyonla
derlemek pratik değildir. `TRAINING_BASE=ngc` ile şunları seçer:

| Değişken | Değer |
|---|---|
| `TORCH_BASE_IMAGE` | `nvcr.io/nvidia/pytorch:25.11-py3` (NVIDIA'nın Spark ince ayar playbook'unun etiketi) |
| `TRAIN_REQUIREMENTS` | `requirements-train-ngc.txt`: torch, numpy ve scipy sabitlenmez (NGC'ninkiler kullanılır), bitsandbytes **0.50.2** (GB10), transformers, peft, accelerate ve datasets x86'dakiyle aynı |
| `VLLM_BASE_IMAGE` | `vllm/vllm-openai:v0.28.0` (bütün profillerde aynı; dışa aktarım doğrulaması ve çıkarım oturumu aynı motoru kullanır) |

Tabanın torch ailesini bir pip kısıt dosyası (`training/docker/pin_base_torch.sh`) korur:
sonraki hiçbir `pip install` torch'un CUDA'lı yapısını değiştiremez, bir çelişki çıkarsa
derleme açık bir mesajla durur. NGC Ubuntu 24.04 imajlarında uid 1000 `ubuntu`
kullanıcısına aittir; `training/docker/ensure_trainer_user.sh` onu `trainer` ile değiştirir
(paylaşılan iş dizini ve önbellek için worker'la aynı uid). GGUF imajı llama.cpp'nin
dönüştürücü gereksinim dosyasını **kurmaz** (o dosya torch'u 2.2.1+cpu'ya indirir);
yalnızca `gguf-py` kurulur. Kurumunuzun bir aynası varsa:
`make build-training-spark NGC_PYTORCH_IMAGE=... NGC_VLLM_IMAGE=...`.

Hedef bitince her `akort/*` imajının mimarisini yazar: hepsi `arm64` olmalıdır.

Derlemeden önce herhangi bir makinede (x86 dahil) `scripts/check_arm64_wheels.sh`
çalıştırın. Betik pip'in çözümleyicisini aarch64 hedefiyle `--dry-run` olarak çalıştırır
ve API'nin (Python 3.11) ve NGC eğitim yığınlarının (temel, gömme, görüntü, ses, tercih,
tablo; Python 3.12) her bağımlılığının aarch64 tekerleği olup olmadığına bakar. Sabit bir
sürümü değiştirdikten sonra yeniden çalıştırın. `bitsandbytes` 0.50.2'nin aarch64 tekerleği
`manylinux_2_24` etiketlidir.

**Unsloth imajları** isteğe bağlıdır ve lisansları nedeniyle bu hedefe dahil değildir
(bkz. [nvidia-linux.tr.md](nvidia-linux.tr.md), §5.7). Lisansı değerlendirdikten sonra
`make build-training-unsloth TRAINING_BASE=ngc` ile derleyin:
`akort/training-llm-sft-lora-unsloth:1` ve diğer iki LLM şablonunun imajları.

- Derleme NVIDIA'nın DGX Spark Unsloth tarifini izler: NGC PyTorch tabanı, `--no-deps` ile
  kurulan `unsloth` ve `unsloth_zoo`, xformers yok.
- Uyumu derleme sırasında `training/docker/verify_unsloth.py` denetler.
- Formda **Eğitim arka ucu** `auto` iken Spark Unsloth'u seçer.
- 30B'ye kadar modellerde Unsloth ile `quantization: none` (16-bit LoRA) önerilir: 128 GB
  birleşik bellekte 4-bit yalnızca eğitimi yavaşlatır.
- İlk doğrulama: `make smoke-train-docker t=llm-sft-lora UNSLOTH=1`.
- Uçtan uca: `pytest tests_live/test_live_unsloth.py`.

### 5.4 Başlatma

```bash
./run.sh --spark         # temel + gpu + spark (+ datadir); migration'lar ve seed dahil
make agent               # ayrı bir terminal ya da servis: docker0 adresi + token
make smoke-train-docker  # konteyner yolunu uçtan uca deneyin
```

Profil `.env`'e yazıldığı için sonraki `./run.sh`, `make up`, `make backup` ve
`scripts/restore.sh` aynı katmanları kullanır (`make profile` ile görebilirsiniz).

---

## 6. Spark katmanının ayarları (`infra/docker-compose.spark.yml`)

| Ayar | Değer | Neden |
|---|---|---|
| `platform` | `linux/arm64` (bütün servisler) | Yanlış mimarideki bir imaj sessizce emülasyona düşmesin |
| `DEFAULT_HARDWARE_PROFILE` | `dgx-spark-gb10-128gb` (boşsa) | Ölçüm yokken kapasite GB10'a göre hesaplanır |
| `GPU_VRAM_TOTAL_MB` | `${SPARK_GPU_VRAM_TOTAL_MB:-93406}` | Planlama bütçesi ve `max_vram_mb` varsayılanı |
| `TRAINING_CUDA_MEMORY_FRACTION` | 0.75 | §4 |
| `VLLM_GPU_MEMORY_UTILIZATION`, `TRAINING_HOST_MEMORY_RESERVE_MB` | 0.5, 12288 | §4 |
| `TRAINING_MIN_MEM_AVAILABLE_MB`, `TRAINING_MEMORY_WAIT_SECONDS` | 16384, 900 | §4 |
| `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` | 49152 | §4 |
| `CPU_WORKER_MAX_JOBS` | 1 | §4 |
| `UNIFIED_MEMORY_SINGLE_LANE` | true | Konteyner başlatan her iş (eğitim, değerlendirme, dışa aktarım, RAG) GPU kuyruğuna gider ve bellek defterinden geçer. Yukarıdaki tavanların her biri tek başına sığar (tavan + 12 GB pay ≤ 124.542 MiB); bunu `test_every_spark_job_fits_alone_and_jobs_never_overlap` güvenceye alır |
| `GPU_WORKER_MAX_JOBS` | 6 | GPU kuyruğunun yuva sayısı; kaç işin gerçekten yan yana koşacağına bellek defteri karar verir (§4). Bellek bekleyen işler ve oturum başlatmaları da yuva tutar |
| `COMPUTE_PROVIDER`, GPU rezervasyonu | gpu katmanından | worker-gpu ve worker-cpu `local-docker` kullanır |

`max_vram_mb` alanının üst sınırı `TRAINING_MAX_VRAM_MB_LIMIT` ayarıdır (1.048.576);
Spark'ın bütçesinin çok üstündedir. `GPU_VRAM_TOTAL_MB` bu sınırı aşarsa API açılışta durur
ve nedenini yazar.

---

## 7. Telemetri (GB10)

- **Altyapı sayfası:** GPU `NVIDIA GB10`, bellek ≈ MemTotal (~122.500 MB), sürücü ve CUDA
  dolu (CUDA `13.0` biçiminde), `unified_memory=true`, `backend=cuda`.
- **VRAM göstergesi:** birleşik bellekte "kullanılan", sistem havuzunun kullanımıdır
  (MemTotal − MemAvailable); kaynak `memory_source = unified-system-memory` olarak
  kaydedilir. NVML'in GB10'da verdiği tek bellek bilgisi olan süreç başına GPU belleği
  `process_memory_mb` alanındadır.
- Kullanım yüzdesi, sıcaklık ve güç bellekten **bağımsız** okunur; desteklenmeyen bellek
  sorgusu bunları düşürmez. Yalnızca NVML'in açıkça "Not Supported" demesi birleşik bellek
  sayılır; başka bir hata (kaybolan bir GPU) bellek değerini **bilinmiyor** bırakır, bir
  değer uydurmaz.
- **Donanım sayfası:** ajan (docker0 + token) varsa kaynak `host-agent`'tır; profil
  `backend=cuda`, `unified_memory=true` ve compute capability `12.1` gösterir. API
  konteyneri GPU'yu görmez: ajan yoksa Spark katmanının seçtiği `dgx-spark-gb10-128gb`
  profili (kaynak `configured`) kullanılır.

---

## 8. Doğrulama kontrol listesi

Her adım bir öncekine dayanır; başarısız olan adımda durun ve bildirin.

**Testlerde kullanılan DGX Spark'taki sonuçlar.** 1–4, 6–8, 12, 14–25 ve 27–32. adımlar
geçti; canlı test modüllerinin hepsi de geçti (atlanan testler koşullara bağlıdır). 9–11.
adımlar elle koşulmadı; bitsandbytes ve CUDA tavanı bunun yerine platformun kendi
testleriyle denendi. O makineye earlyoom (adım 5) kurulmadı; 26. adım için iki Spark
gerekir. Bu sırada ölçülenler:

- Eğitim aralığı: 1,5B'den 32B'ye bf16 LoRA (32B'de tepe ~69 GB, en düşük boş bellek
  40 GB) ve 4-bit QLoRA ile 72B (56,2 GB tahmine karşı 56,4 GB tepe, 107 token/s).
  Makine hiçbir koşuda kilitlenmedi.
- OOM yolu (adım 20): GPU worker'ı kabuk değişkeniyle
  `TRAINING_CUDA_MEMORY_FRACTION=0.1` (12 GB) olarak başlatıldı. 7B bir modeli bf16
  yüklemek `oom` (exit 2) ile düştü ve host ayakta kaldı; yeniden deneme 4-bit ile
  tamamlandı. Yükleme sırasında düşen iş 4-bit'e geçer; dizi uzunluğu kısaltılmaz. Kabuk
  değişkeni olmadan worker 0,75'e döndü ve `.env` değişmedi.
- Bağlantısı kopan iş (adım 21): eğitim 65. adımdayken
  `docker restart akort-worker-gpu-1` işi 4 saniye içinde `orphaned` yaptı; bir mesaj ve
  **Devam ettir** önerisi çıktı. Devam işi 50. adımdaki checkpoint'ten 400. adıma kadar
  sürdü.
- Eşzamanlılık (adım 23): eğitim sırasında istenen bir GGUF dışa aktarımı kuyrukta 3 dk
  11 sn bekledi, eğitim bitince başladı ve 20 sn'de bitti. İki iş üst üste binmedi; en
  düşük boş bellek 112,9 GB oldu.
- Disk (adım 24): %14 dolu. Yedek (adım 25): yedekleme ve geri yükleme tatbikatı veri
  yazılırken geçti; geri yükleme 94 sn sürdü.

**A. Sistem ve sürücü**

1. `cat /etc/os-release; uname -m` → Ubuntu 24.04 tabanlı DGX OS, `aarch64`.
2. `nvidia-smi` → sürücü 580.x, CUDA 13.0, "Memory-Usage: Not Supported" (beklenen).
   `nvidia-smi --query-gpu=name,compute_cap --format=csv` → `NVIDIA GB10, 12.1`.
3. `grep -E 'MemTotal|MemAvailable' /proc/meminfo` → toplamı kaydedin (test makinesinde
   yaklaşık 119,7 GiB). GB10 profili (124.542 MiB) ve varsayılan
   `SPARK_GPU_VRAM_TOTAL_MB` bu değerden gelir; büyük bir fark görürseniz bildirin.
4. `df -h / /var/lib/docker`; `docker compose version`; `cat /etc/docker/daemon.json`;
   `docker info | grep -i -A3 runtime`; `docker version` (API ≥ 1.45);
   `stat -c %g /var/run/docker.sock`.
5. `swapon --show`; earlyoom kurulu ve etkin (§4).

**B. Konteyner ve GPU**

6. `docker run --rm --gpus all nvcr.io/nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi`.
7. NVML davranışı (worker imajıyla, `--gpus all`): `nvmlDeviceGetMemoryInfo` →
   NotSupported **beklenir**; `GetUtilizationRates`, `GetTemperature`, `GetPowerUsage` ve
   `GetComputeRunningProcesses`'in ne döndürdüğünü kaydedin
   (`backend/app/services/nvml_telemetry.py` bunu bekler; farklıysa bildirin).
8. `docker run --rm --gpus all --ipc=host nvcr.io/nvidia/pytorch:25.11-py3 python -c "import torch;
   print(torch.__version__, torch.cuda.get_device_capability(), torch.cuda.mem_get_info());
   a=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16); print((a@a).float().norm())"`.
9. Aynı konteynerde `pip install "bitsandbytes==0.50.2"` + `python -m bitsandbytes`;
   tiny-random Llama'yı `load_in_4bit` ile yükleyip 5 adım LoRA koşun;
   `pip list | grep torch` ile torch'un **değişmediğini** doğrulayın.
10. Bellek sınırı testi: `torch.cuda.set_per_process_memory_fraction(0.2)` ile konan sınırı
    aşan bir tahsis `OutOfMemoryError` vermeli ve host yanıt vermez hale **gelmemelidir**.
    (Sınırsız ~400 GB'lık bir tahsisi **DENEMEYİN**.)
11. cgroup testi (bilgi için): `--memory=8g` bir konteynerde 12 GB CUDA tahsisi. Kaynakların
    söylediği gibi `OOMKilled` olmuyor mu? Sonucu kaydedin.
12. vLLM: `vllm/vllm-openai:v0.28.0` ile Qwen2.5-0.5B, `--gpu-memory-utilization 0.3`;
    başlangıç sırasında `watch -n1 grep MemAvailable /proc/meminfo` ile izleyin. Ardından
    platformda: Çıkarım → Yeni oturum (Qwen2.5-0.5B, varsayılan ayarlar) → hazır olunca
    sohbet edin, kapasite ölçümünü (1/4/8) çalıştırın ve rapor zip'ini indirin; oturum
    açıkken bir eğitim başlatın ve iş logunda CUDA tavanının düştüğünü
    (`MTP_CUDA_MEMORY_FRACTION`) görün.
13. llama.cpp: CPU için `llama-quantize`'ı derleyin, küçük bir modelde
    `convert_hf_to_gguf.py` çalıştırın ve `llama-cli` ile bir yanıt alın.

**C. Platform**

14. `make build-training-spark` (ya da çekilen imajlar) → her `akort/*` imajı `arm64`;
    toplam boyutu `docker system df` ile kaydedin.
15. `make up-spark`; `curl -s localhost:8000/health/ready`; kovaların oluştuğuna bakın
    (`./scripts/compose.sh logs api | grep s3.bucket`; ayrı bir `minio-init` yoktur).
16. Worker logunda `worker.docker_unreachable` **yok**; ayrıca
    `./scripts/compose.sh exec worker-gpu python -c "import docker; c=docker.from_env();
    print(c.ping(), c.api.api_version)"` → `True`, API ≥ 1.45 (`worker-cpu` için de
    aynısı).
17. `make smoke-train-docker` → `PASSED`: iş dizini ve HF önbelleği gerçek daemon'da
    doğrulanır, bitsandbytes 4-bit ile denenir. Çıktıda `Hardening applied` satırı
    olmalıdır (özel IPC, `cap_drop ALL`, `no-new-privileges`, süreç sınırı, salt okunur
    kök). Bir imaj salt okunur köke yazmaya çalışıp düşerse (örneğin `/root/.cache`), hata
    ayıklarken bir süreliğine `.env`'de `JOB_READ_ONLY_ROOTFS=false` verebilirsiniz; diğer
    sıkılaştırmalar açık kalır. Kalıcı çözüm, imajın yazdığı yolu `/tmp`'ye ya da
    `$HOME`'a taşımaktır.
18. Altyapı sayfası: GPU `NVIDIA GB10`, bellek ~119,7 GiB, `unified_memory=true`, sürücü
    ve CUDA dolu, telemetri grafiği güncelleniyor. Donanım sayfası: profil kaynağı
    `host-agent` ya da `configured`, backend `cuda`, compute capability 12.1.
19. Eğitim: `llm-sft-lora`, Qwen2.5-0.5B, `4bit-nf4`, `max_steps=20`. Konteyner logunda
    `[memory_guard] CUDA memory cap: fraction 0.75` görünür; model paylaşılan önbelleğe
    iner ve ikinci koşuda yeniden inmez; loss düşer, checkpoint S3'tedir ve MLflow açıksa
    koşu oradadır. Aynısını `none-bf16` ile tekrarlayın; ön-uçuş kapasitesi Donanım
    sayfasıyla aynıdır.
20. OOM yolu: `.env`'de `TRAINING_CUDA_MEMORY_FRACTION=0.1`, `make up-spark`, büyük bir
    `max_seq_length` → exit 2, `oom`, otomatik küçültmeyle bir yeniden deneme oluşur;
    **host ayakta kalır**. Sonra satırı silin (0,75'e döner).
21. İptal, checkpoint'ten devam ve bağlantısı kopan işin tespiti
    (`docker restart <worker-gpu>`): [nvidia-linux.tr.md](nvidia-linux.tr.md), §5.2–5.5.
22. Dışa aktarım zinciri: adapter-only, merged-safetensors, gguf (Q4_K_M, `llama-cli` ile
    yanıt), vllm-ready (sonuç `gpu_memory_utilization` ≤ 0,5'i ve nasıl seçildiğini
    gösterir, host kilitlenmez), huggingface-hub hedefi YALNIZCA hazır olmayan bir
    versiyonla (engellenmelidir), bundle-zip; RAG indeksleme.
23. Eşzamanlılık: eğitim koşarken bir GGUF dışa aktarımını kuyruğa alın ve
    `watch grep MemAvailable /proc/meminfo` ile izleyin. Boş bellek 16 GB'ın altındaysa
    worker logunda `local_docker.waiting_for_memory` görünmelidir; GGUF konteyneri 48 GB'ı
    aşarsa host değil konteyner `OOMKilled` ile düşmelidir.
24. Disk: 5 koşudan sonra `docker system df`, `/srv/akort/*`'ın (ya da volume'lerin)
    boyutları, %85 eşiği ve çalışma alanlarının temizlendiği.
25. Yedek: `make backup` + `make restore-drill b=backups/<zaman>` (mc gerekmez).

**D. İki Spark (varsa)**

26. `ibdev2netdev`, QSFP bağlantı hızı (200 Gb/s) ve NVIDIA'nın `connect-two-sparks`
    playbook'undaki NCCL `all_reduce_perf` testi. Yalnızca bilgi içindir: Akort iki
    Spark'ı henüz birlikte kullanmaz (§11).

**E. Özellik denetimi (`make spark-check`)**

`make spark-check` NVIDIA'da önce `make smoke-train-docker`'ı (adım 17), ardından
`tests_live/test_live_new_features.py`'yi koşar. Modül Mac'te de koşar; Spark'taki fark,
motorların konteynerde çalışmasıdır. Kurulum demo hesap açmadığı için testler yönetici
hesabıyla (`.env` → `SEED_ADMIN_EMAIL` / `SEED_ADMIN_PASSWORD`) geçici
`qa-live-researcher@` ve `qa-live-viewer@` hesaplarını açar. Parolaları her oturumda
rastgele üretilir ve hiçbir yere yazılmaz; oturum sonunda hesaplar pasife alınır. Yönetici
parolasını arayüzden değiştirdiyseniz: `AKORT_ADMIN='eposta:parola' make spark-check`.
Başarısız olan testte durun ve bildirin:

27. **Gömme ve yeniden sıralama oturumu** (ADR-0016): `bge-m3` ve `bge-reranker-v2-m3`
    oturumları `akort/rag-index:1` imajında, `pooling` motoruyla açılır. İmajda
    `serve_pooling.py` bulunmalıdır (imajlarınızı kendiniz derliyorsanız
    `make build-training-spark` ile yeniden derleyin). Gömme 1024 boyutludur ve anlamca
    yakın metinler daha benzer çıkar; yeniden sıralama ilgili belgeyi üste koyar; gömme
    oturumuna giden bir sohbet isteği `inference_wrong_engine` (409) alır.
28. **Belgelerle sohbet:** arayüzde bir indeks seçip soru sorun. Yanıtın altında kaynaklar
    ve **Kaynak desteği** görünür. Oturumdaki sorgu vektörü değerlendirmedekiyle aynı
    çıkar (testlerde kullanılan Mac'te 150 sorgunun 150'si aynı sırayı verdi).
29. **Talimat izleme sınaması** bir vLLM oturumuna karşı 12 sınamayı hatasız tamamlar.
    Oturum açıkken eğitim ön kontrolü `inference_sessions_reserve_memory` bilgisini verir
    ve oturumun payını kapasiteden düşer.
30. **Talimat izleme koruması** CUDA'da eğitim sırasında üretim yapar:
    `eval/instruction_pass_rate` metriği taban modelle (adım 0) başlar. Koruma koşuyu
    durdurursa elinizde korumayı geçen son durumun checkpoint'i kalır. 4-bit QLoRA'da
    bellekte tutulan kopya LoRA ağırlıklarıdır (taban 4-bit kalır).
31. **Kaynağa dayanma:** `POST /api/v1/rag/grounding`, kaynaklarda olmayan bir sayıyı
    işaretler. Uçtan uca RAG değerlendirmesinin **Yanıt kalitesi** panelinde **Kaynak
    desteği** görünür.
32. **Kuyruk önceliği:** kuyrukta iki eğitim varken `priority` değeri küçük olan (API'den
    verilir) önce başlar; **Kuyruk sırası** bunu gösterir. Test GPU'yu bir işle tutar,
    arkasına önceliği 500 ve 10 olan iki iş koyar ve 10'un önce başladığını denetler.

NGC tabanı x86 tabanından farklı olduğu için Spark'ta şunlara da bakmaya değer:

- Triton NGC imajında bir C derleyicisi bulur (x86 tabanına gcc eklenir).
- `make build-training-unsloth` sürüm denetiminden geçer ve
  `make smoke-train-docker UNSLOTH=1` (SmolLM2-135M ile) geçer.
- vLLM payı birleşik bellekte doğru hesaplanır.
- Ses sınıflandırma varsayılan ayarlarla öğrenir (loss ln 4'ün altına iner).
- Ajan yokken Donanım sayfası GB10'u worker'ın ölçümünden gösterir.

---

## 9. Bilinen riskler

| Risk | Olasılık | Etki | Azaltma |
|---|---|---|---|
| Birleşik bellekte host kilitlenmesi | Yüksek (büyük model, yanlış batch boyutu, vLLM) | Kritik | §4 korumaları, tek şerit ve bellek defteri, earlyoom; gerekirse kontrol düzlemini ayırmak (§2, alternatif) |
| Tavanın kapsamadığı tahsisler (cuBLAS, NCCL, vLLM motor süreci) | Orta | Kilitlenme | Oranı 0,75'in üstüne çıkarmayın; vLLM oranı ayrı hesaplanır |
| NVML'den tepe VRAM ölçümü yok | Kesin | Kalibrasyon paylaşılan havuzun gürültüsünü de alır | Bir koşunun tepesi, iş başlamadan önceki havuz kullanımı düşülerek kaydedilir; koşu sırasında başka süreçlerin yol açtığı değişimler yine içindedir. Henüz yapılmadı: reporter'dan `torch.cuda.max_memory_reserved()` (§11) |
| 273 GB/s bellek bant genişliği | Kesin | Büyük modellerin eğitimi ve yanıt üretimi yavaştır | Beklentiyi buna göre kurun; sunumu ayrı bir makineden yapın |
| Disk: NGC PyTorch ~9,6 GB + vLLM imajı (sıkıştırılmış; açılınca yaklaşık 2×) + 20 imaj + HF önbelleği (Qwen3.6 NVFP4 ~20 GB) | Yüksek (1 TB'lık modelde) | %85 eşiği erken aşılır | 4 TB; `AKORT_DATA_DIR` ile ayrı veri dizinleri; saklama politikası |
| Sürücü/CUDA kayması: NGC etiketi host'taki CUDA'dan yeni olabilir | Orta | JIT ya da özellik hataları | Playbook'un etiketini (25.11, CUDA 13.0.2) sabit tutun; yükseltmeyi önce 8–9. adımlarla deneyin |
| MinIO topluluk çatalının geleceği | Kesin | Güvenlik yamaları kesilebilir | S3 uyumlu bir alternatife geçiş ([nvidia-linux.tr.md](nvidia-linux.tr.md), §2.3) |
| Worker'dan Docker erişimi | Düşük | Ele geçirilen bir worker konteyner başlatabilir | Soket yalnızca salt okunur `docker-proxy`'ye bağlıdır; exec, build ve system uçları kapalıdır. Henüz yapılmadı: rootless Docker ya da ayrı bir çalıştırıcı |

---

## 10. Doğrulanması gereken varsayımlar

Kod, Spark hakkında bu noktalara dayanır. Parantez içindeki kontrol listesi adımları
bunları doğrular. Testlerde kullanılan DGX Spark'ta §8'de özetlenen kontrol listesi
çalışması bunların çoğunu doğruladı; earlyoom (madde 11) o makineye kurulmadı. Bir DGX OS,
sürücü ya da NGC yükseltmesinden sonra yeniden doğrulayın.

1. NGC 25.11 tabanında `requirements-train-ngc.txt` kurulumu çelişkisiz biter; `pip` torch
   ya da torchvision'ı değiştirmez; `protobuf<6` düşürmesi NGC bileşenlerini bozmaz.
2. transformers 5.27.1, peft 0.22.0, trl 1.13.0 ve accelerate 1.15, PyTorch 2.10 (NGC) ile
   eğitir; datasets 5.1.0 sorun çıkarmaz. (Kontrol listesi transformers 5.17.0 ve
   peft 0.21.2 ile koştu, bu sürümlerle henüz koşmadı.) Unsloth imajında transformers
   5.17.0 ve datasets 4.8.5 kalır. Unsloth imajı
   (`unsloth==2026.10.2`) derlenir, `verify_unsloth.py` geçer, `make smoke-train-docker
   UNSLOTH=1` ve `tests_live/test_live_unsloth.py` geçer.
3. bitsandbytes 0.50.2, GB10'da 4-bit NF4 ve `paged_adamw_8bit` çalıştırır (adım 9, 17).
4. `ensure_trainer_user.sh`, NGC PyTorch ve vLLM imajlarında `ubuntu`'yu kaldırıp
   `trainer`'ı (uid 1000) oluşturur; NGC'nin giriş betiği bununla çalışır.
5. GB10'da `torch.cuda.set_per_process_memory_fraction`, sınırı aşan bir tahsiste host'u
   kilitlemeden `OutOfMemoryError` verir (adım 10, 20).
6. GB10'da NVML kullanımı, sıcaklığı, gücü ve süreç listesini gerçekten döndürür; bellek
   hatasının kodu `NVML_ERROR_NOT_SUPPORTED`'tır (3) (adım 7).
7. Konteyner içindeki `/proc/meminfo` host'un değerini gösterir (LXCFS yok). Telemetri
   yedeği, başlatma kapısı ve vLLM oranı buna dayanır.
8. Docker volume alt yolları (API ≥ 1.45) DGX OS'teki Docker sürümüyle çalışır; çalışmazsa
   `.env`'de `AKORT_DATA_DIR` tanımlayın.
9. `vllm/vllm-openai:v0.28.0` içine peft 0.18.1 kurulur; vLLM 0.28 ile `LLM(...)` API'si
   dışa aktarım betiğiyle, `vllm serve` bayrakları (`--moe-backend`,
   `--language-model-only`, `--speculative-config`, `--attention-backend`) da çıkarım
   oturumunun bayrak listesiyle (`training/inference/serve.py`) uyumludur. Qwen3.6 hazır
   ayarıyla bir oturum açılır; sohbet ve kapasite ölçümü (1/4/8) geçer.
10. llama.cpp (sabitlenmiş commit) aarch64'te `GGML_NATIVE=OFF` ile derlenir ve ürettiği
    GGUF x86'da da yüklenir.
11. earlyoom ayarı, eğitim süreçlerini kilitlenmeden önce öldürür.
12. Bellek değerleri (0,75, 16 GB kapısı, 12 GB pay, 48 GB, 0,5) ilk güvenli değerlerdir;
    kendi makinenizde ölçerek ayarlayın.
13. `pgsty/minio` arm64 imajı çalışır (kovalar, yedek, geri yükleme tatbikatı).

---

## 11. Henüz yapılmayanlar

| Konu | Açıklama |
|---|---|
| Profile ve mimariye göre yetenekler | Yetenekleri arka uca göre değil donanım profiline ve mimariye göre belirlemek (Blackwell fp8, aarch64'te flash-attn yok, GPTQ/AWQ/HQQ "doğrulanmadı" olarak işaretli); `usable_memory_fraction`'ı ölçümden almak |
| NVML'siz tepe VRAM | Reporter `torch.cuda.max_memory_reserved()` değerini düzenli olarak bildirmeli |
| Daha geniş bir duman testi | Duman testine dışa aktarım (adapter, merged, GGUF) ve RAG indeksleme adımları; CI'da GPU'lu bir çalıştırıcı |
| Yalnızca worker içeren compose dosyası | `infra/docker-compose.worker.yml`: yalnızca worker'lar, uzaktaki Postgres, Redis, S3 ve MLflow'a TLS ile bağlı (§2'deki alternatif); tek bir ekip sunucusu için gerekmez |
| NVFP4 ve TensorRT-LLM dışa aktarımı | TensorRT-LLM oturum motoru olarak zaten var (`engine: auto \| vllm \| tensorrt-llm`); Spark'ta imajını NGC tabanıyla derleyin: `make build-inference-trtllm TRTLLM_BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1`. Yapılacaklar: bir Spark'ta aynı modeli iki motorda kapasite ölçümünden geçirip `auto`'nun neye karar verdiğini görmek ve bir Blackwell NVFP4 / TensorRT-LLM dışa aktarım hedefi |
| Grafana'da GPU metrikleri | DCGM exporter + Grafana (önce DCGM'nin GB10 desteği doğrulanmalı) |
| İki Spark | `torchrun`/FSDP, ConnectX-7 RoCE, NCCL. Çok düğümlü eğitim yalnızca ConnectX-7 ile kablolanmış iki Spark'ta anlamlıdır. Bir Spark'ı bir x86 masaüstüyle birleştirmek anlamlı değildir: test ağında Wi-Fi üzerinden yaklaşık 28 ms ve 27 MB/s ölçüldü, iki makinenin mimarisi de farklıdır. Tek makine içinde kart seçimi zaten çalışıyor (ADR-0018) |
| Bir kuruma model sunmak | Kotası, izlemesi ve earlyoom'u olan ayrı, sürekli açık bir vLLM servisi (ADR-0014). Geliştirme amaçlı çıkarım oturumları (oturum, sohbet, kapasite ölçümü, oturuma karşı değerlendirme, rapor) mevcuttur |
