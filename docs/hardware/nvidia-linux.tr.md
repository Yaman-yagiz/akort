# Arch Linux + NVIDIA GPU — Kurulum ve İlk Koşu Rehberi

[English](nvidia-linux.md)

> Bu rehber bir RTX 4060 (8 GB) üzerinde yazılmıştır ve örnek çıktılar o
> makineden alınmıştır. Platform belirli bir karta bağlı değildir; donanım
> ölçülür ve kapasite hesabı sizin kartınıza göre yapılır.

> Bu rehber, projeyi **sıfırdan** bir Arch Linux makinesine kurup Faz 3'ün
> kabul kriterlerini doğrulamaya kadar götürür. macOS kurulumundan farklı
> olan her yer işaretlidir.
>
> Neden önemli: bu makinede (macOS) her şey **`local-process`** yoluyla
> doğrulandı. Arch'ta devreye girecek olan **`local-docker`** yolu — gerçek
> konteyner sözleşmesi — henüz hiç koşmadı. Bu rehber onu kanıtlamak içindir.
>
> **2026-09-26 güncellemesi:** Arch/DGX Spark değerlendirmesi, ilk eğitimden
> önce takılacak beş engel buldu ve hepsi bu sürümde giderildi (kod + birim
> testleri; gerçek NVIDIA makinesinde henüz koşmadı): MinIO imajları artık
> çekilemiyordu (§2.3), worker Docker soketine erişemiyordu (§2.2), eğitim
> konteyneri iş dizinini boş görüyordu ve model önbelleği yazılamıyordu
> (§3.1), HF Hub export'u ve RAG indeksleme allowlist dışındaydı. Konteyner
> yolunu uçtan uca deneyen `make smoke-train-docker` eklendi (§4).
> NVIDIA DGX Spark için ayrıca: [dgx-spark.tr.md](dgx-spark.tr.md).

---

## 0. Önce bu farkı anlayın

| | macOS (bugün) | Arch (hedef) |
|---|---|---|
| Sağlayıcı | `local-process` | **`local-docker`** |
| Eğitim nerede koşar | Host süreci | **Konteyner içinde** |
| Worker | Host'ta (`make worker-host`) | **Konteynerde** (compose başlatır) |
| Quantization | ❌ bitsandbytes yok | ✅ 4-bit / 8-bit çalışır |
| GGUF | llama.cpp'yi siz kurarsınız | **İmajın içinde gelir** |
| vLLM export | ❌ | ✅ |

Bu, "aynı proje, farklı yol" demek. Arch'ta `make worker-host` **kullanmayacaksınız**.

---

## 1. Donanım ve sürücü

```bash
sudo pacman -S --needed nvidia-open nvidia-utils nvidia-container-toolkit \
                        docker docker-compose git base-devel

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"     # oturumu kapatıp açın
```

> Arch'ta 590 sürücüsüyle `nvidia` paketi **`nvidia-open`** ile değiştirildi
> (açık çekirdek modülleri, Turing ve sonrası). Pascal ve öncesi kartlar için
> AUR: `nvidia-580xx-dkms`. Eski rehberlerdeki `pacman -S nvidia` artık
> geçerli değildir.
>
> `nvidia-container-toolkit` **AUR'da değil**, resmi `extra` deposunda.
>
> Sürücü kurulumundan sonra **yeniden başlatın**. Aksi halde konteynerler
> `Failed to initialize NVML: Driver/library version mismatch` verir.
>
> Docker Engine **26 veya üstü** olmalı (API ≥ 1.45): eğitim konteynerine iş
> dizini volume alt dizini olarak bağlanır (§3.1). `docker version` ile
> denetleyin; eskiyse `.env`'de `AKORT_DATA_DIR` (host dizini kipi) kullanın.

### RTX 50xx (Blackwell, sm_120) kartlar

Varsayılan eğitim tabanı `pytorch/pytorch:2.6.0-cuda12.4` Ampere/Ada
(RTX 30xx/40xx) içindir; Blackwell çekirdeği yoktur ve RTX 50xx'te
`no kernel image is available` verir. RTX 50xx'te imajları **NGC tabanıyla**
derleyin (CUDA 13.1, PyTorch 2.10; linux/amd64 + linux/arm64, DGX Spark ile
aynı taban):

```bash
make build-training-all build-export TRAINING_BASE=ngc
```

NGC tabanı sürücü ≥ 580 ister (`nvidia-open` 590+ bunu karşılar).

### ✅ Doğrulama 1 — GPU konteynerden görünüyor mu

```bash
nvidia-smi                                   # host'ta çalışmalı
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

**İkincisi çalışmadan devam etmeyin.** Sonraki her adım buna bağlı.

---

## 2. Projeyi çekin ve yapılandırın

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./scripts/init_env.sh --profile nvidia            # yalnızca bu makine
./scripts/init_env.sh --profile nvidia --lan      # ya da ofis ağına aç (ikinci sunucu)
```

`.env`'i kurulum profili üretir ([install.tr.md](../install.tr.md)); `./run.sh --nvidia` ilk
çalıştırmada aynısını yapar:

- `AKORT_PROFILE=nvidia`, `COMPUTE_PROVIDER=local-docker` ve Linux'ta `DOCKER_GID`
  (§2.2).
- `SECRET_KEY`, Postgres/MinIO/Grafana parolaları ve ilk yönetici parolası
  **rastgele**; yönetici parolası bir kez ekrana yazılır.
- `--lan` verilirse web ve S3 API ofis ağına açılır, `S3_PUBLIC_ENDPOINT` sunucu
  adıyla kurulur ve `ENVIRONMENT=prod` olur (varsayılan sırla açılmaz).

Elle değiştirmeniz gerekmez. İsteğe bağlı olanlar:

```ini
# Boş bırakın: donanım ölçülür. Aşağıdaki değer yalnızca örnektir.
GPU_NAME=""
GPU_VRAM_TOTAL_MB=8188
# Kalıcı veri ayrı diskte (katman kendiliğinden eklenir)
AKORT_DATA_DIR=/srv/akort
```

`TRAINING_PYTHON`, `LLAMA_CPP_DIR` ve `LLAMA_QUANTIZE` boş kalmalı: bunlar Mac'teki
host yolu içindir; Arch'ta llama.cpp dışa aktarım imajının içinde gelir.

> `SECRET_KEY` sonradan değişirse **kayıtlı token'lar çözülemez** ve yeniden
> girilmeleri gerekir. Betik mevcut bir `.env`'in sırlarına hiç dokunmaz.

### 2.2 Docker erişimi: soket vekili

Worker'lar (`worker-gpu`, `worker-cpu`) eğitim/export konteynerlerini Docker
üzerinden başlatır, ama soketi görmezler: Docker'a `docker-proxy` hizmetiyle
(`DOCKER_HOST=tcp://docker-proxy:2375`, iç `akort_docker_api` ağı) bağlanırlar.
Soket yalnızca vekilde ve salt okunur bağlıdır; vekil yalnızca konteyner, imaj,
ağ, birim, info, sürüm ve ping bölümlerini açar (exec, build, swarm, sistem 403).
(2026-10-08 öncesinde worker'lar soketi doğrudan bağlıyor, `DOCKER_GID` ile
soketin grubuna ekleniyordu; `DOCKER_GID` artık yalnızca host'ta koşan worker
içindir.)

Worker açılışta Docker'a erişemezse logda nedeni ve çözümüyle
`worker.docker_unreachable` yazar — ilk eğitimi beklemeden görürsünüz.

### 2.3 MinIO imajı

MinIO 2025-10'da yalnızca kaynak kod dağıtımına geçti; `quay.io/minio/*` ve
`minio/*` imajları artık anonim çekilemiyor (401). Compose bunun yerine
Pigsty'nin topluluk çatalını (`pgsty/minio`) **etiket + digest** ile sabitler:
aynı MinIO kod tabanı ve veri biçimi (mevcut veri olduğu gibi okunur),
linux/amd64 + linux/arm64. Kurum aynası ya da kendi derlemeniz için
`.env`'de `MINIO_IMAGE=` ile değiştirin. Yedek/geri yükleme artık `mc`
imajına bağlı değildir (API imajındaki boto3 ile, bkz.
`docs/backup.md`). Uzun vadede S3 uyumlu alternatifler (SeaweedFS,
Garage, RustFS) değerlendirilebilir: platform yalnızca S3 API'si (boto3 +
endpoint) kullanır.

### 2.4 İş konteynerlerinin S3 kimliği ve ağ çıkışı

**S3 kimliği (`S3_CREDENTIAL_MODE`, varsayılan `scoped`).** Eğitim,
değerlendirme, export ve RAG konteynerleri artık MinIO **root** kimliğini
almaz. Worker her iş için MinIO STS `AssumeRole` ile **yalnızca o işin
öneklerine** yetkili, süreli bir kimlik alır (`AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`):

| İş | Yazar | Okur |
|---|---|---|
| Eğitim | `artifacts/runs/<koşu>/` | devam / başlangıç checkpoint'i; ses şablonlarında `cache/audio-features/<içerik hash>/` |
| Değerlendirme | `artifacts/evaluations/<id>/` | ölçülen checkpoint |
| Export | `exports/exports/<versiyon>/<hedef>/<iş>/` | kaynak checkpoint; HF Hub'da kaynak export |
| RAG | `artifacts/rag/<iş>/` (log) | — |

Başka koşunun verisi, kovanın tamamının listelenmesi, `datasets` kovası ve
silme **reddedilir**. STS'den kimlik alınamazsa iş **başlatılmaz**
(`failed` / `infrastructure`, nedeni mesajda); root'a sessizce düşülmez.
Kimliğin ömrü değerlendirme, export ve RAG için `SCOPED_CREDENTIALS_TTL_HOURS`
(varsayılan 72 saat), eğitim için `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS`
(varsayılan 168 saat). Çalışan kimlik yenilenmez; eğitim ömrü en uzun
eğitiminizden kısa olmamalı. `S3_CREDENTIAL_MODE=root` eski davranıştır ve
worker bir kez uyarı yazar.

> Eğitim imajları oturum anahtarını okuyan `training/common/reporter.py` ile
> derlenmiş olmalı. Bu sürüme geçerken **`make build-training-all
> build-export`** (RAG için `akort/rag-index` dahil) yeniden çalıştırın;
> eski imaj geçici kimlikle S3'e yazamaz.

**Ağ çıkışı (`ALLOW_TRAINING_EGRESS`, varsayılan `true`).** `false` yapılırsa
iş konteyneri `akort_isolated` ağında koşar. Bu ağ compose'ta
`internal: true` tanımlıdır: varsayılan ağ geçidi yoktur, konteyner
internete çıkamaz; ağda yalnızca MinIO, MLflow ve API vardır (Postgres ve
Redis yoktur). Hugging Face çevrimdışı kipe alınır (`HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1`): taban model paylaşılan HF önbelleğinde
(`akort_hf-cache`) olmalıdır. Ön-uçuş, önbellekte olmayan modeli iş
kuyruğa girmeden hata olarak söyler. HF Hub'a yayın (export) tanımı gereği
her zaman internete çıkar. Ağ yoksa ya da `internal` değilse worker işi
başlatmaz.

```bash
docker network inspect akort_isolated --format '{{.Internal}}'   # -> true
docker network inspect akort_isolated \
  --format '{{range .Containers}}{{.Name}} {{end}}'                  # minio, mlflow, api
```

Modeli önbelleğe almak için işi bir kez `ALLOW_TRAINING_EGRESS=true` ile
koşturun ya da `akort_hf-cache` volume'üne `hub/models--<org>--<ad>/`
dizinini kopyalayın.

---

## 3. İmajları derleyin

**Bu adım uzun sürer ve ~60 GB yer kaplar** (NGC tabanıyla daha fazla).
Docker 29 imaj katmanlarını ve derleme önbelleğini **containerd'nin deposunda**
tutar (`/var/lib/containerd`); `daemon.json`'daki `data-root` yalnızca
volume'leri ve konteyner kayıtlarını taşır. Kök bölüm küçükse (Arch'ta sık:
ayrı `/home`) ikisini de büyük diske alın, yoksa ilk eğitim imajı kökü doldurur
(`no space left on device`):

```bash
df -h /var/lib/containerd /var/lib/docker   # ikisi de büyük diskte olmalı

# Taşıma (bir kez; servisler 1-2 dk durur)
sudo systemctl stop docker.socket docker.service containerd.service
echo '{ "data-root": "/home/docker" }' | sudo tee /etc/docker/daemon.json  # yeni kurulumda
sudo nvidia-ctk runtime configure --runtime=docker                          # nvidia runtime'ı geri ekler
sudo mkdir -p /etc/containerd
printf "version = 4\nroot = '/home/containerd'\n" | sudo tee /etc/containerd/config.toml
sudo cp -a /var/lib/containerd /home/containerd
sudo systemctl start containerd docker
```

Eski kopyayı ancak imajlar yeni yerden göründükten sonra silin:

```bash
docker image ls                      # imajlar listelenmeli
docker ps                            # konteynerler geri gelmeli (unless-stopped)
sudo rm -rf /var/lib/containerd
```

`version = 4` containerd 2.4'ün biçimidir (`containerd config default | head -1`).
Mevcut kurulumda `daemon.json` satırını atlayın; `nvidia-ctk` dosyadaki diğer
ayarları korur. pacman önbelleği de kökte büyür (CUDA sürümleri 2+ GB):
`sudo pacman -Sc` ve `pacman-contrib` → `sudo systemctl enable --now paccache.timer`.

```bash
make build-training       # temel + LLM SFT + sınıflandırma + embedding + merge
make build-training-all   # yukarıdakiler + tercih, NER, görsel, tablo, ses
make build-export         # llama.cpp (GGUF) ve vLLM dahil
```

LLM LoRA şablonlarının **Unsloth** imajları isteğe bağlıdır ve ayrı derlenir
(lisans nedeniyle `build-training-all`'a dahil değildir, §5.7):
`make build-training-unsloth` → `akort/training-llm-sft-lora-unsloth:1`,
`akort/training-llm-orpo-lora-unsloth:1`, `akort/training-llm-continued-pretrain-unsloth:1`.

Aceleniz varsa **önce yalnızca `make build-training`** yeterli — ilk koşuyu
yapıp yolu doğrularsınız, kalanını sonra derlersiniz.

Notlar:
- Taban `TRAINING_BASE` ile seçilir: `pytorch` (x86_64 varsayılanı) ya da
  `ngc` (RTX 50xx, DGX Spark). Tabanın torch ailesi bir pip kısıt dosyasıyla
  korunur: sonraki hiçbir `pip install` CUDA'lı torch'u değiştiremez.
- Derleme bağlamı depo köküdür; kökteki `.dockerignore` `volumes/`,
  sanal ortamlar ve `node_modules`'u dışarıda tutar (eskiden onlarca GB
  daemon'a gönderiliyordu).
- GGUF imajının Dockerfile'ı (`training/export/Dockerfile.gguf`) `.gitignore`'daki
  `*.gguf` kalıbına takıldığı için depoda yoktu; eklendi. llama.cpp'nin
  dönüştürücü gereksinim dosyası **kurulmaz** (torch'u 2.2.1+cpu'ya
  indiriyordu); yalnızca `gguf-py` kurulur.
- İmajlar **hiçbir zaman çekilmez**: allowlist'teki adlar yerel derleme
  etiketleridir. Yoksa iş "imaj bu makinede yok, derleyin" diye başarısız olur.

### 3.1 Konteyner worker'dan eğitim (Docker-out-of-Docker)

Worker bir konteynerdir ve iş dizinini kendi dosya sistemine yazar
(`/workspaces/<koşu>`); eğitim konteynerini başlatan Docker daemon ise
**host** dosya sistemini görür. Eskiden aynı yol bind edildiği için daemon
host'ta boş, root sahipli bir dizin bağlıyordu: eğitim `config.json`'u
bulamıyor, `output/`'a yazamıyordu. Artık iki kip var:

| Kip | Nasıl | Ne zaman |
|---|---|---|
| Volume (varsayılan) | Eğitim konteynerine **aynı** `akort_workspaces` volume'unun koşu alt dizini bağlanır (`VolumeOptions.Subpath`, Docker Engine ≥ 26). Konteyner yalnızca kendi koşusunu görür | `make up-gpu` |
| Host dizini | `AKORT_DATA_DIR=/srv/akort` (mutlak yol); iş dizini worker'a host'taki **aynı** yolla bağlanır, doğrudan bind edilir. Postgres, Redis, S3, HF önbelleği ve checkpoint'ler de bu dizinin altındadır | `.env`'de `AKORT_DATA_DIR` + `./run.sh` (Engine < 26'da tek yol) |

Host dizini kipini bir kez hazırlayın (uid 1000 = worker ve eğitim
konteyneri kullanıcısı):

```bash
sudo install -d -o 1000 -g 1000 /srv/akort/{workspaces,hf-cache,checkpoints}
sudo install -d /srv/akort/{postgres,redis,s3}
```

Hugging Face önbelleği (`akort_hf-cache` volume'u ya da `/srv/akort/hf-cache`)
eğitim konteynerine `/cache/hf` olarak bağlanır ve `HF_HOME` ona işaret eder:
model bir kez iner, sonraki koşular yeniden indirmez. (Eskiden `HF_HOME=/cache/hf`
geçiriliyor ama bağlanmıyordu; uid 1000 dizini yaratamadığı için indirme
`PermissionError` ile düşüyordu.)

### ✅ Doğrulama 2 — imajlar yerinde

```bash
docker images --format "{{.Repository}}" | grep -E "^akort/(training|export|rag)" | wc -l
```

`build-training-all` + `build-export` sonrası **20** imaj beklenir
(iki taban + 12 eğitim + 5 export/RAG + çıkarım oturumu `akort/inference-vllm`); `build-training-unsloth` ile 3 imaj daha. Allowlist ile Makefile'ın aynı
kümeyi tanımladığı `backend/tests/test_image_allowlist_makefile.py` ile denetlenir.
Düğüm, hangi Unsloth imajlarının hazır olduğunu nabızla bildirir; eğitim formunun
özeti `auto` seçiminde hangi arka ucun koşacağını gösterir.

---

## 4. Ayağa kaldırın

```bash
./run.sh --nvidia
```

Bu; migration'ları uygular, demo veriyi oluşturur ve servisler sağlıklı
olana kadar bekler. Profil `.env`'e yazıldığı için sonraki `make up`, `make backup` ve
`scripts/restore.sh` aynı katmanları (temel + gpu) kullanır; `make profile` gösterir.

### ✅ Doğrulama 3 — sistem sağlıklı

```bash
curl -s localhost:8000/health/ready        # dört bağımlılık da true olmalı
./scripts/compose.sh ps
```

`worker-gpu` konteyneri **çalışıyor** olmalı. macOS'tan farklı olarak
host worker başlatmıyorsunuz. GPU overlay'i hem `worker-gpu`'yu hem
`worker-cpu`'yu `local-docker` yapar (export ve RAG `cpu` kuyruğunda konteyner
başlatır; eskiden `.env`'de `mock` kaldıysa bu işler mock'a gidiyordu).

### ✅ Doğrulama 3b — worker Docker'a erişiyor, konteyner yolu çalışıyor

```bash
./scripts/compose.sh exec worker-gpu python -c "import docker; c=docker.from_env(); print(c.ping(), c.api.api_version)"
# -> True 1.4x   (aynısı worker-cpu için)

make smoke-train-docker          # tiny-random Llama, 5 adım, platformun kendi sağlayıcısıyla
```

`smoke-train-docker` worker-gpu'nun **içinden** gerçek bir eğitim konteyneri
başlatır ve şunları sırayla denetler: Docker soketi, imaj yerelde ve
allowlist'te, eğitim ağı, iş dizini volume'u ve Docker API ≥ 1.45, HF
önbelleği, NVIDIA runtime; sonra konteynerin worker'ın yazdığı `config.json`'u
görüp çıktıyı worker'ın göreceği yere yazdığını (M2) ve modelin paylaşılan
önbelleğe indiğini (M3) doğrular. Son olarak konteynerin sıkılaştırmayla
başladığını (P7: özel IPC, tüm Linux yetkileri düşük, `no-new-privileges`,
süreç tavanı, salt okunur kök) okur. GPU'suz denemek için `CPU=1`. Host dizini
kipi (`AKORT_DATA_DIR`) profilden kendiliğinden gelir. Sıkılaştırma ayarları
`.env.example` → `JOB_*` (salt okunur kök yalnızca hata ayıklarken
`JOB_READ_ONLY_ROOTFS=false` ile kapatılır).

Arayüz: **http://localhost:8080** (ağa açıksa `https://<sunucu>`; kurum içi CA: [install.tr.md](../install.tr.md#tls)) · `admin@example.com` + `.env`'deki `SEED_ADMIN_PASSWORD`

### ✅ Doğrulama 4 — platform GPU'yu görüyor

**Altyapı** sayfasını açın. Düğüm şunları göstermeli:

```
GPU modeli : NVIDIA GeForce RTX 4060
VRAM       : 8188 MB
Sürücü     : <sürüm>    CUDA: <sürüm>
Durum      : Çevrimiçi
```

> `gpu_model` boş veya `backend` yanlışsa telemetri okunamıyordur.
> `docker logs akort-worker-gpu-1` bakın.

### Host ajanı (Linux)

Linux'ta konteynerler ajana `host.docker.internal` = docker0 köprü adresi
(ör. 172.17.0.1) üzerinden gelir; 127.0.0.1'e bağlı ajana ulaşamazlar.
`make agent` Linux'ta docker0 adresini seçer ve ajan orada **token olmadan
başlamaz** (`.env` → `HOST_AGENT_TOKEN`). Güvenlik duvarında 9109'u yalnızca
docker0'dan kabul edin.

Ajan `backend/.venv` varsa onun Python'uyla çalışır (`psutil` ve `pynvml`
hazır; `make setup-backend`). Yoksa sistem `python3`'ü kullanılır. Arch'ın
sistem Python'u `pip install`'u reddeder (PEP 668), paketleri pacman'le kurun:
`sudo pacman -S python-psutil python-nvidia-ml-py`. `pynvml` yoksa ajan
çalışır ama GPU'yu **hiç** göstermez; `make agent` bunu uyarı olarak yazar.

```bash
make agent-once                              # bir kez ölç: "gpus" listesinde kart olmalı
make agent                                   # sürekli; Altyapı → kaynak "host-agent"
```

---

## 5. Faz 3 kabul kriterleri — asıl iş bu

Sözleşme §17 altı kriter sayıyor. Sırayla geçin; her biri bir öncekine dayanır.

> **Arch + RTX 4060 (8 GB), 15 GB RAM, swap yok — 2026-10-07:** QLoRA (4-bit
> bitsandbytes ve Unsloth), iptal, checkpoint'ten devam, kapasite reddi, orphan
> tespiti (worker yeniden başladıktan 6 sn sonra `orphaned`, iş konteyneri
> kalmadı, 43. adımdan 600'e devam) ve izole ağ (`ALLOW_TRAINING_EGRESS=false`)
> geçti. CUDA OOM'da otomatik küçültme de uçtan uca denendi: iş OOM ile
> düştü, batch yarıya inen yeniden deneme tamamlandı. Bütün canlı test
> modülleri geçiyor (§5.8).
>
> **Aynı akşam ikinci tur:** konteynerde ASR, ses ve görüntü sınıflandırma
> eğitildi (ses sınıflandırma önce hiç öğrenmiyordu: reentrant gradient
> checkpointing). `make smoke-train-docker` HF, `UNSLOTH=1` ve `CPU=1` ile
> geçti; mock sağlayıcı kabulü (§5.6) geçti. Katalogdaki 13 model bu kartta
> gerçek eğitimle ölçüldü. İş konteynerlerine otomatik host RAM sınırı geldi;
> RAG modülündeki büyük gömme işi artık host'u değil kendi cgroup'unu
> doldurup duruyor. Değişikliklerden sonra canlı modüllerin hepsi yeniden
> geçti. Gerçek geri yükleme (`scripts/restore.sh --yes`) da geçti:
> yedekten sonra yazılan proje ve nesne silindi, token'lar çözüldü
> (`docs/backup.md`).

### 5.1 Gerçek QLoRA koşusu

**Eğitimler → Yeni eğitim**

```
Şablon      : llm-sft-lora
Veri seti   : Cybersecurity SFT (instruction)
Taban model : Qwen2.5 0.5B Instruct
Konfigürasyon: VARSAYILANLARI BOZMAYIN
```

macOS'ta `quantization: none` yapmak zorundaydınız. **Arch'ta gerek yok** —
varsayılan `auto` burada model bf16'ya sığıyorsa bf16 LoRA, sığmıyorsa
`4bit-nf4` (QLoRA) seçer; `paged_adamw_8bit` de çalışır. QLoRA'yı ilk kez
burada koşturacaksınız (3B ve üstü 8 GB'de QLoRA'ya düşer).

**Beklenen:** loss düşer, checkpoint MinIO'ya yazılır, MLflow'da run görünür.

### 5.2 Çalışan koşuyu iptal et

Koşu sürerken **Eğitimi iptal et** → adını yazın → gerekçe girin.

**Beklenen:** konteyner mevcut adımı bitirir, checkpoint yazar, durum
`cancelled` olur. Zorla öldürülmez.

### 5.3 Checkpoint'ten devam et

İptal ettiğiniz koşuda **Checkpoint'ten devam et** → son checkpoint.

**Beklenen:** yeni koşu o adımdan başlar ve tamamlanır.

### 5.4 Kapasiteyi aşan konfigürasyon kuyruğa alınmaz

Bilerek bozun: `max_seq_length: 4096`, `per_device_batch_size: 8`, 7B model.

**Beklenen:** ön-uçuş kırmızı bölge gösterir, **Kuyruğa al** kilitlenir ve
somut öneri çıkar ("`max_seq_length`'i 1024'e düşürün" gibi).

### 5.5 Orphan tespiti

Koşu sürerken:

```bash
docker restart akort-worker-gpu-1
```

**Beklenen:** bir dakika içinde iş `orphaned` olur, **Altyapı → Bağlantısı
kopan job'lar** listesinde çıkar ve **Devam ettir** önerilir.

### 5.6 Mock sağlayıcı aynı akışı koşar

`nvidia` profilinde GPU katmanı (`infra/docker-compose.gpu.yml`) API ve
worker'lar için `COMPUTE_PROVIDER=local-docker`'ı sabitler; `.env`'de `mock`
yazmak etkisizdir. Mock'u GPU katmanı olmadan, `.env`'e dokunmadan açın:

```bash
AKORT_PROFILE=demo COMPUTE_PROVIDER=mock ./scripts/compose.sh up -d api worker-gpu worker-cpu
# deneme bitince normal katmanlara dönün:
./scripts/compose.sh up -d api worker-gpu worker-cpu
```

**Beklenen:** aynı akış uçtan uca çalışır, konteyner başlatılmaz, üretilen
versiyonlar **DEMO** rozetli olur (`is_mock`) ve **promote edilemez**.
Hedef model adı verilmezse (`fine_tuned_model_name`) versiyon oluşmaz; bu
gerçek sağlayıcıda da böyledir. Mock kayıtlı bir koşuyu oynatır, `max_steps`
uygulanmaz.

> Arch, 2026-10-07: iş `completed`, konteyner yok, versiyon 1 `is_mock: true`,
> promote kapısı `mock_version` ile reddetti; ardından `local-docker`'a dönüldü.

---

### 5.7 Unsloth arka ucu (LLM LoRA / QLoRA hızlandırma)

LLM şablonlarında (`llm-sft-lora`, `llm-orpo-lora`, `llm-continued-pretrain`) formda
**Eğitim arka ucu** alanı vardır:

| Seçim | Ne olur |
|---|---|
| `auto` (varsayılan) | Düğümde NVIDIA GPU (sm_70+) ve Unsloth imajı varsa, quantization `4bit-nf4` ya da `none` ise ve mimari destekleniyorsa (llama, mistral, qwen2/3, gemma, phi3, cohere) **Unsloth**. Değilse Hugging Face ile koşar; ön-uçuş nedenini yazar. |
| `hf` | Her zaman Transformers + PEFT. |
| `unsloth` | Unsloth koşamayacaksa iş **kuyruğa alınmaz**; ön-uçuş nedenini ve çözümü yazar (ör. `make build-training-unsloth`). |

Karar iş oluşturulurken verilir ve işe yazılır. Koşu sayfasındaki rozet ve kanıt
sekmesi (`training_backend`, `unsloth`, `unsloth_zoo` sürümleri) hangisinin
koştuğunu gösterir.

Unsloth ile **aynı kalanlar:**
- Tokenizer ve veri işleme; tokenizasyon önizlemesi geçerlidir.
- Checkpoint'ler, erken durdurma ve üretim örnekleri.
- Kaydedilen adaptör standart PEFT biçimindedir; değerlendirme ve tüm export'lar
  aynı çalışır.

**Değişenler:**
- Taban model Unsloth'un çekirdekleriyle yüklenir, gradient checkpointing'i
  Unsloth yapar.
- Hızlı LoRA yolu yalnızca `lora_dropout: 0` iken kullanılır. Boş bırakılan
  dropout Unsloth'ta 0 olur (Hugging Face'te 0.05); elle 0'dan büyük
  verilmişse ön-uçuş bunu tek tıkla düzeltir.
- 8-bit quantization her zaman Hugging Face ile koşar.

İlk doğrulama:

```bash
make build-training-unsloth                         # build-training + build-training-preference sonrası
make smoke-train-docker t=llm-sft-lora UNSLOTH=1    # gerçek konteyner, gerçek Unsloth
cd backend && .venv/bin/python -m pytest tests_live/test_live_unsloth.py -q
```

Canlı modül şunları doğrular:
- SFT QLoRA, ORPO (SFT versiyonundan başlayarak) ve devam eğitimi Unsloth ile koşar.
- Katalog modeli `unsloth/...-bnb-4bit` deposuna **yönlendirilmez**.
- Kayıp düşer ve aynı konfigürasyonun Hugging Face koşusuyla aynı bantta kalır.
- Unsloth adaptörü standart birleştirme export'uyla birleştirilir.
- Hız ve tepe bellek `AKORT_UNSLOTH_PERF_OUT` ile bir dosyaya yazılabilir.

Bağımlılık notu: platformun tamamı Unsloth ile aynı sürümlerde koşar
(`transformers==5.17.0`, `peft==0.21.2`, `trl==1.13.0`, `bitsandbytes==0.50.2`;
2026-10-08). Tek bilinçli sapma `datasets`: tabanda 5.1.0, Unsloth imajında 4.8.5
(Unsloth 2026.10 `datasets<5` ister; adaptör biçimini etkilemez).
Unsloth imajı `unsloth==2026.10.2` ve `unsloth_zoo==2026.10.2`'yi ekler;
tutarlılığı derleme sırasında `training/docker/verify_unsloth.py` denetler.
x86 + `pytorch` tabanında (torch 2.6.0) `xformers==0.0.29.post3` kurulur;
`TRAINING_BASE=ngc`'de kurulmaz (NVIDIA'nın Spark tarifi gibi).

**Lisans (kurulumdan önce okuyun):**
- `unsloth` 2026.9.11 paketi çoğunlukla Apache-2.0'dır ama çekirdekte de
  **AGPL-3.0-only** dosyalar vardır: `models/_custom_dtype.py`,
  `models/_uma_safetensors.py`, `models/_remote_code_buffers.py`,
  `dataset_num_proc.py`, `kernels/moe/`.
- `unsloth_zoo` LGPL-3.0-or-later'dır; `pad_token.py` AGPL-3.0-only'dir.
- Pakette gelen Unsloth Studio (`studio/`) ve CLI (`unsloth_cli/`) AGPL-3.0'dır.
  Eğitimde kullanılmazlar ve imajdan silinirler (`verify_unsloth.py --prune-extras`).
- Kod değiştirilmeden, şirket içinde eğitim için kullanılır; dağıtılmaz, ağ
  hizmeti olarak sunulmaz. Yine de **kurumsal kullanım hukuk onayına bağlıdır**.
- Bu yüzden imajlar isteğe bağlıdır. İmaj derlenmeyen kurulumda `auto` her zaman
  Hugging Face'i seçer; davranış değişmez.

Ağ ve kaynak notu:
- `use_exact_model_name=True`, Unsloth'un model adını `unsloth/…` deposuna
  yönlendirmesini **ve** eşleme tablosunu GitHub'dan indirmesini atlatır. Bu, paket
  kaynağında doğrulandı.
- Model yalnızca katalogdaki kaynaktan (HF ya da yerel yol) yüklenir.
- Çalışma anında paket kurulumu yapılmaz.

### 5.8 Canlı test paketi bu makinede

Testler host'ta, backend sanal ortamından koşar. Arch'ın sistem Python'u
(3.14) sabit bağımlılıkların bazılarını kuramaz (`pydantic-core`, `asyncpg`
için 3.14 tekerleği yok). Ortamı Python 3.11 ile kurun:

```bash
python -m venv ~/.local/share/uv-tool && ~/.local/share/uv-tool/bin/pip install uv
UV=~/.local/share/uv-tool/bin/uv
$UV python install 3.11
$UV venv --python 3.11 backend/.venv
$UV pip install --python backend/.venv/bin/python -r backend/requirements-dev.txt -r backend/requirements-extra.txt
```

Sonra modülleri tek tek koşun (`cd backend && .venv/bin/python -m pytest
tests_live/test_live_<modul>.py`). Aynı anda iki oturum açmayın: kilit ikinciyi
durdurur. Demo hesaplar kapalıysa testler geçici `qa-live-*` hesaplarını açar.
Mac'te host ortamıyla yapılan bağımsız hesaplar (doğruluk, gömme, birleştirilmiş
model, GGUF) burada eğitim, RAG ve GGUF imajlarında, ağsız çalışır.

2026-10-07 sonuçları: datasets 87, training 72 (3 atlandı), unsloth 6,
inference 11 (1 atlandı: motor zaten vLLM), exports 18 (1 atlandı), evaluation
17, rag 46 (bağımsız gömme testleri ayrıca 6/6), registry 21, sweeps 14,
remote_import 16, labeling 14, mfa 4, perf 51 (host ajanıyla; 5 atlandı: demo projesinde örnek veri yok), spark-check 5/5.

Aynı akşam, bellek tahmini, host RAM sınırı ve katalog değişikliklerinden
sonra yeniden: new_features 5, training 73 (2 atlandı), unsloth 6, exports 18
(1 atlandı), inference 11 (1 atlandı), rag 52 (1 atlandı), evaluation 17 (3
atlandı), sweeps 14, perf 46 (10 atlandı: host ajanı kapalı). RAG'in
`test_index_turkish_embedding_v3` işi (Gemma3 tabanlı gömme, CPU'da) 5,7 GB
sınırında kendi cgroup'unda durduruldu; test yalnızca yüklenip
yüklenemediğini kaydeder. İlk turda makineyi bellek baskısına sokan,
kaynağı bulunamayan 8 GB'lık RAG işi büyük olasılıkla buydu.

**Bu makinenin sınırları:**
- RAG modülü belleği en çok zorlayan modüldür: boş RAM 2,9 GB'a indi. İlk
  koşuda bir RAG indeksleme işi 8 GB'a çıktı ve çekirdek OOM ile öldürüldü;
  MinIO o sırada diskini 35 sn işleyemedi. Artık her iş konteyneri başlarken
  boş belleğe göre host RAM sınırı alır (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`:
  boş bellek eksi 1,5 GB, en az 2 GB). Aşan iş kendi cgroup'unda durur ve
  **Host RAM'i yetersiz** (`host_oom`) ile kapanır; host bellek baskısına
  girmez. Bu makinede 8,1 GB boşken başlayan işler 6,6 GB sınır aldı. Küçük
  RAM'li makinede tarayıcı gibi büyük uygulamalar işlerin payını daraltır.
- Derleme sırasında pip indirmesi zaman zaman 200–400 KB/s'te takılır, oysa
  makinenin bağlantısı hızlıdır. Derlemeyi yeniden başlatmak çözer.
- Masaüstü kartın 0,5–0,9 GB'ını tutar. vLLM doğrulaması payını o anki boş
  belleğe göre seçer. Ön kontrol ise kartı paylaşan dış süreçleri görmez;
  yalnızca platformun kendi oturumlarını düşer.
- Ön kontrolün bellek tahmini bu makinede ölçülerek düzeltildi (Qwen2.5-0.5B,
  bf16 LoRA). Eski tahmin gerçeğin ~4'te biriydi; logit tensörü (152 bin
  sözlük) baskın terimdir. Ölçüm noktaları `backend/tests/test_vram_measured_formula.py`.

### 5.9 Bu kart neyi eğitebilir (RTX 4060 8 GB, 2026-10-08)

Kapalı Llama 3.2 1B/3B yerine erişilebilir, aynı boyda modellerle ölçüldü.
LLM SFT, 4-bit QLoRA, LoRA r16 (attention+mlp), batch 1, gradient
checkpointing açık, örnekler tam uzunlukta. **Gerçek sınır**, konteynerde
OOM'a kadar artırılarak bulundu (tek adım, 5 GB host RAM sınırıyla).
**Platform** sütunu, platform üzerinden 10 adımlık gerçek eğitimde kartın
tuttuğu tepedir (masaüstü payı düşülmüş).

| Model | Parametre | Sözlük | Gerçek sınır: HF | Gerçek sınır: Unsloth | Ön kontrolün izni (HF / Unsloth) | Platform, 1.024 token (HF / Unsloth) |
|---|---|---|---|---|---|---|
| Gemma 3 1B | 1,0B | 262k | — | 4.096 (2,9 GB) | 1.024 / 1.024 | 6.522 / 3.222 MB |
| Qwen3-1.7B | 2,0B | 152k | 1.024 (5,2 GB) | 16.384 (3,1 GB) | 1.024 / 2.048 | 5.634 / 2.684 MB |
| Qwen2.5-3B | 3,1B | 152k | 1.024 (6,2 GB) | 16.384 (4,7 GB) | 1.024 / 2.048 | 6.862 / 3.924 MB |
| Phi-3.5-mini | 3,8B | 32k | 4.096 (7,0 GB) | 8.192 (3,5 GB) | 4.096 / 4.096 | 4.462 / 3.492 MB |
| Qwen3-4B-2507 | 4,0B | 152k | 1.024 (6,7 GB) | 12.288 (5,6 GB) | reddedildi / 1.024 | — / 4.818 MB |
| Mistral 7B v0.3 | 7,2B | 32k | 512 | 512 | 512 / 512 | 6.414 / 5.484 MB (512) |
| Qwen3-8B | 8,2B | 152k | yüklenemiyor | 512'de de sığmıyor | reddedildi / reddedildi | — |

Ek platform koşuları: Phi-3.5-mini 4.096 token HF 7.528, Unsloth 3.916 MB;
Qwen3-1.7B Unsloth 2.048: 3.904 MB; Qwen2.5-3B Unsloth 2.048: 4.866 MB.
14 platform koşusunun hiçbirinde ön kontrolün tahmini kartta görülen
tepenin altında kalmadı (en sıkı: Phi-3.5 HF 4.096, tahmin 7.617, gerçek
7.528 MB).

**Okuma:**
- Sözlük boyutu belirleyicidir. Hugging Face yolunda 152k sözlüklü Qwen'ler
  logit tensörü ve fp32 gömme yüzünden 1.024 tokende kalır; 32k sözlüklü
  Phi 4.096'ya, Mistral 7B 512 tokenle 7B'ye çıkar. Qwen3-8B'de iki ayrı
  gömme/çıkış matrisi (her biri ~1,2 GB) 4-bit ağırlıkla birlikte karta
  sığmaz.
- Unsloth aynı kartta 4–16 kat uzun bağlam açar: aktivasyonları host RAM'e
  taşır ve kaybı tam logit tensörü olmadan hesaplar. Bedeli host RAM'dir:
  15 GB'lık bu makinede (masaüstü açıkken iş başına ~5 GB) Qwen3-1.7B ve
  Qwen2.5-3B 24k'da, Phi-3.5 ve Qwen3-4B 12–16k'da GPU'dan önce RAM
  sınırına takıldı. Unsloth `max_seq_length` ile yükleme sırasında da RAM
  ayırır; çok uzun bağlam seçen iş `host_oom` ile kapanabilir.
- ~~Platformun kendi sınırları Unsloth'un avantajını kısar~~ (giderildi,
  aşağıda): ön kontrol Unsloth için Hugging Face formülünü kullanıyor,
  SFT şablonu `max_seq_length`'i 4.096 ile sınırlıyordu. Qwen3-4B'de HF
  yolunun reddi temkinlidir (gerçekte ~7,3 GB ile sığar).

**Unsloth tahmini ve host RAM (2026-10-08, ikinci tur):**
- Ön kontrolün artık Unsloth'a özgü bir formülü var: GPU tahmini ve ayrıca
  host RAM tahmini (`host_ram_tight` / `host_ram_exceeded`, sığan
  `max_seq_length` önerilir). SFT ve sürekli ön eğitimde sınır 32.768.
  Formül: kılavuz *Eğitim parametreleri → VRAM tahmini*.
- **`lora_dropout` belleği belirler.** 0'dan büyük dropout (o zamanki
  varsayılan 0,05) Unsloth'un birleşik LoRA çekirdeklerini kapatır; token
  başına GPU maliyeti 2,5–3,6 kat artar (Qwen3-1.7B 16K: dropout 0 ile
  3,0 GB, 0,05 ile 5,2 GB). Yukarıdaki "gerçek sınır" sütunu dropout 0 ile
  ölçüldü. Bu yüzden varsayılan artık boştur ve arka uca göre seçilir:
  Unsloth'ta 0, Hugging Face'te 0.05. Elle 0'dan büyük verilmişse sınırdaki
  Unsloth tahmininde ilk öneri dropout'u 0 yapmaktır.
- **Model yüklemesinin serbest kalan belleği konteynerde kalıyordu.**
  Platform modeli tam adıyla (bf16 checkpoint) yükleyip 4-bit'e çevirir;
  glibc serbest kalan büyük tamponları geri vermiyordu. Qwen3-1.7B'nin
  Unsloth işi 5 GB boş bellekte (otomatik sınır ~3,6 GB) 1.024 tokende
  bile `host_oom` ile duruyordu. İş konteynerine
  `MALLOC_MMAP_THRESHOLD_=131072` verildi (`TRAINING_JOB_MALLOC_MMAP_THRESHOLD`):
  anonim bellek 3,6 → 1,7 GB, aynı iş tamamlandı. Hugging Face yolunda
  yüklemenin anonim bellek tepesi 2,7 → 0,5 GB.
- Host'a taşınan katman sınırları pinned bellektedir ve PyTorch tamponu
  2'nin kuvvetine yuvarlar (Qwen3-4B 4.096 tokende 20 MB → 32 MB); formül
  bunu sayar. Platform doğrulaması (masaüstü açık, boş bellek 4,2–5,0 GB):
  ön kontrolün host RAM uyarısı verdiği 4 işin 4'ü de durduruldu,
  uyarısızlar tamamlandı (Qwen3-1.7B 1.024 ve 8.192, dropout 0,05; GPU
  tahmini gerçeğin 1,56 / 1,70 katı).
- Bu makinede masaüstü açıkken Unsloth'un uzun bağlamını GPU değil host
  RAM sınırlar: Qwen3-1.7B ~8K, Qwen3-4B ~2K. Tarayıcı ve masaüstü
  uygulamaları kapalıyken 16K ve üstü açılır.
- Bu modeller önce platformun Hugging Face içe aktarmasıyla alındı;
  2026-10-08'de ölçülen yapılandırmalarıyla tohum kataloğa eklendi.

## 6. Faz 5 — export zinciri

macOS'ta `vllm-ready` hiç koşamadı, GGUF ise elle kurulan llama.cpp ile
koştu. Arch'ta ikisi de imajdan gelir.

Bir LoRA model versiyonu seçin → **Dışa aktarımlar**:

```
adapter-only        →  birkaç MB
merged-safetensors  →  tam model
gguf (Q4_K_M)       →  llama.cpp ile üretilir
vllm-ready          →  vLLM yüklenebilirlik doğrulaması yapar
```

### ✅ Doğrulama 5 — üretilen GGUF gerçekten çalışıyor

Kabul kriteri *"GGUF llama.cpp ile yükleniyor ve yanıt üretiyor"* diyor:

```bash
# artifact'i indirin, sonra:
llama-cli -m model-Q4_K_M.gguf -p "Merhaba" -n 40 -no-cnv
```

> Not: sınıflandırma modeli (BERT gibi) için GGUF **reddedilir** — o yol
> `AutoModelForCausalLM` kullanır. Bu kasıtlıdır ve nedeniyle söylenir.

---

## 7. Arch'a özgü sorun giderme

| Belirti | Sebep | Çözüm |
|---|---|---|
| `Failed to initialize NVML: Driver/library version mismatch` | Sürücü güncellendi, yeniden başlatılmadı | `reboot` |
| `could not select device driver "nvidia"` | `nvidia-ctk` çalıştırılmadı | `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `permission denied` (docker.sock) | Kullanıcı `docker` grubunda değil | `usermod -aG docker $USER`, oturumu yenileyin |
| İmaj derlemesi kök diski dolduruyor (`no space left on device`, yol `/var/lib/containerd/...`) | ~60 GB gerekli; Docker 29 imajları containerd deposunda tutar, `data-root` bunu taşımaz | containerd `root`'unu büyük diske alın (§3); `docker builder prune` |
| Job `queued` kalıyor | `worker-gpu` düşmüş | `docker compose ... ps`, `docker logs akort-worker-gpu-1` |
| `exit code 2` (OOM) | VRAM yetmedi | Otomatik düşürme bir kez dener; sonra `max_seq_length` ↓, batch ↓ |
| Altyapı'da GPU boş görünüyor | Telemetri okunamıyor | Worker'ın `--gpus all` ile başladığını doğrulayın |
| Worker logunda `worker.docker_unreachable` | Vekil (`docker-proxy`) çalışmıyor ya da soketi okuyamıyor | `./scripts/compose.sh ps docker-proxy`; `./scripts/compose.sh up -d docker-proxy worker-gpu worker-cpu`; vekilin logu: `./scripts/compose.sh logs docker-proxy` |
| İş "Image not found on this machine" ile düşüyor | Eğitim imajı derlenmemiş (imajlar çekilmez) | `make build-training-all build-export` |
| Kod güncellendi ama iş/oturum eski davranıyor ya da vLLM oturumu `PermissionError: '/cache/engine/...'` ile düşüyor | `compose.sh up --build` yalnızca API, worker ve web'i derler; eğitim, dışa aktarım ve çıkarım imajları eski kalır (2026-10-15: 13 Ekim'in vLLM imajında önbellek dizini yoktu) | `training/**/Dockerfile*` değiştiyse ilgili imajı yeniden derleyin: `make build-export` (vLLM dahil), eğitimde `make build-training-all`. Etiketsiz eski vLLM imajında platform önbellek birimini bağlamaz; oturum önbelleksiz açılır |
| İş "Docker API ... needs at least API 1.45" ile düşüyor | Docker Engine < 26 | Docker'ı güncelleyin ya da `.env`'de `AKORT_DATA_DIR` |
| `no kernel image is available for execution on the device` | RTX 50xx (sm_120), varsayılan CUDA 12.4 tabanı | `make build-training-all build-export TRAINING_BASE=ngc` |
| `make up-gpu` MinIO'da `unauthorized` / `manifest unknown` | Eski compose, `quay.io/minio` imajı | Güncel depo (`pgsty/minio`) ya da `.env` → `MINIO_IMAGE=<ayna>` |
| Model her koşuda yeniden iniyor | Paylaşılan HF önbelleği bağlanmamış | `TRAINING_HF_CACHE_VOLUME` dolu mu (`docker compose ... config`), `make smoke-train-docker` |

---

## 8. Bunlar bittiğinde ne kazanılmış olur

| | Durum |
|---|---|
| Faz 3 (eğitim çekirdeği) | Gerçek donanımda kanıtlanmış |
| Faz 5 (export zinciri) | GGUF + vLLM dahil tam |
| `local-docker` yolu | İlk kez uçtan uca koşmuş |
| DGX Spark'a hazırlık | Aynı sözleşme; NGC arm64 tabanı ve birleşik bellek korumaları hazır — `dgx-spark.tr.md` |

Ses (Faz 7) macOS'ta tamamlandı: iki demo ses veri seti (gerçek konuşma:
İngilizce uyarılar ve Türkçe bir ASR örneği) ve 11 eğitim şablonunu kapsayan
smoke testi var. Arch'ta doğrulanacak olan,
bunların **konteyner içinde** de koştuğudur — imajları
`make build-training-audio` ile derlenir.

---

## Ek: hızlı komut özeti

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
./scripts/init_env.sh --profile nvidia        # sırlar rastgele; --lan ile ofis ağına
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
make build-training && make build-export      # RTX 50xx: ... TRAINING_BASE=ngc
./run.sh --nvidia
curl -s localhost:8000/health/ready
make smoke-train-docker
# → http://localhost:8080
```
