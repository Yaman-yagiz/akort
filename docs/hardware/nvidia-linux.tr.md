# NVIDIA GPU'lu Linux

[English](nvidia-linux.md)

Bu rehber Akort'u NVIDIA kartlı bir x86_64 Linux makinesine `nvidia` kurulum profiliyle
kurar. Kısa yol [kurulum rehberinde](../install.tr.md#nvidia-gpulu-linux-nvidia)
anlatılır. Bu sayfa daha ayrıntılıdır: sürücü ve Docker kurulumu, imajlar için disk
alanı, eğitim konteynerlerinin nasıl başlatıldığı, ilk çalıştırma kontrol listesi ve
küçük bir kartın neyi yapıp neyi yapamadığı.

Komutlar Arch Linux içindir. Ubuntu, Debian ya da Fedora'da aynı parçaları kendi paket
yöneticinizle kurun (NVIDIA sürücüsü, Docker Engine 26 ya da üstü ve NVIDIA Container
Toolkit; NVIDIA'nın
[Container Toolkit kurulum rehberine](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
göre). 1. bölümden sonrası her dağıtımda aynıdır.

Örnek çıktılar ve ölçülen sayılar [Test ortamları](../test-environments.tr.md) sayfasında
anlatılan referans iş istasyonundan gelir: 8 GB'lık bir RTX 4060, 15 GB RAM, swap yok.
Akort bu karta bağlı değildir. Donanımınızı ölçer ve kapasite tahminlerini ona göre
yapar; belleği daha büyük bir kart daha uzun dizilere ve daha büyük modellere yer açar,
adımlar ise aynı kalır.

NVIDIA DGX Spark için konteyner mekaniğini bu sayfadan okuyun, ardından
[dgx-spark.tr.md](dgx-spark.tr.md)'ye geçin.

## Mac kurulumundan farkı

| | Mac (`mac` profili) | Linux + NVIDIA (`nvidia` profili) |
|---|---|---|
| Sağlayıcı | `local-process` | `local-docker` |
| Eğitim nerede koşar | Host'ta bir süreç olarak | Konteyner içinde |
| Worker | Host'ta (`make worker-host`) | Konteynerde (compose başlatır) |
| Quantization | Yok (bitsandbytes yok) | 4-bit ve 8-bit çalışır |
| GGUF | llama.cpp'yi siz kurarsınız | İmajın içinde gelir |
| vLLM dışa aktarımı | Yok | Var |

Proje ve arayüz aynıdır; yalnızca işlerin izlediği yol farklıdır. Linux'ta
`make worker-host` çalıştırmazsınız.

---

## 1. Sürücü, Docker ve Container Toolkit

```bash
sudo pacman -S --needed nvidia-open nvidia-utils nvidia-container-toolkit \
                        docker docker-compose git base-devel

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"     # oturumu kapatıp yeniden açın
```

- Arch, 590 sürücüsünden beri `nvidia` paketi yerine **`nvidia-open`**'ı getirir (açık
  çekirdek modülleri, Turing ve sonrası). Pascal ve daha eski kartlar için AUR'daki
  `nvidia-580xx-dkms`'i kullanın. Eski rehberlerdeki `pacman -S nvidia` artık geçerli
  değildir.
- `nvidia-container-toolkit` AUR'da değil, resmi `extra` deposundadır.
- Sürücüyü kurduktan ya da güncelledikten sonra makineyi **yeniden başlatın**. O zamana
  kadar konteynerler `Failed to initialize NVML: Driver/library version mismatch` ile
  düşer.
- Docker Engine **26 ya da üstü** olmalıdır (API 1.45 ya da üstü): iş dizini eğitim
  konteynerine volume alt dizini olarak bağlanır (§3.1). `docker version` ile bakın.
  Engine daha eskiyse `.env`'de `AKORT_DATA_DIR` tanımlayın (host dizini kipi).

### RTX 50xx (Blackwell, sm_120) kartlar

Varsayılan eğitim tabanı `pytorch/pytorch:2.6.0-cuda12.4`, Ampere ve Ada kartlar
(RTX 30xx, 40xx) içindir. Blackwell çekirdekleri olmadığından RTX 50xx'te eğitim
`no kernel image is available` ile düşer. Bu kartlarda imajların **NGC tabanıyla**
derlenmesi gerekir (CUDA 13.0.2, PyTorch 2.10; linux/amd64 ve linux/arm64, DGX Spark'taki
tabanın aynısı):

```bash
make build-training-all build-export TRAINING_BASE=ngc
```

NGC tabanının hazır x86_64 imajları olmadığı için `./run.sh` kartı tanır ve bu derlemeyi
kendisi çalıştırır (bir saat ya da daha uzun). NGC tabanı 580 ya da daha yeni bir sürücü
ister (`nvidia-open` 590 ve sonrası bunu karşılar).

### Doğrulama 1: GPU konteynerden görünüyor

```bash
nvidia-smi                                   # host'ta çalışmalı
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

**İkinci komut kartınızı yazmadan devam etmeyin.** Sonraki her adım buna dayanır.

---

## 2. Projeyi indirin ve yapılandırın

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./scripts/init_env.sh --profile nvidia            # yalnızca bu makine erişir
./scripts/init_env.sh --profile nvidia --lan      # ya da sunucu gibi yerel ağa açın
```

### 2.1 Profilin yazdıkları

`.env`'i kurulum profili üretir ([kurulum rehberi](../install.tr.md)); `./run.sh --nvidia`
ilk çalıştırmada aynısını yapar:

- `AKORT_PROFILE=nvidia`, `COMPUTE_PROVIDER=local-docker` ve Linux'ta `DOCKER_GID`
  (§2.2).
- `SECRET_KEY`, Postgres, MinIO ve Grafana parolaları ve ilk yönetici parolası
  **rastgele** üretilir. Yönetici parolası bir kez ekrana yazılır.
- `--lan` verilirse web arayüzü ve S3 API yerel ağa açılır, `S3_PUBLIC_ENDPOINT` sunucu
  adıyla yazılır ve `ENVIRONMENT=prod` olur; API böylece varsayılan bir sırla açılmaz.

Elle bir şey değiştirmeniz gerekmez. İsteğe bağlı ayarlar:

```ini
# Boş bırakın: donanım ölçülür. Aşağıdaki değer yalnızca örnektir.
GPU_NAME=""
GPU_VRAM_TOTAL_MB=8188
# Kalıcı veri ayrı bir diskte (katman kendiliğinden eklenir)
AKORT_DATA_DIR=/srv/akort
```

`TRAINING_PYTHON`, `LLAMA_CPP_DIR` ve `LLAMA_QUANTIZE` boş kalmalıdır. Bunlar Mac'teki
host yolu içindir; Linux'ta llama.cpp dışa aktarım imajının içinde gelir.

> `SECRET_KEY` sonradan değişirse **kayıtlı token'lar çözülemez** ve yeniden girilmeleri
> gerekir. Betik mevcut bir `.env`'deki sırlara hiç dokunmaz.

### 2.2 Docker erişimi: soket vekili

Worker'lar (`worker-gpu`, `worker-cpu`) eğitim ve dışa aktarım konteynerlerini Docker
üzerinden başlatır, ama Docker soketini hiç görmez. Docker'a `docker-proxy` servisi
üzerinden bağlanırlar (`DOCKER_HOST=tcp://docker-proxy:2375`, iç `akort_docker_api`
ağı). Soketi yalnızca vekil, salt okunur olarak bağlar; vekil de yalnızca konteyner,
imaj, ağ, volume, info, version ve ping uçlarını açar, exec, build, swarm ve system 403
döner. `DOCKER_GID`'i yalnızca host'ta koşan bir worker kullanır.

Worker açılışta Docker'a ulaşamazsa logda nedeni ve çözümüyle birlikte
`worker.docker_unreachable` yazar; sorunu ilk eğitimden önce görürsünüz.

### 2.3 MinIO imajı

MinIO Ekim 2025'te yalnızca kaynak kod dağıtımına geçti; `quay.io/minio/*` ve
`minio/*` imajları artık anonim olarak çekilemiyor (401). Compose bunun yerine Pigsty'nin
topluluk çatalını (`pgsty/minio`) **etiket ve digest** ile sabitleyerek kullanır: aynı
MinIO kod tabanı ve veri biçimi (mevcut veri olduğu gibi okunur), linux/amd64 ve
linux/arm64 için. Kurumunuzun aynasını ya da kendi derlemenizi kullanmak için `.env`'de
`MINIO_IMAGE=` tanımlayın. Yedekleme ve geri yükleme `mc` imajına ihtiyaç duymaz; API
imajındaki boto3'ü kullanır ([backup.md](../backup.tr.md)). Akort yalnızca S3 API'sini
(boto3 ve bir endpoint) kullandığı için uzun vadede SeaweedFS, Garage ya da RustFS gibi
S3 uyumlu bir alternatif MinIO'nun yerini alabilir.

### 2.4 İş konteynerlerinin S3 kimliği ve ağ çıkışı

**S3 kimliği (`S3_CREDENTIAL_MODE`, varsayılan `scoped`).** Eğitim, değerlendirme, dışa
aktarım ve RAG konteynerleri MinIO **root** kimliğini almaz. Worker her iş için MinIO STS
`AssumeRole` ile **yalnızca o işin öneklerine** yetkili, süreli bir kimlik alır
(`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`):

| İş | Yazar | Okur |
|---|---|---|
| Eğitim | `artifacts/runs/<koşu>/` | devam / başlangıç checkpoint'i; ses şablonlarında `cache/audio-features/<içerik hash>/` |
| Değerlendirme | `artifacts/evaluations/<id>/` | ölçülen checkpoint |
| Dışa aktarım | `exports/exports/<versiyon>/<hedef>/<iş>/` | kaynak checkpoint; HF Hub'da kaynak dışa aktarım |
| RAG | `artifacts/rag/<iş>/` (log) | — |

Başka bir koşunun verisi, kovanın tamamını listelemek, `datasets` kovası ve silme
**reddedilir**. STS'den kimlik alınamazsa iş **başlamaz** (`failed` / `infrastructure`,
neden mesajda yazar); hiçbir zaman sessizce root'a dönülmez. Kimliğin ömrü
değerlendirme, dışa aktarım ve RAG için `SCOPED_CREDENTIALS_TTL_HOURS` (varsayılan
72 saat), eğitim için `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS`'tır (varsayılan 168 saat).
Kullanımdaki bir kimlik yenilenmez; bu yüzden eğitim ömrü en uzun eğitiminizden kısa
olmamalıdır. `S3_CREDENTIAL_MODE=root` eski davranışa döner ve worker bir kez uyarı
yazar.

> İş imajlarında oturum anahtarını okuyan `training/common/reporter.py` bulunmalıdır.
> İmajları eski bir checkout'tan kendiniz derlediyseniz
> **`make build-training-all build-export`** ile yeniden derleyin (RAG için
> `akort/rag-index` de dahildir): eski bir imaj geçici kimlikle S3'e yazamaz.

**Ağ çıkışı (`ALLOW_TRAINING_EGRESS`, varsayılan `true`).** `false` yaparsanız iş
konteynerleri `akort_isolated` ağında koşar. Compose bu ağı `internal: true` ile tanımlar:
varsayılan ağ geçidi yoktur, konteyner internete çıkamaz. Ağda yalnızca MinIO, MLflow ve
API vardır (Postgres ve Redis yoktur). Hugging Face çevrimdışı kipte çalışır
(`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`); taban modelin paylaşılan HF önbelleğinde
(`akort_hf-cache`) hazır olması gerekir. Önbellekte olmayan modeli ön-uçuş, iş kuyruğa
girmeden hata olarak bildirir. HF Hub'a yayın (bir dışa aktarım) her zaman internete
çıkar. Ağ yoksa ya da `internal` değilse worker işi başlatmaz.

```bash
docker network inspect akort_isolated --format '{{.Internal}}'   # -> true
docker network inspect akort_isolated \
  --format '{{range .Containers}}{{.Name}} {{end}}'                  # minio, mlflow, api
```

Bir modeli önbelleğe almak için işi bir kez `ALLOW_TRAINING_EGRESS=true` ile koşturun ya
da `hub/models--<org>--<ad>/` dizinini `akort_hf-cache` volume'üne kopyalayın.

---

## 3. İmajlar ve disk alanı

Servisler açıldıktan sonra `./run.sh --nvidia` eğitim, dışa aktarım ve çıkarım
imajlarını getirir. Bir sürümde (release) bunları çeker (ilk seferde yaklaşık 20 GB
indirme); iki sürüm arasındaki bir commit'te ya da `./run.sh --build` ile makinede
derler ([kurulum rehberi](../install.tr.md#hazır-imajlar)). `make images` aynısını hiçbir
şeyi başlatmadan yapar.

**Önce Docker'ın bunları nerede tuttuğuna bakın.** Çekilen iş imajları diskte yaklaşık
45 GB yer tutar; makinede derlemek derleme önbelleğiyle birlikte yaklaşık 60 GB ister,
NGC tabanında daha fazla. Docker 29 imaj katmanlarını ve derleme önbelleğini
**containerd'nin deposunda** (`/var/lib/containerd`) tutar; `daemon.json`'daki
`data-root` yalnızca volume'leri ve konteyner kayıtlarını taşır. Kök bölüm küçükse
(Arch'ta ayrı bir `/home` ile sık görülür) ikisini de büyük diske taşıyın, yoksa ilk
eğitim imajı kökü doldurur (`no space left on device`):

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

`version = 4`, containerd 2.4'ün biçimidir (`containerd config default | head -1`).
Mevcut bir kurulumda `daemon.json` satırını atlayın; `nvidia-ctk` dosyadaki diğer
ayarları korur. pacman önbelleği de kökte büyür (CUDA paketleri 2 GB ya da daha
büyüktür): `sudo pacman -Sc` çalıştırın ve `pacman-contrib`'i kurup
`sudo systemctl enable --now paccache.timer`'ı açın.

İmajları elle derlemek için:

```bash
make build-training       # temel + LLM SFT + sınıflandırma + embedding + merge
make build-training-all   # yukarıdakiler + tercih, NER, görsel, tablo, ses
make build-export         # llama.cpp (GGUF) ve vLLM dahil
```

LLM LoRA şablonlarının **Unsloth** imajları isteğe bağlıdır ve ayrı derlenir; lisansları
nedeniyle `build-training-all`'a dahil değildir (§5.7): `make build-training-unsloth`,
`akort/training-llm-sft-lora-unsloth:1`, `akort/training-llm-orpo-lora-unsloth:1` ve
`akort/training-llm-continued-pretrain-unsloth:1` imajlarını derler.

Konteyner yolunu hızlıca denemek için önce **yalnızca `make build-training`**'i derleyin.
İlk koşu için bu yeterlidir; kalanı sonra derlersiniz.

Notlar:

- Tabanı `TRAINING_BASE` seçer: `pytorch` (x86_64 varsayılanı) ya da `ngc` (RTX 50xx,
  DGX Spark). Tabanın torch ailesini bir pip kısıt dosyası korur; sonraki hiçbir
  `pip install` torch'un CUDA'lı yapısını değiştiremez.
- Derleme bağlamı depo köküdür. Kökteki `.dockerignore`, `volumes/`'u, sanal ortamları ve
  `node_modules`'u dışarıda tutar; o olmasa daemon'a onlarca GB gönderilirdi.
- GGUF imajı llama.cpp'nin dönüştürücü gereksinim dosyasını **kurmaz**, çünkü o dosya
  torch'u 2.2.1+cpu'ya indirir; yalnızca `gguf-py` kurulur.
- Platform bir işi başlatırken imajı **hiçbir zaman çekmez**. Allowlist'teki adlar yerel
  etiketlerdir (`akort/<ad>:1`); bunları `./run.sh` imajları çekerken ya da derlerken
  oluşturur. İmaj yoksa iş "imaj bu makinede yok, derleyin" diye başarısız olur.

### 3.1 Konteyner worker'dan eğitim (Docker-out-of-Docker)

Worker bir konteynerdir ve iş dizinini kendi dosya sistemine yazar (`/workspaces/<koşu>`).
Eğitim konteynerini başlatan Docker daemon ise **host**'un dosya sistemini görür. Aynı
yolu bind etmek, daemon'un host'ta boş ve root sahipli bir dizin bağlamasına yol açar:
eğitim `config.json`'u bulamaz ve `output/`'a yazamaz. Akort bu yüzden iki kipten birini
kullanır:

| Kip | Nasıl | Ne zaman |
|---|---|---|
| Volume (varsayılan) | Eğitim konteynerine **aynı** `akort_workspaces` volume'ünün koşu alt dizini bağlanır (`VolumeOptions.Subpath`, Docker Engine 26 ya da üstü). Konteyner yalnızca kendi koşusunu görür | `make up-gpu` |
| Host dizini | `AKORT_DATA_DIR=/srv/akort` (mutlak yol); iş dizini worker'a host'taki **aynı** yolla bağlanır ve doğrudan bind edilir. Postgres, Redis, S3, HF önbelleği ve checkpoint'ler de bu dizinin altındadır | `.env`'de `AKORT_DATA_DIR` + `./run.sh` (Engine < 26'da tek seçenek) |

Host dizini kipini bir kez hazırlayın (uid 1000, worker'ın ve eğitim konteynerinin
kullanıcısıdır):

```bash
sudo install -d -o 1000 -g 1000 /srv/akort/{workspaces,hf-cache,checkpoints}
sudo install -d /srv/akort/{postgres,redis,s3}
```

Hugging Face önbelleği (`akort_hf-cache` volume'ü ya da `/srv/akort/hf-cache`) eğitim
konteynerine `/cache/hf` olarak bağlanır ve `HF_HOME` onu gösterir: model bir kez iner,
sonraki koşular aynı kopyayı kullanır.

### Doğrulama 2: imajlar yerinde

```bash
for name in $(scripts/images.sh --list jobs); do
  docker image inspect "akort/$name:1" >/dev/null 2>&1 || echo "eksik: akort/$name:1"
done
```

Hiçbir şey yazmıyorsa 19 iş imajının hepsi yerindedir: 12 eğitim ve değerlendirme imajı,
5 dışa aktarım ve RAG imajı ve iki çıkarım motoru (`akort/inference-vllm`,
`akort/inference-llamacpp`). llama.cpp motoru yalnızca GGUF oturumları için gerekir;
`make build-inference-llamacpp` ile derlenir. `make build-training-unsloth` bu listede
olmayan 3 imaj daha ekler. Allowlist ile Makefile'ın aynı kümeyi tanımladığını
`backend/tests/test_image_allowlist_makefile.py` denetler. Düğüm hangi Unsloth
imajlarının hazır olduğunu nabız kaydında bildirir; eğitim formunun özeti de `auto`
seçiliyken hangi arka ucun koşacağını gösterir.

---

## 4. Başlatın

```bash
./run.sh --nvidia
```

Bu komut migration'ları uygular, demo veriyi oluşturur ve servisler sağlıklı olana kadar
bekler. Profil `.env`'e yazıldığı için sonraki `make up`, `make backup` ve
`scripts/restore.sh` aynı katmanları (temel + gpu) kullanır; `make profile` bunları
gösterir.

### Doğrulama 3: sistem sağlıklı

```bash
curl -s localhost:8000/health/ready        # dört bağımlılık da true olmalı
./scripts/compose.sh ps
```

`worker-gpu` konteyneri **çalışıyor** olmalıdır. Mac'ten farklı olarak host'ta worker
başlatmazsınız. GPU katmanı hem `worker-gpu`'yu hem `worker-cpu`'yu `local-docker` yapar
(dışa aktarım ve RAG konteynerlerini `cpu` kuyruğundan başlatır).

### Doğrulama 4: worker Docker'a ulaşıyor, konteyner yolu çalışıyor

```bash
./scripts/compose.sh exec worker-gpu python -c "import docker; c=docker.from_env(); print(c.ping(), c.api.api_version)"
# -> True 1.4x   (worker-cpu için de aynısı)

make smoke-train-docker          # tiny-random Llama, 5 adım, platformun kendi sağlayıcısıyla
```

`smoke-train-docker`, `worker-gpu`'nun **içinden** gerçek bir eğitim konteyneri başlatır
ve sırasıyla şunları denetler: Docker soketi, imajın yerelde ve allowlist'te olması,
eğitim ağı, iş dizini volume'ü ve Docker API'nin 1.45 ya da üstü olması, HF önbelleği ve
NVIDIA runtime. Ardından konteynerin worker'ın yazdığı `config.json`'u gördüğünü,
çıktısını worker'ın bulacağı yere yazdığını ve modelin paylaşılan önbelleğe indiğini
doğrular. Son olarak konteynerin sıkılaştırılmış başladığını okur: özel IPC, bütün Linux
yetkileri kaldırılmış, `no-new-privileges`, süreç sınırı ve salt okunur kök dosya
sistemi. GPU'suz denemek için `CPU=1` verin. Host dizini kipi (`AKORT_DATA_DIR`)
profilden kendiliğinden gelir. Sıkılaştırma ayarları `.env.example`'daki `JOB_*`
satırlarıdır; salt okunur kökü yalnızca hata ayıklarken `JOB_READ_ONLY_ROOTFS=false` ile
kapatın.

Arayüz: **http://localhost:8080** (ağa açıksa `https://<sunucu>`; kurum içi CA için
[install.tr.md](../install.tr.md#tls)) · `admin@example.com` ve `.env`'deki
`SEED_ADMIN_PASSWORD`.

### Doğrulama 5: platform GPU'yu görüyor

**Altyapı** sayfasını açın. Düğüm kartınızı gösterir; referans iş istasyonunda:

```
GPU modeli : NVIDIA GeForce RTX 4060
VRAM       : 8188 MB
Sürücü     : <sürüm>    CUDA: <sürüm>
Durum      : Çevrimiçi
```

`gpu_model` boşsa ya da `backend` yanlışsa telemetri okunamıyordur;
`docker logs akort-worker-gpu-1` çıktısına bakın.

### Host ajanı (Linux)

Linux'ta konteynerler ajana `host.docker.internal` üzerinden, yani docker0 köprü
adresinden (örneğin 172.17.0.1) ulaşır; 127.0.0.1'e bağlı bir ajana ulaşamazlar.
`make agent` Linux'ta docker0 adresini seçer ve ajan orada **token olmadan başlamaz**
(`.env` → `HOST_AGENT_TOKEN`). Güvenlik duvarında 9109 portunu yalnızca docker0'dan kabul
edin.

`backend/.venv` varsa ajan onun Python'uyla çalışır (`psutil` ve `pynvml`'i oraya
`make setup-backend` kurar). Yoksa sistemin `python3`'ü kullanılır. Arch'ın sistem
Python'u `pip install`'u reddeder (PEP 668); paketleri pacman ile kurun:
`sudo pacman -S python-psutil python-nvidia-ml-py`. `pynvml` olmadan ajan çalışır ama
**hiç** GPU göstermez; `make agent` bunu uyarı olarak yazar.

```bash
make agent-once                              # bir kez ölç: kart "gpus" listesinde olmalı
make agent                                   # sürekli; Altyapı → kaynak "host-agent"
```

---

## 5. İlk çalıştırma kontrol listesi

Adımları sırayla geçin; her biri bir öncekine dayanır. Referans iş istasyonunda bütün
adımlar geçti. Ayrıca bitsandbytes'la ve Unsloth'la 4-bit QLoRA, yalıtılmış ağ
(`ALLOW_TRAINING_EGRESS=false`), konteynerde ASR, ses ve görüntü sınıflandırma ve bir
yedekten gerçek geri yükleme (`scripts/restore.sh --yes`, bkz. [backup.md](../backup.tr.md))
de çalıştı. CUDA bellek yetersizliğinden sonraki otomatik yeniden deneme de uçtan uca
çalıştı: iş OOM ile düştü, batch'i yarıya indirilmiş yeniden deneme tamamlandı.

### 5.1 Gerçek bir QLoRA koşusu

**Eğitimler → Yeni eğitim**

```
Şablon       : llm-sft-lora
Veri seti    : Cybersecurity SFT (instruction)
Taban model  : Qwen2.5 0.5B Instruct
Konfigürasyon: VARSAYILANLARI DEĞİŞTİRMEYİN
```

Mac'te `quantization: none` vermeniz gerekirdi. Burada gerek yok: varsayılan `auto`,
model bf16'ya sığıyorsa bf16 LoRA, sığmıyorsa `4bit-nf4` (QLoRA) seçer;
`paged_adamw_8bit` de çalışır. 8 GB'lık bir kartta 3B ve daha büyük modeller QLoRA'ya
düşer.

**Beklenen:** loss düşer, checkpoint MinIO'ya yazılır; MLflow'u açtıysanız koşu orada da
görünür.

### 5.2 Çalışan bir koşuyu iptal edin

Koşu sürerken: **Eğitimi iptal et** → adını yazın → bir gerekçe girin.

**Beklenen:** konteyner o anki adımı bitirir, bir checkpoint yazar ve durum `cancelled`
olur. Zorla öldürülmez.

### 5.3 Checkpoint'ten devam edin

İptal ettiğiniz koşuda: **Checkpoint'ten devam et** → son checkpoint.

**Beklenen:** yeni koşu o adımdan başlar ve tamamlanır.

### 5.4 Kapasiteyi aşan konfigürasyon kuyruğa alınmaz

Bilerek bozun: `max_seq_length: 4096`, `per_device_batch_size: 8`, 7B bir model.

**Beklenen:** ön-uçuş kırmızı bölgeyi gösterir, **Kuyruğa al** kilitlenir ve somut bir
öneri çıkar ("`max_seq_length`'i 1024'e düşürün" gibi).

### 5.5 Bağlantısı kopan işin tespiti

Koşu sürerken:

```bash
docker restart akort-worker-gpu-1
```

**Beklenen:** bir dakika içinde iş `orphaned` olur, **Altyapı → Bağlantısı kopan job'lar**
listesinde görünür ve **Devam ettir** önerilir. Referans iş istasyonunda iş, worker
yeniden başladıktan 6 saniye sonra `orphaned` oldu, geride iş konteyneri kalmadı ve devam
koşusu 43. adımdan 600. adıma kadar sürdü.

### 5.6 Mock sağlayıcı aynı akışı koşar

`nvidia` profilinde GPU katmanı (`infra/docker-compose.gpu.yml`) API ve worker'lar için
`COMPUTE_PROVIDER=local-docker`'ı sabitler; `.env`'e `mock` yazmak bu yüzden etkisizdir.
Mock'u GPU katmanı olmadan ve `.env`'e dokunmadan açın:

```bash
AKORT_PROFILE=demo COMPUTE_PROVIDER=mock ./scripts/compose.sh up -d api worker-gpu worker-cpu
# deneme bitince normal katmanlara dönün:
./scripts/compose.sh up -d api worker-gpu worker-cpu
```

**Beklenen:** aynı akış uçtan uca çalışır ve hiçbir konteyner başlatılmaz. Üretilen
versiyonlar **DEMO** rozeti alır (`is_mock`) ve **terfi ettirilemez**: terfi kapısı
onları `mock_version` ile reddeder. Hedef model adı (`fine_tuned_model_name`)
verilmezse versiyon oluşmaz; gerçek sağlayıcıda da böyledir. Mock kayıtlı bir koşuyu
oynattığı için `max_steps` uygulanmaz.

### 5.7 Unsloth arka ucu (daha hızlı LLM LoRA / QLoRA)

LLM şablonlarının (`llm-sft-lora`, `llm-orpo-lora`, `llm-continued-pretrain`) formunda
**Eğitim arka ucu** alanı vardır:

| Seçim | Ne olur |
|---|---|
| `auto` (varsayılan) | Düğümde NVIDIA GPU (sm_70+) ve Unsloth imajı varsa, quantization `4bit-nf4` ya da `none` ise ve mimari destekleniyorsa (llama, mistral, qwen2/3, gemma, phi3, cohere) **Unsloth**. Değilse Hugging Face ile koşar; ön-uçuş nedenini yazar. |
| `hf` | Her zaman Transformers + PEFT. |
| `unsloth` | Unsloth koşamayacaksa iş **kuyruğa alınmaz**; ön-uçuş nedenini ve çözümünü yazar (örneğin `make build-training-unsloth`). |

Seçim iş oluşturulurken yapılır ve işe kaydedilir. Hangi arka ucun koştuğunu koşu
sayfasındaki rozet ve kanıt sekmesi (`training_backend` ile `unsloth` ve `unsloth_zoo`
sürümleri) gösterir.

Unsloth'la **aynı kalanlar:**

- Tokenizer ve veri işleme; tokenizasyon önizlemesi geçerliliğini korur.
- Checkpoint'ler, erken durdurma ve üretim örnekleri.
- Kaydedilen adaptör standart PEFT biçimindedir; değerlendirme ve bütün dışa aktarımlar
  aynı şekilde çalışır.

**Değişenler:**

- Taban model Unsloth'un çekirdekleriyle yüklenir, gradient checkpointing'i Unsloth
  yapar.
- Hızlı LoRA yolu yalnızca `lora_dropout: 0` iken kullanılır. Boş bırakılan dropout
  Unsloth'ta 0 olur (Hugging Face'te 0.05); elle 0'dan büyük bir değer verdiyseniz
  ön-uçuş tek tıkla düzeltme önerir.
- 8-bit quantization her zaman Hugging Face ile koşar.

İlk doğrulama:

```bash
make build-training-unsloth                         # build-training + build-training-preference sonrası
make smoke-train-docker t=llm-sft-lora UNSLOTH=1    # gerçek konteyner, gerçek Unsloth
cd backend && .venv/bin/python -m pytest tests_live/test_live_unsloth.py -q
```

Canlı modül şunları denetler:

- SFT QLoRA, ORPO (SFT versiyonundan başlayarak) ve sürekli ön eğitim Unsloth ile koşar.
- Katalog modeli `unsloth/...-bnb-4bit` deposuna **yönlendirilmez**.
- Loss düşer ve aynı konfigürasyondaki Hugging Face koşusuyla aynı bantta kalır.
- Unsloth adaptörü standart birleştirme dışa aktarımıyla birleştirilir.
- Hız ve tepe bellek `AKORT_UNSLOTH_PERF_OUT` ile bir dosyaya yazılabilir.

Bağımlılıklar: Unsloth imajı `peft==0.22.0`, `trl==1.13.0` ve `bitsandbytes==0.50.2`
sürümlerini platformun geri kalanıyla paylaşır. Unsloth 2026.10 öyle istediği için iki
kütüphane bu imajda eski kalır: `transformers` 5.17.0 (tabanda 5.27.1) ve `datasets` 4.8.5
(tabanda 5.1.0). Bu, adaptör biçimini etkilemez. Unsloth imajı `unsloth==2026.10.2` ve
`unsloth_zoo==2026.10.2`'yi ekler; ikisinin uyumunu derleme sırasında
`training/docker/verify_unsloth.py` denetler. x86'da `pytorch` tabanıyla (torch 2.6.0)
`xformers==0.0.29.post3` kurulur; `TRAINING_BASE=ngc` ile kurulmaz, NVIDIA'nın Spark
tarifinde olduğu gibi.

**Lisans (imajları derlemeden önce okuyun):**

- `unsloth` paketi (2026.9.11 sürümünde incelendi) çoğunlukla Apache-2.0'dır, ama
  çekirdeğinde **AGPL-3.0-only** dosyalar da vardır: `models/_custom_dtype.py`,
  `models/_uma_safetensors.py`, `models/_remote_code_buffers.py`,
  `dataset_num_proc.py`, `kernels/moe/`.
- `unsloth_zoo` LGPL-3.0-or-later'dır; içindeki `pad_token.py` AGPL-3.0-only'dir.
- Pakette gelen Unsloth Studio (`studio/`) ve CLI (`unsloth_cli/`) AGPL-3.0'dır. Eğitim
  bunları kullanmaz; imajdan silinirler (`verify_unsloth.py --prune-extras`).
- Akort, Unsloth'u değiştirmeden ve yalnızca kendi kurulumunuzda eğitim için kullanır.
  İmajlar yayımlanmaz ve Unsloth ağ hizmeti olarak sunulmaz. Yine de **bir kurumda
  kullanmadan önce lisansı hukuk ekibinizle değerlendirin**.
- İmajların isteğe bağlı olmasının nedeni budur. İmajın olmadığı bir kurulumda `auto`
  her zaman Hugging Face'i seçer ve başka hiçbir şey değişmez.

Ağ ve model kaynağı:

- `use_exact_model_name=True`, Unsloth'un model adını `unsloth/…` deposuna
  yönlendirmesini **ve** eşleme tablosunu GitHub'dan indirmesini kapatır. Bu, paketin
  kaynak kodunda doğrulandı.
- Model yalnızca katalogdaki kaynaktan (HF ya da yerel yol) yüklenir.
- Çalışma sırasında paket kurulmaz.

### 5.8 Canlı test paketi

Canlı testler host'ta, backend sanal ortamından koşar. Arch'ın sistem Python'u (3.14)
sabitlenmiş bağımlılıkların bazılarını kuramaz (`pydantic-core` ve `asyncpg` için 3.14
tekerleği yok); ortamı Python 3.11 ile kurun:

```bash
python -m venv ~/.local/share/uv-tool && ~/.local/share/uv-tool/bin/pip install uv
UV=~/.local/share/uv-tool/bin/uv
$UV python install 3.11
$UV venv --python 3.11 backend/.venv
$UV pip install --python backend/.venv/bin/python -r backend/requirements-dev.txt -r backend/requirements-extra.txt
```

Sonra modülleri tek tek koşun
(`cd backend && .venv/bin/python -m pytest tests_live/test_live_<modul>.py`). Aynı anda
iki oturum açmayın: bir kilit ikincisini durdurur. Demo hesaplar kapalıysa testler geçici
`qa-live-*` hesapları açar. Bazı testler sonuçları bağımsız bir hesapla denetler
(doğruluk, gömmeler, birleştirilmiş model, GGUF); Mac'te bunlar host ortamını kullanır,
burada eğitim, RAG ve GGUF imajlarının içinde, ağ erişimi olmadan koşar. Referans iş
istasyonunda bütün modüller geçer; atlanan testler host ajanının çalışması ya da demo
projesinde örnek veri olması gibi koşullara bağlıdır.

**Küçük bir makinenin sınırları** (referans iş istasyonu: 15 GB RAM, 8 GB kart):

- Belleği en çok RAG modülü zorlar; boş RAM 2,9 GB'a indi. Her iş konteyneri, başladığı
  andaki boş belleğe göre bir host RAM sınırı alır (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`:
  boş bellek eksi 1,5 GB, en az 2 GB). Sınırı aşan iş kendi cgroup'unda durur ve
  **Host RAM'i yetersiz** (`host_oom`) ile kapanır; makinenin geri kalanı etkilenmez. Bu
  sınır yokken bir RAG indeksleme işi 8 GB'a çıkmış ve çekirdeğin OOM killer'ı onu
  öldürmüştü; MinIO 35 saniye diskini kullanamamıştı. 8,1 GB boş bellekle başlayan işler
  6,6 GB sınır aldı. RAM azsa tarayıcı ya da başka büyük bir uygulama işlere kalan payı
  daraltır.
- RAG testlerindeki Gemma3 tabanlı Türkçe gömme modeli
  (`test_index_turkish_embedding_v3`, CPU'da) orada 5,7 GB sınırına sığmaz ve kendi
  cgroup'unda durur; test yalnızca modelin yüklenip yüklenemediğini kaydeder.
- Derlemeler sırasında pip indirmeleri hızlı bir bağlantıda bile zaman zaman
  200–400 KB/s'ye takılır. Derlemeyi yeniden başlatmak çözer.
- Masaüstü kartın 0,5–0,9 GB'ını tutar. vLLM doğrulaması payını o anki boş belleğe göre
  seçer. Ön-uçuş ise kartı paylaşan diğer süreçleri görmez; yalnızca platformun kendi
  oturumlarını düşer.
- Ön-uçuşun bellek formülü referans kartta ölçülerek ayarlandı (Qwen2.5-0.5B, bf16
  LoRA). Bu ayar olmadan tahmin gerçek değerin yaklaşık dörtte biriydi: en büyük terim
  logit tensörüdür (152 bin sözlük). Ölçüm noktaları
  `backend/tests/test_vram_measured_formula.py` içindedir.

### 5.9 8 GB'lık bir kart neyi eğitebilir

Referans kartta (RTX 4060, 8 GB), erişimi kapalı Llama 3.2 1B/3B yerine aynı boyda,
serbestçe indirilebilen modellerle ölçüldü. LLM SFT, 4-bit QLoRA, LoRA r16
(attention+mlp), batch 1, gradient checkpointing açık, örnekler tam uzunlukta. **Gerçek
sınır**, konteynerde uzunluk OOM'a kadar artırılarak bulundu (tek adım, 5 GB host RAM
sınırıyla). **Platform** sütunu, platform üzerinden 10 adımlık gerçek bir eğitimde kartın
tuttuğu tepe değerdir; masaüstünün payı düşülmüştür.

| Model | Parametre | Sözlük | Gerçek sınır: HF | Gerçek sınır: Unsloth | Ön-uçuşun izni (HF / Unsloth) | Platform, 1.024 token (HF / Unsloth) |
|---|---|---|---|---|---|---|
| Gemma 3 1B | 1,0B | 262k | — | 4.096 (2,9 GB) | 1.024 / 1.024 | 6.522 / 3.222 MB |
| Qwen3-1.7B | 2,0B | 152k | 1.024 (5,2 GB) | 16.384 (3,1 GB) | 1.024 / 2.048 | 5.634 / 2.684 MB |
| Qwen2.5-3B | 3,1B | 152k | 1.024 (6,2 GB) | 16.384 (4,7 GB) | 1.024 / 2.048 | 6.862 / 3.924 MB |
| Phi-3.5-mini | 3,8B | 32k | 4.096 (7,0 GB) | 8.192 (3,5 GB) | 4.096 / 4.096 | 4.462 / 3.492 MB |
| Qwen3-4B-2507 | 4,0B | 152k | 1.024 (6,7 GB) | 12.288 (5,6 GB) | reddedildi / 1.024 | — / 4.818 MB |
| Mistral 7B v0.3 | 7,2B | 32k | 512 | 512 | 512 / 512 | 6.414 / 5.484 MB (512) |
| Qwen3-8B | 8,2B | 152k | yüklenemiyor | 512'de bile sığmıyor | reddedildi / reddedildi | — |

Ek platform koşuları: Phi-3.5-mini 4.096 tokende HF 7.528 MB, Unsloth 3.916 MB;
Qwen3-1.7B Unsloth ile 2.048 tokende 3.904 MB; Qwen2.5-3B Unsloth ile 2.048 tokende
4.866 MB. 14 platform koşusunun hiçbirinde ön-uçuş tahmini kartta görülen tepenin altında
kalmadı (en yakını: Phi-3.5 HF 4.096 tokende, tahmin 7.617 MB, gerçek 7.528 MB).

Tablo başka kartlar için bir yol göstericidir, söz değildir: sınırlar kartın boş
belleğiyle, Unsloth'ta ise host RAM'iyle birlikte büyür. Bu modellerin katalog kayıtları
burada ölçülen konfigürasyonları taşır.

**Nasıl okunur:**

- Sözlük boyutu çok şeyi belirler. Hugging Face yolunda 152k sözlüklü Qwen modelleri
  logit tensörü ve fp32 gömme yüzünden 1.024 tokende kalır; 32k sözlüklü Phi 4.096'ya
  çıkar, Mistral 7B de 512 tokenle eğitilir. Qwen3-8B'de iki ayrı gömme ve çıkış matrisi
  (her biri yaklaşık 1,2 GB) 4-bit ağırlıkların yanında karta sığmaz.
- Unsloth aynı kartta 4 ila 16 kat daha uzun bağlam açar: aktivasyonları host RAM'e
  taşır ve kaybı tam logit tensörü olmadan hesaplar. Bedeli host RAM'dir. 15 GB'lık
  referans makinede (masaüstü açıkken iş başına yaklaşık 5 GB) Qwen3-1.7B ve Qwen2.5-3B
  24k tokende, Phi-3.5 ve Qwen3-4B 12–16k'da GPU'dan önce RAM sınırına takıldı. Unsloth
  yükleme sırasında da `max_seq_length`'e göre RAM ayırır; çok uzun bağlam isteyen bir iş
  `host_oom` ile kapanabilir.
- Qwen3-4B'de HF yolunun reddi temkinlidir: model gerçekte yaklaşık 7,3 GB ile sığar.

**Ön-uçuş Unsloth'u ve host RAM'i nasıl hesaplar:**

- Unsloth'un kendi formülü vardır: bir GPU tahmini ve bir host RAM tahmini
  (`host_ram_tight` / `host_ram_exceeded`; öneri olarak sığan bir `max_seq_length`
  verilir). SFT ve sürekli ön eğitimde uzunluk sınırı 32.768'dir. Formül uygulama içi
  kılavuzda, *Eğitim parametreleri → VRAM tahmini* bölümündedir.
- **`lora_dropout` belleği belirler.** 0'dan büyük bir dropout Unsloth'un birleşik LoRA
  çekirdeklerini kapatır ve token başına GPU maliyeti 2,5 ila 3,6 kat artar
  (Qwen3-1.7B 16K tokende: dropout 0 ile 3,0 GB, 0,05 ile 5,2 GB). Yukarıdaki "gerçek
  sınır" sütunu dropout 0 ile ölçüldü. Varsayılanın boş olması ve arka uca göre
  belirlenmesi bu yüzdendir: Unsloth'ta 0, Hugging Face'te 0,05. Elle 0'dan büyük bir
  değer verdiyseniz sınırdaki bir Unsloth tahmininde ilk öneri dropout'u 0 yapmaktır.
- **Model yüklendikten sonra boşalan bellek geri verilir.** Platform modeli tam adıyla
  (bf16 checkpoint) yükleyip 4-bit'e çevirir; glibc ise aksi söylenmedikçe boşalan büyük
  tamponları elinde tutar. İş konteynerleri bu yüzden
  `MALLOC_MMAP_THRESHOLD_=131072` ile başlar (`TRAINING_JOB_MALLOC_MMAP_THRESHOLD`).
  Referans makinede Qwen3-1.7B'nin Unsloth işi 5 GB boş bellekte (otomatik sınır
  yaklaşık 3,6 GB) 1.024 tokende bile `host_oom` ile duruyordu; bu ayarla anonim
  bellek 3,6 GB'tan 1,7 GB'a indi ve iş tamamlandı. Hugging Face yolunda yükleme
  sırasındaki anonim bellek tepesi 2,7 GB'tan 0,5 GB'a indi.
- Host'a taşınan katman sınırları pinned bellekte durur ve PyTorch bu tamponu 2'nin bir
  kuvvetine yuvarlar (Qwen3-4B 4.096 tokende: 20 MB, 32 MB olur); formül bunu hesaba
  katar. Masaüstü açıkken ve 4,2–5,0 GB boş bellekle platform üzerinden denendi:
  host RAM uyarısı alan 4 işin 4'ü de durdu, uyarı almayan işler tamamlandı (Qwen3-1.7B
  1.024 ve 8.192 tokende, dropout 0,05; GPU tahmini gerçek değerin 1,56 ve 1,70 katıydı).
- Referans makinede masaüstü açıkken Unsloth'un uzun bağlamını GPU değil host RAM
  sınırlar: Qwen3-1.7B için yaklaşık 8K, Qwen3-4B için yaklaşık 2K token. Tarayıcı ve
  diğer masaüstü uygulamaları kapalıyken 16K ve üstü mümkün olur.

## 6. Dışa aktarımlar

Bu profilde llama.cpp ve vLLM dışa aktarım imajlarının içinde gelir; bu yüzden her dışa
aktarım hedefi çalışır. (Mac'te `vllm-ready` yoktur, GGUF ise host'a kurulmuş bir
llama.cpp ister.)

Bir LoRA model versiyonu seçin → **Dışa aktarım**:

```
adapter-only        →  birkaç MB
merged-safetensors  →  tam model
gguf (Q4_K_M)       →  llama.cpp ile üretilir
vllm-ready          →  vLLM ile yüklenebilirlik doğrulaması yapar
```

### Doğrulama 6: GGUF dosyası çalışıyor

GGUF dosyası llama.cpp ile yüklenmeli ve bir yanıt üretmelidir:

```bash
# artifact'i indirin, sonra:
llama-cli -m model-Q4_K_M.gguf -p "Merhaba" -n 40 -no-cnv
```

Sınıflandırma modelinde (BERT gibi) GGUF dışa aktarımı **reddedilir**, çünkü o yol
`AutoModelForCausalLM` kullanır. Bu bilinçli bir karardır ve ret mesajı nedenini söyler.

---

## 7. Sorun giderme

| Belirti | Neden | Çözüm |
|---|---|---|
| `Failed to initialize NVML: Driver/library version mismatch` | Sürücü güncellendi, makine yeniden başlatılmadı | `reboot` |
| `could not select device driver "nvidia"` | `nvidia-ctk` çalıştırılmadı | `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `permission denied` (docker.sock) | Kullanıcı `docker` grubunda değil | `usermod -aG docker $USER`, yeniden giriş yapın |
| İmaj derlemesi kök diski dolduruyor (`no space left on device`, yol `/var/lib/containerd/...`) | Derleme yaklaşık 60 GB ister; Docker 29 imajları containerd deposunda tutar ve `data-root` bunu taşımaz | containerd'nin `root`'unu büyük diske taşıyın (§3); `docker builder prune` |
| İş `queued`'da kalıyor | `worker-gpu` çalışmıyor | `./scripts/compose.sh ps`, `docker logs akort-worker-gpu-1` |
| `exit code 2` (OOM) | VRAM yetmedi | Daha küçük ayarlarla otomatik yeniden deneme bir kez koşar; ardından `max_seq_length`'i ve batch boyutunu düşürün |
| Altyapı sayfasında GPU boş görünüyor | Telemetri okunamıyor | Worker'ın `--gpus all` ile başladığından emin olun |
| Worker logunda `worker.docker_unreachable` | Vekil (`docker-proxy`) çalışmıyor ya da soketi okuyamıyor | `./scripts/compose.sh ps docker-proxy`; `./scripts/compose.sh up -d docker-proxy worker-gpu worker-cpu`; vekilin logu: `./scripts/compose.sh logs docker-proxy` |
| İş "Image not found on this machine" ile düşüyor | İş imajı ne çekildi ne derlendi (platform bir işi başlatırken imaj çekmez) | `make images`, ya da derleyin: `make build-training-all build-export` |
| Kod güncellendi ama iş ya da oturum eski gibi davranıyor, ya da vLLM oturumu `PermissionError: '/cache/engine/...'` ile düşüyor | `compose.sh up --build` yalnızca API'yi, worker'ları ve web imajını derler; eğitim, dışa aktarım ve çıkarım imajları eski kalır (eski bir vLLM imajında önbellek dizini yoktur) | Yeni sürümün iş imajlarını getirmek için `./run.sh` çalıştırın. İmajları kendiniz derliyorsanız ve `training/**/Dockerfile*` değiştiyse ilgili imajı yeniden derleyin: `make build-export` (vLLM dahil), eğitim için `make build-training-all`. Etiketi olmayan eski bir vLLM imajında platform önbellek volume'ünü bağlamaz; oturum önbelleksiz açılır |
| İş "Docker API ... needs at least API 1.45" ile düşüyor | Docker Engine < 26 | Docker'ı güncelleyin ya da `.env`'de `AKORT_DATA_DIR` tanımlayın |
| `no kernel image is available for execution on the device` | Varsayılan CUDA 12.4 tabanında RTX 50xx (sm_120) | `make build-training-all build-export TRAINING_BASE=ngc` |
| `make up-gpu` MinIO için `unauthorized` / `manifest unknown` veriyor | `quay.io/minio` imajını kullanan eski bir compose dosyası | Depoyu güncelleyin (`pgsty/minio`) ya da `.env` → `MINIO_IMAGE=<ayna>` |
| Model her koşuda yeniden iniyor | Paylaşılan HF önbelleği bağlanmamış | `TRAINING_HF_CACHE_VOLUME`'ün tanımlı olduğuna bakın (`./scripts/compose.sh config`); `make smoke-train-docker` çalıştırın |

---

## Hızlı komut özeti

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
git checkout "$(git describe --tags --abbrev=0)"   # hazır imajlı son sürüm
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
./run.sh --nvidia            # .env'de rastgele sırlar, imajları getirir; yerel ağ için --lan
curl -s localhost:8000/health/ready
make smoke-train-docker
# → http://localhost:8080
```

İmajları çekmek yerine makinede derlemek için `./run.sh --nvidia --build` kullanın.
RTX 50xx'te imajlar ek bir bayrak gerekmeden NGC tabanıyla derlenir.
