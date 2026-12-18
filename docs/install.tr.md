# Kurulum rehberi

[English](install.md)

Akort tek bir makinede çalışır. Neyin nerede çalışacağını **kurulum profili** belirler.
Profil bir kez seçilir ve `.env`'e yazılır. Sonraki her komut (`./run.sh`, `make`,
yedekler) aynı compose dosyalarını kullanır.

| Profil | Makine | Tipik kullanım | Eğitim nerede koşar |
|---|---|---|---|
| `spark` | NVIDIA DGX Spark (GB10, aarch64, 128 GB birleşik bellek) | Yerel ağdaki ekip sunucusu | GPU erişimli konteynerlerde |
| `nvidia` | NVIDIA GPU'lu x86_64 Linux | İş istasyonu ya da ikinci sunucu | GPU erişimli konteynerlerde |
| `mac` | Apple Silicon Mac | Geliştirme, küçük modeller | MPS ile host süreçlerinde |
| `demo` | GPU'suz herhangi bir makine | Arayüzü denemek, arayüz geliştirme | Eğitim yok: kayıtlı bir koşu oynatılır |

Profil verilmezse Akort makineye bakarak seçer: arm64 macOS → `mac`; NVIDIA konteyner
çalışma zamanı olan Linux → aarch64'te `spark`, x86_64'te `nvidia`; diğerleri → `demo`.
`make profile` etkin profili ve compose dosyalarını gösterir.

`nvidia`, `spark` ve `mac` profillerinin her biri bir referans makinede denendi; makineler
[Test ortamları](test-environments.tr.md) sayfasında anlatılır. Bu sayfadaki süreler ve
boyutlar yaklaşıktır, donanımınıza ve ağınıza göre değişir.

## Gereksinimler

- Compose v2 ile Docker Engine 26+ (macOS'ta Docker Desktop).
- Servisler için yaklaşık 20 GB, CUDA iş imajları için ayrıca yaklaşık 45 GB (x86_64) ya
  da 55 GB (DGX Spark) boş disk ([Hazır imajlar](#hazır-imajlar)).
- `nvidia` ve `spark` için: NVIDIA sürücüsü (RTX 50xx ve DGX Spark için 580 ya da üstü)
  ve NVIDIA Container Toolkit.
- `mac` ve geliştirme için: Python 3.11 ya da 3.12, Node.js 22+ ve `make`.
- Güncel bir tarayıcı: Chrome/Edge 111+, Safari 16.4+ ya da Firefox 128+.

## İlk başlatma

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./run.sh --<profil>
```

İlk çalıştırma:

- bütün sırları (`SECRET_KEY`, `ENCRYPTION_KEY`; veritabanı, nesne deposu, kuyruk ve
  Grafana parolaları) ve ilk yönetici parolasını rastgele üretir. Parola bir kez ekrana
  yazılır ve `.env`'de `SEED_ADMIN_PASSWORD` olarak saklanır. Yönetici hesabı
  `admin@example.com`'dur; ilk girişten sonra parolayı değiştirin (Ayarlar → Parola);
- çalışılan sürümün hazır imajlarını çeker ya da imajları derler
  ([Hazır imajlar](#hazır-imajlar));
- veritabanı migration'larını uygular; şablon kataloğunu, bir demo projesini ve kayıtlı
  bir demo koşusunu oluşturur;
- bütün servisler sağlıklı olana kadar bekler ve adresleri yazar.

`./run.sh`'i yeniden çalıştırmak kurulumu günceller; sırların üzerine hiçbir zaman yazmaz.

Hazır imajlar sürümler (release) için yayımlanır. Varsayılan dalın klonu genellikle son
sürümün birkaç commit ilerisindedir; `./run.sh` o zaman imajları derler. Hazır imajları
kullanmak için önce son sürüme geçin:

```bash
git checkout "$(git describe --tags --abbrev=0)"
```

`mac` ve `demo` profilleri yerel geliştirme için bilinen parolalı iki demo hesap da açar:
`researcher@example.com` / `researcher12345` ve `viewer@example.com` / `viewer12345`.
Sunucu profilleri açmaz.

## NVIDIA GPU'lu Linux (`nvidia`)

1. NVIDIA sürücüsünü, Docker'ı ve NVIDIA Container Toolkit'i kurun; çalışma zamanını
   kaydedip Docker'ı yeniden başlatın:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # GPU'nuzu yazmalı
   ```

   Sürücü güncellemesinden sonra makineyi yeniden başlatın; aksi halde konteynerler
   `Driver/library version mismatch` ile düşer.

2. Başlatın:

   ```bash
   ./run.sh --nvidia            # yalnızca bu makine erişir (varsayılan)
   ./run.sh --nvidia --lan      # ya da sunucu gibi yerel ağa açın
   ```

   Servisler açıldıktan sonra `./run.sh` eğitim, dışa aktarım ve çıkarım imajlarını
   getirir (ilk seferde yaklaşık 20 GB indirme). Tabanları, Ampere ve Ada kartlar
   (RTX 30xx, 40xx) için PyTorch 2.6 + CUDA 12.4'tür. RTX 50xx ve diğer Blackwell kartlar
   NGC tabanını ister; onun hazır x86_64 sürümü yoktur: `./run.sh` kartı görür ve iş
   imajlarını burada `TRAINING_BASE=ngc` ile derler (bir saat ya da daha uzun). Elle:
   `make build-training-all build-export TRAINING_BASE=ngc`.

Daha fazla ayrıntı (sürücü ve Docker kurulumu, imajlar için disk alanı, ilk çalıştırma
kontrol listesi, 8 GB'lık bir kartın neyi eğitebileceği):
[hardware/nvidia-linux.tr.md](hardware/nvidia-linux.tr.md).

## NVIDIA DGX Spark (`spark`)

```bash
./run.sh --spark                 # .env'i üretir, başlatır, sağlıklı olana kadar bekler, imajları getirir
```

arm64 iş imajları NVIDIA'nın NGC PyTorch tabanı üzerine kuruludur; `make
build-training-spark`'ın makinede derlediğiyle aynıdır (`./run.sh --spark --build`
çekmek yerine böyle derler).

`spark` profili makineyi ekip sunucusu olarak kurar:

- Yerel ağa HTTPS ile açılır: arayüz `https://<sunucu>`, S3 API
  `https://<sunucu>:9443`. Kurum içi bir sertifika otoritesi (CA) ve sunucu sertifikası
  üretir (`volumes/tls/`); CA'yı her ekip bilgisayarına bir kez ekleyin ([TLS](#tls)).
  Sunucu adı `hostname -f`'ten alınır; başka bir ad için
  `./run.sh --spark --host akort.ofis`.
- `ENVIRONMENT=prod` yapar: API varsayılan ya da zayıf bir sırla, demo hesaplarla ya da
  `CORS_ORIGINS=*` ile açılmayı reddeder.
- İşler birleşik belleği paylaşır: tahmini bellekleri bütçeye sığdığı sürece en fazla 6
  iş yan yana koşar (`GPU_WORKER_MAX_JOBS=6`); diğerleri **Bellek bekliyor** aşamasında
  bekler. Açık çıkarım oturumlarının payı da aynı bütçeden düşer.

Ayrıntılı notlar (sürücü, birleşik bellek, doğrulama listesi):
[hardware/dgx-spark.tr.md](hardware/dgx-spark.tr.md).

## Mac (Apple Silicon, `mac`)

macOS'taki Docker, Metal cihazını konteynere geçiremez; bu yüzden eğitim host
süreçlerinde koşar ([ADR-0008](ADR/0008-local-process-provider.tr.md)):

```bash
make setup                   # backend ve frontend ortamları
make setup-training-host     # training/.venv: MPS'li PyTorch (~1,5 GB)
./run.sh --mac               # servisler Docker'da, hepsi 127.0.0.1'e bağlı
make worker-host q=gpu       # ikinci terminal: eğitim
make worker-host q=cpu       # üçüncü terminal: doğrulama, dışa aktarım, RAG indeksleme
make agent                   # isteğe bağlı, dördüncü terminal: Mac'in gerçek donanımını ölçer
```

Host ajanı olmadan platform Mac'in değil, Docker sanal makinesinin CPU ve belleğini görür.

Apple Silicon'daki sınırlar:

- bitsandbytes yok, yani 4-bit ya da 8-bit QLoRA yok; ön kontrol bunu söyler ve bf16
  LoRA önerir. CUDA dışında modeller fp32 yüklenir.
- `vllm-ready` dışa aktarımı CUDA ister ve baştan reddedilir.
- GGUF ve Ollama dışa aktarımları host'ta llama.cpp ister. Yerini Akort'a bildirin:

  ```bash
  brew install llama.cpp                            # llama-quantize, llama-server
  git clone https://github.com/ggml-org/llama.cpp   # convert_hf_to_gguf.py
  ```

  ```ini
  # .env
  LLAMA_CPP_DIR=/Users/<siz>/llama.cpp
  LLAMA_QUANTIZE=/opt/homebrew/bin/llama-quantize
  ```

  Ardından servisleri (`./run.sh`) ve host worker'larını yeniden başlatın.

Host ortamları `git pull` ile yenilenmez. `make worker-host`, `backend/.venv` ve
`training/.venv`'deki sabit sürümleri depoyla karşılaştırır ve fark varsa başlamaz;
güncellemeden sonra `make setup-backend setup-training-host` çalıştırın.

## GPU'suz demo (`demo`)

```bash
./run.sh --demo
```

Gerçek eğitim yapılmaz. Bütün arayüz, gerçek bir koşudan kaydedilmiş olay akışıyla
çalışır ve her demo öğesi öyle işaretlenir
([ADR-0005](ADR/0005-compute-provider-interface.tr.md)).

## Günlük komutlar

| İş | Komut |
|---|---|
| Başlat ya da güncelle | `./run.sh` (profil `.env`'den okunur) |
| İmajları başlatmadan getir | `make images` (`make images BUILD=1` derler) |
| Durdur (veri korunur) | `./run.sh --stop` |
| Durum | `./run.sh --status` |
| Loglar | `make logs` |
| İzleme (Prometheus, Alertmanager, Grafana) | `make up-monitoring` |
| Yedek | `make backup` (bkz. [backup.md](backup.tr.md)) |
| Profil ve compose dosyaları | `make profile` |
| Herhangi bir compose komutu | `./scripts/compose.sh <komut>`, ör. `./scripts/compose.sh exec api bash` |

`docker compose -f infra/docker-compose.yml …` ile doğrudan çalıştırmayın: profilin ek
compose dosyaları (GPU, birleşik bellek sınırları, veri dizini, TLS) düşer.

`./run.sh` başlatmayı doğrulayamazsa `/health/ready`'yi okur ve hangi durum olduğunu
söyler: API hiç açılmadı, API açık ama bir bağımlılık (PostgreSQL, Valkey, MinIO) hazır
değil, ya da API beklenmeyen bir yanıt verdi. Ardından düşen servisin son log satırları
gelir.

## Güncelleme

Hazır imajlarıyla bir sonraki sürüme:

```bash
git fetch --tags
git checkout v1.0.1          # yeni sürüm
./run.sh
```

Bunun yerine varsayılan dalı izlemek (`git pull`, ardından `./run.sh`) imajları makinede
derler.

`./run.sh` API ve web imajlarını çeker (ya da derler), açılışta yeni migration'ları
uygular, ardından yeni sürümün iş imajlarını getirir; güncelleme yalnızca değişen
katmanları indirir. Sonrasında `docker image prune` önceki sürümün imajlarını siler. Koşan
iş varsa önce sorar: worker'ı durdurmak iş konteynerini de durdurur (eğitim iptal
checkpoint'ini yazar) ve işi `orphaned` yapar; koşu sayfası son checkpoint'ten devam
etmeyi önerir.

### DaVinci'den yükseltme

Akort, ilk herkese açık sürümünden önce DaVinci adını taşıyordu. Konteyner, volume, ağ
ve imaj adları `davinci`'den `akort`'a geçti; `DAVINCI_*` ayarları artık `AKORT_*`.
Docker volume'leri yeniden adlandıramaz; veriyi bir betik kopyalar:

```bash
make backup                            # her şeyden önce, eski kodla
./scripts/compose.sh down              # eski yığını ESKİ kodla durdurun; volume'ler korunur
# macOS'ta host worker'larını da durdurun
git pull
scripts/migrate_compose_project.sh --dry-run    # planı görün
scripts/migrate_compose_project.sh              # volume'leri kopyala, .env'i güncelle, imajları etiketle
./run.sh
```

Eski yığını `git pull`'dan önce durdurun: yeni compose dosyaları yeni adları kullanır ve
eski konteyner ve ağlarla eşleşmez. Kopya için eski volume'ler kadar boş disk gerekir; eski
volume'ler siz silene kadar durur.

Betik her `davinci_<ad>` volume'ünü boş bir `akort_<ad>` volume'üne kopyalar ve dosya
sayısını ve boyutunu karşılaştırır. Dolu bir volume'ün üzerine asla yazmaz; eski bir
volume'ü kullanan konteyner hâlâ çalışıyorsa durur. `.env`'i yedekler ve yalnızca proje
adını, ağ adlarını, imaj adlarını ve ayar adlarını değiştirir; sırlar olduğu gibi kalır.
Yerel `davinci/*` imajlarınıza `akort/*` etiketi ekler, eğitim imajlarını yeniden
derlemek gerekmez. Kuyruk deposu Redis'ten Valkey'e geçer; Valkey Redis 7.4 verisini
okuyamadığı için kuyruk boş başlar (kalıcı her şey PostgreSQL'dedir, kuyruktaki işler
yeniden alınır). Eski volume'ler silinmez; yeni kurulum çalışınca yazdırılan
`docker volume rm` komutlarıyla silebilirsiniz. `dvt_` ile başlayan API token'ları
süreleri dolana kadar çalışmaya devam eder; yeni token'lar `akt_` ile başlar. DaVinci
ile alınan yedekler eskisi gibi geri yüklenir.

Başka sistemlerin gördüğü üç ad da değişti:

- Giden webhook'lar `X-DaVinci-*` yerine `X-Akort-Signature` ve `X-Akort-Timestamp` ile
  imzalanır (ayrıca `X-Akort-Event`, `X-Akort-Delivery`); alıcılarınızı güncelleyin.
- Prometheus metrikleri `mtp_` yerine `akort_` ile başlar. Kurulumla gelen Grafana
  panoları ve uyarılar yeni adları kullanır; kendi sorgularınızı güncelleyin.
- Web arayüzü oturumu ve ayarları yeni tarayıcı anahtarlarında tutar; herkes bir kez
  daha giriş yapar ve dili yeniden seçer.

## Hazır imajlar

Her sürüm, bir kurulumun ihtiyaç duyduğu bütün imajları linux/amd64 ve linux/arm64 için
GitHub Container Registry'de yayımlar; her imajın SBOM'u, provenance kaydı ve anahtarsız
cosign imzası vardır. Yaklaşık boyutlar (indirme / diskte):

| İmajlar | x86_64 | arm64 (DGX Spark; Mac'te yalnızca API ve web) |
|---|---|---|
| API (worker'lar da) ve web | 0,5 / 1,7 GB | 0,5 / 1,7 GB |
| Eğitim, değerlendirme, dışa aktarım ve RAG: ortak CUDA tabanlı 16 imaj | 6 / 13 GB, PyTorch 2.6 + CUDA 12.4 | 12 / 25 GB, NGC PyTorch 25.11 |
| vLLM (dışa aktarım kontrolü ve çıkarım oturumları) | 9 / 20 GB | 10 / 20 GB |
| llama.cpp (GGUF oturumları; Ampere ve sonrası) | 4 / 9 GB | 4 / 9 GB |

`./run.sh` çalışılan commit'in imajlarını çeker
(`ghcr.io/yaman-yagiz/akort-<ad>:sha-<commit>`) ve platformun çalıştırdığı adlarla
etiketler (`akort/<ad>:1`); allowlist, imaj etiketleri ve tekrarlanabilirlik kayıtları
yerel derlemedeki gibi çalışır. Worker'lar yine hiçbir imajı çekmez: yalnızca makinede
hazır olan, allowlist'teki imajları başlatır. `mac` ve `demo` profilleri yalnızca API ve
web imajlarını kullanır.

`./run.sh` imajları şu durumlarda, eskiden olduğu gibi makinede derler:

- siz isterseniz: `./run.sh --build` ya da `.env`'de `AKORT_BUILD_IMAGES=1`. İnternetsiz
  (air-gapped) kurulumlar bunu kullanır; derleme yine açık taban imajlarını (Python,
  Node.js, nginx, PyTorch ya da NGC, vLLM, CUDA) bir aynadan ister;
- çalışma ağacında yerel değişiklik varsa ya da commit iki sürüm arasındaysa;
- registry'ye ulaşılamazsa ya da bu mimari için bir imaj eksikse. Eksik tek bir imaj
  yalnızca kendi imaj ailesinin derlenmesine yol açar.

Derleme, birkaç dakikadan (API ve web) iş imajları için bir saatin üzerine kadar sürer
(llama.cpp CUDA çekirdeklerini derler). İki imaj hiçbir zaman hazır yayımlanmaz: Unsloth
imajları (AGPL-3.0 dosyalar, bkz. [hardware/nvidia-linux.tr.md](hardware/nvidia-linux.tr.md);
`make build-training-unsloth`) ve TensorRT-LLM (25–60 GB; `make build-inference-trtllm`).

Diğer ayarlar: `AKORT_IMAGE_REGISTRY` bir kurum aynasını gösterir (imaj adları
`<önek>-<ad>`, varsayılan önek `ghcr.io/yaman-yagiz/akort`); `AKORT_IMAGE_TAG=1.0.1
./run.sh` belirli bir etiketi bir kez çeker. İmzayı doğrulamak için:

```bash
cosign verify ghcr.io/yaman-yagiz/akort-api:1.0.1 \
  --certificate-identity-regexp '^https://github.com/Yaman-yagiz/akort/\.github/workflows/release\.yml@' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

### İmajları yayımlamak (bakımcılar ve fork'lar)

Bir `v*` etiketi göndermek [sürüm iş akışını](../.github/workflows/release.yml) çalıştırır.
Her imajı GitHub'ın x86_64 ve arm64 runner'larında yerel mimaride derler (yaklaşık 45 iş,
2–3 saat; çoğu llama.cpp ve NGC tabanı) ve `<sürüm>`, kanal etiketi `1` (ön sürümlerde
değil) ile `sha-<commit>` etiketlerini yayımlar. Elle çalıştırma (Actions → Release images
→ Run workflow) bir dal için `sha-<commit>` yayımlar. Başarısız bir imaj diğerlerini
durdurmaz; son iş eksik olanları listeler, kurulumlar çekemediklerini derler.

Kişisel hesaptan gönderilen paketler özel (private) başlar. İlk çalıştırmadan sonra her
paketi bir kez açın (profiliniz → Packages → `akort-<ad>` → Package settings → Change
visibility → Public): `akort-api`, `akort-web`, `scripts/images.sh --list jobs`'un yazdığı
19 iş imajı, `akort-training-base` ve `akort-training-base-cpu`. O zamana kadar çekme
başarısız olur ve kurulumlar imajları kendileri derler.

## Kalıcı veri başka bir diskte

`.env`'e mutlak bir yol yazın; veri dizini compose dosyası her komuta kendiliğinden
eklenir:

```bash
AKORT_DATA_DIR=/srv/akort
sudo install -d -o 1000 -g 1000 /srv/akort/{workspaces,hf-cache,checkpoints}
sudo install -d /srv/akort/{postgres,redis,s3}
```

Mevcut named volume'lerdeki veri kendiliğinden taşınmaz: önce yedek alın
(`make backup`), yolu yazın, sonra geri yükleyin (`scripts/restore.sh --yes <yedek>`).

## Durağan veri şifreleme (isteğe bağlı)

Kalıcı veri (vektörler dahil PostgreSQL, nesneler, checkpoint'ler, model önbelleği)
Akort tarafından şifrelenmez. İki katman eklenebilir:

1. **Veri diski:** `AKORT_DATA_DIR`'i (ya da Docker'ın veri kökünü) LUKS ile şifrelenmiş
   bir dosya sisteminde tutun. En kolayı işletim sistemini kurarken disk şifrelemeyi
   seçmektir.
2. **Nesne deposu:** MinIO nesneleri SSE-S3 ile şifreler:

   ```bash
   echo "MINIO_KMS_SECRET_KEY=akort-sse:$(openssl rand -base64 32)" >> .env
   ./run.sh
   make encrypt-objects        # daha önce yazılmış nesneleri şifreler
   make verify-encryption      # iki katmanı da denetler; eksik varsa 1 ile çıkar ve ne olduğunu yazar
   ```

   **Anahtar kaybolursa şifreli nesneler okunamaz.** `MINIO_KMS_SECRET_KEY`'i
   `SECRET_KEY` ve `ENCRYPTION_KEY` gibi yedeklerden ayrı saklayın (parola kasasında).

## Yerel modeller

Hugging Face Hub dışından model eklemek için (LM Studio ya da Ollama'nın GGUF dosyaları,
kendi HF biçimli klasörleriniz, tarayıcıdan yükleme) bir ya da iki dizin tanımlayın.
İkisi de mutlak host yoludur ve API'ye, worker'lara ve iş konteynerlerine aynı yolla
bağlanır:

| Ayar | İçerik | Erişim |
|---|---|---|
| `LOCAL_MODELS_DIR` | HF klasörleri ve `.gguf` dosyaları; yüklemeler `uploads/` altına | API yazar, işler okur |
| `OLLAMA_MODELS_DIR` | Ollama deposu (`manifests/` + `blobs/`, genelde `~/.ollama/models`) | Her yerde salt okunur |

Yeni kurulum `LOCAL_MODELS_DIR=<depo>/volumes/models` yazar. Dizin uid 1000'e ait
olmalıdır. Ayarı değiştirdikten sonra servisleri yeniden başlatın. GGUF modeller çıkarım
oturumlarında llama.cpp ile açılır: NVIDIA'da motor imajını bir kez derleyin
(`make build-inference-llamacpp`); Mac'te `brew install llama.cpp` ile gelen
`llama-server` kullanılır.

## TLS

Ağa açılan kurulumlarda TLS varsayılan olarak açıktır (`AKORT_TLS=1`); `./run.sh --tls`
ya da `./run.sh --no-tls` ile açılıp kapatılır.

`./run.sh` her başlatmada `scripts/make_certs.sh`'i çağırır (elle: `make certs`):

- `volumes/tls/ca/ca.crt` kurum içi CA'dır. Anahtarı sunucudan çıkmaz ve hiçbir
  konteynere bağlanmaz. CA yalnızca bu kurulumun adlarını ve özel IP aralıklarını
  imzalayabilir (ad kısıtlaması); anahtarı çalınsa bile ekibin tarayıcısında başka bir
  site için sertifika üretilemez.
- Sunucu sertifikası (825 gün) sunucu adını, `localhost`'u, makinenin adlarını ve özel
  IP'lerini kapsar. Süresi dolmadan 30 gün önce ya da sunucu adı değişince kendiliğinden
  yenilenir. Ek ad için: `make certs HOST=akort.ofis.local`.

CA'yı her ekip bilgisayarına bir kez ekleyin (`ca.crt` gizli değildir). Önce parmak
izini sunucudakiyle karşılaştırın:
`openssl x509 -in volumes/tls/ca/ca.crt -noout -fingerprint -sha256`.

| Sistem | Komut |
|---|---|
| macOS | `sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain ca.crt` |
| Windows | `certutil -addstore -f Root ca.crt` (yönetici PowerShell) |
| Ubuntu / Debian | `sudo cp ca.crt /usr/local/share/ca-certificates/akort.crt && sudo update-ca-certificates` |
| Arch / Fedora | `sudo trust anchor --store ca.crt` |
| Firefox | Ayarlar → Gizlilik ve Güvenlik → Sertifikalar → Sertifikaları Göster → Yetkililer → İçe Aktar |

Kurumunuzun kendi sertifikasını kullanmak için sertifikayı (zinciriyle)
`volumes/tls/server/server.crt`'ye, anahtarı `volumes/tls/server/server.key`'e (izin
`600`) koyun. Betik kendi imzalamadığı sertifikaya dokunmaz; yalnızca süresini ve
adlarını denetler, sorun görürse uyarır. `AKORT_TLS_DIR` başka bir dizini gösterir.

Portlar: `WEB_TLS_PORT` (443) ve `S3_TLS_PORT` (9443). TLS açıkken 8080 yalnızca HTTPS'e
yönlendirir ve MinIO'nun düz portu (9000) `127.0.0.1`'e bağlanır.

### Mevcut kurulumu ağa açmak

```bash
./run.sh --lan --host <sunucu-adı> --tls
```

Ağ ayarlarını yazar ve `ENVIRONMENT=prod` yapar. Mevcut sırları hiçbir zaman değiştirmez:
veritabanı ve nesne deposu onlarla kuruldu. Bunlar hâlâ örnek değerlerse betik uyarır ve
API açılmaz. Şu sırayla değiştirin: yönetici parolası (arayüzden), PostgreSQL parolası
(`ALTER USER … WITH PASSWORD` ve `.env`'de `POSTGRES_PASSWORD`), `MINIO_ROOT_PASSWORD`,
sonra `SECRET_KEY` (bütün oturumlar kapanır, kayıtlı Hugging Face token'ları yeniden
girilmelidir). `SEED_DEMO_USERS=false` olduğundan emin olun ve demo hesaplarını
Ayarlar → Kullanıcılar'dan silin. Ardından `./run.sh`.

Ağdan yalnızca nginx'e ulaşılır: 443'te arayüz (API `/api/` altında), 9443'te S3 API
(yalnızca imzalı istekler). API, MinIO konsolu, Prometheus, Grafana ve MLflow
`127.0.0.1`'i dinler; SSH tüneliyle erişin:

```bash
ssh -L 9001:127.0.0.1:9001 -L 3000:127.0.0.1:3000 siz@<sunucu>
# MinIO konsolu http://localhost:9001 · Grafana http://localhost:3000
```

## Tek oturum açma (isteğe bağlı)

Kurumunuzda bir OpenID Connect sağlayıcısı varsa (Entra ID, Keycloak, …) `.env`'deki
`OIDC_*` ayarlarıyla bağlayın ([ADR-0013](ADR/0013-oidc-sso.tr.md)). Yerel hesaplar
çalışmaya devam eder; SSO hiçbir zaman zorunlu değildir.

## MLflow (isteğe bağlı)

MLflow'da koşu takibi varsayılan olarak kapalıdır
([ADR-0019](ADR/0019-optional-mlflow.tr.md)). Koşuları MLflow'a yansıtmak için
`.env`'de `MLFLOW_TRACKING_URI=http://mlflow:5000` yazın. MLflow'da kimlik doğrulaması
yoktur ve artifact'ları nesne deposunun root kimliğiyle sunar; bu yüzden yalnızca
`127.0.0.1`'i dinler.
