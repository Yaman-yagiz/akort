# İşletim el kitabı

[English](operations.md)

Akort tek bir makinede çalışır; bu yüzden yeniden başlatma, elektrik kesintisi ya da
Docker'ın yeniden başlaması bütün servisleri aynı anda etkiler. Bu el kitabı bu durumları
ve en sık karşılaşacağınız diğer sorunları anlatır. Komutları deponun kök dizininden
çalıştırın. Compose komutlarını, profilin compose dosyaları da eklensin diye
`./scripts/compose.sh` üzerinden verin (örneğin `./scripts/compose.sh exec api bash`).

## Günlük kontroller

```bash
./run.sh --status                          # service states
curl -s localhost:8000/health/ready | jq   # are the dependencies healthy?
```

**Altyapı** sayfası GPU modelini, VRAM'i, kullanımı, sıcaklığı ve frekans düşürmeyi
(throttling), CPU'yu, RAM'i, diski (checkpoint alanı ayrı), çalışan işleri, kuyrukları ve
worker heartbeat'lerini gösterir.

## Makine yeniden başladı ya da elektrik kesildi

1. Servisler kendiliğinden geri gelir (`restart: unless-stopped`).
2. API açılışta heartbeat'i bayatlamış işleri `orphaned` olarak işaretler.
3. **Altyapı** → **Bağlantısı kopan job’lar** → **Devam ettir**, işi son checkpoint'inden
   sürdürür.

Taramayı elle çalıştırmak için:

```bash
./scripts/compose.sh exec api python -m app.cli sweep-orphans
```

## Disk doldu

Belirti: yeni işler `disk_threshold_exceeded` ile reddedilir. Varsayılan eşik %85'tir
(`DISK_USAGE_THRESHOLD_PERCENT`).

```bash
# What takes the space?
curl -s localhost:8000/api/v1/infrastructure -H "Authorization: Bearer $TOKEN" | jq .disk

# Collect checkpoints outside the retention policy now
./scripts/compose.sh exec -T worker-cpu python - <<'PY'
import asyncio
from app.workers.tasks import gc_checkpoints
print(asyncio.run(gc_checkpoints({})))
PY
```

Kalıcı çözüm için koşuların `keep_last_n` değerini düşürün, artık gerekmeyen
checkpoint'lerin korumasını kaldırın ve eski dışa aktarımları silin.

## Eğitimin belleği yetmiyor

1. Platform batch boyutunu yarıya indirir, gradient accumulation'ı iki katına çıkarır
   (efektif batch aynı kalır) ve işi yeni bir koşu olarak bir kez daha kuyruğa alır. Bu
   koşu `auto-downscaled` etiketini taşır ve neyin değiştiğini gösterir.
2. İkinci bir bellek yetmezliği (OOM) hatası işi kesin olarak başarısız sayar.
3. Koşu sayfasındaki **VRAM kullanımı (zaman serisi)** grafiği zirvenin ne zaman
   oluştuğunu gösterir:
   - `loading_model` sırasında: model çok büyük; 4-bit'e geçin;
   - `training` sırasında yavaş bir tırmanış: `max_seq_length` değerini ya da batch
     boyutunu düşürün;
   - `evaluating` sırasında ani bir sıçrama: değerlendirme batch boyutunu ya da üretim
     uzunluğunu düşürün.

## GPU görünmüyor

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
./scripts/compose.sh logs worker-gpu | grep -i nvml
```

- `Driver/library version mismatch`: sürücü güncellenmiş; makineyi yeniden başlatın.
- `could not select device driver`: `sudo nvidia-ctk runtime configure --runtime=docker`,
  ardından `sudo systemctl restart docker` çalıştırın.
- **Altyapı** sayfasında sürücü ve CUDA sürümleri boş: worker NVML'i okuyamıyor. Worker
  GPU erişimiyle çalışmalıdır.

## Nesne deposuna ulaşılamıyor

```bash
./scripts/compose.sh logs minio
./scripts/compose.sh logs api | grep -E "s3.bucket"
```

API, bucket'ları açılışta arka planda ve yeniden deneyerek oluşturur. Bu başarılı olana
kadar logda `s3.buckets_unavailable` görünür. İndirme bağlantıları `S3_PUBLIC_ENDPOINT`
için imzalanır ve tarayıcının bu adrese ulaşabilmesi gerekir. Başka bir bilgisayardan
bağlanıyorsanız bunu makinenin gerçek adresine ayarlayın.

## Kuyruk ilerlemiyor

```bash
./scripts/compose.sh logs worker-gpu --tail=50
./scripts/compose.sh exec redis valkey-cli -a "$REDIS_PASSWORD" zcard arq:queue:gpu
```

- Worker çalışıyor ama iş almıyor: logunda kuyruğa bağlandığını göstermesi gerekir. En
  sık neden, bir host worker'ının ortamındaki yanlış `REDIS_PASSWORD` değeridir.
- Bir iş `preparing` durumunda takılı kaldı: veri seti inmiyor olabilir. Worker logunu
  okuyun.
- macOS'ta host worker'larının (`make worker-host`) çalışıyor olması gerekir.

## Güncelleme

```bash
git pull
./run.sh            # rebuilds the API and web images; migrations run on start
```

`training/` değiştiyse eğitim imajlarını yeniden derleyin. Her migration'ın bir geri
alma (downgrade) adımı vardır; bir sorun çıkarsa
`./scripts/compose.sh exec api alembic downgrade -1` çalıştırın.

Kurulumunuz hâlâ DaVinci adını kullanıyorsa (projenin ilk açık sürümden önceki adı),
kurulum rehberindeki [DaVinci'den yükseltme](install.tr.md#davinciden-yükseltme)
adımlarını izleyin.

## Anahtarları yenilemek

İki anahtar vardır ve birbirinden bağımsız yenilenir:

- `SECRET_KEY` oturumları (erişim, yenileme, MFA) ve iş token'larını imzalar; her tür
  kendi HKDF alt anahtarını kullanır.
- `ENCRYPTION_KEY` veritabanında saklanan sırları şifreler: Hugging Face token'ları,
  webhook adresleri ve sırları, MFA sırları ve kurtarma kodlarının hash'leri.

### `SECRET_KEY`: kimsenin oturumunu kapatmadan

1. `.env` içinde yeni değeri `SECRET_KEY`'e, eskisini `SECRET_KEY_PREVIOUS`'a yazın.
2. `./run.sh` çalıştırın. Eski oturumlar ve çalışan işlerin token'ları geçerli kalır;
   yenileri yeni anahtarı kullanır.
3. Yenileme token'ının ömrü (`REFRESH_TOKEN_TTL_DAYS`) ve en uzun işiniz geride
   kaldığında `SECRET_KEY_PREVIOUS`'u boşaltıp yeniden başlatın.

### `ENCRYPTION_KEY`: saklanan sırları okunur tutarak

1. Yeni değeri `ENCRYPTION_KEY`'e, eskisini `ENCRYPTION_KEY_PREVIOUS`'a yazın ve
   `./run.sh` çalıştırın.
2. `make rotate-secrets` saklanan her sırrı yeni anahtarla yeniden şifreler ve sayıları
   yazar. Okunamayan bir kayıt varsa 1 koduyla çıkar ve hiçbir şeyi değiştirmez.
3. `ENCRYPTION_KEY_PREVIOUS`'u boşaltıp yeniden başlatın.

MFA kurtarma kodları hash olarak saklandığı için yeniden şifrelenemez. Eski anahtar
listede durdukça çalışmaya devam ederler ve kullanıcılar kodlarını yeniledikçe yeni
anahtara geçerler. Eski anahtar kaldırılınca eski kodlar çalışmaz; kullanıcılar
**Ayarlar** → **İki adımlı doğrulama** → **Yeni kurtarma kodları** ile yenilerini
oluşturur.

## İmaj kökeni, tarama ve SBOM'lar

Her imaj, derlendiği commit'i `org.opencontainers.image.revision` OCI etiketinde taşır;
çalışma ağacında commit edilmemiş değişiklik varsa sona `-dirty` eklenir. Konteynerlerde
`.git` olmadığı için reprodüksiyon paketi commit'i bu etiketten okur:

```bash
docker inspect -f '{{ index .Config.Labels "org.opencontainers.image.revision" }}' akort/api:1
```

Kirli (dirty) bir ağaçtan derlenmiş platform imajıyla koşan iş *tekrarlanamaz* olarak
işaretlenir.

`make scan-images` Trivy'yi çalıştırır (düzeltmesi olan kritik bir açıkta 1 koduyla
çıkar) ve her imaj için `sbom/` altına bir CycloneDX SBOM (yazılım malzeme listesi)
yazar. Varsayılan olarak API ve web imajlarını tarar. Eğitim imajları büyüktür;
gerektiğinde onları da ekleyin:

```bash
make scan-images SCAN_IMAGES="akort/api:1 akort/web:1 akort/training-llm-sft-lora:1"
```
