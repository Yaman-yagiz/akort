# Yedekler ve geri yükleme tatbikatları

[English](backup.md)

Bir yedek ancak geri yüklenebiliyorsa işe yarar. Tatbikatı (`make restore-drill`) yedek
aldığınız sıklıkta çalıştırın.

## Neler yedeklenir

| Bölüm | Nerede | Yedekte | Not |
|---|---|---|---|
| Platform veritabanı | PostgreSQL, `public` şeması | Evet | Kullanıcılar, projeler, koşular, değerlendirmeler, denetim kaydı |
| MLflow üst verisi | PostgreSQL, `mlflow` şeması | Evet | Aynı döküm |
| Veri setleri | MinIO bucket'ı `datasets` | Evet | |
| Checkpoint'ler, loglar, reprodüksiyon paketleri | MinIO bucket'ı `artifacts` | Evet (varsayılan) | `--skip-checkpoints` ağırlıkları dışarıda bırakır; terfi etmiş bir model de bir checkpoint'tir |
| Dışa aktarımlar | MinIO bucket'ı `exports` | Evet | |
| Ses özniteliği önbelleği | MinIO bucket'ı `cache` | Hayır | Eğitim sırasında yeniden hesaplanır |
| Hugging Face model önbelleği | `akort_hf-cache` volume'u (ya da `<AKORT_DATA_DIR>/hf-cache`) | Hayır | Yeniden indirilir; çevrimdışı bir kurulumda işleri çalıştırmadan önce yeniden doldurun |
| İş kuyruğu | Valkey | Hayır | Yarıda kalan işler `orphaned` görünür ve son checkpoint'lerinden devam eder |
| **`SECRET_KEY`, `ENCRYPTION_KEY`, `MINIO_KMS_SECRET_KEY`** | `.env` | **Hayır, bilerek** | Aşağıya bakın. Nesneler şifresi çözülmüş olarak kopyalanır; yedek diskini şifreli tutun |

### Anahtarlar neden yedekte yok

Veritabanında saklanan sırlar (Hugging Face ve Kaggle token'ları, webhook sırları ve
adresleri, MFA sırları) `ENCRYPTION_KEY`'den, eski kurulumlarda `SECRET_KEY`'den
türetilen bir anahtarla şifrelenir. Koruduğu verinin yanında duran bir anahtar hiçbir
şeyi korumaz.

1. Anahtarları yedeklerden ayrı tutun: bir parola yöneticisinde ya da kurumunuzun sır
   deposunda.
2. Yedek yalnızca anahtar parmak izlerini tutar (`manifest.json`). Geri yükleme,
   `.env`'deki `ENCRYPTION_KEY`, `ENCRYPTION_KEY_PREVIOUS` ya da `SECRET_KEY`
   değerlerinden birinin yedekteki sırları şifreleyen anahtar olduğunu denetler.
3. Anahtar kaybolursa veri yine geri gelir; yalnızca şifreli sırlar okunamaz ve bir
   yönetici onları yeniden girer. `--accept-key-mismatch` vermezseniz geri yükleme durur.
4. Nesne şifrelemesi (`MINIO_KMS_SECRET_KEY`) açıksa nesneler şifresi çözülmüş olarak
   kopyalanır; geri yükleme bu anahtara ihtiyaç duymaz. Ama çalışan nesne deposunun
   anahtarı kaybolursa o depodaki nesneler ancak bir yedekten geri gelebilir.

## Yedek almak

```bash
make backup                    # into ./backups/<timestamp>
make backup dest=/mnt/backup   # onto another disk
```

Betik:

1. veritabanını `pg_dump -Fc` ile döker (platform ve MLflow tek dosyada) ve aynı anlık
   görüntüden her tablonun satır sayısını kaydeder;
2. bucket'ları kopyalar ve kopyalanan nesne sayısını kaynakla karşılaştırır; nesne üst
   verisi (içerik türü, platformun SHA-256 değeri) `objects/.meta/<bucket>.jsonl`
   dosyasına yazılır;
3. `manifest.json` dosyasını yazar: şema revizyonu, git commit'i, dökümün SHA-256 değeri,
   anahtar parmak izleri, satır ve nesne sayıları.

Sıra önemlidir: önce veritabanı, sonra nesneler alınır; böylece veritabanının andığı her
nesne kopyada bulunur. `backups/` `.gitignore` içindedir; yedeklerinizi şifreli bir
depolamaya taşıyın.

Örnek zamanlama (her gece 02:30'da, 14 gün sakla):

```cron
30 2 * * * cd /opt/akort && scripts/backup.sh --dest /mnt/backup >> /var/log/akort-backup.log 2>&1
0 4 * * * find /mnt/backup -maxdepth 1 -type d -mtime +14 -exec rm -rf {} +
```

## Tatbikat: yedeğin geri yüklendiğini kanıtlamak

```bash
make restore-drill b=backups/20260923T215435Z
```

Tatbikat çalışan kuruluma dokunmaz. Geçici bir ağda boş bir PostgreSQL ve boş bir MinIO
başlatır, yedeği bunlara geri yükler ve şunları denetler:

- dökümün SHA-256 değeri manifest ile aynı (yedek bozulmamış);
- anahtar parmak izi eşleşiyor (sırların şifresi çözülebilir);
- şema revizyonu aynı;
- her tablonun satır sayısı ve her bucket'ın nesne sayısı aynı.

Ardından geçici konteynerleri ve ağı kaldırır ve geri yüklemenin ne kadar sürdüğünü
yazar. Bu, sizin ölçülmüş kurtarma sürenizdir. Tatbikat `pg_restore --exit-on-error`
çalıştırır, çünkü sessizce yarıda kalan bir geri yükleme tam da bir tatbikatın
yakalaması gereken şeydir.

Nesne kopyası, platformun kendi API imajı içinde `scripts/s3_mirror.py` (boto3) ile
yapılır. Bu yüzden ek bir imaj gerekmez ve S3 uyumlu her depoyla çalışır. Kimlik
bilgileri komut satırında değil, ortam değişkenlerinde taşınır. Önce API imajını derleyin
(`./run.sh` bunu yapar).

## Felaketten sonra geri yükleme

```bash
# 1. On macOS, stop the host workers (make worker-host).
# 2. Make sure .env has the key that took the backup.
scripts/restore.sh --yes backups/20260923T215435Z
```

Betik dökümü ve anahtar parmak izini denetler, yazan servisleri (API, worker'lar, web,
MLflow) durdurur, veritabanını silip yeniden oluşturur ve dökümü geri yükler. Ardından
bucket'ları yedekle aynı hale getirir (`--remove` yedekten sonra yazılan nesneleri de
siler), satır ve nesne sayılarını manifest ile karşılaştırır ve servisleri yeniden
başlatır.

Sonrasında:

- servislerin sağlıklı olduğunu denetleyin (`./run.sh --status`);
- şemanın beklenen revizyonda olduğunu denetleyin
  (`./scripts/compose.sh exec api alembic current`; daha yeni bir kod sürümü açılışta
  migration'ları uygular);
- **Altyapı** sayfasında `orphaned` işlere bakın.

## Sürüm uyumluluğu

Her yedek kendi şema revizyonunu kaydeder. **Daha yeni** bir koda geri yüklemek çalışır:
API açılışta yeni migration'ları uygular. **Daha eski** bir koda geri yükleme
desteklenmez.
