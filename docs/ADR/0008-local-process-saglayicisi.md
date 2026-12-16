# ADR-0008: Apple Silicon için `local-process` sağlayıcısı

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Sözleşmenin değişmez kurallarından biri: *"Eğitimi FastAPI process'inde çalıştırma.
Eğitim yalnızca ayrı worker container'ında koşar."* Bu kural NVIDIA hedef makinesinde
(NVIDIA GPU + Linux) sorunsuz uygulanır: NVIDIA Container Toolkit GPU'yu konteynere geçirir.

Apple Silicon'da bu mümkün değildir. Docker Desktop macOS'ta ayrı bir Linux VM çalıştırır
ve Metal (MPS) cihazı bu VM'e geçirilemez. Konteyner içinde PyTorch sessizce CPU'ya düşer:
eğitim "çalışır" ama 10-50 kat yavaştır ve kullanıcı nedenini göremez.

İki seçenek vardı: (a) Mac'te eğitimi hiç desteklememek, (b) konteyner kuralını yalnızca
bu platform için gevşetmek.

## Karar

`local-process` adında üçüncü bir `ComputeProvider` eklendi. Eğitimi host üzerinde ayrı
bir **alt process** olarak çalıştırır. Konteyner kuralı **yalnızca MPS/CPU için**
gevşetilir; NVIDIA'da `local-docker` zorunlu kalır.

Konteyner izolasyonu bırakıldığı için allowlist kontrolü tek savunma hattıdır ve
konteyner runner'ıyla **aynı sınırları** uygular:

- Çalıştırılacak betik yalnızca repoda versiyonlanmış şablon registry'sinden gelir.
  Kullanıcıdan gelen hiçbir dize komut olarak yürütülmez.
- `entrypoint` `python -u /app/<betik>.py` biçiminde olmak zorundadır; `bash`, `sh`,
  `node` gibi her şey reddedilir.
- Şablon anahtarı `_TEMPLATE_DIRECTORIES` allowlist'ine karşı doğrulanır; çözülen yol
  `training/` ağacının dışına çıkamaz.
- Process kabuk **olmadan** (`create_subprocess_exec`), açıkça listelenmiş sınırlı bir
  ortam değişkeni kümesiyle, kendi process grubunda başlatılır. Host ortamı olduğu gibi
  aktarılmaz.
- İptal SIGTERM → SIGKILL sırasıyla process grubuna uygulanır.

Sağlayıcı **konteyner içinde çalıştırılırsa açıkça hata verir**: worker'ın da host
üzerinde olması gerekir (`make worker-host`). Sessizce CPU'ya düşmek yerine durmak
tercih edildi.

## Sonuçlar

- Apple Silicon'da gerçek MPS eğitimi mümkün. `bitsandbytes` CUDA'ya bağlı olduğu için
  4-bit/8-bit QLoRA yoktur; kapasite hesaplayıcı bunu `bitsandbytes_unavailable` engeliyle
  açıkça söyler ve `none-bf16` önerir.
- `sample_gpu()` ölçüm yoksa **`None` döner**; sahte VRAM değeri üretmez.
- Güvenlik yüzeyi genişledi: konteyner izolasyonu yok. Karşılığında allowlist testleri
  (`tests/test_local_process.py`) path traversal, kabuk enjeksiyonu ve registry dışı
  şablon denemelerini kapsar.
- Linux + NVIDIA makineler etkilenmez; orada `local-docker` varsayılan ve zorunludur.

## Güncelleme (2026-09-19): gerçek koşudan çıkan üç düzeltme

Sağlayıcı ilk kez platform üzerinden gerçek bir eğitimde kullanıldığında üç
şey ortaya çıktı.

**1. Birleşik bellekte "VRAM" ölçümü yanlıştı.** Host ajanı Apple Silicon'da
`memory_used_mb` olarak *tüm sistemin* kullandığı RAM'i bildiriyor. Bu değer
koşunun tepe VRAM'i diye kaydedilince, 2,6 GB tahmin edilen bir koşu
**35.865 MB** kullanmış görünüyordu. Sağlayıcı artık birleşik bellekli
host'larda eğitim process ağacının ayak izini ölçüyor: aynı koşu **3.057 MB**
raporluyor. Ölçülecek process yoksa sistem geneline geri düşmez, `None` döner.

**2. Ölçülemeyen GPU kullanımı sıfır olarak yazılıyordu.** macOS ayrıcalık
olmadan GPU meşguliyetini raporlamaz. `GpuSample.utilization_percent` artık
`float | None`; `gpu_telemetry.utilization_percent` kolonu migration 0005 ile
nullable yapıldı. Arayüz ve model kartı bu durumda `—` / "not recorded"
gösteriyor. Gerçek eğitim sırasında grafikte düz bir %0 çizgisi görmek,
Bölüm 0.2'nin yasakladığı uydurma metriktir.

**3. Export'lar bu sağlayıcıyla hiç çalışamıyordu.** `_TEMPLATE_DIRECTORIES`
yalnızca eğitim şablonlarını içeriyordu. Host üzerinde dürüstçe koşabilecek
üç hedef eklendi: `adapter-only`, `merged-safetensors`, `huggingface-hub`.
`gguf`/`ollama-modelfile` (llama.cpp yalnızca imajda) ve `vllm-ready`
(CUDA ister) **kasıtlen dışarıda** — çalıştırılmadan önce açık bir hatayla
reddedilirler, yarım çalışıp kafa karıştırmazlar.

Buna bağlı olarak `training/export/export.py` iki konteyner varsayımından
kurtarıldı: çalışma alanı artık `WORKSPACE` ortam değişkeninden okunuyor
(`/workspace` yalnızca varsayılan), ve `export` paketinin kökü `sys.path`'in
başına alınıyor — host'ta betiğin kendi dizini `sys.path[0]` olduğu için
`export.py` dosyası `export` paketini gölgeliyor ve
`'export' is not a package` hatası veriyordu.
