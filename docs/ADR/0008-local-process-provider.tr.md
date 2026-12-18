# ADR-0008: Apple Silicon için `local-process` sağlayıcısı

[English](0008-local-process-provider.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09 · **Ek:** 2026-09-19

## Bağlam

Projenin [temel kurallarından](../../CONTRIBUTING.md#ground-rules) biri, eğitimin asla
API sürecinde koşmamasıdır: eğitim ayrı bir worker konteynerinde koşar. NVIDIA GPU'lu
Linux'ta bu kural sorunsuz işler, çünkü NVIDIA Container Toolkit GPU'yu konteynere
geçirir.

Apple Silicon'da bu mümkün değil. macOS'taki Docker Desktop konteynerleri bir Linux sanal
makinesinde çalıştırır ve Metal (MPS) cihazı bu sanal makineye geçirilemez. Konteynerin
içinde PyTorch sessizce CPU'ya düşer: eğitim "çalışır" ama 10 ila 50 kat yavaştır ve
kullanıcı nedenini göremez.

İki seçenek vardı: Mac'te eğitimi hiç desteklememek ya da konteyner kuralını yalnızca bu
platform için gevşetmek.

## Karar

Üçüncü bir `ComputeProvider` olan `local-process`, eğitimi host üzerinde ayrı bir alt
süreç olarak koşturur. Konteyner kuralı yalnızca MPS ve CPU için gevşetilir; NVIDIA'da
`local-docker` zorunlu kalır.

Konteyner yalıtımı olmadığından tek savunma hattı izin listesi denetimidir; bu yüzden
konteyner çalıştırıcısıyla aynı sınırları uygular:

- Çalıştırılacak betik yalnızca depoda sürümlenen şablon kayıt defterinden gelir.
  Kullanıcıdan gelen hiçbir metin komut olarak çalıştırılmaz.
- `entrypoint` `python -u /app/<betik>.py` biçiminde olmalıdır. `bash`, `sh` ya da `node`
  gibi başka her şey reddedilir.
- Şablon anahtarı `_TEMPLATE_DIRECTORIES` izin listesine göre denetlenir ve çözülen yol
  `training/` ağacının dışına çıkamaz.
- Süreç kabuk olmadan (`create_subprocess_exec`), açıkça listelenmiş ve sınırlı bir ortam
  değişkeni kümesiyle, kendi süreç grubunda başlatılır. Host ortamı olduğu gibi
  aktarılmaz.
- İptal, süreç grubuna önce SIGTERM, ardından SIGKILL gönderir.

Sağlayıcı bir konteynerin içinde çalıştırılırsa açık bir hatayla durur: worker'ın da
host'ta olması gerekir (`make worker-host`). Sessizce CPU'ya düşmek yerine durmak tercih
edildi.

## Sonuçlar

- Apple Silicon'da gerçek MPS eğitimi mümkün. `bitsandbytes` CUDA'ya bağlı olduğundan
  4-bit ya da 8-bit QLoRA yoktur; kapasite hesaplayıcısı bunu
  `bitsandbytes_unavailable` engeliyle açıkça söyler ve `none-bf16` önerir.
- `sample_gpu()` ölçüm yoksa `None` döner, sahte bir VRAM değeri üretmez.
- Konteyner yalıtımı olmadığından güvenlik yüzeyi büyüdü. Buna karşılık izin listesi
  testleri (`tests/test_local_process.py`) yol aşma (path traversal), kabuk enjeksiyonu
  ve kayıt defteri dışındaki şablonları kullanma girişimlerini kapsar.
- NVIDIA GPU'lu Linux makineler etkilenmez: orada `local-docker` varsayılandır ve
  zorunludur.

## Ek (2026-09-19): host üzerinde ölçümler ve dışa aktarımlar

Bu sağlayıcıyla yapılan ilk gerçek eğitim koşusu üç sorun ortaya çıkardı. Düzeltmeleri
kararın bir parçasıdır.

### Birleşik bellekte VRAM süreç bazında ölçülür

Apple Silicon'da host ajanı, `memory_used_mb` olarak bütün sistemin kullandığı RAM'i
bildirir. Bu değer koşunun en yüksek VRAM kullanımı olarak kaydedilince, 2,6 GB
tahmin edilen bir koşu 35.865 MB kullanıyor gibi göründü. Birleşik bellekli host'larda
sağlayıcı artık eğitim süreç ağacının belleğini ölçer; aynı koşu 3.057 MB bildirir.
Ölçülecek süreç yoksa sistem geneli değere geri dönmez, `None` döner.

### Ölçülemeyen GPU kullanımı sıfır değil, bilinmiyor olarak kaydedilir

macOS, yetki olmadan GPU'nun ne kadar meşgul olduğunu bildirmez.
`GpuSample.utilization_percent` artık `float | None`, 0005 numaralı migration da
`gpu_telemetry.utilization_percent` sütununu boş bırakılabilir yaptı. Bu durumda arayüz
ve model kartı `—` ya da "kaydedilmedi" gösterir. Gerçek bir eğitim sırasında grafikte
düz bir %0 çizgisi uydurma bir metrik olurdu.

### Host üzerinde koşabilen dışa aktarımlara izin verilir

`_TEMPLATE_DIRECTORIES` başta yalnızca eğitim şablonlarını içeriyordu, bu yüzden bu
sağlayıcıyla hiçbir dışa aktarım koşamıyordu. Üç hedef eklendi: `adapter-only`,
`merged-safetensors` ve `huggingface-hub`. `vllm-ready` CUDA ister; yarım koşup kafa
karıştırmak yerine başlamadan açık bir hatayla reddedilir. `gguf` ve `ollama-modelfile`
başta dışarıda bırakılmıştı, çünkü llama.cpp yalnızca imajda vardı. Artık `.env`
llama.cpp'nin yerini bildirdiğinde (`LLAMA_CPP_DIR`, `LLAMA_QUANTIZE`) host üzerinde
koşarlar; bu ayarlar yoksa dışa aktarım oluşturulurken reddedilir.

Aynı nedenle `training/export/export.py` artık konteynerde koştuğunu varsaymıyor. Çalışma
alanı `WORKSPACE` ortam değişkeninden okunur (`/workspace` yalnızca varsayılandır) ve
`export` paketinin kökü `sys.path`'in başına eklenir. Host'ta betiğin kendi dizini
`sys.path[0]` olduğundan `export.py` dosyası `export` paketini gölgeliyor ve içe aktarma
`'export' is not a package` hatasıyla başarısız oluyordu.
