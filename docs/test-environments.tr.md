# Test ortamları

[English](test-environments.md)

Akort üç makinede geliştirildi ve test edildi. Bu belgelerdeki ölçümler (eğitim süreleri,
bellek kullanımı, saniyedeki token sayısı, kıyaslama tabloları) bunlardan birinde alındı ve
metin hangisinde alındığını söyler. Sonuçlar platformun o donanımda ne yaptığını gösterir,
sizin makinenizde ne yapacağını değil: bellek bant genişliği iki kat olan bir kart yanıtı
kabaca iki kat hızlı üretir, daha küçük bir kartta ise 4-bit yükleme ya da daha kısa bir dizi
uzunluğu gerekebilir.

| Makine | Donanım | Kurulum profili | Ne için kullanıldı |
|---|---|---|---|
| Linux iş istasyonu | x86_64, 16 CPU çekirdeği, 15 GB RAM, NVIDIA GeForce RTX 4060 (8 GB, Ada, compute capability 8.9) | `nvidia` | Küçük bir tüketici kartında konteyner eğitimi, kütüphane kıyaslamaları, GGUF dışa aktarımı ve kalite ölçümü, vLLM ve llama.cpp ile çıkarım oturumları |
| NVIDIA DGX Spark | arm64, GB10 Grace Blackwell, CPU ile GPU'nun paylaştığı 128 GB birleşik bellek | `spark` | Büyük modeller, birleşik bellek sınırları, NGC tabanlı imajlar, aynı anda birden fazla iş, platformu ofis ağına sunmak |
| MacBook Pro | Apple M5 Pro, 48 GB birleşik bellek, macOS | `mac` | PyTorch MPS ile host üzerinde eğitim, Apple Silicon kurulum yolu, demo profili ve belgelerdeki ekran görüntüleri |

## Kendi donanımınız için sayılar

- **Donanım** sayfası, herhangi bir modelin eğitim ve çıkarım belleğini 24 hazır donanım
  profilinde ya da sizin tanımladığınız bir profilde tahmin eder.
- Host ajanı (`make agent`), Akort'un çalıştığı makinenin CPU, RAM, disk ve GPU'larını
  ölçer; bellek ön kontrolü ve kapasite hesaplayıcısı böylece gerçek değerleri kullanır.
- Her eğitim, gerçekte kullandığı en yüksek GPU belleğini kaydeder; çıkarım ölçümü de
  saniyedeki token sayısını sizin makinenizde ölçer.

Bir performans sorunu bildirirken yukarıdaki tablodaki bilgileri ekleyin: CPU mimarisi,
RAM, GPU ve belleği, kurulum profili.
