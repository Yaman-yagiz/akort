# Donanım, bellek ve kapasite

Bu bölüm, bir modelin bu makinede eğitilip eğitilemeyeceğini neyin belirlediğini anlatır: GPU belleğinin nereye gittiği, platformun bellek tahminini nasıl hesapladığı, quantization'ın neyi değiştirdiği ve Mac ile DGX Spark'ın neden farklı davrandığı. Sonunda **Donanım ve Kapasite** ile **Altyapı** sayfalarını okuyabilir, OOM, yavaşlık ve disk sorunlarını kendiniz çözebilirsiniz. Genel ML bilgisi ile platformun kendi davranışı her yerde ayrı yazılmıştır.

## Neden bellek her şeyi belirler

Eğitimde darboğaz çoğunlukla hız değil, **hızlandırıcı belleğidir**. Model ağırlıkları, gradyanlar, optimizer durumu ve aktivasyonlar aynı anda bellekte durmak zorundadır; biri sığmazsa iş "yavaş" değil, **OOM** (out of memory) hatasıyla düşer. Bu yüzden platform her eğitimden önce bellek ihtiyacını tahmin eder ve kapasiteyi aşan yapılandırmayı kuyruğa almaz ([Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir)).

İki tür makine vardır:

- **Ayrık GPU** (RTX, A100, H100): GPU'nun kendi belleği (VRAM) vardır; sistem RAM'i ayrıdır.
- **Birleşik bellek** (Apple Silicon, NVIDIA DGX Spark): CPU ve GPU aynı bellek havuzunu paylaşır. "VRAM" diye ayrı bir sayaç yoktur; işletim sistemi ve diğer süreçler de aynı havuzdan yer.

## Donanım ve Kapasite sayfası

[Donanım ve Kapasite](/app/hardware) sayfası _"Bu makinede hangi model eğitilebilir, hangisi çalıştırılabilir?"_ sorusunu yanıtlar. Tahminler bir kıyaslama tablosundan değil, sabit bir formülden gelir; ölçülmüş değer varsa o kullanılır ve hangisinin kullanıldığı yazılır.

### Sol sütun: donanım ve model

**Donanım profili** açılır listesinde hazır profiller vardır:

| Aile                   | Profiller                                                                                                                                |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| NVIDIA ayrık GPU       | RTX 4060 8 GB, RTX 3060 12 GB, RTX 4070 12 GB, RTX 4080 16 GB, RTX 4090 24 GB, RTX 5090 32 GB, A100 40 GB, H100 80 GB                    |
| NVIDIA birleşik bellek | DGX Spark GB10 (128 GB birleşik)                                                                                                         |
| Apple Silicon          | M1 8/16 GB, M2 16 GB, M2 Pro 32 GB, M3 Pro 36 GB, M3 Max 48 GB, M4 Pro 48 GB, M4 Max 64/128 GB, M5 24 GB, M5 Pro 48 GB, M5 Max 64/128 GB |
| Yalnızca CPU           | 16 GB, 32 GB RAM                                                                                                                         |
| Varsayım               | **Ölçülemedi - varsayım** (8 GB'lık bir CUDA kartı varsayar; bir ürün değildir)                                                          |

Sayfa açılırken makinenin **ölçülen** donanımına geçer; ölçüm yoksa varsayım profili seçili kalır ve öyle etiketlenir. **Kendi makinem** ile **İşlem arka ucu** (NVIDIA CUDA, Apple Silicon (Metal), AMD ROCm, Yalnızca CPU), **Hızlandırıcı belleği** (MB), **Sistem RAM** (MB), **CPU çekirdeği** ve **Birleşik bellek** alanlarını elle girersiniz; ölçülen makine seçiliyken **Ölçülen değerleri düzenle** bu alanları ölçülen değerlerle doldurup **Kendi makinem**'e geçer (ör. belleğin bir kısmını başka işlere ayırıp hesabı yeniden görmek için). Profilin altında arka ucun yetenekleri (bitsandbytes, sayfalanmış optimizer, flash-attn, llama.cpp, vLLM, MLX) ve notları listelenir.

**Model** panelinde katalogdan bir taban model seçer (katalogda olmayan bir model için listenin sonundaki **Elle gir** ile parametre sayısını milyar olarak, gizli boyutu, katman, dikkat ve anahtar/değer kafası sayısını, sözlük boyutunu ve bağlam uzunluğunu girersiniz), `max_seq_length`, `batch_size`, `lora_r`, **Bağlam (token)** ve iki quantization seçicisini (**Eğitim için**, **Dışa aktarım ve çıkarım için**) ayarlarsınız. `catalog:manage` yetkisi olanlar (yönetici ve platform operatörü) aynı panelde **Kataloga ekle** ([aşağıda](#hugging-face-ten-model-ekleme)) ve **Yerel model** ([yerel model ekleme](#yerel-model-ekleme)) düğmelerini görür.

> **Teknik ayrıntı:** Etkin profil şu sırayla çözülür: istekte açıkça seçilen profil → ölçülen donanım → kurulumun profili (`DEFAULT_HARDWARE_PROFILE`; ölçüm yokken) → varsayım profili. Kaynak yanıtta taşınır; "ölçüldü" ile "varsayıldı" ayrımı gizlenmez. Ölçülen kart katalogdaki bir kartla eşleşirse (ör. RTX 4060, GB10) bant genişliği ve TDP o kartın **üretici değerinden** gelir ve profil notunda bu açıkça yazar; bellek, çekirdek ve RAM makinede ölçülendir. Katalogdaki ayrık kart profilleri makinenin RAM'ini ve çekirdek sayısını bilmez; bu alanlar "—" görünür.

### Sekme: Hesapla

İki kart yan yanadır:

- **Eğitim:** **Eğitilebilir** / **Eğitilemez** / **Bu cihazda desteklenmiyor**, **Tahmini bellek**, **Doluluk**, **Kullanılabilir bellek**, **Yöntem** (**analitik tahmin** ya da **ölçümle kalibre edilmiş**) ve **Dağılım** (Ağırlıklar, Gradyanlar, Optimizer durumu, Aktivasyonlar, Ek yük).
- **Çıkarım:** **Çalıştırılabilir** / **Çalıştırılamaz**, **Toplam**, **Ağırlıklar**, **KV cache**, **Sığan en büyük bağlam** ve **Tahmini hız** (token/sn).

Altında **Önerilen konfigürasyon** paneli bu donanımda gerçekten sığan en iyi ayarı (quantization, `max_seq_length`, batch × birikim, `lora_r` / `lora_alpha`, optimizer, tahmini bellek) gösterir; sığıyor ama boş yer bırakmıyorsa _"Sığıyor, ama boş yer bırakmıyor"_ uyarısı çıkar. **Bu donanımda quantization** tablosu katalogdaki her eğitim quantization'ı için bit, bayt/parametre, tahmini bellek ve durumu (bölge rozeti ya da **Bu donanımda desteklenmiyor**) listeler. Model metin üreten bir katalog modeliyse panelin altındaki **Yeni eğitimde kullan** düğmesi [Yeni eğitim](/app/runs/new) formunu SFT şablonu, bu model ve önerilen değerlerle (quantization, `max_seq_length`, batch, birikim, `lora_r`, `lora_alpha`, checkpoint, optimizer, bf16) açar; veri setini ve adı siz seçersiniz.

### Sekme: Model uyumluluğu

Katalogdaki tüm modeller seçili donanıma karşı tek tabloda: **Parametre**, **Eğitilebilir**, **En iyi eğitim quantization'ı**, **Çalıştırılabilir**, **En büyük bağlam**, **Hız**. Üstte _"N modelin X tanesi eğitilebilir, Y tanesi çalıştırılabilir."_ özeti vardır. "Eğitilebilir", o model için [önerilen konfigürasyon aramasının](#onerilen-konfigurasyon-aramasi) bir sonuç bulması demektir.

### Sekme: Quantization

İki ayrı katalog gösterilir: **Eğitim için** (modelin eğitimde belleğe nasıl yüklendiği) ve **Dışa aktarım ve çıkarım için** (eğitimden sonra üretilen biçim). Eğitim kataloğu seçili profilin arka ucuna göre süzülür (Apple profilinde yalnızca quantization'sız seçenekler kalır) ve her satırda aile, bayt/parametre, kalite kaybı ve **Önceden quantize edilmiş taban model gerekir** sütunu vardır; dışa aktarım kataloğunda ayrıca **Hedefler** sütunu bulunur. GGUF ile eğitim yapılamaz; ayrıntı [Quantization](#quantization) başlığında.

### Sekme: Ölçülen donanım

Sayfa başlığındaki rozet ölçümün kaynağını her sekmede gösterir: **Host ajanı**, **Host bağlama**, **Konteyner içinden** ya da **Ölçüm yok**. İlk ikisi güvenilir sayılır. Bu sekmenin başlığında **Güvenilir ölçüm** ya da **Güvenilir olmayan ölçüm** rozeti, altında kaynak, makine adı, CPU, çekirdek, sistem RAM'i, kullanılan swap, bellek bant genişliği, ajan sürümü, hızlandırıcılar ve diskler yer alır.

> **Dikkat:** Değerler konteyner içinden okunduysa sayfa uyarır: macOS ve Windows'ta bu sizin makineniz değil, Docker VM'idir. Gerçek değerler için host ajanını başlatın: `make agent` (sürekli) ya da `make agent-once` (bir kez ölç ve yazdır). İkisi de bellek bant genişliğini ölçer; hız tahmini için bu değer gerekir. Linux sunucuda (Arch, DGX Spark) Docker sanal makine kullanmaz; konteynerin okuduğu çekirdek, RAM ve disk çoğunlukla makinenin kendisidir (Spark'ta 20 çekirdek ve 121,6 GiB bellek doğru okundu). Doğrulanmış ölçüm için `.env`'e `AKORT_HOST_METRICS=1` ekleyip platformu yeniden başlatın: API ve worker'lara host'un `/proc`'u ve kök dizini salt okunur bağlanır ve kaynak **Host bağlama** olur. Bu, konteynerlere host dosya sistemini okuma izni verir; istemiyorsanız host ajanını kullanın.
>
> Ajan yokken hızlandırıcı GPU worker'ının ölçümünden gelir: worker konteyneri kartı NVML ile okur (fiziksel kartın kendisi). Kart adı, bellek ve hesaplama yeteneği bu ölçümdür; bant genişliği ölçülmez, hız tahmini gösterilmez. Mock sağlayıcının düğümü ölçüm sayılmaz.

### Sekme: Yap / satın al

Donanımın kendini amorti edip etmediğini hesaplar; ayrıntı [Kapasite planlama ve yap/satın al](#kapasite-planlama-ve-yap-satin-al) başlığında.

## Altyapı sayfası

[Altyapı](/app/infrastructure) sayfası GPU, kuyruk, disk ve worker durumunu gösterir. Genel durum iş varken 10, boştayken 30 saniyede bir; VRAM grafiği 15 saniyede bir yenilenir.

- **Başlık:** **Compute sağlayıcı** (`local-docker`, `local-process` ya da `mock`) ve **GPU eşzamanlılığı** (GPU kuyruğunun yuva sayısı, `GPU_WORKER_MAX_JOBS`: Arch ve Mac'te 1, DGX Spark'ta 6). Birden fazla yuvada kaç işin gerçekten yan yana koştuğunu bellek defteri belirler ([Worker'lar ve aynı anda koşan işler](#worker-lar-ve-ayni-anda-kosan-isler)).
- **Dört gösterge:** **VRAM** (kullanılan / toplam çubuğu, %90 üstü kırmızı), **Kullanım** (yüzde ve güç), **Sıcaklık** (frekans düşürme varsa _"Frekans düşürme aktif"_), **Disk** (yüzde ve boş alan).
- **VRAM kullanımı (zaman serisi):** son 60 dakika.
- **Disk paneli:** doluluk çubuğu, **Toplam**, **Kullanılan**, **Checkpoint alanı**, **Artifact alanı** ve **Eşik** (boş alan üstteki **Disk** göstergesinde yazar). Eşik aşılınca _"Disk eşiği aşıldı; yeni job kuyruğa alınmıyor."_ yazar.
- **İşlem düğümleri:** her düğüm için GPU modeli, VRAM, CPU çekirdeği, sürücü, son heartbeat ve durum (**Çevrimiçi**, **Meşgul**, **Çevrimdışı**; kalp atışı eskiyse **Heartbeat bayat**).
- **GPU kartları** (yalnızca birden fazla kartlı makinede): her kartın belleği, kullanımı, sıcaklığı, gücü ve hesaplama yeteneği ayrı satırda. Göstergeler son örneğin kartını adıyla yazar (_VRAM · GPU 1_); VRAM grafiğinin üstünden kart seçilir. Ayrıntı: [Birden fazla GPU kartı](#birden-fazla-gpu-karti).
- **Kuyruk:** koşan iş ve sırada bekleyen eğitimler; başka projelerin iş adları gizlenir.
- **Bağlantısı kopan job'lar:** worker'ı düşen işler; **Devam ettir** son checkpoint'ten sürdürür, **İşi kapat** işi iptal edip listeden düşürür (iş hâlâ bir yerde koşuyorsa koşucusu iptali görüp konteyneri durdurur).

### Telemetri ve ölçüm kaynakları

Platform ölçemediği bir değeri uydurmaz; ölçülemeyen alan `—` görünür, sıfır değil. Bellek değerinin nereden geldiği makineye göre değişir ve bu, tepe VRAM'i yorumlarken önemlidir:

| Makine                            | Bellek ölçümü                                                                                                       | Kullanım % | Güç                                                                                   |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------------------- |
| NVIDIA ayrık GPU (`local-docker`) | NVML: GPU'nun kendi kullanılan/toplam belleği                                                                       | NVML       | NVML, sürücü bildiriyorsa (Arch'taki RTX 4060'ın sürücüsü güç bildirmez; `—` görünür) |
| DGX Spark (GB10)                  | NVML belleği desteklemez; **sistem havuzu**ndan okunur: toplam = `MemTotal`, kullanılan = `MemTotal − MemAvailable` | NVML       | NVML                                                                                  |
| Apple Silicon (`local-process`)   | Eğitim süreç ağacının yerleşik belleği (RSS; MPS tamponları dahil)                                                  | Ölçülmez   | Bildirilmez                                                                           |

> **Dikkat:** Grafikteki "kullanılan VRAM" cihazın toplamıdır; masaüstü ya da açık bir çıkarım oturumu da içindedir. DGX Spark'ta tüm havuzun kullanımıdır: işletim sistemi, Docker ve aynı anda koşan her şey dahildir. Koşunun **tepe VRAM**'i ise işin kendi payıdır: konteyner başlamadan hemen önce ölçülen cihaz kullanımı tepeden düşülür (2026-10-13'ten beri; eskiden RTX 4060'ta masaüstünün ~870 MB'ı koşuya sayılıyor ve tahmin kalibrasyonunu yükseltiyordu). Spark'ta bu fark havuzdaki başka değişimleri de içerebilir. Mac'te yalnızca eğitim süreçleri sayılır.

## Worker'lar ve aynı anda koşan işler

Platformda iki worker vardır. **GPU worker** (`gpu` kuyruğu) eğitimi, değerlendirmeyi ve çıkarım oturumunun başlatılmasını yürütür; aynı anda `GPU_WORKER_MAX_JOBS` kadar iş çalıştırır. Varsayılan 1'dir: ikinci eğitim kuyrukta bekler. DGX Spark'ta 6'dır ve işleri [bellek defteri](#bellek-defteri-ayni-anda-birden-fazla-gpu-isi) kabul eder. **CPU worker** (`cpu` kuyruğu) veri doğrulama ve içe aktarma, GGUF dışa aktarımı, GPU meşgulken başlatılan RAG işleri ve temizlik işlerini yürütür; aynı anda `CPU_WORKER_MAX_JOBS` kadar iş çalıştırır (varsayılan 4, DGX Spark'ta 1). GPU şeridi boşken RAG gömmesi GPU kuyruğuna gider ve GPU'da koşar (`RAG_DEVICE=auto`).

Bir eğitim bir worker, bir süreç ya da konteyner ve bir GPU kullanır. Paralellik eğitimin içindedir: GPU matris işlemlerini binlerce çekirdekte aynı anda yapar. Bir eğitimi birden fazla GPU'ya dağıtmak (DDP) desteklenmez; birden fazla kartlı makinede her iş bir karta yerleşir ([Birden fazla GPU kartı](#birden-fazla-gpu-karti)).

|                     | Apple Silicon (Mac)                                 | NVIDIA ayrık GPU                                                                | DGX Spark                                                                                  |
| ------------------- | --------------------------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Worker nerede koşar | Host'ta süreç olarak (Docker, Metal/MPS'e erişemez) | Konteynerde                                                                     | Konteynerde (arm64)                                                                        |
| Eğitim              | Python alt süreci, MPS, fp32 LoRA                   | Her iş için ayrı GPU konteyneri (CUDA); sığarsa bf16 LoRA, sığmazsa 4-bit QLoRA | NVIDIA ile aynı, birleşik bellekle                                                         |
| Aynı anda           | 1 GPU işi + 4 CPU işi                               | 1 GPU işi + 4 CPU işi (`GPU_WORKER_MAX_JOBS` ile artırılabilir)                 | Konteyner başlatan her iş GPU kuyruğunda; bellek bütçesine sığdıkça en fazla 6 iş yan yana |
| Çıkarım motoru      | transformers, istekler sırayla                      | vLLM                                                                            | vLLM                                                                                       |

### Bellek defteri: aynı anda birden fazla GPU işi

`GPU_WORKER_MAX_JOBS` 1'den büyükse konteyner başlatan her iş (eğitim, değerlendirme, GPU dışa aktarımı, GGUF, RAG) başlamadan önce bellek defterinden yer ister. Defter, koşan işlerin ayırdığı bellekle açık oturumların payını toplar; yeni iş kalan bütçeye sığıyorsa başlar, sığmıyorsa bekler:

```text
bütçe   = toplam bellek − TRAINING_HOST_MEMORY_RESERVE_MB − ADMISSION_PLATFORM_BASE_MB   (birleşik bellek)
          kartın kullanılabilir kısmı                                                (ayrık GPU)
ayırma  = max(2048 MB, tahmin × 1,1)            tahmin bütçeye sığıp yalnızca pay taşıyorsa: bütçenin tamamı
kabul   ⇔ koşan işlerin ayırmaları + açık oturumların payı + ayırma ≤ bütçe
CUDA tavanı = min(TRAINING_CUDA_MEMORY_FRACTION, ayırma × 1,3 / toplam bellek)
```

Spark'ta düğüm toplam belleği 124.542 MB (121,6 GiB) olarak ölçer; bütçe `124.542 − 12.288 − 8.192 = 104.062 MB` (~101,6 GiB) olur. Altyapı sayfasındaki **Bellek defteri** paneli bu sayıyı gösterir. Tahminleri toplamı bu bütçeye sığan işler yan yana koşar; sığmayan, önündekilerden biri bitene kadar bekler.

- **Tahmin ne?** Eğitimde ön-uçuşun bellek tahmini. Değerlendirmede modelin (ya da yerel yargıcın, hangisi büyükse) ağırlıkları artı 2,4 GB. GPU dışa aktarımında ağırlıkların iki katı artı 4 GB. GGUF'ta ağırlıkların üç katı, en fazla `TRAINING_CPU_JOB_MEMORY_LIMIT_MB`. RAG işinde 6 GB. Ayrık GPU'da GPU istemeyen işler (GGUF, CPU'daki RAG) karta dokunmaz ve defterden yer istemez.
- **Tahmini aşan iş** yalnızca kendisi OOM ile düşer: CUDA tavanı kendi ayırmasının biraz üstündedir, yanındaki işin belleğini yemez. Otomatik düşürme sonra daha küçük bir yapılandırma dener.
- **Bekleyen iş** `preparing` durumunda, **Bellek bekliyor** aşamasındadır; nedeni (gereken, bütçe, dolu kısım) iş olaylarına ve [Altyapı](/app/infrastructure) sayfasındaki **Bellek defteri** paneline yazılır. İptal edilirse yerini hemen bırakır.
- **Sıra:** 10 dakikadan uzun bekleyen işin önüne yeni iş geçemez. Yoksa küçük işler büyük bir eğitimi sürekli geride bırakırdı.
- **Hiç sığmayan iş** beklemez: ön-uçuş `memory_budget_too_small` hatasıyla söyler, kuyruktaki iş de nedeniyle `failed` olur.
- **Yeni oturum** da aynı bütçeye sığmalıdır; sığmazsa `memory_budget_full` koduyla, koşan işlerin ve oturumların tuttuğu belleği söyleyerek reddedilir.
- **Tepe ölçümü:** Çok yuvada cihazın kullanımındaki artış öteki işleri de içerir. Bu yüzden koşunun tepesi eğitim sürecinin kendi bildirdiği değerdir: torch ayırıcısının tepesi, birleşik bellekte buna sürecin RSS tepesi eklenir. Tek yuvada eski ölçüm (cihaz artışı) geçerlidir.
- **Çöken yürütücü** ayırmasını bırakamazsa süpürücü dakikada bir işi biten (ya da kaydı kalmayan) ayırmaları bırakır; hiçbir ayırma iş zaman aşımından uzun yaşamaz.

**Ölçülen (Spark, 2026-10-14; LoRA, 4.096 token, batch 1):**

| Aynı anda                                        | İş başına token/s                                           | Toplam, tek işe göre               | En düşük boş bellek |
| ------------------------------------------------ | ----------------------------------------------------------- | ---------------------------------- | ------------------- |
| 6 × Qwen2.5-1,5B                                 | 251                                                         | %93                                | 76 GB               |
| 4 × Qwen2.5-7B                                   | 140                                                         | %90                                | 35 GB               |
| 14B + 7B + 1,5B                                  | 117 / 220 / 542                                             | her biri tek başına hızının ~%35'i | 54 GB               |
| 2 × 32B 4-bit (üçüncüsü bekledi)                 | 57                                                          | %90                                | 46 GB               |
| 7B eğitim + 3 oturum yükte                       | eğitim 532 (%86); oturumlar tek başına hızlarının ~%25-30'u |                                    | 61 GB               |
| 3 × 1,5B, Unsloth                                | 1.087 (tek başına 3.561)                                    | %92                                | 91 GB               |
| Eğitim + değerlendirme + GGUF + vllm-ready + RAG | hepsi 5 sn içinde başladı, hiçbiri beklemedi                |                                    | 89 GB               |

Yan yana işler GPU zamanını paylaşır: toplam eğitim verimi artmaz, her iş daha uzun sürer. Kazanç beklememektir: kısa işler ve oturumlar uzun bir eğitimin arkasında kuyrukta kalmaz. 32B bf16 eğitimi bütçenin çoğunu ayırır; yanına yalnızca küçük işler sığar, gerisi o bitince başlar. Bu ölçümde 8-bit LoRA, bf16'dan **fazla** bellek tuttu (7B: 27 GB, bf16 23 GB) ve ikisinden de yavaştı; ilk koşudaki tahmin düşüktü, kalibrasyon sonrakini düzeltti.

> **Teknik ayrıntı:** Defter `memory_reservations` tablosudur (`services/admission.py`). Kararlar PostgreSQL danışma kilidi (`pg_advisory_xact_lock`) altında sırayla verilir; iki iş aynı boş yeri ikiye satamaz. Oturum açma da aynı kilidi alır. Yuva sayısı defterin üstünde tutulur, çünkü bellek bekleyen işler ve oturum başlatmaları da yuva tutar.

### Birden fazla GPU kartı

Makinede birden fazla NVIDIA kartı varsa platform her kartı ayrı görür. GPU worker'ın nabzı (15 saniyede bir) kartların listesini, belleğini ve o anki kullanımını kaydeder; [Altyapı](/app/infrastructure) sayfasındaki **GPU kartları** paneli her kartı ayrı satırda gösterir.

- **Kart seçimi:** Yeni eğitim formunda ve oturum açma penceresinde **GPU kartı** alanı çıkar. **Otomatik**, işi en çok boş belleği olan karta yerleştirir. Belirli bir kart seçilirse iş yalnızca o kartta koşar; kart doluysa sırasını bekler, öteki karta geçmez. Değerlendirme, dışa aktarım ve RAG işleri otomatik yerleşir.
- **Konteyner yalnızca kendi kartını görür.** Kart, iş konteynerine kalıcı kimliğiyle (NVML UUID) verilir; içeride kart her zaman `cuda:0`'dır. Bir iş öteki kartın belleğine dokunamaz.
- **Bütçe kart başınadır.** Bellek defteri her kartın bütçesini ayrı tutar. Ön-uçuş kapasiteyi seçilen kartın belleğiyle karşılaştırır; Otomatik işte açık oturumlar düşüldükten sonra en çok yeri kalan kartın belleğiyle. Oturumun bellek payı oturumun kartının belleğine göredir. Defter kapalıyken (tek yuva) aynı anda tek iş koşar; Otomatik iş, açık oturumların en az yer tuttuğu karta gider.
- **Telemetri** işin kendi kartından okunur. Koşu ve oturum sayfasındaki **GPU kartı** satırı işin hangi kartta koştuğunu ve kartın nasıl seçildiğini (Otomatik ya da seçilen kart) yazar.
- **Tek kartlı makinede** (RTX 4060'lı masaüstü, DGX Spark) seçici görünmez; iş o kartta koşar.

Desteklenmeyenler:

- **Tek işi iki karta bölmek.** Eğitimde DDP ya da FSDP, oturumda vLLM'in tensör paralelliği yoktur; bir iş tek kartın belleğine sığmalıdır. Bu yollar iki kartlı bir makinede doğrulanmadan sunulmayacak.
- **Farklı makinelerin kartlarını birleştirmek.** Ayrı makinelerdeki GPU'ları tek işte kullanmak, adım başına gradyan ya da aktivasyon taşıyan, düşük gecikmeli ve yüksek bant genişlikli bir ağ ister (en az 10 GbE, tercihen InfiniBand ya da RoCE). Ofisteki makineler Wi-Fi ile ~28 ms gecikme ve ~27 MB/s hızla bağlı; bu bağlantıda iki makine tek makineden yavaş eğitir. Makinelerin işlemci mimarisi de farklıdır (DGX Spark arm64, masaüstü x86). Her makine kendi platformunu ayrı çalıştırır.

> **Teknik ayrıntı:** Envanter `compute_nodes.meta_json["devices"]` alanındadır (`services/gpu_devices.py`). İşin kartı `memory_reservations`, `training_runs`, `inference_sessions` ve `gpu_telemetry` tablolarının `device_index` alanına yazılır; alanı boş olan eski kayıtlar 0. kartta sayılır. Kart listesi `GET /api/v1/infrastructure/devices` ucundan gelir. Eğitim ve oturum isteği kartı `device_index` alanıyla alır; boş bırakılırsa Otomatik. Bu makinede olmayan kart istenirse ön-uçuş `gpu_device_unknown` hatası verir.

### Eğitim sürerken sohbet

- **Oturum eğitimden önce açıldıysa** sohbet sürer. Hazır oturum GPU kuyruğunu tutmaz; motor ayrı süreçte koşar. NVIDIA ve Spark'ta oturum belleğin bir payını ayırır ve sonra başlayan eğitimin bellek tavanı o pay kadar düşer. Yer kalmazsa eğitim kuyruğa alınmaz ve nedeni söylenir.
- **Eğitim zaten koşuyorsa** tek yuvada yeni oturumun başlatma işi GPU kuyruğunda eğitimin bitmesini bekler: eğitim belleği zaten almıştır, ortasında ikinci bir model yüklemek eğitimi OOM ile düşürebilir. Çok yuvada (DGX Spark) bellek defteri eğitimin ayırdığı belleği bilir: oturum kalan bütçeye sığıyorsa hemen yüklenir, sığmıyorsa nedeniyle reddedilir.
- İkisi aynı anda koştuğunda GPU zamanı paylaşılır: eğitim yavaşlar, cevaplar geç gelir. Gerçek ayrım için birden fazla kartlı makinede oturumu ve eğitimi ayrı kartlara verin ([Birden fazla GPU kartı](#birden-fazla-gpu-karti)); A100/H100'de MIG de bir seçenektir.

> **Teknik ayrıntı:** Sık çalışan bakım görevleri (düğüm nabzı, sistem durumu, sahipsiz süreç süpürme, oturum kirası) worker'ın iş yuvasını kullanmaz; worker sürecinin içinde kendi döngüsünde koşar. Eskiden bunlar da kuyruk işiydi ve tek yuvalı GPU worker'da uzun bir eğitim boyunca birikiyordu. 3 sa 51 dk'lik bir eğitimden sonra 1.146 bakım işi birikmiş, ardından açılan oturum bu yığının arkasında 20 dakika "kuyrukta" kalmıştı.

## GPU belleği nereye gider

Bu bölümün ilk kısmı genel ML bilgisidir; platformun bunu nasıl hesapladığı [bir sonraki başlıktadır](#platformun-bellek-tahmini).

Eğitim sırasında bellekte beş şey durur:

```text
toplam ≈ ağırlıklar + gradyanlar + optimizer durumu + aktivasyonlar + ek yük
```

### Ağırlıklar

Modelin parametreleri. Sezgi: her parametre bir sayıdır ve her sayı birkaç bayt yer kaplar.

```text
ağırlık belleği = parametre sayısı × parametre başına bayt
```

| Biçim            | Bayt/parametre (genel) | Platformun kullandığı |
| ---------------- | ---------------------- | --------------------- |
| fp32             | 4                      | 4.0                   |
| bf16 / fp16      | 2                      | 2.0                   |
| 8-bit (LLM.int8) | ~1                     | 1.05                  |
| 4-bit NF4        | ~0.5                   | 0.55                  |

Örnek: Qwen2.5 1.5B'nin katalogdaki parametre sayısı 1.540.000.000'dır. bf16'da `1,54 × 10⁹ × 2 = 3,08 × 10⁹ bayt ≈ 2.937 MiB` (~3 GB); 4-bit NF4'te `1,54 × 10⁹ × 0,55 ≈ 808 MiB`. Mistral 7B (7,25 milyar) bf16'da ~13.828 MiB, NF4'te ~3.803 MiB tutar.

### Gradyanlar

Geri yayılımda her **eğitilen** parametre için bir gradyan tutulur; donmuş parametrelerin gradyanı yoktur. Tam ince ayarda gradyan belleği ağırlık belleği kadardır; LoRA'da yalnızca adaptör parametreleri kadardır.

### Optimizer durumu

Adam/AdamW her eğitilen parametre için iki moment (ortalama `m` ve ikinci moment `v`) tutar. fp32'de bu `2 × 4 = 8 bayt/parametre`dir; 8-bit optimizer'larda yaklaşık `2 × 1 = 2 bayt`. Genel bir kural olarak karma hassasiyetli tam ince ayar ve Adam, parametre başına ~16 bayt ister (2 ağırlık + 2 gradyan + 4 fp32 ana kopya + 8 moment); bu yüzden tam ince ayar küçük kartlarda hızla imkânsızlaşır.

### Aktivasyonlar

İleri geçişte her katmanın ara çıktıları geri yayılım için saklanır. Büyüklükleri modelin değil, **girdinin** boyutuna bağlıdır: kabaca `batch × dizi uzunluğu × gizli boyut × katman`. Batch'i ya da `max_seq_length`'i ikiye katlamak aktivasyonları kabaca ikiye katlar. Dil modellerinde son katmanın logit tensörü (`token × sözlük boyutu`) tek başına büyük olabilir; 150 bin token'lık sözlüklerde baskındır. Eğitimde her logit öğesi yaklaşık 12 bayt tutar: model hassasiyetinde logit ve gradyanı, kayıp hesabı için fp32 kopyası ve log-softmax.

**Gradient checkpointing** aktivasyonların çoğunu saklamaz, geri yayılımda yeniden hesaplar: bellek düşer, buna karşılık ileri geçiş bir kez daha yapılır ve eğitim yavaşlar.

### KV önbelleği (çıkarımda)

Metin üretirken model, daha önce gördüğü her token için her katmanda bir anahtar (K) ve değer (V) vektörü saklar; böylece her yeni token'da geçmişi yeniden hesaplamaz. Eğitimde değil, **çıkarımda** belleği belirler:

```text
KV cache = 2 × katman × KV kafası × (gizli boyut / dikkat kafası) × token × eşzamanlı dizi × 2 bayt
```

Grouped-query attention (GQA) kullanan modellerde KV kafası dikkat kafasından azdır ve önbellek o oranda küçülür. Örnek: Qwen2.5 1.5B'de 28 katman, 2 KV kafası ve 128 boyutlu kafa vardır; token başına `2 × 28 × 2 × 128 × 2 = 28.672 bayt`. 4.096 token'lık bağlam ~112 MiB, 32.768 token ~896 MiB tutar. Eşzamanlı her dizi bunu çarpar.

### Ek yük

CUDA bağlamı, cuBLAS/cuDNN çalışma alanları ve bellek parçalanması formüllerde görünmeyen ama gerçek bir paydır. Bu yüzden tahminin üstüne sabit bir ek yük ve güvenlik payı eklenir.

## LoRA ve QLoRA belleği neden düşürür

**LoRA**, taban modelin ağırlıklarını dondurur ve seçilen doğrusal katmanların yanına küçük iki matris (`A: d_in × r` ve `B: r × d_out`) ekler; yalnızca bunlar eğitilir. Sonuç: gradyan ve optimizer durumu artık milyarlarca parametre için değil, birkaç milyon parametre için tutulur.

```text
modül başına LoRA parametresi = r × (d_in + d_out)
```

**QLoRA** buna bir adım ekler: donmuş taban ağırlıkları 4-bit NF4 olarak yüklenir, adaptörler 16 bitte eğitilir. Ağırlık belleği yaklaşık dörtte birine iner.

Platformun formülüyle Qwen2.5 1.5B, `lora_r=16` ve `attention+mlp` hedefleriyle yaklaşık 13,1 milyon eğitilebilir parametre verir (taban modelin ~%0,85'i). Aynı model için platformun analitik tahmini (batch 1, `max_seq_length` 1024, gradient checkpointing açık):

| Yöntem                                   | Ağırlıklar | Gradyan  | Optimizer | Toplam tahmin |
| ---------------------------------------- | ---------- | -------- | --------- | ------------- |
| Tam ince ayar (fp32 ağırlık, AdamW)      | 5.875 MB   | 5.875 MB | 11.749 MB | ~30.200 MB    |
| LoRA, bf16 taban (`none`, `adamw_torch`) | 2.937 MB   | 25 MB    | 100 MB    | ~6.700 MB     |
| QLoRA (`4bit-nf4`, `paged_adamw_8bit`)   | 808 MB     | 25 MB    | 25 MB     | ~4.200 MB     |

Toplamlara aktivasyonlar (~1.970 MB), LoRA parametreleri (LoRA satırlarında ~25 MB), sabit ek yük (800 MB) ve %15 güvenlik payı dahildir. Tam ince ayar satırı yalnızca karşılaştırma içindir; LLM şablonları LoRA ile eğitir.

> **Not:** LoRA'nın bedeli kalitedir: model yalnızca düşük ranklı bir düzeltme öğrenir. Literatürde talimat ince ayarı için çoğu zaman yeterli bulunur, ama alan bilgisinin derinden değişmesi gereken işlerde tam ince ayarın gerisinde kalabilir. Parametrelerin etkisi için [Eğitim parametreleri](/app/docs/egitim-parametreleri).

## Platformun bellek tahmini

Hem eğitim ön-uçuşu hem **Donanım ve Kapasite** sayfası aynı fonksiyonu (`services/vram.py`, `estimate_vram`) kullanır. Kaba ve analitiktir; bir koşunun ölçümü tahminden yüksekse tahmin onunla yükselir.

### Formül

```text
tokens            = batch × konum (şablonun girdisine göre; aşağıdaki tablo)
h                 = hesaplama baytı: CUDA'da 2 (bf16), CUDA dışında 4 (fp32)
ağırlıklar        = parametre × bayt/param        (4bit-nf4: 0.55 · 8bit: 1.05, CUDA'da Hugging Face yolunda 2 · none: h · tam ince ayar: 4.0)
                  + sözlük × gizli × (6 − bayt/param)   (yalnızca 4/8-bit, Hugging Face: gömme fp32 + bf16 kopya)
eğitilen          = LoRA: katman × Σ_modül r × (d_in + d_out)    tam ince ayar: tüm parametreler
LoRA parametreleri= eğitilen × h bayt                            (tam ince ayarda 0)
gradyanlar        = eğitilen × h bayt                            (tam ince ayarda 4)
optimizer         = eğitilen × bayt
                    paged_adamw_8bit: 2 · adamw_8bit: 2 · adafactor: 4 · adamw_torch: 8
aktivasyonlar     = tokens × gizli × h × çarpan
                    checkpointing açık: katman + k       kapalı: katman × k
                    k = 36 (dil modeli) · 22 (encoder: BERT, ViT, wav2vec2, Whisper)
                  + tokens × gizli × katman × 2 bayt     (yalnızca 4/8-bit, Hugging Face, CUDA: katman sınırları fp32)
                  + batch × logit konumu × sözlük × 12 bayt   (yalnızca metin/konuşma üreten modellerde)
                    SFT ve sürekli ön eğitim, Hugging Face: min(batch × logit konumu, 256) × sözlük × 12 bayt
                  + batch × saniye × 23 MB               (yalnızca ses sınıflandırma)
ek yük            = 800 MB
toplam            = (ağırlıklar + LoRA + gradyanlar + optimizer + aktivasyonlar + ek yük) × 1.15
```

Aktivasyon ve logit katsayıları 2026-10-07'de 8 GB'lık bir NVIDIA kartta ölçülerek belirlendi (Qwen2.5-0.5B, bf16 LoRA, 512 token): checkpointing kapalıyken token başına 3,18 MB, açıkken 1,80 MB. Önceki katsayılar gerçeğin yaklaşık dörtte biriydi. Checkpointing açıkken katman sınırları saklanır ve geri yayılımda tek bir katman yeniden hesaplanır; çarpanın `katman + 36` olması bundandır.

**Konum**, katmanlardan geçen öğe sayısıdır ve şablona göre değişir:

| Şablon                                                                  | Konum                                                   | Logit konumu                                                                               |
| ----------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Dil modeli (SFT, tercih, sürekli ön eğitim)                             | `max_seq_length`                                        | `max_seq_length` (SFT ve sürekli ön eğitimde Hugging Face yolunda tek parça: en fazla 256) |
| Metin encoder'ı (sınıflandırma, varlık tanıma, gömme, yeniden sıralama) | `max_seq_length`                                        | yok                                                                                        |
| Görüntü sınıflandırma                                                   | `(image_size / 16)² + 1` yama (224 pikselde 197)        | yok                                                                                        |
| Ses sınıflandırma                                                       | `max_duration_seconds × 50` ses karesi                  | yok                                                                                        |
| Konuşma tanıma (Whisper)                                                | 1500 (kodlayıcı 30 sn'ye doldurur) + `max_label_length` | `max_label_length`                                                                         |

Encoder katsayısı da aynı kartta ölçüldü (tam ince ayar, fp32 ağırlık + bf16): BERT-base'de 21,8, ViT-base'de 20,8 × gizli boyut. wav2vec2'de ham ses dalgası üzerindeki evrişim katmanları baskındır: tepe bellek batch'teki toplam ses süresiyle doğrusal artar, saniye başına ~25 MB. En kötü durum varsayılır: her örnek azami süre ve etiket uzunluğundadır. Önceden bu şablonlarda `max_seq_length` (alan yok, 512'ye düşüyordu) ve dil modeli katsayısı kullanılıyordu. ViT-base'in varsayılan ayarı (batch 16, gerçekte 2,4 GB) 8 GB kartta reddediliyor, wav2vec2'nin ihtiyacı ise eksik hesaplanıyordu.

4/8-bit'in iki ek terimi DGX Spark'ta ölçüldü (2026-10-14, Qwen2.5 7B-32B, paketli tam uzunluk). `prepare_model_for_kbit_training` norm katmanlarını fp32'ye çevirir; katman çıktısı da fp32'ye yükselir ve checkpointing'in sakladığı sınırlar 2 değil 4 bayt olur. Bu terim yokken 4-bit tahmini uzun dizide tepenin 1,26-1,52 katı altında kalıyordu (32B 4-bit, 32K token: 66 GB'a karşı 97,5 GB); terimle sapma en fazla 1,22. 8-bit'te ağırlıklar yüklenirken bf16 parçalar ayırıcıda birikir ve tepe bf16 ağırlık kadardır: 7B'de 1,05 bayt sayan tahmin 18 GB diyordu, tepe 27 GB oldu. Bu ölçümde 8-bit, bf16'dan fazla bellek tuttu ve ikisinden de yavaştı.

LoRA hesabında dikkat projeksiyonları için `d_in = d_out = gizli boyut`, MLP projeksiyonları için ara boyut `2,7 × gizli boyut` varsayılır (SwiGLU ailesi için tipik). `all-linear` hedefi yedi standart projeksiyon olarak sayılır. Değerler MiB cinsindedir (1024² bayt).

### Örnek: Qwen2.5 1.5B, varsayılan SFT

`4bit-nf4`, `lora_r=16`, `attention+mlp`, batch 1, `max_seq_length` 1024, checkpointing açık, `paged_adamw_8bit`, Hugging Face arka ucu:

| Kalem                                              | MB         |
| -------------------------------------------------- | ---------- |
| Ağırlıklar (807,8 nicemlenmiş + 1.212,9 gömme)     | 2.020,7    |
| LoRA parametreleri                                 | 25,1       |
| Gradyanlar                                         | 25,1       |
| Optimizer durumu                                   | 25,1       |
| Aktivasyonlar (192,0 katman + 445,1 logit parçası) | 637,1      |
| Ek yük                                             | 800,0      |
| Ara toplam                                         | 3.533      |
| × 1,15 güvenlik payı                               | **~4.063** |

Kayıp parçalıdır (`training/common/chunked_loss.py`): `lm_head` yalnızca kayba giren token'larda, 256 token'lık parçalarla hesaplanır, her parçanın logit'i yalnızca kendi ileri ve geri adımında yaşar. Kayıp ve gradyanlar standart kayıpla aynıdır. Eskiden logit tensörü dizinin tamamı için kuruluyordu ve bu ayarda 1.780,5 MB'tı; aynı ayar kartta 5.248 MB tutmuştu. Parçalı kayıp 2026-10-13'te, platformun düz TRL betiğiyle kıyaslanmasında bulunan fark üzerine geldi: TRL 1.13 varsayılan olarak aynı yöntemi kullanıyor. Ölçüm (RTX 4060, Qwen2.5 1.5B bf16 LoRA): Türkçe Dolly verisinde işin payı 5.452 MB'tan 4.340 MB'a indi; tam uzunlukta 2.048 token × batch 2 ayarı 4.848 MB tuttu (tahmin 5.779; eski formülle 13.458 MB'tı). **Gömme** satırı 4/8-bit'e özgüdür: Hugging Face yolunda `prepare_model_for_kbit_training` nicemlenmeyen gömme matrisini fp32'ye çevirir, autocast da matris çarpımı için bf16 kopyasını tutar; parametre başına 0,55 yerine 6 bayt. Tek matris sayılır (gömme ile çıkış katmanı paylaşılır). Unsloth gömmeyi bf16 tutar, katman sınırlarını host RAM'e taşır ve kaybı tam logit tensörü olmadan hesaplar: aynı ayar Unsloth ile 2.876 MB tuttu. Unsloth'un kendi formülü ([Eğitim parametreleri](/app/docs/egitim-parametreleri#vram-tahmini)) bu ayar için ~3.296 MB VRAM (`lora_dropout` 0 ile ~3.112) ve ~2.412 MB host RAM verir. Aynı yapılandırmada değişiklikler (Hugging Face):

| Değişiklik                                 | Tahmin    |
| ------------------------------------------ | --------- |
| Checkpointing kapalı (aktivasyon 3.469 MB) | ~7.320 MB |
| Batch 4 (aktivasyon 1.213 MB)              | ~4.725 MB |
| `8bit`                                     | ~4.780 MB |
| `none` + `adamw_torch`                     | ~5.204 MB |
| `none` + `adamw_torch`, Mac (fp32)         | ~8.860 MB |

### Kapasite ve kullanılabilir bellek

Tahmin, belleğin tamamıyla değil **kullanılabilir** kısmıyla karşılaştırılır:

| Donanım                       | Kullanılabilir oran | Gerekçe                                                                                                                                                                                                         |
| ----------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ayrık GPU                     | %94                 | Sürücü ve görüntüleme payı                                                                                                                                                                                      |
| Birleşik bellek (Apple, GB10) | %75                 | İşletim sistemi ve CPU aynı havuzu kullanır. Platform bu oranı Apple'ın varsayılan GPU sınırına (`iogpu.wired_limit_pct`, ~%75) dayanarak varsayar; GB10 için aynı varsayım kullanılır ve makinede ölçülmelidir |
| Yalnızca CPU profilleri       | %70                 |                                                                                                                                                                                                                 |

Örnekler: RTX 4060 8.192 MiB → 7.700 MiB; RTX 4090 24.576 MiB → 23.101 MiB; 48 GB'lık M5 Pro → 36.864 MiB; DGX Spark 124.542 MiB → 93.406 MiB. Eğitim ön-uçuşu işi alacak düğümün **ölçülen** belleğini kullanır; düğüm bilinmiyorsa etkin profili.

**Açık çıkarım oturumları kapasiteden düşülür.** Yüklenen ya da hazır oturumların tuttuğu bellek eğitime kalmaz:

- vLLM oturumu (NVIDIA) bellek payı × toplam bellek kadar yer tutar.
- Mac'teki transformers ve gömme oturumları pay ayırmaz; oturum belleği tahmini (parametre × 2 bayt × 1,3 + 768 MB) kadar sayılır.

Ön-uçuşta `inference_sessions_reserve_memory` bilgisi oturum sayısını, tutulan belleği ve kalan kapasiteyi yazar. Tahmin bu kalan kapasiteyle karşılaştırılır.

### Bölgeler

| Doluluk (`tahmin / kullanılabilir`) | Bölge                           | Sonuç                                  |
| ----------------------------------- | ------------------------------- | -------------------------------------- |
| %85'ten az                          | **Güvenli** (yeşil)             | Kuyruğa alınır                         |
| %85–100                             | **Sınırda** (sarı)              | Uyarıyla kuyruğa alınır; OOM riski var |
| %100'den fazla                      | **Kapasiteyi aşıyor** (kırmızı) | Kuyruğa alınmaz, öneriler gösterilir   |

### Ölçümle kalibrasyon

Her başarılı koşunun ölçülen tepe belleği taban modelin profiline geri yazılır: quantization, `max_seq_length`, batch, eğitim arka ucu (`hf` / `unsloth`), cihaz (`cuda`, `mps`, `cpu`) ve kayıp yöntemi (`chunked_nll` / `nll`) birlikte anahtar olur; tam logitli eski ölçümler (yöntemi yazılmamış kayıt) parçalı kaybın tahminini kalibre etmez, model başına son 20 ölçüm tutulur. Sonraki tahminde aynı quantization, arka uç ve cihazdaki en yakın ölçüm seçilir. Mac'teki fp32 ölçüm CUDA'daki bf16 tahmini düzeltmez; cihazı yazılmamış eski ölçümler CUDA sayılır (uzaklık = `|seq farkı| + 100 × |batch farkı|`), o ölçümün kendi koşulları için formül yeniden hesaplanır ve oran tahmine uygulanır:

```text
oran         = ölçülen tepe / aynı koşulda analitik tahmin       (1,0 ile 1,6 arasına kırpılır)
kalibre tahmin = yeni analitik tahmin × oran
```

Ölçüm tahmini **yalnızca yükseltir**. Analitik formül her örneğin azami uzunlukta olduğunu varsayar ve ölçümle bu en kötü durum için kuruldu; koşunun tepesi ise veriye bağlıdır. Örnek (RTX 4060, 2026-10-07): Qwen2.5 0.5B, 4-bit, 2048 token, batch 2 ayarlı bir koşu kısa örneklerle 4,7 GB'ta bitti. Aynı ayar tam uzunlukta 8 GB karta sığmıyor (OOM ölçüldü). Bu ölçüm tahmini düşürseydi uzun verili sonraki iş OOM ile düşerdi. Ölçüm tahminden düşükse oran 1 kalır, ham oran kayıtta `measured_ratio` olarak görünür. Tahminin altında kalınan yerde (ör. katalogda olmayan bir mimari) ilk koşunun ölçümü tahmini en fazla 1,6 kat yükseltir; **Yöntem** _ölçümle kalibre edilmiş_ yazar.

Tohum kataloğu kalibrasyon ölçümü getirmez; ölçümler yalnızca kurulumun kendi koşularından gelir. İlk sürümden beri katalogda "RTX 4060'ta ölçülmüş" diye yazan tepe değerler ölçüm değildi ve kalibrasyona giriyordu; 2026-10-07'de kaldırıldı (veritabanı göçü 0029). Koşu bittikten sonra **Kanıt** sekmesindeki **Ön-uçuş kalibrasyonu** tahmini ölçülen tepe değerle yan yana gösterir; %20'nin altındaki sapma uyumlu sayılır.

> **Teknik ayrıntı:** Unsloth arka ucunun ölçümü Hugging Face tahminini (ya da tersini) kalibre etmez. İki arka ucun formülü ayrıdır; Unsloth'unki host RAM ihtiyacını da hesaplar.
>
> Koşunun host RAM tepesi (iş konteynerinin cgroup'u: anonim + paylaşımlı bellek, 5 saniyede bir örnek) de profile yazılır. Unsloth'un host RAM tahmini bu ölçümle aynı kuralla kalibre edilir: aynı quantization, arka uç ve cihazda, dizi uzunluğu ve batch'i en yakın host ölçümü seçilir, oran 1,0–1,6 aralığına kırpılır. **Kanıt** sekmesinin **Ön-uçuş kalibrasyonu** panelinde **Host RAM (iş konteyneri)** satırı tahmini ve ölçülen tepeyi yan yana gösterir. Hugging Face yolunda dil modeli eğitiminin host RAM'i sabit bir tahmindir (~2.400 MB, ölçümle yükseltilir); diğer şablonlarda tahmin yoktur, satır yalnızca ölçümü gösterir.

### Öneriler

Bölge sarı ya da kırmızıysa ön-uçuş somut öneriler üretir ve **Uygula** ile forma yazar: 4-bit NF4'e geçmek, gradient checkpointing'i açmak, batch'i 1 yapıp birikimi aynı oranda artırmak (etkin batch değişmez), `max_seq_length`'i düşürmek, `paged_adamw_8bit` kullanmak, `lora_r`'yi 16'ya indirmek; hiçbiri uygulanamıyorsa daha küçük bir model. Donanımın yapamayacağı öneriler ayıklanır: Mac'te "4-bit'e geçin" önerilmez.

### Önerilen konfigürasyon araması

**Önerilen konfigürasyon** ve **Model uyumluluğu** şu sırayla arar ve ilk **yeşil** sonucu döndürür; yeşil yoksa ilk **sarı** sonucu "boş yer bırakmıyor" işaretiyle döndürür:

1. `max_seq_length`: 2048 → 1024 → 512 → 256 (dış döngü)
2. quantization: CUDA'da `none-bf16` → `8bit` → `4bit-nf4`; diğer arka uçlarda yalnızca `none-bf16`
3. `lora_r`: 32 → 16 → 8, ardından batch: 4 → 2 → 1

Gradient checkpointing hep açık, `lora_alpha = 2 × r`, birikim `16 // batch` alınır; optimizer CUDA'da `paged_adamw_8bit`, diğerlerinde `adamw_torch`. Sıralama bilinçlidir: bağlamı kısaltmak görevi bozar, quantization ise kaliteyi biraz düşürür; bu yüzden önce ulaşılabilen en uzun bağlam sabitlenir, sonra o bağlamda sığan en az agresif quantization seçilir. Büyük bellekli bir makinede küçük modeller için `none-bf16` görmeniz bu yüzdendir. **Yeni eğitimde kullan** öneriyi forma taşırken katalogun `none-bf16` değerini şablonun `none` değerine çevirir (eskiden olduğu gibi taşınıyor ve ön kontrolde şema hatası veriyordu).

### Tam ince ayar yapan şablonlar

LoRA kullanmayan şablonlarda (encoder sınıflandırma gibi) tahmin tam ince ayar formülüne geçer: ağırlıklar ve gradyanlar fp32 (4'er bayt), optimizer AdamW (8 bayt). Sözlük boyutunda logit yalnızca metin ya da konuşma **üreten** modellerde eklenir; sınıflandırma başlığında eklenmez. Aktivasyon katsayısı encoder'larda 22'dir (yukarıdaki tablo).

### Tahminin sınırları

- Formül kaba bir yaklaşımdır; çekirdek seçimi, parçalanma ve kütüphane sürümleri gerçek tepeyi değiştirir. Bu yüzden ölçüm tahminden yüksekse tahmin onunla yükseltilir; düşük ölçüm (çoğunlukla kısa veri) tahmini düşürmez.
- **Mac'te eğitim fp32'dir:** CUDA dışında eğitim betikleri modeli fp32 yükler (`training/common/device.py`). Formül bunu hesaba katar: ağırlık, LoRA, gradyan ve aktivasyon 4 bayt sayılır. Mac'teki bir koşu, CUDA'dakinin yaklaşık iki katı bellek ister.
- **Açık çıkarım oturumları** kapasiteden düşülür (yukarıda). Oturumun tuttuğu pay NVIDIA'da iş başlarken ayrıca CUDA tavanı olarak uygulanır ([aşağıda](#egitim-ve-cikarim-ayni-bellegi-paylasirken)).
- Çıkarım tahmini KV cache'i fp16 (2 bayt) varsayar ve sabit 420 MB ek yük ekler.

## Quantization

Quantization, ağırlıkları daha az bitle saklayıp belleği küçültmektir. Sezgi: her ağırlık için 16 yerine 4 bit kullanmak, aynı modeli yaklaşık dörtte bir yerde tutar; bedeli hassasiyet kaybı ve bazı çekirdeklerde yavaşlamadır.

### Eğitimde

Eğitim şablonlarının `quantization` alanı üç değer kabul eder (`QuantizationConfig`):

| Değer                                       | Ne yapar                                                                                                                                                                                                                                  | Platform tahmini | Gereksinim  |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | ----------- |
| `4bit-nf4` (bf16 sığmazsa `auto`nun seçimi) | Taban ağırlıklar bitsandbytes NF4 olarak yüklenir, LoRA 16 bitte eğitilir (QLoRA). `bnb_4bit_compute_dtype` (varsayılan `bfloat16`) hesaplama tipidir, `bnb_4bit_use_double_quant` (varsayılan açık) ölçek katsayılarını da quantize eder | 0,55 bayt/param  | CUDA        |
| `8bit`                                      | LLM.int8(): aykırı değerleri ayırarak 8-bit matris çarpımı; 4-bit'ten yavaş, kalite kaybı daha az                                                                                                                                         | 1,05 bayt/param  | CUDA        |
| `none`                                      | Quantization yok; CUDA'da bf16 (`bf16` kapalıysa fp16), Mac ve CPU'da fp32                                                                                                                                                                | 2,0 bayt/param   | Her arka uç |

`optim` alanında `paged_adamw_8bit` (varsayılan), `adamw_8bit`, `adamw_torch`, `adafactor` vardır; ilk ikisi de bitsandbytes ister. Taban modelin katalog kaydı hangi quantization'ları desteklediğini söyler; desteklenmeyen seçim ön-uçuşta `quantization_unsupported` olur. Unsloth arka ucu `8bit` ile çalışmaz.

> **Not:** Platformun eğitim quantization kataloğunda on seçenek vardır (`4bit-fp4`, `gptq-4bit`, `awq-4bit`, `hqq-4bit`, `torchao-int8`, `none-fp16`, `none-fp32` dahil) ve **Donanım ve Kapasite** sayfası bunları gösterir. Bu katalog **kapasite planlaması** içindir. GPTQ ve AWQ önceden quantize edilmiş bir taban model gerektirir. Bu sürümde eğitim şablonlarının kabul ettiği değerler yalnızca yukarıdaki üçüdür.

### bf16 ve fp16

Genel bilgi: ikisi de 16 bittir ama bitleri farklı dağıtır. bf16, fp32 ile aynı üs aralığına sahiptir ama hassasiyeti daha düşüktür; taşma riski fp32'deki kadar düşüktür ve genelde kayıp ölçekleme (loss scaling) gerekmez. fp16 daha hassastır ama aralığı dardır. bf16 Ampere ve sonrası NVIDIA kartlarda desteklenir; katalog `none-fp16`'yı bf16 desteklemeyen eski kartlar için tutar.

Platformda: `bf16=true` (varsayılan) iken CUDA'da model bfloat16 yüklenir ve karma hassasiyet açılır; `bf16=false` ise float16. Karma hassasiyet yalnızca CUDA'da açılır; Mac'te ve CPU'da model fp32 yüklenir. Gerekçe: CPU çekirdeklerinin çoğu fp16 desteklemez, MPS'te ise karma hassasiyet olmadan bf16 ağırlıklarla küçük öğrenme oranlarındaki güncellemeler yutulabilir.

### bitsandbytes ve CUDA

4-bit, 8-bit quantization ve `paged_*` / `*_8bit` optimizer'lar bitsandbytes kütüphanesinin derlenmiş CUDA çekirdeklerine bağlıdır. Eğitim ön-uçuşu işi alacak düğümün arka ucu CUDA ya da ROCm değilse bunları `bitsandbytes_unavailable` hatasıyla engeller ve bf16 LoRA'ya (`quantization='none'`, `optim='adamw_torch'`) geçmeyi önerir. Model katalogda yalnızca 4-bit/8-bit ile kayıtlıysa (örneğin Llama 3.2 3B, Mistral 7B) öneri _"quantization'sız çalışan daha küçük bir model seçin"_ olur. Kapasite kataloğu bitsandbytes'ı yalnızca CUDA için işaretler; ROCm desteği bu sürümde doğrulanmadı.

### Çıkarımda ve dışa aktarımda

Dışa aktarım ve çıkarım kataloğu ayrıdır: 31 GGUF biçimi (F32'den TQ2_0'a), GPTQ, AWQ, FP8, torchao, MLX ve quantization'sız bf16/fp16. Bayt/parametre, GGUF'ta bit/ağırlık bölü 8'dir (örneğin `Q4_K_M` 4,83 bit → ~0,60 bayt). Kapasite sayfasının çıkarım hesabı varsayılan olarak `Q4_K_M` ve 4.096 token'lık bağlam kullanır. GGUF ile eğitim yapılamaz: llama.cpp bir çıkarım motorudur, gradyan hesaplamaz (ADR-0009). Dışa aktarım hedefleri [Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller), oturumlar [Çıkarım oturumları](/app/docs/cikarim) bölümündedir.

Çıkarım hızı tahmini bellek bant genişliğine dayanır (genel bilgi: tek dizili çözümlemede her token için ağırlıkların tamamı bellekten okunur):

```text
token/sn ≈ bant genişliği (GB/s) × verim / ağırlık boyutu (GB)       verim: ayrık NVIDIA 0,80 · birleşik bellek (GB10) 0,65 · diğer 0,60
sığan en büyük bağlam = (kullanılabilir − ağırlıklar − 420 MB) / token başına KV cache
```

Verim katsayıları platformun tek istek ölçümlerinden: RTX 4060'ta Qwen2.5-1.5B bf16 75 token/sn (~0,85), DGX Spark'ta 1,5B 54 token/sn (~0,61) ve 7B 12 token/sn (~0,67). Ağırlık MiB'den ondalık GB'ye çevrilir (bant genişliği ondalık GB/s'dir). Bant genişliği bilinmiyorsa (M5 profilleri gibi) hız tahmini gösterilmez.

## Mac (Apple Silicon)

Mac'te eğitim `local-process` sağlayıcısıyla host üzerinde ayrı bir süreç olarak koşar, çünkü Docker macOS'ta Metal (MPS) cihazını konteynere geçiremez (ADR-0008). Sonuçları:

- **QLoRA yok:** bitsandbytes CUDA'ya bağlı olduğu için 4-bit/8-bit ve sayfalanmış optimizer'lar kullanılamaz. Varsayılanlar bu makinede `quantization='none'` ve `optim='adamw_torch'` ile doldurulur.
- **Ağırlıklar fp32:** model fp32 yüklenir; 1,5B'lik bir model yalnızca ağırlıklar için ~5.875 MiB (~6,2 GB) ister, bf16'nın iki katı. Tahminin sınırları için [yukarıya](#tahminin-sinirlari) bakın.
- **Kullanılabilir bellek:** birleşik belleğin %75'i.
- **Ölçüm:** bellek, eğitim süreç ağacının ayak izidir; GPU kullanım yüzdesi ölçülmez (`—`), güç sayacı yoktur, bu yüzden koşu raporunda enerji _"Donanım güç sayacı bildirmiyor (Apple MPS)"_ nedeniyle ölçülmez.
- **Hız:** MPS'in desteklemediği işlemler CPU'ya düşer (`PYTORCH_ENABLE_MPS_FALLBACK=1`); dikkat katmanları MPS'te `eager` uygulamayla çalışır. Bellek CPU ile paylaşıldığı için büyük modellerde sistem takas yapmaya başlar ve hız ciddi düşer.
- **Ağ yalıtımı yok:** host süreci için ağ kesilemez; ağ çıkışı kapalıysa yalnızca Hugging Face çevrimdışı kipe alınır.
- **Çıkarım:** vLLM yoktur; oturumlar transformers motoruyla açılır ve bellek payı tutmaz.

> **İpucu:** Mac'te küçük modellerle (0,5B–1,5B) başlayın ve tahmini **Donanım ve Kapasite** sayfasında kendi Mac profilinizle kontrol edin. Katalogda yalnızca 4-bit/8-bit ile kayıtlı modeller (Llama 3.2 3B, Mistral 7B) Mac'te eğitilemez.

## DGX Spark: birleşik bellek

DGX Spark (GB10 Grace Blackwell) iki bakımdan ayrık GPU'dan farklıdır:

1. **Bellek paylaşılır.** Ürün 128 GB'tır, işletim sisteminin gördüğü toplam DGX OS 7.6'da ~121,6 GiB'tir (124.542 MiB; eski çekirdekte ~119,7 GiB). Tek iş için kullanılabilir pay %75'tir (~93.406 MiB; süreç başına CUDA tavanıyla aynı).
2. **CPU aarch64'tür.** Spark'a NGC tabanlı arm64 imajlar gerekir: `./run.sh --spark` hazır imajların arm64 sürümünü çeker; makinede derlemek için `make build-training-spark`.

En önemli risk şudur: birleşik bellekte CUDA tahsisleri Docker'ın bellek sınırına (cgroup) sayılmaz. Belleği taşıran bir eğitim Python'da düzgün bir `OutOfMemoryError` üretmek yerine **makineyi kilitleyebilir** (SSH dahil her şey donar). Platform bunu süreç başına CUDA tavanıyla önler: eğitim betiği model yüklenmeden önce `torch.cuda.set_per_process_memory_fraction(TRAINING_CUDA_MEMORY_FRACTION)` uygular; aşım normal bir OOM'a (çıkış kodu 2) dönüşür ve otomatik düşürme devreye girer. Tavan yalnızca torch'un ayırıcısını kapsar; cuBLAS/cuDNN çalışma alanları gibi tahsisler dışarıda kalır, bu yüzden oran %100'e yakın seçilmez.

Spark katmanı (`infra/docker-compose.spark.yml`) şu başlangıç değerlerini getirir; `.env`'de aynı adla verilen değer kazanır:

| Ayar                               | Spark değeri           | Ne yapar                                                                                                    |
| ---------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------- |
| `DEFAULT_HARDWARE_PROFILE`         | `dgx-spark-gb10-128gb` | Ölçüm yoksa kapasite hesabının profili                                                                      |
| `GPU_VRAM_TOTAL_MB`                | 93406                  | `max_vram_mb` varsayılanı (planlama bütçesi; 124.542 MiB × 0,75)                                            |
| `TRAINING_CUDA_MEMORY_FRACTION`    | 0.75                   | Süreç başına CUDA tavanı (taban kurulumda 0 = kapalı)                                                       |
| `VLLM_GPU_MEMORY_UTILIZATION`      | 0.5                    | vLLM oranının üst sınırı                                                                                    |
| `TRAINING_HOST_MEMORY_RESERVE_MB`  | 12288                  | İşletim sistemi ve kontrol düzlemine bırakılan pay                                                          |
| `TRAINING_MIN_MEM_AVAILABLE_MB`    | 16384                  | Host'ta bu kadar boş bellek yoksa konteyner başlatılmaz                                                     |
| `TRAINING_MEMORY_WAIT_SECONDS`     | 900                    | Boş bellek için en fazla bekleme; sonra iş `failed`                                                         |
| `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` | 49152                  | GPU istemeyen işlerin (GGUF dönüşümü, RAG gömmeleri) RAM sınırı                                             |
| `CPU_WORKER_MAX_JOBS`              | 1                      | CPU kuyruğunda aynı anda tek iş                                                                             |
| `UNIFIED_MEMORY_SINGLE_LANE`       | true                   | Konteyner başlatan her iş GPU kuyruğuna gider ve bellek defterinden geçer                                   |
| `GPU_WORKER_MAX_JOBS`              | 6                      | GPU kuyruğunda aynı anda en fazla bu kadar iş; kaçının gerçekten yan yana koştuğunu bellek defteri belirler |
| `ADMISSION_PLATFORM_BASE_MB`       | 8192                   | Platform hizmetlerinin (PostgreSQL, MinIO, API, worker'lar) bütçeden düşülen boşta kullanımı                |

Tek şerit kuralının gerekçesi: eğitim, GGUF dönüşümü ve gömme üretimi aynı havuzu kullanır. Hepsi GPU kuyruğundan, dolayısıyla aynı bellek defterinden geçer; CPU kuyruğu defterin dışında havuzu tüketemez. Eskiden bu kuyruk tek yuvalıydı ve dışa aktarım koşan eğitimi beklerdi; şimdi işler tahminleri bütçeye sığdıkça yan yana koşar ([Bellek defteri](#bellek-defteri-ayni-anda-birden-fazla-gpu-isi)). Değerler ilk güvenli varsayımlardır ve makinede ölçülerek ayarlanmalıdır; kurulum ayrıntısı `docs/hardware/dgx-spark.tr.md`'dedir.

Model ağırlıkları birleşik bellekte safetensors dosyalarından `pread` ile okunur. transformers'ın varsayılan `mmap` yolu, yükleme bitene dek okunan her parçanın bir kopyasını CPU tarafında tutar; ayrık GPU'da bu geçici host RAM'dir, birleşik bellekte ise GPU'daki kopyayla aynı havuzdadır ve tepe modelin iki katına çıkar (Spark'ta Qwen2.5-7B yüklenirken 30 GB; 32B bu yolla 121 GB'lık havuza sığmazdı). `pread` ile tepe en büyük tek tensör kadardır; 1,5B'de yükleme de 29,7 sn yerine 4,7 sn sürdü.

Birleşik bellekte koşunun bellek tepesi, cihaz kullanımındaki artıştır; eğitim sürecinin kendisi (CUDA bağlamı, Python, veri; Hugging Face yolunda ~2,4 GB) de bu artışa girer. Tahmin de bu payı içerir, yoksa ölçüm küçük modellerin tahminini gereksiz yere büyütürdü (Spark'ta Qwen2.5-1.5B: tahmin 5.117 MB, ölçülen tepe 7.427 MB, işin host tepesi 3.100 MB).

> **Not:** Spark profilindeki 273 GB/s bant genişliği üreticinin bildirdiği değerdir, ölçülmemiştir. LPDDR5X birleşik bellek, ayrık GPU'lardaki GDDR/HBM kadar verim vermeyebilir; hız tahmini iyimser olabilir.

### Eğitim ve çıkarım aynı belleği paylaşırken

Geliştirme amaçlı bir vLLM çıkarım oturumu açık kalırken bir eğitim de koşabilir ("çıkarım + bir iş"). Oturum GPU kuyruğunu kilitlemez; belleğin bir **payını** kalıcı tutar ve sonraki işler o kadar az bellekle başlar:

```text
oturum payı (varsayılan)   = 0,4 (birleşik bellek) · 0,5 (ayrık GPU)       ← vLLM gpu_memory_utilization
                             model daha fazlasını gerektiriyorsa ve pay elle verilmediyse yükseltilir
oturumların toplam üst sınırı = min(0,5, VLLM_GPU_MEMORY_UTILIZATION) (birleşik) · 0,9 (ayrık)
                             bellek defteri etkinse (çok yuvada) birleşik bellekte 0,8; asıl sınır defterin bütçesidir
işe kalan pay              = 1 − açık oturumların payı − marj              marj: 0,05 (birleşik) · 0,02 (ayrık)
kalan pay < INFERENCE_MIN_JOB_FRACTION (0,15) ise → iş başlatılmaz
aksi halde işin CUDA tavanı = min(TRAINING_CUDA_MEMORY_FRACTION, kalan pay)   (tavan kapalıysa kalan pay)
```

Örnek (Spark): 0,4 paylı bir oturum açıkken işe kalan pay `1 − 0,4 − 0,05 = 0,55` olur; eğitimin CUDA tavanı `min(0,75, 0,55) = 0,55`, yani belleğin %55'idir. Yer kalmazsa iş başlatılmaz (`inference_memory_reserved`); ham çıktı oturumların tuttuğu payı ve kalan payı söyler. Yeni bir oturum da toplam üst sınırı aşacaksa açılmaz. Bu kurallar `local-docker` içindir; Mac'teki transformers oturumu pay tutmaz. Ayrıntı: [Çıkarım oturumları](/app/docs/cikarim).

> **Dikkat:** Ön-uçuştaki bellek tahmini açık oturumları hesaba katmaz. Oturum açıkken yeşil görünen bir yapılandırma, düşen tavan yüzünden OOM'a düşebilir. Büyük bir eğitimden önce oturumu durdurun ya da payını düşürün. Çok yuvada ön-uçuş ayrıca bellek defterine bakar: şu an yer yoksa `memory_wait` notuyla işin bekleyeceğini söyler.

## Taban model kataloğu

Eğitim formundaki **Taban model** listesi katalogdan gelir. Platformun tohum (seed) kataloğunda 24 model vardır: Qwen2.5 0.5B, 1.5B ve 3B Instruct, Qwen3 1.7B, 4B Instruct 2507 ve 8B, Gemma 3 1B IT, Phi-3.5 mini Instruct, Llama 3.2 1B ve 3B Instruct, Mistral 7B Instruct v0.3 (dil modelleri); BERTurk (cased ve NER), DeBERTa v3, Multilingual E5 Small, BGE-M3, BGE Reranker v2 M3 (metin encoder'ları); Whisper Small/Large v3 ve Wav2Vec2 (ses); ViT, SigLIP, ConvNeXt (görsel) ve yalnızca çıkarım için Qwen3.6 35B-A3B NVFP4. Her kaydın parametre sayısı, gizli boyut, katman, dikkat ve KV kafası, sözlük boyutu, gömme ile çıkış katmanının paylaşılıp paylaşılmadığı ve bağlam uzunluğu bellek hesabının girdisidir. Qwen2.5 3B'nin lisansı (Qwen Research) ticari olmayan kullanım içindir.

### Model boyutu seçimi

Varsayılan SFT ayarlarıyla (batch 1, `max_seq_length` 1024, `lora_r` 16, `attention+mlp`, checkpointing açık), katalogla gelen profillerle platformun tahmini:

| Model         | `4bit-nf4` tahmin (HF)  | RTX 4060'ta ölçülen, `4bit-nf4` (HF / Unsloth) | `none` + `adamw_torch` tahmin | Kapalı depo |
| ------------- | ----------------------- | ---------------------------------------------- | ----------------------------- | ----------- |
| Qwen2.5 0.5B  | ~4.243 MB               | 3.910 / 1.716 MB                               | ~4.258 MB                     | hayır       |
| Gemma 3 1B    | ~7.082 MB               | 6.522 / 3.222 MB                               | ~6.927 MB                     | evet        |
| Llama 3.2 1B  | ~5.272 MB               | ölçülmedi (kapalı depo)                        | ~5.739 MB                     | evet        |
| Qwen2.5 1.5B  | ~5.599 MB               | 5.248 / 2.876 MB                               | ~6.739 MB                     | hayır       |
| Qwen3 1.7B    | ~6.463 MB               | 5.634 / 2.681 MB                               | ~7.949 MB                     | hayır       |
| Qwen2.5 3B    | ~7.168 MB               | 6.862 / 3.924 MB                               | ~10.364 MB (sığmaz)           | hayır       |
| Llama 3.2 3B  | ~7.554 MB               | ölçülmedi (kapalı depo)                        | yalnızca 4/8-bit kayıtlı      | evet        |
| Phi-3.5 mini  | ~4.913 MB               | 4.462 / 3.492 MB                               | ~10.598 MB (sığmaz)           | hayır       |
| Qwen3 4B 2507 | ~8.318 MB (reddedilir)  | — / 4.818 MB                                   | ~12.575 MB (sığmaz)           | hayır       |
| Mistral 7B    | ~7.426 MB               | 512 token'da 6.414 / 5.484 MB                  | yalnızca 4-bit kayıtlı        | hayır       |
| Qwen3 8B      | ~12.587 MB (reddedilir) | sığmıyor (Unsloth 512 token'da da)             | ~22.189 MB                    | hayır       |

Ölçümler 2026-10-07 ve 08'de 8 GB'lık RTX 4060'ta platform üzerinden 10 adımlık gerçek eğitimle alındı. Qwen3 1.7B dışındaki Unsloth değerleri, değerlendirmede tam logit tensörü oluşan eski imajla ölçüldü ve üst sınırdır. Örnekler `max_seq_length`'i doldurur. Değer koşunun kartta tuttuğu tepedir (CUDA bağlamı dahil), masaüstünün payı düşülmüştür. Taban model listesindeki doğrulama işareti bu kayıtlardan gelir. Analitik tahmin her örneğin azami uzunlukta olduğunu varsayar; ön kontrol için doğru sınır budur. Gerçek veride diziler kısa kalırsa koşunun tepesi tahminin epey altında kalır ve bu ölçüm tahmini düşürmez (yukarıda, _Ölçümle kalibrasyon_). `none` sütunu bf16 varsayar; Mac'te ağırlıklar fp32 olduğu için gerçek kullanım daha yüksektir. Kendi donanımınız için kesin sayıyı **Hesapla** ve **Model uyumluluğu** sekmeleri verir.

> **İpucu:** İlk deneme için küçük modelle başlayın (0,5B–1,5B). Hem hızlı biter hem de ölçülen tepe değer profile yazılarak sonraki tahminleri iyileştirir. Taban model listesindeki doğrulama işareti (_bu makinede doğrulandı_ ya da _… üzerinde ölçüldü_) ölçümün yapıldığı kartla sizin kartınız karşılaştırılarak okuma anında hesaplanır; başka bir kartın ölçümü sizin güvenceniz sayılmaz.

### Kapalı (gated) modeller

Bazı Hugging Face depoları (örneğin Meta'nın Llama modelleri) indirmeden önce lisans onayı ve token ister; katalogda `requires_hf_token` ile işaretlidirler. Böyle bir modelle:

1. Yönetici ya da platform operatörü **Ayarlar → Kimlik bilgileri** altında bir **Hugging Face indirme token'ı** girmelidir (okuma yetkisi yeterli ve önerilir). Token yoksa ön-uçuş `hf_token_missing` hatası verir.
2. Token varsa ön-uçuş, Hub'a ağırlık indirmeden yalnızca `config.json` için bir HEAD isteği yaparak bu token'ın depoya erişebildiğini denetler. Erişemiyorsa iş kuyruğa girmez ve hata, erişim isteyeceğiniz adresi verir (`gated_repo_access_denied`). Onay depo sahibine bağlıdır.
3. Hub'a ulaşılamıyorsa (kapalı ağ) engellenmez; model önbellekte olabilir, karar indirme anına kalır.

Token yalnızca kapalı ya da özel depodan model indiren işe verilir; açık modellerle çalışan işler token görmez ([Yönetim ve güvenlik](/app/docs/yonetim)).

### Hugging Face'ten model ekleme

`catalog:manage` yetkisi olan (yönetici ya da platform operatörü), **Model** panelindeki **Kataloga ekle** düğmesiyle **Hugging Face'ten model ekle** diyaloğunu açar:

1. **Repo kimliği** girin (örnek: `Qwen/Qwen2.5-1.5B-Instruct`).
2. **İncele**: depodaki yalnızca `config.json` okunur, ağırlık indirilmez ve hiçbir kayıt oluşturulmaz. Önizlemede modalite, görevler, alanlar ve kapalı depoysa **Kısıtlı** rozeti görünür.
3. Uyarıları okuyun: `config.json` bellek hesabı için gereken alanları (gizli boyut, katman, dikkat kafası, sözlük boyutu) vermiyorsa bu modelde hesaplayıcı çalışmaz; model _"bu makinede DOĞRULANMADI"_ olarak eklenir ve doğrulama yalnızca gerçek bir koşudan sonra gelir.
4. **Kataloga ekle**: sunucu bilgileri yeniden çeker (istemcinin gönderdiği sayılara güvenmez) ve kaydı yazar.

Mimari, kurulu `transformers` sürümünün tanıdığı ve şablonların eğitebildiği mimarilerle sınırlıdır. Reddin nedeni ayırt edilir: görsel-dil modeli (`multimodal_unsupported`; metin şablonları görüntü kulesini eğitemez), kurulu sürümden yeni bir mimari (`transformers_too_old`), dikkat yerine durum-uzayı kullanan mimari (`non_attention_architecture`; Mamba, RWKV gibi; bellek formülü KV cache'e dayanır) ya da bilinmeyen mimari (`unsupported_architecture`). Dil modelleri ve Whisper gibi konuşma tanıma modelleri için desteklenen quantization'lar `4bit-nf4`, `8bit`, `none`; görsel modeller için `none-bf16`, `none-fp16`; diğerleri için `none` olarak kaydedilir. Depo kapalı ya da özelse kayıt `requires_hf_token` ile işaretlenir.

### Yerel model ekleme

Makinede zaten duran bir modeli de kataloğa ekleyebilirsiniz: LM Studio ya da Ollama'nın indirdiği bir GGUF, başka bir yerde eğitilmiş bir Hugging Face klasörü ya da platformun kendi GGUF dışa aktarımı. `catalog:manage` yetkisi olanlar **Model** panelindeki **Yerel model** düğmesiyle **Yerel modeller** penceresini açar. Pencerenin üç sekmesi vardır:

- **Sunucudaki modeller:** `.env`'deki `LOCAL_MODELS_DIR` (HF klasörleri ve `.gguf` dosyaları) ile `OLLAMA_MODELS_DIR` (Ollama deposu) taranır. Hugging Face önbellek düzeni (`models--sahip--ad/snapshots/<sürüm>`) depo adıyla, parçalı GGUF (`-00001-of-0000N.gguf`) tek model olarak listelenir. Görme modellerinin `mmproj` dosyaları ve gizli dizinler atlanır. **İncele** ağırlık okumaz: GGUF'ta dosyanın başlığından mimari, katman ve kafa sayısı, bağlam ve nicemleme (ör. `Q4_K_M`); HF klasöründe `config.json` ile safetensors başlığından parametre sayısı okunur.
- **Bilgisayardan yükle:** tek bir `.gguf` dosyası ya da bir HF klasörü (`config.json`, `.safetensors`, tokenizer dosyaları) seçilir. Dosyalar 32 MB'lık parçalarla `LOCAL_MODELS_DIR/uploads/` altına yüklenir. Bağlantı koparsa yükleme kaldığı yerden sürer; iptal edilirse yarım dosyalar silinir. Pickle ağırlıklar (`.bin`, `.pt`) ve `.py` dosyaları güvenlik nedeniyle yüklenmez. Diskte yükleme ile 5 GB pay kadar yer yoksa yükleme başlamaz.
- **Eklenenler:** kataloğa eklenmiş yerel modeller. **Kaldır**, kullanılmayan kaydı siler. Model bir eğitimde, versiyonda, RAG indeksinde ya da oturum kaydında kullanıldıysa kayıt silinmez, devre dışı kalır; aynı yol yeniden eklenince aynı kayıt geri açılır. Dosyalar yalnızca tarayıcıdan yüklenmişse silinebilir. Sunucudaki dizine ve Ollama deposuna dokunulmaz.

Modelin nerede kullanılabileceği biçimine bağlıdır:

| Biçim                    | Eğitim                       | Çıkarım oturumu                                                               | Değerlendirme      | RAG                                                                |
| ------------------------ | ---------------------------- | ----------------------------------------------------------------------------- | ------------------ | ------------------------------------------------------------------ |
| HF klasörü (safetensors) | Evet, taban model olarak     | vLLM, TensorRT-LLM ya da Mac'te transformers                                  | Evet               | Gömme modeli olarak indeks, yanıt modeli olarak oturum             |
| GGUF                     | Hayır (`gguf_not_trainable`) | Yalnızca llama.cpp ([GGUF oturumu](/app/docs/cikarim#gguf-oturumu-llama-cpp)) | O oturum üzerinden | Yanıt modeli olarak oturum üzerinden; indekste gömme modeli olamaz |

Dizinler API'ye, worker'lara ve iş konteynerlerine host'taki **aynı mutlak yolla** bağlanır. Kayıttaki yol (`local_path`) bu yüzden her yerde geçerlidir; iş konteynerleri dizini salt okunur görür. Yeni kurulumda `make up` dizini `<depo>/volumes/models` olarak yazar ve oluşturur. Yol, tanımlı dizinlerin içinde kalmalıdır: dışarıyı gösteren bir sembolik bağ reddedilir (`local_model_path_outside`). Kurulum: [docs/install.tr.md](https://github.com/Yaman-yagiz/akort/blob/main/docs/install.tr.md#yerel-modeller).

## Kapasite planlama ve yap/satın al

**Yap / satın al** sekmesi şu soruyu yanıtlar: _bu donanım kendini amorti eder mi?_ Tek bir koşunun elektriği karar verdirmez; kararı veren, peşin donanım bedelinin aylık hacme bölünmesidir.

```text
kendi makinen (aylık) = donanım bedeli / amortisman ayı + gereken saat × (güç kW × elektrik fiyatı)
bulut (aylık)         = gereken saat × saatlik kira          ya da   token × token fiyatı
gereken saat          = aylık token / (ölçülen token/sn × 3600)
başabaş               = aylık amortisman / (bulutun saatlik maliyeti − kendi saatlik elektriğin)
```

| Girdi                            | Nereden                                                                                                                                                                                                                                             |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Aylık eğitim hacmi (token)**   | Siz                                                                                                                                                                                                                                                 |
| **Donanımın peşin bedeli**       | Siz (zorunlu; varsayılan fiyat uydurulmaz)                                                                                                                                                                                                          |
| **Amortisman (ay)**              | Siz (varsayılan 36)                                                                                                                                                                                                                                 |
| **Elektrik (USD/kWh)**           | Siz (zorunlu)                                                                                                                                                                                                                                       |
| **Güç (W)**                      | Siz; boş bırakılırsa profilin üretici TDP değeri                                                                                                                                                                                                    |
| **Kiralanan GPU kaç kat hızlı?** | Siz (varsayılan 1)                                                                                                                                                                                                                                  |
| Eğitim hızı (token/sn)           | Seçili modelin bu karttaki DEMO olmayan koşularının **medyanı**. **Model** panelinde katalogdaki ilk model kendiliğinden seçili gelir; **Elle gir** seçiliyse model gönderilmez ve bu karttaki bütün koşular sayılır. Hiç koşu yoksa hesap yapılmaz |

- Hız kullanıcıdan alınmaz; uydurulmuş bir hız tüm tabloyu yanlış yapar. SFT'de token/sn `etkin batch × max_seq_length × adım/sn` olarak ölçüldüğü için gerçek dizileriniz kısaysa hacim iyimser hesaplanır.
- Güç alanı boşsa profilin TDP'si kullanılır: bu bir ölçüm değil, üreticinin bildirdiği tepe değerdir. Ölçülen makine katalogdaki bir kartla eşleşirse o kartın TDP'si gelir (RTX 4060: 115 W, DGX Spark: 240 W sistem bütçesi). Apple profilleri, varsayım profili ve elle tanımlı makineler TDP taşımaz; o zaman gücü elle girersiniz.
- Makinenin ayda en fazla `730 saat × 0,70` çalışabileceği varsayılır; talep bunu aşıyorsa önce _"Sorun fiyat değil, DONANIM"_ denir.
- Bulut fiyatları (RTX 4090 ve A100/H100 kiralama, yönetilen LoRA ve ince ayar hizmetleri) tarihleriyle gösterilen referanslardır, teklif değildir.

> **Dikkat:** Kiralanan GPU'nun hızı ölçülmedi. Hız oranı 1 bırakılırsa bulutun aynı sürede koştuğu varsayılır; gerçekte daha hızlı bir kart işi daha kısa sürede bitirir. Bu yüzden tablo **kendi donanımınız lehine** önyargılıdır. Gerçek oranı biliyorsanız girin.

### Enerji ölçümü

Koşunun **Rapor** sekmesindeki enerji, telemetrideki güç örneklerinin (NVIDIA'da NVML) zamana göre integralidir. Yalnızca kesintisiz ölçülen pencereler toplanır (tipik örnekleme aralığının 3 katından uzun boşluklar atlanır); ölçülen pencereler koşunun %80'inden azını kapsıyorsa toplam enerji iddia edilmez ve neden yazılır (`power_not_reported`, `partial_coverage`, `no_continuous_window`). Karbon karşılığı yalnızca enerji ölçüldüğünde, `CARBON_INTENSITY_REGION` bölgesinin yıllık ortalama şebeke yoğunluğuyla (varsayılan TR, 437 g/kWh, Ember 2023) hesaplanır. Proje bazında GPU-saat ve depolama kotaları için [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir#proje-kotalari).

## Sık donanım sorunları

### OOM: bellek yetmedi

| Belirti                                                                                             | Neden                                                     | Ne yapmalı                                                                                                  |
| --------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Ön-uçuş **Kapasiteyi aşıyor**                                                                       | Tahmin kullanılabilir belleği aşıyor                      | Önerileri **Uygula**; batch 1 + birikim, checkpointing, daha kısa `max_seq_length`, 4-bit, daha küçük model |
| Koşu _"GPU belleği yetmedi (OOM)"_ ile bitti                                                        | Tahmin tutmadı ya da yapılandırma sarı bölgedeydi         | Otomatik düşürülmüş yeniden deneme bir kez açılır; o da düşerse yapılandırmayı elle küçültün                |
| **Eğitim konteyneri başlatılamadı**; ham çıktıda boş bellek eşiği (`TRAINING_MIN_MEM_AVAILABLE_MB`) | Birleşik bellekte başka bir iş havuzu tutuyor             | Çalışan iş bitince yeniden deneyin                                                                          |
| **Eğitim konteyneri başlatılamadı**; ham çıktıda açık çıkarım oturumlarının tuttuğu pay             | Oturum payı işe yer bırakmadı                             | Oturumu durdurun ya da payını düşürün                                                                       |
| Spark donuyor, SSH yanıt vermiyor                                                                   | Olası neden: CUDA tavanı kapalıyken birleşik bellek taştı | `TRAINING_CUDA_MEMORY_FRACTION`'ı açın (Spark katmanında 0.75)                                              |

Hata metninde _out of memory_ geçen her istisna OOM sayılır ve aynı yola girer; Docker konteyneri `OOMKilled` olmuşsa da öyle.

### Yavaşlık

- **Mac'te:** fp32 ağırlıklar, CPU'ya düşen işlemler ve takas. Daha küçük model, daha kısa `max_seq_length` deneyin; **Ölçülen donanım** sekmesinde kullanılan swap'a bakın.
- **Yalnızca CPU:** CPU eğitimi GPU'ya göre 20–100 kat yavaştır; yalnızca çok küçük modeller ve doğrulama içindir.
- **Frekans düşürme:** [Altyapı](/app/infrastructure) sayfasında sıcaklık kırmızıysa ve _"Frekans düşürme aktif"_ yazıyorsa kart ısıdan ya da güç sınırından yavaşlıyordur; soğutmayı kontrol edin.
- **Düşük GPU kullanımı:** genel bilgi olarak veri yükleme ya da çok küçük batch GPU'yu boş bırakabilir.
- **Gradient checkpointing:** bellek kazandırır ama ileri geçişi yeniden hesapladığı için yavaşlatır. Bellek yetiyorsa kapatmak eğitimi hızlandırır; ön-uçuş tahmini buna göre yükselir.
- **Uzun hazırlık:** ilk koşuda model indirilir. Paylaşılan HF önbelleği (`TRAINING_HF_CACHE_VOLUME`) yoksa her koşu modeli yeniden indirir.

### Disk

- Disk kullanımı eşiği (`DISK_USAGE_THRESHOLD_PERCENT`, varsayılan %85) aşınca yeni iş kuyruğa alınmaz. Karar, bakılan disklerin **en dolu** olanına göre verilir.
- Eğitim sürerken disk dakikada bir ölçülür. Doluluk `DISK_RUNTIME_STOP_PERCENT` eşiğini (varsayılan %95, 0 kapalı) aşarsa eğitim checkpoint yazılarak durdurulur ve iş `disk_full` koduyla kapanır; yer açıp son checkpoint'ten devam edebilirsiniz. Dolan disk yalnızca eğitimi değil Postgres'i ve nesne deposunu da durdurur; bu sınır onu önlemek içindir.
- Her koşu sonunda saklama politikası en iyi 1 ve son 2 checkpoint dışındakileri siler (`retention.keep_best_n`, `retention.keep_last_n`); korumalı checkpoint'ler ve versiyonun kaynağı kalır. Gereksiz checkpoint'leri **Checkpoint'ler** sekmesinden `step-N` yazarak silebilirsiniz (`training:delete`: Bakımcı, Sahip ya da yönetici).
- Nesne deposu silinen alanı gecikmeli iade eder; silmeden hemen sonra Altyapı sayfası _"Silinen alan iade ediliyor"_ der ve disk bir süre dolu görünebilir.
- Saatlik temizlik, kaydı olmayan checkpoint nesnelerini yalnızca raporlar; onları silmek ayrı ve onaylı bir adımdır. Arayüzde düğmesi yoktur; API ile yapılır ve `infrastructure:operate` (yönetici ya da platform operatörü) ister: `GET /api/v1/infrastructure/storage/unregistered-checkpoints` neyin silineceğini ve ne kadar yer açılacağını listeler, `POST /api/v1/infrastructure/storage/unregistered-checkpoints/purge` gövdedeki `prefixes` listesinden yalnızca hâlâ kaydı olmayan önekleri siler.
- Proje depolama kotası dolduysa yeni iş alınmaz; eski checkpoint'leri silin.

## Özet

- Bellek = ağırlıklar + gradyanlar + optimizer + aktivasyonlar + ek yük. LoRA gradyan ve optimizer kalemlerini, QLoRA ayrıca ağırlıkları küçültür; aktivasyonları batch, `max_seq_length` ve gradient checkpointing belirler.
- Platformun tahmini analitiktir; ölçüm tahmini yalnızca yükseltir (en fazla 1,6 kat); kullanılabilir bellek ayrık GPU'da %94, birleşik bellekte %75'tir.
- Eğitim şablonları `4bit-nf4`, `8bit`, `none` kabul eder; ilk ikisi CUDA ister. Mac'te quantization'sız LoRA kullanılır ve ağırlıklar fp32 yüklenir.
- DGX Spark'ta süreç başına CUDA tavanı, başlatma kapısı ve tek şerit, host kilitlenmesine karşı korumadır; açık çıkarım oturumu eğitimin payını düşürür.
- Ölçülemeyen değer uydurulmaz: `—` gördüğünüz yerde donanım o değeri bildirmiyordur.
