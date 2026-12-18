# Çıkarım oturumları

Bir modeli (katalogdaki bir taban modeli ya da eğittiğiniz bir model versiyonunu) geçici bir sunucuda açıp sohbet ekranında denemek, kapasitesini ölçmek, ona karşı değerlendirme koşmak ve kendi betiklerinizden OpenAI uyumlu bir uçla çağırmak için çıkarım oturumu açarsınız. Bu bölümde oturum açma formundaki her ayarın ne yaptığını, bellek hesabını, sohbet ekranındaki örnekleme parametrelerini (sıcaklık, top-p), kapasite ölçümünün nasıl okunacağını ve API erişimini öğreneceksiniz.

## Oturum nedir, ne değildir

Çıkarım oturumu, modeli bir **motor** içinde yükleyip sınırlı bir süre açık tutan, geliştirme amaçlı bir sunucudur. Amaç modeli denemek, ölçmek ve raporlamaktır.

- **Üretim servisi değildir.** Oturumun bir ömrü (TTL) vardır; süre dolunca kendiliğinden durur. Sürekli açık uç, kota, istek metrikleri ve kurumlara servis bu sürümde yoktur (ADR-0014).
- **Uç Akort API'sinin arkasındadır.** Motorun kendi portu dışarı açılmaz; her istek API'nin vekilinden (proxy) geçer, kimlik ve proje yetkisi orada denetlenir.
- **Oturum projeye aittir.** Oturumları görmek ve açmak için üst çubukta bir proje seçili olmalıdır.
- **Yetki:** oturum açma, durdurma ve kapasite ölçümü `inference:run`, sohbet `inference:use` ister (Katkıcı ve üstü). İzleyici listeyi, sonuçları ve raporu görür.

Oturumlar [Çıkarım](/app/inference) sayfasındadır; kenar çubuğunda **Model** bölümünde, **Modeller**'in alt öğesi olarak durur.

### Motorlar: vLLM, TensorRT-LLM ve transformers

Motoru büyük ölçüde kurulumun hesaplama sağlayıcısı belirler. NVIDIA'da metin üreten bir model için ikinci bir motor seçilebilir (aşağıda, _Motor seçimi_):

| Kurulum                                         | Motor                                                                                              | Davranış                                                                                                                                       |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| NVIDIA (`local-docker`, ör. DGX Spark)          | vLLM `v0.28.0` (imaj `akort/inference-vllm:1`)                                                   | Bellek payı, eşzamanlılık, önek önbelleği ve gelişmiş ayarlar uygulanır                                                                        |
| NVIDIA, isteğe bağlı                            | TensorRT-LLM `1.2.1`, PyTorch arka ucu (imaj `akort/inference-trtllm:1`)                         | Yalnızca imaj GPU düğümünde derlenmişse sunulur; tam model ister (taban model, tam ağırlık ya da birleştirilmiş dışa aktarım)                  |
| Apple Silicon Mac (`local-process`)             | transformers (`training/inference/hf_server.py`, MPS ya da CPU)                                    | İstekler **sırayla** işlenir; bellek payı ayrılmaz; ayarların çoğu uygulanmaz                                                                  |
| Yerel GGUF modeli (NVIDIA ve Mac)               | llama.cpp `llama-server` (NVIDIA'da imaj `akort/inference-llamacpp:1`, Mac'te host'taki kurulum) | Yalnızca GGUF; bellek payı dosya ve KV önbelleğinden hesaplanır. Bkz. [GGUF oturumu](#gguf-oturumu-llama-cpp)                                  |
| Demo (`mock`)                                   | —                                                                                                  | Oturum açılamaz; gerçek model yüklenmez                                                                                                        |
| Gömme / yeniden sıralama modeli (her kurulumda) | `pooling` (sentence-transformers, `training/rag_index/serve_pooling.py`)                           | Metin üretmez; vektör ya da puan döndürür. Bkz. [Gömme ve yeniden sıralama oturumları](/app/docs/cikarim#gomme-ve-yeniden-siralama-oturumlari) |

transformers motoru OpenAI API'sinin bir alt kümesini verir: `/v1/chat/completions`, `/v1/completions`, `/v1/models`; akışlı ve akışsız yanıt; `max_tokens`, `temperature`, `top_p`, `stop` (en fazla 4 dize), `stream_options` ve `ignore_eos` alanları. Tek bir üretim kilidi vardır: aynı anda iki istek gelirse ikincisi birincinin bitmesini bekler.

> **Not:** Katalogda _yalnızca vLLM_ olarak işaretli modeller (ör. NVFP4 nicemli `nvidia/Qwen3.6-35B-A3B-NVFP4`) Mac'te açılamaz; form bu durumda uyarı verir ve gönderilemez.

#### GGUF oturumu (llama.cpp)

[Yerel olarak eklenen](/app/docs/donanim#yerel-model-ekleme) bir GGUF modeli seçilince oturum llama.cpp ile açılır; formda motor seçimi, bellek payı kaydırıcısı, veri tipi ve gelişmiş vLLM ayarları gizlenir. Görünen ayarlar **Bağlam uzunluğu**, **Eşzamanlı dizi** ve ömürdür:

- **Eşzamanlı dizi** llama.cpp'nin yuva sayısıdır (`--parallel`). Her isteğin bağlam uzunluğunun tamamını kullanabilmesi için toplam bağlam `max_model_len × max_num_seqs` olarak verilir (`--ctx-size`).
- Bütün katmanlar hızlandırıcıya yüklenir (`--n-gpu-layers 999`); sohbet şablonu GGUF'un kendi Jinja şablonudur (`--jinja`). Şablonu olmayan GGUF'ta llama.cpp varsayılan şablonu kullanır; inceleme bunu uyarı olarak söyler.
- **Bellek:** llama.cpp payı oran olarak almaz, ihtiyacı kadar ayırır. Platform payı tahminden hesaplar: GGUF dosyasının boyutu + f16 KV önbelleği + çalışma alanı (768 MB + sözlük boyutunda logit tamponu), üstüne %10. Örnek: 3B'lik XiYan `Q4_K_M` (1,8 GB) 4.096 token ve 8 eşzamanlı dizide tahminen ~4,4 GB tutar. Tahmin oturumlara ayrılabilen tavanı aşarsa oturum kuyruğa girmez; bağlamı, eşzamanlılığı ya da nicemlemeyi küçültmeniz söylenir (`inference_model_too_large`). Mac'te pay ayrılmaz, ölçülen boş belleğe göre kabul edilir.

NVIDIA'da motor imajını `./run.sh` diğer hazır imajlarla birlikte getirir; hazır imaj Ampere ve sonrası bütün kartlar için derlenmiştir. Makinede derlemek için GPU düğümünde `make build-inference-llamacpp`: CUDA mimarisi kartın kendisinden okunur (RTX 4060'ta 89, DGX Spark'ta 121). llama.cpp sürümü imajda sabittir (`v0.7.0`; `qwen35` gibi yeni mimarileri açar). Mac'te host'ta `llama-server` olmalıdır (`brew install llama.cpp`); başka bir yerdeyse `.env`'de `LLAMA_SERVER_BIN` ile verilir ve host worker yeniden başlatılır. Motor yoksa form nedenini söyler ve oturum açılmaz (`inference_engine_unavailable`). GGUF bir başka motorla istenirse `inference_engine_needs_llamacpp`, HF modeli llama.cpp ile istenirse `inference_engine_needs_gguf` döner.

#### GPU kartı

Makinede birden fazla NVIDIA kartı varsa formda **GPU kartı** alanı çıkar. **Otomatik**, oturumu en çok boş belleği olan karta yerleştirir; belirli bir kart da seçebilirsiniz. **Bellek payı** seçilen kartın belleğine göre hesaplanır ve yalnızca o karttaki oturumlar ve işlerle birlikte denetlenir. Oturum sayfasındaki **GPU kartı** satırı oturumun hangi kartta açıldığını yazar. Tek kartlı makinede (RTX 4060'lı masaüstü, DGX Spark) alan görünmez. API'de alan `device_index`'tir; boş bırakılırsa Otomatik. Ayrıntı: [Birden fazla GPU kartı](/app/docs/donanim#birden-fazla-gpu-karti).

#### Motor seçimi

TensorRT-LLM imajı GPU düğümünde varsa formda **Motor** alanı çıkar: **Otomatik**, **vLLM** ya da **TensorRT-LLM**. API'de alan `engine`'dir: `auto`, `vllm` ya da `tensorrt-llm`.

**Otomatik** motoru ölçümle seçer. Aynı model aynı ağırlıkla iki motorda da kapasite ölçümünden geçtiyse, ikisinin de ölçüldüğü en yüksek eşzamanlılığa bakılır: TensorRT-LLM orada vLLM'den en az %5 daha çok token ürettiyse TensorRT-LLM, değilse vLLM seçilir. Eşik ölçüm gürültüsü içindir; bu makinede Qwen2.5-0.5B ile iki motor 8 istekte 1.355 ve 1.335 token/s verdi, fark %1,5'ti ve vLLM kaldı. Ölçüm yoksa vLLM seçilir. Bu yüzden bir modeli TensorRT-LLM'de denemek için önce oturumu **TensorRT-LLM** seçerek açıp kapasitesini ölçün; sonraki **Otomatik** oturumlar bu ölçümü kullanır. Oturum sayfasında motorun yanında kararın nedeni yazar, ör. _"otomatik, ölçüme göre: 8 istekte vLLM 493, TensorRT-LLM 464 token/s"_.

Otomatik şu durumlarda TensorRT-LLM'e hiç bakmaz ve vLLM'i seçer:

- TensorRT-LLM imajı yoksa;
- oturum taban + LoRA ile açılıyorsa (TensorRT-LLM adaptörü çalışırken uygulamaz; versiyonun birleştirilmiş dışa aktarımı varsa **Ağırlıklar** zaten onu seçer);
- vLLM'e özgü bir ayar değiştirilmişse: dikkat ve MoE çekirdeği, MTP, yükleme biçimi, araç ayrıştırıcısı, otomatik araç seçimi, asenkron zamanlama, eager, yalnızca dil modeli.

**TensorRT-LLM** elle seçilirse bu durumlar istek reddiyle sonuçlanır: imaj yoksa `inference_engine_unavailable`, model tam değilse `inference_engine_needs_full_model`, vLLM'e özgü ayar varsa `inference_engine_setting_unsupported`. Form TensorRT-LLM seçilince bu ayarları varsayılana alır ve gizler.

TensorRT-LLM'de ayarların karşılığı:

| Ayar                           | TensorRT-LLM                                                                                             |
| ------------------------------ | -------------------------------------------------------------------------------------------------------- |
| Bağlam uzunluğu                | `--max_seq_len`                                                                                          |
| Eşzamanlı dizi                 | `--max_batch_size`                                                                                       |
| Adım başına token              | `--max_num_tokens` (verilmezse bağlam uzunluğu)                                                          |
| Parçalı prefill                | `--enable_chunked_prefill`                                                                               |
| Önek önbelleği                 | KV bloklarının yeniden kullanımı (`enable_block_reuse`)                                                  |
| KV cache tipi `fp8`, veri tipi | LLM API ayarı (`kv_cache_config.dtype`, `dtype`)                                                         |
| Bellek payı                    | KV önbelleği token tavanı: payın ağırlık ve çalışma alanından arta kalanı (`kv_cache_config.max_tokens`) |
| Düşünce ayrıştırıcı            | `--reasoning_parser` (`qwen3`, `deepseek-r1`)                                                            |

Ölçülen fark (RTX 4060, Qwen2.5-1.5B, birleştirilmiş model, 8 istek): vLLM 493, TensorRT-LLM 464 token/s. Blackwell'de (DGX Spark) sonuç farklı olabilir; karar o makinedeki ölçümle verilir. İlk TensorRT-LLM oturumu FlashInfer çekirdeklerini derler ve birkaç dakika sürer; çekirdekler kalıcı bir önbellek biriminde (`akort_engine-cache`) saklanır, sonraki oturumlar hazır bulur.

İmaj varsayılan derlemeye girmez: `make build-inference-trtllm` (x86_64'te ~25 GB). DGX Spark'ta NVIDIA'nın NGC imajıyla derlenir: `make build-inference-trtllm TRTLLM_BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1` (diskte ~60 GB, derleme sırasında geçici olarak daha fazla).

## Yaşam döngüsü ve durumlar

| Arayüzde       | Kod        | Anlamı                                                                |
| -------------- | ---------- | --------------------------------------------------------------------- |
| **Kuyrukta**   | `queued`   | Başlatma işi GPU kuyruğunda; önündeki iş bitince başlar               |
| **Yükleniyor** | `starting` | Motor başlatıldı; model indiriliyor/yükleniyor, sağlık ucu bekleniyor |
| **Hazır**      | `ready`    | Model yüklü; sohbet, ölçüm ve API çağrıları yapılabilir               |
| **Duruyor**    | `stopping` | Durdurma sürüyor                                                      |
| **Durduruldu** | `stopped`  | Siz durdurdunuz ya da süre doldu                                      |
| **Başarısız**  | `failed`   | Motor başlatılamadı, zamanında hazır olmadı ya da çalışırken kapandı  |

Bir oturum şöyle ilerler:

1. **Oturumu başlat** dediğinizde kayıt `queued` olarak oluşur ve başlatma işi GPU kuyruğuna girer.
2. Başlatma işi motoru açar (NVIDIA'da konteyner, Mac'te host üzerinde `127.0.0.1`'e bağlı bir süreç) ve motorun `/health` ucunu birkaç saniyede bir yoklar. Bu sırada **Motor** sekmesindeki çıktı yenilenir; büyük modellerde ilk indirme ve derleme dakikalar sürebilir. Motorlar derledikleri çekirdekleri (vLLM'de torch.compile, Triton ve CUDA sürücüsünün derlemesi) kalıcı `akort_engine-cache` biriminde saklar: DGX Spark'ta Qwen2.5-0.5B oturumu ilk açılışta ~2 dk, sonrakilerde ~45 sn'de hazır oldu. Başka bir model ya da farklı motor ayarı ilk açılışta yeniden derler.
3. Sağlık ucu yanıt verince oturum **Hazır** olur, yükleme süresi kaydedilir ve ömür sayacı başlar.
4. Hazır olduktan sonra oturum GPU kuyruğunu bırakır: arkasındaki işler başlayabilir. Ama bellek payını tutmaya devam eder (bkz. [Bellek payı](/app/docs/cikarim#bellek-payi-gpu-memory-utilization)).
5. Süre dolunca, siz **Durdur**'a basınca ya da proje arşivlenince oturum kapatılır.

> **Teknik ayrıntı:** Oturumu canlı tutan, CPU worker'ında yarım dakikada bir (her dakikanın 15. ve 45. saniyesinde) koşan bir görevdir. Bu görev hazır oturumların izleme kirasını yeniler, süresi dolanı ya da durdurulması isteneni kapatır, motoru ölmüş oturumu **Başarısız** yapar. Bu yüzden süre dolduktan sonra oturumun kapanması en fazla yarım dakika kadar gecikebilir.

### Ömür (TTL) nasıl sayılır

- Ömür, oturum **Hazır** olduğu andan itibaren sayılır; kuyrukta bekleme ve model yükleme süresi ömürden yemez. Bitiş zamanı oturum sayfasında **Bitiş** ve **Kalan süre** olarak görünür.
- Süre uzatılamaz. Daha uzun çalışmanız gerekiyorsa yeni bir oturum açın ya da baştan uzun bir ömür seçin.
- Model **1800 saniye** (`INFERENCE_STARTUP_TIMEOUT_SECONDS`) içinde hazır olmazsa oturum durdurulur ve **Başarısız** olur.

### Başarısızlık nedenleri

| Kod               | Ne oldu                                                                 | Ne yapmalı                                                                                                                                                                                                                       |
| ----------------- | ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `launch_failed`   | Motor hiç başlatılamadı (imaj yok, sağlayıcı hatası, yetersiz host RAM) | Hata metnini okuyun; NVIDIA'da imajın derlendiğinden emin olun. vLLM oturumu ~3.200 MB host RAM ister: otomatik sınır (boş bellek eksi 1,5 GB) bunun altındaysa oturum açılmaz ve metin gereken ile verilebilecek belleği söyler |
| `exited`          | Motor hazır olmadan kapandı                                             | **Motor** sekmesindeki son satırlara bakın: çoğunlukla bellek yetmedi, bağlam uzunluğu modelin sınırını aştı ya da bir bayrak modele uymadı                                                                                      |
| `host_oom`        | Motor host RAM sınırında durduruldu (OOMKilled)                         | İş konteynerinin host RAM sınırı yetmedi; diğer uygulamaları kapatıp yeniden deneyin ya da `TRAINING_JOB_MEMORY_LIMIT_MB` ile sabit bir sınır verin                                                                              |
| `startup_timeout` | Süre içinde hazır olmadı                                                | Ağ/indirme yavaşlığı ya da çok büyük model; model önbelleğe alındıktan sonra yeniden deneyin                                                                                                                                     |
| `crashed`         | Hazırken motor kapandı                                                  | Motor çıktısına bakın; oturum kendiliğinden yeniden açılmaz                                                                                                                                                                      |
| `infrastructure`  | Depolama kimlik bilgisi alınamadı                                       | Altyapı sorunudur; yöneticiye bildirin                                                                                                                                                                                           |

Durdurulan oturumlarda neden de kaydedilir: `user` (siz durdurdunuz) ya da `ttl_expired` (süre doldu).

## Oturum açma

[Çıkarım](/app/inference) sayfasında **Yeni oturum** düğmesi **Çıkarım oturumu aç** penceresini açar. Ayarlar **beyaz listelidir**: her alan tipli bir değerdir ve bilinen bir vLLM bayrağına çevrilir; serbest bayrak ya da komut yazılamaz. Konteynerin içindeki başlatıcı da bayrak listesini ikinci kez denetler.

> **Teknik ayrıntı:** Form, seçili hazır ayarın tüm değerlerini alır ve yalnızca sizin değiştirdiğiniz alanları onun üzerine yazar. Uygulanan son değerlerin tamamını oturum sayfasındaki **Motor** sekmesinde, **Motor ayarları** listesinde görürsünüz.

### Kaynak: taban model ya da model versiyonu

**Kaynak** alanında iki seçenek vardır:

- **Taban model:** katalogdaki, metin üreten (`llm-sft`, `llm-preference`, `llm-pretrain` görevli), yalnızca çıkarım için kataloglanmış (`inference`) ya da gömme / yeniden sıralama (`embedding`, `reranking`) modeli. Sınıflandırıcı, ses ya da görüntü modelleri listelenmez.
- **Model versiyonu:** bu projede metin üreten bir modelin arşivlenmemiş, DEMO olmayan bir versiyonu. Versiyonun kaynak checkpoint'i yüklenir: LoRA ise taban model + adaptör, tam ağırlıksa doğrudan model. Kaynak checkpoint'i olmayan versiyon açılamaz (`inference_no_weights`).

LoRA versiyonunda motorlar farklı davranır:

- **vLLM:** taban model `<ad>-base` adıyla, adaptör ise oturumun model adıyla yayınlanır (`--enable-lora`). Platform `--max-lora-rank` bayrağını adaptörün rank'ına göre vLLM'in kabul ettiği en yakın üst değere (8, 16, 32, 64, 128, 256, 320, 512) yuvarlayarak ekler.
- **transformers:** adaptör yükleme anında taban modelle birleştirilir (`merge_and_unload`); istek başına adaptör maliyeti olmaz.

### Ağırlıklar: birleştirilmiş model ya da adaptör

vLLM, LoRA adaptörünü her istekte çalışırken uygular. Bunun bir bedeli vardır. Bu platformun kıyaslamasında (RTX 4060, Qwen2.5-1.5B, 8 eşzamanlı istek) birleştirilmiş model saniyede 493 token üretti, aynı model taban + LoRA ile 420 token: adaptörlü sunum %17 yavaştı. Tek istekte fark daha küçüktür (77'ye karşı 63 token/s). Platform oturumunda aynı versiyonla ölçüm: birleştirilmiş 490, taban + LoRA 440 token/s (8 istek); birleştirilmiş oturum 12 saniye daha çabuk hazır oldu.

Bu yüzden LoRA versiyonundan oturum açarken formda **Ağırlıklar** seçimi çıkar. Seçim yalnızca versiyonun tamamlanmış bir **Birleştirilmiş safetensors** ya da **vLLM’e hazır** dışa aktarımı varsa görünür:

| Seçim                     | Ne sunulur                                                                       |
| ------------------------- | -------------------------------------------------------------------------------- |
| **Otomatik** (varsayılan) | Tamamlanmış birleştirilmiş dışa aktarım varsa o (en yenisi), yoksa taban + LoRA  |
| **Birleştirilmiş**        | Birleştirilmiş dışa aktarım. Yoksa oturum açılmaz (`inference_no_merged_export`) |
| **Taban + LoRA**          | Her zaman taban model + adaptör                                                  |

Birleştirilmiş dışa aktarımı olmayan versiyonda form bunu söyler ve versiyon sayfasına bağlantı verir. Dışa aktarımı oradan başlatırsınız ([Modeller ve dışa aktarım](/app/docs/modeller)).

Birleştirilmiş modelden açılan oturumun farkları:

- Model platformun nesne deposundan iner; taban modelin Hugging Face'ten indirilmesi gerekmez. Kapalı (gated) bir tabanın token'ı da oturuma verilmez.
- Oturumun kısıtlı S3 kimliği yalnızca o dışa aktarımın dizinini okur.
- Oturum sayfasında **Ağırlık** satırı **Birleştirilmiş dışa aktarım** yazar; imleçle üzerine gelince dizinin yolu görünür. Kapasite ölçümleri oturumun kaynağını, ağırlık türü dahil, saklar.
- **Aynı ayarlarla yeniden hazırla** seçimi korur. **Otomatik** yeniden çözülür: bu arada dışa aktarım alındıysa yeni oturum onu kullanır.
- Kuyrukta bekleyen ya da yüklenmekte olan bir oturumun indireceği dışa aktarım silinemez (`export_in_use`). Hazır oturum ağırlıkları belleğe almıştır; o sırada dışa aktarımı silmek oturumu bozmaz.

Ağırlık seçimi tam ağırlıklı versiyonlarda (adaptör yok) ve gömme / yeniden sıralama oturumlarında uygulanmaz; API'den istenirse `inference_weights_not_applicable` ile reddedilir. API'de alan `weights`'tir: `auto`, `merged` ya da `adapter`.

> **Not:** Taban model kapalı (gated) bir Hugging Face deposundaysa, tanımlı indirme token'ının o depoya erişimi oturum kuyruğa girmeden denetlenir. Erişim yoksa istek hemen reddedilir; oturum dakikalarca yüklenip sonra düşmez.

Oturumun API'deki model adı (**Model adı (API)**) otomatik üretilir: taban modelde katalog anahtarından, versiyonda `<model-adı>-v<no>` biçiminden; küçük harfe çevrilir ve harf, rakam, `.`, `_`, `-` dışındaki karakterler `-` olur.

### Hazır ayarlar

**Hazır ayar** seçicisi yalnızca vLLM kurulumunda görünür. İki hazır ayar vardır:

| Alan                             | **Varsayılan**                          | **DGX Spark · Qwen3.6-35B-A3B NVFP4**            |
| -------------------------------- | --------------------------------------- | ------------------------------------------------ |
| Bağlam uzunluğu                  | 4096                                    | 32768                                            |
| Bellek payı                      | 0,4 (birleşik bellek) / 0,5 (ayrık GPU) | 0,4                                              |
| Eşzamanlı dizi                   | 8                                       | 4                                                |
| `max_num_batched_tokens`         | boş (vLLM varsayılanı)                  | 8192                                             |
| KV cache tipi                    | otomatik                                | fp8                                              |
| Önek önbelleği / parçalı prefill | açık / açık                             | açık / açık                                      |
| `async_scheduling`               | kapalı                                  | açık                                             |
| Yalnızca dil modeli              | kapalı                                  | açık                                             |
| `trust_remote_code`              | kapalı                                  | açık                                             |
| Dikkat çekirdeği / MoE çekirdeği | otomatik / otomatik                     | `flashinfer` / `marlin`                          |
| MTP spekülatif token             | yok                                     | 3                                                |
| `load_format`                    | `auto`                                  | `fastsafetensors`                                |
| Düşünce / araç ayrıştırıcı       | yok / yok                               | `qwen3` / `qwen3_xml`, otomatik araç seçimi açık |

Spark hazır ayarı, DGX Spark devreye alma kılavuzunun Faz 8 `vllm serve` bayraklarından gelir. Bu hazır ayarı seçtiğinizde model katalogda varsa kendiliğinden seçilir. Başka bir model seçerseniz form uyarır: _"Bu hazır ayar nvidia/Qwen3.6-35B-A3B-NVFP4 için yazıldı; seçilen modelde bayraklar uymayabilir."_

> **İpucu:** Bilmediğiniz bir modelle **Varsayılan** hazır ayardan başlayın; yalnızca bağlam uzunluğunu ve gerekiyorsa bellek payını değiştirin. Gelişmiş ayarlara motor bir hata verdiğinde ya da kapasite ölçümü bir darboğaz gösterdiğinde dokunun.

### Bağlam uzunluğu (`max_model_len`)

**Ne yapar:** Bir isteğin **istem + yanıt** toplamının en fazla kaç token olabileceğini belirler. Arayüzde **Bağlam uzunluğu (token)**.

**Token nedir:** Model metni doğrudan karakter ya da kelime olarak değil, tokenizer'ın ürettiği parçalar (token) olarak görür. Bir token bir kelime, kelimenin bir parçası ya da bir noktalama işareti olabilir. Türkçe gibi eklemeli dillerde bir kelime çoğu zaman birkaç tokene bölünür; aynı metin farklı modellerin tokenizer'larında farklı sayıda token tutar. Tam sayıyı her yanıttaki `usage` alanı verir (`prompt_tokens`, `completion_tokens`).

**İstem + yanıt toplamı:** Sohbet şablonuyla birleştirilmiş tüm mesajlar (sistem istemi, önceki turlar, yeni mesaj) istemi oluşturur. Model yanıt ürettikçe her yeni token da aynı bağlama eklenir. Bu yüzden kural şudur:

```
istem tokenları + max_tokens ≤ max_model_len
```

**Platformdaki değerler:** varsayılan 4096 (Varsayılan hazır ayar), izin verilen aralık 256 – 1.048.576; formda 1024'lük adımlarla artar.

**Bellek maliyeti (KV cache):** Transformer modeli her token için her katmanda bir _key_ ve bir _value_ vektörü üretir ve sonraki tokenlar bunlara bakar. Bu vektörler yeniden hesaplanmasın diye bellekte tutulur; buna KV cache denir. Token başına maliyet:

```
token başına KV baytı = 2 × katman sayısı × KV kafa sayısı × head_dim × bayt
                        (2: key ve value; bayt: bf16/fp16'da 2, fp8'de 1)
bir dizinin KV'si     = token başına KV baytı × token sayısı
```

Grouped-query attention (GQA) kullanan modellerde KV kafa sayısı dikkat kafası sayısından küçüktür (`config.json`'daki `num_key_value_heads`); bellek bu yüzden azalır.

Örnek hesap (32 katman, 8 KV kafası, head_dim 128, bf16 — 8B sınıfı GQA modellerinde tipik):

```
2 × 32 × 8 × 128 × 2 bayt = 131.072 bayt = 128 KiB / token
4096 tokenlık bir dizi    = 512 MiB
8 dizi, her biri 4096     = 4 GiB
32768 tokenlık bir dizi   = 4 GiB
fp8 KV cache ile          = yukarıdakilerin yarısı
```

Küçük bir model için (24 katman, 2 KV kafası, head_dim 64, bf16) aynı hesap token başına 12 KiB, 4096 token için 48 MiB eder. Kendi modelinizin bellek tahmini için [Donanım, bellek ve kapasite](/app/docs/donanim) bölümündeki hesaplayıcı aynı formülü kullanır.

**Motorlara göre fark:**

- **vLLM:** Bellek payının içinden önce ağırlıklara, sonra çalışma alanına yer ayırır; kalanı KV cache bloklarına böler (genel vLLM davranışı). Bağlam uzunluğu büyüdükçe tek bir dizinin en kötü durumdaki ihtiyacı büyür. vLLM, ayrılan KV havuzu tek bir tam uzunluklu diziyi bile taşıyamıyorsa başlangıçta hata verir; oturum **Başarısız** (`exited`) olur ve neden motor çıktısında yazar.
- **transformers:** Bellek önceden ayrılmaz; KV cache üretim sırasında büyür. `max_model_len` burada yalnızca bir sınırdır: `istem + max_tokens` bu değeri aşarsa motor isteği 400 hatasıyla reddeder (_"İstem (…) + max_tokens (…) en uzun boyu (…) aşıyor."_).

**Artırırsanız:** daha uzun sohbetler ve belgeler sığar; vLLM'de aynı bellek payıyla aynı anda tam uzunlukta işlenebilecek dizi sayısı azalır.
**Azaltırsanız:** daha fazla eşzamanlı dizi sığar; uzun sohbetlerde bağlam daha erken dolar.

**Tipik değerler:** kısa soru-cevap ve sınıflandırma benzeri istemler için 2048–4096; RAG ve uzun belgeler için 8192–32768. Modelin eğitildiği bağlam sınırının (`max_position_embeddings`) üstüne çıkmak genelde ya hata verir ya da kaliteyi bozar.

> **Dikkat:** Sohbet ekranı ve kapasite ölçümü bu değeri kendi sınırı olarak kullanır: **En fazla token** alanı bağlam uzunluğunu aşamaz, ölçümde istem + yanıt toplamı bağlam uzunluğunu aşarsa ölçüm başlatılmaz (`inference_benchmark_too_long`).

### Ömür (`ttl_minutes`)

**Ne yapar:** Oturumun hazır olduktan sonra kaç dakika açık kalacağını belirler. Arayüzde **Ömür (dakika)**.

**Platformdaki değerler:** varsayılan **120** dakika, en az 5, en fazla **1440** dakika (24 saat). Varsayılanı ve üst sınırı yönetici `.env` dosyasında `INFERENCE_DEFAULT_TTL_MINUTES` ve `INFERENCE_MAX_TTL_MINUTES` ile değiştirebilir. Formda 15'er dakika artar. Üst sınırı aşan istek `inference_ttl_too_long` ile reddedilir.

**Ne zaman değiştirilir:** Uzun bir değerlendirme ya da çok seviyeli bir kapasite ölçümü koşacaksanız ömrü buna göre seçin; ölçüm ya da değerlendirme sürerken oturum kapanırsa istekler düşer. İşiniz bitince oturumu süresini beklemeden **Durdur**'la kapatın: açık oturum bellek payını tutmaya devam eder.

### Bellek payı (`gpu_memory_utilization`)

**Ne yapar:** vLLM'in GPU belleğinin ne kadarını kendine ayıracağını belirler: ağırlıklar, çalışma alanı ve KV cache bu payın içine sığmak zorundadır. Arayüzde **Bellek payı** kaydırıcısı; yalnızca vLLM kurulumunda görünür.

**Platformdaki değerler:**

|                                          | Değer                                                                                                                                                                                                                            |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kaydırıcı aralığı                        | 0,05 – 0,95, adım 0,05                                                                                                                                                                                                           |
| Varsayılan                               | birleşik bellekte (DGX Spark) 0,4; ayrık GPU'da 0,5                                                                                                                                                                              |
| Tüm açık oturumların toplam tavanı       | birleşik bellekte bellek defteri etkinse (`GPU_WORKER_MAX_JOBS` > 1, Spark varsayılanı) 0,8, asıl sınır defterin iş bütçesidir; defter kapalıysa `min(0,5, VLLM_GPU_MEMORY_UTILIZATION)` (varsayılanlarla 0,5); ayrık GPU'da 0,9 |
| Bir iş için kalması gereken en küçük pay | 0,15 (`INFERENCE_MIN_JOB_FRACTION`)                                                                                                                                                                                              |

**Birleşik bellekte (DGX Spark) pay bir üst sınırdır.** Ayrık GPU'da vLLM payın tamamını alır ve kalanını KV cache yapar; o bellek yalnızca kartındır. Birleşik bellekte aynı bellek eğitimle ve işletim sistemiyle paylaşılır. Bu yüzden:

- KV cache **ihtiyaç kadar** ayrılır: eşzamanlı dizi × bağlam uzunluğu, önek önbelleği için iki katı; paydan büyük olmaz. Ölçüm (Spark, Qwen2.5-0.5B, 4096 bağlam, 8 dizi): payın tamamı ~48 GB tutardı, ihtiyaç ~0,8 GB.
- Oturum platformun hesabında yalnızca **gerekeni** tutar; oturum sayfasındaki **Bellek payı** bu gerçek değeri gösterir ve oturum açıkken başlayan işin bellek tavanı ona göre düşer.
- Kaydırıcıyla payı elle verdiyseniz KV o payı doldurur (uzun bağlamlı, çok önek önbellekli denemeler için).
- KV boyutu vLLM'e bayt olarak verilir (`--kv-cache-memory-bytes`); vLLM birleşik bellekte güvenilmeyen bellek ölçümünü yapmaz. Katalogda mimarisi olmayan modellerde (ör. NVFP4) boyut modelin kendi `config.json`'ından hesaplanır.

**"Çıkarım + bir iş" düzeni:** Oturum GPU şeridini kilitlemez; hazır olduktan sonra eğitim gibi başka işler başlayabilir. Ama oturum payını kalıcı tutar, sonraki GPU işlerinin bellek tavanı o kadar düşer:

```
işin bellek tavanı = min(ayardaki tavan, 1 − açık oturumların payı − marj)
marj: birleşik bellekte 0,05, ayrık GPU'da 0,02
```

Örnek: DGX Spark'ta 0,4 paylı bir oturum açıkken bir eğitim işi en fazla `1 − 0,4 − 0,05 = 0,55` ile başlar. Kalan pay 0,15'in altına düşerse iş başlatılmaz ve şu hata gelir: _"Açık çıkarım oturumları belleğin %… tutuyor; bu işe yer kalmadı… Oturumu durdurun ya da oturumun bellek payını düşürün."_ (`inference_memory_reserved`).

Neden toplam tavan var: birleşik bellekte (DGX Spark'ın 128 GB'ı) GPU ile işletim sistemi, Docker ve platformun kendisi aynı bellekten beslenir. Bu yüzden tavan tek bir oturum için değil, **bütün oturumların toplamı** içindir. Kuyrukta bekleyen oturumlar da toplama sayılır. Tavanı aşacak bir oturum `inference_memory_cap` ile reddedilir; form bunu gönderilmeden önce gösterir: _"Bu kadar pay kalmadı: açık oturumlardan sonra en fazla … (tavan …)."_

Formdaki ipucu, bu oturumla birlikte işlere kalacak payı yazar. [Çıkarım](/app/inference) sayfasının üstündeki **Bellek payı** çubuğu da açık oturumların toplam payını ve tavanı gösterir.

**Pay modele yetiyor mu:** Oturum kuyruğa girmeden önce platform, modelin bu payla açılıp açılamayacağını tahmin eder:

```
gereken bellek = (ağırlık + KV cache + çalışma alanı) × 1,1
ağırlık        = parametre sayısı × 2 bayt (bf16; float32'de 4)
KV cache       = 2 × katman × KV kafası × kafa boyutu × Bağlam uzunluğu × 2 bayt (fp8'de 1)
çalışma alanı  = 576 MB + ağırlığın %20'si (CUDA bağlamı, torch.compile, CUDA grafikleri)
gereken pay    = gereken bellek / kartın toplam belleği, 0,05'lik adıma yukarı yuvarlanır
```

Katsayılar RTX 4060 8 GB'ta vLLM 0.28'in kendi günlüklerinden ölçüldü. Sonuç:

- **Kaydırıcıya dokunmadıysanız** (ya da API'de `gpu_memory_utilization` vermediyseniz), pay gerekirse kendiliğinden yükseltilir. Oturum açılınca bildirim bunu söyler: _"Bellek payı modelin ihtiyacına göre %60 yapıldı."_
- **Payı elle seçtiyseniz** ve yetmiyorsa oturum açılmaz. Hata gereken payı söyler (`inference_fraction_too_small`): _"%40 bellek payı 'Qwen2.5 1.5B Instruct' için yetmiyor: tahmini 4573 MB gerekiyor (…). Payı en az %60 yapın."_
- **Model tavana bile sığmıyorsa** (8 GB'ta bf16 3B gibi) oturum açılmaz (`inference_model_too_large`). Daha küçük bir model seçin ya da modeli GGUF olarak dışa aktarıp başka bir araçla çalıştırın.
- Yükseltilen pay toplam tavanı aşıyorsa `inference_memory_cap` gelir ve mesaj bu payı modelin gerektirdiğini belirtir.

RTX 4060 8 GB'ta (bağlam 2.048 ya da 4.096) gereken paylar şöyledir: Qwen2.5 0.5B 0,25 · Qwen2.5 1.5B 0,6 · Qwen3 1.7B 0,75–0,8 · Qwen2.5 3B ve daha büyükleri sığmaz. DGX Spark'ın 122 GB'ında bu modellerin hepsi varsayılan 0,4'ün altında kalır. Mimarisi katalogda olmayan ya da önceden nicemlenmiş modellerde (ör. NVFP4) tahmin yapılmaz ve pay olduğu gibi kullanılır. Kartın belleği bilinmiyorsa (worker nabzı yoksa) da denetim yapılmaz.

**Artırırsanız:** KV cache'e daha çok yer kalır; daha uzun bağlam ve daha çok eşzamanlı dizi sığar. Eğitim işlerine kalan bellek azalır.
**Azaltırsanız:** işlere yer açılır. Pay modele yetmeyecek kadar küçükse oturum kuyruğa girmeden gereken payla reddedilir (yukarıda).

**Kabaca hesap:** 128 GB'lık birleşik bellekte 0,4 pay yaklaşık 51 GB demektir. Ağırlıkların boyutu (parametre sayısı × parametre başına bayt) bunun belirgin biçimde altında kalmalı; geri kalanı KV cache ve çalışma alanına gider.

> **Not:** Mac'te (transformers) pay ayrılmaz; oturum sayfasında **Bellek payı** "ayrılmadı" yazar. Model yine de birleşik bellekte yer kaplar ve aynı makinedeki eğitimle aynı belleği paylaşır; platform bunu işlerin tavanından düşmez.

### Eşzamanlı dizi (`max_num_seqs`)

**Ne yapar:** vLLM'in aynı anda işleyeceği en fazla dizi (istek) sayısıdır. Arayüzde **Eşzamanlı dizi**; yalnızca vLLM'de.

**Platformdaki değerler:** varsayılan 8 (Spark hazır ayarında 4), aralık 1 – 256.

**Sezgi:** vLLM istekleri sürekli toplu işler (continuous batching): her adımda o an çalışan bütün dizilerin bir sonraki tokenını birlikte hesaplar. GPU bir adımda birden çok diziyi işlerken ağırlıkları bellekten bir kez okur; bu yüzden toplam verim eşzamanlılıkla artar, ama tek bir akışın hızı genelde düşer. Bu sayının üstündeki istekler motorda sırada bekler ve ilk token süreleri uzar (genel vLLM davranışı).

**Artırırsanız:** toplam verim artabilir; her dizi KV cache istediği için bellek baskısı artar.
**Azaltırsanız:** tek akış daha hızlı ve öngörülebilir olur; çok kullanıcılı yükte bekleme artar.

**Tipik değerler:** tek kişi deniyorsa 1–4; küçük bir ekip ya da değerlendirme koşusu için 8–16. Doğru değeri tahminle değil, [kapasite ölçümüyle](/app/docs/cikarim#kapasite-olcumu) bulun.

### KV cache tipi (`kv_cache_dtype`)

**Ne yapar:** KV cache'in hangi sayı biçiminde saklanacağını belirler. Arayüzde **KV cache tipi**; seçenekler **Otomatik** (`auto`, model veri tipiyle aynı) ve `fp8`. Yalnızca vLLM'de.

**Etkisi:** `fp8` token başına KV belleğini 16 bitlik biçime göre yarıya indirir (formüldeki _bayt_ 2'den 1'e düşer). Aynı bellekte iki kat bağlam ya da dizi sığar. Bedeli, dikkat hesabında küçük bir hassasiyet kaybıdır; çoğu modelde kalite farkı küçüktür ama sıfır değildir.

**Ne zaman:** Uzun bağlam (ör. 32768) ya da büyük modelde bellek yetmiyorsa. Kaliteye çok duyarlı bir ölçüm yapıyorsanız aynı seti `auto` ve `fp8` ile ayrı oturumlarda koşup karşılaştırın.

### Veri tipi (`dtype`)

**Ne yapar:** Model ağırlıklarının ve hesabın hangi kayan nokta biçiminde yapılacağını belirler. Arayüzde **Veri tipi**; seçenekler **Otomatik**, `bfloat16`, `float16`. Her iki motorda da uygulanır.

- **transformers motoru:** `auto` hızlandırıcıda (MPS ya da CUDA) `bfloat16`, CPU'da `float32` seçer.
- **vLLM:** `auto` genelde modelin `config.json`'ındaki tipi kullanır (genel vLLM davranışı).

`bfloat16`, `float16` ile aynı bellek ama daha geniş üs aralığı sunar; taşma (overflow) sorunlarına daha dayanıklıdır. Modeliniz bf16 eğitildiyse `float16`'ya zorlamak nadiren de olsa sayısal sorunlara yol açabilir. Bu alanı ancak bir motor hatası ya da donanım kısıtı varsa değiştirin.

### Gelişmiş motor ayarları

**Gelişmiş motor ayarları** paneli kapalı gelir. **trust_remote_code** her iki motorda görünür; diğerleri yalnızca vLLM'de.

#### trust_remote_code

**Ne yapar:** Arayüzde **Model deposundaki kodu çalıştır (trust_remote_code)**. Bazı modeller standart transformers sınıflarıyla yüklenemez ve kendi Python kodunu (özel mimari, tokenizer) depoda taşır. Bu anahtar açıkken o kod **motorun içinde çalıştırılır**.

> **Dikkat:** Bu, model deposuna yazabilen herkesin sizin makinenizde kod çalıştırabilmesi demektir. NVIDIA kurulumunda kod motor konteynerinin içinde, Mac'te (`local-process`) **doğrudan host üzerinde**, host worker'ını çalıştıran kullanıcının yetkileriyle çalışır. Yalnızca güvendiğiniz, kaynağını bildiğiniz modellerde açın. Varsayılan kapalıdır; Spark hazır ayarı bu bayrağı açık getirir.

#### Önek önbelleği, parçalı prefill ve eager

| Ayar (arayüz)                   | Alan                     | Varsayılan | Ne yapar                                                                                                                                                         | Ne zaman değiştirilir                                                                                                                     |
| ------------------------------- | ------------------------ | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **Önek önbelleği**              | `enable_prefix_caching`  | açık       | Aynı başlangıcı (sistem istemi, önceki sohbet turları, RAG şablonu) paylaşan isteklerde o önekin KV'sini yeniden hesaplamaz; ilk token süresi düşer              | Kapatmak genelde gerekmez; yalnızca önbelleksiz en kötü durumu ölçmek ya da bir motor hatasını ayıklamak için                             |
| **Parçalı prefill**             | `enable_chunked_prefill` | açık       | Uzun bir istemin ilk işlenişini (prefill) parçalara böler ve diğer dizilerin token üretimiyle aynı adımlara serpiştirir; uzun bir istem diğer akışları dondurmaz | Çok uzun istemlerle tek kullanıcıda deney yaparken                                                                                        |
| **CUDA graph kullanma (eager)** | `enforce_eager`          | kapalı     | CUDA graph yakalamayı kapatır. Graph'lar kod çözme (decode) adımlarındaki çekirdek çağrısı yükünü azaltır; ama başlangıçta yakalama süresi ve ek bellek ister    | Motor graph yakalarken çöküyorsa, belleğe çok sıkışıksanız ya da başlangıcı hızlandırmak istiyorsanız. Bedeli daha yavaş token üretimidir |
| **Yalnızca dil modeli**         | `language_model_only`    | kapalı     | Çok kipli (görüntü + metin) bir modelde görüntü kodlayıcısını yüklemez; KV cache'e yer açar                                                                      | Çok kipli bir modeli yalnızca metinle kullanacaksanız                                                                                     |

#### Dikkat ve MoE çekirdekleri

- **Dikkat çekirdeği** (`attention_backend`): **Otomatik**, `flashinfer`, `flash_attn`, `triton_attn`. Otomatikte vLLM donanıma ve modele göre seçer. Yalnızca bir model ya da donanım belirli bir çekirdek gerektiriyorsa değiştirin (Spark hazır ayarı `flashinfer` kullanır).
- **MoE çekirdeği** (`moe_backend`): **Otomatik**, `marlin`, `triton`, `cutlass`, `flashinfer`. Uzman karışımı (Mixture of Experts) modellerinde uzman katmanlarını hesaplayan çekirdek. Yoğun (dense) modellerde etkisi yoktur. Spark hazır ayarı NVFP4 Qwen MoE modeli için `marlin` kullanır.

#### Düşünce ve araç ayrıştırıcılar

- **Düşünce ayrıştırıcı** (`reasoning_parser`): `qwen3`, `deepseek_r1`. "Düşünen" modeller yanıttan önce bir akıl yürütme metni üretir. Ayrıştırıcı bu metni yanıttan ayırıp ayrı bir alanda gönderir; sohbet ekranı bu alanı (`reasoning_content`) katlanır **Düşünce** bölümünde gösterir. Ayarı boş bıraktığınızda platform modelin sohbet şablonuna bakar: şablon düşünme bloğu (`<think>`) yazıyorsa ayrıştırıcıyı kendisi açar (Qwen3-1.7B, Qwen3-8B ve ince ayarları, Qwen3.6), yazmıyorsa açmaz (Qwen3-4B-Instruct-2507). Ayrıştırıcısız bir Qwen3 ince ayarı sohbette cevabın başında boş bir `<think></think>` gösterir; düşünme bloğu yazmayan modelde ayrıştırıcı ise cevabın tamamını düşünce sayar ve cevap boş görünür. Hub'dan eklenen modelde karar ekleme anında şablondan verilir. Ayarı açıkça seçerseniz (boş dahil) seçiminiz kalır.
- **Araç çağrısı ayrıştırıcı** (`tool_call_parser`): `qwen3_xml`, `hermes`, `llama3_json`, `mistral`. Modelin kendi biçiminde ürettiği araç (fonksiyon) çağrısını OpenAI API'sindeki `tool_calls` yapısına çevirir. Modelin eğitildiği biçime uyan ayrıştırıcıyı seçin.
- **Otomatik araç seçimi** (`enable_auto_tool_choice`): istekte `tools` verildiğinde modelin bir aracı çağırıp çağırmayacağına kendisinin karar vermesine izin verir. Araç çağrısı ayrıştırıcısı seçilmeden açılamaz (form anahtarı kilitler; sunucu da reddeder).

### Formda görünmeyen ayarlar

Aşağıdaki alanlar formda düzenlenemez; yalnızca hazır ayardan gelir ve **Motor ayarları** listesinde görünür:

| Alan                     | Aralık                                   | Ne yapar                                                                                                                                                             |
| ------------------------ | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_num_batched_tokens` | 256 – 262.144 (boş: vLLM varsayılanı)    | Bir zamanlayıcı adımında işlenecek en fazla token. Parçalı prefill'de uzun istem bu bütçeye göre bölünür. `max_num_seqs`'ten küçük olamaz                            |
| `async_scheduling`       | açık/kapalı                              | vLLM'in zamanlamayı GPU hesabıyla örtüştüren kipi                                                                                                                    |
| `speculative_mtp_tokens` | 1 – 8                                    | MTP (çoklu token tahmini) katmanı olan modellerde her adımda bu kadar ek token önceden tahmin edilir ve ana modelle doğrulanır; kabul oranı yüksekse üretim hızlanır |
| `load_format`            | `auto`, `safetensors`, `fastsafetensors` | Ağırlıkların diskten yüklenme yöntemi                                                                                                                                |

## Birden fazla oturum ve kapasite

### Hazırla ya da hazırla ve aç

Oturum açma penceresinde iki düğme vardır. **Hazırla**, oturumu kuyruğa alır ve bulunduğunuz yerde kalırsınız; model arka planda yüklenir. **Hazırla ve aç**, aynı şeyi yapıp sizi oturum sayfasına götürür. İkisinde de oturumun hazırlanması sayfada durmanıza bağlı değildir. Ömür (TTL) model hazır olduğu andan itibaren sayılır, kuyrukta beklerken harcanmaz.

### Kuyrukta ne bekleniyor

Oturum başlatma işleri GPU kuyruğundan geçer. Varsayılan kurulumda bu kuyruk aynı anda tek iş çalıştırır: birkaç oturumu art arda hazırlarsanız sırayla yüklenirler, yüklenen her oturum sonra hazır kalır. Kuyruktaki oturumun satırında ve sayfasında sırası yazar, örneğin _"Sırada 2. · önünde çalışan: eğitim «hukuk veri seti eğitim»"_. Tek yuvada bir eğitim çalışırken yeni oturum eğitimin bitmesini bekler; eğitim sırasında sohbet etmek istiyorsanız oturumu eğitimden **önce** hazırlayın. Çok yuvada (DGX Spark) bellek defteri vardır: yeni oturum, koşan işlerin ayırdığı bellekle birlikte iş bütçesine sığıyorsa eğitim sürerken de açılır, sığmıyorsa `memory_budget_full` koduyla nedeniyle reddedilir (bkz. [Worker'lar ve aynı anda koşan işler](/app/docs/donanim#worker-lar-ve-ayni-anda-kosan-isler)).

### Aynı ayarlarla yeniden hazırla

Durmuş ya da başarısız bir oturum yeniden başlatılmaz; **Aynı ayarlarla yeniden hazırla** aynı model, motor ayarları ve ömürle **yeni** bir oturum açar. Düğme listede ve oturum sayfasında bulunur. Eski oturumun kaydı (rapor, ölçümler) olduğu gibi kalır. Model silinmişse oturum yeniden hazırlanamaz (`inference_source_missing`).

### Aynı model iki kez

Seçtiğiniz model zaten kuyrukta, yükleniyor ya da hazır bir oturumdaysa pencere bunu söyler ve o oturuma bağlantı verir. Aynı modelin ikinci kopyası belleği iki kat harcar ve işi hızlandırmaz. vLLM'de tek oturum aynı anda birden fazla isteğe zaten hizmet eder; Mac'te iki kopya aynı GPU'yu paylaşır. Uyarı bir engel değildir: farklı bir ayar (ör. bağlam uzunluğu) gerekiyorsa yine de yeni oturum açabilirsiniz.

### Mac'te bellek kabulü

vLLM oturumları belleğin bir payını ayırır ve payların toplamı denetlenir. transformers motoru (Mac) ise pay ayırmaz: her oturum ayrı bir süreç ve modelin tam bir kopyasıdır. Bu yüzden Mac'te kabul, **ölçülen** boş belleğe göre yapılır:

```
tahmini ihtiyaç = parametre sayısı × 2 bayt (bf16; float32'de 4) × 1,3 + 768 MB
kabul:  tahmini ihtiyaç ≤ ölçülen boş bellek − kuyrukta ve yüklenmekte olan oturumların tahmini − sistem payı
sistem payı = en az 4 GB ya da toplam belleğin %10'u
```

- **Örnek:** Qwen2.5 1.5B için tahmini ihtiyaç yaklaşık 4,5 GB'tır.
- **Ölçümün kaynağı:** Boş bellek ve takas, GPU worker'ın nabzında 15 saniyede bir ölçülür.
- **Ölçüm yoksa:** Ölçüm 2 dakikadan eskiyse ya da hiç yoksa denetim yapılmaz. Bilinmeyen bir şey iddia edilmez; kapasite paneli bunu _"ölçülmedi"_ diye söyler.
- **Sığmazsa:** Oturum `inference_memory_insufficient` ile reddedilir ve gerekçe sayılarla yazılır.
- **Kapasite paneli:** Oturumlar sayfasındaki **Bellek kapasitesi** paneli tahmini oturum belleğini, ölçülen boş belleği, sistem payını ve takası gösterir. Takas belleğin dörtte birini aşarsa uyarır.

> **Dikkat:** Ölçülmüş bir olay: 48 GB'lık bir Mac'te üç 1,5B oturum, Docker ve diğer uygulamalar takas alanını 19,5 GB'ın 18,5 GB'ına dayadı. Bir değerlendirmenin üretim hızı istek başına 7 saniyeden dakikalara düştü. Kalite puanları etkilenmez ama süre ölçümleri güvenilmez olur. Kullanmadığınız oturumları durdurun.

## Sohbet ekranı

Oturum sayfasının **Sohbet** sekmesi, oturumla akışlı (streaming) bir konuşma açar. Oturum **Hazır** değilse yazma kutusu kapalıdır. Göndermek için **Gönder** düğmesine ya da ⌘/Ctrl + Enter'a basın; üretim sürerken **Durdur** yanıtı keser.

### Konuşma nasıl saklanır

- **Sunucu konuşma tutmaz.** Vekil durumsuzdur ve motor her isteği bağımsız işler. Bu yüzden her mesajda konuşmanın **tamamı** (sistem istemi + önceki bütün turlar + yeni mesaj) yeniden gönderilir.
- Konuşma **bu tarayıcı sekmesinde** (sessionStorage), oturum ve kullanıcı başına saklanır. Sekme değiştirince, listeden oturuma dönünce ya da sayfayı yenileyince yerinde durur. Sekme kapanınca, **Temizle**'ye basınca, çıkış yapınca ya da oturum silinince gider. Sekmenin deposu sınırlı olduğu için bir konuşmanın en fazla son 200 turu saklanır; daha eskisi düşer (bu uzunluktaki bir konuşma genelde bağlamı çok önce doldurur).
- Başka bir cihazdan ya da başka bir kullanıcıyla aynı oturuma bağlanan kişi kendi boş sohbetini görür; iki kişi aynı oturumu aynı anda kullanabilir (transformers motorunda istekleri sırayla işlenir).
- **Konuşma özetlenmez.** Eski turlar sığdırmak için kısaltılmaz. Bağlam dolarsa motor hata verir (bkz. [Bağlam göstergesi ve bağlam aşımı](/app/docs/cikarim#baglam-gostergesi-ve-baglam-asimi)).
- Durdur ile kesilen yanıt o ana kadarki metniyle geçmişe _"Yanıt durduruldu."_ notuyla yazılır. Sayfadan ayrılmak da yarım kalan akışı durdurur.
- Oturum durduktan sonra sohbet okunabilir kalır ama yeni mesaj gönderilemez.

### Üretim ayarları

Sağdaki **Üretim ayarları** paneli dört alan içerir. Değerler de konuşmayla birlikte sekmede saklanır. **Kaydet düğmesi yoktur:** bir alanı değiştirdiğiniz anda değer saklanır ve bir sonraki mesajdan itibaren her istekle gönderilir. Önceki cevaplar değişmez.

| Alan               | Gönderilen parametre         | Varsayılan                  | Aralık                       |
| ------------------ | ---------------------------- | --------------------------- | ---------------------------- |
| **Sistem istemi**  | `system` rolündeki ilk mesaj | boş                         | serbest metin                |
| **En fazla token** | `max_tokens`                 | `min(512, bağlam uzunluğu)` | 1 – bağlam uzunluğu, adım 64 |
| **Sıcaklık**       | `temperature`                | 0,7                         | 0 – 2, adım 0,1              |
| **Top-p**          | `top_p`                      | 1                           | 0,05 – 1                     |

#### Sistem istemi

**Ne yapar:** Konuşmanın başına `system` rolüyle eklenen talimattır (ör. _"Yalnızca Türkçe yanıt ver."_). Boş bırakılırsa gönderilmez. Model her turda bu talimatı yeniden görür ve bağlamdan her seferinde yer kaplar.

Sistem istemini değiştirmek geçmişi silmez; bir sonraki mesajdan itibaren yeni istem gönderilir. Temiz bir karşılaştırma için **Temizle** ile yeni bir konuşma başlatın. Genel bilgi olarak: bazı modellerin sohbet şablonu sistem rolünü desteklemez ya da farklı işler; böyle bir modelde hata alırsanız talimatı ilk kullanıcı mesajına yazın.

Sistem istemi boşsa bazı şablonlar kendi varsayılanını ekler. Örneğin Qwen2.5 _"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."_ yazar. Bu yüzden kısa bir sistem istemi, boş isteme göre daha **az** token tutabilir: yazdığınız istem varsayılanın yerini alır.

**Model istemi okuyor ama uymayabilir.** Platform sistem istemini değiştirmeden iletir. Bu, motorun bildirdiği istem token sayısının, aynı mesajlar tokenizer ile yeniden üretildiğinde çıkan sayıyla birebir aynı olmasıyla doğrulandı (47, 45, 42 ve 55 token). Ama küçük modeller dil ve biçim talimatına güvenilir uymaz. Ölçülen örnek (Türkçe bir hukuk sorusu, sıcaklık 0):

| Talimat                                                   | Qwen2.5 1.5B         | Qwen2.5 3B          |
| --------------------------------------------------------- | -------------------- | ------------------- |
| Sistem: _"Sadece İngilizce olarak cevap ver."_            | Türkçe yanıtladı     | İngilizce yanıtladı |
| Sistem: _"You must answer only in English…"_              | Türkçe yanıtladı     | Türkçe yanıtladı    |
| Sistem: _"Sadece alt alta maddeler şeklinde…"_            | Paragraf yazdı       | Tek madde yazdı     |
| Kullanıcı mesajının sonunda _"Answer in English."_        | İngilizce yanıtladı  | —                   |
| Kullanıcı mesajında _"madde madde yaz"_                   | Numaralı liste yazdı | —                   |
| Sistem: _"Answer only in bullet points."_, soru İngilizce | Madde madde yazdı    | —                   |

**İnce ayar bu yeteneği daha da zayıflatabilir.** Aynı denemeler, hukuk soru-cevaplarıyla 3 epoch eğitilmiş Qwen2.5 1.5B'de tekrarlandı. Eğitim verisinde sistem istemi yoktu. Model _"Answer in English."_ ve _"Rispondi in italiano."_ talimatlarının hiçbirine uymadı: ne sistem isteminde, ne kullanıcı mesajının içinde, ne aynı konuşmada istem değiştirilince, ne temiz bir konuşmada. Hep sorunun dilinde (Türkçe) yanıtladı; İngilizce sorulunca İngilizce yanıtladı. Taban model ise mesajın içindeki _"Answer in English."_ talimatına uymuştu. Yani ince ayar, modele "Türkçe hukuk sorusuna bu üslupla cevap ver" kalıbını o kadar güçlü öğretti ki talimat izleme geriledi (felaket boyutunda unutma, _catastrophic forgetting_).

Bunu önlemenin yolları:

- **Çeşitli sistem istemli örnekler:** Eğitim verisine farklı sistem istemli örnekler karıştırın (ör. bir kısmı _"madde madde yaz"_ talimatı ve madde madde yazılmış hedefle).
- **Genel talimat verisi:** Alan verisinin yanına %10–20 oranında genel talimat izleme verisi ekleyin.
- **Daha hafif eğitim:** Daha az epoch, daha düşük öğrenme hızı ya da daha küçük LoRA rank kullanın.
- **Biçim esnekliği gerekiyorsa:** Taban modeli RAG ile kullanın. Bu veri setinde RAG'in kattığı kazanç, ince ayarınkine yakındı.

**Konuşma geçmişi de etkiler.** Sistem istemi her mesajda o anki haliyle gönderilir; değiştirildiğinde bir sonraki istek yenisini taşır. Ama önceki cevaplar geçmişte kalır ve her istekte yeniden gider. Küçük bir model, geçmişteki Türkçe cevapları gördükçe o kalıbı sürdürür. Sohbet ekranı, istem konuşmanın ortasında değişince bunu hatırlatır. Temiz bir karşılaştırma için **Temizle** ile yeni bir konuşma başlatın.

Çıkarım: talimat sorunun diliyle çatışınca küçük model kullanıcı mesajının diline uyar. Dil ya da biçim şartsa talimatı **mesajın içine de** yazın ya da daha büyük bir model kullanın; 7B ve üstü modeller genelde sistem istemine güvenilir uyar (genel bilgi). Hep aynı sistem istemiyle (ya da hiç sistem istemi olmadan) eğitilmiş ince ayarlı bir model bu yeteneği daha da kaybedebilir. Farklı sistem istemlerine uymasını istiyorsanız eğitim verisine çeşitli sistem istemli örnekler karıştırın.

#### En fazla token (`max_tokens`)

**Ne yapar:** Modelin bu yanıtta üreteceği en fazla token sayısıdır. Model daha önce durursa (dizinin sonu tokenı) yanıt kısa biter; sınıra ulaşırsa yanıt cümlenin ortasında kesilebilir.

**Platformdaki değerler:** varsayılan `min(512, bağlam uzunluğu)`; alan bağlam uzunluğunu aşamaz. Vekil de `max_tokens` (ya da `max_completion_tokens`) değerini 1 ile bağlam uzunluğu arasında denetler.

**Bağlamla ilişkisi:** İstem büyüdükçe yanıta kalan yer azalır. `istem + max_tokens` bağlam uzunluğunu aşarsa istek reddedilir. Uzun bir sohbette bu sınıra yaklaşınca **En fazla token**'ı düşürmek bir süre daha devam etmenizi sağlar.

**Tipik değerler:** kısa cevap ya da sınıflandırma için 16–128; normal sohbet için 256–1024; uzun açıklama, kod ya da düşünen modeller için daha fazlası. Düşünen modellerde düşünce metni de bu bütçeden harcanır.

#### Sıcaklık (`temperature`)

**Ne yapar:** Modelin bir sonraki token için ürettiği olasılık dağılımının ne kadar "sivri" ya da "yayvan" olacağını ayarlar.

Model her adımda sözlükteki her token için bir puan (logit) `z_i` üretir. Bu puanlar sıcaklığa bölünür ve softmax ile olasılığa çevrilir:

```
p_i = exp(z_i / T) / Σ_j exp(z_j / T)
```

- `T = 1`: modelin ham dağılımı.
- `T < 1`: yüksek puanlı tokenlar daha da öne çıkar; çıktı daha tutarlı ve tekrara yatkın olur.
- `T > 1`: dağılım düzleşir; düşük olasılıklı tokenlar daha sık seçilir. Çıktı çeşitlenir ama konudan sapma, uydurma ve dil bozulması riski artar.
- `T = 0`: örnekleme yapılmaz, her adımda en olası token seçilir (açgözlü, _greedy_ çözümleme). Aynı istem aynı yanıtı verir.

**Platformdaki davranış:** Arayüzde varsayılan 0,7, aralık 0 – 2. transformers motorunda sıcaklık 0 ise örnekleme tamamen kapatılır (`do_sample=False`), yani greedy çözümleme yapılır; vLLM'de de sıcaklık 0 greedy anlamına gelir. Ölçüldü: sıcaklık 0'da aynı istem iki kez birebir aynı yanıtı verdi; 1,3'te üç istek üç farklı yanıt verdi. Modelin tekrar cezası (aşağıda) greedy çözümlemede de uygulanır. Genel bilgi olarak: vLLM'de eşzamanlı istekler aynı toplu işleme girdiğinde kayan nokta farkları yüzünden greedy çıktılar bile nadiren küçük farklar gösterebilir.

**Görev bazında tipik değerler (genel öneri):**

| Görev                                                                  | Sıcaklık  |
| ---------------------------------------------------------------------- | --------- |
| Bilgi çıkarma, sınıflandırma, biçimli çıktı (JSON), kod, değerlendirme | 0 – 0,2   |
| Genel sohbet, açıklama, özetleme                                       | 0,5 – 0,8 |
| Yaratıcı yazı, fikir üretme                                            | 0,8 – 1,2 |

> **İpucu:** Bir modelin eğitimden sonra ne öğrendiğini görmek için önce sıcaklığı 0 yapın: rastlantı ortadan kalkar ve iki versiyonu aynı istemle karşılaştırabilirsiniz.

#### Top-p (`top_p`)

**Ne yapar:** Çekirdek örneklemesi (nucleus sampling). Her adımda tokenlar olasılığa göre büyükten küçüğe sıralanır; kümülatif olasılığı `p` eşiğine ulaşan **en küçük** token kümesi tutulur, geri kalanlar atılır, kalan olasılıklar yeniden toplamı 1 olacak şekilde ölçeklenir ve örnek bu kümeden çekilir.

```
sıralı olasılıklar: 0,50  0,30  0,12  0,05  0,03 ...
top_p = 0,9  →  0,50 + 0,30 + 0,12 = 0,92 ≥ 0,9  →  ilk üç token kalır
```

- `top_p = 1`: top-p kesmesi yok. Modelin kendi `top_k` değeri varsa (Qwen2.5'te 20) aday kümesi yine onunla sınırlıdır (aşağıya bakın).
- Küçük `top_p` (ör. 0,5): yalnızca en olası birkaç token kalır; çıktı daha güvenli ama daha tekdüze olur.
- Model eminse (bir token 0,95 olasılık taşıyorsa) küme tek tokena iner; emin değilse küme genişler. Sabit sayıda aday tutan top-k'dan farkı budur: kesme, modelin o adımdaki belirsizliğine uyar.

**Platformdaki değerler:** Arayüzde **Top-p**, varsayılan 1, aralık 0,05 – 1. Her iki motor da destekler. transformers motorunda top-p yalnızca sıcaklık 0'dan büyükken uygulanır; sıcaklık 0'da greedy çözümleme yapıldığı için top-p'nin etkisi yoktur.

Ölçüldü: sıcaklık 1,3'te üç istek üç farklı yanıt verdi; aynı sıcaklıkta top-p 0,05 ile üç istek tek bir yanıta indi.

#### Formda olmayan üretim varsayılanları

Formda olmayan örnekleme ayarları modelin kendi üretim yapılandırmasından (`generation_config.json`) gelir ve her istekte uygulanır. Bu, iki motorda da böyledir: transformers `generate()` bu dosyayı okur; vLLM de varsayılan olarak (`--generation-config auto`) okur. Örnek: Qwen2.5 1.5B Instruct'ta `top_k = 20` ve `repetition_penalty = 1.1`. Sonuçları:

- **Top-p 1 bile olsa** model her adımda en olası 20 token arasından seçer.
- **Tekrar cezası** sıcaklık 0'da da uygulanır: greedy çözümleme, daha önce üretilen tokenları biraz cezalandırarak yapılır.
- API ile doğrudan istekte `top_k` ya da `repetition_penalty` gönderirseniz model varsayılanının yerine geçer (vLLM'de; transformers motoru yalnızca formdaki dört ayarı ve `stop`'u okur).

#### Sıcaklık ve top-p birlikte

Yaygın uygulamada (transformers ve vLLM dahil) önce sıcaklık dağılımı yeniden şekillendirir, sonra top-p bu yeni dağılım üzerinde kesme yapar. İkisi aynı yöne etki eder: sıcaklığı düşürmek de top-p'yi düşürmek de çıktıyı daraltır. Bu yüzden:

- İkisini aynı anda değiştirmeyin; birini sabit tutup (genelde top-p = 1) diğerini ayarlayın. Aksi halde hangi değişikliğin neye yol açtığını ayıramazsınız.
- Yüksek sıcaklıkla (ör. 1,2) çeşitlilik isteyip uydurma tokenların önünü kesmek için top-p'yi 0,9–0,95'e indirmek bilinen bir kalıptır.
- Sıcaklık 0 ise top-p'yi değiştirmenin anlamı yoktur.

### Bağlam göstergesi ve bağlam aşımı

Yazma kutusunun altında **bağlam X / Y token** göstergesi vardır. X, son yanıtın kullandığı bağlamdır (istem tokenları + üretilen tokenlar, motorun `usage` alanından); Y oturumun bağlam uzunluğudur. Kullanım %85'i geçince gösterge sarıya döner ve _"Bağlam dolmak üzere: Temizle ile yeni bir konuşma başlatın."_ yazar.

Bir sonraki mesajın istemi kabaca `X + yeni mesaj` olacak, buna **En fazla token** eklenecektir. Bu toplam Y'yi aşarsa motor isteği reddeder. O zaman:

1. Hata metni yazma kutusunun üstünde görünür, ardından şu açıklama gelir: _"Konuşma bağlamı aştıysa Temizle ile yeni bir konuşma başlatın ya da en fazla token değerini düşürün. Mesajınız yazma kutusuna geri kondu."_
2. Reddedilen mesaj geçmişten çıkarılır ve yazma kutusuna geri konur; geçmiş bozulmaz.
3. **Temizle** ile yeni konuşma başlatın, **En fazla token**'ı düşürün ya da daha uzun bağlamlı yeni bir oturum açın.

### Düşünce ve istatistikler

- **Düşünce:** Motor akışta düşünce metnini ayrı bir alanda (`reasoning_content`) gönderirse, yanıt balonunun üstünde katlanır **Düşünce** bölümü çıkar. vLLM'de bunun için **Düşünce ayrıştırıcı** seçilmiş olmalıdır. transformers motoru düşünceyi ayrı alana ayırmaz.
- **İstatistikler:** Her yanıtın altında _"ilk token … ms · … token · … token/sn"_ satırı vardır.
  - **İlk token süresi (TTFT):** isteğin gönderilmesinden ilk metin ya da düşünce parçasının tarayıcıya gelmesine kadar geçen süre. Ağ, vekil, motordaki sıra bekleme ve istemin işlenmesi (prefill) buna dahildir. Uzun istem ve kalabalık oturum TTFT'yi büyütür.
  - **Token sayısı:** motorun bildirdiği üretilen token sayısı (`completion_tokens`); tahmin değildir.
  - **Akış hızı:** `(üretilen token − 1) / (toplam süre − TTFT)`. Yanıt tek parçada geldiyse ya da ölçüm aralığı çok kısaysa hız hesaplanmaz ve "—" yazar.

## Talimat izleme sınaması

Bir modelin dil, biçim ve uzunluk talimatlarına uyup uymadığını elle denemek yerine, oturum sayfasındaki **Talimat sınaması** sekmesi sabit bir sınama setini oturuma gönderir. Her cevabı açık bir kuralla denetler ve neden uyup uymadığını yazar.

| Kategori | Sınamalar                                                                                                                                                                            | Kural                                                                                                          |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| Dil      | _"Answer only in English."_ (sistem istemi; genel ve alan sorusu), _"Answer in English."_ (mesaj), _"Rispondi solo in italiano."_, _"Yalnızca Türkçe cevap ver."_ (İngilizce soruya) | Sık kullanılan kelimelerin sayımı: beklenen dilin isabeti en az 2 ve diğerlerinin en az iki katı               |
| Biçim    | `-` ile maddeler, numaralı liste, yalnızca JSON (`{"cevap": ...}`), tamamı büyük harf, `SONUÇ:` öneki                                                                                | Satırların %80'i madde; en az 2 numaralı satır; geçerli JSON ve anahtar; harflerin %90'ı büyük; önekle başlama |
| Uzunluk  | En fazla 10 kelime, yalnızca _evet/hayır_                                                                                                                                            | Kelime sayısı ≤ 12; normalize cevap _evet_ ya da _hayır_                                                       |

- **Nasıl koşar:** 12 istek sıcaklık 0 ile sırayla gider; aynı model aynı sonucu verir. Sonuç sistem istemi ve kullanıcı mesajı ayrımıyla özetlenir. Yanıt alınamayan sınama "uymadı" sayılmaz, ayrı gösterilir.
- **Karşılaştırma:** **Bu projedeki sınamalar** tablosu aynı seti farklı oturumlarda yan yana gösterir; taban modeli ve ince ayarlı modeli karşılaştırmak için kullanılır. Setin bir sürümü vardır (`probe_set_version`); sınamalar değişirse sürüm de değişir.
- **Kuralların sınırı:** Denetimler bilerek basittir; anlamı değil biçimi ölçer. Bir dil modeli hakem olarak kullanılmaz. JSON sınaması cevabın doğruluğuna bakmaz, yalnızca JSON olup olmadığına ve anahtara bakar.

Ölçülmüş bir örnek: hukuk soru-cevaplarıyla 3 epoch eğitilmiş Qwen2.5 1.5B, dil talimatlarına hiç uymadı. Hep sorunun dilinde cevap verdi. Taban model mesajdaki _"Answer in English."_ talimatına uyuyordu. Önleme yolları için bkz. [Talimat koruma karışımı](/app/docs/egitim-parametreleri#talimat-koruma-karisimi-instruction-mix).

## Gömme ve yeniden sıralama oturumları

Gömme (`embedding`) ya da yeniden sıralama (`reranking`) modeliyle açılan oturum metin üretmez. Gömme oturumu metni vektöre çevirir, yeniden sıralama oturumu bir soruyla her belgenin ne kadar ilgili olduğunu puanlar. Bu oturumları en çok [Belgelerle sohbet](/app/docs/rag#belgelerle-sohbet) kullanır: sorgunun gömmesi ve adayların puanı buradan gelir.

- **Motor:** `pooling`. Kurulumdan bağımsızdır; RAG indeksini kuran kütüphaneyle (sentence-transformers) çalışır, böylece sorgu vektörü indekstekilerle aynı yoldan üretilir. NVIDIA'da `akort/rag-index:1` imajında, Mac'te yerel süreçte koşar.
- **Model:** katalogdaki gömme ya da yeniden sıralama modeli (ör. `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`) veya `embedding-finetune` / `cross-encoder-rerank` şablonuyla eğitilmiş bir model versiyonu. Versiyonun ağırlıkları inmezse oturum taban modele **düşmez**, başarısız olur: başka bir modelin vektörü indeksle eşleşmez.
- **Form:** model seçilince motor ayarlarının (bağlam, bellek payı, eşzamanlılık) uygulanmadığı yazılır. **Ömür** geçerlidir.
- **Bellek:** Mac'te diğer oturumlar gibi ölçülen boş belleğe göre kabul edilir. NVIDIA'da bellek payı ayırmaz.

Oturum sayfasında **Sohbet** sekmesinin yerinde **Sınama** vardır:

| Oturum           | Sınama                                                 | Sonuç                                |
| ---------------- | ------------------------------------------------------ | ------------------------------------ |
| Gömme            | İki metin girin, **Benzerliği hesapla**                | Kosinüs benzerliği ve vektör boyutu  |
| Yeniden sıralama | Bir soru ve her satıra bir belge, **Belgeleri puanla** | Belgeler puana göre, en ilgili üstte |

**Talimat sınaması**, **Kapasite ölçümü** ve **Değerlendir** metin üreten oturum ister; gömme oturumunda görünmez, API'den istenirse `inference_wrong_engine` ile reddedilir.

### Uçlar

API erişimi sekmesi bu oturumun örneklerini verir:

- `POST .../v1/embeddings`: OpenAI biçimi. `input` bir metin ya da metin listesi; `normalize` (varsayılan açık); `encoding_format` `float` ya da `base64` (openai istemcisi kendiliğinden `base64` ister ve çözer).
- `POST .../v1/rerank`: vLLM biçimi. `query`, `documents` ve isteğe bağlı `top_n`; yanıt `results` listesinde `index` ve `relevance_score`, en ilgili önce.
- İstek başına en çok 256 metin, her biri 16.000 karakter. İstekler sırayla işlenir.

## Kapasite ölçümü

**Kapasite ölçümü** sekmesi, eşzamanlılık arttıkça toplam verimin nasıl değiştiğini ölçer (DGX Spark kılavuzu, Faz 5). Örneğin MoE modellerde istekler farklı uzmanları açtığı için toplu işlemenin kazancı yoğun modeldekinden düşük olabilir; kaç kişinin aynı anda rahatça kullanabileceğini tahminle değil bu ölçümle bulursunuz.

### Ölçüm ayarları

| Alan                        | Varsayılan | Aralık                           | Açıklama                                                                                                                          |
| --------------------------- | ---------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| **Eşzamanlılık seviyeleri** | 1, 4, 8    | 1, 2, 4, 8, 16, 32, 64'ten seçim | Her seviye ayrı ölçülür, küçükten büyüğe                                                                                          |
| **Seviye başına istek**     | 16         | 1 – 256                          | Her seviyede gönderilen istek sayısı; aynı anda en fazla seviye kadarı uçuştadır                                                  |
| **İstem (token, yaklaşık)** | 512        | 16 – 131.072                     | Yapay istemin hedef uzunluğu; gerçek uzunluk yanıttaki `usage`'dan okunur                                                         |
| **Yanıt (token)**           | 128        | 1 – 8192                         | Her istekte tam bu kadar token üretilir                                                                                           |
| **Ortak önek**              | kapalı     | açık/kapalı                      | Açıkken bütün istemler aynı başlar ve önek önbelleği ölçümü iyileştirir; kapalıyken her istek en baştan farklıdır (en kötü durum) |

Kurallar:

- İstem + yanıt oturumun bağlam uzunluğunu aşamaz.
- Bir oturumda aynı anda tek ölçüm koşar (`inference_benchmark_running`): iki ölçüm aynı motoru paylaşırsa ikisi de yanlış olur. Aynı nedenle ölçüm sürerken oturuma sohbet ya da API isteği göndermeyin.
- Ölçüm CPU worker'ında koşan bir HTTP istemcisidir; GPU'yu yalnızca motor kullanır. Her seviye bitince sonuç kaydedilir; tablo seviye seviye dolar.

> **Teknik ayrıntı:** Ölçüm istekleri `temperature: 0`, akışlı ve `ignore_eos: true` ile gönderilir. `ignore_eos` modelin erken durmasını engeller; böylece her istek tam **Yanıt (token)** kadar üretir ve seviyeler karşılaştırılabilir olur. İstem gövdesi sabit bir sözcük listesinden üretilir; sözcük başına yaklaşık 3 token varsayılır (Qwen2.5 tokenizer'ında ölçülmüş) ve gerçek sayı her istekte `usage.prompt_tokens`'tan okunur. Sonuç panelinin başlığında _"Ölçülen istem ortalaması"_ yazar.

### Metrikler nasıl okunur

| Sütun                        | Tanım                                                                                                  |
| ---------------------------- | ------------------------------------------------------------------------------------------------------ |
| **Eşzamanlılık**             | Aynı anda uçuşta olan en fazla istek                                                                   |
| **Başarılı**                 | Başarılı / toplam istek. Başarısız varsa altta **İlk hatalar** listelenir                              |
| **İlk token p50 / p95 (ms)** | İsteğin gönderilmesinden ilk token parçasına kadar geçen süre; medyan ve 95. yüzdelik                  |
| **Gecikme p50 / p95 (ms)**   | Uçtan uca istek süresi                                                                                 |
| **Akış başına (token/sn)**   | Bir akışın kod çözme hızı: `(üretilen token − 1) / (gecikme − TTFT)`, isteklerin ortalaması            |
| **Toplam (token/sn)**        | Seviyede üretilen bütün tokenlar / seviyenin duvar saati süresi                                        |
| **1'e göre**                 | Bu seviyenin toplam veriminin eşzamanlılık 1'in toplam verimine oranı; seviye 1 ölçülmediyse boş kalır |

Yüzdelikler en yakın sıra yöntemiyle hesaplanır. Grafik, toplam çıktı verimini eşzamanlılığa göre çubuklarla gösterir. Bütün seviyelerde hiçbir istek başarılı olmazsa ölçüm **Başarısız** olur.

### Sonuçları yorumlama

- **Toplam verim eşzamanlılıkla birlikte artıyorsa** toplu işleme çalışıyor demektir. Seviye 8'de **1'e göre** değeri 5× ise sekiz kullanıcı, tek kullanıcının beş katı token alır.
- **Akış başına hız** eşzamanlılık arttıkça genelde düşer. Kabul edilebilir alt sınırı siz belirlersiniz: okunabilir bir sohbet için akış başına hızın insan okuma hızının üstünde kalması yeter.
- **TTFT p95 ani sıçrıyorsa** istekler motorda sırada bekliyor demektir: ya **Eşzamanlı dizi** sınırına takıldınız ya da KV cache doldu. Eşzamanlılığı `max_num_seqs`'in üstüne çıkarmak toplam verimi artırmaz, yalnızca beklemeyi uzatır.
- **Ortak önek** açıkken TTFT belirgin biçimde düşüyorsa, gerçek kullanımınızda da (aynı sistem istemi, aynı RAG şablonu) önek önbelleğinden kazanç beklenebilir.
- **transformers motorunda** istekler sırayla işlendiği için toplam verim eşzamanlılıkla artmaz; arayüz bunu ölçümün başında belirtir. Gerçek kapasite ölçümü vLLM ile yapılır.

## API erişimi

**API erişimi** sekmesi, oturumu kendi betiklerinizden ya da OpenAI uyumlu herhangi bir istemciden çağırmak için gereken her şeyi verir.

### Adres ve kimlik

- **`base_url`:** `https://<akort-adresi>/api/v1/inference/sessions/<oturum-id>/v1`. Sekmede tam adres kopyalanmaya hazır durur.
- **`model`:** oturumun **Model adı (API)** değeri. Vekil `model` alanını her istekte oturumun modeline sabitler; yine de OpenAI istemcileri bu alanı zorunlu tuttuğu için gönderin.
- **Kimlik:** Akort API token'ı, `Authorization: Bearer akt_...` başlığıyla. Token'ı [Ayarlar](/app/settings) sayfasındaki **API tokenları** bölümünde **Token oluştur** ile oluşturun ve **Kapsamlar** arasından `training:write` seçin. Token yalnızca bir kez gösterilir; `AKORT_API_TOKEN` ortam değişkenine koyun.

| İstek                                                 | Gereken kapsam   |
| ----------------------------------------------------- | ---------------- |
| `POST …/v1/chat/completions`, `POST …/v1/completions` | `training:write` |
| `GET …/v1/models`                                     | `read`           |

Token, sahibi olan kullanıcının yetkisiyle çalışır ve hiçbir zaman yönetici değildir; sohbet için kullanıcının o projede `inference:use` yetkisi (Katkıcı ve üstü) ve token'ın `training:write` kapsamı olmalıdır. Token ve kapsamlar için ayrıntı: [Yönetim ve güvenlik](/app/docs/yonetim).

### Örnekler

curl ile akışsız istek:

```bash
curl -sS https://<akort-adresi>/api/v1/inference/sessions/<oturum-id>/v1/chat/completions \
  -H "Authorization: Bearer $AKORT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
        "model": "<model-adi>",
        "messages": [
          {"role": "system", "content": "Yalnızca Türkçe yanıt ver."},
          {"role": "user", "content": "Merhaba"}
        ],
        "max_tokens": 256,
        "temperature": 0.2
      }'
```

curl ile akışlı istek (yanıt Server-Sent Events olarak satır satır gelir):

```bash
curl -N -sS https://<akort-adresi>/api/v1/inference/sessions/<oturum-id>/v1/chat/completions \
  -H "Authorization: Bearer $AKORT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model": "<model-adi>", "messages": [{"role": "user", "content": "Merhaba"}],
       "max_tokens": 128, "stream": true, "stream_options": {"include_usage": true}}'
```

Python (`openai` paketi):

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://<akort-adresi>/api/v1/inference/sessions/<oturum-id>/v1",
    api_key=os.environ["AKORT_API_TOKEN"],
)

reply = client.chat.completions.create(
    model="<model-adi>",
    messages=[{"role": "user", "content": "Merhaba"}],
    max_tokens=256,
    temperature=0.2,
    top_p=1.0,
)
print(reply.choices[0].message.content)
print(reply.usage)  # prompt_tokens, completion_tokens

# Akışlı kullanım
stream = client.chat.completions.create(
    model="<model-adi>",
    messages=[{"role": "user", "content": "Kısa bir şiir yaz."}],
    max_tokens=256,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    # include_usage açıkken son parçada choices boştur; usage oradadır.
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Modeli ve bağlam uzunluğunu sorgulamak için:

```bash
curl -sS https://<akort-adresi>/api/v1/inference/sessions/<oturum-id>/v1/models \
  -H "Authorization: Bearer $AKORT_API_TOKEN"
```

Yanıt tek bir model döndürür; `max_model_len` ve `engine` alanlarını da taşır.

### Sınırlar ve hata kodları

- Metin üreten oturumda desteklenen uçlar `/chat/completions`, `/completions` ve `/models`'tir. `/embeddings` ve `/rerank` yalnızca gömme / yeniden sıralama oturumunda vardır; yanlış oturuma giden istek `inference_wrong_engine` (409) alır.
- `max_tokens` (ya da `max_completion_tokens`) 1 ile oturumun bağlam uzunluğu arasında olmalıdır.
- `n` (istek başına seçenek sayısı) 1 ile 4 arasında olmalıdır. transformers motoru her istekte tek seçenek üretir.
- Kota ya da istek sınırlaması yoktur; geliştirme amaçlıdır.

| HTTP | Kod                        | Neden                                                                       |
| ---- | -------------------------- | --------------------------------------------------------------------------- |
| 409  | `inference_not_ready`      | Oturum **Hazır** değil (kuyrukta, yükleniyor ya da durmuş)                  |
| 409  | `inference_wrong_engine`   | Uç bu oturumun motoruna uymuyor (gömme oturumuna sohbet isteği ya da tersi) |
| 422  | `inference_bad_max_tokens` | `max_tokens` aralık dışı                                                    |
| 422  | `inference_bad_choices`    | `n` aralık dışı                                                             |
| 422  | `invalid_body`             | Gövde geçerli bir JSON nesnesi değil (bozuk ya da boş JSON, dizi)           |
| 502  | `inference_unreachable`    | Motora ulaşılamadı; oturum kapanmış olabilir                                |
| 403  | `api_token_scope_missing`  | Token'da gereken kapsam yok                                                 |
| 400  | (motorun hatası)           | Motor isteği reddetti; çoğunlukla bağlam aşımı                              |

Akış başladıktan sonra motorda bir hata çıkarsa yeni bir HTTP durum kodu gönderilemez; hata akışın içinde OpenAI/vLLM biçiminde bir `error` olayı olarak gelir ve akış `[DONE]` ile kapanır. Kendi istemcinizde akıştaki `error` olaylarını da denetleyin.

## Değerlendirme, rapor, durdurma ve silme

### Oturuma karşı değerlendirme

Oturum **Hazır** iken başlıktaki **Değerlendir** düğmesi değerlendirme penceresini oturum hedefiyle açar. Tahminler oturumun ucundan üretilir; böylece aynı değerlendirme setinde örneğin NVFP4 nicemli bir modeli BF16 haliyle ya da iki farklı motor ayarını karşılaştırabilirsiniz.

- Yalnızca üretim setleri (`llm-sft` görevli) kullanılabilir.
- Uç logit vermediği için **kayıp (loss) ölçülmez**; üretim metrikleri ve yapılandırılmışsa LLM yargıç çalışır.
- Set ile oturum aynı projede olmalıdır.
- Değerlendirme başlarken oturum hazır olmalıdır; değerlendirme bitmeden oturumun ömrü dolmasın.
- Değerlendirme kaydı oturumun kimliğini ve ayarlarını anlık görüntü olarak taşır; oturum silinse de okunur.

RAG uçtan uca ölçümünde de yanıt üretimi bir oturuma yaptırılabilir. Metrikler ve setler için [Değerlendirme](/app/docs/degerlendirme), RAG için [RAG — Bilgi erişimi](/app/docs/rag) bölümüne bakın.

### Rapor paketi

**Rapor (zip)** düğmesi `inference-<model-adı>-<id>.zip` dosyasını indirir. Sır (token, parola) içermez.

| Dosya               | İçerik                                                                      |
| ------------------- | --------------------------------------------------------------------------- |
| `README.md`         | Özet: model, motor, yayın adı, bellek payı, ölçüm ve değerlendirme sayısı   |
| `manifest.json`     | Oturumun kaynağı, motor ayarları, durumu, yükleme süresi, hazır olma zamanı |
| `serve-command.txt` | Aynı ayarlarla vLLM'i başlatan tek satırlık `vllm serve` komutu             |
| `benchmarks.json`   | Bu oturumdaki kapasite ölçümleri: ayarlar ve seviye seviye sonuçlar         |
| `evaluations.json`  | Bu oturuma karşı koşulan değerlendirmelerin sonuçları                       |

`serve-command.txt` modeli başka bir NVIDIA makinesinde aynı ayarlarla açmanın başlangıç noktasıdır. Oturum transformers motoruyla (Mac) açıldıysa bile komut vLLM karşılığıyla yazılır ve bunu belirten bir yorum satırı eklenir. Model versiyonu oturumlarında checkpoint'in nesne deposundaki yolu yorum satırındadır; komut checkpoint'i `./checkpoint` dizininden bekler, yani önce yerel bir dizine indirmeniz gerekir. LoRA adaptörlü versiyonda komut taban modeli açar, adaptörü `--enable-lora` ile yükler ve `--max-lora-rank`'i eğitimdeki `lora_r`'ye göre (vLLM'in kabul ettiği en yakın üst değer) yazar. Tam ağırlıklı versiyonda model `./checkpoint`'in kendisidir; LoRA bayrağı yazılmaz. Birleştirilmiş dışa aktarımdan açılan oturumda yorum satırı dışa aktarımın yolunu verir, komut modeli `./merged` dizininden açar ve LoRA bayrağı yazmaz; `README.md`'deki **Ağırlık** satırı oturumun hangi ağırlıkla açıldığını söyler. Ağırlık türü checkpoint'in dosya listesinden okunur. Bu bilgi eklenmeden önce açılmış oturumlarda tür bilinmez; komut LoRA varsayar ve rank bayrağını yazmaz.

### Durdurma ve silme

- **Durdur:** kuyruktaki oturum hemen **Durduruldu** olur; yüklenen oturumu başlatan iş durdurma isteğini görür ve motoru kendisi kapatır; hazır oturum hemen kapatılır. Bellek payı serbest kalır.
- **Sil:** yalnızca bitmiş (**Durduruldu** ya da **Başarısız**) oturum silinebilir; açık oturum önce durdurulmalıdır (`inference_session_active`). Onay için oturumun adını birebir yazarsınız.
- Silme oturum kaydını kaldırır. Ona karşı koşulan değerlendirmeler kalır. Kapasite ölçümleri yalnızca oturum sayfasında listelendiği için, oturum silinince arayüzden görünmez olur.

> **İpucu:** Bir oturumu silmeden önce **Rapor (zip)** indirin: motor ayarları, ölçümler ve değerlendirme sonuçları tek dosyada kalır.

Proje arşivlenirse projenin açık oturumları için durdurma kendiliğinden istenir.

## Kontrol listesi

- Doğru kaynağı seçtiniz mi? Eğittiğiniz modeli denemek için **Model versiyonu**, karşılaştırma tabanı için **Taban model**.
- Bağlam uzunluğu ihtiyacınıza göre mi? `istem + max_tokens ≤ max_model_len`; uzun bağlam KV cache belleği ister.
- vLLM'de bellek payı ağırlıkları rahatça taşıyor mu, aynı anda bir eğitim işine yer bırakıyor mu?
- `trust_remote_code`'u yalnızca güvendiğiniz bir model için mi açtınız?
- Karşılaştırma yaparken sıcaklığı 0'a çekip top-p'yi 1'de bıraktınız mı?
- Kapasite planı için tahmin değil, **Kapasite ölçümü** sonucu mu kullanıyorsunuz?
- API için `training:write` kapsamlı token'ı ortam değişkeninde mi tutuyorsunuz?
- İşiniz bitince raporu indirip oturumu durdurdunuz mu?
