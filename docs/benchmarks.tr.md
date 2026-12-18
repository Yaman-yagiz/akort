# Akort ile saf kütüphanelerin kıyaslaması

[English](benchmarks.md)

**Tarih:** 2026-10-13 · **Makine:** 8 GB'lık referans iş istasyonu (Arch Linux, RTX 4060 8 GB, Ada, sm_89; 15 GB RAM; masaüstü oturumu açık), [Test ortamları](test-environments.tr.md) sayfasında anlatılır · **Düzenek:** [`benchmarks/`](../benchmarks/README.md)

Soru: Bir AI mühendisinin aynı işi doğrudan kütüphanelerle (TRL, Unsloth, vLLM, TensorRT-LLM, transformers) yapmasına göre platform ne kazandırıyor, ne kaybettiriyor? Aynı veri, aynı tarif, aynı makine kullanıldı. Kalite platformdan bağımsız bir puanlayıcıyla ölçüldü.

**Başka donanımda.** Bu sayfadaki mutlak sayılar (saniye, saniyedeki token, megabayt) küçük bir tüketici kartına aittir ve sizin makinenizde farklı çıkar: bellek bant genişliği yüksek bir kart daha hızlı üretir, belleği büyük bir kart daha uzun dizilere yer açar. Taşınabilen şey karşılaştırmadır. Bütün kollar aynı makinede, aynı kütüphanelerle koştu; aralarındaki farklar (platform katmanının eklediği süre, LoRA adaptörünü birleştirilmiş model yerine sunmanın maliyeti, API vekilinin gecikmesi, kalite farkı) kartın ne yapabildiğini değil, Akort'un düz kütüphanelerin üstüne ne eklediğini gösterir. Kıyaslamanın bulduğu sorunların listesi her kurulum için geçerlidir. Kendi sayılarınız için düzeneği kendi makinenizde çalıştırın (aşağıda, *Tekrar etmek*).

Eğitim PyTorch üstünde Hugging Face transformers + PEFT ya da isteğe bağlı Unsloth ile yapılır. vLLM ve TensorRT-LLM eğitim değil sunum (çıkarım) motorlarıdır; kıyaslamada eğitilen modeli sunmak için ölçüldüler.

## Özet

| Konu | Sonuç |
|---|---|
| Kalite | Platformun eğittiği modeller düz TRL / Unsloth modelleriyle aynı: ROUGE-L farkları %95 güven aralığında sıfırı içeriyor. İnce ayar, tabana göre +0,08 ROUGE-L getiriyor ([+0,05, +0,11]) |
| Eğitim hızı | HF yolu: platform 649 s, düz TRL 691 s. Unsloth yolu: platform 546 s, düz Unsloth 524 s (%4 yavaş) |
| Eğitim belleği | Kıyaslama bir fark buldu ve düzeltildi: platform aynı eğitimde ~1,1 GB fazla VRAM kullanıyordu. Parçalı kayıpla işin payı 5,45 → 4,41 GB (düz TRL 4,20 GB) |
| Platformun ek süresi | Gönderimden bitişe 671 s; saf eğitim 649 s. Fark ~21 s (%3): kuyruk, konteyner açılışı, veri hazırlığı, kayıt, checkpoint yükleme, versiyon oluşturma |
| Sunum | Platform oturumu düz vLLM kadar hızlı (aynı motor, aynı ayar). API vekili ilk token'a ~20 ms ekliyor. LoRA'lı sunum, birleştirilmiş modele göre 8 eşzamanlı istekte %17 yavaş |
| TensorRT-LLM | Bu kartta, bu ayarlarla vLLM'den %6 yavaş (birleştirilmiş model, 8 istek: 464'e karşı 493 token/s). Kurulumu ağır: ~25 GB, çekirdek derlemesi için CUDA derleyicisi. Kıyaslamadan sonra isteğe bağlı bir oturum motoru olarak eklendi (aşağıda, *Motor seçimi*) |
| Düz transformers | Tek istekte vLLM'e yakın (65 token/s), eşzamanlılık olmadığı için toplam verim orada kalıyor; vLLM 8 istekte 493 |

## Yöntem

**Veri.** `atasoglu/databricks-dolly-15k-tr` (CC BY-SA 3.0). Bağlamı olan, cevabı bağlamdan çıkan kategorilerden (`closed_qa`, `information_extraction`, `summarization`) tohum 42 ile 2.500 satır, `messages` biçimi. Bölme platformun kendi işleviyle yapıldı (0,8/0,1/0,1, tohum 42): eğitim 2.032, doğrulama 246, test 222. Platformun hesapladığı `split_hash` düzeneğinkiyle aynı: iki taraf aynı satırları gördü.

**Tarif.** Platform işinin çözülmüş yapılandırması (varsayılanlar) düz betiklere birebir verildi: Qwen2.5-1.5B-Instruct, bf16 LoRA (r 16, α 32, `attention+mlp`), lr 2e-4 cosine, warmup 0,03, 1 epoch, batch 1 × birikim 8 (254 adım), 1.024 token, `paged_adamw_8bit`, 50 adımda bir değerlendirme, tohum 42. Dropout HF'de 0,05, Unsloth'ta 0.

**Kütüphaneler.** Düz kollar platformun kendi eğitim imajlarında koştu: transformers 5.17, peft 0.21.2, torch 2.6, trl 1.13 (TRL, platformun tercih imajından). Fark yalnızca platform katmanıdır. Model, ölçüme indirme süresi girmesin diye iki tarafın önbelleğine önceden indirildi. İki tarafa da 6 GB host RAM sınırı verildi (aşağıda, *Host RAM*).

**Kalite.** `benchmarks/score.py`: her adaptör aynı test kümesinde vLLM 0.28 ile açgözlü üretim (256 token), puanlar platformdan bağımsız kurallarla (kelime düzeyinde ROUGE-L F1, SQuAD tarzı kelime F1, tam eşleşme; Türkçe I/İ katlama, noktalama ayrı). Farklar 4.000 örneklemli eşleştirilmiş bootstrap ile. vLLM aynı modelde iki koşu arasında ±0,005 ROUGE-L oynuyor (toplu işleme belirlenimci değil); kollar arası farklar bu gürültüyle aynı büyüklükte.

**Sunum.** Yük, platformun kapasite ölçümüyle aynı protokol (`benchmarks/loadgen.py`, platformun istem üreticisi ve özetleyicisi): eşzamanlılık 1/4/8, seviye başına 16 istek, ~460 token istem, `ignore_eos` ile 128 token çıktı, token sayıları yanıttaki `usage`'dan. Motorlar aynı bellek payıyla: vLLM `--gpu-memory-utilization 0.6 --max-model-len 4096 --max-num-seqs 8`, TensorRT-LLM `--kv_cache_free_gpu_memory_fraction 0.4 --max_batch_size 8`.

## Eğitim

| Kol | Saf eğitim (s) | Gönderim → bitiş (s) | Eğitim kaybı | Doğrulama kaybı | VRAM payı (MB) | Host RAM tepe (MB) |
|---|---|---|---|---|---|---|
| Platform, HF (düzeltmeden önce) | 700,1 | 730,8 | 1,1910 | 1,1224 | ~6.075 | 2.327 |
| **Platform, HF** | **649,3** | **670,7** | 1,1908 | 1,1215 | **4.408** | 2.344 |
| Düz TRL | 690,8 | 722,2 (betik) | 1,1911 | 1,1218 | 4.196 | 2.045 |
| Platform, Unsloth | 545,9 | 590,6 | 1,1909 | 1,1215 | 3.964 | 2.941 |
| Düz Unsloth | 524,4 | 568,1 (betik) | 1,1990 | 1,1121 | 4.271 | — |

- VRAM payı, iş başlamadan önceki cihaz kullanımı (masaüstü ~870 MB) düşülmüş değerdir. Düz kollarda kısa bir koşuda saniyede bir örneklendi.
- Doğrulama kaybı eğrileri platformla düz TRL'de neredeyse aynıdır: 50. adımda 1,163 / 1,162, 150.'de 1,128 / 1,128, sonda 1,122 / 1,122.
- Düz Unsloth, istemi 1.024 token'ı dolduran tek örneği atmadı; veri 1.024 token farklıdır (871.140'a karşı 870.116).
- Platformun VRAM tahmini HF yolunda 5.117 MB (ölçülen payın %16 üstü), Unsloth'ta 5.190 MB.

**Host RAM.** Platformun otomatik iş sınırı, iş başlarken görülen boş bellek eksi 1,5 GB'tır. Masaüstü açıkken bu sınır bir koşuda 2.321 MB'a düştü ve HF eğitimi 4,5 dakika sonra OOMKilled oldu (tepe ihtiyaç ~2,35 GB). Ölçüm, iki tarafa eşit 6 GB sınırla tekrarlandı. Ön kontrol artık bu durumu iş başlamadan söyler (aşağıda).

## Kalite (bağımsız puanlayıcı, 222 test örneği)

| Model | ROUGE-L | Kelime F1 | Tam eşleşme | Ortalama çıktı (kelime) |
|---|---|---|---|---|
| Taban (eğitimsiz) | 0,241 | 0,282 | 0,005 | 59,9 |
| Platform, HF | 0,323 | 0,358 | 0,041 | 31,2 |
| Platform, Unsloth | 0,308 | 0,341 | 0,032 | 31,9 |
| Düz TRL | 0,318 | 0,350 | 0,036 | 32,3 |
| Düz Unsloth | 0,325 | 0,359 | 0,041 | 30,4 |

Referansların ortalaması 37,7 kelimedir.

| Fark (ROUGE-L) | Ortalama | %95 güven aralığı |
|---|---|---|
| Platform HF − düz TRL | +0,005 | [−0,005, +0,016] |
| Platform Unsloth − düz Unsloth | −0,017 | [−0,040, +0,004] |
| Platform HF, parçalı kayıp − eski kayıp | +0,002 | [−0,013, +0,018] |
| Platform HF − taban | +0,082 | [+0,054, +0,112] |

**Checkpoint seçimi.** Platform model versiyonunu varsayılan olarak en iyi doğrulama kaybına sahip checkpoint'ten alır: burada 200. adım (1,1211), son adımdan (254, 1,1215) yalnızca 0,0004 iyi. 200. adımın modelleri daha kısa yanıt üretti (27-28 kelime) ve ROUGE-L'leri 0,315 / 0,317 çıktı. Yukarıdaki tablo, düz betiklerle aynı olsun diye 254. adımı kullanır. Fark gürültü düzeyindedir.

**Platformun kendi değerlendirmesi** aynı test kümesinde (254. adım versiyonu, 1.024 token istem, 256 token üretim): tam eşleşme 0,0405 (bağımsız puanlayıcıyla aynı), doğrulama kaybı 1,169, perplexity 3,22. Ham ROUGE-L 0,270 çıktı: platform metni yalnızca boşluktan bölüyor, büyük/küçük harfe ve noktalamaya duyarlı ("Ankara." ile "ankara" eşleşmiyor). Değerlendirme sonuçlarına artık normalize ROUGE-L ve tam eşleşme de ayrı yazılır (aşağıda).

## Sunum

Ölçülen hız toplam çıktı token/s; ilk token süresi (TTFT) p50, ms.

| Motor | 1 istek | 4 istek | 8 istek | TTFT 1 / 8 | Hazır olma |
|---|---|---|---|---|---|
| Platform oturumu (vLLM + LoRA), platformun iç ölçümü | 67 | 247 | 444 | 61 / 314 | 87 s |
| Platform oturumu, API vekili üzerinden | 67 | 244 | 426 | 83 / 354 | |
| Düz vLLM + LoRA (aynı ayar) | 63 | 235 | 420 | 81 / 334 | 86 s |
| Düz vLLM, birleştirilmiş model | 77 | 274 | 493 | 52 / 255 | 68 s |
| TensorRT-LLM 1.2.1 (PyTorch arka ucu), birleştirilmiş model | 72 | 258 | 464 | 54 / 352 | 38 s (çekirdekler derlendikten sonra) |
| transformers `generate` (sunucu yok), birleştirilmiş model | 65 | — | — | 55 / — | |

- Platform oturumu ile düz vLLM aynı motordur; fark ölçüm gürültüsü ve Docker port yönlendirmesidir.
- API vekili (kimlik doğrulama, yetki, oturum kaydı) ilk token'a ~20 ms ekler, 8 istekte verimi ~%4 düşürür.
- LoRA'yı çalışırken uygulamanın maliyeti 8 istekte %17'dir. Platform oturumu artık LoRA versiyonunun birleştirilmiş dışa aktarımı varsa onu sunar (aşağıda, *Birleştirilmiş modelden oturum*).
- vLLM oturumu yüklenirken ve çalışırken ~2,96 GB host RAM kullanır.
- TensorRT-LLM için hazır imaj (sıkıştırılmış ~21 GB) referans iş istasyonunun diskine sığmadığından NVIDIA'nın pip yolu kullanıldı. Aşılan engeller: `tensorrt_llm` torch'u CUDA 12.8 yapısıyla değiştirdi (CUDA 13 yapısı yeniden kuruldu); FlashInfer çekirdekleri çalışırken derlendiği için nvcc ve CUDA geliştirme başlıkları gerekti; transformers 5.17'nin kaydettiği tokenizer'ı TRT-LLM'nin transformers 4.57'si okuyamadı (özgün depodan verildi). Derlenmiş TensorRT motoru (`trtllm-build`) denenmedi; 1.x'in varsayılanı PyTorch arka ucudur.

## Birleştirilmiş modelden oturum

Kıyaslamanın ardından platform oturumu ağırlık seçimiyle açılır (`weights: auto | merged | adapter`; `auto`, tamamlanmış `merged-safetensors` ya da `vllm-ready` dışa aktarımı varsa onu sunar). Aynı versiyon (platform HF, 254. adım) aynı gün, aynı ayarla (bellek payı 0,6, `max_model_len` 4096, `max_num_seqs` 8) iki kez açılıp platformun kapasite ölçümüyle ölçüldü:

| Oturum | 1 istek | 4 istek | 8 istek | TTFT p50, 1 / 8 istek | Hazır olma |
|---|---|---|---|---|---|
| Birleştirilmiş (`auto`, `vllm-ready` dışa aktarımı) | 75,3 | 272,2 | 490,0 | 70 / 268 ms | 69 s |
| Taban + LoRA (`adapter`) | 66,6 | 245,8 | 440,2 | 79 / 343 ms | 81 s |
| Fark | +%13 | +%11 | +%11 | −%11 / −%22 | −12 s |

Birleştirilmiş oturum düz vLLM'in birleştirilmiş modeldeki hızına (493 token/s) ulaşıyor. `vllm-ready` dışa aktarımı (birleştirme ve vLLM ile yükleme doğrulaması) 90 saniye sürdü. Bu ölçüm bir hata da buldu: `vllm-ready` bu kartta hiç tamamlanamıyordu. Birleştirilmiş model aynı süreçte GPU'da kalıyordu (PyTorch önbelleği, cuBLAS çalışma alanı bloğu tuttuğu için boşaltılamıyordu) ve vLLM doğrulaması CUDA OOM ile düşüyordu. Düzeltmeden sonra, birleştirme bittiğinde ayrılmış bellek 2.944 MB'tan 0 MB'a iniyor.

## Motor seçimi: vLLM ve TensorRT-LLM platformda

Kıyaslamanın ardından TensorRT-LLM platforma ikinci oturum motoru olarak eklendi (`engine: auto | vllm | tensorrt-llm`). Aynı taban model (Qwen2.5-0.5B-Instruct) aynı ayarla (bellek payı 0,5, `max_model_len` 4096, `max_num_seqs` 8) iki motorda açılıp platformun kapasite ölçümüyle ölçüldü:

| Oturum | 1 istek | 4 istek | 8 istek | TTFT p50, 1 / 8 istek | Hazır olma |
|---|---|---|---|---|---|
| TensorRT-LLM 1.2.1, ilk açılış | 202,7 | 756,4 | 1.355,0 | 22 / 105 ms | 72 s (Hub indirmesi ve çekirdek derlemesi) |
| TensorRT-LLM, ikinci açılış (çekirdek önbelleği) | 202,3 | 757,0 | 1.357,3 | 22 / 103 ms | 33 s |
| vLLM 0.28 | 194,9 | 758,2 | 1.334,5 | 36 / 118 ms | 69 s |
| `auto` (vLLM'i seçti) | 193,3 | 751,7 | 1.339,1 | 39 / 112 ms | 69 s |

TensorRT-LLM ilk token'da belirgin önde (1 istekte 22'ye karşı 36 ms); toplam verimde fark %1,5 ve gürültü düzeyinde. `auto`, TensorRT-LLM'i yalnızca en az %5 daha hızlıysa seçer; bu ölçümde vLLM'de kaldı. 1,5B birleştirilmiş modelle TensorRT-LLM bu makinede açılamadı: ağırlıkları önce CPU belleğine yüklüyor (~2,7 GB + ağırlık), masaüstü açıkken otomatik host RAM sınırı yetmiyor; platform oturumu açmadan nedeniyle reddediyor.

## RAG yeniden sıralama: CPU ve GPU

TQuAD korpusu, ince ayarlı e5-small indeksi (yeniden sıralamasız MRR@10 0,728), vektör araması, ilk 30 aday yeniden sıralanır, ilk 10 puanlanır (19.470 sorgu-parça çifti).

| Yeniden sıralayıcı | Cihaz | MRR@10 | Recall@10 | nDCG@10 | Süre |
|---|---|---|---|---|---|
| Platformda ince ayarlanan BERTurk | CPU | 0,789 | | | 2 sa 11 dk |
| mmarco-mMiniLM | CPU | 0,826 | | | |
| `BAAI/bge-reranker-v2-m3` | CPU | | | | 6 saatlik sınırda durdu |
| `BAAI/bge-reranker-v2-m3` | GPU | **0,856** | 0,951 | 0,879 | **19 dk** |

RAG işleri `RAG_DEVICE=auto` iken GPU şeridi boşsa GPU'da koşar ve kayıt cihazı (`device`) taşır. Koşu boyunca makinedeki en düşük boş bellek 3,97 GB'tı.

## Kıyaslamanın bulduğu ve düzeltilen sorunlar

| Sorun | Etki | Düzeltme |
|---|---|---|
| Platform `lm_head`'i dizinin tamamı için çalıştırıp logit'i fp32'de tutuyordu; TRL 1.13 varsayılan olarak yalnızca etiketli token'ları parçalı hesaplıyor | Aynı eğitimde +1,1 GB VRAM; 2.048 token × 2 bu kartta sığmıyordu | `training/common/chunked_loss.py`: SFT ve sürekli ön eğitimde parçalı kayıp. Pay 5.452 → 4.340 MB, adım %7 hızlı, kayıp ve gradyan aynı (eğitim imajında sayısal test). 2.048 × 2 artık 4.848 MB'ta koşar |
| VRAM tahmini tam logit varsayıyordu | 2.048 × 2 için 13.458 MB diyordu | Parçalı kayıpta logit tek parça kadar: 5.779 MB. Kalibrasyon kayıp yöntemine göre ayrılır |
| Koşunun tepe VRAM'i cihazın toplamıydı (masaüstü, açık oturum dahil) | Tahmin kalibrasyonu ~870 MB şişiyordu | İş başlamadan önceki cihaz kullanımı düşülür |
| Otomatik host RAM sınırı masaüstünde HF eğitiminin ihtiyacının altına düşüyordu | İş 4,5 dakika sonra OOMKilled oldu; ön kontrol bir şey söylemiyordu | Ön kontrol HF dil modeli eğitiminde de host RAM'i tahmin eder (2.400 MB, ölçümle kalibre) ve `host_ram_tight` uyarısı verir |
| SFT betiği iki dataloader worker'ı kullanıyordu | Veri bellekte ve tokenize edilmiş; worker'lar hız kazandırmadan ~200 MB RAM tutuyordu | `dataloader_num_workers=0` (40 adımda host RAM 2.117 → 1.914 MB, süre aynı) |
| vLLM oturumu otomatik sınırla açılınca yüklenirken OOMKilled oluyordu (2.242 MB sınır, motorun ihtiyacı 2.958 MB) | Kayıt yalnızca "motor hazır olmadan kapandı" diyordu | Sınır yetmeyecekse oturum açılmaz, nedeniyle kapanır; motor yine öldürülürse kayıt OOMKilled der |
| LLM değerlendirmesinde ROUGE-L ve tam eşleşme büyük/küçük harfe ve noktalamaya duyarlıydı | Platformun ROUGE-L'si 0,270, standart normalizasyonla ~0,32 | Normalize ROUGE-L ve tam eşleşme ayrı raporlanır (RAG yanıt metrikleriyle aynı kural); ham puanlar değişmedi |

## Platformun düz kütüphanelere kattıkları

Düz yolda bunların her biri elle yazılır ya da hiç yapılmaz:

- **Bellek ön kontrolü:** VRAM ve host RAM tahmini; `auto` ile sığarsa bf16 LoRA, sığmazsa QLoRA. GPU OOM'da küçültülmüş otomatik yeniden deneme.
- **İzlenebilirlik:** veri setinin içerik ve bölme özetleri (`content_hash`, `split_hash`), sızıntı uyarısı, tokenizasyon önizlemesi; her koşuda kanıt paketi, kütüphane sürümleri, imajın commit'i; MLflow; denetim kaydı.
- **Checkpoint'ler:** yüklenir, eskiler yerelde temizlenir, saklama politikası uygulanır; iptal, zaman aşımı, disk dolması ya da worker kaybında son checkpoint'ten devam edilir.
- **Değerlendirme:** baseline, güven aralıkları, sunulan hassasiyetle ölçüm, altın set ve terfi kapısı (farklı hassasiyetle ölçülmüş koşuları karşılaştırmaz).
- **Sunum ve dışa aktarım:** süreli çıkarım oturumu, OpenAI uyumlu vekil, kapasite ölçümü; birleştirilmiş, GGUF ve vLLM'e hazır dışa aktarım.
- **Kurumsal katman:** çok kullanıcı, roller ve proje yetkisi, iki kişilik onay, işe özel süreli S3 kimliği, ağ yalıtımı, sıkılaştırılmış iş konteynerleri.

Bunun bedeli bu ölçümde eğitim başına ~21 saniye (%3) ve API vekilinin ~20 ms'lik ilk token gecikmesidir.

## Sınırlar

- Tek makine (8 GB'lık referans kart, masaüstü açık), tek model (1,5B), tek veri seti, tek tohum. Kollar arası küçük farklar (±%5 süre, ±0,015 ROUGE-L) bu düzenekte gürültüden ayırt edilemez.
- TensorRT-LLM yalnızca PyTorch arka ucuyla ölçüldü; derlenmiş motor ve FP8/NVFP4 nicemleme denenmedi. Blackwell'de (DGX Spark) sonuç farklı olabilir; bkz. [hardware/dgx-spark.tr.md](hardware/dgx-spark.tr.md), *Henüz yapılmayanlar*.
- Düz Unsloth betiği Unsloth'un kendi veri hazırlığını kullandı (bir örnek fazla); platformla aynı satırlar değil.
- DGX Spark'ta bu kıyaslama henüz koşmadı. Betikler aarch64'te aynı çalışır; bütün bağımlılık yığınları aarch64 tekerlekleriyle çözülüyor (`scripts/check_arm64_wheels.sh`).

## Tekrar etmek

```bash
export BENCH=/srv/bench
benchmarks/run.sh data        # veri + platform projesi ve veri seti
benchmarks/run.sh platform    # platform HF ve Unsloth eğitimleri, adaptörler
benchmarks/run.sh pure        # düz TRL ve düz Unsloth
benchmarks/run.sh score       # bağımsız puanlayıcı
benchmarks/run.sh merge && benchmarks/run.sh serve-platform && benchmarks/run.sh serve-vllm
benchmarks/run.sh serve-hf && benchmarks/run.sh serve-trtllm
benchmarks/run.sh report      # $BENCH/summary.json
```

Bu ölçümün `report.py` özeti [`benchmarks/results/2026-10-13-rtx4060.json`](../benchmarks/results/2026-10-13-rtx4060.json) dosyasındadır (eğitim, kalite ve sunum sonuçlarının hepsi). Ara dosyalar, birleştirilmiş model ve adaptörler yayımlanmaz; yalnızca bu özet yayımlanır.
