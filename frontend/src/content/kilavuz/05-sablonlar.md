# Eğitim şablonları

Akort'ta her eğitim, platformun tanıdığı 12 şablondan biriyle koşar. Bu bölüm her şablonun ne öğrettiğini, hangi veriyi beklediğini, kendine özgü parametrelerini ve ürettiği metrikleri anlatır. Sonda, "hangi şablonu seçmeliyim?" sorusu için bir karar rehberi var.

## Şablon nedir

Şablon, bir eğitim türünün **sabitlenmiş tarifidir**: hangi konteyner imajının, hangi giriş noktasıyla, hangi parametre şemasıyla koşacağı önceden tanımlıdır. Siz yalnızca parametreleri doldurursunuz; yeni şablon yazamaz, kod çalıştıramazsınız. Şablon listesi sunucudaki bir izin listesidir (allowlist) ve imaj adı ile komut API'den gelen hiçbir veriden türetilmez.

Bunun pratik sonuçları:

- Her parametre, eğitim kuyruğa girmeden önce **tipine ve aralığına** göre doğrulanır. Aralık dışı bir değer ya da şablonda olmayan bir alan, işi tıklama anında reddeder (`template_config_invalid`).
- Formdaki **Veri seti** listesi yalnızca şablonun kabul ettiği formattaki veri setlerini gösterir. Uyumsuz veri seçilemez.
- **Taban model** listesi şablonun görev türüne uyan modellerle süzülür.
- Bazı alanlar birbirine bağlıdır (ör. LoRA'da `lora_alpha` en az `lora_r` olmalı). Bu kurallar da tıklama anında denetlenir.


### Bu bölümdeki parametre tabloları nasıl okunur

Her şablonda iki tür alan vardır:

1. **Ortak alanlar** (öğrenme oranı, epoch, batch, zamanlayıcı, değerlendirme ve checkpoint aralıkları, seed…). Bunların ne yaptığı [Eğitim parametreleri](/app/docs/egitim-parametreleri) bölümünde ayrıntılı anlatılıyor. Burada yalnızca **varsayılanı ya da aralığı şablona göre değişenleri** listeliyoruz.
2. **Şablona özgü alanlar.** Bunların tamamı, kodda tanımlı varsayılan ve aralıklarıyla burada.

Tablolarda parametre adı önce formdaki Türkçe etiketiyle (**kalın**), sonra kod adıyla verilir. "Aralık" sütunundaki `a–b` kapalı aralıktır; seçenekli alanlarda izin verilen değerler `·` ile ayrılır.

Erken durdurma alanları, **Erken durdurma sabrı** (`early_stopping_patience`, varsayılan 0, aralık 0–50) ve **Erken durdurma eşiği** (`early_stopping_threshold`, varsayılan 0.0, aralık 0–1), tablo sınıflandırma ve yalnızca değerlendirme dışındaki bütün şablonlarda vardır. 0 kapalı demektir. Nasıl çalıştığı [Eğitim parametreleri](/app/docs/egitim-parametreleri) bölümünde anlatılıyor.

## Özet tablo

| Şablon anahtarı | Arayüzdeki adı | Ne öğretir | Girdi formatı | Katalogla gelen taban modeller | Çıktı | Temel metrikler |
|---|---|---|---|---|---|---|
| `text-classification` | **Metin Sınıflandırma** | Bir metni bir (ya da birkaç) etikete atamayı | `text-classification` | BERTurk Base (cased), DeBERTa v3 Base | Tam model + sınıflandırma başlığı | F1 (makro/mikro), accuracy, PR-AUC |
| `token-classification` | **Varlık Tanıma (NER)** | Metindeki her kelimeyi etiketlemeyi (varlık tanıma) | `token-classification` | BERTurk Base (NER için) | Tam model + token başlığı | Varlık düzeyinde F1, precision, recall |
| `vision-classification` | **Görsel Sınıflandırma** | Bir görseli bir sınıfa atamayı | `image-classification` | ViT Base, SigLIP Base, ConvNeXt Tiny | Tam model + sınıflandırma başlığı | Makro F1, accuracy |
| `audio-classification` | **Ses Sınıflandırma** | Bir ses kaydını bir sınıfa atamayı | `audio-classification` | Wav2Vec2 Base | Tam model + sınıflandırma başlığı | Makro F1, accuracy |
| `asr-whisper-lora` | **Whisper LoRA (ASR)** | Konuşmayı yazıya dökmeyi | `asr-manifest` | Whisper Small, Whisper Large v3 | LoRA adaptörü | WER, CER (ham ve normalize) |
| `embedding-finetune` | **Embedding İnce Ayarı** | Benzer metinleri vektör uzayında yakınlaştırmayı | `embedding-triplet` | Multilingual E5 Small, BGE-M3 | Sentence-transformers modeli | recall@k, MRR |
| `cross-encoder-rerank` | **Yeniden Sıralama (Cross-Encoder)** | Sorgu–belge çiftine uygunluk puanı vermeyi | `rerank-pair` | BGE Reranker v2 M3, BERTurk Base (NER için) | Tam model (tek skor çıkışı) | nDCG@k, MRR@k |
| `tabular-classification` | **Tablo Sınıflandırma (Gradient Boosting)** | Kolonlu tablo verisinden sınıf tahminini | `tabular` | Taban model gerekmez | `model.joblib` + ön işleme dosyaları | PR-AUC, ROC-AUC, F1, logloss |
| `llm-sft-lora` | **LLM SFT (QLoRA/LoRA)** | Bir dil modeline talimata uygun yanıt vermeyi | `instruction` · `messages` · `sharegpt` | Qwen2.5 0.5B, 1.5B ve 3B Instruct, Qwen3 1.7B, Qwen3 4B Instruct 2507, Qwen3 8B, Llama 3.2 1B ve 3B Instruct, Gemma 3 1B IT, Phi-3.5 mini Instruct, Mistral 7B Instruct v0.3 | LoRA adaptörü | Doğrulama kaybı |
| `llm-orpo-lora` | **LLM Tercih Optimizasyonu (ORPO / DPO / KTO)** | İki yanıttan tercih edileni seçmeyi | `preference` | LLM SFT ile aynı | LoRA adaptörü | Tercih doğruluğu, ödül marjı, kayıp |
| `llm-continued-pretrain` | **LLM Sürekli Ön-Eğitim (CPT)** | Modelin alan diline uyum sağlamasını | `raw-text` | LLM SFT ile aynı | LoRA adaptörü | Perplexity, kayıp |
| `evaluation-only` | **Yalnızca Değerlendirme** | Hiçbir şey; mevcut bir modeli ölçer | Değerlendirme setinin verisi | Gerekmez | Değerlendirme raporu | Görev türüne göre |

> **Not:** "Katalogla gelen taban modeller" platformun ilk kurulumda eklediği modellerdir. Hugging Face'ten başka modeller de eklenebilir; ayrıntı [Donanım, bellek ve kapasite](/app/docs/donanim) bölümünde.

## Bütün şablonlarda ortak davranışlar

Aşağıdaki kurallar şablondan bağımsızdır; her şablonun bölümünde tekrar etmiyoruz.

- Eğitim sırasındaki ölçüm doğrulama (validation) bölümünde yapılır. Veri setinin train/doğrulama/test bölünmesi veri seti versiyonu oluşturulurken bir kez hesaplanır ([Veri setleri ve etiketleme](/app/docs/veri)). Eğitim betikleri train bölümüyle eğitir, doğrulama bölümüyle ölçer. Test bölümüne eğitimde dokunulmaz; o, [Değerlendirme](/app/docs/degerlendirme) içindir. Doğrulama bölümü yoksa doğrulama metrikleri (`eval/...`) üretilmez.
- **En iyi model metriği** (`metric_for_best_model`) sunan şablonlarda bu alan, hangi checkpoint'in "en iyi" sayılacağını belirler. Taslak model versiyonu bu checkpoint'ten oluşturulur, saklama politikası da en iyileri bu metriğe göre tutar. Erken durdurma açıksa aynı metrik izlenir ve eğitim sonunda en iyi checkpoint geri yüklenir. Metriğin yönünü (yüksek mi iyi, düşük mü) siz seçmezsiniz; platform metrik adından belirler (ör. `loss`, `logloss`, `wer`, `cer`, `perplexity` için düşük iyidir).
- Seçilen metrik betiğin ürettiği metriklerden biri değilse iş, eğitimin başında ne olduğunu söyleyen bir hatayla durur. Ortada sessizce boş kalan bir checkpoint metriği olmaz.
- İkili sınıflandırmada pozitif sınıf, etiketler alfabetik sıralandığında **ikinci** olandır (metin sınıflandırmada PR-AUC, tablo sınıflandırmada PR-AUC ve ROC-AUC buna göre hesaplanır). `benign` / `malicious` için pozitif `malicious`, `0` / `1` için `1` olur.
- Hassasiyet: sınıflandırma, NER, görsel, ses, ASR, embedding ve cross-encoder betiklerinde `bf16` yalnızca CUDA varsa açılır. Apple Silicon'da (MPS) ve CPU'da model fp32 yüklenir ve eğitilir. Mac'te **bf16 hesaplama** ayarını değiştirmek bu şablonlarda bir şey değiştirmez.
- Başarılı her eğitim, formda **Üretilecek model adı** verildiyse, o modelin altında taslak (`draft`) bir model versiyonu oluşturur. Onay ve dışa aktarım [Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller) bölümünde.

## Metin sınıflandırma (`text-classification`)

Bir metin parçasını önceden tanımlı etiketlerden birine (ya da birkaçına) atar. Platformun en ucuz ve en hızlı ölçülebilen şablonlarından biridir.

#### Ne zaman kullanılır

- Log satırını saldırı türüne ayırmak (`brute_force`, `sql_injection`, `normal`…).
- Destek biletini ekibe yönlendirmek, e-postayı oltalama / normal diye işaretlemek.
- Bir uyarı metnine önem derecesi atamak.
- Bir metne aynı anda birden çok etiket vermek (ör. bir olay raporunda hem `kimlik_avi` hem `kotu_amacli_ek`): **Problem tipi**'ni `multi_label` yapın.

Etiketli veri birkaç yüz ile birkaç bin örnek arasındaysa ve sınıflar metinden okunabiliyorsa, bu iş için bir LLM ince ayarından önce bu şablonu denemek genelde daha ucuz ve daha kolay ölçülür (genel pratik).

#### Nasıl çalışır

Önceden eğitilmiş bir encoder (BERT, DeBERTa ailesi) metni okur ve her token için bağlama duyarlı bir vektör üretir. Hugging Face'in `AutoModelForSequenceClassification` sınıfı bu vektörlerin üstüne küçük bir **sınıflandırma başlığı** (doğrusal katman) ekler; başlık her sınıf için bir puan (logit) çıkarır. Eğitimde hem başlık hem encoder güncellenir. Tam ince ayar yapılır; LoRA kullanılmaz.

- Tek etiketli modda kayıp, sınıflar üzerinde softmax + çapraz entropidir. Tahmin, en yüksek puanlı sınıftır.
- Çok etiketli modda her sınıf için bağımsız sigmoid + ikili çapraz entropi (BCE) kullanılır. Metrikler hesaplanırken olasılığı 0.5 ve üstü olan her sınıf "var" sayılır.
- Metin **Azami dizi uzunluğu**'ndan uzunsa sonu kesilir.

#### Veri formatı

JSONL, satır başına bir örnek. `label` tek etiketli veride metin, çok etiketli veride metin listesidir.

```json
{"text": "Failed password for root from 203.0.113.7 port 52211 ssh2", "label": "brute_force"}
{"text": "Ek: fatura.pdf.exe — lütfen hemen açın", "label": ["kimlik_avi", "kotu_amacli_ek"]}
```

En az iki farklı sınıf gerekir; yoksa iş eğitimin başında `At least two classes are required.` hatasıyla durur.

#### Parametreler

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Azami dizi uzunluğu (token)** (`max_seq_length`) | 256 | 32–8192 (üst sınır modelin konum tablosudur; BERT'te 512, aşan değeri ön kontrol reddeder) | Bu uzunluğu aşan metin kesilir | Metinleriniz uzunsa ve sınıfı belirleyen bilgi sonda olabiliyorsa artırın; bellek ve süre uzunlukla artar |
| **Problem tipi** (`problem_type`) | `single_label` | single_label · multi_label | Softmax (tek sınıf) ya da sınıf başına sigmoid (çok sınıf) | Verinizde `label` liste ise `multi_label` |
| **Sınıf ağırlıklandırma** (`class_weighting`) | `none` | none · balanced | `balanced` her sınıfın kaybını `w_k = N / (K × n_k)` ile ağırlıklar (N: train örneği, K: sınıf sayısı, n_k: sınıfın örnek sayısı) | Sınıflar dengesizse ve azınlık sınıfını kaçırmak pahalıysa. Çok etiketli modda uygulanmaz, uyarı yazılır |
| **En iyi model metriği** (`metric_for_best_model`) | `f1_macro` | f1_macro · f1_micro · pr_auc · eval_loss | "En iyi" checkpoint'i seçen metrik | Dengesiz ikili problemde `pr_auc`; sınıfların hepsi eşit önemliyse `f1_macro` |
| **Dondurulan kodlayıcı katmanları** (`freeze_encoder_layers`) | 0 | 0–24 | Encoder'ın en alttaki N katmanını dondurur (gömme katmanı dondurulmaz) | Veri azsa ya da bellek darsa; mimaride katman listesi bulunamazsa uyarı yazılır ve uygulanmaz |
| **Etiket yumuşatma** (`label_smoothing`) | 0.0 | 0.0–0.3 | Tek etiketlide hedefi `(1 − ε) × one-hot + ε / K` yapar; çok etiketlide `t × (1 − ε) + 0.5 × ε` | Model aşırı emin tahminler üretiyorsa; olasılıklara eşik koyacaksanız |
| **Cihaz başına batch** (`per_device_batch_size`) | 16 | 1–64 | Ortak alan; bu şablonda varsayılan ve üst sınır daha yüksek | — |
| **Gradyan biriktirme adımı** (`gradient_accumulation_steps`) | 1 | 1–64 | Ortak alan | — |
| **Öğrenme oranı** (`learning_rate`) | 2e-5 | 1e-6 – 1e-3 | Ortak alan; tam ince ayar olduğu için LLM'deki LoRA değerlerinden düşük | — |
| **Gradyan checkpoint** (`gradient_checkpointing`) | kapalı | — | Ortak alan; encoder modeller küçük olduğu için kapalı başlar | — |

> **İpucu:** Dengesiz bir ikili problemde (ör. %2 saldırı, %98 normal) **Sınıf ağırlıklandırma**'yı açmak sıralama kalitesini (PR-AUC) değil, modelin karar noktasını değiştirir. Sınıfı kaçırmamak önemliyse açın; yalnızca sıralama önemliyse kapalı bırakıp değerlendirmede eşik seçmek daha temizdir.

#### Metrikler ve nasıl okunur

Doğrulama bölümünde her değerlendirmede şunlar üretilir:

| Metrik | Hesap | Nasıl okunur |
|---|---|---|
| `eval/f1_macro` | Her sınıf için `F1 = 2 × P × R / (P + R)`, sonra sınıfların düz ortalaması (`P = TP / (TP + FP)`, `R = TP / (TP + FN)`) | Her sınıfa eşit ağırlık verir. Küçük bir sınıfı hiç bilmeyen model burada belirgin düşer. Dengesiz veride ana metrik budur |
| `eval/f1_micro` | TP, FP, FN bütün sınıflar üzerinden toplanıp tek F1 | Tek etiketli sınıflandırmada **accuracy'ye eşittir**. Çok etiketlide etiket düzeyinde genel başarıyı verir |
| `eval/accuracy` | Doğru tahmin oranı | Çok etiketlide **bütün etiketlerin birden doğru** olduğu örneklerin oranıdır (katı ölçü). Dengesiz veride yanıltıcıdır: %98'i normal olan veride hep "normal" diyen model %98 alır |
| `eval/pr_auc` | Ortalama kesinlik (average precision). İkilide pozitif sınıf için; çok sınıflıda sınıf başına bire-karşı-hepsi, sonra ortalama | Eşikten bağımsız sıralama kalitesi. Rastgele modelin PR-AUC'si pozitif oranına yakındır, 0.5'e değil. Hesaplanamıyorsa (ör. doğrulamada hiç pozitif yok) yazılmaz, uydurulmaz |
| `eval/loss` | Doğrulama kaybı | Eğitim kaybı düşerken bu yükseliyorsa aşırı öğrenme başlamıştır |

#### Mac ve Spark notları

- Bu boyuttaki encoder modeller 8 GB'lık bir karta rahat sığar; varsayılanlar (batch 16, gradyan checkpoint kapalı, quantization yok) buna göre seçildi.
- Mac'te eğitim fp32 koşar; aynı batch CUDA'ya göre daha çok bellek kullanır. Bellek yetmezse önce batch'i düşürün.
- CUDA'lı makinelerde (NVIDIA kartlar, DGX Spark) bf16 açılır.

## Varlık tanıma (`token-classification`)

Metindeki **her kelimeye** bir etiket verir. Amaç cümleyi değil, cümlenin içindeki parçaları (IP adresi, kullanıcı adı, CVE kimliği, hastalık adı…) bulmaktır.

#### Ne zaman kullanılır

- Log ve olay metinlerinden IP, host, kullanıcı, dosya yolu, CVE çıkarmak.
- Raporlarda kişi, kurum, yer adlarını işaretlemek (klasik NER).
- Klinik notlarda ilaç, doz, tanı ifadelerini bulmak.

Çıktınız "bu metin şu sınıf" değil de "bu metinde şu parçalar var" ise bu şablon doğru seçimdir.

#### Nasıl çalışır

Yine bir encoder (BERT ailesi) kullanılır, ama başlık her token için ayrı bir sınıf puanı üretir (`AutoModelForTokenClassification`).

Zorluk şuradadır: etiketler **kelime** düzeyindedir, model ise **alt-token** (subword) görür. "Ankara'da" kelimesi birkaç parçaya bölünebilir. Platform kelimeleri tokenizer'dan geçirip etiketleri hizalar:

- Varsayılan olarak bir kelimenin yalnızca **ilk** alt-token'ı etiket taşır; diğerleri kayıptan çıkarılır (`-100`).
- **Tüm alt-tokenları etiketle** açıksa devam parçaları da etiketlenir; bu durumda `B-` etiketi devam parçalarında `I-`'ye çevrilir ki model her parçada yeni varlık başlatmayı öğrenmesin.

Metrikler **varlık düzeyinde** hesaplanır: bir varlık, türü ve başlangıç–bitiş sınırı birebir tutarsa doğru sayılır. "Ankara'da"nın yalnızca yarısını bulmak varlığı bulmak sayılmaz.

#### Veri formatı

JSONL, satır başına bir cümle. `tokens` ve `tags` aynı uzunlukta olmalıdır; değilse satır doğrulamada reddedilir. Bu format uzak kaynaktan içe aktarılamaz (hizalama korunamaz), dosya olarak yüklenir.

```json
{"tokens": ["Saldırı", "203.0.113.7", "adresinden", "admin", "hesabına", "geldi"], "tags": ["O", "B-IP", "O", "B-USER", "O", "O"]}
```

Etiket şemaları:

- **BIO:** `B-TUR` varlığın ilk kelimesi, `I-TUR` devamı, `O` varlık dışı.
- **BIOES:** BIO'ya ek olarak `E-` (son kelime) ve `S-` (tek kelimelik varlık).
- **flat:** önek yok (`IP`, `USER`, `O`). Varlık sınırı tanımlı değildir.

Platform verideki etiketlerin şemasını kendisi tespit eder ve **Etiket şeması** ile karşılaştırır. Uyuşmazsa (ör. veride `IP` gibi düz etiketler varken BIO seçildiyse) iş eğitimin başında durur; aksi halde hiçbir varlık çıkarılamaz ve F1 hep 0 görünürdü. BIOES seçimi BIO etiketli veriyi de kabul eder.

#### Parametreler

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Azami dizi uzunluğu (token)** (`max_seq_length`) | 256 | 32–8192 (üst sınır modelin konum tablosudur; BERT'te 512, aşan değeri ön kontrol reddeder) | Alt-token cinsinden uzunluk sınırı; aşan kısım kesilir ve o kısımdaki kelimeler ölçülmez | Uzun cümlelerde varlıklar sonda kalıyorsa |
| **Etiket şeması** (`label_scheme`) | `BIO` | BIO · BIOES · flat | Etiketlerin nasıl okunacağı ve varlıkların nasıl çıkarılacağı | Verinizin şemasına göre; uyuşmazlık eğitimi başlatmaz |
| **Tüm alt-tokenları etiketle** (`label_all_subtokens`) | kapalı | açık · kapalı | Kapalıyken yalnızca ilk alt-token etiketlenir | Genelde kapalı bırakılır (standart yaklaşım) |
| **En iyi model metriği** (`metric_for_best_model`) | `f1_micro` | f1_macro · f1_micro · eval_loss | "En iyi" checkpoint'i seçen metrik | Nadir varlık türleri sizin için en az sık olanlar kadar önemliyse `f1_macro` |
| **Sınıf ağırlıklandırma** (`class_weighting`) | `none` | none · balanced | `balanced` etiket sıklıklarından `N / (K × n_k)` ağırlıkları kurar | `O` etiketi ezici çoğunluktaysa ve model varlıkları kaçırıyorsa |
| **Metriklerde 'O' etiketini yok say** (`ignore_outside_in_metrics`) | açık | açık · kapalı | `flat` şemada `O`'yu F1 hesabının dışında tutar | BIO/BIOES'te `O` zaten hiçbir zaman varlık değildir; bu ayar yalnızca `flat` şemada sonucu değiştirir |
| **Cihaz başına batch** (`per_device_batch_size`) | 16 | 1–64 | Ortak alan | — |
| **Gradyan biriktirme adımı** (`gradient_accumulation_steps`) | 1 | 1–64 | Ortak alan | — |
| **Öğrenme oranı** (`learning_rate`) | 3e-5 | 1e-6 – 1e-3 | Ortak alan | — |
| **Gradyan checkpoint** (`gradient_checkpointing`) | kapalı | — | Ortak alan | — |

#### Metrikler ve nasıl okunur

| Metrik | Hesap | Nasıl okunur |
|---|---|---|
| `eval/f1_micro` | Bütün varlık türlerinin TP/FP/FN'si toplanıp tek F1 | Varsayılan ana metrik. Sık görülen türler sonucu belirler |
| `eval/f1_macro` | Her varlık türü için F1, sonra ortalama | Nadir türlerin başarısını görünür kılar |
| `eval/precision` | Mikro kesinlik: bulunan varlıkların ne kadarı doğru | Düşükse model olmayan varlık "uyduruyor" |
| `eval/recall` | Mikro duyarlılık: gerçek varlıkların ne kadarı bulundu | Düşükse model varlık kaçırıyor |
| `eval/accuracy` | Etiketli alt-token'lar üzerinde token düzeyi doğruluk (`O` dahil) | Tek başına anlamsıza yakındır: token'ların çoğu `O` olduğu için hep `O` diyen model bile yüksek alır |
| `eval/loss` | Doğrulama kaybı | Aşırı öğrenme göstergesi |

> **Not:** Bu hesap seqeval'in varlık düzeyi davranışını izler: varlık, türü ve sınırları birebir tuttuğunda doğru sayılır. seqeval kütüphanesi çağrılmaz; aynı mantık eğitim betiğinde yazılıdır.

#### Mac ve Spark notları

Metin sınıflandırmayla aynıdır: küçük encoder, Mac'te fp32, CUDA'da bf16.

## Görsel sınıflandırma (`vision-classification`)

Bir görseli önceden tanımlı sınıflardan birine atar.

#### Ne zaman kullanılır

- Ekran görüntüsünü türüne göre ayırmak (giriş sayfası, hata ekranı, fidye notu…).
- Belge fotoğrafını belge türüne göre sınıflamak.
- Ürün, hasar ya da kalite kontrol görsellerini kategorilere ayırmak.

#### Nasıl çalışır

Önceden eğitilmiş bir görsel omurga (ViT, SigLIP ya da ConvNeXt) görseli bir özellik vektörüne çevirir; üstüne bir sınıflandırma başlığı eklenir (`AutoModelForImageClassification`) ve model tam ince ayarla eğitilir.

- **ViT / SigLIP** görseli sabit boyutlu yamalara (patch) bölüp transformer ile işler. Eğitim çözünürlüğü modelin ön-eğitim çözünürlüğünden farklıysa platform konum gömmelerini enterpolasyonla uyarlar (`interpolate_pos_encoding`) ve bunu loglar.
- **ConvNeXt** evrişimli bir ağdır; her çözünürlükte doğrudan çalışır.

Veri artırma **yalnızca train bölümüne** uygulanır. Doğrulamada görsel her zaman `görsel boyutu × 1.14`'e ölçeklenip merkezden kırpılır; böylece ölçüm her koşuda aynı kalır.

#### Veri formatı

Bir manifest (JSONL) ve görsel dosyaları. `image_path` veri setinin köküne göre göreli yoldur; mutlak yol ve `..` reddedilir. `width` / `height` isteğe bağlıdır.

```json
{"image_path": "images/ss_0001.png", "label": "phishing_login"}
{"image_path": "images/ss_0002.png", "label": "ransom_note", "width": 1280, "height": 720}
```

Bir görsel birden çok etiket taşıyorsa `label` bir listedir:

```json
{"image_path": "images/ss_0003.png", "label": ["phishing_login", "marka_taklidi"]}
```

> **Dikkat:** Liste etiketli veri çok etiketlidir; doğrulama `multi_label` uyarısı verir. Bu veriyle **Problem tipi** `multi_label` olmalıdır. `single_label` seçilirse ön-uçuş işi `multi_label_data` hatasıyla reddeder ve düzeltmeyi önerir, çünkü tek etiketli eğitim listeyi okuyamaz. Tek etiketli veride `multi_label` seçmek de çalışır: her görsel tek etiketli sayılır, kayıp sınıf başına sigmoid olur.

#### Parametreler

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Görsel boyutu (px)** (`image_size`) | 224 | 224 · 256 · 336 · 384 · 448 · 512 | Girdi çözünürlüğü | Ayırt edici ayrıntı küçükse artırın; hesap ve bellek kabaca boyutun karesiyle artar |
| **Problem tipi** (`problem_type`) | `single_label` | single_label · multi_label | Softmax ya da sınıf başına sigmoid | Verinizde `label` liste ise `multi_label` |
| **Veri artırma** (`augmentation`) | `light` | none · light · medium · strong | Hazır şiddet profili (aşağıdaki tablo) | Veri azsa ve aşırı öğrenme varsa şiddeti artırın |
| **Rastgele yatay çevirme** (`random_horizontal_flip`) | açık | açık · kapalı | Train görsellerini rastgele yatay çevirir | Yön anlam taşıyorsa (metin içeren ekran görüntüsü, belge) kapatın |
| **Rastgele boyutlu kırpma** (`random_resized_crop`) | açık | açık · kapalı | Görselin rastgele bir bölümünü kırpıp boyutlandırır | Sınıfı belirleyen öğe kenardaysa kapatın |
| **Renk oynatma** (`color_jitter`) | 0.0 | 0–1 | Parlaklık, kontrast, doygunluk şiddeti (ton: yarısı). 0 iken profilin değeri kullanılır | Profildekinden farklı bir şiddet istiyorsanız |
| **MixUp alpha** (`mixup_alpha`) | 0.0 | 0–1 | İki görseli ve etiketlerini Beta(α, α) oranıyla harmanlar | Güçlü düzenlileştirme gerekiyorsa; literatürde 0.2–0.4 yaygındır |
| **CutMix alpha** (`cutmix_alpha`) | 0.0 | 0–1 | Bir görselden dikdörtgen parçayı diğerine yapıştırır; etiket ağırlığı gerçek yapıştırılan alandan hesaplanır | MixUp'a alternatif; ikisi de açıksa her batch'te %50 olasılıkla biri seçilir |
| **Sınıf ağırlıklandırma** (`class_weighting`) | `none` | none · balanced | Dengeli sınıf ağırlıkları (yalnızca tek etiketli) | Sınıflar dengesizse |
| **En iyi model metriği** (`metric_for_best_model`) | `f1_macro` | f1_macro · accuracy · eval_loss | "En iyi" checkpoint'i seçen metrik | Sınıflar dengeliyse `accuracy` da yeterlidir |
| **Dondurulan omurga katmanları** (`freeze_backbone_layers`) | 0 | 0–48 | İlk N transformer bloğunu (ConvNeXt'te ilk N aşamayı) dondurur | Veri çok azsa; mimaride dondurma noktası bulunamazsa uyarı yazılır |
| **Etiket yumuşatma** (`label_smoothing`) | 0.0 | 0.0–0.3 | Tek etiketlide yumuşatılmış hedef | Aşırı güveni azaltmak için |
| **Veri yükleyici işçi sayısı** (`dataloader_workers`) | 4 | 0–32 | Görselleri çözüp dönüştüren CPU süreç sayısı | GPU boşta bekliyorsa artırın; makine küçükse azaltın |
| **Cihaz başına batch** (`per_device_batch_size`) | 16 | 1–256 | Ortak alan | — |
| **Gradyan biriktirme adımı** (`gradient_accumulation_steps`) | 1 | 1–64 | Ortak alan | — |
| **Öğrenme oranı** (`learning_rate`) | 5e-5 | 1e-7 – 1e-2 | Ortak alan; aralık diğer şablonlardan geniştir | — |
| **Gradyan checkpoint** (`gradient_checkpointing`) | kapalı | — | Ortak alan | — |

**Veri artırma** profilleri (koddaki değerler):

| Profil | Rastgele kırpmada en küçük ölçek | Renk oynatma şiddeti | Rastgele döndürme |
|---|---|---|---|
| `none` | 1.0 (kırpma yok) | 0 | yok |
| `light` | 0.8 | 0.1 | yok |
| `medium` | 0.65 | 0.2 | ±10° |
| `strong` | 0.5 | 0.4 | ±20° |

> **Dikkat:** `augmentation = none` yatay çevirmeyi kapatmaz. Çevirme ayrı bir bayraktır; görselde yön anlam taşıyorsa **Rastgele yatay çevirme**'yi ayrıca kapatın.

> **Not:** MixUp ve CutMix çok etiketli modda ve tek örnekli batch'te uygulanmaz.

#### Metrikler ve nasıl okunur

- `eval/f1_macro`: sınıf başına F1'in ortalaması. Çok etiketli modda sınıf başına 0.5 eşiğiyle hesaplanır.
- `eval/accuracy`: tek etiketlide doğru sınıf oranı; çok etiketlide bütün etiketlerin birden doğru olduğu görsellerin oranı.
- `eval/loss`: doğrulama kaybı.

#### Mac ve Spark notları

- Görsel veride darboğaz çoğu zaman GPU değil, görselleri çözen CPU'dur. GPU kullanımı düşükse önce **Veri yükleyici işçi sayısı**'nı artırın.
- 224 px ve ViT-Base ile 8 GB'lık bir kartta rahat çalışır; quantization gerekmez.
- Mac'te fp32, CUDA'da bf16.

## Ses sınıflandırma (`audio-classification`)

Bir ses kaydını sınıflardan birine atar.

#### Ne zaman kullanılır

- Çağrı kaydını konuya ya da aciliyete göre ayırmak.
- Ortam seslerini sınıflamak (alarm, cam kırılması, makine arızası sesi).
- Konuşmacının dilini, duygusunu ya da kayıt türünü belirlemek.

Sesin **ne söylediğini** değil, **ne olduğunu** soruyorsanız bu şablon; ne söylediğini istiyorsanız ASR.

#### Nasıl çalışır

Ses 16 kHz'e yeniden örneklenir ve ham dalga biçimi olarak modele verilir. Wav2Vec2 gibi bir ses encoder'ı (`AutoModelForAudioClassification`) dalga biçiminden çerçeve vektörleri çıkarır; bunlar havuzlanıp bir sınıflandırma başlığına gider. Tam ince ayar yapılır.

- Manifestteki `duration` alanına göre **Asgari** ile **Azami kayıt süresi** dışında kalan kayıtlar train ve doğrulama bölümünden çıkarılır.
- Kalan kayıtlar azami süreye göre kesilir ve aynı uzunluğa dolgulanır.
- **SpecAugment** açıksa model yapılandırmasındaki `apply_spec_augment` açılır: eğitimde zaman ve frekans eksenlerinde rastgele bölümler maskelenir (genel bilgi: konuşma modellerinde yaygın bir düzenlileştirme). Modelde bu ayar yoksa bayrağın etkisi olmaz.

#### Veri formatı

Manifest (JSONL) ve ses dosyaları. `audio_path` göreli yoldur; `duration` saniye cinsindendir ve 0 ile 3600 arasında olmalıdır.

```json
{"audio_path": "audio/call_0001.wav", "label": "acil", "duration": 7.4}
{"audio_path": "audio/call_0002.wav", "label": "rutin", "duration": 4.1}
```

#### Parametreler

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Hedef örnekleme hızı (Hz)** (`target_sample_rate`) | 16000 | yalnızca 16000 | Bütün ses bu hıza yeniden örneklenir | Değiştirilemez |
| **Azami kayıt süresi (sn)** (`max_duration_seconds`) | 10.0 | 0'dan büyük – 60 | Daha uzun kayıtlar eğitimden çıkarılır; kalanlar bu süreye kesilir ve dolgulanır | Kayıtlarınız uzunsa artırın; bellek ve süre doğrusal artar |
| **Asgari kayıt süresi (sn)** (`min_duration_seconds`) | 0.2 | 0–10 | Daha kısa kayıtlar eğitimden çıkarılır | Çok kısa, anlamsız kayıtlarınız varsa yükseltin |
| **Sessizlik kırpma (VAD)** (`apply_vad_trim`) | kapalı | açık · kapalı | Kaydın başındaki ve sonundaki sessizliği kırpar (librosa, 30 dB eşik) | Kayıtlarda uzun boşluklar varsa |
| **Özellik önbelleği** (`use_feature_cache`) | açık | açık · kapalı | Yeniden örneklenmiş sesi nesne depolamadaki önbellekte tutar; anahtar veri seti içeriği + ön işleme ayarları + modeldir | Genelde açık kalır; tekrar eden koşuları hızlandırır |
| **Sınıf ağırlıklandırma** (`class_weighting`) | `none` | none · balanced | Dengeli sınıf ağırlıkları | Sınıflar dengesizse |
| **En iyi model metriği** (`metric_for_best_model`) | `f1_macro` | f1_macro · accuracy · eval_loss | "En iyi" checkpoint'i seçen metrik | — |
| **SpecAugment** (`spec_augment`) | açık | açık · kapalı | Eğitimde zaman/frekans maskeleme | Veri çok temiz ve azsa kapatmayı deneyebilirsiniz |
| **Cihaz başına batch** (`per_device_batch_size`) | 4 | 1–32 | Ortak alan | — |
| **Gradyan biriktirme adımı** (`gradient_accumulation_steps`) | 2 | 1–64 | Ortak alan | — |
| **Öğrenme oranı** (`learning_rate`) | 3e-5 | 1e-6 – 1e-3 | Ortak alan | — |

Bu şablonda **Gradyan checkpoint** ortak varsayılanda (açık) kalır.

#### Metrikler ve nasıl okunur

`eval/f1_macro`, `eval/accuracy` ve `eval/loss`; anlamları görsel sınıflandırmadakiyle aynıdır.

#### Mac ve Spark notları

- Ses yükleme ve yeniden örnekleme CPU'da yapılır. **Özellik önbelleği** açıkken aynı veri ve aynı ön işleme ayarlarıyla yapılan sonraki koşular bu adımı tekrarlamaz, önbellekten okur.
- Mac'te fp32, CUDA'da bf16.

## Konuşma tanıma (`asr-whisper-lora`)

Konuşmayı metne çevirir. Platform bunun için OpenAI'nin Whisper ailesini LoRA ile ince ayarlar.

#### Ne zaman kullanılır

- Kendi sektörünüzün terimlerini (ürün adları, kısaltmalar, CVE numaraları) hazır Whisper'ın yanlış yazdığı durumlar.
- Belirli bir aksan, mikrofon ya da kanal (telefon hattı) için doğruluğu artırmak.
- Türkçe çağrı merkezi ya da toplantı kayıtlarının dökümü.

#### Nasıl çalışır

Whisper bir **encoder–decoder** modelidir: encoder sesin log-mel spektrogramını okur, decoder metni token token üretir (`AutoModelForSpeechSeq2Seq`). Bu, çerçeve başına karakter tahmin eden CTC tabanlı modellerden (ör. Wav2Vec2-CTC) farklıdır; platformda CTC tabanlı bir ASR şablonu yoktur.

- Ağırlıkların tamamı değil, seçilen katmanlara eklenen küçük **LoRA** matrisleri eğitilir. Çıktı bir LoRA adaptörüdür.
- CUDA'da model varsayılan olarak 4-bit (NF4) quantize edilir (QLoRA). Quantization, LoRA ve optimizer alanları LLM şablonlarındakiyle aynı anlamı taşır; ayrıntı [Eğitim parametreleri](/app/docs/egitim-parametreleri).
- **Adapter katmanları** Whisper'ın katman adlarına çevrilir: `attention` → `q_proj`, `k_proj`, `v_proj`, `out_proj`; `attention+mlp` → bunlar + `fc1`, `fc2`; `all-linear` → bütün doğrusal katmanlar.
- Değerlendirmede model metni gerçekten üretir (`predict_with_generate`), sonra WER/CER hesaplanır. Bu yüzden her değerlendirme, sınıflandırma şablonlarına göre belirgin yavaştır.
- **Özellik önbelleği** açıkken log-mel özellikleri önbelleğe yazılır.

#### Veri formatı

Manifest (JSONL) ve ses dosyaları. Zorunlu alanlar: `audio_path`, `text`, `duration` (0–3600 sn), `sample_rate` (pozitif tam sayı), `language`. `speaker_id` isteğe bağlıdır; veri seti bölünürken **Konuşmacıya göre grupla** seçeneği aynı konuşmacıyı tek bölümde tutar.

```json
{"audio_path": "audio/rec_0001.wav", "text": "SSH brute force denemesi tespit edildi", "duration": 3.2, "sample_rate": 16000, "language": "tr", "speaker_id": "spk_07"}
```

#### Parametreler

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Dil** (`language`) | `tr` | 2–8 karakter | Whisper'a verilen dil kodu | Kayıtlarınızın diline göre |
| **Görev** (`task`) | `transcribe` | transcribe · translate | Whisper'ın görevi. `translate` Whisper tasarımında konuşmayı İngilizce metne çevirir | Döküm istiyorsanız `transcribe` |
| **Hedef örnekleme hızı (Hz)** (`target_sample_rate`) | 16000 | yalnızca 16000 | Yeniden örnekleme hızı | Değiştirilemez |
| **Sessizlik kırpma (VAD)** (`apply_vad_trim`) | kapalı | açık · kapalı | Baştaki ve sondaki sessizliği kırpar | Kayıtlar uzun sessizlikle başlıyor/bitiyorsa |
| **Azami kayıt süresi (sn)** (`max_duration_seconds`) | 30.0 | 0'dan büyük – 30 | Daha uzun kayıtlar eğitimden çıkarılır (Whisper 30 saniyelik pencereyle çalışır) | Belirli bir uzunluğun üstündeki kayıtları dışarıda bırakmak istiyorsanız düşürün |
| **Asgari kayıt süresi (sn)** (`min_duration_seconds`) | 0.3 | 0–10 | Daha kısa kayıtlar çıkarılır | — |
| **Azami etiket uzunluğu** (`max_label_length`) | 448 | 16–448 | Hedef metnin token sınırı; değerlendirmedeki üretim de bu uzunlukta kesilir | Dökümleriniz kısaysa düşürmek, modelin durmadan metin ürettiği durumlarda değerlendirme süresini sınırlar |
| **Kodlayıcıyı dondur** (`freeze_encoder`) | kapalı | açık · kapalı | Encoder'ı tamamen dondurur, yalnızca decoder tarafı öğrenir | Akustik koşul aynı, yalnızca sözcük dağarcığı farklıysa |
| **Özellik önbelleği** (`use_feature_cache`) | açık | açık · kapalı | Log-mel özelliklerini önbellekte tutar | Genelde açık |
| **Normalleştirilmiş WER raporla** (`report_normalized_wer`) | açık | açık · kapalı | Ham WER/CER'e ek olarak normalize edilmiş WER/CER üretir | Kapatırsanız checkpoint metriği ham WER olur |
| **Türkçe normalleştirme** (`turkish_normalization`) | açık | açık · kapalı | Normalleştirmede Türkçe kuralları (I/ı–İ/i, bazı sayıların yazıya çevrilmesi) kullanır | Türkçe olmayan veride **kapatın**; yoksa "I" harfi "ı"ya döner ve WER yapay olarak bozulur |
| **Adapter katmanları** (`target_modules_preset`) | `attention` | attention · attention+mlp · all-linear · custom | LoRA'nın ekleneceği katmanlar (bu şablonda varsayılan farklıdır) | Daha fazla kapasite gerekiyorsa `attention+mlp` |
| **Cihaz başına batch** (`per_device_batch_size`) | 1 | 1–16 | Ortak alan | — |
| **Gradyan biriktirme adımı** (`gradient_accumulation_steps`) | 8 | 1–64 | Ortak alan | — |
| **Öğrenme oranı** (`learning_rate`) | 1e-4 | 1e-6 – 1e-3 | Ortak alan | — |

LoRA alanları (**LoRA rank (r)** 16, **LoRA alpha** 32, **LoRA dropout** boş, yani arka uca göre…) ve quantization alanları (**Quantization** `4bit-nf4`, **Optimizer** `paged_adamw_8bit`…) LLM şablonlarındakiyle aynı varsayılan ve aralıklara sahiptir; [Eğitim parametreleri](/app/docs/egitim-parametreleri) bölümüne bakın.

#### Metrikler ve nasıl okunur

| Metrik | Hesap | Nasıl okunur |
|---|---|---|
| `eval/wer_raw` | `WER = (S + D + I) / N`: kelime düzeyinde düzenleme mesafesinin (yerine koyma, silme, ekleme) toplamı / referanstaki toplam kelime | 0 kusursuz. 1'i aşabilir (model çok fazla kelime eklerse) |
| `eval/cer_raw` | Aynı hesap karakter düzeyinde | Türkçe gibi eklemeli dillerde kelime hatası sert cezalandırılır; CER daha yumuşak bir tablo verir |
| `eval/wer_normalized` | Normalleştirmeden sonra WER | Varsayılan checkpoint ve erken durdurma metriği. Noktalama ve büyük/küçük harf farkını hata saymaz |
| `eval/cer_normalized` | Normalleştirmeden sonra CER | — |

Normalleştirme: Unicode NFKC, küçük harf, noktalamanın temizlenmesi, fazla boşluğun silinmesi; **Türkçe normalleştirme** açıksa buna Türkçe I/İ düzeltmesi ve tek başına yazılmış bazı sayıların (0–10, onluklar, 100, 1000) yazıya çevrilmesi eklenir. Ham ve normalize değerler ayrı raporlanır. Referans metin boşsa hata oranı tanımsızdır; 0 yazılmaz, metrik hiç üretilmez.

#### Mac ve Spark notları

- Mac'te bitsandbytes olmadığı için platform, formu açarken bu makinede varsayılanı `quantization = none` ve `optim = adamw_torch` yapar (bf16 değil, Mac'te fp32 LoRA). 4-bit seçmek ön-uçuşta engellenir.
- CUDA'lı makinelerde (NVIDIA kartlar, DGX Spark) 4-bit QLoRA varsayılanı korunur ve bf16 açılır.
- Whisper Large v3 büyük bir modeldir; önce Whisper Small ile deneyin.

## Embedding ince ayarı (`embedding-finetune`)

Metinleri, anlamca yakın olanlar vektör uzayında yakın düşecek şekilde kodlayan bir modeli kendi verinizle uyarlar.

#### Ne zaman kullanılır

- Anlamsal arama: bir sorguya en yakın belgeleri, anahtar kelime eşleşmesi olmadan bulmak.
- RAG'ın ilk aşaması: soruya uygun pasajları getirmek ([RAG — Bilgi erişimi](/app/docs/rag)).
- Kümeleme, tekrar eden kayıtları bulma, benzer olay eşleştirme.

Genel amaçlı embedding modeli sizin alanınızın terimlerini (iç sistem adları, kısaltmalar) iyi ayırt etmiyorsa bu şablonu kullanın.

#### Nasıl çalışır

Model, sentence-transformers yapısında kurulur: bir transformer, onun üstünde bir **havuzlama** katmanı (token vektörlerinden tek cümle vektörü) ve isteğe bağlı bir **normalleştirme** katmanı (vektörü birim uzunluğa getirir). Eğitim **contrastive** (karşıtlıklı) öğrenmedir: model, bir `anchor` metni ile onun `positive` eşini yakınlaştırmayı, ilgisiz metinlerden uzaklaştırmayı öğrenir.

Üç kayıp seçeneği:

- **`multiple_negatives_ranking`** (varsayılan): batch içindeki her anchor için doğru positive bir "sınıf", batch'teki diğer positive'ler (ve verideki `negative`'ler) yanlış sınıflar gibi ele alınır. Bu yüzden batch büyüdükçe her örnek daha çok negatife karşı öğrenir. Platform `negative` kolonunu yalnızca train bölümündeki **her** satırda negatif varsa kullanır; tek bir satırda eksikse bütün negatifler yok sayılır ve yalnızca batch içi negatiflerle eğitilir.
- **`triplet`**: anchor–positive mesafesi ile anchor–negative mesafesi arasında en az **Üçlü marjı** kadar fark olmasını ister. Her satırda `negative` zorunludur; eksik satır varsa iş durur.
- **`cosine`**: platform her satırdan `(anchor, positive) = 1.0` ve `negative` varsa `(anchor, negative) = 0.0` çiftleri kurar; model kosinüs benzerliğini bu değerlere yaklaştırır.

> **Teknik ayrıntı:** `multiple_negatives_ranking` kaybında negatifler cihazdaki batch'ten gelir. Genel bilgi olarak, **Gradyan biriktirme adımı** etkin batch'i büyütür ama batch içi negatif sayısını artırmaz; negatif sayısını **Cihaz başına batch** belirler.

#### Veri formatı

JSONL. `negative` isteğe bağlıdır (metin ya da `null`).

```json
{"anchor": "SSH brute force nasıl tespit edilir?", "positive": "Kısa sürede çok sayıda başarısız SSH girişi brute force göstergesidir.", "negative": "Yazıcı kuyruğu nasıl temizlenir?"}
{"anchor": "VPN bağlantısı kopuyor", "positive": "VPN istemcisinde MTU değerini düşürmek kopmaları azaltır.", "negative": null}
```

#### Parametreler

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Azami dizi uzunluğu (token)** (`max_seq_length`) | 256 | 32–8192 (üst sınır modelin konum tablosudur; BERT'te 512, aşan değeri ön kontrol reddeder) | Her metnin kesildiği uzunluk | Pasajlarınız uzunsa |
| **Kayıp fonksiyonu** (`loss`) | `multiple_negatives_ranking` | multiple_negatives_ranking · triplet · cosine | Yukarıda anlatılan üç amaç | Her satırda zor negatifiniz varsa `triplet` deneyin |
| **Üçlü marjı** (`triplet_margin`) | 0.5 | 0–5 | Yalnızca `triplet` kaybında kullanılır | — |
| **Havuzlama** (`pooling`) | `mean` | mean · cls · max | Token vektörlerinden cümle vektörü üretme biçimi | Taban model belirli bir havuzlamayla eğitildiyse onu seçin |
| **Embeddingleri normalleştir** (`normalize_embeddings`) | açık | açık · kapalı | Vektörleri birim uzunluğa getirir; nokta çarpımı kosinüs benzerliği olur | Genelde açık kalır |
| **Değerlendirme k değerleri** (`eval_k_values`) | [1, 5, 10] | 1–6 değer, her biri 1–100 | `recall@k` hangi k'ler için raporlanacak | Uygulamanız ilk kaç sonucu gösteriyorsa |
| **Cihaz başına batch** (`per_device_batch_size`) | 16 | 1–64 | Ortak alan; bu şablonda negatif sayısını da belirler | — |
| **Gradyan biriktirme adımı** (`gradient_accumulation_steps`) | 1 | 1–64 | Ortak alan | — |
| **Öğrenme oranı** (`learning_rate`) | 2e-5 | 1e-6 – 1e-3 | Ortak alan | — |
| **Gradyan checkpoint** (`gradient_checkpointing`) | kapalı | — | Ortak alan | — |

Bu şablonda **En iyi model metriği** alanı yoktur; checkpoint'ler doğrulama kaybına (`eval_loss`) göre izlenir.

#### Metrikler ve nasıl okunur

- **Eğitim sırasında:** **Değerlendirme aralığı (adım)** 0 değilse ve doğrulama bölümü varsa, doğrulama kaybı (`eval/loss`) eğri olarak gelir.
- **Eğitim sonunda:** doğrulama bölümündeki her anchor, doğrulama bölümündeki **bütün** positive'ler arasında sıralanır (benzerlik: vektörlerin nokta çarpımı). Doğru positive'in sırası `r` ise:
  - `eval/recall@k`: doğru positive'in ilk k içinde olduğu anchor oranı. Her anchor'ın tek positive'i olduğu için bu, isabet oranıyla (hit rate@k) aynıdır.
  - `eval/mrr`: `MRR = ortalama(1 / r)`. Doğru sonuç hep birinci sıradaysa 1; ortalama ikinci sıradaysa yaklaşık 0.5. Kesme yoktur, bütün sıralama üzerinden hesaplanır.

> **Dikkat:** Aday havuzu doğrulama bölümünün kendisidir. Doğrulama bölümü büyüdükçe görev zorlaşır ve skor düşer. İki koşunun recall@k ve MRR değerlerini yalnızca **aynı veri seti versiyonu ve aynı bölünme** üzerinde karşılaştırın.

#### Mac ve Spark notları

Mac'te fp32, CUDA'da bf16. Katalogdaki iki modelden BGE-M3, Multilingual E5 Small'dan büyüktür. Bellek darsa önce **Azami dizi uzunluğu**'nu, sonra batch'i düşürün; batch'i düşürmenin `multiple_negatives_ranking` kaybında negatif sayısını da azalttığını unutmayın.

## Yeniden sıralama (`cross-encoder-rerank`)

Bir sorgu ile bir belgeyi **birlikte** okuyup tek bir uygunluk puanı veren modeli eğitir.

#### Ne zaman kullanılır

- Arama hattının ikinci aşaması: embedding modeli ilk N adayı hızla getirir, cross-encoder bu adayları yeniden sıralar.
- RAG'da en alakalı pasajları üste çıkarmak.
- Soru–cevap eşleştirme, yinelenen bilet tespiti gibi çift puanlama işleri.

#### Nasıl çalışır

Embedding modeli (bi-encoder) sorgu ve belgeyi **ayrı ayrı** kodlar; hızlıdır ama ikisi arasındaki kelime düzeyindeki etkileşimi göremez. Cross-encoder ikisini tek girdi olarak (`[CLS] sorgu [SEP] belge [SEP]`) aynı ileri geçişe verir ve tek bir skor üretir. Daha doğrudur, ama her çift için ayrı hesap gerektirdiği için milyonlarca belgeyi taramak yerine az sayıda adayı sıralamakta kullanılır.

- Model, tek çıkışlı bir sınıflandırma başlığıyla kurulur (`num_labels = 1`).
- Uzunluk aşılırsa **sorgu korunur, belge kesilir**.
- Train bölümünde her sorgunun bütün pozitifleri tutulur, negatifleri **Sorgu başına negatif sayısı**'na kadar seed'li rastgele seçimle azaltılır. Doğrulama bölümüne bu sınır uygulanmaz.
- Train bölümünde hem pozitif hem negatif çift bulunmalıdır; yoksa iş durur.

Kayıp seçenekleri:

- **`binary_cross_entropy`** (varsayılan): her çift bağımsız, skor sigmoid'den geçirilip etiketle karşılaştırılır.
- **`mse`**: sigmoid(skor) ile etiket arasındaki kare hata; 0–1 arası dereceli etiketleri doğrudan uydurur.
- **`margin_ranking`**: batch içindeki her pozitif–negatif çifti için `max(0, marj − (skor_pozitif − skor_negatif))`. Batch'te yalnızca tek sınıf varsa o batch için BCE'ye düşülür.

#### Veri formatı

JSONL. `label` 0 ile 1 arasında bir sayıdır: ikili (0/1) ya da dereceli (ör. 0.5). 0.5 ve üstü "ilgili" sayılır.

```json
{"query": "SSH brute force tespiti", "document": "Kısa sürede çok sayıda başarısız SSH girişi brute force göstergesidir.", "label": 1}
{"query": "SSH brute force tespiti", "document": "Yazıcı kuyruğu nasıl temizlenir?", "label": 0}
```

Veri doğrulaması iki durumda uyarı verir: hiç negatif çift yoksa ve sorgu başına ortalama belge sayısı 2'den azsa.

#### Parametreler

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Azami dizi uzunluğu (token)** (`max_seq_length`) | 384 | 64–8192 (üst sınır modelin konum tablosudur) | Sorgu + belge birlikte bu uzunluğa sığmalı; belge kesilir | Belgeleriniz uzun ve ilgili kısım sonda olabiliyorsa |
| **Kayıp fonksiyonu** (`loss`) | `binary_cross_entropy` | binary_cross_entropy · mse · margin_ranking | Yukarıdaki üç amaç | Dereceli etiketlerde `mse`; sıralamayı doğrudan optimize etmek için `margin_ranking` |
| **Marj** (`margin`) | 0.1 | 0–2 | Yalnızca `margin_ranking` kaybında kullanılır | — |
| **Değerlendirme k değerleri** (`eval_k_values`) | [1, 5, 10] | 1–6 değer, her biri 1–100 | MRR@k ve nDCG@k hangi k'ler için hesaplanacak | Uygulamanız ilk kaç sonucu gösteriyorsa |
| **Sorgu başına negatif sayısı** (`negatives_per_query`) | 4 | 1–64 | Train'de sorgu başına en fazla bu kadar negatif tutulur | Zor negatifleriniz çoksa artırın; eğitim süresi uzar |
| **Aktivasyon** (`activation`) | `sigmoid` | sigmoid · identity | Eğitimi değiştirmez; kaydedilen modelin yanındaki `rerank_config.json` dosyasına skorun nasıl yorumlanacağını yazar (`sigmoid` → 0–1 aralığı) | Skoru ham logit olarak kullanacaksanız `identity` |
| **Cihaz başına batch** (`per_device_batch_size`) | 16 | 1–128 | Ortak alan | — |
| **Gradyan biriktirme adımı** (`gradient_accumulation_steps`) | 1 | 1–64 | Ortak alan | — |
| **Öğrenme oranı** (`learning_rate`) | 2e-5 | 1e-6 – 1e-3 | Ortak alan | — |
| **Gradyan checkpoint** (`gradient_checkpointing`) | kapalı | — | Ortak alan | — |

Bu şablonda **En iyi model metriği** alanı yoktur: model seçimi, erken durdurma ve checkpoint metriği her zaman `ndcg_at_10`'dur; k listesinde 10 yoksa listedeki en büyük k kullanılır.

#### Metrikler ve nasıl okunur

Sıralama metrikleri **sorgu başına** hesaplanır ve sorgular üzerinden ortalanır. En az bir ilgili belgesi olan sorgular hesaba girer; sayıları `eval/evaluated_queries` olarak yazılır.

| Metrik | Hesap | Nasıl okunur |
|---|---|---|
| `eval/ndcg_at_k` | `DCG@k = Σ etiket_i / log2(i + 1)` (i: sıra), `nDCG@k = DCG@k / ideal DCG@k` | 1 = belgeler ideal sırada. Dereceli etiketleri hesaba katar (kazanç, etiketin kendisidir) |
| `eval/mrr_at_k` | İlk ilgili belgenin sırası r ise `1 / r`; ilk k içinde yoksa 0; sorgular üzerinden ortalama | Kullanıcı ilk doğru sonucu ne kadar yukarıda görüyor |
| `eval/pair_accuracy` | sigmoid(skor) ≥ 0.5 tahmininin, etiket ≥ 0.5 ile uyuşma oranı | Çift düzeyinde, sıralamadan bağımsız |
| `eval/pair_f1` | Aynı ikili tahminle F1 | — |
| `eval/loss` | Çiftler üzerinden kayıp | Düşük kayıp kötü sıralamayla birlikte görülebilir; model seçimi bu yüzden nDCG'ye göre yapılır |

Doğrulama bölümünde hiç ilgili çift yoksa sıralama metrikleri hesaplanamaz: uyarı yazılır; erken durdurma açıksa iş durur.

#### Mac ve Spark notları

Encoder boyutunda bir modeldir (BGE Reranker v2 M3 daha büyüktür). Mac'te fp32, CUDA'da bf16.

## Tablo sınıflandırma (`tabular-classification`)

Satırları sayısal ve kategorik kolonlardan oluşan tablo verisinde sınıf tahmin eder. Derin öğrenme değil, gradyan artırmalı karar ağaçları (gradient boosting) kullanır.

#### Ne zaman kullanılır

- Ağ akış kayıtlarından saldırı tespiti (bayt sayısı, port, protokol, süre…).
- Dolandırıcılık, kayıp müşteri (churn), risk skorlama.
- Laboratuvar değerlerinden tanı sınıfı tahmini.

Veriniz zaten bir tabloysa (her kolon bir özellik) bu şablonla başlayın. Genel bilgi: bu boyuttaki yapılandırılmış problemlerde gradient boosting derin öğrenmeden hem daha hızlı hem daha isabetlidir; GPU da gerektirmez.

#### Nasıl çalışır

Gradient boosting, ağaçları **sırayla** ekler: her yeni ağaç, o ana kadarki ağaçların topluca yaptığı hatayı düzeltmeye çalışır. Her ağacın katkısı **Öğrenme oranı** ile küçültülür (shrinkage); bu yüzden düşük öğrenme oranı daha çok ağaç ister ama genelde daha iyi genellenir (genel bilgi). Doğrulama bölümü varsa **erken durdurma**, seçilen metrikte belirli sayıda tur iyileşme görülmezse ağaç eklemeyi bırakır; kullanılan ağaç sayısı `train/estimators_used` olarak raporlanır.

Dört algoritma vardır:

- **`lightgbm`** (varsayılan): yaprak bazlı büyüyen ağaçlar; kategorik kolonları ve eksik değeri yerel olarak işler.
- **`xgboost`**: histogram yöntemiyle (`tree_method = hist`) seviye bazlı ağaçlar; kategorikleri ve eksik değeri yerel olarak işler.
- **`random_forest`**: bağımsız ağaçların ortalaması (scikit-learn). Boosting değildir.
- **`logistic_regression`**: standartlaştırma + lojistik regresyon (scikit-learn). Doğrusal bir taban çizgisi olarak kullanışlıdır.

Ön işleme:

- Bir kolon, boş olmayan **bütün** değerleri sayıysa sayısal; tek bir metin değeri bile varsa kategoriktir.
- Kategori seviyeleri train bölümünden öğrenilir. Doğrulamada train'de görülmemiş bir seviye, `native` kodlamada eksik değer, `ordinal` kodlamada −1 sayılır.
- `one_hot` 2000'den fazla kolon üretirse uyarı yazılır.

#### Veri formatı

JSONL. `label` zorunludur; diğer bütün alanlar özellik kolonudur ve adları serbesttir. Eksik değer `null` ile verilir. Bütün satırların aynı kolonları taşıması beklenir; farklı kolon kümeleri uyarı üretir.

```json
{"bytes_out": 51234, "duration_s": 3.2, "dst_port": 22, "proto": "tcp", "failed_logins": 14, "label": "attack"}
{"bytes_out": 1880, "duration_s": 0.4, "dst_port": 443, "proto": "tcp", "failed_logins": null, "label": "benign"}
```

#### Parametreler

Bu şablon ortak eğitim alanlarını (epoch, batch, zamanlayıcı…) **kullanmaz**; alanlarının tamamı aşağıdadır.

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Algoritma** (`algorithm`) | `lightgbm` | lightgbm · xgboost · random_forest · logistic_regression | Model ailesi | Taban çizgi için `logistic_regression`; karşılaştırma için `xgboost` |
| **Seed** (`seed`) | 42 | 0 – 2³¹−1 | Rastgelelik tohumu | Sonucun seed'e duyarlılığını görmek için |
| **Ağaç sayısı** (`n_estimators`) | 400 | 10–10 000 | Ağaç (boosting turu) üst sınırı | Erken durdurma açıkken bir üst sınırdır; düşük öğrenme oranında artırın |
| **Öğrenme oranı** (`learning_rate`) | 0.05 | 0.0001–1.0 | Her ağacın katkı çarpanı (sinir ağlarındaki öğrenme oranıyla aynı şey değildir) | Düşürmek daha çok ağaç ve daha uzun eğitim ister |
| **Azami ağaç derinliği** (`max_depth`) | −1 | −1 – 64 | Ağaç derinliği sınırı; −1 sınırsız demektir | Aşırı öğrenme varsa sınırlayın |
| **Yaprak sayısı** (`num_leaves`) | 31 | 2–4096 | Ağaç başına yaprak üst sınırı; LightGBM'in asıl kapasite ayarı | Daha ince etkileşimler için artırın; aşırı öğrenme riski artar |
| **Yapraktaki asgari örnek** (`min_child_samples`) | 20 | 1–10 000 | Bir yaprakta olması gereken en az örnek | Aşırı öğrenmeye karşı artırın |
| **Alt örnekleme oranı** (`subsample`) | 0.9 | 0'dan büyük – 1.0 | Her ağaçta kullanılan satır oranı | Düzenlileştirme için düşürün |
| **Ağaç başına kolon oranı** (`colsample_bytree`) | 0.9 | 0'dan büyük – 1.0 | Her ağaçta kullanılan kolon oranı | Çok kolonlu veride düşürün |
| **L2 düzenlileştirme (lambda)** (`reg_lambda`) | 0.0 | 0–100 | Yaprak ağırlıklarına L2 cezası | Aşırı öğrenme varsa artırın |
| **Erken durdurma turu** (`early_stopping_rounds`) | 50 | 0–1000 | Bu kadar tur iyileşme yoksa durur; 0 kapalı | Doğrulama bölümü gerekir |
| **Sınıf ağırlıklandırma** (`class_weighting`) | `balanced` | none · balanced | Dengeli sınıf ağırlıkları; **bu şablonda varsayılan açıktır** | Sınıflar dengeliyse `none` |
| **Kategorik kodlama** (`categorical_encoding`) | `native` | native · ordinal · one_hot | Metin kolonlarının modele çevrilmesi | `random_forest` ve `logistic_regression` `native`'i desteklemez; seçim reddedilir |
| **Eksik değer stratejisi** (`missing_strategy`) | `native` | native · median · zero | Boş sayısal hücreler: NaN olarak bırak / train medyanı / 0 | `random_forest` ve `logistic_regression` `native`'i desteklemez; seçim reddedilir |
| **En iyi model metriği** (`metric_for_best_model`) | `pr_auc` | f1_macro · pr_auc · roc_auc · logloss | Erken durdurmanın izlediği metrik | Dengesiz ikili problemde `pr_auc` doğru seçimdir |
| **Özellik önemi hesapla** (`compute_feature_importance`) | açık | açık · kapalı | Ağaçlarda modelin kendi önem değeri, lojistik regresyonda katsayıların mutlak büyüklüğü | — |
| **Permütasyon önemi hesapla** (`compute_permutation_importance`) | kapalı | açık · kapalı | Doğrulama bölümünde her özelliği 5 kez karıştırıp skordaki düşüşü ölçer | Daha güvenilirdir ama pahalıdır; kolon sayısı yüksekse kapalı tutun |
| **Checkpoint saklama** (`retention`) | en iyi 1, son 2 | her biri 0–10 | Saklanacak checkpoint sayısı | — |

Hangi parametre hangi algoritmada etkili (koddaki eşleme):

| Parametre | lightgbm | xgboost | random_forest | logistic_regression |
|---|---|---|---|---|
| `n_estimators` | ✓ | ✓ | ✓ | — |
| `learning_rate` | ✓ | ✓ | — | — |
| `max_depth` | ✓ (−1 sınırsız) | ✓ (0 ve altı → 6) | ✓ (0 ve altı → sınırsız) | — |
| `num_leaves` | ✓ | — | — | — |
| `min_child_samples` | ✓ | — (`min_child_weight = 1` sabit) | ✓ (yaprakta asgari örnek) | — |
| `subsample`, `colsample_bytree` | ✓ | ✓ | — | — |
| `reg_lambda` | ✓ | ✓ | — | ✓ (`C = 1 / reg_lambda`; 0 ise `C = 1`) |
| `early_stopping_rounds` | ✓ | ✓ | — | — |
| `class_weighting` | ✓ | ✓ (örnek ağırlığı) | ✓ | ✓ |

> **Not:** Erken durdurmanın izlediği metrik **En iyi model metriği**'dir. Kütüphanenin yerleşik karşılığı varsa (ör. ikili `pr_auc` için LightGBM `average_precision`, XGBoost `aucpr`) o kullanılır; yoksa (ör. `f1_macro`) raporlanan metrikle aynı hesabı yapan özel bir fonksiyon kullanılır.

#### Metrikler ve nasıl okunur

Hem train hem doğrulama bölümünde aynı metrikler hesaplanır (`train/...` ve `eval/...`):

| Metrik | Nasıl okunur |
|---|---|
| `pr_auc` | Ortalama kesinlik. İkilide pozitif sınıf için, çok sınıflıda sınıf başına bire-karşı-hepsi ve makro ortalama. Genel bilgi: %99,9'u negatif olan veride ROC-AUC iyimser görünür, PR-AUC görünmez. Varsayılan metrik budur |
| `roc_auc` | Rastgele seçilen bir pozitifin rastgele bir negatiften yüksek puan alma olasılığı. 0.5 rastgele |
| `f1_macro`, `f1_micro`, `accuracy` | En olası sınıfa göre (eşik 0.5 değil, en yüksek olasılık) |
| `logloss` | Olasılıkların kalitesi; düşük iyi. Aşırı emin yanlış tahminleri sert cezalandırır |

- Bir bölümde tek sınıf varsa AUC tanımsızdır ve yazılmaz.
- Train ile doğrulama arasındaki `f1_macro` farkı 0.15'i aşarsa koşuya `overfitting_suspected` uyarısı düşer (ağaç derinliğini azaltmayı ya da düzenlileştirmeyi artırmayı önerir).
- Özellik önemi dosyaya yazılır, ilk 10 özellik koşu loguna basılır.

#### Mac ve Spark notları

- GPU kullanmaz; konteynere GPU verilmez. Yine de iş, diğer eğitimler gibi **`gpu` kuyruğuna** girer ve sıradaki GPU işlerini bekler.
- Bu şablon devam ettirmeyi (resume) desteklemez ve taban model istemez.
- Betik `torch`'u içe aktarmaz: macOS'ta torch ile LightGBM'in aynı süreçte iki ayrı OpenMP kütüphanesi yüklemesi çökmeye yol açar.

## LLM şablonları

Üç şablon bir dil modelini (causal LM) LoRA ile eğitir ve çıktı olarak bir **LoRA adaptörü** üretir. Ortak alanları (quantization, LoRA, optimizer, eğitim arka ucu, sohbet şablonu…) ve her LLM parametresinin ayrıntısı [Eğitim parametreleri](/app/docs/egitim-parametreleri) bölümünde. Burada yalnızca şablonların ne işe yaradığını ve farklarını özetliyoruz.

Üçünde de ortak olanlar:

- Tokenizasyon önizlemesi zorunludur: hangi token'ların kayba girdiğini gösteren önizlemeyi onaylamadan iş kuyruğa alınmaz.
- **Önceki bir versiyondan başla** yalnızca bu üç şablonda vardır (ör. SFT çıktısının üstüne tercih eğitimi). Kaynak versiyon aynı taban modelden ve aynı projeden olmalıdır.
- Kaynağın adaptörü kendi ayarlarıyla yüklenir: `lora_r`, `lora_alpha`, `lora_dropout` ve hedef katmanlar kaynaktan gelir, iş kaydına ve VRAM tahminine de onlar yazılır. Formda farklı bir değer girdiyseniz ön-uçuş hangi alanın kaynaktan alındığını bir notla söyler (`init_from_adapter_settings`); diğer alanlar (öğrenme oranı, epoch, batch…) formdan gelir.
- **Eğitim arka ucu** (`auto` · `hf` · `unsloth`) yalnızca bu üç şablonda vardır. NVIDIA düğümünde Unsloth imajı hazırsa `auto` Unsloth'u seçebilir; Mac'te her zaman Hugging Face yolu kullanılır.
- Quantization varsayılanı `auto`'dur: model bf16'ya sığıyorsa bf16 LoRA, sığmıyorsa 4-bit NF4 (QLoRA); optimizer `paged_adamw_8bit`. Gerekçe: sunulan model adaptörü bf16 tabana takar, QLoRA adaptörü orada kalite kaybeder ([Eğitim parametreleri](/app/docs/egitim-parametreleri)). Mac'te bitsandbytes olmadığı için form bu makinede `quantization = none` ve `optim = adamw_torch` ile açılır.

### LLM SFT (`llm-sft-lora`)

Talimat ya da sohbet verisiyle bir dil modelini istediğiniz biçimde yanıt vermeye alıştırır (supervised fine-tuning). Örnek: SOC analistinin sorduğu sorulara kurum formatında özet üretmek, log satırından saldırı türünü açıklamalı çıkarmak.

- **Veri:** `instruction` (`instruction`, isteğe bağlı `input`, `output`), `messages` (rol–içerik listesi) ya da `sharegpt` (`conversations`).
- **Kayıp:** varsayılan olarak yalnızca yanıt token'ları kayba girer (**Yalnızca yanıttan öğren**); istem maskelenir.
- **Şablona özgü alanlar:** veri formatı, azami dizi uzunluğu (varsayılan 1024, 128–1.048.576; gerçek sınırı modelin bağlamı ve bellek tahmini belirler), sohbet şablonu kaynağı, pad/EOS token, dolgu yönü, sistem istemi, örnekleri paketleme, NEFTune gürültüsü ve periyodik üretim örnekleme alanları.
- **Metrik:** doğrulama kaybı (`eval/loss`). Eğitim sırasında belirlenen istemlerle **üretim örnekleri** de toplanır; sayının söylemediğini çıktı gösterir.

```json
{"instruction": "Aşağıdaki uyarıyı tek cümlede özetle.", "input": "SSH brute force denemesi tespit edildi: 203.0.113.7", "output": "203.0.113.7 adresinden SSH'a parola deneme saldırısı yapıldı."}
```

### LLM tercih optimizasyonu (`llm-orpo-lora`)

SFT sonrasındaki hizalama adımıdır: aynı istem için iki yanıttan hangisinin tercih edildiğini öğretir (ton, güvenlik, format, ret davranışı).

- **Veri:** `preference` (`prompt`, `chosen`, `rejected`, isteğe bağlı `system`).
- **Yöntem** (`method`): `orpo` (varsayılan; referans model gerektirmez, tek model bellekte tutulur), `dpo` (referans, adaptörü kapatılmış taban modelin kendisidir; ikinci bir model yüklenmez ve referans olasılıkları varsayılan olarak eğitimden önce hesaplanır), `kto` (her çift iki ayrı "istenen / istenmeyen" örneğe açılır; **Cihaz başına batch** en az 2 olmalıdır).
- **Ortak alanların farklı varsayılanları:** öğrenme oranı 5e-6 (1e-7 – 1e-3), epoch 1.0 (0.1–10).
- **Azami dizi uzunluğu** (`max_seq_length`): varsayılan 1024, aralık 128–1.048.576; gerçek sınırı modelin bağlamı ve bellek tahmini belirler. Tercih eğitiminde istem iki yanıtla birlikte işlendiği için bellek SFT'dekinin yaklaşık iki katıdır.
- **Metrikler:** TRL'nin yönteme göre raporladığı tercih metrikleri; ör. `eval/rewards/accuracies` (seçilen yanıtın reddedilenden yüksek ödül aldığı çift oranı), `eval/rewards/margins`, `eval/loss`.

```json
{"prompt": "Şüpheli e-postayı nasıl doğrularım?", "chosen": "Gönderen alan adını ve bağlantı hedefini kontrol edin; şüpheliyse SOC'a iletin.", "rejected": "Eki açıp içine bakın."}
```

### LLM devam eğitimi (`llm-continued-pretrain`)

Etiketsiz ham metinle modelin alan diline uyum sağlamasını sağlar (continued pretraining). Örnek: siber güvenlik raporları, iç wiki sayfaları, klinik notlar. Talimat verisi gerekmez.

- **Veri:** `raw-text` (`text`).
- **Kayıp:** SFT'den farkı, maske yoktur; bütün token'lar kayba girer.
- **Şablona özgü alanlar:** azami dizi uzunluğu (varsayılan 1024, 128–1.048.576; gerçek sınırı modelin bağlamı ve bellek tahmini belirler), örnekleri paketleme (varsayılan açık), belge sonuna EOS ekleme (açık), gömmeleri de eğitme (kapalı). Ortak alanlardan öğrenme oranı 1e-4 (1e-7 – 1e-3), epoch 1.0 (0.1–10), ısınma oranı 0.02.
- **Metrikler:** `eval/loss` ve ondan türetilen `eval/perplexity` (`perplexity = e^kayıp`). Perplexity, modelin doğrulama metnini ne kadar "şaşırarak" okuduğudur; düşük iyidir.

```json
{"text": "Fidye yazılımı olaylarında ilk adım, etkilenen uç noktaların ağdan yalıtılmasıdır..."}
```

> **İpucu:** Tipik LLM hattı CPT (isteğe bağlı) → SFT → ORPO/DPO sırasıyla kurulur; her adım bir öncekinin versiyonundan **Önceki bir versiyondan başla** ile başlatılabilir.

## Yalnızca değerlendirme (`evaluation-only`)

Bu şablon eğitim yapmaz: platformun **değerlendirme hattının** konteynerini (imaj `akort/training-evaluation:1`, betik `evaluate.py`) tanımlar. Mevcut bir model versiyonunu ya da çıkarım oturumunu bir değerlendirme setinde ölçer ve rapor üretir.

- **Yeni eğitim** formunda şablon listesinde **Değerlendirme** grubunda görünür, ama oradan başlatılamaz: ön-uçuş `template_not_trainable` hatası verir ve değerlendirmenin **Değerlendirmeler** sayfasından başlatılması gerektiğini söyler. Hiperparametre taraması formunda listelenmez.
- Değerlendirme, Değerlendirmeler sayfasında oluşturulan değerlendirme setinin ayarlarıyla ve başlatma diyaloğunda seçilenlerle (hedef model, karşılaştırma tabanı, yargıç…) koşar. Değerlendirme hattı test bölümünü varsayılan olarak kullanır.
- Devam ettirmeyi desteklemez ve taban model istemez.

Şablonun şemasında tanımlı alanlar ve şemadaki varsayılanları:

| Alan | Şemadaki varsayılan | Şemadaki aralık | Ne yapar |
|---|---|---|---|
| **Karşılaştırma tabanı** (`baseline`) | `majority` | majority · random · previous_version · none | Modelin hangi basit tabana karşı ölçüleceği |
| **Taban çizgi model versiyonu** (`baseline_model_version_id`) | — | — | `previous_version` için karşılaştırılacak versiyon |
| **Hata analizi örnek sayısı** (`error_analysis_top_n`) | 50 | 0–500 | Raporda saklanacak hatalı örnek sayısı |
| **TPR çalışma noktaları** (`tpr_operating_points`) | [0.90, 0.95, 0.99] | en fazla 6 değer | Bu TPR'lerde FPR raporlanır |
| **Kalibrasyon hesapla** (`compute_calibration`) | kapalı | açık · kapalı | Kalibrasyon analizi |
| **Alt grup alanı** (`subgroup_field`) | — | en fazla 80 karakter | Metriklerin hangi alana göre alt gruplara bölüneceği |
| **Üretim uzunluğu (token)** (`generation_max_new_tokens`) | 128 | 16–1024 | Üretken modellerde yanıt uzunluğu |
| **Azami örnek sayısı** (`max_samples`) | — | 1–1 000 000 | Değerlendirilecek örnek üst sınırı |
| **Azami dizi uzunluğu (token)** (`max_seq_length`) | 256 | 32–1.048.576 | Girdi uzunluk sınırı; kodlayıcıda modelin konum tablosuyla sınırlanır |
| **Cihaz başına batch** (`per_device_batch_size`) | 8 | 1–64 | Değerlendirme batch'i |
| **Quantization** (`quantization`) | `auto` | auto · 4bit-nf4 · 8bit · none | Modelin yüklenme hassasiyeti; `auto` sunulan hassasiyet (bf16), bellek yetmezse 4-bit |
| **Seed** (`seed`) | 42 | 0 – 2³¹−1 | Rastgelelik tohumu |

> **Not:** Değerlendirme bu alanları değerlendirme setinin ayarından okur. Çalıştırma ayarları (seed, azami dizi uzunluğu, batch, azami örnek sayısı, üretim uzunluğu, alt grup alanı) set oluşturulurken bu şemaya göre doğrulanır; koşu gerçekten kullandığı değerleri kaydeder, böylece raporda neyin uygulandığı görünür. Ayrıntı: [Değerlendirme](/app/docs/degerlendirme).

## Hangi şablonu seçmeliyim?

| Sorunuz | Şablon |
|---|---|
| Bir metni (log satırı, e-posta, bilet) önceden belli etiketlerden birine ayırmak istiyorum | `text-classification` |
| Bir metne aynı anda birden çok etiket vermek istiyorum | `text-classification`, **Problem tipi** = `multi_label` |
| Metnin içindeki parçaları (IP, kullanıcı, CVE, kişi, kurum) bulmak istiyorum | `token-classification` |
| Görselleri (ekran görüntüsü, belge fotoğrafı) sınıflamak istiyorum | `vision-classification` |
| Ses kaydının ne tür bir kayıt olduğunu bulmak istiyorum | `audio-classification` |
| Konuşmayı yazıya dökmek istiyorum | `asr-whisper-lora` |
| Anlamsal arama ya da RAG için benzer metinleri yakınlaştırmak istiyorum | `embedding-finetune` |
| Aramanın getirdiği adayları daha doğru sıralamak istiyorum | `cross-encoder-rerank` |
| Verim zaten kolonlu bir tablo (akış kaydı, laboratuvar sonucu) | `tabular-classification` |
| Bir dil modelinin talimata uygun, belirli formatta yanıt vermesini istiyorum | `llm-sft-lora` |
| SFT'li modelin iki yanıttan iyisini tercih etmesini (ton, güvenlik) istiyorum | `llm-orpo-lora` |
| Elimde yalnızca etiketsiz alan metni var; modelin bu dili öğrenmesini istiyorum | `llm-continued-pretrain` |
| Eğitim yapmadan mevcut bir modeli ölçmek istiyorum | Değerlendirmeler sayfası (`evaluation-only` arka planda koşar) |

Kararsız kaldığınız durumlar için birkaç genel öneri (genel ML pratiği, platform kuralı değil):

- Sınıflandırma için LLM mi, encoder mı? Çıktı sabit bir etiket kümesiyse önce `text-classification`'ı deneyin. Daha az bellek ister, daha hızlı eğitilir ve F1/PR-AUC ile doğrudan ölçülür. Çıktı serbest metinse (açıklama, özet) SFT gerekir.
- Embedding mi, cross-encoder mı? Çoğu zaman ikisi birlikte: embedding geniş havuzdan aday getirir, cross-encoder sıralar. Yalnızca birini eğitecekseniz ve aday havuzunuz büyükse embedding'den başlayın.
- Tablo verisini metne çevirip LLM'e vermek genelde gradient boosting'den hem pahalı hem zayıftır; tabloysa `tabular-classification` ile başlayın.
- Etiketli veriniz yoksa önce etiketleyin: [Veri setleri ve etiketleme](/app/docs/veri).

## Kontrol listesi

- Veri setinin formatı şablonun kabul ettiği format mı? (Değilse formda listelenmez.)
- Veri setinde doğrulama bölümü var mı? Yoksa doğrulama metrikleri üretilmez; erken durdurma açıksa iş başlangıçta durur.
- Dengesiz veride **En iyi model metriği** accuracy değil, `f1_macro` ya da `pr_auc` mı?
- NER'de **Etiket şeması** verinin şemasıyla uyuşuyor mu?
- ASR'de Türkçe olmayan veride **Türkçe normalleştirme** kapalı mı?
- Görselde yön anlam taşıyorsa **Rastgele yatay çevirme** kapalı mı?
- Tabloda `random_forest` / `logistic_regression` için kategorik kodlama ve eksik değer stratejisi `native` dışında bir değer mi?
- Parametre seçiminden emin değilseniz bir [hiperparametre taraması](/app/docs/taramalar) planlayın.
