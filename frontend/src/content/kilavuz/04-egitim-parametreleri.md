# Eğitim parametreleri

Bu bölüm, [Yeni eğitim](/app/runs/new) formundaki **Ayarlar** panelinde gördüğünüz LLM eğitim parametrelerini tek tek anlatır: her biri ne yapar, platformdaki varsayılanı ve izin verilen aralığı nedir, değiştirince ne olur ve eğitim konteyneri onu tam olarak nasıl uygular. Önce kayıp, batch, öğrenme oranı ve LoRA gibi temel kavramları kuruyoruz. Ardından alanları tek tek ele alıyor, platformun bu alanlar için verdiği yardımları (varsayılanlar, VRAM ve süre tahmini, otomatik düzeltmeler) gösteriyoruz. Bölüm, sık karşılaşılan durumlar için tariflerle ve metrik grafiklerinin nasıl okunacağıyla bitiyor.

> **Not:** Varsayılanlar ve aralıklar doğrudan şablon yapılandırmalarından (`backend/app/templates/`), davranışlar ise konteynerde koşan eğitim kodundan (`training/`) alınmıştır. "Genel bilgi" diye işaretlenen öneriler literatürdeki yaygın uygulamadır; platformun dayattığı bir kural değildir.

## Temel kavramlar

Bu kısım hiç model eğitmemiş okur içindir. Parametreleri zaten tanıyorsanız [Ayarlar panelinde parametreler](#ayarlar-panelinde-parametreler) başlığına geçebilirsiniz.

### Kayıp (loss) ve gradyan inişi

Sezgi: Kayıp, modelin tahmininin doğru cevaptan ne kadar uzak olduğunu ölçen tek bir sayıdır. Eğitim, bu sayıyı küçültmek için modelin ağırlıklarını çok sayıda küçük adımla değiştirmektir.

Dil modellerinde kayıp *çapraz entropidir*. Model her konumda bir sonraki token için olasılık dağılımı üretir; kayıp, doğru token'a verilen olasılığın negatif logaritmasının, kayba dahil edilen token'lar üzerindeki ortalamasıdır:

```
loss = − (1 / N) × Σ log p(doğru token | önceki token'lar)
```

Model doğru token'a 1'e yakın olasılık verirse terim 0'a yaklaşır; 0'a yakın olasılık verirse terim büyür. **Perplexity** bu kaybın üstelidir: `perplexity = exp(loss)`. Kabaca "model her adımda kaç seçenek arasında kararsız kalıyor" sorusunun cevabıdır.

Gradyan inişi: Her adımda kaybın her ağırlığa göre türevi (gradyan) hesaplanır ve ağırlıklar gradyanın tersi yönünde küçük bir miktar kaydırılır:

```
w_yeni = w_eski − öğrenme_oranı × gradyan
```

Platformun optimizer seçeneklerinin çoğu AdamW ailesindendir (biri Adafactor). Bunlar ham gradyanı geçmiş gradyanların hareketli ortalamalarıyla ölçekler; ama fikir aynıdır: kaybı azaltan yönde, öğrenme oranıyla sınırlı bir adım.

### Batch, adım (step) ve epoch

- **Örnek:** Veri setinizdeki bir satır: bir talimat-yanıt çifti, bir sohbet, bir belge ya da bir tercih çifti.
- **Batch:** Tek bir ileri/geri geçişte birlikte işlenen örnekler. Platformda `per_device_batch_size`.
- **Gradyan biriktirme:** Birkaç küçük batch'in gradyanı toplanır, ağırlıklar ancak sonra güncellenir. Bellekte küçük batch tutarken büyük batch'in istatistiksel etkisi elde edilir. Platformda `gradient_accumulation_steps`.
- **Etkin batch:** Tek bir güncellemenin gördüğü örnek sayısı: `etkin batch = per_device_batch_size × gradient_accumulation_steps`. Platformun LLM varsayılanı `1 × 8 = 8`.
- **Adım (step):** Bir optimizer güncellemesi, yani bir etkin batch. Platformdaki "her N adımda" ayarlarının hepsi (değerlendirme, checkpoint, kayıt, örnek üretimi) bu adımları sayar, mikro-batch'leri değil.
- **Epoch:** Eğitim bölümünün tamamının bir kez gezilmesi.

```
epoch başına adım ≈ eğitim satırı ÷ etkin batch   (yukarı yuvarlanır)
toplam adım       ≈ epoch başına adım × num_epochs (max_steps verilmişse en fazla max_steps)
```

Örnek: 300 eğitim satırı ve etkin batch 8 ise epoch başına ⌈300 / 8⌉ = 38 adım, 3 epoch'ta 114 adım eder.

### Öğrenme oranı

Sezgi: Her güncellemede ağırlıkların ne kadar kaydırılacağı. Çok büyükse model iyi noktanın "üstünden atlar": kayıp sıçrar, hatta sayısal olarak bozulur (NaN). Çok küçükse kayıp çok yavaş düşer ve bütçe, model öğrenmeden biter.

Öğrenme oranı eğitim boyunca sabit değildir. Platform bir *zamanlayıcı* kullanır: oran önce sıfırdan tepe değere çıkarılır (ısınma, warmup), sonra seçilen eğriyle azaltılır. Formdaki **Öğrenme oranı** bu tepe değerdir.

### Eğitim kaybı ve doğrulama kaybı

- **Eğitim kaybı** (`train/loss`): Modelin o sırada üzerinde güncellendiği batch'lerdeki kayıp. Model tam bu verilere göre ayarlandığı için iyimserdir.
- **Doğrulama kaybı** (`eval/loss`): Veri setinin doğrulama (validation) bölümünde, modelin hiç güncellenmediği örneklerde ölçülen kayıp. Genelleme hakkındaki asıl bilgi budur.

Train, validation ve test bölümleri veri seti versiyonu doğrulanırken platformda bir kez hesaplanır; eğitim konteyneri onları yeniden hesaplamaz, yalnızca uygular. Bölme ayarları için bkz. [Veri setleri ve etiketleme](/app/docs/veri).

### Aşırı öğrenme ve yetersiz öğrenme

| Durum | Eğrilerde ne görürsünüz | Ne anlama gelir |
|---|---|---|
| Yetersiz öğrenme (underfitting) | Eğitim ve doğrulama kaybı ikisi de yüksek ve hâlâ düşüyor | Bütçe ya da kapasite az: daha çok adım, daha yüksek öğrenme oranı, daha büyük rank |
| İyi uyum | İkisi birlikte düşer, sonra düzleşir; aradaki fark küçük | Burada durmak istersiniz |
| Aşırı öğrenme (overfitting) | Eğitim kaybı düşmeye devam eder, doğrulama kaybı bir dipten sonra yükselir | Model örnekleri ezberliyor: daha az epoch, erken durdurma, daha küçük rank, daha fazla dropout |

Genel bilgi: Birkaç yüz ile birkaç bin satırlık talimat setlerinde aşırı öğrenme genellikle 2. ya da 3. epoch'ta başlar.

### İnce ayar ve sıfırdan eğitim

Sıfırdan eğitim, rastgele ağırlıklardan başlayıp bir dil modelini çok büyük bir metin yığınıyla eğitmektir; tek bir iş istasyonunda ya da küçük bir sunucuda bir LLM için gerçekçi değildir. **İnce ayar** (fine-tuning) ise zaten dil bilen bir *taban modeli* kendi verinizle, küçük bir bütçeyle uyarlamaktır.

Platformdaki üç LLM şablonu da katalogdan seçtiğiniz bir taban modelden başlar ve tam model değil bir **LoRA adaptörü** üretir. Sıfırdan dil modeli ön-eğitimi platformda yoktur.

### Tam ince ayar, LoRA ve QLoRA

**Tam ince ayar:** Modelin bütün ağırlıkları güncellenir. Ağırlıklar, gradyanlar ve optimizer durumu birlikte tutulduğu için bellek ihtiyacı model boyutunun birkaç katıdır.

**LoRA (Low-Rank Adaptation):** Taban ağırlıklar dondurulur. Seçilen doğrusal katmanların yanına iki küçük matris eklenir ve yalnızca onlar eğitilir:

```
W' = W + (lora_alpha / lora_r) × B · A

W : d_out × d_in   dondurulmuş taban ağırlığı
A : r × d_in       eğitilen
B : d_out × r      eğitilen
```

- **Rank `r`** adaptörün kapasitesidir. d_in = d_out = 4096 ve r = 16 olan bir katmanda A ile B toplam 2 × 16 × 4096 = 131 072 parametre taşır; bu, W'nin yaklaşık 16,8 milyon parametresinin %0,8'idir.
- **Ölçek `lora_alpha / lora_r`**: Adaptörün çıktısı bu katsayıyla çarpılır. Platform standart ölçeği kullanır (rsLoRA kapalı); varsayılan `32 / 16 = 2`.
- Genel bilgi: PEFT, B matrisini sıfırla başlatır. Bu yüzden ilk adımda model taban modelle birebir aynıdır; adaptörün etkisi eğitimle sıfırdan büyür.
- **Hangi katmanlar:** Adaptör dikkat izdüşümlerine (`q_proj`, `k_proj`, `v_proj`, `o_proj`) ve isteğe bağlı olarak MLP izdüşümlerine (`gate_proj`, `up_proj`, `down_proj`) takılır. Seçim **Adapter katmanları** alanıyla yapılır.

**QLoRA:** Aynı LoRA; ama dondurulmuş taban model 4-bit (NF4) olarak yüklenir. Hesap sırasında 4-bit ağırlıklar anlık olarak 16-bit'e açılır; adaptör ve gradyanları yüksek hassasiyette kalır. Taban modelin bellekteki payı 16-bit'e göre kabaca dörtte bire iner. Platformda **Quantization** alanının `4bit-nf4` değeri QLoRA, `none` değeri 16-bit LoRA demektir. LLM şablonlarındaki varsayılan `auto`, ön kontrolde bellek tahminine bakarak ikisinden birini seçer: model bf16'ya sığıyorsa 16-bit LoRA, sığmıyorsa QLoRA.

> **Teknik ayrıntı:** Hugging Face yolunda adaptör `peft.LoraConfig(r, lora_alpha, lora_dropout, bias="none", task_type="CAUSAL_LM", target_modules, modules_to_save)` ile kurulur; quantization açıksa önce `prepare_model_for_kbit_training` uygulanır. Unsloth yolunda aynı değerler `FastLanguageModel.get_peft_model`'e geçer (`use_rslora=False`). Kaydedilen adaptör iki yolda da standart PEFT biçimindedir.

### SFT, tercih optimizasyonu ve devam eğitimi: hangisi ne zaman

| Şablon (arayüzdeki adı) | Ne öğretir | Veri formatı | Ne zaman |
|---|---|---|---|
| **LLM SFT (QLoRA/LoRA)**, `llm-sft-lora` | Bir isteme belirli bir biçim ve içerikte yanıt vermeyi | `instruction`, `messages`, `sharegpt` | Neredeyse her zaman ilk adım: görev, biçim, üslup, alan terminolojisi |
| **LLM Tercih Optimizasyonu (ORPO / DPO / KTO)**, `llm-orpo-lora` | İki yanıttan hangisinin tercih edildiğini | `preference` (`prompt`, `chosen`, `rejected`) | Model doğru biçimde yanıt veriyor ama üslubu, güvenliği ya da kalitesi tutarsızsa; genelde SFT'den sonra |
| **LLM Sürekli Ön-Eğitim (CPT)**, `llm-continued-pretrain` | Alanın dilini: sözcük dağılımını, terimleri, yazım kalıplarını | `raw-text` (ham belge) | Elinizde çok miktarda etiketsiz alan metni varsa; ardından genelde SFT gelir |

Zincirleme: SFT ile eğittiğiniz bir model versiyonunu tercih optimizasyonunun başlangıç noktası yapabilirsiniz (**Önceki bir versiyondan başla** alanı). Bu yalnızca ağırlıkları alır; optimizer sıfırdan kurulur ve adım sayacı 0'dan başlar. Ayrıntı: [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

> **Dikkat:** Önceki bir versiyondan başlatılan işte adaptör, kaynak versiyonun kendi `r`, `alpha`, dropout ve hedef katman ayarlarıyla yüklenir. Formdaki **LoRA rank (r)**, **LoRA alpha**, **LoRA dropout** ve **Adapter katmanları** alanları bu durumda yeni bir adaptör kurmaz.

## Ayarlar panelinde parametreler

- Form, seçtiğiniz şablonun yapılandırma şemasından üretilir. Her alanın üstünde Türkçe adı ve yanında teknik adı (ör. `learning_rate`) durur; altındaki satırda kısa açıklama ve izin verilen aralık yazar. (i) düğmesi (**ne işe yarar**) ayrıntılı açıklamayı ve **Etkisi** satırını açar.
- Varsayılan olarak yalnızca temel alanlar görünür: **Azami dizi uzunluğu (token)**, **Epoch sayısı**, **Azami adım sayısı**, **Öğrenme oranı**, **Cihaz başına batch**, **Gradyan biriktirme adımı**, **Quantization**, **Optimizer**, **LoRA rank (r)**, **LoRA alpha** ve **Seed**; tercih şablonunda ayrıca **Yöntem** ve **Beta (tercih ağırlığı)**. Geri kalanlar **Gelişmiş ayarlar (N)** kutusunu işaretleyince açılır.
- **Veri formatı** (`dataset_format`) formda gösterilmez: seçtiğiniz veri setinin kayıtlı formatından otomatik yazılır ve altta "Veri formatı (...) konfigürasyona otomatik yazıldı." notu çıkar.
- Liste alanları (`sample_prompts`, `target_modules`, `modules_to_save`) gelişmiş ayarlarda satır başına bir değer giren bir metin kutusudur; boş satırlar gönderilmez. `target_modules` yalnızca **Adapter katmanları** `custom` iken görünür.
- Formda gösterilmeyen tek alan `retention`'dır (checkpoint saklama); yalnızca API ile verilir. **Kodu al** düğmesi formdaki isteğin birebir gövdesini verir.
- Herhangi bir ayarı değiştirmek tokenizasyon önizlemesinin onayını sıfırlar. LLM şablonlarında **Önizlemeyi oluştur** ve **Önizlemeyi onayla** adımlarını yinelemeden iş kuyruğa alınmaz; sunucu da onayı veri seti, taban model ve sohbet şablonu/format ayarlarına bağlar.
- Sayfanın altındaki **Arkada gerçekte ne çalışıyor** paneli, konteynere gidecek `config.json`'u varsayılanlar doldurulmuş, sunucunun çözümlediği hâliyle gösterir. Bir ayarın gerçekte hangi değerle koşacağından emin değilseniz oraya bakın.

## Ortak eğitim alanları

Bu alanlar tüm sinir ağı şablonlarında ortaktır. Aşağıdaki varsayılanlar LLM şablonlarınındır; LLM olmayan şablonlar bazılarını kendi değerleriyle değiştirir (ör. metin sınıflandırmada **Cihaz başına batch** 16 ve **Öğrenme oranı** 2e-5). Onlar için bkz. [Eğitim şablonları](/app/docs/sablonlar).

| Arayüzdeki adı | Alan | Varsayılan (SFT / ORPO / CPT) | İzin verilen aralık |
|---|---|---|---|
| **Epoch sayısı** | `num_epochs` | 3.0 / 1.0 / 1.0 | 0.1–20 (ORPO ve CPT: 0.1–10) |
| **Azami adım sayısı** | `max_steps` | boş | 1–1 000 000 |
| **Öğrenme oranı** | `learning_rate` | 2e-4 / 5e-6 / 1e-4 | 1e-6–1e-3 (ORPO ve CPT: 1e-7–1e-3) |
| **Öğrenme oranı zamanlayıcısı** | `lr_scheduler` | `cosine` | `linear`, `cosine`, `constant`, `constant_with_warmup` |
| **Isınma oranı** | `warmup_ratio` | 0.03 / 0.03 / 0.02 | 0–0.5 |
| **Cihaz başına batch** | `per_device_batch_size` | 1 | 1–8 |
| **Gradyan biriktirme adımı** | `gradient_accumulation_steps` | 8 | 1–64 |
| **Ağırlık azaltma** | `weight_decay` | 0.0 | 0–1 |
| **Gradyan kırpma eşiği** | `max_grad_norm` | 1.0 | 0'dan büyük, en fazla 10 |
| **Gradyan checkpoint** | `gradient_checkpointing` | açık | açık / kapalı |
| **bf16 hesaplama** | `bf16` | açık | açık / kapalı |
| **Değerlendirme aralığı (adım)** | `eval_every_n_steps` | 50 | 0–10 000 (0 = periyodik değerlendirme yok) |
| **Checkpoint aralığı (adım)** | `save_every_n_steps` | 100 | 1–10 000 |
| **Kayıt aralığı (adım)** | `logging_every_n_steps` | 5 | 1–1000 |
| **Erken durdurma sabrı** | `early_stopping_patience` | 0 (kapalı) | 0–50 |
| **Erken durdurma eşiği** | `early_stopping_threshold` | 0.0 | 0–1 |
| **Seed** | `seed` | 42 | 0–2 147 483 647 |
| **Deterministik çalıştırma** | `deterministic` | kapalı | açık / kapalı |
| **VRAM yumuşak tavanı (MB)** | `max_vram_mb` | kurulumdaki `GPU_VRAM_TOTAL_MB` | 1024 – `TRAINING_MAX_VRAM_MB_LIMIT` |
| formda yok | `retention.keep_best_n`, `retention.keep_last_n` | 1, 2 | 0–10 |

### Epoch sayısı (`num_epochs`) ve azami adım sayısı (`max_steps`)

**Ne yapar:** **Epoch sayısı** eğitim bölümünün kaç kez gezileceğidir; kesirli değer geçerlidir (0.5 = verinin yarısı). **Azami adım sayısı** verilirse epoch sayısı yok sayılır ve eğitim tam o kadar optimizer adımında biter. İki değer de doğrudan Hugging Face `TrainingArguments`'ına (`num_train_epochs`, `max_steps`) geçer.

**Artırırsanız:** Eğitim kaybı düşmeye devam eder; doğrulama kaybı bir noktadan sonra yükselir. **Azaltırsanız:** Yetersiz öğrenme riski artar.

**Tipik değerler (genel bilgi):** SFT'de küçük setlerde 2–3, büyük setlerde 1 epoch. Tercih optimizasyonunda ve devam eğitiminde 1 epoch yaygındır; platformun varsayılanları da bu yöndedir.

**Ne zaman değiştirmeli:** Doğrulama kaybı son epoch'tan önce dibe vurup yükseliyorsa epoch'u azaltın ya da [erken durdurmayı](#erken-durdurma-early-stopping-patience-early-stopping-threshold) açın. **Azami adım sayısı**'nı kısa bir duman testi için (ör. 20 adım) ya da büyük bir veri setinin yalnızca bir kısmını kullanmak için verin.

**Sık hata:** Zamanlayıcının eğrisi toplam adım sayısına göre kurulur. **Azami adım sayısı**'nı değiştirmek yalnızca süreyi değil, öğrenme oranının ne zaman ve ne hızla azalacağını da değiştirir.

### Öğrenme oranı (`learning_rate`)

**Ne yapar:** Optimizer'ın tepe öğrenme oranıdır; zamanlayıcı bu değere ısınır, sonra azaltır. Değer doğrudan `TrainingArguments(learning_rate)`'e geçer.

**Platformdaki değerler:** SFT 2e-4, tercih optimizasyonu 5e-6, devam eğitimi 1e-4. Aralık SFT'de 1e-6–1e-3; tercih optimizasyonu ve devam eğitiminde 1e-7–1e-3.

**Artırırsanız:** Model daha hızlı öğrenir. Fazlası kayıpta sıçramalara, gradyan normunda patlamaya ve NaN'a yol açar. **Azaltırsanız:** Eğitim daha kararlı ama yavaştır; bütçe içinde yeterince öğrenemeyebilir.

**Tipik değerler (genel bilgi):** LoRA ile SFT için 1e-4–3e-4. Tam ince ayarda yaygın olan 1e-5–2e-5 aralığı LoRA'da genelde çok yavaş kalır, çünkü eğitilen matrisler küçüktür ve B sıfırdan başlar. Tercih optimizasyonunda oranlar çok daha düşüktür (1e-6–1e-5 mertebesi): amaç modeli yeniden eğitmek değil, zaten iyi olan davranışı hafifçe kaydırmaktır. Devam eğitimi genelde SFT'nin biraz altında tutulur.

**Etkin batch ile etkileşim:** Etkin batch'i değiştirirseniz öğrenme oranını da gözden geçirin. Genel bilgi: Adam ailesinde etkin batch k katına çıktığında öğrenme oranını yaklaşık √k katı artırmak yaygın bir başlangıç kuralıdır.

**Ne zaman değiştirmeli:** Kayıp çok yavaş düşüyor ve gradyan normu küçük, kararlıysa artırın; sıçrama ya da NaN görüyorsanız azaltın. En güvenilir yol küçük bir taramadır: [Hiperparametre taramaları](/app/docs/taramalar).

**Sık hata:** Tercih optimizasyonunun düşük oranını (5e-6) SFT'ye taşımak. SFT'de bu değerle kayıp neredeyse hiç kıpırdamaz.

### Zamanlayıcı (`lr_scheduler`) ve ısınma oranı (`warmup_ratio`)

**Ne yapar:** Öğrenme oranının eğitim boyunca izlediği eğriyi belirler. Değerler doğrudan Hugging Face'in `lr_scheduler_type` ve `warmup_ratio` ayarlarına geçer.

| Değer | Eğri |
|---|---|
| `cosine` (varsayılan) | Isınmadan sonra kosinüs eğrisiyle yumuşakça 0'a iner |
| `linear` | Isınmadan sonra doğrusal olarak 0'a iner |
| `constant` | Baştan sona sabit; ısınma uygulanmaz |
| `constant_with_warmup` | Isınmadan sonra sabit kalır |

**Isınma oranı**, toplam adımın ne kadarında öğrenme oranının 0'dan tepe değere doğrusal olarak çıkacağıdır. 114 adımlık bir koşuda 0.03, yaklaşık 4 adımlık ısınma demektir.

**Neden ısınma (genel bilgi):** İlk adımlarda Adam'ın moment tahminleri henüz oturmamıştır ve gradyanlar büyük olabilir. Isınma bu dengesiz başlangıcı yumuşatır; 4-bit taban modelde quantization hatası zaten ek bir gürültü kaynağıdır.

**Tipik değerler (genel bilgi):** Birkaç yüz adımlık koşularda 0.03–0.05. Çok kısa koşularda (100 adımın altı) oranı 0.1'e çıkarmak, en azından birkaç adımlık gerçek bir ısınma sağlar.

**Ne zaman değiştirmeli:** `cosine` çoğu durumda iyi bir varsayılandır. `constant_with_warmup`, aynı modeli parçalar hâlinde eğitirken ya da kısa bir sonda koşusunda öğrenme oranının sona doğru erimesini istemediğinizde işe yarar.

> **Dikkat:** `constant` zamanlayıcı ısınmayı uygulamaz. **Isınma oranı** 0'dan büyükken `constant` seçerseniz platform yapılandırmayı reddeder: ısınma istiyorsanız `constant_with_warmup` seçin ya da **Isınma oranı**'nı 0 yapın.

### Batch ve gradyan biriktirme (`per_device_batch_size`, `gradient_accumulation_steps`)

**Ne yapar:** **Cihaz başına batch** bir ileri/geri geçişteki örnek sayısıdır. **Gradyan biriktirme adımı** kaç geçişin gradyanının toplanıp tek güncelleme yapılacağıdır. Etkin batch ikisinin çarpımıdır. Değerlendirmede de aynı batch boyutu kullanılır.

**Bellek etkisi:** Aktivasyon belleği batch ile yaklaşık doğrusal büyür. Biriktirme belleği neredeyse değiştirmez; yalnızca adım başına süreyi uzatır.

**Etkin batch'i büyütürseniz:** Gradyan daha az gürültülü olur, epoch başına adım sayısı azalır, her adım daha uzun sürer. Küçük veri setinde çok büyük etkin batch, öğrenmeye yetecek kadar adım bırakmayabilir. **Küçültürseniz:** Daha çok ve daha gürültülü adım atılır.

**Tipik değerler:** Platform varsayılanı 1 × 8'dir. Genel bilgi: Bellek izin veriyorsa batch'i artırıp biriktirmeyi aynı oranda azaltmak (ör. 1 × 8 yerine 4 × 2) etkin batch'i korurken GPU'yu daha dolu çalıştırır ve genelde hızlandırır.

**Platforma özgü notlar:**

- SFT'de batch içindeki diziler o batch'in en uzun örneğine kadar doldurulur (dinamik dolgu); dolgu token'ları kayba girmez. Uzunlukları çok farklı örnekler aynı batch'e düştüğünde dolgu israfı artar; örnekler uzunluğa göre gruplanmaz.
- Tercih optimizasyonunun KTO yönteminde **Cihaz başına batch** en az 2 olmalıdır; gradyan biriktirme bu şartı karşılamaz.

**Sık hata:** Bellek yetmediğinde batch'i 1'e indirip biriktirmeyi artırmamak. Etkin batch ve dolayısıyla öğrenme dinamiği sessizce değişir; öğrenme oranı artık eskisi kadar uygun olmayabilir.

### Ağırlık azaltma (`weight_decay`)

**Ne yapar:** AdamW'nin ağırlık azaltmasıdır: her adımda eğitilen ağırlıkları sıfıra doğru hafifçe çeker; L2 düzenlileştirmeye benzer. Değer doğrudan `TrainingArguments(weight_decay)`'e geçer. Varsayılan 0.0, aralık 0–1.

**Artırırsanız:** Ağırlıklar küçük tutulur; aşırı öğrenme biraz azalabilir ama yakınsama yavaşlar.

**Tipik değerler (genel bilgi):** LoRA'da 0 ya da 0.01–0.1. Eğitilen parametre kümesi zaten küçük ve düşük ranklı olduğu için etkisi tam ince ayardakinden zayıftır.

**Ne zaman değiştirmeli:** Aşırı öğrenmeyle mücadelede ilk başvurulacak ayar değildir; önce epoch sayısını, **LoRA dropout**'u ve rank'ı deneyin.

### Gradyan kırpma eşiği (`max_grad_norm`)

**Ne yapar:** Tüm eğitilen parametrelerin gradyanlarının toplam (L2) normu bu eşiği aşarsa gradyan vektörü eşiğe ölçeklenir; yön korunur, boy kısaltılır. Değer doğrudan `TrainingArguments(max_grad_norm)`'a geçer. Varsayılan 1.0; 0'dan büyük, en fazla 10.

**Düşürürseniz:** Aykırı batch'lerden gelen kayıp sıçramaları bastırılır; karşılığında ilerleme yavaşlayabilir. **Yükseltirseniz:** 5'in üzerindeki değerler kırpmayı pratikte kapatır.

**Ne zaman değiştirmeli:** Eğitim kaybında ara ara büyük sıçramalar ve onlarla eş zamanlı `train/grad_norm` tepeleri görüyorsanız 0.5 deneyin; bu genelde öğrenme oranını düşürmekten daha ucuz bir çözümdür. Grafiği okumak için bkz. [Gradyan normu](#gradyan-normu).

### Gradyan checkpoint (`gradient_checkpointing`)

**Ne yapar:** İleri geçişteki ara aktivasyonların çoğunu saklamaz, geri geçişte yeniden hesaplar. Bellek azalır, adım süresi uzar.

**Platform nasıl uygular:** Hugging Face yolunda `TrainingArguments(gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})` ile açılır; quantization açıksa `prepare_model_for_kbit_training`'e de iletilir. Unsloth yolunda Trainer'ınki kapatılır ve Unsloth'un kendi mekanizması (`use_gradient_checkpointing="unsloth"`) kullanılır; alanı kapatırsanız ikisi de kapalı olur.

**Etkisi (genel bilgi):** Aktivasyon belleği belirgin biçimde azalır; karşılığında her adımda ileri geçişin bir kısmı yeniden yapılır ve adım süresi kabaca %20–35 uzar. Platformun VRAM formülü de bu farkı yansıtır: alan açıkken aktivasyon terimini `katman_sayısı + 36` (katman sınırları ve yeniden hesaplanan tek katman), kapalıyken `36 × katman_sayısı` katsayısıyla hesaplar; encoder şablonlarında katsayı 36 yerine 22'dir. Katsayılar ölçülerek belirlendi; ayrıntı: [Donanım](/app/docs/donanim).

**Ne zaman değiştirmeli:** Bellek bolsa kapatıp hız kazanın. Bellek yetmiyorsa ilk açılacak ayarlardan biridir.

### bf16 hesaplama (`bf16`)

**Ne yapar:** CUDA'da modeli bfloat16 yükler ve karma hassasiyetli eğitimi açar.

**Platform nasıl uygular:**

- CUDA'da açıkken model bfloat16 yüklenir ve `TrainingArguments(bf16=True)` verilir.
- CUDA'da kapalıyken model float16 yüklenir ve bf16 karma hassasiyet kapalı kalır.
- CUDA yoksa (Apple Silicon üzerinde MPS ya da CPU) bu alan ne olursa olsun model float32 yüklenir ve karma hassasiyet açılmaz. Gerekçe: CPU'daki çekirdeklerin çoğu fp16 desteklemez, MPS'te ise autocast olmadan bf16 ağırlıklarda küçük güncellemeler yutulur.

**Tipik değer:** Açık bırakın. Genel bilgi: bfloat16, float32 ile aynı üs aralığına sahiptir; float16'daki taşma sorunları yaşanmaz. Ampere ve sonrası NVIDIA GPU'lar destekler.

### Değerlendirme, kayıt ve checkpoint aralıkları

**Değerlendirme aralığı (adım)** (`eval_every_n_steps`, varsayılan 50): Her N adımda doğrulama bölümünün tamamı üzerinde kayıp ölçülür ve `eval/loss` olarak kaydedilir. 0, periyodik değerlendirme yok demektir. Veri setinde doğrulama bölümü yoksa değerlendirme hiç yapılmaz. Doğrulama bölümü varsa ve koşu iptal edilmediyse eğitimin sonunda bir son değerlendirme her durumda yapılır (aralık 0 olsa bile); son adımda zaten ölçüldüyse tekrarlanmaz.

**Kayıt aralığı (adım)** (`logging_every_n_steps`, varsayılan 5): Eğitim kaybı, öğrenme oranı, gradyan normu, ilerleme ve hız bu aralıkla raporlanır. Genel bilgi: Hugging Face'in bu aralıkta raporladığı `loss`, son kayıttan beri geçen adımların ortalamasıdır; aralığı büyütmek eğriyi yumuşatır ama ayrıntıyı gizler.

**Checkpoint aralığı (adım)** (`save_every_n_steps`, varsayılan 100): Her N adımda adaptör ağırlıkları ve devam için gereken optimizer/zamanlayıcı durumu yazılır, nesne deposuna yüklenir ve koşu sayfasının **Checkpoint’ler** sekmesine düşer. Her checkpoint'in yanına yalnızca **kendi adımında** ölçülmüş doğrulama kaybı yazılır; o adımda değerlendirme yapılmadıysa değer boş kalır.

**Checkpoint saklama** (`retention`, formda yok): Koşu tamamlandığında ya da iptal edildiğinde, korumaya alınmış olanlar, en iyi `keep_best_n` (varsayılan 1) ve en son `keep_last_n` (varsayılan 2) checkpoint dışındakiler silinir.

> **İpucu:** **Checkpoint aralığı**'nı **Değerlendirme aralığı**'nın katı tutun (varsayılan 100 ve 50 böyledir). Koşudan oluşturulan model versiyonu, kendi adımında ölçülmüş `eval_loss` değeri en düşük checkpoint'e bağlanır; hiçbir checkpoint'in ölçümü yoksa son checkpoint'e. Aralıklar örtüşmezse checkpoint'lerin çoğu ölçümsüz kalır ve "en iyi" seçimi az sayıda aday arasından yapılır.

**Maliyet:** Her değerlendirme doğrulama bölümünün tamamını gezer; büyük bir doğrulama bölümüyle sık değerlendirme toplam süreyi belirgin uzatır. Sık checkpoint diski doldurur; disk kullanımı eşiği aşarsa yeni iş kuyruğa alınmaz.

**Küçük koşularda:** 114 adımlık bir koşuda varsayılan 50, yalnızca iki ara ölçüm demektir. Eğrinin şeklini görmek için aralığı 10–20'ye indirin; checkpoint aralığını da buna göre ayarlayın.

### Erken durdurma (`early_stopping_patience`, `early_stopping_threshold`)

**Ne yapar:** Doğrulama kaybı art arda **Erken durdurma sabrı** kadar değerlendirme boyunca iyileşmezse eğitimi durdurur ve eğitimin sonunda en iyi checkpoint'i geri yükler. 0 kapalı demektir.

**Platform nasıl uygular:** Hugging Face `EarlyStoppingCallback` kullanılır; `load_best_model_at_end=True` ve `metric_for_best_model="eval_loss"` verilir. LLM şablonlarında izlenen metrik sabittir: `eval_loss`, düşük olan iyidir. Erken durdurma açıkken checkpoint aralığı değerlendirme aralığının katı değilse platform checkpoint aralığını değerlendirme aralığına eşitler; Hugging Face en iyi modeli geri yükleyebilmek için bu hizalamayı ister.

**Erken durdurma eşiği:** Bir değerlendirmenin "iyileşme" sayılması için gereken mutlak düşüş. 0 iken her düşüş iyileşmedir; 0.01 iken `eval_loss` o ana kadarki en iyi değerden 0.01'den fazla düşmelidir.

**Ön koşullar (tıklama anında denetlenir):**

- Sabır 0'dan büyükken **Değerlendirme aralığı** 0 olamaz; şema yapılandırmayı reddeder.
- Veri seti versiyonunun doğrulama bölümü boş olamaz; ön-uçuş `early_stopping_without_validation` hatası verir ve **Uygula** düğmesi sabrı 0 yapar.

**Tipik değerler (genel bilgi):** Sabır 2–3 değerlendirme, eşik 0 ya da kaybın gürültüsü kadar küçük bir değer.

**Sık hata:** Çok sık değerlendirme ile sabır 1'i birleştirmek. Doğrulama kaybındaki küçük bir oynama eğitimi erken keser.

> **Not:** Erken durdurma yalnızca doğrulama kaybına bakar. Tek kalıplı alan verisiyle eğitilen model talimatlara uymayı unutabilir ve bu sırada doğrulama kaybı iyileşmeye devam eder. Türkçe hukuk soru-cevaplarıyla yapılan bir SFT denemesinde doğrulama kaybı sonuna kadar düştü, talimat sınamasında geçen sayı ise 12'de 5'ten 0'a indi. Bunu yakalamak için metin üreten LLM şablonlarında (SFT, tercih optimizasyonu, sürekli ön-eğitim) [Talimat izleme koruması](#talimat-izleme-korumasi-instruction-guard) vardır.

### Seed (`seed`) ve deterministik çalıştırma (`deterministic`)

**Seed** (varsayılan 42): Python `random`, NumPy ve PyTorch tohumları ile `TrainingArguments(seed)` bu değerle sabitlenir; Unsloth yolunda adaptörün başlatılması da (`random_state`) aynı değeri kullanır. Seed veri bölümlerini değiştirmez; bölümler veri seti versiyonunda bir kez sabitlenmiştir. Periyodik üretim örnekleri rastgelelik durumunu kaydedip geri yükler; örnekleme, eğitimin rastgele sayı akışını değiştirmez.

**Deterministik çalıştırma** (varsayılan kapalı): `torch.use_deterministic_algorithms(True, warn_only=True)` ve `cudnn.deterministic=True` uygulanır. `warn_only` nedeniyle deterministik karşılığı olmayan bir işlem hata vermez, yalnızca uyarı basar; bu yüzden bit düzeyinde aynılık garanti değildir. Çalıştırmayı yavaşlatır.

**Ne zaman değiştirmeli:** İki ayarı karşılaştırırken farkın gerçek mi yoksa seed gürültüsü mü olduğunu anlamak için aynı ayarı birkaç seed'le koşun. Genel bilgi: Küçük veri setlerinde yalnızca seed farkı bile metrikte belirgin oynama yaratabilir.

### VRAM yumuşak tavanı (`max_vram_mb`)

**Ne yapar:** Yalnızca ön-uçuştaki bir uyarı eşiğidir. Tahmini VRAM bu değeri aşarsa `soft_vram_limit_exceeded` uyarısı çıkar; iş yine de kuyruğa alınabilir. Asıl engel kapasitedir: tahmin makinenin kullanılabilir belleğini aşarsa iş kuyruğa alınmaz. Konteynere bir bellek sınırı uygulamaz.

**Varsayılan ve aralık:** Varsayılan, kurulumdaki `GPU_VRAM_TOTAL_MB` değeridir (yapılandırma varsayılanı 8188). Alt sınır 1024, üst sınır `TRAINING_MAX_VRAM_MB_LIMIT` (varsayılan 1 048 576).

**Ne zaman değiştirmeli:** Aynı makinede başka bir iş, ör. bir çıkarım oturumu için yer bırakmak istiyorsanız düşürün; ön-uçuş sizi uyarır.

## LoRA alanları

| Arayüzdeki adı | Alan | Varsayılan | İzin verilen aralık |
|---|---|---|---|
| **LoRA rank (r)** | `lora_r` | 16 | 4–128 |
| **LoRA alpha** | `lora_alpha` | 32 | 4–512; `lora_r`'den küçük olamaz |
| **LoRA dropout** | `lora_dropout` | boş: Unsloth'ta 0, Hugging Face'te 0.05 | 0–0.5 |
| **Adapter katmanları** | `target_modules_preset` | `attention+mlp` | `attention`, `attention+mlp`, `all-linear`, `custom` |
| **Hedef modüller** (yalnızca `custom`) | `target_modules` | boş | en fazla 32 modül adı |
| **Tam eğitilecek modüller** | `modules_to_save` | boş | en fazla 8 modül adı |

### LoRA rank (`lora_r`)

**Ne yapar:** Adaptörün kapasitesi. Eğitilen parametre sayısı rank ile doğrusal büyür.

**Artırırsanız:** Adaptör daha karmaşık değişiklikleri temsil edebilir; bellek ve süre artar, küçük veri setlerinde aşırı öğrenme eğilimi yükselir. **Azaltırsanız:** Daha hafif ve daha düzenli bir adaptör; karmaşık görevlerde yetersiz kalabilir.

**Tipik değerler (genel bilgi):** Biçim ve üslup uyarlaması için 8–16; yeni bir yetenek ya da yoğun alan bilgisi için 32–64. Rank model boyutundan çok veri miktarıyla etkileşir: birkaç yüz satırlık bir set 16'nın üstünü nadiren haklı çıkarır.

**Platform notu:** VRAM tahmini **Sınırda** ya da **Kapasiteyi aşıyor** bölgesindeyken rank 16'dan büyükse ön-uçuş, rank'ı 16'ya indirmeyi öneriler arasında listeler.

> **İpucu:** Rank'ı değiştirirken **LoRA alpha / LoRA rank** oranını sabit tutun (ör. 16/32'den 32/64'e). Aksi hâlde yalnızca kapasiteyi değil güncellemenin büyüklüğünü de değiştirmiş olursunuz ve iki etkiyi ayıramazsınız.

### LoRA alpha (`lora_alpha`)

**Ne yapar:** Adaptör çıktısının ölçeğini belirler; uygulanan katsayı `lora_alpha / lora_r`'dir.

**Artırırsanız:** Adaptörün etkisi büyür; bu, büyük ölçüde adaptör için öğrenme oranını artırmak gibi davranır. **Azaltırsanız:** Güncellemeler küçülür.

**Platform kuralı:** **LoRA alpha**, **LoRA rank (r)**'den küçük olamaz; böyle bir yapılandırma reddedilir. Bu birleşim güncellemeyi kendi rank bütçesinin altına ölçeklerdi.

**Tipik değerler (genel bilgi):** `alpha = 2 × r` (platform varsayılanı) ya da `alpha = r`.

### LoRA dropout (`lora_dropout`)

**Ne yapar:** Eğitim sırasında adaptörün girdisine dropout uygular; çıkarımda devre dışıdır ve dışa aktarılan ağırlıkları etkilemez.

**Artırırsanız:** Düzenlileştirme artar, aşırı öğrenme azalır; 0.2'nin üstü yakınsamayı belirgin yavaşlatır (genel bilgi). **Azaltırsanız:** Daha hızlı uyum, daha yüksek ezber riski.

**Tipik değerler (genel bilgi):** Küçük veri setlerinde 0.05–0.1, büyük setlerde 0–0.05.

**Platform notu:** Alan varsayılan olarak boştur (**Otomatik**). Boş bırakırsanız değeri ön-uçuş, eğitimi koşacak arka uca göre seçer: Unsloth'ta 0, Hugging Face'te 0.05. Unsloth'un hızlı LoRA yolu yalnızca dropout 0 iken kullanılır. Dropout'lu LoRA katmanları daha yavaş koşar ve token başına yaklaşık 3 kat GPU belleği tutar (bkz. [VRAM tahmini](#vram-tahmini)). Seçilen değer işin kaydına ve konteynere giden `config.json`'a yazılır. Girdiğiniz değer olduğu gibi kullanılır; Unsloth'ta 0'dan büyük bir değer girerseniz ön-uçuş bir bilgi notu gösterir.

### Adapter katmanları (`target_modules_preset`)

**Ne yapar:** Adaptörün hangi doğrusal katmanlara takılacağını seçer.

| Değer | Katmanlar | Not |
|---|---|---|
| `attention` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | En hafifi; üslup ve biçim için çoğu zaman yeterli |
| `attention+mlp` (varsayılan) | yukarıdakiler + `gate_proj`, `up_proj`, `down_proj` | Genel bilgi: modelin olgusal kapasitesinin önemli kısmı MLP katmanlarındadır |
| `all-linear` | PEFT'in "tüm doğrusal katmanlar" anahtarı | Çıkış başlığı (`lm_head`) hariç; Unsloth yolunda yukarıdaki yedi katmanlık açık listeye çevrilir |
| `custom` | `target_modules` listesi | **Hedef modüller** kutusuna satır başına bir modül adı |

**Genel bilgi:** `attention`'dan `attention+mlp`'ye geçmek eğitilen parametreyi kabaca ikiye katlar ve çoğu zaman rank'ı artırmaktan daha verimli bir harcamadır.

**Dikkat edilecekler:**

- Hazır listelerdeki adlar Llama, Qwen, Mistral ve Gemma ailesinin adlandırmasıdır. Katmanları farklı adlandıran bir mimaride `all-linear` ya da `custom` gerekir.
- `custom` seçip `target_modules` boş bırakılırsa yapılandırma reddedilir.

### Tam eğitilecek modüller (`modules_to_save`)

**Ne yapar:** Adaptörle birlikte *tamamı* eğitilen ve adaptörün içine kaydedilen modüller; tipik olarak gömme katmanı (`embed_tokens`) ve çıkış başlığı (`lm_head`). Gelişmiş ayarlarda bir liste alanıdır (satır başına bir modül adı) ve en fazla 8 modül alır; API ile de verilebilir.

**Ne zaman (genel bilgi):** Tokenizer'a yeni token eklendiğinde ya da alan sözlüğü taban modelin çok kötü böldüğü terimlerden oluştuğunda. Bu modüller için tam parametre belleği ve optimizer durumu harcanır; büyük sözlüklü modellerde bu ciddi bir maliyettir. Devam eğitimindeki **Gömmeleri de eğit** alanı bu iki modülü otomatik ekler.

## Quantization, optimizer ve eğitim arka ucu

| Arayüzdeki adı | Alan | Varsayılan | Seçenekler |
|---|---|---|---|
| **Quantization** | `quantization` | `auto` (sığarsa bf16 LoRA, sığmazsa 4-bit NF4; bitsandbytes olmayan makinede `none`) | **otomatik (sığarsa bf16 LoRA, sığmazsa 4-bit QLoRA)**, **4-bit NF4**, **8-bit**, **yok (quantize edilmez)** |
| **4-bit hesap hassasiyeti** | `bnb_4bit_compute_dtype` | `bfloat16` | `bfloat16`, `float16` |
| **Çift quantization** | `bnb_4bit_use_double_quant` | açık | açık / kapalı |
| **Optimizer** | `optim` | `paged_adamw_8bit` (bitsandbytes olmayan makinede `adamw_torch`) | `paged_adamw_8bit`, `adamw_torch`, `adamw_8bit`, `adafactor` |
| **Eğitim arka ucu** | `training_backend` | `auto` | `auto`, `hf`, `unsloth` |

### Quantization (`quantization`)

**Ne yapar:** Dondurulmuş taban modelin ağırlıklarının hangi hassasiyette yükleneceğini belirler. Adaptör her durumda yüksek hassasiyette eğitilir.

| Değer | Taban ağırlıkları | VRAM formülünde parametre başına | Gerekir |
|---|---|---|---|
| `auto` (varsayılan) | Ön kontrol seçer: `none`, sığmazsa `4bit-nf4` | seçilenin değeri | — |
| `4bit-nf4` | 4-bit NormalFloat (bitsandbytes) | 0.55 bayt | CUDA |
| `8bit` | 8-bit (bitsandbytes) | 1.05 bayt | CUDA; Unsloth desteklemez |
| `none` | CUDA'da bf16 (bf16 kapalıysa fp16); CUDA dışında fp32 | 2.0 bayt | — |

**Daha düşük hassasiyete geçerseniz:** Bellek belirgin düşer. Genel bilgi: QLoRA çalışmalarında 4-bit NF4 taban üzerinde eğitilen adaptörlerin 16-bit LoRA'ya yakın sonuç verdiği raporlanır; ancak bu sonuç adaptör 4-bit tabanla kullanıldığında ölçülür. 4-bit ağırlıkların her hesapta yeniden açılması adımı da biraz yavaşlatır. **Daha yüksek hassasiyete geçerseniz:** Bellek artar, sadakat biraz artar, adım genelde hızlanır.

**Platform davranışı:**

- bitsandbytes CUDA çekirdeklerine bağlıdır. Hesaplama arka ucu `cuda` ya da `rocm` olmayan bir düğümde (Apple Silicon, CPU) `4bit-nf4` ve `8bit` seçimi ön-uçuşta `bitsandbytes_unavailable` hatasıyla engellenir (8-bit ve `paged_` optimizer'lar da öyle); **Uygula** düğmesi sorunlu alanları `none` ve `adamw_torch`'a çeker.
- **`auto` nasıl karar verir:** Ön kontrol önce bf16 LoRA'nın VRAM tahminini yapar. Tahmin **Kapasiteyi aşıyor** ise QLoRA'ya geçer ve tahmini 4-bit'le yeniden yapar; **Sınırda** ise bf16 LoRA'da kalır (OOM olursa otomatik yeniden deneme batch'i küçültür). Model yalnızca quantize kataloglanmışsa (ör. Mistral 7B) tahmine bakmadan 4-bit, bitsandbytes olmayan makinede `none` seçilir. Karar ön kontrolde bir bilgi satırıyla yazılır (`quantization_auto`; tahmin ve kapasiteyle) ve işin kaydına `auto` değil seçilen değer geçer. Önizleme de aynı kararı gösterir.
- Katalogdaki her taban modelin desteklediği quantization'lar kayıtlıdır. Seçiminiz o modelde yoksa ön-uçuş `quantization_unsupported` hatası verir ve önce 4-bit, sonra 8-bit, sonra `none` sırasıyla hem modelin desteklediği hem bu makinede çalışan ilk seçeneği önerir. Model yalnızca 4-bit/8-bit kataloglanmışsa ve makinede bitsandbytes yoksa yapılandırmayla çözüm yoktur; daha küçük bir model seçmeniz gerekir.

> **Dikkat:** Model sunulurken (çıkarım oturumu, birleştirilmiş safetensors, GGUF) adaptör **bf16** tabana takılır. QLoRA adaptörü 4-bit tabanın yuvarlama hatasını da öğrenir; bf16 tabanda bu düzeltmeler oturmaz. 8 GB'lık referans kartta (RTX 4060, bkz. [Test ortamları](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.tr.md)) Qwen2.5 1.5B ile aynı tarifle eğitilen adaptörlerin altın setteki ROUGE-L değerleri: QLoRA 4-bit tabanda 1,000, bf16 tabanda 0,470, vLLM oturumunda 0,408; bf16 LoRA üç yolda da 1,000. 8-bit LoRA arada kaldı (bf16'da 0,951). Varsayılanın `auto` olmasının nedeni budur.

**Ne zaman değiştirmeli:** Çoğu durumda `auto`'yu bırakın. Bellek yettiği halde QLoRA istiyorsanız (ör. daha büyük batch ya da bağlam için) `4bit-nf4`'ü elle seçin; bu durumda değerlendirme sunulan bf16 tabanla ölçer ve sonuç 4-bit tabandakinden düşük çıkabilir. Aynı referans kartta 1.5B modelde bf16 LoRA, QLoRA'dan da hızlıydı (116 sn yerine 96 sn): 4-bit ağırlıkları her hesapta açmak da zaman alır.

> **Teknik ayrıntı:** CUDA dışında model fp32 yüklendiği hâlde analitik VRAM formülü `none` için parametre başına 2 bayt varsayar (modelin bellek profili bu değeri ezmiyorsa). Bu makinelerde ağırlık payını alt sınır olarak okuyun. Apple Silicon'un birleşik belleğindeki ayrıntılar için bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

### 4-bit hesap hassasiyeti (`bnb_4bit_compute_dtype`) ve çift quantization (`bnb_4bit_use_double_quant`)

**4-bit hesap hassasiyeti:** 4-bit ağırlıklar matris çarpımı için açıldığında kullanılan hassasiyet. Genel bilgi: `bfloat16` geniş üs aralığı sayesinde transformer'larda görülen aykırı aktivasyonları tolere eder; `float16` daha fazla mantis taşır ama aralığı dardır ve taşabilir. bf16 desteklemeyen eski kartlar dışında `bfloat16` bırakın.

**Çift quantization:** Blok başına quantization sabitlerini de quantize eder. Genel bilgi: Parametre başına yaklaşık 0.4 bit kazandırır ve kalite etkisi ihmal edilebilir düzeydedir; kapatmak için güçlü bir neden yoktur.

> **Not:** Bu iki alan yalnızca `4bit-nf4` ile ve Hugging Face arka ucunda etkilidir. Unsloth yolunda 4-bit yükleme Unsloth'un kendi ayarlarıyla yapılır ve bu iki alan kullanılmaz.

### Optimizer (`optim`)

**Ne yapar:** Gradyanları ağırlık güncellemesine çeviren algoritmayı ve durumunun hassasiyetini seçer. Değer doğrudan `TrainingArguments(optim)`'e geçer.

| Değer | Durum belleği (VRAM formülünde, eğitilen parametre başına) | Gerekir | Not |
|---|---|---|---|
| `paged_adamw_8bit` (varsayılan) | 2 bayt | bitsandbytes (CUDA) | Adam momentleri 8-bit; bellek baskısında durum sayfalanır |
| `adamw_8bit` | 2 bayt | bitsandbytes (CUDA) | Sayfalama yok |
| `adamw_torch` | 8 bayt | — | fp32 momentler; bitsandbytes olmayan makinede varsayılan |
| `adafactor` | 4 bayt | — | İkinci momenti çarpanlara ayırarak bellek kazanır; yakınsama davranışı Adam'dan farklıdır |

**Etkisi:** LoRA'da eğitilen parametre az olduğu için optimizer seçimi toplam belleği genelde yüzlerce MB mertebesinde değiştirir; asıl büyük kalemler taban ağırlıklar ve aktivasyonlardır. Platform formülüyle hesaplarsak: 7B sınıfı bir modelde (hidden 4096, 32 katman) `attention+mlp` ve r = 16 yaklaşık 40 milyon eğitilen parametre eder; `adamw_torch` ile 8-bit optimizer arasındaki fark yaklaşık 230 MB'tır.

**Ne zaman değiştirmeli:** CUDA'da varsayılanı bırakın. Bitsandbytes olmayan makinede platform zaten `adamw_torch`'u seçer.

### Eğitim arka ucu (`training_backend`)

**Ne yapar:** Taban modeli yükleyen ve LoRA katmanlarını kuran motoru seçer: **Hugging Face (Transformers + PEFT)** ya da NVIDIA GPU'larda kendi çekirdekleriyle LoRA/QLoRA eğitimini hızlandıran **Unsloth**.

| Değer | Arayüzdeki adı | Davranış |
|---|---|---|
| `auto` | **otomatik (mümkünse NVIDIA’da Unsloth)** | Aşağıdaki koşulların hepsi sağlanıyorsa Unsloth, değilse Hugging Face; nedenler ön-uçuşta bilgi olarak yazılır |
| `hf` | **Hugging Face (Transformers + PEFT)** | Her zaman Hugging Face |
| `unsloth` | **Unsloth (yalnızca NVIDIA)** | Koşullardan biri sağlanmıyorsa iş kuyruğa alınmaz |

Unsloth'un seçilebilmesi için:

1. Hesaplama sağlayıcısı konteyner (`local-docker`) olmalı. macOS host worker'ında bu koşul sağlanmaz; `auto` sessizce Hugging Face'i seçer.
2. İşi alacak düğüm bilinmeli ve hesaplama arka ucu `cuda` olmalı.
3. GPU'nun hesaplama yeteneği 7.0 (Volta) ya da sonrası olmalı.
4. Unsloth imajı düğümde hazır olmalı (`make build-training-unsloth`).
5. **Quantization** `4bit-nf4` ya da `none` olmalı; `8bit` ile `unsloth` birlikte seçilirse yapılandırma reddedilir.
6. Taban modelin mimarisi şunlardan biri olmalı: `llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3_text`, `phi3`, `cohere`.

**Değişmeyenler:** Tokenizer, veri işleme ve kayıp maskesi, Trainer, metrikler, checkpoint'ler, erken durdurma, üretim örnekleri ve kaydedilen adaptörün PEFT biçimi iki arka uçta da aynıdır; değerlendirme ve dışa aktarım aynı çalışır. Değişen yalnızca modelin yüklenmesi ve LoRA katmanlarının kurulmasıdır. Unsloth, katalogdaki modelin tam adıyla yüklenir; kendi önceden quantize edilmiş depolarına yönlendirilmez. Arka uca göre değişen tek varsayılan **LoRA dropout**'tur: boş bırakılırsa Unsloth'ta 0, Hugging Face'te 0.05 olur.

**Özet kartında:** **Eğitim arka ucu** satırı, `auto`'nun bu iş için neye çözümlendiğini gösterir; işin kaydına da bu karar yazılır. Unsloth seçildiğinde VRAM tahmini Unsloth'un kendi formülüyle yapılır ve kartta **Tahmini host RAM (Unsloth)** satırı da görünür (bkz. [VRAM tahmini](#vram-tahmini)). Uzun bağlamda Unsloth'un sınırı genelde GPU değil host RAM'dir.

## LLM SFT'ye özgü alanlar

Şablon: **LLM SFT (QLoRA/LoRA)**, `llm-sft-lora`.

| Arayüzdeki adı | Alan | Varsayılan | İzin verilen aralık |
|---|---|---|---|
| **Veri formatı** | `dataset_format` | veri setinden | `instruction`, `messages`, `sharegpt` |
| **Azami dizi uzunluğu (token)** | `max_seq_length` | 1024 | 128–1 048 576 |
| **Yalnızca yanıttan öğren** | `train_on_completions_only` | açık | açık / kapalı |
| **Örnekleri paketle** | `packing` | kapalı | açık / kapalı |
| **Sistem istemi** | `system_prompt` | boş | en fazla 4000 karakter |
| **Sohbet şablonu kaynağı** | `chat_template_source` | `base_model` | `base_model`, `custom` |
| **Özel sohbet şablonu** | `custom_chat_template` | boş | en fazla 8000 karakter |
| **Dolgu (pad) token** / **EOS token** | `pad_token` / `eos_token` | boş | en fazla 64 karakter |
| **Dolgu yönü** | `padding_side` | `right` | `right`, `left` |
| **NEFTune gürültüsü** | `neftune_noise_alpha` | boş (kapalı) | 0–20 |
| **Üretim örneği aralığı (adım)** | `sample_every_n_steps` | 100 | 0–10 000 (0 = kapalı) |
| **Örnek üretim uzunluğu** | `sample_max_new_tokens` | 128 | 16–1024 |
| **Örnek sıcaklığı** | `sample_temperature` | 0.7 | 0–2 |
| **Örnek istemler** | `sample_prompts` | 3 hazır istem | satır sınırı yok; örnekleme açıkken en az 1 |

### Veri formatı (`dataset_format`) ve sistem istemi (`system_prompt`)

**Veri formatı** veri setinin kayıtlı formatından gelir ve tek doğru kaynak odur. API'den farklı bir değer gönderirseniz ön-uçuş `dataset_format_config_mismatch` hatası verir; **Uygula** düğmesi veri setinin formatını yazar. İki değer yine de ayrışırsa konteyner satırları yanlış okumak yerine hatayla durur.

Satırlar sohbet mesajlarına şöyle çevrilir:

- `instruction`: [sistem istemi, varsa] → kullanıcı: `instruction` (varsa araya boş bir satır konarak `input` eklenir) → asistan: `output`. Satırın kendi `system` alanı varsa (içe aktarmada eşlenebilir) şablonun **Sistem istemi**'nin önüne geçer; `messages` formatındaki satır içi sistem mesajı gibi. Eğitim ve tokenizasyon önizlemesi aynı kuralı kullanır.
- `messages` ve `sharegpt`: Mesajlar sırasıyla alınır; ShareGPT rolleri eşlenir (`human` → `user`, `gpt` → `assistant`, `function`/`tool` → `tool`). **Sistem istemi** yalnızca konuşmada hiç sistem mesajı yoksa başa eklenir.

**Sistem istemi** aynı zamanda periyodik üretim örneklerinde de kullanılır.

**Sık hata:** Modeli bir sistem istemiyle eğitip çıkarımda farklı (ya da hiç) sistem istemi kullanmak. Model, eğitimde gördüğü bağlamla en iyi çalışır; bkz. [Çıkarım oturumları](/app/docs/cikarim).

### Talimat koruma karışımı (`instruction_mix`)

Tek kalıplı bir alan verisiyle çok epoch eğitilen model, dil ve biçim talimatlarına uymayı unutabilir (felaket boyutunda unutma, *catastrophic forgetting*). Ölçülmüş bir örnek: 11.143 Türkçe hukuk soru-cevabıyla 3 epoch eğitilen Qwen2.5 1.5B, *"Answer in English."* talimatına ne sistem isteminde ne mesajın içinde uydu. Taban model mesajdaki talimata uyuyordu.

**Talimat koruma karışımı** paneli bunu önlemek için alan verisine genel talimat örnekleri karıştırır:

| Alan | Varsayılan | Aralık | Anlamı |
|---|---|---|---|
| **Genel talimat veri seti** | kapalı | `instruction`, `messages` ya da `sharegpt` formatında, doğrulanmış bir versiyon | Karıştırılacak örnekler. Yalnızca **train** bölümü kullanılır |
| **Karışım oranı** (`instruction_mix_ratio`) | 0,15 | 0,01 – 0,5 | Eğitim kümesinde genel örneklerin payı |

- **Kaç örnek:** Genel örnek sayısı `round(alan örneği × oran / (1 − oran))` ile bulunur. Veri setinde bu kadar yoksa eldekinin hepsi alınır ve ön-uçuş `instruction_mix_small` ile uyarır. Örnekleme ve karıştırma eğitimin tohumuyla (`seed`) yapılır; aynı ayar aynı kümeyi verir.
- **Genel örnekler değiştirilmez:** Her genel örnek kendi formatını ve sistem istemini korur; şablonun **Sistem istemi** yalnızca alan verisine uygulanır. Öğretilmek istenen çeşitlilik, yani farklı sistem istemlerine farklı cevaplar, bu yüzden kaybolmaz.
- **Ölçüm etkilenmez:** Doğrulama kaybı yalnızca alan verisinin validation bölümünde ölçülür.
- **Soy ağacı:** Karışım veri seti eğitimin kaynaklarından biridir. Bir eğitimde kullanılmışsa silinemez, tıpkı eğitim veri seti gibi.
- **Karışım olmadan uyarı:** Karışım seçilmeden 3 ve daha fazla epoch ile 5.000 ve daha fazla örnekle eğitilirken ön-uçuş `instruction_forgetting_risk` uyarısı verir. [Talimat izleme koruması](#talimat-izleme-korumasi-instruction-guard) `stop` kipindeyse uyarı verilmez: unutma koşu sırasında ölçülür ve eğitim durdurulur.

#### Ölçülen sonuç: hangi karışım işe yaramadı

Aynı hukuk eğitimi (Qwen2.5 1.5B, LoRA r16, 3 epoch, aynı tohum) iki kez koşuldu; tek fark %15 karışımdı. Karışım olarak `Open-Orca/OpenOrca`'nın ilk 4.000 satırı (İngilizce, sistem istemli) kullanıldı. Talimat sınaması 12 sınamadan oluşur. ROUGE-L, 200 test sorusunda normalize değerdir.

| Model | Talimat sınaması | Doğrulama kaybı (son) | ROUGE-L, RAG ile | ROUGE-L, kapalı kitap |
|---|---|---|---|---|
| Taban (eğitimsiz) | 5/12 | — | 0,301 | 0,107 |
| Karışımsız | 0/12 | 1,0666 | 0,309 | 0,243 |
| %15 OpenOrca karışımlı | 1/12 | 1,0628 | 0,314 | 0,247 |
| %30 OpenOrca karışımlı | 2/12 | 1,0600 | 0,309 | 0,241 |
| %15 Türkçe karışımlı (`merve/turkish_instructions`) | 3/12 | 1,0651 | 0,300 | 0,239 |

Hiçbir karışım alan kalitesini bozmadı: ROUGE-L farkları gürültü içinde, %95 güven aralıkları sıfırı kapsıyor. Talimat izlemeyi de taban düzeyine getirmedi. Türkçe ve kısıt içeren karışım en iyisiydi: 3/12, sistem isteminde 2/9. Sistem istemindeki talimata uyan tek tam eğitim buydu. Sınama 12 sorudan oluştuğu için bir iki sınamalık farklar yön gösterir, kesin değildir. Karışımsız modelin sistem istemi verilince ürettiği bozuk çıktı ("Su, 1000000…") kayboldu, ama model sistem istemindeki talimatları yine yok saydı.

Olası neden veri uyumsuzluğudur. Sınama Türkçe soruda Türkçe biçim ve uzunluk kısıtlarını ölçer ("yalnızca '-' ile başlayan maddeler", "en fazla 10 kelime"). OpenOrca'nın sistem istemleri ise neredeyse yalnızca birkaç kalıp İngilizce rol cümlesidir ("You are an AI assistant…"). Örneklerin yaklaşık %3'ü Türkçe, yaklaşık %2'si açık biçim kısıtı içerir. Karışım, korunmak istenen davranışı içermelidir.

> **İpucu:** Genel talimat veri seti için Hugging Face'te alanınızın dilinde talimat ve sohbet verileri arayın; çok dilli bir set (ör. çeşitli dillerde talimat-cevap çiftleri) dil talimatlarını da korur. Veri setinin kartından lisansını kontrol edin. Biçim talimatlarını da korumak istiyorsanız, bir kısmı *"madde madde yaz"* gibi sistem istemleri taşıyan ve hedef cevabı o biçimde yazılmış örnekler ekleyin. Etkiyi ölçmek için eğitimden sonra oturumda **Talimat sınaması**nı koşun.

### Talimat izleme koruması (`instruction_guard`)

**Nerede:** `llm-sft-lora`, `llm-orpo-lora` (ORPO, DPO, KTO) ve `llm-continued-pretrain` şablonlarında aynı alanlarla. Sohbet şablonu olmayan bir taban modelde (talimat ayarlı olmayan) koruma açılamaz; eğitim başında `instruction_guard_unavailable` uyarısıyla kapanır.

**Ne yapar:** Her ölçüm adımında, oturumdaki [Talimat izleme sınaması](/app/docs/cikarim#talimat-izleme-sinamasi)nın aynısını o anki modelle koşar: 12 dil, biçim ve uzunluk talimatı, sıcaklık 0, aynı kurallar. Karşılaştırma tabanı, adaptörü kapatılmış haliyle **taban modelin kendisidir**. Böylece devam ettirilen bir koşu da aynı tabanla karşılaştırılır.

| Alan | Varsayılan | Aralık | Anlamı |
|---|---|---|---|
| **Talimat izleme koruması** (`instruction_guard`) | kapalı (`off`) | `off`, `measure`, `stop` | `measure`: ölçer ve yazar. `stop`: ölçer, düşerse durdurur |
| **Talimat ölçüm aralığı (adım)** (`instruction_guard_every_n_steps`) | 0 | 0–10 000 | Sınamanın kaç adımda bir koşacağı. 0: **Değerlendirme aralığı** kullanılır |
| **İzin verilen talimat düşüşü** (`instruction_guard_max_drop`) | 2 | 0–11 | `stop` kipinde tabana göre kaybedilebilecek en çok sınama sayısı |

**Ne yazar:** Her ölçüm `eval/instruction_pass_rate` metriğine (geçen sınama / 12) ve bir log satırına gider. Log satırı ölçümü, tabanı ve uymayan sınamaları sayar, ör. *"Instruction following, step 1500: 1/12 (base 5/12). Failed: lang-en-system, …"*. İlk nokta tabandır. Koşu sayfasında metrik grafikte görünür. Talimat izleme tabanın altına inerse sayfada bir uyarı çıkar.

**Ölçüm aralığı değerlendirmeden ayrıdır:** Ölçüm adımında doğrulama kaybı ölçülmez, yalnızca 12 sınama koşar. Böylece doğrulama kaybını 500 adımda bir ölçerken talimat izlemeyi 50 adımda bir izleyebilirsiniz.

**`stop` kipinde ne olur:** Korumayı geçen her ölçümde adaptör ağırlıklarının bir kopyası **bellekte** tutulur. 1.5B modelin LoRA ağırlıkları için bu yaklaşık 74 MB'tır. Geçen sınama sayısı `taban − izin verilen düşüş` değerinin altına inerse eğitim o adımda durur:

1. O adımın checkpoint'i **kaydedilmez** ve o adımda doğrulama kaybı ölçülmez. Hugging Face, ölçülen ama kaydedilmeyen bir adımı da "en iyi" sayabiliyordu.
2. Eğitim sonunda korumayı geçen son durum geri yüklenir: bellekteki kopya, yoksa korumayı geçen son checkpoint. O adım daha önce kaydedilmemişse, kayıt seyrek olduğu için, checkpoint olarak kaydedilir. Metriği, geri yüklenen modelin eğitim sonu doğrulama kaybıdır. Versiyon ve oturum bu checkpoint'ten açılır.
3. Erken durdurma da açıksa Hugging Face en iyisini kaydedilenler arasından yükler. Hepsi korumayı geçmiş checkpoint'lerdir.
4. İlk ölçümde düşüş olduysa geri dönülecek iyi bir durum yoktur. Bu adım, kayıt adımı olmasa da kaydedilir ki elde bir model kalsın. Doğrulama bölümü varsa kayıttan önce değerlendirilir; checkpoint'in metriği olur. Log'a `instruction_guard_no_good_checkpoint` uyarısı yazılır.

Kip `stop` iken checkpoint aralığı, ölçüm aralığının katı değilse ona eşitlenir. Erken durdurma da açıksa değerlendirme aralığıyla ölçüm aralığının ortak katına eşitlenir. Böylece kaydedilen her checkpoint korumayı geçmiş bir ölçüm adımıdır.

**Maliyet:** Her ölçüm 12 cevap üretir (en çok 256 token). Apple Silicon test makinesinde (M5 Pro) 1.5B modelle yaklaşık 40 saniye sürdü. Bellekteki kopya ihmal edilebilir sürede alınır. Ölçüm, eğitimin rastgele sayı akışını değiştirmez.

**Ön koşul:** **Talimat ölçüm aralığı** ile **Değerlendirme aralığı** ikisi birden 0 olamaz; şema yapılandırmayı reddeder.

**Ölçülen sonuç (Türkçe hukuk verisiyle SFT, Qwen2.5 1.5B, Apple Silicon test makinesi):** Talimat izleme, eğitimin ilk 100 adımında çöktü. Bu yaklaşık 800 örnek demektir; öğrenme oranı o sırada henüz ısınma aşamasındaydı.

| Ölçüm / değerlendirme / kayıt aralığı | Ne oldu |
|---|---|
| 500 / 500 / 500 | İlk ölçümde (adım 500) 0/12. Geri dönülecek iyi durum yoktu; o adım kaydedildi ve uyarı yazıldı |
| 50 / 50 / 50 | Adım 50'de 3/12, adım 100'de 0/12. Eğitim durdu, adım 50 geri yüklendi; oturumda 4/12 (taban 5/12). 100 adım 8,7 dakika sürdü |
| 50 / 500 / 500 | Aynı sonuç: adım 50 bellekten geri yüklendi ve checkpoint olarak kaydedildi. Doğrulama kaybı (1,7312) ve oturumdaki 12 cevabın 12'si bir önceki satırla aynı. 100 adım 5,5 dakika sürdü; doğrulama kaybı 50. adımda ölçülmedi |

Adım 50 modeli RAG ile tam eğitilmiş modelle aynı düzeyde cevap verdi (ROUGE-L 0,312'ye karşı 0,309). Kapalı kitapta ise geride kaldı (0,210'a karşı 0,243). Bu veriyle hem talimat izlemeyi hem kapalı kitap alan bilgisini koruyan bir checkpoint bulunmadı.

**`stop` kipini kullanırken:** Çöküş erken olabileceği için **Talimat ölçüm aralığı**'nı küçük tutun (ör. 50). Değerlendirme ve checkpoint aralığını olağan değerlerinde bırakın. Yalnızca eğriyi görmek istiyorsanız `measure` kipini kullanın.

**Sınırlar:** Eğitim sırasındaki ölçüm, oturumdaki sınamadan bir iki sınama farklı çıkabilir. Bu denemede aynı taban model eğitimde 4/12, oturumda 5/12 aldı: model eğitimde başka bir veri tipiyle yüklenir (Apple Silicon'da fp32), oturum ise bf16 kullanır. Koruma her zaman kendi tabanıyla, aynı koşullarda karşılaştırır. Sınama 12 sorudan oluşur. Geçen sayı küçük ağırlık değişimleriyle bir iki sınama oynayabilir; bu yüzden varsayılan düşüş payı 2'dir. Koruma talimat izlemeyi ölçer, alan kalitesini ölçmez. Durdurulan model, karışımsız eğitimin sonundaki modelden daha az alan verisi görmüştür; ikisini uçtan uca değerlendirmeyle karşılaştırın. Bellekteki kopya yalnızca adaptörlü (LoRA) eğitimde alınır; adaptörsüz modelde korumayı geçen son checkpoint kullanılır.

### Azami dizi uzunluğu (`max_seq_length`)

**Ne yapar:** Örnek başına token bütçesi. Üç LLM şablonunda da şemadaki üst sınır 1 048 576'dır; gerçek sınırı modelin bağlamı ve bellek belirler. Modelin bağlamından uzun bir değerde ön-uçuş `seq_exceeds_model_context` uyarısı verir.

**Platform nasıl uygular (SFT):** Konuşmanın tamamı sohbet şablonuyla metne çevrilip tokenize edilir, sonra **sağdan** `max_seq_length`'te kesilir; girdiler ve etiketler birlikte kısalır. Sonuç olarak uzun bir örnekte yanıtın sonu, dönüş sonunu bildiren token dahil, kaybolur. İstemin kendisi sınırı aşıyorsa örnekte kayba giren hiç token kalmaz.

**Cevabı tümüyle kesilen örnekler:** **Yalnızca yanıttan öğren** açıkken istem sınırı dolduran bir örnekte kayıp 0/0 olur ve NaN çıkar; batch 1'de tek bir böyle örnek gradyanı NaN yapar ve LoRA ağırlıklarını kalıcı olarak bozar. Bu yüzden eğitim betiği bu örnekleri veri kümesine **hiç almaz** ve sayısını loga yazar (*"... orneginde istem max_seq_length sinirini dolduruyor ... bu ornekler cikarildi"*). Eğitim bölümünün **yarısından fazlası** böyleyse eğitim başlamadan `data_error` ile durur: ayar ya da veri yanlıştır.

> **Dikkat:** En sık neden, istemi uzatan bir alanı (ör. uzun bir bağlam metnini) `input`'a eşlemektir. Gerçek örnek: Türk hukuku veri setinde kanun metni `input`'a eşlenince istem medyan 2.338 token oldu; 1024 token'lık sınırda örneklerin %81'inin cevabı tümüyle kesildi. Bağlam modelin cevabı bulması için gerekiyorsa uzun metni istemin içine koymak yerine [RAG](/app/docs/rag) kullanın.

**Önizlemede görürsünüz:** **Tokenizasyon ve label mask önizlemesi** her örnekte **Kesilecek** işaretini, veri setinin ilk 2000 satırı için **Token uzunluğu dağılımı**'nı (min, p50, p90, p95, max) ve **max_seq_length üzerinde** kalan örneklerin oranını gösterir. Örneklerin %10'undan fazlası sınırı aşarsa `many_truncated_samples` uyarısı çıkar; kayba hiç token girmeyen örnekte `no_loss_tokens` uyarısı çıkar. Ayrıca incelenen satırlardan kaçının cevabının tümüyle kesileceği ayrı bir kutuda yazar; bu oran %50'yi aşarsa önizleme onaylansa bile iş kuyruğa alınmaz.

**Bellek:** Aktivasyon ve logit belleği dizi uzunluğuyla büyür. VRAM tahmini sınırdaysa ön-uçuş değeri düşürmeyi önerir: 1024'ün üstündeyse 512'ye, 513–1024 arasındaysa yaklaşık dörtte üçüne (en az 256); 512 ve altında bu öneri çıkmaz.

**Nasıl seçilir:** Önizlemedeki p95'in biraz üstünde bir değer genelde iyi bir başlangıçtır. SFT'de dolgu batch içindeki en uzun örneğe kadar yapıldığı için verinizden çok büyük bir sınır hesap israf etmez; ama VRAM tahmini ve raporlanan token/sn her dizinin sınıra kadar dolu olduğunu varsayar.

**Sık hata:** Verinin gerçek uzunluğunun altına kesmek. Yanıtlar sessizce kısalır ve model yanıtı yarıda bırakmayı öğrenir.

### Yalnızca yanıttan öğren (`train_on_completions_only`)

**Ne yapar:** İstem token'larını (sistem ve kullanıcı) kayıp dışında bırakır; yalnızca asistanın yanıtları öğrenilir. Varsayılan açık.

**Platform nasıl uygular:** Her asistan mesajı için iki metin üretilir: o mesaja kadar olan konuşma artı "asistan başlıyor" işareti (`add_generation_prompt=True`) ve o mesajı da içeren konuşma. İkisinin token uzunlukları arasında kalan aralık kayba girer. Çok turlu konuşmalarda tüm asistan turları öğrenilir. Sohbet şablonu yanıtın arkasına bir dönüş sonu token'ı ekliyorsa o token da kayba girer; model yanıtı nerede bitireceğini buradan öğrenir. Önizleme ile eğitim aynı mantığı kullanır.

**Kapatırsanız:** Sistem istemi ve kullanıcı mesajları dahil bütün token'lar kayba girer. Genel bilgi: Model kullanıcı sorularını üretmeyi de öğrenir; kapasite bu işe harcanır ve kayıp değerleri iki ayar arasında karşılaştırılamaz hâle gelir.

**Platform kuralı:** **Örnekleri paketle** ile birlikte açılamaz.

### Örnekleri paketle (`packing`)

**Ne yapar:** Kısa örnekleri tek tek doldurmak yerine birleştirip tam uzunlukta bloklara çevirir. SFT'de varsayılan kapalıdır.

**Platform nasıl uygular:** Her örnek tokenize edilir (ve `max_seq_length`'te kesilir), aralarına EOS token'ı konarak tek bir akışa eklenir ve akış `max_seq_length` uzunluğunda bloklara bölünür. Son bloğu dolduramayan kalan token'lar atılır. Etiketler girdiyle aynıdır, yani her şey kayba girer; bu yüzden **Yalnızca yanıttan öğren** kapalı olmalıdır. Dikkat maskesi blok boyunca birdir: aynı bloktaki örnekler birbirini görebilir, belge sınırında ayrı bir maske yoktur. Toplam token sayısı tek bir bloğu bile doldurmuyorsa eğitim bir veri hatasıyla durur.

**Ne zaman:** Çok sayıda kısa örnek varsa ve istemleri de öğrenmeyi kabul ediyorsanız verim için. Genel bilgi: Talimat verisinde yalnızca yanıttan öğrenmenin faydası genelde paketlemenin hız kazancından ağır basar; SFT'de kapalı bırakın.

> **Not:** Ön-uçuştaki **Tahmini adım** satır sayısına göre hesaplanır; paketleme açıkken gerçek adım sayısı blok sayısına göre değişir.

### Sohbet şablonu ve token ayarları

**Sohbet şablonu kaynağı** (`chat_template_source`):

- `base_model` (varsayılan): Taban modelin tokenizer'ındaki sohbet şablonu.
- `custom`: **Özel sohbet şablonu** (Jinja) kullanılır; bu seçenekte alan zorunludur. Özel şablon veri işlemede, üretim örneklerinde ve modelle birlikte kaydedilen tokenizer'da kullanılır; böylece çıkarım da aynı biçimi görür.

Eski yapılandırmalarda görülebilecek `dataset` değeri artık yoktur: veri seti kendi şablonunu taşıyamadığı için `base_model` ile aynı sonucu veriyordu. Bu değer `base_model` olarak okunur.

Taban modelin sohbet şablonu yoksa önizleme `missing_chat_template` hatası verir; `custom` seçip bir şablon girmeniz gerekir.

**Dolgu (pad) token:** Boş bırakılırsa tokenizer'ın kendi dolgu token'ı kullanılır; o da yoksa EOS token'ı dolgu olarak atanır ve önizleme `pad_token_defaulted` uyarısını gösterir. SFT'de dolgu konumlarının etiketi kayıp dışı tutulduğu için bu güvenlidir.

**EOS token:** Tokenizer'ın dizi sonu token'ını değiştirir. Yalnızca tokenizer'daki değer yanlışsa dokunun; sohbet şablonunun kendi bitiş token'ıyla uyumsuz bir değer modelin durmayı öğrenmesini bozabilir (genel bilgi).

**Dolgu yönü:** Varsayılan `right`. Batch 1 ile eğitimde dolgu oluşmadığı için etkisi yoktur. Genel bilgi: Sol dolgu daha çok toplu üretimde önemlidir.

### NEFTune gürültüsü (`neftune_noise_alpha`)

**Ne yapar:** Eğitim sırasında gömme katmanının çıktısına küçük, düzgün dağılımlı gürültü ekler (NEFTune). Değer `TrainingArguments(neftune_noise_alpha)`'ya geçer; boş ya da 0 iken gürültü eklenmez. Çıkarımda etkisi yoktur.

**Genel bilgi:** Bir düzenlileştirici gibi davranır; küçük talimat setlerinde yanıtların akıcılığını ve çeşitliliğini artırdığı raporlanmıştır. Tipik değerler 5–10; aşırı yüksek değerler olgusal doğruluğu bozabilir. Platformda yalnızca SFT şablonunda vardır.

### Üretim örnekleri (`sample_every_n_steps`, `sample_max_new_tokens`, `sample_temperature`)

**Ne yapar:** Eğitim sürerken her **Üretim örneği aralığı (adım)**'nda modelden birkaç istem için yanıt üretir; sonuçlar koşu sayfasındaki **Üretim örnekleri** sekmesinde adım adım görünür. Kayıp bir sayıdır; modelin üslubunun nereye gittiği ise çıktıdan anlaşılır.

**Platform nasıl uygular:** Her istem [sistem istemi, varsa] + kullanıcı mesajı olarak eğitimdeki sohbet şablonuyla biçimlenir (`add_generation_prompt=True`) ve en fazla **Örnek üretim uzunluğu** kadar token üretilir. **Örnek sıcaklığı** 0 ise açgözlü (deterministik) üretim yapılır; 0'dan büyükse o sıcaklıkla örnekleme yapılır. Üretimden önce rastgelelik durumu kaydedilir ve sonra geri yüklenir; örnekleme eğitimin kendisini değiştirmez.

**İstemler:** **Örnek istemler** (`sample_prompts`) gelişmiş ayarlarda, satır başına bir istemdir. SFT varsayılan olarak üç hazır, İngilizce siber güvenlik istemiyle örnek üretir; kendi alanınızın ve dilinizin istemlerini yazabilirsiniz. Örnekleme açıkken istem listesi boş olamaz.

**Maliyet:** Her örnekleme turu, istem sayısı × üretim uzunluğu kadar ek üretim demektir; kısa koşularda aralığı büyütmek ya da 0 yapmak süreyi kısaltır.

> **İpucu:** Adımlar arasında karşılaştırma yapacaksanız **Örnek sıcaklığı**'nı 0 yapın. 0.7'de aynı modelin iki yanıtı da farklı olabilir; değişimin eğitimden mi rastlantıdan mı geldiğini ayıramazsınız.

## Tercih optimizasyonuna özgü alanlar

Şablon: **LLM Tercih Optimizasyonu (ORPO / DPO / KTO)**, `llm-orpo-lora`. Veri `preference` formatındadır: her satırda `prompt`, `chosen` (tercih edilen yanıt) ve `rejected` (reddedilen yanıt); isteğe bağlı satır düzeyindeki `system` alanı **Sistem istemi**'nin önüne geçer.

| Arayüzdeki adı | Alan | Varsayılan | İzin verilen aralık |
|---|---|---|---|
| **Yöntem** | `method` | `orpo` | `orpo`, `dpo`, `kto` |
| **Beta (tercih ağırlığı)** | `beta` | 0.1 | 0.001–1.0 |
| **Referans olasılıklarını önceden hesapla** | `precompute_ref_log_probs` | açık | açık / kapalı |
| **Etiket yumuşatma** | `label_smoothing` | 0.0 | 0–0.5 |
| **Azami dizi uzunluğu (token)** | `max_seq_length` | 1024 | 128–1 048 576 |
| **Sohbet şablonu kaynağı** | `chat_template_source` | `base_model` | `base_model`, `custom` |
| **Üretim örneği aralığı (adım)** | `sample_every_n_steps` | 0 (kapalı) | 0–10 000 |

Ortak alanlardaki farklar: **Öğrenme oranı** 5e-6 (1e-7–1e-3), **Epoch sayısı** 1 (0.1–10).

**Veri nasıl işlenir:** Tokenizer'ın (ya da özel) bir sohbet şablonu varsa satırlar mesaj olarak verilir ve istem şablonla biçimlenir. Şablon yoksa istem ve yanıtlar düz metin olarak kullanılır, sistem metni istemin başına eklenir ve koşu `chat_template_missing` uyarısı yazar. İstem her zaman kayıp dışıdır; kayıp yalnızca yanıtlar üzerinden hesaplanır. Dolgu yönü bu şablonda her zaman `left`'tir.

### Yöntem (`method`)

- **`orpo`** (varsayılan): Referans model gerektirmez. Genel bilgi: ORPO, tercih edilen yanıt üzerindeki olağan SFT kaybına, tercih edilen yanıtın olasılık oranını (odds) reddedilenin üzerine iten bir terim ekler; tek aşamada hem biçimi hem tercihi öğretir. Referanssız bir tercih eğitimi istiyorsanız yöntem budur.
- **`dpo`**: Genel bilgi: Modelin tercih edilen ve reddedilen yanıta verdiği log-olasılık farkını, bir referans modelinkine göre büyütür. Referans, adaptörü devre dışı bırakılmış aynı taban modeldir; ayrı bir ikinci model yüklenmez. TRL 1.x referanssız DPO'yu kaldırdı. Referanssız DPO ayarı (`reference_free`) taşıyan bir yapılandırma gönderirseniz ön kontrol bunu söyler ve iş referansla koşar; referanssız bir tercih eğitimi için ORPO'yu seçin.
- **`kto`**: Çift yerine tek tek "istenen / istenmeyen" etiketiyle çalışır. Platform her tercih çiftini iki örneğe çevirir: (istem, tercih edilen, istenen) ve (istem, reddedilen, istenmeyen). **Cihaz başına batch** en az 2 olmalıdır; KTO'nun KL terimi batch içindeki diğer örneklere göre hesaplanır.

> **Not:** KTO'da her çift iki örneğe dönüştüğü için gerçek adım sayısı, ön-uçuştaki **Tahmini adım**'ın yaklaşık iki katıdır.

### Beta (`beta`)

**Ne yapar:** ORPO'da olasılık oranı teriminin SFT kaybına göre ağırlığıdır. DPO ve KTO'da örtük ödülün "sıcaklığı"dır.

**Genel bilgi:**

- ORPO'da beta'yı büyütmek tercih terimini ağırlaştırır: model reddedilen yanıttan daha sert uzaklaşır, ama akıcılığın bozulma riski artar. Küçültmek modeli SFT davranışına yakın tutar.
- DPO'da beta, modelin referanstan ne kadar uzaklaşabileceğini denetler: büyük beta modeli referansa daha yakın tutar, küçük beta daha büyük sapmalara izin verir.
- İki aile için de yaygın başlangıç değeri 0.1'dir (platform varsayılanı).

### Referans ayarları (`precompute_ref_log_probs`, `label_smoothing`)

- **Referans olasılıklarını önceden hesapla:** Yalnızca DPO'da; referansın log-olasılıkları eğitimden önce bir geçişte hesaplanır; eğitim döngüsünde referans için ayrıca ileri geçiş yapılmaz.
- **Etiket yumuşatma:** Yalnızca DPO'ya geçirilir; ORPO ve KTO'da etkisi yoktur. Genel bilgi: Tercih etiketlerinin bir kısmının yanlış olabileceğini varsayan, daha temkinli bir DPO kaybı verir; etiketleriniz gürültülüyse 0.1 civarı denenebilir.

### Uzunluk (`max_seq_length`)

**Azami dizi uzunluğu (token)** istem ve yanıtın toplam bütçesidir (TRL'de `max_length`). Bütçeyi aşan örneği TRL sondan kırpar: istem korunur, yanıtın sonu kesilir. İstemleriniz uzunsa bu değeri artırın; aksi hâlde yanıtın büyük kısmı kaybın dışında kalır. TRL 1.x ayrı bir istem bütçesi (`max_prompt_length`) almaz; bu alanı taşıyan bir yapılandırmada ön kontrol bilgi verir.

**Bellek (genel bilgi):** TRL tercih eğiticileri her istem için hem tercih edilen hem reddedilen yanıtı işler; aynı uzunlukta bir SFT örneğine göre aktivasyon belleği belirgin artar. Platformun VRAM formülü bu farkı ayrıca modellemez; tahmini bu şablonda iyimser okuyun.

### Diğer farklar

- **Sohbet şablonu kaynağı** yalnızca `base_model` ve `custom` seçeneklerini sunar.
- Üretim örnekleri varsayılan olarak kapalıdır ve istem listesi boştur. Örneklemeyi açarsanız **Örnek istemler**'e en az bir istem yazın; boş listeyle yapılandırma reddedilir. Tercih şablonunda liste en fazla 20 istem alır (SFT'de böyle bir sınır yoktur).
- Eğitim sonunda kullanılan yöntem ve beta, adaptörün yanına `preference_method.json` olarak yazılır.

## Devam eğitimine özgü alanlar

Şablon: **LLM Sürekli Ön-Eğitim (CPT)**, `llm-continued-pretrain`. Veri `raw-text` formatındadır: her satırın `text` alanı bir belgedir. Sohbet şablonu kullanılmaz ve **tüm token'lar kayba girer**; önizleme bunu `all_tokens_in_loss` uyarısıyla söyler.

| Arayüzdeki adı | Alan | Varsayılan | İzin verilen aralık |
|---|---|---|---|
| **Azami dizi uzunluğu (token)** | `max_seq_length` | 1024 | 128–1 048 576 |
| **Örnekleri paketle** | `packing` | açık | açık / kapalı |
| **Belge sonuna EOS ekle** | `append_eos` | açık | açık / kapalı |
| **Gömmeleri de eğit** | `train_embeddings` | kapalı | açık / kapalı |

Ortak alanlardaki farklar: **Öğrenme oranı** 1e-4 (1e-7–1e-3), **Epoch sayısı** 1 (0.1–10), **Isınma oranı** 0.02.

### Örnekleri paketle (`packing`) — devam eğitiminde

**Açıkken (varsayılan):** Bütün belgeler tokenize edilir, (açıksa) her birinin sonuna EOS eklenir, tek bir akışta birleştirilir ve `max_seq_length` uzunluğunda bloklara bölünür. Son bloğu dolduramayan kalan token'lar atılır. Dolgu hiç oluşmaz; GPU her adımda tam dolu bloklarla çalışır. Devam eğitiminde zaten kayıp maskesi olmadığı için paketleme güvenlidir.

**Kapalıyken:** Her belge ayrı bir örnektir ve `max_seq_length`'te kesilir.

> **Dikkat:** Paketleme kapalıyken `max_seq_length`'ten uzun belgelerin geri kalanı eğitime **hiç girmez**. Uzun belgeleriniz varsa paketlemeyi açık bırakın.

**Önizleme:** Paketleme açıkken önizlemedeki uzunluklar belge başınadır, blok başına değil; kesilme uyarıları bu yüzden geçerli olmayabilir (`packing_enabled` uyarısı). Ön-uçuştaki **Tahmini adım** belge sayısına göre hesaplanır; gerçek adım sayısı blok sayısına göre değişir.

> **Dikkat:** Paketleme doğrulama bölümüne de uygulanır. Doğrulama bölümünün toplam token sayısı tek bir bloğu doldurmuyorsa değerlendirme yapılmaz; erken durdurma açıksa eğitim başlarken durur.

### Belge sonuna EOS ekle (`append_eos`)

**Ne yapar:** Her belgenin sonuna dizi sonu token'ını ekler. Etiketler dolgu kimliğine göre değil dikkat maskesine göre kurulduğu için eklenen EOS da kayba girer; dolgu token'ı EOS ile aynı olsa bile.

**Kapatırsanız:** Paketlenmiş belgeler birbirine karışır ve model bir belgenin nerede bittiğini öğrenmez; genel bilgi olarak üretimler durmadan devam etme eğilimi gösterir.

### Gömmeleri de eğit (`train_embeddings`)

**Ne yapar:** `embed_tokens` ve `lm_head` katmanlarını adaptörle birlikte tamamen eğitir (bu ikisi `modules_to_save`'e eklenir; sizin yazdığınız modüller de korunur).

**Ne zaman (genel bilgi):** Alanınızda taban tokenizer'ın kötü böldüğü çok sayıda terim varsa ve modelin bunların temsilini öğrenmesi gerekiyorsa. Bu iki büyük matris için tam parametre belleği ve optimizer durumu harcanır; unutma riski de artar. Üslup uyarlaması için değmez.

### Devam eğitiminin ölçümü

Eğitim sonunda doğrulama bölümü varsa `eval/perplexity = exp(eval_loss)` bir kez hesaplanır ve şablonun birincil metriği olur. Genel bilgi: Devam eğitimi talimat izleme yeteneğini aşındırabilir; talimatla eğitilmiş (instruct) bir modele CPT uyguladıktan sonra çoğunlukla yeniden SFT gerekir.

## Doğrulama kuralları

Aralık dışı değerler ve birbiriyle çelişen birleşimler şablon yapılandırması doğrulanırken reddedilir. Bu durumda formda ön-uçuş sonucu gelmez ve **Kuyruğa al** etkinleşmez; önizleme oluştururken ya da API'den işi gönderirken "... şablonunun yapılandırması geçersiz." hatası (`template_config_invalid`) döner. Neden bulmak için şu tabloyu kullanın:

| Kural | Şablon | Çözüm |
|---|---|---|
| **LoRA alpha**, **LoRA rank (r)**'den küçük | LoRA kullanan şablonlar | Alpha'yı en az rank kadar yapın |
| **Adapter katmanları** `custom` ama `target_modules` boş | LoRA kullanan şablonlar | Hazır bir seçenek seçin ya da **Hedef modüller**'e modül adlarını yazın |
| **Öğrenme oranı zamanlayıcısı** `constant` ve **Isınma oranı** 0'dan büyük | ortak alanları kullanan tüm şablonlar | `constant_with_warmup` seçin ya da ısınmayı 0 yapın |
| **Erken durdurma sabrı** 0'dan büyük ve **Değerlendirme aralığı** 0 | ortak alanları kullanan tüm şablonlar | Bir değerlendirme aralığı verin ya da sabrı 0 yapın |
| **Örnekleri paketle** ve **Yalnızca yanıttan öğren** birlikte açık | SFT | Birini kapatın |
| **Sohbet şablonu kaynağı** `custom` ama **Özel sohbet şablonu** boş | SFT, tercih | Şablonu girin |
| **Üretim örneği aralığı** 0'dan büyük ama `sample_prompts` boş | SFT, tercih | **Örnek istemler** alanına istem yazın ya da aralığı 0 yapın |
| **Yöntem** `kto` ve **Cihaz başına batch** 2'den küçük | tercih | Batch'i en az 2 yapın |
| **Eğitim arka ucu** `unsloth` ve **Quantization** `8bit` | LLM şablonları | `4bit-nf4` ya da `none` seçin, veya `hf` |
| Şemada olmayan bir alan adı | tüm şablonlar (API) | Alan adını düzeltin; bilinmeyen alan sessizce yok sayılmaz |

Şemadan geçen bir yapılandırma ön-uçuşta ayrıca denetlenir. Parametrelerle ilgili ön-uçuş bulguları:

| Kod | Önem | Ne der | **Uygula** ne yapar |
|---|---|---|---|
| `early_stopping_without_validation` | hata | Erken durdurma açık ama doğrulama bölümü boş | Sabrı 0 yapar |
| `dataset_format_config_mismatch` | hata | Yapılandırmadaki format veri setininkiyle aynı değil | Veri setinin formatını yazar |
| `quantization_unsupported` | hata | Seçilen quantization bu taban modelde yok | Uygun ilk quantization'a geçirir (varsa) |
| `bitsandbytes_unavailable` | hata | Bu makinede 4-bit/8-bit ya da 8-bit/paged optimizer çalışmaz | `none` ve `adamw_torch`'a geçirir (mümkünse) |
| `vram_exceeded` | hata | Tahmini VRAM kapasiteyi aşıyor; iş kuyruğa alınmaz | İlk uygulanabilir öneriyi uygular |
| `vram_tight` | uyarı | Tahmin kapasitenin %85'i ya da üstü | İlk uygulanabilir öneriyi uygular |
| `soft_vram_limit_exceeded` | uyarı | Tahmin **VRAM yumuşak tavanı**'nın üstünde | — |
| `host_ram_exceeded` | hata | Eğitimin host RAM ihtiyacı iş konteynerinin sabit sınırını aşıyor; iş host RAM'i yetmediği için durdurulurdu | Unsloth'ta host RAM'e sığan en uzun `max_seq_length`'e indirir; Hugging Face yolunda düzeltme yoktur |
| `host_ram_tight` | uyarı | Eğitimin host RAM ihtiyacı şu anki boş bellekten hesaplanan sınırı aşıyor | Unsloth'ta host RAM'e sığan en uzun `max_seq_length`'e indirir; Hugging Face yolunda diğer uygulamaları kapatıp bellek boşaltın |
| `seq_exceeds_model_context` | uyarı | `max_seq_length` modelin eğitildiği bağlamdan uzun | Modelin bağlam uzunluğuna indirir |
| `unsloth_*` | `unsloth` seçiliyse hata, `auto`'da bilgi | Unsloth'un bu işte neden kullanılamadığı | `unsloth` açıkça seçildiyse ve neden quantization ise `4bit-nf4`'e geçirir; bilgi notlarında düğme yoktur |

## Platformun parametreler etrafındaki yardımları

### Varsayılanlar nereden gelir

1. Her şablonun şeması kendi varsayılanlarını taşır. LLM şablonlarında quantization `auto` (ön kontrol bellek tahminine göre bf16 LoRA ya da QLoRA seçer), optimizer `paged_adamw_8bit`.
2. İşi alacak düğümde bitsandbytes yoksa (hesaplama arka ucu `cuda` ya da `rocm` değilse; ör. Apple Silicon, CPU) sunucu bu iki varsayılanı düğüme göre düzeltir: **Quantization** `none`, **Optimizer** `adamw_torch`, yani bf16 LoRA. Form bunu bir bilgi kutusuyla söyler: "Bu makine ... : bitsandbytes yok. Varsayılanlar bu makineye göre ayarlandı: ...".
3. API ile eksik alanla gelen istekler aynı düğüm varsayılanlarını alır; formda ve API'de aynı istek aynı yapılandırmayla koşar.
4. Açıkça gönderdiğiniz bir değer sessizce değiştirilmez. Uyumsuzsa ön-uçuş hatası ve bir düzeltme önerisi gösterilir; uygulamak sizin tıkınızdır.
5. Düğüm henüz bilinmiyorsa hiçbir varsayılan değiştirilmez.
6. Bir koşuyu klonlayarak yeni eğitim açtığınızda (`/app/runs/new?from=...` bağlantısı; ör. başarısız bir koşunun hata kartından) form o koşunun yapılandırmasıyla, varsayılanların üstüne yazılarak açılır.

### Etkin batch ve adım tahmini

Özet kartındaki **Tahmini adım**:

```
etkin batch   = per_device_batch_size × gradient_accumulation_steps
tahmini adım  = ⌈eğitim satırı ÷ etkin batch⌉ × num_epochs   (max_steps verilmişse en fazla max_steps)
```

Eğitim satırı, veri seti versiyonunun yalnızca **train** bölümüdür; doğrulama ve test dahil edilmez. Tahmin satır sayısına dayanır: paketlemede gerçek adım blok sayısına göre, KTO'da çift sayısının iki katına göre değişir.

### VRAM tahmini

Özet kartında **Tahmini VRAM**, **Kapasite**, bir doluluk çubuğu, bölge (**Güvenli**, **Sınırda**, **Kapasiteyi aşıyor**), yöntem (**analitik tahmin** ya da **ölçümle kalibre edilmiş**) ve **VRAM dağılımı** (**Ağırlıklar**, **Aktivasyon**, **Optimizer**, **Gradyan**, **LoRA**, **Ek yük**) gösterilir. Bölgeler: kullanım %85'in altında **Güvenli**, %85 ve üstü **Sınırda** (uyarı), %100'ün üstü **Kapasiteyi aşıyor** (iş kuyruğa alınmaz).

> **Teknik ayrıntı:** Analitik formül (`backend/app/services/vram.py`), MB cinsinden:
>
> ```
> toplam      = (ağırlıklar + lora + gradyan + optimizer + aktivasyon + ek_yük) × 1.15
> ağırlıklar  = parametre_sayısı × bayt_param      4bit-nf4: 0.55 · 8bit: 1.05 · none: 2.0
>             + sözlük × hidden × (6 − bayt_param)  (4/8-bit, Hugging Face: gömme fp32 + bf16 kopya)
> lora_param  = katman × Σ_modül r × (d_in + d_out)  MLP ara boyutu ≈ 2.7 × hidden varsayılır
> lora        = lora_param × 2 bayt;  gradyan = lora_param × 2 bayt
> optimizer   = lora_param × (paged_adamw_8bit / adamw_8bit: 2 · adafactor: 4 · adamw_torch: 8)
> aktivasyon  = batch × konum × hidden × 2 × (checkpoint açık: katman + k · kapalı: k × katman)
>             + batch × logit_konumu × sözlük × 12 bayt      (logit tensörü)
>               SFT ve sürekli ön eğitim, Hugging Face: min(batch × logit_konumu, 256) × sözlük × 12
>             k = 36 (dil modeli) · 22 (encoder); konum dil modelinde ve metin
>             encoder'ında seq'tir, görüntü, ses ve Whisper'da girdiden gelir
> ek_yük      = 800 MB
> ```
>
> Logit terimi büyük sözlüklü modellerde baskın olabilir: sözlüğü 150 000 civarında olan bir modelde batch 1 ve 1024 token için tam tensör ~1,8 GB eder. SFT ve sürekli ön eğitimde Hugging Face yolu kaybı parçalı hesaplar: `lm_head` yalnızca kayba giren token'larda, 256'lık parçalarla çalışır ve tepe logit belleği ~445 MB'ta sabit kalır (`training/common/chunked_loss.py`; kayıp ve gradyan standart kayıpla aynıdır). Tercih eğitimi (ORPO, DPO, KTO) TRL'in kendi kaybıyla tam tensörü kullanır; orada **Azami dizi uzunluğu**'nu düşürmenin VRAM'e etkisi büyüktür.

**Unsloth arka ucunda** formül farklıdır, çünkü Unsloth'un gradyan checkpoint'i (`use_gradient_checkpointing="unsloth"`) katman sınırlarını GPU yerine **host RAM**'de tutar ve kaybı tam logit tensörü olmadan, parça parça hesaplar. Hugging Face formülü Unsloth işleri için 4-16 kat fazla tahmin eder: 8 GB'lık referans kart Qwen3-1.7B'yi 16.384 token'da eğitebildiği hâlde o formülle ön-uçuş 3.072 token'ı bile reddederdi.

> **Teknik ayrıntı:** Unsloth formülü (yalnızca dil modeli LoRA'sı):
>
> ```
> gömme_param = sözlük × hidden × (paylaşılıyorsa 1, değilse ya da bilinmiyorsa 2)
> ağırlıklar  = (parametre_sayısı − gömme_param) × bayt_param + gömme_param × 2   (gömme ve çıkış bf16)
> katman_eni  = (parametre_sayısı − gömme_param) ÷ katman ÷ hidden
> aktivasyon  = batch × seq × k × katman_eni                   (checkpoint açık)
>             + min(batch × seq, 1024) × sözlük × 4 bayt       (kaybın bir parçası)
>             k = 3,6 (lora_dropout 0) · 9 (dropout > 0 ya da bilinmiyor)
> host_RAM    = 2.300 MB + katman × 2^⌈log2(batch × seq × hidden × 2 bayt)⌉   (checkpoint açık)
> ```
>
> LoRA, gradyan, optimizer ve ek yük Hugging Face'teki gibidir; toplam yine 1,15 ile çarpılır. Checkpoint kapalıyken katmanlar GPU'da kalır: aktivasyon Hugging Face formülüdür (logit terimi yerine kayıp parçası), host RAM yalnızca 2.300 MB'tır. Gömme ile çıkış katmanının paylaşılıp paylaşılmadığı (`tie_word_embeddings`) model kaydından gelir. Hugging Face'ten içe aktarmada `config.json`'dan okunur; yazılı değilse mimarinin varsayılanı kullanılır.
>
> Belleği en çok `lora_dropout` belirler: 0 iken Unsloth birleşik LoRA çekirdeklerini kullanır. Dropout 0'dan büyükse (ör. Hugging Face varsayılanı 0,05) çekirdekler kapanır ve token başına GPU maliyeti 2,5-3,6 kat artar. 8 GB'lık referans kartta (RTX 4060) ölçülen: Qwen3-1.7B 16.384 token'da dropout 0 ile 3,0 GB, 0,05 ile 5,2 GB. Boş bırakılan dropout Unsloth'ta zaten 0 olur. Elle 0'dan büyük verilmişse ve tahmin sınırdaysa ilk öneri `lora_dropout`'u 0 yapmaktır. Katsayılar aynı kartta ölçüldü (batch 1, tam uzunlukta dizi). Platform üzerinden 10 adımlık işlerde tahmin kartta görülen tepenin 1,5-1,7 katıydı; hiçbir ölçümde altında kalmadı.
>
> Host RAM'de katman sınırları, katman başına bir pinned bellek tamponunda tutulur. PyTorch her tamponu bir sonraki 2'nin kuvvetine yuvarlar: Qwen3-4B'de 4.096 ve 6.144 token aynı 32 MB'lık tamponu tutar. 2,3 GB'lık taban sürecin kendisidir (torch, Unsloth, derlenen çekirdekler, veri). Platform işleriyle denendi: ön-uçuşun host RAM uyarısı verdiği dört işin dördü de host RAM'i yetmediği için durduruldu. Tahminin altında kalan iki iş tamamlandı; tahmin gerçek tepenin %4-6 üstündeydi.
>
> Hugging Face yolunda dil modeli LoRA eğitiminin host RAM'i bağlamdan bağımsızdır: süreç (torch, CUDA bağlamı, tokenizer, bellekteki veri), değerlendirme ve örnekleme, ~2.400 MB (`HF_LLM_HOST_BASE_MB`; referans iş istasyonunda Qwen2.5 1.5B ile ölçüldü: 40 adımda 1.914 MB, tam koşuda 2.344 MB). Koşuların host RAM tepesi bu tahmini de yalnızca yükselterek kalibre eder. Masaüstü açık bir makinede otomatik sınır bunun altına düşebilir; ön-uçuş o zaman `host_ram_tight` uyarısı verir.
>
> Birleşik bellekli makinelerde (DGX Spark) host'a taşınan katman sınırları aynı bellek havuzundadır ve aktivasyona eklenir. Ayrı GPU'lu makinede ön-uçuş host RAM ihtiyacını iş konteynerinin sınırıyla karşılaştırır (`training_job_memory_limit_mb`). Sabit bir sınır aşılıyorsa `host_ram_exceeded` hatası çıkar. Otomatik sınır işin başladığı andaki boş belleğe bağlıdır; aşılıyorsa `host_ram_tight` uyarısı çıkar. İkisinde de host RAM'e sığan en uzun `max_seq_length` düzeltme olarak önerilir. Özet kartında **Tahmini host RAM (Unsloth)** satırı bu sayıyı gösterir.

**Kalibrasyon:** Bir koşu tamamlandığında ölçülen tepe VRAM, taban modelin profiline (quantization, dizi uzunluğu, batch ve eğitim arka ucu ile birlikte; son 20 ölçüm) yazılır. Sonraki tahminde aynı quantization ve arka uçla yapılmış, dizi uzunluğu ve batch'i en yakın ölçüm bulunur; formül o ölçümün koşullarında yeniden hesaplanır ve oran (1,0–1,6 aralığına sınırlanarak: ölçüm tahmini yalnızca yükseltir, çünkü koşunun tepesi veriye bağlıdır) yeni tahmine uygulanır. Ölçüm kaydı şablonu tutmaz; SFT ve tercih koşuları aynı modelin profilini paylaşır. Unsloth'ta işin ölçülen host RAM tepesi (konteynerin cgroup'u) de aynı kayda yazılır ve host RAM tahminini aynı kuralla kalibre eder: oran 1,0–1,6, yalnızca yükseltir. Önerilen sığan `max_seq_length` kalibre edilmiş tahmine göre hesaplanır.

**Kapasite:** İşi alacak düğümün ölçülen belleğinden hesaplanan kullanılabilir bellektir (birleşik bellekli makinelerde toplamın bir payı); düğüm bilinmiyorsa etkin donanım profili kullanılır. Ayrıntı: [Donanım, bellek ve kapasite](/app/docs/donanim).

**Öneriler:** Bölge **Sınırda** ya da **Kapasiteyi aşıyor** ise şu sırayla, bu şablonda ve bu makinede uygulanabilir olanlar listelenir: 4-bit NF4'e geçmek, gradyan checkpoint'i açmak, batch'i 1'e indirip biriktirmeyi artırmak, `max_seq_length`'i düşürmek, 8-bit optimizer'a geçmek, `lora_r`'yi 16'ya indirmek. Hiçbiri uygulanamıyorsa "daha küçük bir taban model seçin" önerisi çıkar. Bitsandbytes olmayan makinede 4-bit ve 8-bit optimizer önerileri gösterilmez.

> **Dikkat:** VRAM göstergesinin **Öneriler** listesindeki batch önerisinin **Uygula** düğmesi yalnızca **Cihaz başına batch**'i 1 yapar. Etkin batch'i korumak için **Gradyan biriktirme adımı**'nı aynı oranda elle artırın ya da ön-uçuş listesindeki `vram_exceeded` / `vram_tight` satırının **Uygula** düğmesini kullanın; o ikisini birlikte değiştirir (biriktirme en fazla 64).

### Süre tahmini

Özet kartındaki **Tahmini süre** yalnızca ölçümden gelir; teorik bir hız hesabı yapılmaz:

1. Aynı şablon, aynı taban model ve aynı GPU modelinde tamamlanmış, demo olmayan son 20 koşu aranır.
2. Bu koşuların ölçülen ortalama adım/sn değerlerinin medyanı alınır.
3. Hızı belirleyen ayarlar (`max_seq_length`, `per_device_batch_size`, `gradient_accumulation_steps`, `quantization`, `gradient_checkpointing`) bu işle aynı olan koşu varsa yalnızca onlar kullanılır. Yoksa hız etkin batch oranıyla ölçeklenir ve kart bunu söyler: "Geçmiş koşular farklı ayarlarla ölçüldü; efektif batch farkına göre ölçeklendi."
4. Model yükleme, tokenizasyon ve değerlendirme gibi adım dışı süreler geçmiş koşulardan medyan olarak eklenir; en hızlı ve en yavaş koşuya göre bir aralık verilir.

Geçmiş yoksa sayı uydurulmaz: kart **Ölçülmedi** yazar ve nedenini verir ("Bu şablon + model + donanımda tamamlanmış koşu yok; ilk koşu ölçecek.").

### Bellek yetmezliği (OOM) sonrası otomatik düşürme

Eğitim bellek yetmezliğiyle (çıkış kodu 2) biterse platform işi **bir kez** daha küçük bir yapılandırmayla yeniden kuyruğa alır:

1. **Cihaz başına batch** 1'den büyükse yarıya iner ve **Gradyan biriktirme adımı** aynı oranda artar (en fazla 64); etkin batch korunur.
2. Batch zaten 1 ise **Azami dizi uzunluğu** 256 ya da üzerindeyse yaklaşık dörtte üçüne iner (8'in katına yuvarlanır, en az 128).
3. Yeni iş "(auto-downscaled)" ekli adla ve `auto-downscaled` etiketiyle oluşturulur; başlangıç noktası (devam edilen checkpoint ya da önceki versiyon) korunur. [Eğitimler](/app/runs) listesinde yeni iş **Otomatik düşürme uygulandı** rozetiyle görünür; bellek yetmeyen koşunun sayfasında da aynı başlıklı bir uyarı çıkar. Hangi değerin değiştiğini görmek için iki koşuyu [karşılaştırma](/app/runs/compare) sayfasındaki **Parametre farkları** ile yan yana koyun.
4. Yeniden denemenin kendisi de bellek yetmezliğiyle biterse tekrar denenmez.

Bellek **model yüklenirken** (ilk adımdan önce) yetmediyse batch ya da dizi uzunluğu yüklemeyi küçültmez. Bu durumda yeniden deneme yalnızca quantization açılarak yapılır: `quantization` `none` ise `4bit-nf4` olur, diğer ayarlar korunur. Model zaten quantize edilmişse ya da düğüm 4-bit'i desteklemiyorsa yeniden deneme açılmaz; daha küçük bir model seçin. Örnek: test için kullanılan DGX Spark'ta 12 GB'lık CUDA tavanıyla 7B bir model bf16 yüklenirken bellek yetmedi; bu durumda dizi uzunluğunu kısaltmak aynı hatayı tekrarlatır.

> **Dikkat:** Platform varsayılanında batch zaten 1 olduğu için otomatik düşürme çoğunlukla **Azami dizi uzunluğu**'nu kısaltır. Bu, daha fazla örneğin kesilmesi demektir. Yeniden denenen işin sonuçlarını yorumlamadan önce yeni uzunluğun verinize yetip yetmediğini önizlemeden kontrol edin.

## Pratik tarifler

Her tarifte önce neye bakacağınız, sonra hangi parametreye nasıl dokunacağınız ve nedeni var. Önerilerin sayısal kısmı genel bilgidir; kendi verinizde bir tarama ile doğrulayın ([Hiperparametre taramaları](/app/docs/taramalar)).

### Birkaç yüz örnekle bir LLM'i alana uyarlamak

1. Doğrulama bölümü olduğundan emin olun. Değerlendirme ve erken durdurma ona bağlıdır. Birkaç yüz satırda bile birkaç düzine doğrulama örneği eğrinin anlamlı olmasını sağlar.
2. Önce küçük bir modelle başlayın. Döngü hızlanır; ayarlar oturunca büyük modele geçersiniz.
3. Önizlemeyi okuyun. Kayba yalnızca yanıtların girdiğini ve örneklerin kesilmediğini görün; **Azami dizi uzunluğu**'nu p95'in biraz üstüne ayarlayın.
4. **Ayarlar:**

| Alan | Öneri | Neden |
|---|---|---|
| **Epoch sayısı** | 3 (varsayılan) | Az veride model birkaç geçişe ihtiyaç duyar; fazlası ezberdir |
| **Öğrenme oranı** | 2e-4 (varsayılan) | LoRA için tipik aralığın ortası |
| **LoRA rank (r)** / **LoRA alpha** | 16 / 32 ya da 8 / 16 | Az veri büyük kapasiteyi haklı çıkarmaz |
| **LoRA dropout** | 0.05–0.1 | Ezbere karşı ucuz düzenlileştirme |
| **Değerlendirme aralığı (adım)** | 10 | Kısa koşuda eğrinin şeklini görmek için |
| **Checkpoint aralığı (adım)** | 10 ya da 20 | Değerlendirmenin katı: her checkpoint'in kendi ölçümü olsun |
| **Erken durdurma sabrı** | 2–3 | Doğrulama kaybı yükselmeye başlayınca dursun |
| **Isınma oranı** | 0.1 (toplam adım 100'ün altındaysa) | Birkaç adımlık gerçek bir ısınma |

5. Adım sayısını hesaplayın. Örneğin 320 eğitim satırı ve etkin batch 8 ile epoch başına 40, üç epoch'ta 120 adım. Bu sayıyı **Tahmini adım** ile karşılaştırın.
6. Örneklere bakın. Kendi alanınızın istemlerini **Örnek istemler** alanına yazın (varsayılan istemler siber güvenlik içindir) ve **Örnek sıcaklığı**'nı 0 yapın.
7. Değerlendirin. Doğrulama kaybı tek başına kaliteyi söylemez; bkz. [Değerlendirme](/app/docs/degerlendirme).

### Kayıp düşmüyor

1. Önce veriyi eleyin. Önizlemede `no_loss_tokens`, `empty_content` ya da `uniform_token_length` uyarıları varsa sorun parametre değil veridir: alan adları formatla uyuşmuyor ya da yanıtlar kesiliyordur.
2. Kayıp baştan düşük ve düz mü? Model bu görevi zaten biliyor olabilir ya da yanıtlar çok kısa ve kolaydır. Üretim örneklerine bakın; sorun yoksa eğitim gereksiz olabilir.
3. Öğrenme oranı eğrisine bakın. Oran gerçekten tepe değere çıkıyor mu? Isınma çok uzunsa koşunun büyük kısmı düşük oranla geçer.
4. Öğrenme oranı düşük mü? SFT'de 1e-5 ve altı LoRA için çoğu zaman yetersizdir; 1e-4–2e-4 deneyin. Sezgi: Adaptör sıfırdan başlar; küçük adımlarla anlamlı bir büyüklüğe ulaşamaz.
5. Adım sayısı yeterli mi? Küçük veride büyük etkin batch epoch başına çok az adım bırakır; biriktirmeyi azaltın ya da epoch'u artırın.
6. Kapasite yeterli mi? `attention` yerine `attention+mlp`, ya da rank 32 deneyin.
7. Kayıp sıçrıyor ya da NaN mı? Bu ters durumdur: öğrenme oranını düşürün, **Gradyan kırpma eşiği**'ni 0.5 yapın, CUDA'da **bf16 hesaplama**'nın açık olduğundan emin olun.

### Doğrulama kaybı yükseliyor (aşırı öğrenme)

Koşu sayfası bunu kendisi fark eder: doğrulama kaybı en iyi değerinden sonra art arda en az iki değerlendirmede iyileşmezse, en iyiden en az %0,5 kötüyse ve aynı sürede eğitim kaybı düştüyse **Aşırı öğrenme işareti** uyarısı çıkar. Uyarı koşu sürerken de görünür. Tek seferlik bir yükseliş uyarı üretmez: Türkçe hukuk verisiyle yapılan gerçek bir SFT koşusunda doğrulama kaybı 3000. adımda 1,074'ten 1,082'ye çıktı, sonra 1,069 ile yeni bir dibe indi; bu yükseliş gürültüydü.

1. Erken durdurmayı açın (sabır 2–3). Model versiyonu zaten kendi adımında ölçülmüş en düşük `eval_loss`'lu checkpoint'e bağlanır; erken durdurma ayrıca boşa giden GPU saatini keser.
2. Epoch sayısını azaltın. Doğrulama kaybının dibe vurduğu adım, kaç epoch'un yettiğini söyler.
3. Öğrenme oranını düşürün. Model aynı noktaya daha yavaş ve daha düzgün yaklaşır.
4. Kapasiteyi kısın. Daha küçük rank, `attention` katmanları. Sezgi: Ezberlemek için de kapasite gerekir.
5. Düzenlileştirin. **LoRA dropout** 0.1; SFT'de **NEFTune gürültüsü** 5.
6. Veriyi gözden geçirin. Daha fazla ve çeşitli örnek en kalıcı çözümdür. Ön-uçuştaki `split_leakage` uyarısı train ile doğrulama arasında yakın kopyalar olduğunu söyler; bu durumda doğrulama kaybı gerçekte olduğundan iyimserdir.

> **Not:** Genel bilgi: SFT'de doğrulama kaybı hafifçe yükselirken üretim kalitesi bir süre daha iyileşmeye devam edebilir. Kararı yalnızca kayba bakarak vermeyin; üretim örneklerine ve ayrı bir değerlendirmeye bakın.

### Bellek yetmedi (OOM)

Platform zaten bir kez otomatik düşürme dener. Kendiniz ayarlıyorsanız ucuzdan pahalıya şu sırayla ilerleyin:

1. Batch'i 1'e indirin, biriktirmeyi aynı oranda artırın. Etkin batch ve öğrenme dinamiği korunur; yalnızca adım biraz uzar.
2. **Azami dizi uzunluğu**'nu önizlemedeki p95'e kadar düşürün. Aktivasyon ve logit belleği doğrudan düşer.
3. **Gradyan checkpoint**'i açın. Süre karşılığında aktivasyon belleği büyük ölçüde azalır.
4. CUDA'daysanız 4-bit NF4'e geçin. Taban ağırlıkların payı 16-bit'e göre kabaca dörtte bire iner. `auto` bunu bf16 sığmadığında kendisi yapar; sınırda kalan bir bf16 yapılandırmasında elle geçebilirsiniz (sunulan bf16 modelin kalitesi düşebilir).
5. CUDA'daysanız 8-bit optimizer kullanın (`paged_adamw_8bit`).
6. Adaptörü küçültün. `attention` katmanları ya da rank 8–16.
7. NVIDIA'daysanız Unsloth'u deneyin (`auto` ya da `unsloth`); daha az bellekle çalışır.
8. Daha küçük bir taban model seçin.

Şablona özgü: Tercih optimizasyonunda **Azami dizi uzunluğu**'nu düşürün; KTO'da batch 2'nin altına inemez. Devam eğitiminde **Gömmeleri de eğit**'i kapatın. Apple Silicon ve DGX Spark gibi birleşik bellekli makinelerde bellek davranışı için bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

### Model cevap biçimini öğrenmedi

1. Üretim örneklerini adım adım izleyin. Biçim hiç mi gelmiyor, yoksa geliyor ama tutarsız mı?
2. Önizlemede yanıtın tamamının kayba girdiğini doğrulayın, dönüş sonu token'ı dahil. Kesilen örneklerde model yanıtın sonunu ve durmayı öğrenemez.
3. **Yalnızca yanıttan öğren** açık olsun. Aksi hâlde kapasitenin bir kısmı soruları öğrenmeye gider.
4. Eğitimdeki ve çıkarımdaki biçim aynı olmalı. Aynı sohbet şablonu ve aynı sistem istemi. Özel şablonla eğittiyseniz şablon modelle birlikte kaydedilir; çıkarımda başka bir şablon kullanmayın.
5. Veri tutarlı mı? Genel bilgi: Örneklerin bir kısmı bir biçimde, bir kısmı başka biçimdeyse model ikisinin ortalamasını üretir.
6. Yeterince öğrendi mi? Kayıp hâlâ düşüyorsa epoch'u ya da öğrenme oranını artırın.
7. Model durmuyor mu? Yanıtların sonu kesiliyorsa uzunluğu artırın; devam eğitiminde **Belge sonuna EOS ekle**'yi açık tutun; taban modelin sohbet şablonu yoksa (ham taban model) bir özel şablon verin.

### Eğitim çok yavaş

1. Bellek varsa **Gradyan checkpoint**'i kapatın.
2. Batch'i artırıp biriktirmeyi azaltın (etkin batch aynı kalsın).
3. NVIDIA'da Unsloth'u kullanın; CUDA'da bellek yetiyorsa `none` (16-bit LoRA) 4-bit'in açma maliyetinden kurtarır.
4. Değerlendirmeyi ve örneklemeyi seyreltin. Büyük bir doğrulama bölümünü çok sık gezmek ve sık üretim örneği almak toplam sürenin önemli kısmını yiyebilir.
5. **Azami dizi uzunluğu**'nu veriye göre ayarlayın. Devam eğitiminde paketlemeyi açık tutun.

## Metrik grafiklerini okumak

### Grafikler nerede ve nasıl gruplanır

Koşu sayfasındaki metrik panelleri:

- **Birincil metrik** paneli en başta, **Birincil** rozetiyle durur. LLM şablonlarında: SFT'de `eval/loss`; devam eğitiminde `eval/perplexity` (yalnızca eğitim sonunda hesaplandığı için o zamana kadar `eval/loss`); tercih optimizasyonunda `eval/rewards/accuracies`. Üçü de doğrulama bölümü ister.
- **Loss** paneli `train/loss` ve `eval/loss`'u aynı grafikte gösterir; birincil metrik kayıpsa bu seriler onun grafiğine eklenir.
- **Değerlendirme**, **Eğitim** ve **Sistem** grupları ayrı katlanır panellerdir. **Sistem** varsayılan olarak kapalıdır ("Süre, hız, sayaç ve iyileştirici durumu — kalite ölçüsü değil."): `train/learning_rate`, `train/grad_norm`, `train/epoch`, çalışma süreleri ve saniye başına sayaçlar buradadır.
- Tek noktalı bir seri çizgi yerine değer olarak gösterilir ("tek ölçüm · adım N").
- Aynı sekmedeki **VRAM kullanımı (zaman serisi)** paneli gerçek bellek kullanımını gösterir; ön-uçuştaki tahminle karşılaştırmak ve bir sonraki koşuda batch'i büyütüp büyütemeyeceğinize karar vermek için kullanın.

Adlandırma kuralı: Trainer'ın `eval_` önekli anahtarları `eval/`, diğerleri `train/` önekiyle kaydedilir. Yatay eksen optimizer adımıdır.

### Eğitim ve doğrulama kaybı eğrileri

| Görüntü | Muhtemel anlam | Ne yapmalı |
|---|---|---|
| İkisi birlikte düşüp düzleşiyor, fark küçük | Sağlıklı | Düzleştiği yerin ötesine epoch eklemeyin |
| Eğitim düşüyor, doğrulama dipten sonra yükseliyor | Aşırı öğrenme | [Doğrulama kaybı yükseliyor](#dogrulama-kaybi-yukseliyor-asiri-ogrenme) tarifine bakın |
| İkisi de yüksek ve yavaş düşüyor | Yetersiz öğrenme | Daha çok adım ya da daha yüksek öğrenme oranı |
| Eğitim kaybı testere dişi gibi | Küçük batch'in doğal gürültüsü | Eğilime bakın; gerekirse biriktirmeyi artırın |
| Ani sıçramalar | Aykırı batch ya da yüksek öğrenme oranı | Gradyan normuna bakın; kırpmayı sıkılaştırın |
| Epoch sınırlarında basamaklı düşüş | Genel bilgi: model aynı örnekleri yeniden görüyor, ezber başlıyor olabilir | Doğrulama kaybını izleyin |

Okurken dikkat:

- `train/loss`, son kayıt aralığındaki adımların ortalamasıdır; `eval/loss` ise doğrulama bölümünün tamamı üzerindendir. Doğrulama kaybının eğitimden biraz yüksek olması normaldir.
- SFT'de **Yalnızca yanıttan öğren** açıkken iki kayıp da yalnızca yanıt token'ları üzerinden hesaplanır. Bu ayar, sohbet şablonu ya da paketleme değiştiğinde mutlak kayıp değerleri koşular arasında karşılaştırılamaz; eğilime bakın.
- Devam eğitiminde `eval/perplexity`, eğitim sonundaki `eval_loss`'un üstelidir; aynı tokenizer'ı kullanan koşular arasında karşılaştırılabilir.

### Öğrenme oranı eğrisi

`train/learning_rate` serisi zamanlayıcının gerçekte ne yaptığını gösterir. Beklenen şekil: kısa bir doğrusal yükseliş (ısınma), ardından `cosine`'de yumuşak bir iniş, `linear`'da düz bir iniş; ikisi de sonda sıfıra yaklaşır. `constant_with_warmup`'ta yükselişten sonra düz çizgi görürsünüz.

Ne aramalı: Isınma beklediğinizden uzun mu? Tepe değer formdaki **Öğrenme oranı** mı? **Azami adım sayısı** ile koşuyu kısalttıysanız iniş de o sayıya göre sıkışmış olmalıdır.

### Gradyan normu

`train/grad_norm`, her kayıt adımındaki toplam gradyan normudur. Genel bilgi: Hugging Face Trainer kırpmadan önceki normu raporlar.

- İlk adımlarda yüksek, sonra daha düşük bir banda oturması olağandır.
- Kayıp sıçramalarıyla eş zamanlı tepeler, aykırı batch'lere ya da yüksek öğrenme oranına işaret eder; **Gradyan kırpma eşiği**'ni 0.5'e indirmek ya da öğrenme oranını düşürmek yardımcı olur.
- Sürekli tırmanan bir norm kararsızlığın erken işaretidir.
- Norm sürekli **Gradyan kırpma eşiği**'nin üstündeyse kırpma her adımda devrededir; etkin adım boyu formdaki öğrenme oranının ima ettiğinden küçüktür.

### İşlem hızı (token/sn)

Koşu sayfasındaki **İşlem hızı**, LLM şablonlarında token/sn olarak gösterilir ve şöyle hesaplanır:

```
token/sn = etkin batch × max_seq_length × ortalama adım/sn
```

Ortalama adım/sn, bu sürecin başından beri ölçülen ortalamadır (son pencerenin hızı ayrıca tutulur); tahmini kalan süre de bu ortalamadan hesaplanır.

> **Dikkat:** Bu sayı *nominaldir*: her dizinin `max_seq_length`'e kadar dolu olduğunu varsayar. SFT'de paketleme kapalıyken örnekler genelde daha kısadır ve gerçek token hızı daha düşüktür. Devam eğitiminde paketleme açıkken bloklar tam dolu olduğu için gerçeğe yakındır. **Kaynak tüketimi** panelindeki **Toplam token** da bu ortalamadan türetilmiş bir tahmindir. İki koşunun hızını yalnızca aynı `max_seq_length` ile karşılaştırın.

### Tercih eğitimine özgü metrikler

TRL'nin tercih eğiticileri kayba ek olarak ödül metrikleri raporlar; platform bunları da `train/` ve `eval/` önekleriyle kaydeder. Genel bilgi (TRL sürümüne göre adlar değişebilir):

- `rewards/accuracies`: Tercih edilen yanıtın reddedilenden daha yüksek örtük ödül aldığı çiftlerin oranı. Tercih şablonunun birincil metriğidir; 0.5 rastgele tahmin düzeyidir.
- `rewards/margins`: Tercih edilen ve reddedilen yanıtın ödülleri arasındaki ortalama fark; büyümesi modelin ikisini giderek daha net ayırdığını gösterir.
- ORPO'da `nll_loss`: Tercih edilen yanıt üzerindeki SFT kaybı. Bu değer yükselirken doğruluk artıyorsa model tercihleri öğrenirken akıcılığını kaybediyor olabilir; **Beta (tercih ağırlığı)** değerini düşürmeyi düşünün ve üretim örneklerine bakın.

## Kontrol listesi

Kuyruğa almadan önce:

1. Veri setinin bir doğrulama bölümü var ve **Değerlendirme aralığı** koşunun uzunluğuna göre makul (kısa koşuda 10–20).
2. **Checkpoint aralığı**, **Değerlendirme aralığı**'nın katı.
3. Tokenizasyon önizlemesinde kayba doğru token'lar giriyor; kesilen örnek oranı düşük; **Azami dizi uzunluğu** p95'in biraz üstünde.
4. **Öğrenme oranı** şablona uygun (LoRA SFT'de 1e-4 mertebesi, tercih optimizasyonunda 1e-6–1e-5 mertebesi).
5. **LoRA alpha / LoRA rank** oranı bilinçli seçildi; rank veri miktarıyla orantılı.
6. Etkin batch'i değiştirdiyseniz öğrenme oranını da gözden geçirdiniz.
7. **Tahmini VRAM** **Güvenli** bölgede; değilse öneriler etkin batch'i koruyarak uygulandı.
8. **Eğitim arka ucu** satırı beklediğiniz motoru gösteriyor.
9. Üretim örnekleri için kendi istemlerinizi verdiniz ya da örneklemeyi bilinçli olarak varsayılan istemlerle bıraktınız.
10. Sonucu tek bir koşuya bağlamıyorsunuz: önemli kararlar için birkaç seed ya da bir tarama ([Hiperparametre taramaları](/app/docs/taramalar)) ve ayrı bir [değerlendirme](/app/docs/degerlendirme).
