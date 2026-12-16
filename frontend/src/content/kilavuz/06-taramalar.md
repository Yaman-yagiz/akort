# Hiperparametre taramaları

Tarama, aynı şablonu farklı ayarlarla birden çok kez koşturup sonuçları tek bir tabloda yan yana koyar. Bu bölümde hiperparametre aramanın mantığını, platformdaki ızgara ve rastgele stratejiyi, sınırları, sonuçların nasıl okunacağını ve en iyi denemeyi seçerken düşülen tuzakları öğreneceksiniz. Sonda hazır tarama tarifleri var.

## Hiperparametre nedir, neden taranır

Modelin **parametreleri** (ağırlıklar) eğitimde veriden öğrenilir. **Hiperparametreler** ise eğitimin kendisini yöneten, sizin seçtiğiniz ayarlardır: öğrenme oranı, epoch sayısı, LoRA rank'ı, sınıf ağırlıklandırma, ağaç sayısı… Bunların "doğru" değeri veriye, modele ve göreve göre değişir; çoğu zaman önceden bilinemez.

Tarama, bu belirsizliği deneyerek gidermektir: birkaç aday değer seçer, her birleşimle bir eğitim koşar, eğitimde kullanılmayan bir bölümde (doğrulama) ölçer ve en iyisini seçersiniz. Genel ML pratiğinde en çok etkiyi öğrenme oranı yapar; ardından kapasite (LoRA rank'ı, ağaç yaprak sayısı) ve düzenlileştirme (weight decay, dropout, etiket yumuşatma) gelir.

> **Not:** Her parametrenin ne yaptığı [Eğitim parametreleri](/app/docs/egitim-parametreleri) ve [Eğitim şablonları](/app/docs/sablonlar) bölümlerinde. Bu bölüm yalnızca nasıl taranacağını anlatır.

## Platformda tarama nasıl çalışır

**Ayrı bir tarama koşturucusu yoktur. Her deneme sıradan bir eğitim işidir.** Tarama, arama uzayındaki her birleşim için normal bir eğitim işi oluşturur. Bu yüzden her deneme ön-uçuş, VRAM kapısı, disk eşiği, kuyruk ve checkpoint saklama kurallarından aynen geçer. Tek başına başlattığınız bir eğitimden farklı davranmaz.

Sonuçları:

- **Denemeler GPU kuyruğunun yuvaları el verdikçe koşar;** taramanın kendi paralellik ayarı yoktur. NVIDIA ve Mac profillerinde GPU işçisinin varsayılan olarak tek yuvası vardır (`GPU_WORKER_MAX_JOBS=1`): denemeler sırayla koşar ve 8 denemelik bir tarama en az 8 eğitimin arka arkaya süresi kadar sürer. DGX Spark profilinde en fazla 6 yuva vardır (`GPU_WORKER_MAX_JOBS=6`) ve **bellek defteri** her denemeyi tahmini belleği bütçeye sığıyorsa kabul eder; sığan denemeler yan yana koşar, gerisi bellek boşalınca başlar. Kuyrukta başka işler varsa onlar da aynı yuvaları ve bütçeyi paylaşır.
- Denemeler **Eğitimler** sayfasında da görünür: adları `<tarama adı> #1`, `#2`… biçimindedir ve `sweep` etiketi taşırlar.
- Başarıyla biten her deneme, **Üretilecek model adı** altında (boşsa tarama adıyla) taslak bir model versiyonu oluşturur. Kazananın versiyonu tarama biter bitmez hazırdır.
- Taramanın sıralamada kullandığı değer, denemenin o metrik için **en son raporladığı** değerdir. Bu, eğitim sonundaki doğrulama ölçümüdür. Erken durdurma en iyi checkpoint'i geri yüklediyse, geri yüklenen modelin ölçümüdür.

Yeni bir tarama sol menüdeki **Taramalar** sayfasından, **Tarama başlat** düğmesiyle açılan formda kurulur ([Taramalar](/app/sweeps), [Yeni tarama](/app/sweeps/new)). Tarama başlatmak `training:run` (Katkıcı ve üstü) ister, taramayı silmek `training:delete` (Bakımcı, Sahip); İzleyici yalnızca sonuçları görür.

## Izgara ve rastgele arama

**Strateji** alanında iki seçenek vardır.

**Izgara (tüm kombinasyonlar)** (`grid`): her alanın her değeri, diğer alanların her değeriyle denenir (tam çapraz çarpım). 3 öğrenme oranı × 2 sınıf ağırlıklandırma = 6 deneme. Deneme sayısını arama uzayı belirler.

**Rastgele (seed ile)** (`random`): platform aynı tam çapraz çarpımı kurar, **Seed** ile karıştırır ve ilk **En fazla deneme** kadarını alır. Aynı birleşim iki kez seçilmez. Aynı seed ve aynı arama uzayı her zaman aynı denemeleri üretir.

> **Teknik ayrıntı:** Platformdaki rastgele strateji, sizin tanımladığınız **ayrık** değer noktaları arasından tekrarsız örnekleme yapar; sürekli bir aralıktan rastgele sayı çekmez. Literatürdeki rastgele aramanın (Bergstra ve Bengio, 2012) avantajı, önemli olan birkaç parametrede daha çok farklı değer denemesidir. Burada o avantajı almak için önemli olduğunu düşündüğünüz alana daha çok değer verin (alan başına en fazla 10) ve toplam deneme sayısını **En fazla deneme** ile sınırlayın.

Hangisi ne zaman (genel pratik):

- Alan sayısı az (1–2) ve her birleşimi görmek istiyorsanız **ızgara**. Sonuç tablosu eksiksiz bir ızgara olduğu için hangi alanın etkili olduğu kolay okunur.
- Çapraz çarpım sınırı aşıyorsa ya da 3 ve daha fazla alanı birlikte gezmek istiyorsanız **rastgele**.

### Platformda neden Bayesian arama yok

Optuna (TPE) gibi Bayesian yöntemler, önceki denemelerden bir vekil model (surrogate) kurup bir sonraki denemeyi ona göre seçer; genelde daha az denemeyle iyi bir sonuca ulaşır. Platform bunu bilinçli olarak eklemedi. Kodun gerekçesi: vekil model bir tahmin yürütür ve onu eklemek, eklenen şeyin ne kadar güvenilir olduğunu ayrıca ölçmeyi gerektirir. Ayrı bir arama döngüsü, platformun kapılarını (ön-uçuş, VRAM, kuyruk) ikinci bir yoldan uygulamak zorunda kalırdı. Bugünkü ızgara ve rastgele arama, neyi nasıl bulduğunu açıklayabilir.

## Arama uzayını tanımlama

Formdaki **Arama uzayı** panelinde her satır bir alandır. **Alan ekle** yeni satır açar; öneri sırası öğrenme oranıyla başlar (`learning_rate`, `lora_r`, `lora_alpha`, `lora_dropout`, `per_device_batch_size`, `num_epochs`…).

Değer verme biçimleri:

| Alan türü | Nasıl girilir | Örnek |
|---|---|---|
| Sayısal, **Liste** | Değerler virgül ya da boşlukla | `2e-5, 5e-5, 1e-4` |
| Sayısal, **Aralık** | **En az**, **En çok**, **Adet** (2–10, varsayılan 3); isteğe bağlı **Logaritmik** | En az 1e-5, En çok 1e-3, Adet 3, Logaritmik |
| Seçenekli ya da açık/kapalı | Seçenekler tek tek işaretlenir | `none` ve `balanced` |

Aralık değerleri şöyle üretilir:

- Doğrusal: `değer_i = en_az + i × (en_çok − en_az) / (adet − 1)`.
- Logaritmik: `değer_i = en_az × (en_çok / en_az)^(i / (adet − 1))`, 6 anlamlı basamağa yuvarlanır. 1e-5 ile 1e-3 arası 3 değer `1e-5, 1e-4, 1e-3` olur; doğrusal bölmede ortadaki değer 5.05e-4 olurdu ve 1e-4 mertebesi hiç denenmezdi. Logaritmik aralıkta **En az** sıfırdan büyük olmalıdır.
- İki sınır da tam sayıysa üretilen değerler tam sayıya yuvarlanır ve tekrarlar atılır.

> **Dikkat:** Bu kural alanın tipine değil, sınırların yazılışına bakar. Ondalıklı bir alanda (ör. `weight_decay`, `color_jitter`) **Aralık** ile iki sınırı da tam sayı verirseniz (0 ile 1, adet 3), değerler yuvarlanır ve 0, 0.5, 1 yerine yalnızca 0 ve 1 denenir. Böyle bir aralık için **Liste** kullanın (`0, 0.5, 1`). **Deneme planı**'ndaki deneme sayısı bunu ele verir.

Sunucuya gidecek JSON, panelin altındaki **Sunucuya gidecek arama uzayı (JSON)** bölümünde görünür. API ile çalışıyorsanız aynı biçimi kullanırsınız:

```json
{
  "learning_rate": {"min": 1e-5, "max": 1e-3, "count": 3, "scale": "log"},
  "class_weighting": ["none", "balanced"]
}
```

**Taranamayan alanlar:**

- Metin alanları (ör. ASR'deki dil kodu) ve liste/nesne alanları (`retention`, `sample_prompts`, `target_modules`, `modules_to_save`) arama uzayı seçicisinde çıkmaz; liste alanları sabit ayarlarda verilir.
- Tokenizasyon önizlemesi isteyen LLM şablonlarında önizlemeyi belirleyen alanlar taranamaz: `dataset_format`, `chat_template_source`, `custom_chat_template`, `system_prompt`, `train_on_completions_only`, `pad_token`, `eos_token`, `padding_side`, `append_eos`, `packing`. Bunları **Sabit ayarlar**'da belirleyin; tek önizleme onayı bütün denemeleri kapsar (sunucu hata kodu: `sweep_preview_bound_field`).

**Sabit ayarlar** paneli bütün denemelerde aynı kalan ayarlardır (epoch, `max_steps`, `metric_for_best_model`…). Taranan alanlar burada gizlenir. Bir alan hem sabit ayarlarda hem arama uzayında varsa arama uzayındaki değer geçerlidir.

Arama uzayı **tıklama anında** doğrulanır ve sorun değerin kendisindeyse tarama hiç oluşturulmaz:

| Durum | Hata kodu |
|---|---|
| Şablonda olmayan alan | `sweep_unknown_field` (kabul edilen alanlar listelenir) |
| Alanın tipine ya da sınırına uymayan değer (ör. `lora_r: 0`) | `sweep_value_invalid` |
| Aynı değer iki kez | `sweep_duplicate_values` |
| Bir alana 10'dan fazla değer | `sweep_space_too_wide` |
| Aralıkta `min ≥ max`, sayı olmayan sınır, `count` 2'den küçük | `sweep_range_invalid` |
| Sabit ayarlarda şablonda olmayan alan | `sweep_base_config_invalid` |

> **Dikkat:** Alanlar arası kurallar tek tek değerde değil, **birleşimde** bozulur. Örneğin LoRA'da `lora_alpha`, `lora_r`'den küçük olamaz: `lora_r = 32` ile `lora_alpha = 16` birleşimi reddedilir. Bu tür birleşimler taramayı durdurmaz; **Reddedilen kombinasyonlar** panelinde nedeniyle görünür, geçerli denemeler koşar.

## Sınırlar: deneme sayısı, eşzamanlılık, bütçe

| Sınır | Değer | Ne olur |
|---|---|---|
| Tarama başına en fazla deneme | 50 | Formda ızgara için sınır 50'dir; çapraz çarpım bunu aşarsa tarama **reddedilir**, kırpılmaz (`sweep_grid_too_large`). 24 birleşim tarif edip 6'sını koşmak, istenen taramayı yapmamak olurdu. API'de `max_trials` (varsayılan 8) ızgarada da sınır olarak uygulanır |
| **En fazla deneme** (rastgele) | varsayılan 8, 1–50 | Çapraz çarpımdan bu kadar birleşim seçilir |
| Alan başına değer | en fazla 10 | Üç alan × 5 değer = 125 birleşim; çarpım hızla büyür |
| Aralıkta **Adet** | 2–10 | — |
| Eşzamanlı deneme | NVIDIA ve Mac profillerinde varsayılan 1; Spark'ta en fazla 6 | Taramanın ayrı bir sınırı yoktur; GPU kuyruğunun yuva sayısı (`GPU_WORKER_MAX_JOBS`) ve Spark'ta bellek defterinin bütçesi belirler |
| Disk eşiği | %85 (varsayılan yapılandırma) | Aşılmışsa tarama oluşturulmaz (`disk_threshold_exceeded`) |
| Proje kotası (tanımlıysa) | Aylık GPU-saat ve depolama | Aşılmışsa tarama oluşturulmaz |

Süre için ayrı bir bütçe alanı yoktur; bütçeyi deneme sayısıyla ve sabit ayarlardaki `num_epochs` / `max_steps` ile kontrol edersiniz. Deneme planı, bu donanımda daha önce ölçülmüş koşulara göre tahmini süre gösterir. Ölçüm yoksa tahmin uydurulmaz; "Süre tahmini yok" yazar.

> **İpucu:** Her deneme, checkpoint saklama politikasına göre checkpoint tutar (varsayılan: en iyi 1 + son 2) ve başarılıysa bir model versiyonu oluşturur. Büyük bir LLM taramasından önce disk durumunu kontrol edin.

### Deneme planı

Form her değiştiğinde sunucu taramayı **oluşturmadan** planlar ve **Deneme planı** panelinde her birleşim için şunu gösterir:

- **Kuyruğa alınır** ya da **Reddedilir** (nedeniyle birlikte),
- tahmini VRAM ve kapasite,
- ölçülmüş geçmiş varsa tahmini süre.

Bütün denemeleri durduran ortak bir neden varsa (ör. veri seti seçilmedi) panelin üstünde bir kez yazılır. Hiçbir deneme kuyruğa giremiyorsa **Tarama başlat** kilitlidir ve nedeni düğmenin altında yazar. Plan ile başlatma arasında durum değişir de (ör. başka bir iş belleği doldurdu) sunucu başlatırken hiçbir denemeyi kuyruğa alamazsa tarama oluşturulmaz; düğmenin üstünde ortak neden ve **Kendi nedeniyle reddedilen birleşimler** listesi (her birleşimin değerleri ve nedeni) yazar. Kuyruğa alınamayan birleşimler tarama oluşturulduktan sonra da sessizce atılmaz; **Reddedilen kombinasyonlar** panelinde kalır.

LLM şablonlarında **Tokenizasyon ve label mask önizlemesi** panelinde **Önizlemeyi oluştur**, ardından **Önizlemeyi onayla** gerekir.

## Hedef metrik ve yönü

**Metrik** alanı yalnızca şablonun gerçekten raporladığı metrikleri listeler. Boş bırakılırsa şablonun doğal metriği seçilir:

| Şablon | Varsayılan sıralama metriği | Diğer seçenekler |
|---|---|---|
| `text-classification` | `eval/f1_macro` | f1_micro, accuracy, pr_auc, loss |
| `token-classification` | `eval/f1_micro` | f1_macro, precision, recall, accuracy, loss |
| `vision-classification`, `audio-classification` | `eval/f1_macro` | accuracy, loss |
| `tabular-classification` | `eval/pr_auc` | f1_macro, roc_auc, accuracy, f1_micro, logloss |
| `asr-whisper-lora` | `eval/wer_normalized` | cer_normalized, wer_raw, cer_raw, loss |
| `cross-encoder-rerank` | `eval/ndcg_at_10` | mrr_at_10, ndcg_at_5, mrr_at_5, pair_accuracy, pair_f1, loss |
| `embedding-finetune` | `eval/mrr` | recall@10, recall@5, recall@1, loss |
| `llm-sft-lora` | `eval/loss` | perplexity |
| `llm-continued-pretrain` | `eval/perplexity` | loss |
| `llm-orpo-lora` | `eval/rewards/accuracies` | rewards/margins, loss, nll_loss |

- **Yönü siz seçmezsiniz.** Platform metrik adından belirler ve formda yazar ("Bu metrikte düşük değer daha iyidir."). `loss`, `logloss`, `perplexity`, `wer`, `cer` gibi metriklerde düşük, F1, accuracy, AUC, nDCG, MRR, recall'da yüksek değer iyidir.
- `f1_macro`, `eval_f1_macro` ve `eval/f1_macro` aynı metriktir. Şablonun raporlamadığı bir ad reddedilir (`sweep_metric_unknown`).
- Metriği tarama bittikten sonra da değiştirebilirsiniz: detaydaki **Sıralama metriği** denemeleri yeniden koşturmaz, yalnızca yeniden sıralar.
- Tamamlanan denemelerin hiçbiri seçilen metriği üretmediyse tablonun üstünde uyarı çıkar ve denemelerin gerçekten ürettiği metrikler listelenir.

> **Dikkat:** `llm-sft-lora` listesinde `eval/perplexity` görünür, ama SFT eğitim betiği eğitim sırasında bu metriği yazmaz; seçerseniz denemeler sıralanmaz ve "hiçbiri üretmedi" uyarısı çıkar. SFT'de `eval/loss` kullanın (perplexity, kaybın üstelidir; sıralama aynı olur).

> **İpucu:** Şablonda **En iyi model metriği** (`metric_for_best_model`) alanı varsa (metin, NER, görsel, ses ve tablo sınıflandırma), onu **Sabit ayarlar**'da tarama metriğiyle aynı yapın. Aksi halde denemeler bir metriğe göre sıralanır, ama her denemenin model versiyonu başka bir metriğe göre seçilmiş checkpoint'ten oluşur. Bu alanı olmayan şablonlarda checkpoint metriği sabittir (ör. cross-encoder'da `ndcg_at_10`, ASR'de normalize WER).

## Sonuçları okumak

[Taramalar](/app/sweeps) sayfasında üstte tarama listesi (**Ad**, **Şablon**, **Strateji**, **Deneme** = kuyruğa alınan / istenen, **Durum**) durur. Durum **Sürüyor**, **Tamamlandı** (en az bir deneme bitti) ya da **Sonuç yok** (hiçbiri bitmedi) olur. Bir taramaya tıklayınca altta ayrıntısı açılır.

**Özet sayılar:**

| Alan | Anlamı |
|---|---|
| **En iyi değer** | Birinci denemenin metrik değeri |
| **Kazananın farkı** | Birinci ile ikinci arasındaki fark |
| **Yayılım** | En iyi ile en kötü deneme arasındaki fark |
| **Puanlanan deneme** | Metrik üretebilen deneme / toplam |

**Liderlik tablosu** denemeleri metriğe göre sıralar. Tabloda yalnızca **taramanın değiştirdiği alanlar** görünür; bir satıra tıklamak o denemenin eğitim detayını açar. Metriği olmayan deneme listeden atılmaz: sona konur, sıra almaz ve "sonuç yok" yazar. "Kötü sonuç" ile "sonuç yok" aynı şey değildir.

**Kazananın farkı dar** uyarısı, birinci ile ikinci arasındaki fark yayılımın %10'undan küçükse çıkar. Ek olarak kaç denemenin kazanana bu farktan daha yakın olduğu yazılır. Bu durumda sıralama bir sonraki seed'de değişebilir; kalıcı bir karar vermeden önce tekrarlayın (aşağıdaki seed tarifine bakın).

**Bütçe ve tekrarlanabilirlik** paneli toplam süreyi, deneme başına ortalamayı, en uzun denemeyi, stratejiyi, seed'i ve kuyruğa alınan / istenen deneme sayısını gösterir. Düşen denemeler hata kodlarına göre sayılır.

> **Dikkat:** Yarısı OOM ile düşmüş bir taramanın kazananı aramanın değil, **ayakta kalanların** kazananıdır. Düşen denemelerin hangi bölgede (ör. büyük batch, büyük rank) toplandığına bakın. Ayrıca OOM ile düşen bir deneme, platformun OOM sonrası kuralıyla küçültülmüş bir konfigürasyonla bir kez yeniden kuyruğa alınabilir. Yeniden deneme taramanın parçasıdır: liderlik tablosunda **küçültülmüş yeniden deneme** etiketiyle görünür ve sonucu sıralamaya girer. Yapılandırması taramanın ürettiği değil, küçültülmüş ayardır (ör. batch yarıya inmiş, birikim iki katı). Düşen ilk deneme de tabloda kalır. Yeniden deneme bitene kadar tarama **çalışıyor** görünür; bitmiş sayılmış bir tarama yeniden açılır. Eğitimler sayfasında `(auto-downscaled)` ekiyle görünür.

**Hiperparametre etkisi** grafiği bir paralel koordinat çizimidir: her çizgi bir deneme, her dikey eksen taranan bir alan, son eksen metriktir. On kattan geniş pozitif aralıklar (öğrenme oranı gibi) log eksende çizilir. Renk metriğin büyüklüğünü taşır; metriği olmayan deneme kesikli çizilir. İyi denemelerin hangi eksende aynı bölgeden geçtiğine bakın: o alan etkilidir.

**Taramayı durdur** bekleyen denemeleri hemen iptal eder; koşan deneme mevcut adımı bitirip checkpoint yazar ve durur. Tamamlanmış denemeler korunur. Durmuş bir taramada **Taramayı sil** çıkar ve tarama adının elle yazılmasını ister: hiç koşmamış denemeler silinir, koşmuş denemeler checkpoint, metrik ve model versiyonlarıyla Eğitimler sayfasında sıradan eğitim olarak kalır.

## Karşılaştır sayfası

Liderlik tablosu tek bir sayıya bakar. Denemeleri ayrıntılı karşılaştırmak için **Karşılaştır** sayfasını kullanın ([Eğitimleri karşılaştır](/app/runs/compare)):

1. [Eğitimler](/app/runs) sayfasında arama kutusuna tarama adını yazın; denemeler `<tarama adı> #n` adıyla listelenir.
2. 2 ile 5 arası deneme seçin ve karşılaştırma düğmesine basın (ör. **3 eğitimi karşılaştır**). Bir denemenin detayındaki **Karşılaştır** düğmesi de o denemeyi seçili olarak açar.

Sayfada:

- **Parametre farkları**: **Yalnızca farklar** varsayılan olarak açıktır; aynı kalan parametreler gizlenir.
- **Grafikler**: kalite metriklerinin eğrileri üst üste. Süre, hız, FLOP gibi **Sistem metrikleri** ayrı tutulur.
- **Metrik eğrileri** tablosu: eğitim sırasında ölçülen son değerler. Bu değerler güven aralığı taşımaz ve hakkında hüküm verilmez.
- **Üretim örnekleri**: LLM denemelerinde aynı istemlere verilen yanıtlar adım adım yan yana.
- **Fark gerçek mi?**: koşular aynı değerlendirme seti sürümünde değerlendirildiyse, her metrik için referans koşuya göre %95 güven aralıklarıyla hüküm verir (**daha iyi**, **daha kötü**, **ayırt edilemiyor**, **karşılaştırılamaz**, **aralık yok**). **Referans yap** referansı değiştirir. Ayrıntı: [Değerlendirme](/app/docs/degerlendirme).

Eğrilerde şunlara bakın: kazananın doğrulama kaybı sonda yükseliyor mu (aşırı öğrenme), yoksa hâlâ düşüyor mu (daha uzun eğitim faydalı olabilir)? İki deneme aynı yere varıyorsa, daha ucuz olanı (küçük rank, kısa dizi) tercih edin.

## En iyi denemeyi seçmek

1. **Liderlik tablosuna bakın**, ama tek başına karar vermeyin. **Kazananın farkı dar** uyarısı varsa ilk birkaç deneme pratikte ayırt edilemiyor demektir.
2. **Düşen denemeleri sayın.** Arama uzayının hangi bölümü hiç ölçülmedi?
3. **Eğrileri Karşılaştır sayfasında inceleyin.** Kazanan sonda kararsız mı, yoksa düzgün mü yakınsıyor?
4. **Fark darsa seed ile tekrarlayın.** İlk 2–3 konfigürasyonu farklı seed'lerle yeniden koşun ve ortalamaya bakın.
5. **Kazananı bir kez test bölümünde değerlendirin.** Kazananın taslak model versiyonu hazırdır; [Değerlendirmeler](/app/evaluations) sayfasında değerlendirip onay sürecine alın ([Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller)).

## Tarama ile aşırı uyum: test setine göre seçme hatası

Genel ML bilgisi: çok sayıda konfigürasyon arasından **aynı veri bölümüne bakarak** en iyisini seçtiğinizde, kazananın o bölümdeki skoru iyimserdir. 50 deneme yaptığınızda bazıları yalnızca şans eseri iyi görünür ve en iyisini seçmek bu şansı da seçmek demektir. Bölüm küçükse ve denemeler birbirine yakınsa etki büyür.

Platformdaki ayrım şöyledir:

- Tarama denemeleri **doğrulama bölümünde** sıralanır. Eğitim betikleri test bölümüne dokunmaz.
- [Değerlendirmeler](/app/evaluations) varsayılan olarak **test bölümünü** kullanır.

Bu ayrımı bozan tipik hata: taramanın **bütün** denemelerini test bölümünde değerlendirip **Fark gerçek mi?** panelinde en iyisini seçmek. O anda test bölümü, seçim için kullanılan ikinci bir doğrulama bölümüne dönüşür ve raporladığınız test skoru artık tarafsız değildir.

Doğru akış:

1. Seçimi doğrulama metriğiyle yapın (tarama bunu zaten yapar).
2. Yalnızca kazananı (ya da önceden belirlediğiniz son 2–3 adayı) test bölümünde değerlendirin.
3. Test sonucuna bakıp yeniden ayar yapıp yeniden test ediyorsanız, test bölümünü artık "kullanılmış" sayın. Tarafsız bir sayı için hiç bakılmamış yeni bir test verisi gerekir.

> **Dikkat:** Doğrulama bölümü küçükse (ör. birkaç düzine örnek), denemeler arasındaki farkların çoğu gürültüdür. Taramadan önce bölünme oranlarını ve tabakalamayı gözden geçirin ([Veri setleri ve etiketleme](/app/docs/veri)). Veri setinde doğrulama bölümü hiç yoksa denemeler doğrulama metriği üretmez ve hiçbiri sıralanmaz.

## Pratik tarama tarifleri

Aşağıdaki değerler başlangıç önerisidir (genel pratik); verinize göre uyarlayın. Şablonda **En iyi model metriği** varsa her tarifte onu tarama metriğiyle aynı tutun.

### 1. Önce öğrenme oranı

Neredeyse her şablonda ilk taranacak alan budur.

- **Arama uzayı:** `learning_rate`, **Aralık**, **Logaritmik**. LLM LoRA (SFT) için en az 5e-5, en çok 5e-4, adet 4. Encoder şablonları (metin, NER, embedding, cross-encoder) için liste `1e-5, 2e-5, 5e-5`.
- **Sabit ayarlar:** kısa ama anlamlı bir eğitim; ör. `num_epochs: 1` ya da bir `max_steps` değeri.
- **Strateji:** **Izgara**.

> **Not:** Kısa denemeler genelde yüksek öğrenme oranını kayırır: hızlı düşen kayıp, uzun eğitimde kararsızlaşabilir. Kazananı tam eğitim süresiyle bir kez daha koşun.

### 2. Sonra LoRA kapasitesi

Öğrenme oranını kazanan değere sabitleyin.

- **Seçenek A (basit):** `lora_r` listesi `8, 16, 32`, **Sabit ayarlar**'da `lora_alpha: 64`. Bütün r değerleri alpha'dan küçük ya da eşit olduğu için hiçbir birleşim reddedilmez. Genel LoRA bilgisi: güncellemenin ölçeği `alpha / r` ile orantılıdır; alpha sabitken r büyüdükçe ölçek küçülür, yani bu taramada kapasite ile ölçek birlikte değişir.
- **Seçenek B (ızgara):** `lora_r` = `8, 16, 32` ve `lora_alpha` = `16, 32, 64` → 9 birleşim. `lora_r = 32, lora_alpha = 16` reddedilir ve **Reddedilen kombinasyonlar**'da görünür; 8 deneme koşar.

### 3. Sınıflandırmada dengesizlik

`text-classification`, `vision-classification`, `audio-classification` için:

- **Arama uzayı:** `learning_rate` listesi (ör. `1e-5, 2e-5, 5e-5`) × `class_weighting` = `none`, `balanced` → 6 deneme.
- **Metrik:** dengesiz ikili metin probleminde `eval/pr_auc`, çok sınıflıda `eval/f1_macro`.
- İsteğe bağlı üçüncü alan (metin ve görselde; ses sınıflandırmada bu alan yoktur): `label_smoothing` = `0, 0.1`.

### 4. Tablo verisi

`tabular-classification` GPU kullanmaz (denemeler yine de GPU kuyruğundan, yuvaları paylaşarak geçer). Gradient boosting denemeleri genelde sinir ağı eğitimlerinden kısa sürdüğü için daha geniş bir ızgara çoğu zaman makuldür (genel pratik).

- **Arama uzayı:** `num_leaves` = `15, 31, 63` × `min_child_samples` = `10, 20, 50` → 9 deneme.
- **Sabit ayarlar:** `learning_rate: 0.05`, `n_estimators: 2000`, `early_stopping_rounds: 50`. Erken durdurma ağaç sayısını kendisi bulur; `n_estimators` yalnızca üst sınırdır.
- **Metrik:** `eval/pr_auc`.

### 5. Kazananı seed ile doğrulamak

Kazananın farkı darsa:

- **Sabit ayarlar:** kazananın bütün değerleri.
- **Arama uzayı:** yalnızca `seed`, liste `1, 2, 3`.
- **Strateji:** **Izgara**.

Üç denemenin yayılımı, seed'den kaynaklanan gürültünün kabaca büyüklüğünü verir. İlk taramadaki fark bu yayılımdan küçükse, iki konfigürasyon arasında gerçek bir fark olduğunu söyleyemezsiniz.

> **Not:** Buradaki `seed` eğitimin rastgelelik tohumudur. Formdaki **Seed** alanı (rastgele stratejide görünür) ise yalnızca hangi birleşimlerin seçileceğini belirler; ikisi farklı şeylerdir.

### 6. Geniş uzay için rastgele strateji

Örnek: `learning_rate` 6 değer × `weight_decay` 3 değer × `warmup_ratio` 3 değer = 54 birleşim. Bu, ızgarada 50 sınırını aştığı için reddedilir. **Rastgele (seed ile)** seçip **En fazla deneme**'yi 12 yapın; seed'i not edin. Sonuçta iyi denemelerin toplandığı bölgeyi daraltıp ikinci, küçük bir ızgara koşun.

## Sık hatalar

- **Dar farkla kazanan ilan etmek.** Uyarıyı görmezden gelmeyin; seed tarifiyle doğrulayın.
- **Metrik uyuşmazlığı.** Tarama F1'e göre sıralarken **En iyi model metriği** kayıpsa, kazananın model versiyonu sıralamadaki değeri taşıyan checkpoint olmayabilir.
- **Doğrulama bölümü olmayan veri seti.** Bütün denemeler "sonuç yok" olur.
- **Erken durdurmayı açıp `eval_every_n_steps`'i 0 bırakmak.** Her deneme tıklama anında reddedilir.
- **Çok büyük ızgara.** 50'yi aşan çarpım reddedilir; ya alan sayısını azaltın ya rastgele stratejiye geçin.
- **LLM'de sohbet şablonunu ya da `packing`'i taramaya çalışmak.** Önizlemeyi belirleyen alanlar taranamaz; ayrı taramalar kurun.

## Kontrol listesi

- Veri setinde yeterli büyüklükte bir doğrulama bölümü var.
- Şablonda varsa, tarama metriği ile **En iyi model metriği** aynı.
- Önce öğrenme oranı tarandı, sonra kapasite.
- **Deneme planı**'nda reddedilen birleşimlerin nedeni okundu.
- Disk ve proje kotası tarama boyutuna yetiyor.
- Kazananın farkı dar değil ya da seed ile doğrulandı.
- Test bölümünde yalnızca kazanan (ya da önceden belirlenmiş birkaç aday) değerlendirildi.
