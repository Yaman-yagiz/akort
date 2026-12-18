# Değerlendirme

Bu bölümde bir modeli eğitimden bağımsız, sabit bir veri üzerinde nasıl ölçeceğinizi öğreneceksiniz: değerlendirme seti kurmak, değerlendirme başlatmak, baseline seçmek, her görev tipinin metriklerini okumak ve güven aralıklarını yorumlamak. Ardından LLM-as-a-judge (yargıç model) ile üretken modelleri puanlamayı, yargıcın kendisinin nasıl denetlendiğini ve sonuçları zaman içinde karşılaştırmayı anlatıyoruz.

## Neden ayrı bir değerlendirme?

Eğitim sırasında gördüğünüz kayıp (loss) eğrisi, modelin **eğitim hedefini** ne kadar iyi optimize ettiğini söyler; işinizi ne kadar iyi yaptığını söylemez. İkisi birçok nedenle ayrışır:

- Kayıp, görev metriği değildir. Bir sınıflandırıcının çapraz entropisi düşerken makro F1'i yerinde sayabilir; bir dil modelinin perplexity'si iyileşirken talimatlara uyması kötüleşebilir.
- Doğrulama verisi artık "temiz" değildir. Erken durdurma ve en iyi checkpoint seçimi doğrulama bölümüne bakarak yapılır. O bölümde ölçülen sayı, seçim yüzünden iyimser çıkar (genel ML bilgisi: *seçim yanlılığı*).
- Üretim kalitesi kayıpta görünmez. Kayıp, referans yanıtın olasılığını ölçer; modelin kendi ürettiği metnin ne kadar doğru olduğunu ölçmez.
- Karşılaştırma için sabit bir ölçüt gerekir. "v3, v2'den iyi mi?" sorusu ancak ikisi aynı veri, aynı bölüm ve aynı metrik ayarıyla ölçüldüyse yanıtlanabilir.

Akort'ta değerlendirme bu yüzden ayrı bir iştir: model, sabitlenmiş bir **değerlendirme setinin** test bölümünde tahmin üretir; puanlar tek bir yerde hesaplanır ve her sonuç bir baseline'a karşı, güven aralığıyla raporlanır.

> **Teknik ayrıntı:** Değerlendirme konteyneri (`training/evaluation/evaluate.py`) yalnızca tahmin üretir ve her örnek için bir satır içeren `predictions.jsonl` dosyasını nesne deposuna (`evaluations/<koşu>/`) yazar. Puanlamayı backend yapar (`services/evaluation.py`, metrikler `services/metrics_compute.py`). Böylece metrik mantığı her görev tipi için tek yerde durur, test edilebilir ve konteyner sürümü değişince sessizce değişmez.

## Akış bir bakışta

1. [Değerlendirmeler](/app/evaluations) sayfasında **Set oluştur** ile bir değerlendirme seti tanımlayın (veri seti versiyonu + görev tipi).
2. İsterseniz seti **Gold set** yapın; terfi kapısı bu seti kullanır.
3. **Değerlendirme başlat** ile bir model versiyonunu (ya da hazır bir çıkarım oturumunu) bu sette koşun ve bir baseline seçin.
4. Rapor sayfasında metrikleri, güven aralıklarını ve hata analizini okuyun.
5. **Trend** ve **Örnek farkı** sekmeleriyle önceki ölçümlerle karşılaştırın.
6. Karar için model versiyonu sayfasındaki terfi kapısına geçin ([Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller)).

## Değerlendirme seti

Değerlendirme seti (*suite*), bir ölçümün **tanımıdır**: hangi veri seti versiyonu, hangi görev tipi, hangi bölüm ve hangi metrik ayarları. Modeller değişir, set sabit kalır. Bir setle ölçülen sonuçlar birbiriyle karşılaştırılabilir; farklı setlerle ölçülenler karşılaştırılamaz.

> **Teknik ayrıntı:** Her sonuç bir **set sürümü** taşır. Bu, elle artırılan bir numara değil; görev tipi, modalite, veri seti versiyonu ve `metric_config` alanlarından hesaplanan bir parmak izidir (`services/evidence.py · suite_version`). Set ayarından tek bir şey değişirse parmak izi de değişir ve eski sonuçlarla doğrudan karşılaştırma reddedilir.

### Set oluşturma

[Değerlendirmeler](/app/evaluations) sayfasında **Set oluştur** düğmesi şu alanları açar:

| Alan | Ne yapar |
|---|---|
| **Set adı** | Proje içinde benzersiz olmalı; aynı ad varsa `suite_name_taken` hatası döner |
| **Görev tipi** | `text-classification`, `llm-sft`, `embedding`, `asr` seçenekleri listelenir (aşağıdaki nota bakın) |
| **Veri Setleri** + **Versiyon** | Yalnızca doğrulanmış (`ready`) versiyonlar listelenir |
| **Gold set** | İşaretlenirse set, projenin gold seti olur |

Arayüz, setin metrik ayarlarını (`metric_config`) sizin yerinize şöyle doldurur: birincil metrik sınıflandırmada `f1_macro`, diğerlerinde `eval_loss`; ölçülen bölüm `test`; varsayılan baseline `majority`; sabit TPR noktaları `0.9, 0.95, 0.99`; hata analizinde en fazla 50 örnek.

> **Not:** Listede `embedding` görünse de değerlendirme hattı bu tipi kabul etmez; set oluşturma `task_type_not_evaluable` hatasıyla reddedilir. Gömme ve yeniden sıralama kalitesi [RAG — Bilgi erişimi](/app/docs/rag) bölümünde anlatılan Retrieval sayfasında ölçülür.

### Hangi görev tipleri değerlendirilebilir?

Bir tipin değerlendirilebilmesi için iki şart vardır: konteyner o tip için tahmin üretebilmeli ve backend o tahmini puanlayabilmeli.

| Görev tipi | Değerlendirme | Not |
|---|---|---|
| `text-classification` | Var | Sınıflandırma metrikleri, eğriler, kalibrasyon |
| `llm-sft` | Var | Kayıp, perplexity, tam eşleşme ve ROUGE-L (ham ve normalize), isteğe bağlı yargıç |
| `asr` | Var | WER/CER (ham ve normalize), RTF |
| `embedding`, `reranking` | Yok | Retrieval sayfasında ölçülür |
| `llm-preference` | Yok | Tercih verisi tek bir referans yanıt vermez |
| `llm-pretrain` | Yok | Ham metinde istem/yanıt ayrımı yok; eğitimin kendi perplexity'sine bakın |
| `token-classification`, `image-classification`, `tabular-classification`, `audio-classification` | Yok | Koşturucuda bu yollar yok |

### Gelişmiş set ayarları (`metric_config`)

Pencere şu alanları da sorar: **Ölçülen bölüm** (`split`), **Örnek sayısı** (`max_samples`), sınıflandırmada **Pozitif sınıf** (`positive_label`) ve **Alt grup alanı** (`subgroup_field`), `llm-sft`'te **Sistem istemi** (`system_prompt`) ve yargıç. Aşağıdaki diğer alanlar yalnızca API ile, set oluşturulurken verilebilir (`POST /api/v1/evaluation-suites`, gövdede `metric_config`). Set oluşturulduktan sonra ayar değiştirilemez; farklı bir ayar için yeni bir set kurarsınız. Bu kasıtlıdır: koşu başına ayar gönderirseniz (`config` alanı) istek `run_config_not_supported` ile reddedilir, çünkü aynı set sürümünü taşıyan iki sonuç farklı şeyler ölçmüş olurdu.

| Alan | Varsayılan | Geçerli olduğu görev | Ne yapar |
|---|---|---|---|
| `split` | `test` | Hepsi | Ölçülen bölüm. Bölüm yoksa ya da boşsa `split_not_found`; başka bölüme sessizce düşülmez |
| `primary_metric` | Göreve göre | Hepsi | Liste, trend ve terfi kapısının baktığı metrik |
| `baseline` | `majority` | Hepsi | Değerlendirme diyaloğundaki varsayılan baseline |
| `quantization` | Sunulan hassasiyet (bf16); bellek yetmezse 4-bit | `llm-sft` | `auto`, `4bit-nf4`, `8bit` ya da `none`; aşağıya bakın |
| `max_samples` | Yok (tümü) | Hepsi | Bölümün ilk N satırını ölçer |
| `generation_max_new_tokens` | 128 | `llm-sft` | Üretilen yanıtın azami token sayısı |
| `system_prompt` | Yok | `llm-sft` | Mesajlara eklenen sistem istemi |
| `positive_label` / `negative_labels` | Otomatik | Sınıflandırma | ROC/PR için pozitif sınıf seçimi |
| `tpr_operating_points` | `[0.9, 0.95, 0.99]` | Sınıflandırma | Sabit TPR'de FPR hesaplanan noktalar |
| `compute_calibration` | `false` (Sağlık alanında her zaman açık) | Sınıflandırma | Brier, ECE ve güvenilirlik diyagramı |
| `subgroup_field` | Yok | Sınıflandırma | Alt grup performansının hesaplanacağı alan adı |
| `error_analysis_top_n` | 50 | Hepsi | Hata analizinde listelenen örnek sayısı |
| `turkish_normalization` | `true` | `asr` | Normalize WER/CER'de Türkçe kuralları |
| `judge` | Kapalı | `llm-sft` | LLM-as-a-judge yapılandırması (bkz. [LLM-as-a-judge](/app/docs/degerlendirme#llm-as-a-judge)) |
| `seed` | 42 | Hepsi | Konteynerdeki rastgelelik tohumu |
| `per_device_batch_size` | 8 | Hepsi (sınıflandırma ve üretim) | Değerlendirmede aynı anda işlenen örnek sayısı (1–64) |
| `max_seq_length` | 256 | Sınıflandırma | Girdinin kesildiği token sayısı (32–1.048.576; kodlayıcıda modelin konum tablosuyla sınırlanır ve bu loga yazılır) |

Çalışma ayarları (`seed`, `per_device_batch_size`, `max_seq_length`, `max_samples`, `generation_max_new_tokens`, `subgroup_field`) set oluşturulurken `evaluation-only` şablonunun şemasıyla doğrulanır; geçersiz değer `metric_config_invalid` ile reddedilir. Koşuda verilmeyen alanlar varsayılanlarıyla açıkça yazılır, konteynerin `config.json`'ı neyle ölçüldüğünü gösterir.

> **Not:** Düşünme modlu modellerde (Qwen3 gibi melez modeller) sohbet şablonu eğitimde her cevabın başına boş bir `<think></think>` bloğu yazar; ince ayarlı model üretirken de yazar. Değerlendirme bu bloğu cevaptan ayırır: metrikler ve yargıç yalnızca cevabı görür, ham metin tahmin satırında `y_pred_raw` olarak kalır. Blok kapanmadan üretim bütçesi biterse (model düşünürken kesildi) cevap boş sayılır.

### Gold set

Gold set, projenin **resmî ölçütüdür**: model versiyonu sayfasındaki terfi kapısı, adayı ve mevcut terfi etmiş versiyonu bu sette karşılaştırır.

- Proje başına **bir tane** gold set olabilir. Set kartındaki **Gold yap** düğmesine bastığınızda, projede başka bir gold set varsa onun işareti kendiliğinden kalkar. **Gold işaretini kaldır** işareti geri alır.
- Projede gold set yoksa terfi kapısı uygulanmaz ve bunu açıkça söyler.
- Gold seti, ölçmek istediğiniz gerçek dağılımı temsil eden, eğitimde hiç görülmemiş ve yeterince büyük bir test bölümüne dayandırın (bkz. [Sık tuzaklar](/app/docs/degerlendirme#sik-tuzaklar)).

Kapının ayrıntıları için [Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller) bölümüne bakın.

### Seti silme

Bir seti projede `evaluation:delete` yetkisi olan silebilir (**Bakımcı**, **Sahip** ya da yönetici); düğme yalnızca bu yetkiyle görünür. Set kartındaki çöp kutusu simgesine (**Seti sil**) basınca onay penceresi açılır; **Onaylamak için yazın:** yanında görünen set adını aynen yazıp **Onayla**'ya basarsınız.

- Setin **tüm değerlendirmeleri, metrikleri ve tahmin/yargıç dosyaları** (`evaluations/<koşu>/`) kalıcı olarak silinir.
- Setin bağlı olduğu **veri seti ve versiyonu silinmez**. Veri setini ayrıca Veri Setleri sayfasından silebilirsiniz.
- **Gold set silinmez** (`suite_is_gold`): düğme gold sette pasiftir. Önce gold işaretini kaldırın ya da başka bir seti gold yapın.
- **Kuyrukta ya da çalışan değerlendirmesi olan set silinmez** (`suite_runs_active`): bitmesini bekleyin ya da koşuyu iptal edin (aşağıda **İptal**).
- Silme denetim kaydına `evaluation_suite.delete` olarak yazılır. API'de isteğe bağlı bir `reason` (gerekçe) alanı vardır.

> **Dikkat:** Silinen setin sonuçları geri gelmez. Bir model versiyonunun kanıt dosyasında ya da trend grafiğinde bu setin sonuçlarına dayanıyorsanız, silmeden önce bunu göz önüne alın.

## Değerlendirme başlatma

**Değerlendirme başlat** diyaloğu Değerlendirmeler sayfasından açılır. Aynı diyalog model versiyonu sayfasından, bir eğitimin detayından (belirli bir checkpoint için) ve bir çıkarım oturumunun sayfasından da sabit hedefle açılır.

### Hedef: model versiyonu, checkpoint ya da çıkarım oturumu

| Hedef | Ne ölçülür | Not |
|---|---|---|
| **Model versiyonu** | Versiyonun kaynak checkpoint'i | Terfi kapısında sayılan tek hedef budur |
| Checkpoint | Bir eğitimin belirli checkpoint'i | Bir versiyona bağlı değildir ve terfi kapısında sayılmaz |
| **Çıkarım oturumu** | Oturumun OpenAI uyumlu ucundan üretilen yanıtlar | Yalnızca `llm-sft` setleri listelenir |

Projede hazır bir çıkarım oturumu varsa diyalogda **Değerlendirilecek** alanında **Model versiyonu** / **Çıkarım oturumu** seçimi görünür. Oturum hedefiyle, örneğin aynı modelin NVFP4 ve BF16 sunumlarını aynı sette karşılaştırabilirsiniz. Oturum ucu logit vermediği için bu yolda **kayıp (loss) ve perplexity ölçülmez**; tam eşleşme, ROUGE-L ve (açıksa) yargıç puanı ölçülür. Oturumlar için [Çıkarım oturumları](/app/docs/cikarim) bölümüne bakın.

Diyalog, modelin görev tipine uyan gold seti (yoksa uyan ilk seti) **önerilen** olarak önceden seçer. Set ile modelin görev tipi uyuşmuyorsa bir uyarı çıkar: sonuç anlamlı olmayabilir.

### Tıklama anındaki kontroller

Bir değerlendirmenin kuyruğa girip dakikalar sonra anlamsız bir hatayla düşmesi yerine, platform şu durumları istek anında reddeder:

| Kod | Ne zaman |
|---|---|
| `evaluation_requires_real_runner` | Platform mock (DEMO) sağlayıcıyla çalışıyor; değerlendirme sonucu uydurulmaz |
| `version_without_checkpoint` | Versiyona bağlı bir checkpoint yok |
| `checkpoint_deleted` | Checkpoint kaydı var ama silinmiş (ör. disk temizliği) |
| `split_not_found` | Setin ölçtüğü bölüm veri setinde yok ya da boş |
| `bitsandbytes_unavailable` | Sette açıkça 4-bit/8-bit seçilmiş ama makinede bitsandbytes yok |
| `session_target_task` | Oturum hedefi `llm-sft` dışı bir setle seçildi |
| `target_project_mismatch` | Model versiyonu, checkpoint ya da oturum setle aynı projede değil |
| `run_config_not_supported` | İstekte koşu başına ayar gönderildi |

> **Not:** Ağ çıkışı kapalıysa ve modelin taban ağırlıkları önbellekte yoksa iş yine kuyruğa alınmadan reddedilir. Bu kural [Yönetim ve güvenlik](/app/docs/yonetim) bölümünde anlatılır.

### Quantization ve bitsandbytes

`llm-sft` değerlendirmesinde model yüklenirken quantization uygulanabilir:

- Sette `quantization` **verilmemişse** (ya da `auto` ise) taban, modelin **sunulduğu** hassasiyetle, yani bf16 (`none`) yüklenir. Bf16 taban makinedeki karta sığmıyorsa (ağırlıklar × 1,2 + 1 GB, açık oturumların tuttuğu bellek düşülmüş kapasiteyi aşıyorsa) `4bit-nf4` kullanılır. Bitsandbytes olmayan makinede (ör. Apple Silicon Mac) her zaman `none`.
- Seçilen hassasiyet, nedeni ve modelin hangi quantization ile eğitildiği koşuya yazılır. Rapor sayfası bunu **Ölçüm hassasiyeti** kutusunda söyler. Model QLoRA ile eğitilip bf16 tabanla ölçüldüyse bu da yazılır.
- Sette **açıkça** `4bit-nf4` ya da `8bit` seçtiyseniz ve makinede bitsandbytes yoksa iş `bitsandbytes_unavailable` ile reddedilir. Açık seçiminiz sessizce değiştirilmez; aksi halde başka bir şeyi ölçmüş olurdunuz.

`4bit-nf4` belleği azaltır ama ölçülen model artık sunulan model değildir. Farklı hassasiyetle ölçülmüş iki koşu karşılaştırılmaz: terfi kapısı aday ile mevcut versiyonun hassasiyeti farklıysa (ya da mevcut versiyonun hassasiyeti kayıtlı değilse) kararı vermez ve mevcut versiyonu aynı setle yeniden değerlendirmenizi ister (gerekçe yazarak geçilebilir). **Önceki versiyon** baseline'ı da aynı nedenle kullanılmaz. Bellek etkisi için [Donanım, bellek ve kapasite](/app/docs/donanim) bölümüne bakın.

> **Dikkat:** QLoRA ile, yani 4-bit tabanla eğitilen bir adaptör, 4-bit tabanla ölçülünce en iyi sonucunu verir. Oysa çıkarım oturumu (vLLM), birleştirilmiş safetensors ve GGUF dışa aktarımı adaptörü **bf16** tabana takar. 8 GB'lık referans kartta (RTX 4060, bkz. [Test ortamları](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.tr.md)) Qwen2.5 1.5B ile aynı tarifle eğitilen adaptörlerin altın setteki ROUGE-L değerleri: QLoRA adaptörü 4-bit tabanla 1,000, bf16 tabanla 0,470, vLLM oturumunda 0,408; bf16 LoRA üçünde de 1,000. Varsayılan ölçüm bu yüzden bf16'dır; eğitim varsayılanı da bf16 LoRA'dır (bellek yetmezse QLoRA).

> **Teknik ayrıntı:** `4bit-nf4`, `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=bfloat16, bnb_4bit_use_double_quant=True)` ile yüklenir; `8bit` için `load_in_8bit=True`. Sınıflandırma ve ASR yolları modeli quantization olmadan yükler. Değerlendirme işleri GPU kuyruğuna alınır.

### Arka planda ne oluyor?

1. Worker, veri seti dosyalarını iş çalışma alanına indirir ve konteyneri başlatır; sağlayıcı destekliyorsa konteynere yalnızca bu değerlendirmenin öneklerine yetkili geçici bir depolama kimliği verilir.
2. Konteyner istenen bölümü okur. Checkpoint istenmiş ama inmemişse **durur**; taban modele düşüp başka bir modeli ölçmez.
3. Görev tipine göre tahmin üretir: sınıflandırmada olasılıklar, `llm-sft`'de açgözlü (örneklemesiz) üretim ve yanıt kaybı, ASR'de transkript.
4. Yargıç açıksa tahminleri puanlar ve yargıcın kimliğini `judge.json` olarak yazar.
5. Backend tahmin dosyasını okur; metrikleri, güven aralıklarını, baseline farkını, gecikmeyi ve hata analizini hesaplayıp kaydeder.

Başarısız bir değerlendirmede konteyner çıktısının son satırları hata mesajına eklenir; rapor sayfasında kırmızı kutuda görünür.

### İptal

Kuyruktaki ya da çalışan bir değerlendirmenin rapor sayfasında **Değerlendirmeyi iptal et** düğmesi vardır (`evaluation:run`: **Katkıcı** ve üstü). Onaydan sonra:

- **Kuyruktaysa** koşu hemen **İptal edildi** olur; worker sırası geldiğinde onu atlar.
- **Çalışıyorsa** worker isteği iki saniye içinde görür ve konteyneri durdurur: önce SIGTERM, `JOB_CONTAINER_STOP_GRACE_SECONDS` (varsayılan 120 sn) içinde çıkmazsa SIGKILL. O ana kadar üretilen tahminler puanlanmaz ve depodan silinir; koşu **İptal edildi** olarak kapanır, sonuç üretmez. Bu sırada düğme **İptal isteniyor…** gösterir.

İptal edilen koşu karşılaştırmaya, trende, terfi kapısına ve versiyonun değerlendirme özetine girmez (bunlar yalnızca tamamlanmış koşuları okur). Aynı ölçümü istediğinizde değerlendirmeyi yeniden başlatın. Bitmiş bir koşu iptal edilemez (`evaluation_terminal`). İstek denetim kaydına `evaluation.cancel` olarak yazılır; API karşılığı `POST /api/v1/evaluation-runs/<id>/cancel`.

> **İpucu:** Döngüye giren bir model (aynı belirteci üretmeye devam eden bir ASR ya da LLM) ölçümü saatlerce uzatabilir ve GPU kuyruğunu tutar. Rapor sayfasında ilerleme yoksa iptal edip modeli düzeltin.

## Baseline'lar

**Her sonuç bir baseline'a karşı raporlanır.** Baseline seçilmediyse rapor sayfasının üstünde *"Bu sonuç bir baseline'a karşı raporlanmadı."* uyarısı durur.

Neden bu kadar önemli? Bir sayı, neyle kıyaslandığını bilmeden okunamaz. Örnek: test setinizin %95'i "normal" sınıfındaysa, her örneğe "normal" diyen bir model %95 accuracy alır ama hiçbir saldırıyı yakalamaz. Bu modelin makro F1'i yaklaşık 0,49'dur (çoğunluk sınıfı F1'i ≈ 0,97, azınlık sınıfı F1'i 0). Baseline bu tür "bedava" başarıyı görünür kılar.

| Baseline | Ne hesaplanır | Hangi görevde |
|---|---|---|
| **Çoğunluk sınıfı** (`majority`) | Her örneğe setteki en sık gerçek etiketi veren tahmin | Yalnızca `text-classification` |
| **Rastgele** (`random`) | Setteki etiketlerden tekdüze rastgele seçim (sabit tohum 42) | Yalnızca `text-classification` |
| **Önceki versiyon** (`previous_version`) | Aynı sette en son tamamlanmış, **farklı** bir model versiyonunun sonuçları | Hepsi |
| **Yok** (`none`) | Karşılaştırma yapılmaz | Hepsi |

- Sınıflandırma dışındaki setlerde diyalog **Çoğunluk sınıfı** ve **Rastgele** seçeneklerini pasif gösterir ve varsayılanı **Önceki versiyon** yapar.
- **Önceki versiyon** için aynı sette başka bir versiyonla tamamlanmış bir ölçüm yoksa baseline "mevcut değil" olarak kaydedilir ve uyarı görünür. Oturum hedefli ve checkpoint hedefli ölçümler bu aramaya katılmaz (bir model versiyonları yoktur).
- Baseline mevcutsa, raporun üstündeki metrik kartlarında **Δ … karşısında** satırı farkı gösterir. Fark, adayın değeri eksi baseline değeridir.

> **İpucu:** Baseline'ı yalnızca bir kontrol olarak görmeyin. Modeliniz rastgele baseline'ı ancak az farkla geçiyorsa sorun çoğu zaman veride (etiket gürültüsü, sızıntı ya da yanlış bölüm) aranmalıdır.

## Metrikler ve nasıl okunur

Rapor sayfasının üstünde en fazla sekiz metrik kartı, altında sekmeler bulunur: **Sonuçlar**, **PR-AUC** (yalnızca eğri varsa), **Kalibrasyon** (yalnızca hesaplandıysa), **Hata analizi**, **Trend**, **Örnek farkı** ve yargıç kullanıldıysa **Yargıç**. **Ölçülen tüm metrikler** tablosu, sunucunun ölçtüğü her sayıyı güven aralığı ve **Aralık yöntemi** ile listeler.

> **Not:** Hesaplanamayan bir metrik sıfır olarak gösterilmez. Örneğin referans metni boşsa WER tanımsızdır; kart **Tanımsız** der. Sıfır yazmak "kusursuz" ya da "en kötü" diye okunurdu.

### Sınıflandırma (`text-classification`)

#### Accuracy (doğruluk)

`accuracy = doğru tahmin sayısı / toplam örnek`. Sezgisi basit, ama sınıf dengesizliğinde yanıltıcıdır (yukarıdaki %95 örneği). Setteki en küçük sınıfın payı %5'in altındaysa rapor *"Sınıf dengesizliği yüksek; accuracy yanıltıcı olabilir, PR-AUC ve FPR göstergelerine bakın."* uyarısı verir.

#### Kesinlik, duyarlılık ve F1 (sınıf bazında)

**Sonuçlar** sekmesindeki **Sınıf bazında** tablosu her sınıf için **Kesinlik**, **Duyarlılık**, **F1** ve **Örnek sayısı** gösterir:

```
kesinlik (precision) = TP / (TP + FP)    "modelin 'evet' dediklerinin ne kadarı doğru?"
duyarlılık (recall)  = TP / (TP + FN)    "gerçek 'evet'lerin ne kadarını yakaladı?"
F1                   = 2 × P × R / (P + R)
```

Kesinlik yanlış alarmın, duyarlılık kaçırılan olayın maliyetini izler. Hangisinin önemli olduğu işinize bağlıdır: saldırı tespitinde kaçırılan saldırı, spam filtresinde yanlış engellenen e-posta daha pahalı olabilir.

#### Makro, mikro ve ağırlıklı F1

| Ortalama | Formül | Ne zaman bakılır |
|---|---|---|
| `f1_macro` | Sınıf F1'lerinin düz ortalaması | Her sınıf eşit önemliyse; azınlık sınıfını görünür kılar. Sınıflandırmada varsayılan birincil metrik |
| `f1_weighted` | `Σ F1_c × destek_c / Σ destek_c` | Büyük sınıfların ağırlığını korumak istediğinizde |
| `f1_micro` | `2·TP / (2·TP + FP + FN)`, tüm sınıflar toplanarak | Her tahmin etiket kümesindeyse accuracy ile aynı sayıdır |

> **Teknik ayrıntı:** Mikro F1 accuracy'ye ancak her tahmin bilinen etiketlerden biriyse eşittir. Etiket kümesi dışında bir tahmin (ör. ayrıştırılamayan bir çıktı) accuracy'de yalnızca "yanlış" sayılır, mikro F1'de ise gerçek sınıfın kaçırılmasıdır ama hiçbir sınıfın yanlış pozitifi değildir. Platform mikro F1'i TP/FP/FN'den hesaplar (scikit-learn `labels=` tanımıyla aynı).

#### Karışıklık matrisi

**Karışıklık matrisi** satırda gerçek, sütunda tahmin edilen sınıfı gösterir. Köşegen doğru tahminlerdir. Bir hücreye tıkladığınızda **Hata analizi** sekmesinde o hücrenin örnekleri (**Hücreye ait örnekler**) açılır; "A sınıfını en çok hangi sınıfla karıştırıyor?" sorusunun yanıtı burada, örnek metinleriyle birlikte görünür.

#### Pozitif sınıf ve ROC-AUC / PR-AUC

Olasılık tabanlı metrikler (ROC-AUC, PR-AUC, sabit TPR'de FPR, alarm hacmi, kalibrasyon) iki sınıflı bir soru ister: "pozitif" hangisi? Platform bunu şu sırayla seçer ve raporda **Pozitif sınıf** kutusunda nedenini yazar:

1. Set ayarı: `positive_label` (bire karşı hepsi) ya da `negative_labels`.
2. Etiket anlamı: `benign`, `normal`, `healthy`, `temiz`, `zararsiz` gibi adlar negatif; `attack`, `anomaly`, `fraud`, `saldiri`, `anomali` gibi adlar pozitif sayılır.
3. İki sınıflı modelde modelin son sınıfı.
4. Setteki azınlık sınıfı.

Çok sınıflı bir sette "olayın yokluğunu" anlatan bir ya da daha fazla sınıf (ör. `benign`, `normal`) varsa geri kalan sınıfların hepsi birlikte pozitif sayılır; yoksa bu metrikler hesaplanmaz ve rapor `positive_label` ya da `negative_labels` vermenizi ister. Pozitif skor, pozitif sınıf(lar)ın model olasılıklarının toplamıdır.

- **ROC-AUC:** Eşik taranırken `TPR = TP / P` ile `FPR = FP / N` arasındaki eğrinin altındaki alan. 0,5 rastgele, 1,0 kusursuz sıralamadır. Negatif sınıf çok büyükse iyimser görünebilir (genel ML bilgisi).
- **PR-AUC:** Kesinlik-duyarlılık eğrisinin özeti; platform bunu *ortalama kesinlik* olarak hesaplar: `AP = Σ (R_n − R_(n−1)) × P_n`. Rastgele bir modelin PR-AUC'si pozitif sınıfın oranına eşittir; dengesiz verilerde ROC-AUC'den daha bilgilendiricidir.

**PR-AUC** sekmesi iki eğriyi de çizer. Eğriler en fazla 500 noktayla saklanır; nokta seçimi eşit aralıklıdır ve ilk/son nokta korunur.

> **Teknik ayrıntı:** Eşit skorlar tek bir eşikte gruplanır; böylece eğrideki her (FPR, TPR) noktası `skor ≥ eşik` kuralıyla gerçekten elde edilebilir. Gruplanmasaydı, aynı veri farklı sırayla verildiğinde AUC değişebilirdi.

#### Sabit TPR'de FPR ve alarm hacmi

"Saldırıların %95'ini yakalamak istiyorsam kaç yanlış alarm öderim?" sorusunun yanıtıdır. **Sabit TPR’de FPR** tablosu, her hedef TPR (varsayılan 0,90 / 0,95 / 0,99) için bu hedefi sağlayan **en yüksek eşiği**, o eşikteki gerçek TPR ve FPR'yi gösterir. **Alarm hacmi (1000 örnek başına)**, o eşikte 1000 örnekten kaçının pozitif işaretleneceğidir: `alarm hacmi = (skor ≥ eşik olan örnek / toplam) × 1000`. Eşik yuvarlanmaz; yuvarlanmış bir eşik raporlanan noktayı elde edilemez kılabilirdi.

#### Kalibrasyon: Brier, ECE ve güvenilirlik diyagramı

Kalibrasyon, modelin "%80 eminim" dediği örneklerin gerçekten yaklaşık %80'inin doğru çıkıp çıkmadığıdır. Sette `compute_calibration` açıksa ya da proje **Sağlık** alanındaysa (ve pozitif sınıf belirlenebildiyse) **Kalibrasyon** sekmesi görünür:

- **Brier skoru:** `ortalama (p − y)²`. Düşük iyidir; hem ayırt etmeyi hem kalibrasyonu cezalandırır.
- **Beklenen kalibrasyon hatası (ECE):** Skorlar 10 eşit genişlikte kutuya ayrılır; `ECE = Σ (n_kutu / N) × |ortalama tahmin − gözlenen oran|`.
- **Güvenilirlik diyagramı:** Her kutuda ortalama tahmin (x) ile gözlenen pozitif oranı (y). Köşegenin altında kalan kutular aşırı güveni gösterir.
- **Duyarlılık öncelikli eşik seçimi:** 0,90 / 0,95 / 0,99 duyarlılık hedeflerine ulaşan eşikler.

#### Alan politikaları ve alt gruplar

Projenin alanı (proje ayarında **Siber güvenlik**, **Sağlık** ya da **Genel**) raporun vurgusunu değiştirir:

- **Siber güvenlik:** accuracy kartı gizlenir; birincil göstergeler PR-AUC ve sabit TPR'de FPR'dir.
- **Sağlık:** kalibrasyon her zaman hesaplanır; birincil vurgu duyarlılıktır.

Sette `subgroup_field` verildiyse (ör. `cinsiyet`, `hastane`), **Sonuçlar** sekmesindeki **Alt grup performansı** tablosu her alt grup için **F1 macro** ve **Örnek sayısı**'nı ayrı gösterir. Genel ortalama iyi görünürken bir alt grubun çok kötü olması, bu tablo olmadan fark edilmez.

### Üretken modeller (`llm-sft`)

#### Ne üretilir

Model her örnekte **son asistan yanıtını** üretir; istem, o yanıta kadarki konuşmanın tamamıdır. Çok turlu bir `messages` satırında önceki asistan yanıtları istemde kalır. Referans son asistan yanıtıdır. Konteyner ve oturum yolu aynı kuralı kullanır.

#### Değerlendirme kaybı ve perplexity

**Değerlendirme loss**, her örnekte yalnızca **referans yanıt token'ları** üzerindeki ortalama negatif log-olabilirliktir; istem token'ları maskelenir ve sonuç örneklere göre ortalanır. Bu, eğitimdeki `eval/loss` ile aynı kapsamdır (varsayılan `train_on_completions_only` maskesi), ama farklı bölümlerde ölçüldükleri için birebir aynı sayı beklemeyin.

`perplexity = exp(eval_loss)`. Sezgisi: model her token'da ortalama "kaç seçenek arasında kararsız". Düşük iyidir. Perplexity'nin güven aralığı, kayıp aralığının uçlarının `exp`'i alınarak bulunur.

> **Not:** Eski bir koşturucuyla ölçülmüş sonuçlarda kayıp istem dahil tüm dizi üzerinden hesaplanmıştır. Bu durumda kart **Değerlendirme kaybı (tüm dizi)** ve **Perplexity (tüm dizi)** adıyla ayrı gösterilir ve eğitimdeki `eval/loss` ile karşılaştırılamaz.

#### Tam eşleşme

**Tam eşleşme**, baştaki/sondaki boşluk atıldıktan sonra üretilen yanıtın referansla birebir aynı olduğu örneklerin oranıdır. Kısa, kapalı uçlu yanıtlarda (etiket, sayı, kod) anlamlıdır; serbest metinde neredeyse her zaman sıfıra yakındır.

#### ROUGE-L

**ROUGE-L**, referans ile yanıt arasındaki **en uzun ortak alt dizi** (LCS) üzerinden hesaplanan F1'dir. Platform metni boşluklardan böler:

```
P = LCS / yanıttaki kelime    R = LCS / referanstaki kelime    ROUGE-L = 2PR / (P + R)
```

Örnek başına puanlanır, ortalaması raporlanır. Sözcük örtüşmesini ölçer; anlamı ya da talimat takibini ölçmez. Türkçe gibi eklemeli bir dilde "raporu" ile "rapor" farklı kelime sayılır, bu yüzden ROUGE-L doğru ama farklı çekimli yanıtları cezalandırır.

#### Ham ve normalize puan

Ham **Tam eşleşme** ve **ROUGE-L** büyük/küçük harfe ve noktalamaya duyarlıdır: "Ankara." ile "ankara" eşleşmez. **ROUGE-L (normalize)** ve **Tam eşleşme (normalize)** aynı hesabı normalize metinde yapar: NFKC, I/İ/ı'nin hepsi "i", küçük harf, noktalama boşluğa döner, boşluklar teke iner. RAG yanıt metrikleri de aynı kuralı kullanır. ASR'deki ham ve normalize WER gibi ikisi ayrı raporlanır. `llm-sft` setinin birincil metriği arayüzde `eval_loss`'tur; API'de `metric_config.primary_metric: "rouge_l_normalized"` ile normalize ROUGE-L seçilebilir. Literatürdeki ROUGE de metni normalize eder; başka çalışmalarla karşılaştırırken normalize puanı kullanın. Farkın büyüklüğüne bir örnek: Türkçe Dolly verisinin 222 örneğinde ham ROUGE-L 0,270, normalize ROUGE-L yaklaşık 0,32 çıktı.

> **Not:** Platformda BLEU, chrF, METEOR ya da BERTScore yoktur. Üretken görevlerde kelime örtüşmesinin ötesine geçmek için [LLM-as-a-judge](/app/docs/degerlendirme#llm-as-a-judge) kullanılır.

### Konuşma tanıma (`asr`)

Model, NVIDIA kurulumunda GPU'da çalışır. Üretim her satırın `language` alanıyla ve `transcribe` göreviyle zorlanır, yani eğitimdeki `<|dil|><|transcribe|>` önekiyle aynıdır; Whisper dili kendisi tahmin etmez.

#### WER ve CER

```
WER = Σ kelime düzenleme mesafesi / Σ referanstaki kelime
CER = Σ karakter düzenleme mesafesi / Σ referanstaki karakter
```

Düzenleme mesafesi ekleme, silme ve değiştirme sayısıdır. WER bir oran değildir; 1'i aşabilir (model çok fazla kelime uydurduğunda). Hesap derlem düzeyindedir: uzun sözceler daha fazla ağırlık taşır.

Platform iki biçimi **ayrı** raporlar:

- **WER (ham)** / **CER (ham)**: metin olduğu gibi.
- **WER (normalize)** / **CER (normalize)**: Unicode NFKC, küçük harf, noktalama temizliği ve fazla boşluk silme sonrası. `turkish_normalization` açıksa (varsayılan) Türkçe I/ı ve İ/i düzeltmesi yapılır ve tek başına yazılmış rakamlar okunuşa çevrilir (`3` → `uc`). Türkçe olmayan bir veri setinde bu ayarı kapatın; aksi halde İngilizce metindeki her "I" bozulur.

Normalize WER, ASR'de varsayılan birincil metriktir. Ham ile normalize arasındaki büyük fark, hataların çoğunun yazım biçiminden (büyük harf, noktalama) geldiğini gösterir.

#### Gerçek zaman çarpanı (RTF)

`RTF = toplam işlem süresi / toplam ses süresi`. 1'in altı, modelin sesi gerçek zamandan hızlı yazıya döktüğü anlamına gelir.

### Gecikme

Her görev tipinde örnek başına işlem süresi ölçülür ve rapora eklenir: `mean_ms`, `p50_ms`, `p95_ms`, `p99_ms`, `max_ms` ve `examples_per_second`. Ortalama birkaç yavaş örneği gizler; p95 onları görünür kılar. Sınıflandırmada süre toplu (batch) çıkarımdan ölçülür ve batch içindeki örneklere eşit paylaştırılır. Terfi kapısındaki karşılaştırma tablosu gecikme farkını da gösterir; kaliteyi hız pahasına aldığınızı görmeden terfi edemezsiniz.

### Hata analizi

**Hata analizi** sekmesindeki **En yanlış örnekler** tablosu:

- Sınıflandırmada yanlış tahminleri, modelin **tahmin ettiği sınıfa** verdiği olasılığa göre sıralar: en emin olunan yanlışlar en üstte. Bunlar çoğu zaman etiket hatası ya da modelin öğrendiği kısayol hakkında ipucu verir.
- `llm-sft`'de en yüksek kayıplı örnekleri listeler.

Liste en fazla `error_analysis_top_n` (varsayılan 50) örnek gösterir; karışıklık matrisi hücrelerinin her birinde en fazla 20 örnek tutulur.

## Belirsizlik: güven aralıkları ve anlamlılık

51 örnekte ölçülmüş `accuracy 0.882353` altı ondalık basamakla yazılsa da yaklaşık ±0,09 belirsizlik taşır. Platform bu yüzden hiçbir metriği tek başına göstermez: her sayının yanında %95 güven aralığı (GA) ve aralığın nasıl hesaplandığı durur.

### Kanıt satırı

Rapordaki her metrik kartının altında tek satırlık bir künye bulunur. Örneğin:

```
n=51 örnek · %95 GA [0,766, 0,945] · ölçüldü
```

Satırın üzerine geldiğinizde açılan ipucu payda, aralık yöntemi, set sürümü ve split hash'i gösterir:

| Alan | Anlamı |
|---|---|
| `n` ve birim | Kaç birim üzerinde ölçüldü: örnek, sözce, sorgu ya da puanlanan örnek |
| Payda | Metriğin kendi paydası. WER'de `n` sözce sayısıdır, payda referans kelime sayısıdır |
| GA ve yöntem | Wilson (oranlar) ya da bootstrap (diğerleri) |
| Set sürümü, split hash | Sonucun hangi set tanımı ve hangi bölünmeyle ölçüldüğü |
| Kaynak | `ölçüldü` ya da `türetildi` (ör. perplexity, kayıptan türetilir) |

Bir alan eksikse satır yerine sarı bir **Eksik kanıt** rozeti çıkar. Raporun üstündeki bağlam çubuğu set sürümünü, split hash'i ve hangi bölümün kaç satırının ölçüldüğünü gösterir.

### Wilson aralığı (oranlar için)

Accuracy (ve tahminler etiket kümesindeyse mikro F1) bir orandır; platform onun için **Wilson skor aralığını** kullanır:

```
p = başarı / n,  z = 1.96 (%95)
merkez = (p + z²/(2n)) / (1 + z²/n)
yarı genişlik = z × √( p(1−p)/n + z²/(4n²) ) / (1 + z²/n)
```

Basit `p ± z·√(p(1−p)/n)` (Wald) aralığı küçük örneklemde [0, 1] dışına taşar ve p = 0 ya da 1 olduğunda genişliği sıfır çıkar; Wilson ikisinde de anlamlı kalır. Örnek: 51 örnekte 45 doğru için Wilson aralığı [0.766, 0.945]'tir.

### Bootstrap aralığı (diğer metrikler)

F1, ROC-AUC, PR-AUC, WER, ROUGE-L, kayıp, yargıç puanı gibi oran olmayan metrikler için **yüzdelikli bootstrap** kullanılır:

1. `n` tahmin satırından, yerine koyarak `n` satır seçilir.
2. Metrik bu yeni örneklem üzerinde baştan hesaplanır.
3. Bu 1000 kez tekrarlanır (sabit tohum 42).
4. Değerlerin %2,5 ve %97,5 yüzdelikleri aralığın uçlarıdır.

Tohum sabit olduğu için aynı tahminler her zaman aynı aralığı verir. Aynı rapordaki ilişkili metrikler (ör. makro ve ağırlıklı F1, ya da ASR'nin dört WER/CER biçimi) **aynı** yeniden örneklemler üzerinde hesaplanır; böylece birlikte yorumlanabilirler. Bir metrik yeniden örneklemelerin yarısından fazlasında tanımsız kalırsa (ör. tek sınıflı örneklemde ROC) aralık üretilmez.

> **Teknik ayrıntı:** Örnek başına puanların ortalaması olan metriklerde (tam eşleşme, ROUGE-L, kayıp, Brier) yeniden örnekleme doğrudan puanlar üzerinde yapılır; sonuç matematiksel olarak aynıdır ama ROUGE-L'in LCS hesabı 1000 kez tekrarlanmaz. WER gibi oran-toplamı metrikler her yinelemede baştan hesaplanır.

### Tek noktaya çökmüş aralıklar

Kusursuz bir sonuçta (ör. F1 = 1,0) her yeniden örneklem de 1,0 verir ve aralık [1, 1] çıkar. Bu "belirsizlik sıfır" demek değildir. Platform bu durumda:

- Değer [0, 1] ölçeğinin sınırındaysa, `n` ile hesaplanan **Wilson sınır aralığını** koyar ve yöntem sütununda *Wilson (değer ölçeğin ucunda)* yazar.
- Diğer çökmeleri değiştirmez ama raporun üstünde *"Bazı güven aralıkları düzgün hesaplanamadı"* uyarısıyla işaretler.

### Örnek yetersizliği ve ayırt edilebilir en küçük fark

Belirsizlik bloğu iki ek bilgi taşır:

- **Örnek yetersiz (`underpowered`):** `n < 200` ise işaretlenir. Bu bir hata değil, bir uyarıdır.
- **Ayırt edilebilir en küçük fark:** Bu örnek sayısıyla gürültüden ayrılabilecek en küçük fark. Oranlar için standart güç hesabıyla bulunur (%95 güven, %80 güç, referans oran 0,85):

```
MDD = (1.96 + 0.8416) × √( 2 × 0.85 × 0.15 / n )
```

Bu formülle `n = 51` için MDD ≈ 0,20; `n = 200` için ≈ 0,10; `n = 1000` için ≈ 0,045 çıkar. Yani 200 örneklik bir gold sette iki model arasındaki 3 puanlık bir accuracy farkı bu veriyle kanıtlanamaz.

### İki sonuç arasındaki fark gerçek mi?

Platform iki sonucu karşılaştırırken şu soruları sırayla sorar (`services/comparison.py`, `services/paired.py`):

1. **Karşılaştırılabilir mi?** İki sonuç aynı set sürümünde ve aynı split hash'inde ölçülmediyse hüküm *karşılaştırılamaz*'dır ve kazanan söylenmez.
2. **Örnek bazındaki fark sıfırdan ayrılıyor mu?** İki model aynı örnekleri cevapladığı için platform iki tahmin dosyasını örnek kimliğine göre eşleştirir, örnekleri birlikte yeniden örnekler (eşleştirilmiş bootstrap: 1000 çekiliş, sabit tohum) ve farkın %95 aralığını hesaplar. Aralık sıfırı içermiyorsa hüküm *daha iyi* ya da *daha kötü*'dür; içeriyorsa *ayırt edilemiyor*. Karşılaştırma bu aralığı hükmün altında gösterir, örneğin `Δ +0,05 [+0,02 – +0,08]`.
3. **Değilse, aralıklar örtüşüyor mu?** Eşleştirilmiş test accuracy, F1 (macro, micro, weighted), tam eşleşme (ham ve normalize), judge puanı, eval loss ve perplexity için yapılır. Diğer metriklerde (ROUGE-L, WER, ROC-AUC, nDCG vb.) ve örnekler eşleştirilemediğinde eski kural karar verir: iki aralık örtüşmüyorsa *daha iyi* ya da *daha kötü*, aralık yoksa *aralık yok*. Hükmün ipucu eşleştirilmiş testin neden yapılamadığını söyler.

Neden eşleştirilmiş: bir model için zor olan örnek genellikle öteki için de zordur. İki ayrı aralık bu ortak zorluğu ayrı ayrı taşır; örnek bazındaki fark onu götürür. 500 ortak örnek, yaklaşık 4,5 puanlık gerçek bir fark ve iki modelin doğruluğu arasında yaklaşık 0,4 korelasyon olan bir simülasyonda, 400 denemenin %3,5'inde aralık örtüşmesi kuralı farkı buldu, eşleştirilmiş aralık %56'sında. Gerçek fark yokken eşleştirilmiş aralık denemelerin %3,3'ünde kazanan söyledi; bu, %95 düzeyinin izin verdiği %5'in içindedir.

Örnekler yalnızca iki tahmin dosyası tam olarak aynı örnek kimliklerini taşıyorsa ve metriğin iki tarafta da her örnekte değeri varsa eşleştirilir. Bir tarafta okunamayan cevapları olan judge puanı ya da setin yalnızca bir kısmında değerlendirilmiş bir koşu aralık örtüşmesi kuralına düşer. ROUGE-L de düşer: örnek bazındaki puanı sayfa yüklenirken yeniden hesaplanamayacak kadar yavaştır.

İki kural da *ayırt edilemiyor* dediğinde farkın **olmadığını** kanıtlamaz; yalnızca bu veriyle ayırt edilemediğini söyler. Hangi örneklerin değiştiğini görmek için [Örnek farkı sekmesi](/app/docs/degerlendirme#ornek-farki-sekmesi) kullanılır.

> **İpucu:** "Ayırt edilemiyor" sonucu sık çıkıyorsa daha büyük bir gold set kurmak, daha fazla model denemekten genellikle daha değerlidir.

## LLM-as-a-judge

Üretken bir modelin yanıtı doğru ama referanstan farklı sözcüklerle yazılmış olabilir. Tam eşleşme bunu sıfır sayar, ROUGE-L kısmen cezalandırır. **LLM-as-a-judge**, ikinci bir dil modelinin (yargıcın) her yanıtı sizin tanımladığınız ölçütlere göre puanlamasıdır. Puan, kelime metriklerinin **yanına** konur, yerine geçmez.

Yargıç da bir modeldir: kendi önyargısı ve hatası vardır. Bir sayı üretmesi, o sayının bir şey ölçtüğü anlamına gelmez. Platform bu yüzden yargıcın kendisini de ölçer ve sonucu **Yargıç** sekmesinde, sayıların **üstünde** gösterir.

### Yapılandırma

Yargıç yalnızca `llm-sft` setlerinde açılabilir (sınıflandırmada doğru/yanlış zaten vardır; rubrik eklemek gürültü olur). **Set oluştur** penceresinde görev tipi `llm-sft` iken **LLM-as-a-judge (yargıç)** anahtarı açılır: yargıç modeli katalogdaki metin üreten modellerden seçilir, rubriğe 1–6 ölçüt (anahtar + açıklama) yazılır, ölçek alt ve üst sınırı verilir. Eksik ya da sunucunun reddedeceği bir ayar (model yok, yarım ölçüt, tekrarlanan anahtar, geçersiz ölçek) pencerede söylenir ve oluşturmayı kilitler. API'de karşılığı `metric_config.judge`'dır:

```json
{
  "project_id": "<proje>",
  "name": "destek-yanitlari-yargicli",
  "task_type": "llm-sft",
  "dataset_version_id": "<veri seti versiyonu>",
  "metric_config": {
    "primary_metric": "eval_loss",
    "split": "test",
    "judge": {
      "enabled": true,
      "base_model_id": "<katalogdaki yargıç modelinin kimliği>",
      "rubric": [
        {"key": "dogruluk", "description": "Yanıt teknik olarak doğru mu?"},
        {"key": "aciklik", "description": "Yanıt kısa ve anlaşılır mı?"}
      ],
      "scale": [1, 5]
    }
  }
}
```

| Alan | Varsayılan | Aralık | Ne yapar |
|---|---|---|---|
| `base_model_id` ya da `model_ref` | Zorunlu | Katalog kimliği ya da Hub kimliği | Yargıç modeli. İkisi de yoksa `judge_model_required` |
| `rubric` | Zorunlu | 1–6 ölçüt, her biri `key` + `description` | Her ölçüt ayrı bir çağrıyla puanlanır |
| `scale` | `[1, 5]` | Tam sayılar, 1 ≤ alt < üst ≤ 10 | 0 kullanılamaz; "puanlanamadı" ile karışırdı |
| `reference_probe` | 20 | ≥ 0 | Referans sondası örnek sayısı |
| `position_probe` | 20 | ≥ 0 | Pozisyon takası çift sayısı |
| `max_new_tokens` | 8 | — | Puanlama çağrısının üretim bütçesi |
| `pairwise_max_new_tokens` | 24 | — | Pozisyon takası çağrısının üretim bütçesi |

Yapılandırma **set oluşturulurken** doğrulanır; hatalı bir rubrik, model yüklendikten sonra değil, tıklama anında reddedilir. Set seçildiğinde değerlendirme diyaloğunda **Yargıç** rozeti, yargıç modelinin referansı ve *"LLM-as-judge set ayarında tanımlı."* notu görünür.

### Yargıcı bir çıkarım oturumunda çalıştırmak

Yargıç varsayılan olarak değerlendirme konteynerinde transformers ile bf16 yüklenir: her değerlendirmede yeniden yüklenir ve çağrılar tek tek yapılır. Yargıç modelini bir kez **çıkarım oturumu** olarak açarsanız değerlendirme onu kullanabilir:

1. [Çıkarım](/app/inference) sayfasında setin yargıç modeliyle (aynı taban model) bir oturum açın ve hazır olmasını bekleyin.
2. **Değerlendirme başlat** penceresinde **Yargıç nerede çalışsın** alanında oturum önceden seçili gelir; konteynerde yüklemek isterseniz **Değerlendirme konteynerinde yükle**'yi seçin.
3. Puanlama, referans sondası ve pozisyon takası oturumun ucuna paralel gider (aynı anda 8 istek; `EVALUATION_JUDGE_SESSION_CONCURRENCY`). Sıcaklık 0 ve düşünme modu kapalıdır; yerel yargıçla aynı istem kullanılır.

| Kural | Neden |
|---|---|
| Oturum hazır olmalı, metin üretmeli ve setin yargıç modelini sunmalı | Başka bir model puanlarsa setin yargıcı ölçülmemiş olur (`judge_session_model_mismatch`) |
| Ölçülen oturum kendi yargıcı olamaz | Model kendi cevabını puanlardı (`judge_session_is_target`) |
| Yalnızca çıkarım için kataloglanmış yargıç (ör. Qwen3.6-35B NVFP4) oturum ister | transformers bu biçimi bf16 yükleyemez (`judge_session_required`) |
| Oturum değerlendirme bitene dek açık kalmalı | Kapanırsa yargıç "okunamadı" saymaz, değerlendirme hata ile durur |

Oturumda çalışan yargıcın **parmak izi** motoru da içerir: aynı model, aynı rubrik konteynerde ve oturumda iki ayrı yargıç sayılır ve puanları karşılaştırma grafiğinde ayrı tutulur. **Yargıcın kimliği** panelinde **Çalıştığı yer** satırı oturumu ve motoru gösterir. vLLM toplu işlemede aynı istemi bit düzeyinde aynı hesaplamayabilir; sıcaklık 0 iken puan çoğu zaman aynıdır ama konteyner yargıcındaki kadar kesin değildir.

### Yargıç nasıl puanlar?

Her örnek ve her ölçüt için yargıca şu yapıda bir istem gider: ölçüt ve açıklaması, soru, **beklenen cevap** (referans), **değerlendirilecek cevap** ve "alt–üst arasında tek bir tam sayı yaz" talimatı. Soru, referans ve yanıtın her biri son 1500 karakterle sınırlanır.

- **Determinizm:** Üretim örneklemesizdir; sıcaklık **ayarlanamaz**. Aynı yanıt her seferinde aynı puanı alır, aksi halde aynı rapora iki kez bakan iki farklı sonuç görürdü.
- **Düşünme modu kapalı:** Qwen3 gibi düşünme modlu modeller yargıçlıkta düşünmeden cevap verir. Açık kalsaydı yargıç önce `<think>` yazar, 8 tokenlik puan bütçesi sayıya varmadan biterdi.
- **Ayrıştırma:** Yanıttaki ilk tam sayı okunur; ölçek dışındaysa ya da sayı yoksa çağrı **okunamadı** sayılır.
- **Ortalama:** Bir örneğin puanı, okunabilen ölçütlerin ortalamasıdır. Okunamayan yanıtlar ortalamaya **sıfır olarak girmez**: sıfır "çok kötü" demektir, oysa bilinen şey "yargıç bir şey söylemedi"dir. Bu yüzden yargıç puanının kanıt satırındaki `n` toplam örnek değil, **puanlanan örnek** sayısıdır.
- **Parmak izi:** Yargıç model, rubrik, ölçek ve istem şablonundan bir parmak izi taşır (**Yargıcın kimliği** paneli). Bunlardan biri değişirse puanlar öncekilerle karşılaştırılamaz.

> **Teknik ayrıntı:** Yargıç, değerlendirme konteynerinde `transformers` ile bfloat16 olarak yüklenir ve GPU ister (oturum hedefli değerlendirmelerde de GPU yalnızca yargıç için ayrılır). Puanları konteyner yazar ama özet sayıları backend tahmin dosyasından yeniden hesaplar; konteynerin yazdığı oranlar rapora doğrudan girmez.

### Yargıcın geçerliliği: üç değerli hüküm

**Yargıç** sekmesinin en üstünde bir hüküm durur:

| Hüküm | Anlamı |
|---|---|
| **Yargıç geçerli** | Bütün kontroller ölçüldü ve geçti |
| **Yargıç tam doğrulanmadı** | Hiçbir kontrol düşmedi ama bazıları hiç ölçülmedi |
| **Yargıç güvenilir değil** | En az bir kontrol düştü |

"Ölçülmedi" ile "geçti" aynı şey değildir; ortadaki değer yukarı yuvarlanmaz. Altındaki **Geçerlilik kontrolleri** listesi beş kontrolü (**geçti** / **düştü** / **ölçülmedi**) gerekçesiyle gösterir:

| Kontrol | Düşme koşulu |
|---|---|
| **Ayırt etme** | Tüm örneklere aynı puan verildi ya da bir ölçüt tüm örneklerde sabit kaldı (**ayırt etmiyor** işareti) |
| **Okunabilirlik** | Okunamayan çağrı oranı ≥ %20 |
| **Referans ayırt etmesi** | Altın cevabın ortalama puanı, modelin ortalamasından en az `0.05 × (üst − alt)` yüksek değil (1–5 ölçeğinde 0,2 puan) |
| **Pozisyon yanlılığı** | Aşağıya bakın |
| **İnsan uyumu** | Cohen kappa tabanın altında |

Sayısal göstergeler de aynı sekmededir: **Ortalama puan** (%95 güven aralığıyla), **Puanlanan örnek**, **Puanlanamayan**, **Standart sapma**, **Farklı puan sayısı**, **Okunamayan oran** ve **Ölçüt bazında ortalama**.

> **Dikkat:** Küçük bir yargıç modeli çoğu zaman bu kontrollerden düşer: yanıtlarının önemli bir kısmı okunamaz ya da her örneğe aynı puanı verir. **Yargıç güvenilir değil** hükmü varken o ortalamayla karar vermeyin; daha yetkin bir yargıç modeli seçin ya da rubriği sadeleştirin.

### Referans sondası

İlk `reference_probe` (varsayılan 20) örnekte yargıca, değerlendirilecek cevap yerine **referans cevabın kendisi** verilir. İyi bir yargıç altın cevabı modelin cevabından yüksek puanlamalıdır. Puanlamıyorsa iki açıklama vardır: yargıç ayırt etmiyordur ya da model gerçekten referans düzeyindedir. Her iki durumda da bu puanlar modeli referanstan ayıramaz; birkaç örneğe elle bakın. Sekmedeki **Referans sondası** değeri bu ortalamadır.

### Pozisyon takası

Bir yargıç tekrar-test açısından kusursuz (her seferinde aynı puan) olup yine de sistematik olarak **konuma** bakıyor olabilir. Pozisyon takası bunu ölçer:

1. En fazla `position_probe` (varsayılan 20) örnekte modelin cevabı ile altın cevap yan yana konur ve yargıca "hangisi daha iyi? yalnızca 1 ya da 2 yaz" diye sorulur (beraberlik seçeneği bilerek yoktur).
2. Aynı çift **ters sırayla** tekrar sorulur.
3. İki cevabın aynı olduğu çiftler atlanır; orada her tercih zorunlu olarak konumdan gelir.
4. Takas yalnızca rubriğin ilk ölçütüyle koşulur; yanlılık ölçütün değil yargıcın özelliğidir.

```
ilk konum oranı = ilk sıradaki cevabın seçildiği karar sayısı / (2 × çift sayısı)
çelişki oranı   = iki sırada farklı içeriği seçtiği çift / çift sayısı
```

| Ölçü | Tarafsız değer | Eşik |
|---|---|---|
| **İlk konum oranı** | 0,50 | `|oran − 0,50| > 0,10` → yanlı |
| **Çelişki oranı** | 0,00 | `> 0,20` → tutarsız |
| **Altın cevabın kazanma oranı** | — | İki sırada aynı kararın verildiği çiftlerde altın cevabın seçilme oranı |

20'den az okunabilir çift varsa ya da çiftlerin %20'si veya fazlası okunamadıysa kontrol **geçti** sayılmaz, **ölçülmedi** sayılır. Yanlılık görülürse az çiftle bile **düştü** denir: "geçti" demek için yeterli kanıt gerekir, "düştü" demek için gerekmez. Hiçbir çiftte okunabilir tercih yoksa sekme *"Yargıç hiçbir çiftte okunabilir bir tercih belirtmedi."* der; değerlendirmenin API yanıtında (`results_json.judge.position.samples`) yargıcın ham cevabından en fazla üç örnek bulunur. Böylece yargıcın sustuğunu mu, başka bir şey mi yazdığını görebilirsiniz.

### İnsan referansıyla uyum

Yargıç tutarlı, tarafsız ve okunabilir olup yine de **tutarlı biçimde yanlış** olabilir. Bunu ancak dışarıdan bir ölçüt söyler: aynı örneklere bir insanın verdiği puan.

1. Tamamlanmış, yargıçlı bir değerlendirmenin **Yargıç** sekmesinde, uyum henüz ölçülmediyse **İnsan referans seti oluştur (50 örnek)** düğmesi referans kümesini üretir ve etiketleme projesini açar (API: `POST /api/v1/labeling/judge-reference`, `eval_run_id`, varsayılan 50 örnek, sabit tohum 42). Yalnızca yargıcın puanladığı örnekler seçilir.
2. Küme, bir etiketleme projesi olarak açılır. Etiketleyici ölçütü, soruyu, beklenen cevabı ve modelin cevabını görür ve yargıcınkiyle aynı ölçekte bir puan seçer (klavyede 1–9, 10 için 0); **yargıcın puanını görmez**. Görseydi puanı ona demirlenir ve ölçüm uyumu değil etkiyi ölçerdi. Emin olunamayan görevler **Belirsiz işaretle** ile işaretlenir ve uyuma katılmaz. Etiketleme için [Veri setleri ve etiketleme](/app/docs/veri) bölümüne bakın.
3. Etiketleme bitince projenin üstündeki **Yargıç uyumunu hesapla** düğmesi (API: `POST /api/v1/labeling/projects/<proje>/judge-agreement`) uyumu hesaplar, kaynak değerlendirmenin hükmünü yeniler ve değerlendirmeye döner.

**İnsan referansıyla uyum** paneli üç sayı gösterir:

| Sayı | Anlamı |
|---|---|
| **Cohen kappa** | Şansa göre düzeltilmiş uyum: `κ = (gözlenen − şansa düşen) / (1 − şansa düşen)`. 0 "şanstan iyi değil", 1 tam uyum, negatif "şanstan kötü" |
| **Ham eşleşme** | Aynı puanın verildiği örneklerin oranı; şansa düşen eşleşmeyi içerir |
| **Şişme** | Ham eşleşme eksi kappa: ham oranın ne kadarının şanstan geldiği |

Ölçek sıralı olduğu için kappa **doğrusal ağırlıklı** hesaplanır: 4 yerine 5 demek, 1 yerine 5 demekle aynı anlaşmazlık sayılmaz. Yargıç puanı ölçüt ortalaması olduğu için ondalıklı olabilir; karşılaştırmadan önce en yakın tam sayıya yuvarlanır. Taban **0,60**'tır; 20'den az örnekle hesaplanan kappa tabanı geçse bile **ölçülmedi** sayılır, çünkü bu sayıda kappa'nın kendisi gürültüdür.

> **Teknik ayrıntı:** İnsan referans kümesi, etiketleyiciye rubriğin **ilk ölçütünü** gösterir; kappa ise yargıcın örnek puanıyla, yani okunabilen **tüm ölçütlerin ortalamasıyla** karşılaştırılır. Tek ölçütlü bir rubrikte ikisi aynı şeydir. Çok ölçütlü bir rubrikte uyumu ölçmek istiyorsanız ilk ölçütü genel kaliteyi temsil edecek biçimde seçin ya da uyum ölçümü için tek ölçütlü ayrı bir set kurun.

> **İpucu:** Literatürde kritik alanlar için 0,85 gibi daha yüksek tabanlar önerilir. Ters yönü de unutmayın: iki insan etiketleyici birbiriyle yaklaşık 0,70'e ulaşamıyorsa sorun yargıçta değil, rubriktedir.

### Yargıç önyargıları: ölçülenler ve ölçülmeyenler

Literatürde bilinen başlıca yargıç önyargıları ve platformdaki karşılıkları:

| Önyargı | Ne demek | Platformda |
|---|---|---|
| Konum yanlılığı | İçerikten bağımsız olarak ilk (ya da ikinci) sıradaki cevabı tercih etmek | **Ölçülür** (pozisyon takası) |
| Ayırt etmeme | Her cevaba benzer puan vermek | **Ölçülür** (farklı puan sayısı, ölçüt bazında sabitlik, referans sondası) |
| Uzunluk yanlılığı | Uzun ve ayrıntılı görünen cevabı daha iyi bulmak | Ölçülmez |
| Kendini kayırma | Yargıcın kendi model ailesinin ürettiği metni kayırması | Ölçülmez |

Ölçülmeyen iki önyargı için pratik önlemler (genel öneri): referans yanıtlarınızın uzunluğu ile model yanıtlarının uzunluğunu karşılaştırın ve yüksek puanlı örneklerin sistematik olarak daha uzun olup olmadığına bakın; yargıç modelini, değerlendirdiğiniz modelden **farklı bir aileden** seçin; insan referans kümesiyle uyumu ölçün, çünkü insan uyumu her iki önyargıyı da dolaylı olarak yakalar.

### Neden yerel yargıç?

Platformda yargıç her zaman katalogdan ya da Hugging Face kimliğiyle seçilen ve kendi makinenizde çalışan bir modeldir: ya değerlendirme konteynerinde yüklenir ya da çıkarım oturumlarınızdan biri onu sunar. Harici bir API'yi yargıç olarak çağıran bir yol yoktur. Bunun gerekçeleri:

- Veri makinenizden çıkmaz: yargıç her örneğin sorusunu, referansını ve modelin cevabını görür; değerlendirme verisi çoğu zaman eğitim verisi kadar hassastır.
- Yargıcın kimliği sabit kalır: parmak izi, model kimliği değişmediği sürece anlamlıdır. Uzak bir API'nin arkasındaki model aynı ad altında sessizce değişebilir; parmak izi bunu göremez ve trend grafiği elma ile armudu karşılaştırır.
- Tekrarlanabilirlik: örneklemesiz yerel üretim, aynı girdiye aynı puanı verir.

Bedeli: yerel yargıç GPU belleği tüketir ve küçük modeller zayıf yargıçtır. Bunu gizlemek yerine geçerlilik kontrolleri görünür kılar.

## Sonuçları karşılaştırma ve geçmiş

### Trend sekmesi

Tek bir sonuç bir eğri değildir. **Trend** sekmesi setin tamamlanmış **en son 50** değerlendirmesini **eskiden yeniye**, birincil metrik üzerinden çizer (daha fazlası varsa en eskiler dışarıda kalır); x ekseni tarih değil versiyondur. Bir versiyon birden çok kez ölçüldüyse etiketler `v1`, `v1 (2)` biçiminde ayrışır.

- Çizginin altındaki gölge güven aralığıdır.
- Tablodaki Δ sütunu her noktanın bir öncekine göre farkını gösterir. Fark, setin **ayırt edilebilir en küçük farkından** küçükse satır *"Bu hareket ölçüm belirsizliğinin altında: gürültü."* diye işaretlenir.
- Mock (DEMO) versiyonlardan türeyen değerlendirmeler eğriye alınmaz ve kaç tanesinin dışarıda bırakıldığı yazılır.
- En az iki tamamlanmış değerlendirme gerekir.

### Örnek farkı sekmesi

Toplam puanın düşmesi **neyin** bozulduğunu söylemez. Ortalama aynı kalırken örneklerin yarısının düzelip yarısının bozulması da mümkündür. **Örnek farkı** sekmesinde **Karşılaştırılacak değerlendirme** listesinden aynı sette koşmuş başka bir tamamlanmış değerlendirme seçersiniz; her örnek tek tek eşlenir.

| Gösterge | Ne söyler |
|---|---|
| **Yer değiştiren** (`churn`) | Kötüleşen + düzelen. Ortalama aynı kalsa bile sıfırdan büyükse model değişmiştir |
| **Kötüleşen** / **Düzelen** | Hangi yönde kaç örnek |
| **Eşleşen örnek** | Kaç örnek karşılaştırılabildi; eşleşmeyen örnek varsa kartın altında **Eşleşmeyen: N** yazar, sessizce düşürülmez |

Ekranda bu dört kart vardır. Değişmeyen örneklerin sayısı (sürekli metriklerde farkı 0,01'in altında kalanlar) ve sınıflandırmada ikisinde de doğru / ikisinde de yanlış sayıları yalnızca API yanıtındadır: `GET /api/v1/evaluation-runs/<değerlendirme>/diff?against=<taban>` → `counts.unchanged`, `counts.both_correct`, `counts.both_wrong`.

Örnek puanı görev tipine göre değişir: sınıflandırmada doğru/yanlış, ASR'de örneğin normalize WER'i, `llm-sft`'de örneğin kaybı. 0,01 eşiği istatistiksel bir test değil, bir gösterim eşiğidir. Altta en çok kötüleşen ve en çok düzelen örnekler (en fazla 50), **Taban tahmin** ve **Yeni tahmin** yan yana listelenir.

- Örnekler `id` alanıyla eşlenir; kimlik yoksa sıraya düşülür ve ekranda bu varsayım uyarı olarak yazılır.
- Farklı setlerdeki iki değerlendirme karşılaştırılamaz (`suite_mismatch`); bir değerlendirme kendisiyle karşılaştırılamaz (`same_evaluation`).

> **Not:** `llm-sft`'de örnek puanı kayıp olduğu için, kaybın ölçülmediği oturum hedefli değerlendirmelerde bu sekme karşılaştırılacak örnek bulamaz.

### Eğitimleri karşılaştırma ekranı

[Eğitimleri karşılaştır](/app/runs/compare) ekranı 2–5 eğitimi yan yana koyar. Her eğitimin tamamlanmış değerlendirmeleri arasından **hepsinde ortak olan en yeni set sürümü** seçilir; ortak sürüm yoksa sayılar yine gösterilir ama hüküm *karşılaştırılamaz* olur. Her metrik için referans eğitime göre [yukarıdaki üç adımlı hüküm](/app/docs/degerlendirme#iki-sonuc-arasindaki-fark-gercek-mi) verilir. Eğitim sırasında ölçülen metrikler güven aralığı taşımadığı için onlar hakkında hüküm verilmez.

### Terfi kapısı

Model versiyonu sayfasındaki terfi kapısı, adayın ve mevcut terfi etmiş versiyonun **gold set** sonuçlarını birincil metrikte karşılaştırır. Aday gold sette hiç değerlendirilmemişse terfi engellenir. Aday daha iyiyse terfiye izin verilir; örnek bazındaki (eşleştirilmiş) farkın %95 aralığı sıfırı içeriyorsa (eşleştirilmiş sonuç yoksa: fark ayırt edilebilir en küçük farkın altındaysa ya da güven aralıkları örtüşüyorsa) bu, gerekçeye "fark ölçüm belirsizliğinden küçük" uyarısı olarak eklenir. Aday daha iyi değilse (daha kötü, birebir eşit ya da farkı gürültü düzeyinde) terfi engellenir ve ancak gerekçe yazılarak geçilebilir. Ayrıntılar [Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller) bölümündedir.

## Sık tuzaklar

**Test setine aşırı uyum.** Aynı gold sete bakarak defalarca hiperparametre seçer, prompt düzeltir ya da checkpoint ayıklarsanız, o set artık bağımsız bir ölçüt değildir; sayı iyimser çıkar. Seçimleri doğrulama bölümünde yapın, gold seti yalnızca karar anında kullanın. Gold seti uzun süre kullandıysanız yeni, hiç bakılmamış bir test bölümüyle ara ara doğrulayın.

**Sızıntı (leakage).** Test örneklerinin eğitim verisinde (aynen ya da çok benzer biçimde) bulunması, ezber ile genellemeyi ayırt edilemez kılar. Platform veri seti doğrulamasında eğitim ile değerlendirme bölümleri arasında yakın kopya taraması yapar ve bulursa `split_leakage` uyarısı verir ([Veri setleri ve etiketleme](/app/docs/veri)). Uyarıyı görmezden gelmeyin. Daha ince sızıntılar (aynı müşteriye, aynı olaya, aynı zaman dilimine ait örneklerin iki tarafa bölünmesi) metin benzerliğiyle yakalanmaz; bölmeyi grup ya da zaman bazında yapın.

**Küçük setlerde güven aralığı.** 50 örneklik bir sette accuracy'nin %95 Wilson aralığı, değere bağlı olarak yaklaşık ±9 ile ±13 puan genişliğindedir; ayırt edilebilir en küçük fark ≈ 0,20'dir. Böyle bir sette "v3 v2'den 4 puan iyi" cümlesi kurulamaz. `underpowered` uyarısını ciddiye alın.

**Yanlış bölümü ölçmek.** Set varsayılan olarak `test` bölümünü ölçer. Veri setinizde test bölümü yoksa değerlendirme `split_not_found` ile reddedilir; eğitim verisine sessizce düşmez. Bölümleri veri seti oluştururken doğru kurun.

**Farklı koşullarda karşılaştırma.** İki versiyonu farklı quantization'la, farklı `max_samples` ile ya da farklı setlerde ölçüp sayıları yan yana koymak, iki farklı şeyi karşılaştırmaktır. Set sürümü ve split hash bunu yakalar; quantization farkını ise siz takip etmelisiniz.

**Yargıç puanına körü körüne güvenmek.** Okunamayan oranı yüksek, ayırt etmeyen ya da pozisyon yanlılığı olan bir yargıcın ortalaması hiçbir şey ölçmez. Hükme bakmadan sayıya bakmayın.

**Baseline'sız sonuç.** "%92 accuracy" iyi mi? Çoğunluk sınıfı %90 ise neredeyse hiçbir şey öğrenilmemiştir.

## Kontrol listesi

- Gold set, eğitimde hiç kullanılmamış, gerçek dağılımı temsil eden ve yeterince büyük bir test bölümüne dayanıyor mu?
- Setin görev tipi modelin görev tipiyle aynı mı?
- Bir baseline seçildi mi ve aday baseline'ı anlamlı farkla geçiyor mu?
- Sınıf dengesizliği varsa accuracy yerine makro F1, PR-AUC ve sabit TPR'de FPR'ye bakıldı mı?
- Güven aralıkları ve `underpowered` uyarısı okundu mu? Fark, ayırt edilebilir en küçük farktan büyük mü?
- Karşılaştırılan sonuçlar aynı set sürümü, aynı split hash ve aynı quantization ile mi ölçüldü?
- **Örnek farkı** sekmesinde kötüleşen örneklere tek tek bakıldı mı?
- Yargıç kullanıldıysa hüküm **Yargıç geçerli** mi; değilse hangi kontrol ölçülmedi ya da düştü?
- Gecikme farkı kabul edilebilir mi?
