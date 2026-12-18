# SSS ve sorun giderme

Bu bölüm, platformu kullanırken en sık sorulan soruları ve karşılaşılan hataların ne anlama geldiğini toplar. İlk kısımda konulara göre gruplanmış sorular, ikinci kısımda arayüzde ve API'de görülen hata kodlarının tablosu, son kısımda logları okuma ve destek isterken neyi paylaşmanız gerektiği var.

Yanıtlar kısa tutuldu; ayrıntı için her yanıtın sonundaki bölüme gidin. Hata kodları (`gated_repo_access_denied` gibi) sunucunun döndürdüğü sabit adlardır; arayüzde bunların Türkçe açıklaması görünür.

## Başlarken

### Platformda nereden başlamalıyım?

Bir modelin yolu her zaman aynıdır: proje → veri seti → doğrulama → eğitim → değerlendirme → model versiyonu → terfi ve dışa aktarım.

1. [Projeler](/app/projects) sayfasında bir proje oluşturun ve kenar çubuğundaki proje seçiciden seçin.
2. [Veri Setleri](/app/datasets) sayfasında JSONL dosyanızı yükleyip **Doğrulamayı başlat** deyin.
3. [Yeni eğitim](/app/runs/new) formunda şablonu, veri setini ve taban modeli seçin; ön-uçuş kontrolünün yeşil olduğunu görün ve **Kuyruğa al** deyin.
4. Koşu bitince **Değerlendir** ile bir değerlendirme setinde ölçün.

Adım adım anlatım: [Başlarken](/app/docs/baslangic).

### DEMO rozeti ne demek?

Kayıt `mock` compute sağlayıcısıyla üretilmiştir: bu kurulumda gerçek eğitim yapılmaz, daha önce kaydedilmiş gerçek bir koşunun olay akışı hızlandırılarak oynatılır. Arayüzü ve iş akışını GPU'suz bir makinede denemek içindir. DEMO bir versiyon terfi edilemez, dışa aktarılamaz, Hub'a yayınlanamaz, RAG'de indekslenemez ve başka bir eğitimin başlangıç noktası olamaz; DEMO kurulumda değerlendirme ve çıkarım oturumu da açılmaz. Hangi sağlayıcının etkin olduğunu **Ayarlar → Sistem** panelindeki **Compute sağlayıcı** satırı söyler.

### Neden bazı düğmeleri ya da sayfaları göremiyorum?

Üç olası neden vardır:

- Proje rolünüz yetmiyor olabilir. İzleyici ve Onaylayıcı yazamaz; Katkıcı silemez, aşama yükseltemez, onaylayamaz. Rolünüzü proje sahibi **Yönetişim → Üyeler** sekmesinden değiştirir. Hesabınız salt okunursa (**Gözlemci**, **Güvenlik denetçisi**) proje rolünüz ne olursa olsun yazamazsınız.
- Alan küresel bir yetki istiyor olabilir. [Denetim Kayıtları](/app/audit) yönetici ve güvenlik denetçisine, kullanıcı yönetimi yalnızca yöneticiye açıktır; webhook'lar, kimlik bilgilerinin yazılması, model kataloğu ve altyapı işlemleri yönetici ile platform operatörüne açıktır.
- Projenin üyesi olmayabilirsiniz. Yalnızca üyesi olduğunuz projeleri görürsünüz; proje sahibi ya da yönetici sizi projenin **Yönetişim → Üyeler** sekmesinden ekler.

Reddedilen bir işlemin hata mesajı eksik yetkiyi adıyla söyler (ör. *"Bu işlem için yetkiniz yok: Aşama yükseltme (production)."*).

Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

### Mac'te ve DGX Spark'ta neler farklı?

| Konu | Mac (`local-process`) | NVIDIA / DGX Spark (`local-docker`) |
|---|---|---|
| Eğitim nerede koşar | Host üzerinde bir süreç (MPS) | Docker konteynerinde (CUDA) |
| 4-bit / 8-bit quantization | Yok (bitsandbytes CUDA ister) | Var |
| Çıkarım motoru | transformers: istekler sırayla, bellek payı yok | vLLM: eşzamanlılık, bellek payı, önek önbelleği |
| vLLM'e hazır dışa aktarımı | Yok (`target_not_supported_on_host`) | Var |
| GGUF dışa aktarımı | Host'ta llama.cpp tanımlıysa | İmajın içinde |
| Unsloth | Yok | İmaj derlendiyse |
| Ağ yalıtımı | Uygulanamaz | `ALLOW_TRAINING_EGRESS=false` ile |

DGX Spark'ta bellek CPU ile GPU arasında paylaşılır. Bu yüzden platform konteyner başlatan işleri ancak ortak bellek bütçesine sığdıklarında başlatır (bellek defteri) ve oturumların toplam bellek payını sınırlar. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

## Veri

### Kaç örnek gerekir?

Platform eğitim verisi için sabit bir alt sınır dayatmaz; yeterliliği görev ve kalite belirler. Aşağıdakiler platform kuralı değil, uygulamada yaygın başlangıç noktalarıdır:

- Metin sınıflandırma: sınıf başına en az birkaç yüz örnek. Nadir sınıfı olan veride **Etikete göre tabakala** seçeneğini açın.
- LLM SFT (LoRA): birkaç yüz ile birkaç bin özenli örnek. Az sayıda temiz örnek, çok sayıda gürültülü örnekten iyidir. Arayüzdeki ipucuna göre ~2 bin satırın altındaki talimat setlerinde aşırı öğrenme genelde 2–3. epoch'ta görünür.
- Tercih (ORPO/DPO/KTO): birkaç yüz ile birkaç bin çift.

Değerlendirme setinin kaç örnek olması gerektiğini ise platformun kendi hesabı gösterir. Rapor ve terfi kapısı, setin büyüklüğüne göre ayırt edilebilecek en küçük farkı hesaplar (%95 güven, %80 güç, 0.85 civarında bir oran için). Bu formülle:

| Örnek sayısı | Ayırt edilebilen en küçük fark |
|---|---|
| 50 | 0.20 |
| 100 | 0.14 |
| 200 | 0.10 |
| 500 | 0.06 |
| 1000 | 0.045 |
| 2000 | 0.03 |

Yani 100 örneklik bir gold sette iki model arasındaki 0.05'lik (5 puanlık) fark gürültüden ayrılamaz. Bkz. [Değerlendirme](/app/docs/degerlendirme).

### Veri setim eğitim formunda neden listelenmiyor?

Form yalnızca seçili şablonun kabul ettiği formattaki ve **Hazır** durumdaki versiyonları listeler. Uyumlu veri yoksa form bunu kabul edilen formatlarla birlikte söyler. Kontrol edin: doğru proje seçili mi, versiyon doğrulandı mı, format şablona uyuyor mu (ör. `llm-sft-lora` yalnızca `instruction`, `messages` ve `sharegpt` kabul eder). Bkz. [Eğitim şablonları](/app/docs/sablonlar).

### Veri setim neden Geçersiz oldu?

Doğrulama bir satırı okuyamadı ya da zorunlu bir alan eksik. Versiyon sayfası satır satır hata listesi (satır numarası, kod, açıklama) gösterir. Sık nedenler: geçersiz UTF-8, formatın zorunlu alanının eksik olması, manifest'te geçen ses/görsel dosyasının yüklenmemiş olması. Dosyayı düzeltip yeni bir versiyon oluşturun; doğrulamada takılı kalmış ya da geçersiz bir versiyonda **Yeniden doğrula** düğmesi de çıkar. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

### Yüklediğim veriyi sonradan düzeltebilir miyim?

Versiyonun kendisini düzeltemezsiniz. Veri seti versiyonları değiştirilemez (`version_immutable`); böylece bir versiyonla eğitilmiş modelin kökeni bozulmaz. Düzeltilmiş veriyi **Yeni versiyon** olarak yükleyin; eski versiyon ve ona bağlı koşular olduğu gibi kalır.

### Sızıntı uyarısı ne anlama geliyor?

Eğitim bölümüyle doğrulama/test bölümü arasında yakın kopya satırlar bulundu (`split_leakage`). Model test sırasında ezberlediği örnekleri görür ve sonuçlar olduğundan iyi çıkar. Uyarı eğitimi engellemez ama ciddiye alın: kopyaları temizleyip yeni versiyon oluşturun ya da gruplu bölme kullanın. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

## Eğitim

### Hangi taban modeli seçmeliyim?

Sırayla şu dört soruyu yanıtlayın:

1. Görev: şablon hangi model türünü istiyor? LLM şablonları metin üreten (causal LM) bir model ister; sınıflandırma şablonları kodlayıcı (BERT türü) modeller kullanır. LLM şablonuna metin üretmeyen bir model seçilirse ön-uçuş `model_template_mismatch` ile engeller.
2. Donanım: [Donanım](/app/hardware) sayfasının **Model uyumluluğu** sekmesi katalogdaki her modelin bu makinede eğitilip eğitilemeyeceğini gösterir; son sözü ön-uçuşun VRAM tahmini söyler. İlk denemeyi küçük bir modelle (0.5B–1.5B) yapın.
3. Dil ve alan: Türkçe bir iş için çok dilli ya da Türkçe ön eğitimli modelleri tercih edin (katalogda Türkçe sınıflandırma için BERTurk vardır).
4. Lisans ve erişim: kurulumla gelen katalogda Qwen2.5 ve Mistral Apache-2.0 lisanslıdır; Llama 3.2 kendi topluluk lisansıyla gelir ve kapalı depodadır (aşağıdaki soruya bakın).

**Yalnızca bu makinede doğrulanmış modeller** kutusu listeyi bu GPU'da gerçekten koşmuş modellerle sınırlar. Sohbet ya da talimat modeli eğitecekseniz adında "Instruct" geçen sürümü seçin: sohbet şablonu hazırdır. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

### Eğitimim neden kuyrukta bekliyor?

GPU kuyruğu varsayılan kurulumda aynı anda bir iş koşturur; DGX Spark'ta işler bellek bütçesine sığdıkça yan yana koşar. Bekleme nedenleri:

- Önünüzde iş var: başka bir eğitim, bir değerlendirme ya da yüklenmekte olan bir çıkarım oturumu. DGX Spark'ta dışa aktarım ve RAG işleri de aynı sıraya girer. Koşu sayfasında **Kuyruk sırası** görünür; ön-uçuş bunu `queue_not_empty` notuyla önceden söyler.
- Bellek bütçesi dolu (çok yuvalı kurulumda): iş `preparing` durumunda, **Bellek bekliyor** aşamasındadır, çünkü bütçeyi koşan işler ve açık oturumlar tutuyor. [Altyapı](/app/infrastructure) sayfasındaki **Bellek defteri** paneli işin ne kadar istediğini, bütçede ne kadar boş yer olduğunu ve önünde uzun süredir bekleyen bir iş olup olmadığını gösterir. Yer açılınca iş kendiliğinden başlar; ön-uçuş bunu `memory_wait` notuyla önceden söyler.
- GPU worker'ı çalışmıyor: [Altyapı](/app/infrastructure) sayfasında düğüm **Çevrimdışı** görünür. Mac'te worker host üzerinde ayrıca başlatılır: `make worker-host q=gpu`. Depo güncellendikten sonra worker başlamıyorsa host ortamı depodaki sürümlerin gerisinde kalmıştır: `make setup-backend` ve `make setup-training-host` çalıştırın.
- Kuyruk kaydı kayboldu: Redis yeniden başladıysa iş veritabanında kuyrukta görünür ama hiçbir worker onu almaz. Platform bunu 3 dakika sonra fark edip işi bir kez yeniden kuyruğa alır; kayıt ikinci kez kaybolursa iş `queue_lost` ile başarısız olur.

Kota ve disk eşiği işi bekletmez, iş oluşturulurken reddeder. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

### Mac'te neden 4-bit seçemiyorum?

4-bit ve 8-bit quantization ile `paged_*` ve `*8bit` optimizer'lar bitsandbytes kütüphanesine bağlıdır ve bu kütüphane CUDA (ya da ROCm) çekirdekleri ister. Apple Silicon'da yoktur. Bu ayarlarla kuyruğa almaya çalışırsanız ön-uçuş `bitsandbytes_unavailable` ile engeller ve düzeltmeyi önerir: `quantization='none'` ve `optim='adamw_torch'`, yani quantization'sız LoRA. Model katalogda yalnızca 4/8-bit olarak işaretliyse quantization'sız çalışan daha küçük bir model seçin.

> **Not:** Quantization'sız eğitimde ağırlıklar CUDA'da parametre başına 2 bayt (bf16) yer kaplar, 4-bit'in yaklaşık dört katı. Mac'te model fp32 yüklendiği için bu 4 bayta, yani yaklaşık sekiz kata çıkar. Mac'te küçük modellerle (0.5B–1.5B) başlayın. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

### Llama gibi kapalı bir modeli nasıl kullanırım?

Kapalı (gated) bir depoyu indirmek için Hugging Face hesabınızın o depoya erişim izni olmalı ve platformda bu hesaba ait bir token tanımlı olmalı:

1. Hugging Face'te modelin sayfasını açın (ör. `meta-llama/Llama-3.2-1B-Instruct`), lisans koşullarını kabul edip erişim isteyin. Meta gibi bazı sahipler isteği elle onaylar; onay gelene kadar erişiminiz yoktur.
2. `huggingface.co/settings/tokens` adresinden **okuma (Read)** yetkili bir token oluşturun. Token, erişim izni alan hesaba ait olmalıdır.
3. Bir yönetici ya da platform operatörü bu token'ı **Ayarlar → Kimlik bilgileri → Hugging Face indirme token’ı** alanına kaydeder.
4. Model katalogda yoksa bir yönetici ya da platform operatörü [Donanım](/app/hardware) sayfasındaki **Hugging Face'ten model ekle** ile ekler; inceleme de aynı token'ı kullanır.
5. Eğitimi ya da oturumu başlatın.

Platform kapalı bir modelle işi **kuyruğa almadan önce** tanımlı token'ın depoya erişip erişemediğini Hub'a küçük bir istekle sınar:

| Durum | Ne görürsünüz |
|---|---|
| Token hiç tanımlı değil | Eğitimde `hf_token_missing`; oturumda ve katalogda `gated_repo` |
| Token var ama depoya erişim izni yok | `gated_repo_access_denied` ve erişim isteme adresi |
| Hub'a ulaşılamıyor | Engellenmez; model önbellekte olabilir, karar indirme anına kalır |

> **Teknik ayrıntı:** Erişim sonucu sunucuda 10 dakika önbelleklenir (Hub'a ulaşılamadıysa 1 dakika). Onay geldikten hemen sonra hâlâ `gated_repo_access_denied` görüyorsanız birkaç dakika bekleyin. Önbellek anahtarı token'a bağlıdır; yeni bir token kaydederseniz eski sonuç kullanılmaz. İndirme token'ı yalnızca kapalı ya da özel depodan model indiren işe verilir; açık modellerle çalışan işler hiçbir token görmez.

### Ön-uçuş "Sınırda" diyor; yine de başlatabilir miyim?

Evet. `vram_tight` bir uyarıdır, işi engellemez; yalnızca **Kapasiteyi aşıyor** (`vram_exceeded`) engeller. Sınırda bir yapılandırma OOM ile düşebilir; düşerse platform onu bir kez küçültüp yeniden dener. Daha güvenli yol, panelin önerdiği düzeltmelerden birini **Uygula** ile almaktır. Tahminin ne kadar tuttuğunu koşudan sonra **Kanıt** sekmesinde görürsünüz. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

### Eğitimde kayıp 0 görünüyor, gradyan normu `nan`; bu iyi bir şey mi?

Hayır, eğitim bozulmuştur. Hugging Face, NaN olan kayıpları kayda geçirmeden atlar; bütün kayıplar NaN olunca geriye 0 kalır. Gradyan normu `nan` ise ağırlıklar bozulmuştur ve düzelmez. Platform bu durumda eğitimi o adımda `non_finite_loss` hatasıyla durdurur. En sık neden, istem azami dizi uzunluğunu doldurduğu için cevabı tümüyle kesilen örneklerdir: tokenizasyon önizlemesindeki uyarıya bakın, `max_seq_length`'i artırın ya da istemi uzatan alanı (ör. uzun bağlam metnini) eşlemeden çıkarın. Ayrıntı: [Eğitim parametreleri](/app/docs/egitim-parametreleri).

### Eğitim OOM ile düştü; ne yapmalıyım?

Önce bekleyin: platform OOM ile düşen işi daha küçük bir yapılandırmayla **bir kez** kendiliğinden yeniden kuyruğa alır. Yeni koşunun adına `(auto-downscaled)` eklenir ve **Otomatik düşürme uygulandı** rozeti taşır. O da düşerse koşuyu **Klonla ve düzelt** ile açıp sırasıyla deneyin:

1. **Azami dizi uzunluğu (token)** değerini düşürün (tokenizasyon önizlemesindeki uzunluk dağılımına bakın).
2. **Cihaz başına batch**'i düşürüp **Gradyan biriktirme adımı**'nı aynı oranda artırın; etkin batch değişmez.
3. **Gradyan checkpoint** açık olsun.
4. CUDA'lı makinede 4-bit NF4 kullanın (`auto` bf16 sığmadığında bunu kendisi seçer); **LoRA rank (r)** değerini düşürün.
5. Hâlâ sığmıyorsa daha küçük bir taban model seçin.

### Durum "Bağlantı koptu" oldu; emeğim gitti mi?

Hayır. Worker 90 saniye boyunca kalp atışı göndermediğinde iş bu duruma geçer; yazılmış checkpoint'ler yerindedir. Koşu sayfasındaki **Checkpoint’ten devam et** ya da [Altyapı](/app/infrastructure) sayfasındaki **Devam ettir** ile son checkpoint'ten sürdürün; işe artık gerek yoksa Altyapı sayfasındaki **İşi kapat** onu iptal eder ve listeden düşürür (sonra silinebilir). Worker güncelleme ya da yeniden başlatma nedeniyle durduysa iş `worker_stopped`, 24 saatlik süre sınırını aştıysa `training_timeout` ile kapanır; ikisinde de devam edebilirsiniz.

### Tokenizasyon önizlemesini neden yeniden onaylamam isteniyor?

LLM şablonlarında onay, sunucunun ürettiği önizlemenin parmak iziyle doğrulanır. Önizlemeden sonra veri seti versiyonu, taban model ya da sohbet şablonu ve format ayarları değiştiyse eski onay geçersizdir (`tokenization_preview_invalid`). Önizlemeyi yeniden oluşturup onaylayın. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

## Değerlendirme

### Değerlendirme neden başlamıyor?

| Belirti | Neden | Çözüm |
|---|---|---|
| `evaluation_requires_real_runner` | DEMO (mock) kurulum | Gerçek bir compute sağlayıcı gerekir |
| `bitsandbytes_unavailable` | Sette açıkça 4-bit/8-bit seçili, makinede bitsandbytes yok | Yeni bir set kurup `quantization` değerini `none` yapın |
| `version_without_checkpoint` | Versiyonun ağırlıkları yok (checkpoint silinmiş) | Koşuyu yeniden çalıştırın ya da başka bir versiyon seçin |
| `task_type_not_evaluable` | Görev tipi değerlendirme hattında yok (ör. `embedding`) | Gömme ve yeniden sıralama Retrieval sayfasında ölçülür |
| İş **Kuyrukta** bekliyor | Değerlendirmeler de GPU kuyruğundan geçer: tek yuvalı kurulumda (NVIDIA ve Mac profillerinin varsayılanı) sırayla, DGX Spark'ta bellek defterine sığdıkça yan yana koşar | Önündeki işin bitmesini bekleyin; önde takılmış bir değerlendirme varsa rapor sayfasından iptal edin |

Bkz. [Değerlendirme](/app/docs/degerlendirme).

### Karşılaştırma "ayırt edilemiyor" diyor; ne yapmalıyım?

İki sonuç arasındaki örnek bazındaki farkın %95 aralığı sıfırı içeriyor (ROUGE-L gibi örnek bazında puanı olmayan bir metrikte iki %95 aralık örtüşüyor): bu veriyle farkın gerçek olduğu gösterilemiyor. Bu "fark yok" demek değildir. Seçenekler: gold seti büyütmek (yukarıdaki "Kaç örnek gerekir?" tablosu), **Örnek farkı** sekmesinde hangi örneklerin yer değiştirdiğine bakmak ya da karar için gecikme gibi ikinci bir ölçütü kullanmak. Terfi kapısı da aynı mantıkla çalışır: aday daha iyi ama fark gürültü düzeyindeyse terfiye izin verir ve bunu açıkça not düşer; aday daha kötü ya da eşitse fark ne kadar küçük olursa olsun gerekçe ister.

### Yargıç "Güvenilir değil" diyor

Yargıç modelin kendi denetimlerinden en az biri düştü: cevapların çoğu okunamadı, bir ölçüt bütün örneklere aynı puanı verdi ya da yargıç cevapları sırasına göre tercih ediyor. Bu puanla karar vermeyin. Daha yetkin bir yargıç modeli seçin, rubrik ölçütlerini netleştirin ve birkaç örneğe elle bakın. **Tam doğrulanmadı** hükmü ise hiçbir denetimin düşmediğini ama bazılarının hiç ölçülmediğini söyler. Bkz. [Değerlendirme](/app/docs/degerlendirme).

## Çıkarım

### Sohbet neden yeni mesajı reddetti (bağlam)?

Sunucu konuşmayı saklamaz: her mesajda sistem istemi ve önceki bütün turlar yeniden gönderilir. Motor şu kuralı uygular (vLLM de Mac'teki transformers motoru da):

```text
istem token'ları (sistem istemi + tüm konuşma + yeni mesaj) + En fazla token ≤ Bağlam uzunluğu
```

Aşılırsa motor isteği reddeder; arayüz motorun mesajını ve ne yapılacağını yazar, mesajınızı yazma kutusuna geri koyar ve geçmişi bozmaz. Konuşma özetlenmez ve eski turlar sessizce kırpılmaz. Çözümler:

1. **Temizle** ile yeni bir konuşma başlatın.
2. **En fazla token** değerini düşürün (varsayılan 512 ya da bağlam daha küçükse bağlam kadar).
3. Uzun bir sistem istemi kullanıyorsanız kısaltın.
4. Daha uzun konuşmalar gerekiyorsa daha büyük **Bağlam uzunluğu (token)** ile yeni bir oturum açın; bu KV cache için daha çok bellek ister.

> **İpucu:** Sohbetin altındaki "bağlam X / Y token" göstergesi son yanıtın istem + üretilen token sayısıdır ve %85'i geçince uyarır. Sonraki istekte buna yeni mesajınız ve **En fazla token** eklenir; gösterge %70'teyken bile büyük bir **En fazla token** değeri isteği reddettirebilir.

Oturumun süresi dolduysa ya da durdurulduysa sohbet okunabilir kalır ama yeni mesaj gönderilemez. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

### Oturum açılmıyor: bellek payı hatası alıyorum

- `inference_memory_cap`: açık oturumların bellek payları ile istediğiniz payın toplamı tavanı aşıyor. Tavan birleşik bellekte bellek defteri açıksa %80 (DGX Spark profilinin varsayılanı), kapalıysa %50; ayrık GPU'da %90'dır. Başka bir oturumu durdurun ya da **Bellek payı**'nı düşürün. Mesajda "model bu payı gerektiriyor" yazıyorsa pay modele göre yükseltilmiştir; düşürmek işe yaramaz, başka bir oturumu durdurun.
- `inference_fraction_too_small`: elle seçtiğiniz pay modelin ağırlık, KV cache ve çalışma alanı ihtiyacına yetmiyor. Mesajdaki en küçük payı seçin ya da kaydırıcıya dokunmadan açın; pay kendiliğinden yükseltilir.
- `inference_model_too_large`: model bu kartta oturumların ayırabileceği en büyük paya bile sığmıyor (ör. 8 GB'lık bir kartta bf16 bir 3B model). Daha küçük bir model seçin.
- `inference_memory_reserved`: bu hata oturumda değil, oturum açıkken başlayan **işte** görülür. Oturumun payından sonra işe %15'ten az bellek kalmıştır; oturumu durdurun ya da payını düşürüp yeniden açın.

Bkz. [Çıkarım oturumları](/app/docs/cikarim).

### Oturum "Başarısız" oldu

Durum kartındaki özet nedeni söyler: motor 1800 saniye içinde hazır olmadıysa `inference_startup_timeout`, hazır olmadan kapandıysa `inference_exited`, çalışırken kapandıysa `inference_crashed`. Asıl nedeni oturum sayfasının **Motor** sekmesindeki **Motor çıktısı** gösterir: bellek yetmezliği, kapalı modele erişim, motorun tanımadığı bir model mimarisi gibi. Oturum kendiliğinden yeniden açılmaz; nedeni giderip yeni oturum açın.

### Mac'te kapasite ölçümü neden anlamsız?

Mac'teki transformers motoru istekleri sırayla işler; eşzamanlılık arttıkça toplam verim artmaz, yalnızca bekleme süresi uzar. Gerçek kapasite ölçümü NVIDIA kurulumunda vLLM ile yapılır. Mac'te ölçüm yine de tek istek gecikmesini ve token/sn'yi gösterir.

### Oturuma programdan nasıl bağlanırım?

Oturum sayfasının **API erişimi** sekmesi `base_url` ve `model` değerlerini, `curl` ve Python (`openai`) örnekleriyle verir. Anahtar olarak `training:write` kapsamlı bir API token'ı kullanılır; örnekler onu `AKORT_API_TOKEN` ortam değişkeninden okur. Desteklenen uçlar `/chat/completions`, `/completions` ve `/models`'tir. Motorun kendi portu dışarıya açılmaz; bütün istekler Akort API'sinden geçer.

## Modeller ve yayın

### Model versiyonunu neden promote edemiyorum?

| Durum | Ne görürsünüz | Ne yapmalı |
|---|---|---|
| Versiyon **Taslak** | `invalid_model_status_transition` | Önce **Doğrulandı olarak işaretle**; terfi yalnızca doğrulanmış versiyondan yapılır |
| DEMO versiyon | `promote_blocked` (gerekçeyle de geçilmez) | Gerçek bir sağlayıcıyla yeniden eğitin |
| Gold sette değerlendirilmemiş | Gerekçe ister | **Gold set ile değerlendir**, sonra yeniden deneyin |
| Gold sette yayındakinden kötü ya da eşit | Gerekçe ister | Daha iyi bir versiyon üretin ya da gerekçe yazın |
| Uyum dosyasında eksik madde | `promote_gate_override_required` | Eksik maddeleri tamamlayın ya da gerekçe yazın |
| Projede iki kişi kuralı açık | `two_person_rule` | **Onay iste**; isteği sizden başka biri onaylar |
| Proje rolünüz aşama yükseltmeye yetmiyor | `permission_denied` | **Bakımcı** ya da **Sahip** gerekir; kural açıksa **Onay iste** |

Gerekçe yazarak geçilen terfi denetim kaydına **Zorlamalı terfi** olarak işlenir. Bkz. [Modeller ve yayın](/app/docs/modeller).

### Hugging Face Hub'a neden yayınlayamıyorum?

Yayın diyaloğu engelleri **Yayınlanamaz** başlığı altında sayar:

- Yayın token'ı yok (`hf_publish_token_missing`): yönetici ya da platform operatörü **Ayarlar → Kimlik bilgileri → Hugging Face yayın token’ı** alanına yazma (Write) yetkili bir token girmeli. İndirme token'ı yayın için kullanılmaz.
- Uyum dosyası eksik (`dossier_incomplete`): terfiden farklı olarak gerekçeyle geçilemez, çünkü ağırlıklar bir kez dışarı çıkınca dosyayı sonradan tamamlamanın anlamı kalmaz.
- Taban modelin lisansı bilinmiyor (`base_license_unknown`).
- Kaynak hazır değil (`hub_source_not_ready`): birleştirilmiş model ya da GGUF yayınlamak için önce o dışa aktarımı tamamlayın. LoRA adaptörü checkpoint'ten doğrudan yayınlanır.
- Versiyon DEMO'dur ya da checkpoint'i yoktur.

Versiyonun **Doğrulandı** ya da **Yayında** olmaması engel değil uyarıdır. **Herkese açık** yayın geri alınamaz; varsayılan **Özel**'dir.

### Checkpoint'i neden silemiyorum?

- Checkpoint **Korumalı** (`checkpoint_protected`): önce **Korumayı kaldır**.
- Koşunun en iyi checkpoint'i (`checkpoint_best`): versiyon oluşturma ve değerlendirme onu kullanır. Bunu bilerek silmek isterseniz **Yine de sil** deyin.
- Checkpoint bir model versiyonunun ağırlığı (`checkpoint_in_use`): önce o versiyonları arşivleyin.
- Onay metni yanlış (`confirmation_mismatch`): silmek için `step-N` biçimindeki adı birebir yazın.

Silinen alan nesne deposunda birkaç dakika gecikmeyle boşalır.

### GGUF dışa aktarımı neden reddedildi?

- `llama_cpp_not_configured`: Mac'te dışa aktarım host'ta koşar ve llama.cpp'nin yeri bildirilmelidir: `.env` içinde `LLAMA_CPP_DIR` (llama.cpp kaynak deposu) ve `LLAMA_QUANTIZE` (`llama-quantize` ikilisi).
- `target_requires_causal_lm`: GGUF yalnızca metin üreten modeller içindir; sınıflandırıcı ya da Whisper gibi modeller için **Paketli arşiv (zip)** kullanın.
- `export_already_running`: aynı versiyon ve hedef için çalışan bir dışa aktarım var; bitmesini bekleyin.

## Hesap ve güvenlik

### Token'ımı nasıl değiştiririm?

Hangi token olduğuna bağlı:

- Hugging Face indirme ya da yayın token'ı ve Kaggle token'ı: yönetici ya da platform operatörü **Ayarlar → Kimlik bilgileri** panelinde ilgili satırda **Token’ı değiştir** der ve yenisini kaydeder. Eski değer bir daha okunamaz; yalnızca son karakterleri maskeli bir ipucu olarak görünür. Eski token'ı Hugging Face tarafında da iptal edin.
- API token'ı yerinde değiştirilemez. **Ayarlar → API tokenları** panelinden yenisini oluşturup betiklerinizi güncelleyin, sonra eskisini **Tokenı iptal et** ile kapatın (token adını birebir yazarak). İptal hemen geçerli olur.
- Parola: **Ayarlar → Hesap → Parola değiştir** (en az 8 karakter). Diğer cihazlardaki oturumlar kapanır.

### Token'ım çalışıyor mu, nasıl anlarım?

Yönetici ya da platform operatörü **Ayarlar → Kimlik bilgileri** panelinde token'ın yanındaki **Sına** düğmesine basar. Hugging Face indirme token'ında hesabınız, yetkiniz ve katalogdaki her kapalı modele erişiminiz satır satır yazar (ör. Gemma "erişim var", Llama "erişim yok"); yayın token'ında hangi alanlara yayın yapabileceğiniz; Kaggle'da token'ın doğrulanıp doğrulanmadığı. Ayrıntı: [Yönetim ve güvenlik](/app/docs/yonetim).

### MFA cihazımı kaybettim

1. Girişte paroladan sonra **Kurtarma kodu kullan** deyin ve kurulumda kaydettiğiniz 10 koddan birini girin. Her kod bir kez kullanılır.
2. Giriş yaptıktan sonra **Ayarlar → Hesap → İki adımlı doğrulama** bölümünden yeni cihazı kurun ya da **Yeni kurtarma kodları** üretin.
3. Kurtarma kodunuz da yoksa bir yöneticiden sıfırlama isteyin: yönetici **Ayarlar → Kullanıcılar** listesinde kalkan simgesine (**İki adımlı doğrulamayı sıfırla**) basar ve e-postanızı yazarak onaylar. Bütün oturumlarınız kapanır; rolünüz için MFA zorunluysa sonraki girişte yeniden kurarsınız.

> **Dikkat:** Yönetici kendi MFA'sını bu yoldan sıfırlayamaz (`mfa_reset_self`); bunu başka bir yönetici yapmalıdır. Art arda 5 hatalı kod ikinci adımı 15 dakika kilitler (`mfa_locked`). SSO ile giriş yapan hesapların iki adımlı doğrulamasını kurumun kimlik sağlayıcısı yönetir.

### Girişte "Çok fazla giriş denemesi" hatası alıyorum

Aynı adres ve e-postayla kısa sürede çok sayıda hatalı deneme yapıldı (`login_rate_limited`, HTTP 429). Varsayılan sınır 5 dakikada 10 denemedir. Yanıttaki `Retry-After` süresi kadar bekleyin; başarılı giriş sayacı sıfırlar. Parolanızı hatırlamıyorsanız bir yöneticiye başvurun: **Ayarlar → Kullanıcılar → Kullanıcıyı düzenle** ile yeni bir parola belirler (bütün oturumlarınız kapanır).

### Kaydettiğim token'ı neden göremiyorum?

Tasarım gereği. Kimlik bilgileri veritabanında şifreli saklanır ve API üzerinden bir daha hiçbir role, yöneticiye bile, döndürülmez; panel yalnızca tanımlı olup olmadığını, kaynağını, son değişiklik zamanını ve maskeli bir ipucunu gösterir. API token'ları ise oluşturulduğu anda **bir kez** gösterilir; sunucu yalnızca özetini tutar. Kaybettiyseniz yenisini oluşturun.

### API token'ıyla neden bazı işlemleri yapamıyorum?

- `api_token_not_allowed`: işlem token ile hiç yapılamaz. Token hiçbir zaman yönetici yetkisi taşımaz; kullanıcı, kimlik bilgisi, denetim, onay ve webhook işlemleri, MFA ayarları yalnızca oturum açarak yapılır.
- `api_token_scope_missing`: token'ın gereken kapsamı yok (ör. eğitim ve çıkarım için `training:write`). Doğru kapsamlı yeni bir token oluşturun.
- `api_token_expired` / `api_token_revoked`: süresi dolmuş ya da iptal edilmiş.

Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

### Oturumum neden kendiliğinden kapandı?

Arayüz erişim anahtarını arka planda yeniler; oturum şu durumlarda kapanır: 14 günlük yenileme süresi doldu, parolanız değişti, başka bir cihazda MFA açıldı, bir yönetici MFA'nızı sıfırladı ya da hesabınız pasife alındı. Hata kodu çoğunlukla `session_revoked` ya da `token_expired`'dır. Yeniden giriş yapın.

## Hata kodları ve çözümleri

API hatası her zaman aynı biçimde döner: `code` (sabit kod), `message` (açıklama), `detail` (ayrıntılar, ör. ön-uçuş bulguları ya da bekleme süresi) ve `request_id`. Başarısız işlerde (eğitim, değerlendirme, dışa aktarım, RAG, çıkarım) aynı bilgi işin `failure.code` alanında ve arayüzdeki hata kartında durur. Aşağıdaki tablolar en sık görülen kodları toplar.

### Eğitim başlatma ve ön-uçuş

| Kod | Ne demek | Ne yapmalı |
|---|---|---|
| `preflight_failed` | Ön-uçuşta en az bir hata var; iş kuyruğa alınmadı. Ayrıntı `detail.issues` içinde | Ön-uçuş panelindeki kırmızı satırları düzeltin |
| `tokenization_preview_required` | LLM şablonunda tokenizasyon önizlemesi onaylanmadı | Önizlemeyi oluşturup **Önizlemeyi onayla** |
| `tokenization_preview_invalid` | Onaydan sonra veri seti, taban model ya da şablon ayarları değişti | Önizlemeyi yeniden oluşturup onaylayın |
| `vram_exceeded` | Tahmini VRAM kapasiteyi aşıyor | Önerilen düzeltmeyi **Uygula**; dizi uzunluğu, batch ya da model küçültün |
| `vram_tight` | Uyarı: tahmin kapasitenin sınırında | Başlatabilirsiniz; OOM riski var |
| `bitsandbytes_unavailable` | CUDA/ROCm olmayan düğümde 4/8-bit ya da 8-bit/paged optimizer | `quantization='none'`, `optim='adamw_torch'` |
| `hf_token_missing` | Kapalı model, indirme token'ı tanımlı değil | Yönetici ya da platform operatörü **Kimlik bilgileri**'ne okuma yetkili token girer |
| `gated_repo_access_denied` | Token var ama kapalı depoya erişim izni yok | Hugging Face'te erişim isteyin; onaydan sonra tekrar deneyin |
| `format_mismatch` | Şablon bu veri formatını kabul etmiyor | Uyumlu formatta veri seti ya da başka şablon seçin |
| `dataset_not_ready` | Veri seti versiyonu henüz **Hazır** değil | Doğrulamanın bitmesini bekleyin ya da hataları düzeltin |
| `model_template_mismatch` | Şablon metin üreten bir model istiyor, seçilen model başka görev için | Causal LM bir taban model seçin |
| `quantization_unsupported` | Model bu quantization ile kataloglanmamış | Panelin listelediği desteklenen değerlerden birini seçin |
| `early_stopping_without_validation` | Erken durdurma açık ama validation bölümü boş | Bölme oranlarını düzeltin ya da sabrı 0 yapın |
| `disk_threshold_exceeded` | Veri diski %85 eşiğini aştı (HTTP 507) | Eski checkpoint, dışa aktarım ya da veri versiyonlarını silin |
| `quota_exceeded` | Projenin aylık GPU-saat ya da depolama kotası aşıldı | Yöneticiden kota artışı isteyin ya da yer açın |
| `egress_model_not_cached` | Ağ çıkışı kapalı ve model paylaşılan önbellekte yok | Modeli önbelleğe indirin ya da ağ çıkışına izin verin |
| `queue_not_empty` | Bilgi: kuyrukta önünüzde iş var | Bir şey yapmanız gerekmez; sıranızı bekler |
| `memory_wait` | Bilgi (çok yuvada): şu an bellek bütçesinde yer yok | Bir şey yapmanız gerekmez; yer açılınca iş başlar |
| `memory_budget_too_small` | Tahmin makinenin iş bütçesini aşıyor (çok yuvada) | Daha küçük model, nicemleme ya da dizi uzunluğu seçin |
| `split_leakage` | Uyarı: eğitim ve değerlendirme bölümleri arasında yakın kopyalar | Kopyaları temizleyip yeni versiyon oluşturun |
| `checkpoint_template_mismatch` | Devam edilecek checkpoint başka bir şablondan | Aynı şablonla devam edin ya da **Önceki bir versiyondan başla** |

### Eğitim işinin başarısızlık nedenleri

| Kod | Ne demek | Ne yapmalı |
|---|---|---|
| `oom` | GPU belleği yetmedi | Otomatik düşürmeyi bekleyin; sonra yukarıdaki OOM adımları |
| `runtime` | Konteyner çalışma zamanı hatasıyla bitti | **Ham çıktı**'daki son istisna satırını okuyun; ayarı düzeltip klonlayın |
| `data_error` | Eğitim betiği veriyi okuyamadı ya da örneklerin çoğunda cevap kesiliyor | Mesajı okuyun: hatalı satırları düzeltin; cevap kesiliyorsa `max_seq_length`'i artırın ya da istemi uzatan alanı eşlemeden çıkarın |
| `non_finite_loss` | Kayıp ya da gradyan NaN oldu; eğitim durduruldu | Önizlemede cevabı kesilen örnek uyarısına bakın; öğrenme oranını düşürün, bf16 kullanın |
| `orphaned` | Worker'ın kalp atışı kesildi | **Checkpoint’ten devam et**; tekrarlarsa Altyapı sayfasına bakın |
| `worker_stopped` | Worker yeniden başlatıldı ya da güncellendi | Son checkpoint'ten devam edin |
| `training_timeout` | İş 24 saatlik süre sınırını aştı (`TRAINING_JOB_TIMEOUT_HOURS`) | Platform son checkpoint'ten kendiliğinden devam eder (`TRAINING_AUTO_RESUME_MAX`, varsayılan 3); devam edilmediyse nedeni sayfada yazar, elle devam edin |
| `queue_lost` | İş kuyruk kaydını iki kez kaybetti | Redis ve GPU worker'ını kontrol edip işi yeniden başlatın |
| `training_launch_failed` | Eğitim konteyneri başlatılamadı | Ham çıktıyı okuyun; imaj, disk ve worker durumunu kontrol edin |
| `post_processing` | Eğitim bitti, sonraki adım (versiyon, rapor, log arşivi) düştü | Ağırlıklar sağlam; eksik versiyonu **Checkpoint’ler** sekmesinden oluşturun |
| `infrastructure` | Altyapı hatası (ör. depolama kimliği alınamadı) | Altyapı sayfasında disk ve düğüm durumunu kontrol edip klonlayın |

### Değerlendirme

| Kod | Ne demek | Ne yapmalı |
|---|---|---|
| `evaluation_requires_real_runner` | DEMO kurulumda değerlendirme koşulamaz | Gerçek bir compute sağlayıcı gerekir |
| `version_without_checkpoint` | Versiyonun ağırlığı yok | Koşuyu yeniden çalıştırın ya da başka versiyon seçin |
| `task_type_not_evaluable` | Bu görev tipi değerlendirme hattında yok | Gömme/yeniden sıralama için Retrieval sayfasını kullanın |
| `split_not_found` | Setin ölçtüğü bölüm veri setinde yok ya da boş | Mevcut bir bölümü ölçen yeni bir set kurun |
| `run_config_not_supported` | Koşu başına ölçüm ayarı gönderildi | Ayarları yeni bir değerlendirme setinin `metric_config`'inde verin |

### Çıkarım oturumları

| Kod | Ne demek | Ne yapmalı |
|---|---|---|
| `inference_not_supported` | DEMO kurulumda oturum açılamaz | NVIDIA'da `local-docker`, Mac'te `local-process` gerekir |
| `inference_memory_cap` | Oturumların toplam bellek payı tavanı aşılıyor | Başka oturumu durdurun ya da **Bellek payı**'nı düşürün |
| `inference_fraction_too_small` | Elle seçilen bellek payı modele yetmiyor | Mesajdaki en küçük payı seçin ya da kaydırıcıya dokunmayın |
| `inference_model_too_large` | Model bu karta oturumda hiç sığmıyor | Daha küçük bir model seçin |
| `inference_memory_reserved` | Açık oturum yüzünden işe yeterli bellek kalmadı | Oturumu durdurun ya da payını düşürün |
| `inference_engine_mismatch` | Model yalnızca vLLM ile sunulabiliyor, bu kurulumun motoru transformers | Modeli NVIDIA kurulumunda açın |
| `inference_engine_unavailable` | İstenen motor bu kurulumda yok (TensorRT-LLM imajı derlenmemiş ya da kurulum Mac) | **Otomatik**'i seçin ya da GPU düğümünde `make build-inference-trtllm` |
| `inference_engine_needs_full_model` | TensorRT-LLM taban + LoRA sunmaz | Versiyonun birleştirilmiş dışa aktarımını alın ya da vLLM seçin |
| `inference_engine_setting_unsupported` | Değiştirilen bir vLLM ayarının TensorRT-LLM'de karşılığı yok | Ayarı varsayılana alın ya da vLLM seçin |
| `inference_model_not_servable` | Seçilen model metin üreten bir model değil | Bir LLM ya da LLM versiyonu seçin |
| `inference_no_merged_export` | **Birleştirilmiş** ağırlık seçildi ama versiyonun tamamlanmış birleştirilmiş dışa aktarımı yok | Versiyondan **Birleştirilmiş safetensors** ya da **vLLM’e hazır** dışa aktarımı alın ya da **Otomatik**'i seçin |
| `inference_weights_not_applicable` | Ağırlık seçimi tam ağırlıklı versiyonda ya da gömme oturumunda istendi | Seçimi **Otomatik** bırakın |
| `inference_not_ready` | Oturum **Hazır** değil (yükleniyor, durdu ya da süresi doldu) | Hazır olmasını bekleyin ya da yeni oturum açın |
| `engine_error` | Motorun kendi hatası; sohbette çoğunlukla bağlam aşımı | **Temizle** ya da **En fazla token**'ı düşürün |
| `inference_unreachable` | API motora ulaşamadı; oturum kapanmış olabilir | Oturumun durumuna bakın |
| `inference_startup_timeout` | Motor 1800 saniyede hazır olmadı | **Motor çıktısı**'nı okuyun; model indirmesi ve bellek |
| `inference_exited` / `inference_crashed` | Motor hazır olmadan ya da çalışırken kapandı | **Motor çıktısı**'ndaki son satırlar nedeni söyler |
| `gated_repo` | Kapalı depo ve tanımlı Hugging Face token'ı yok | Yönetici ya da platform operatörü indirme token'ı girer |
| `inference_session_active` | Açık oturum silinemez | Önce **Durdur**, sonra **Sil** |

### Modeller, onay ve yayın

| Kod | Ne demek | Ne yapmalı |
|---|---|---|
| `invalid_model_status_transition` | Bu durum geçişine izin yok (ör. taslaktan terfi) | Önce **Doğrulandı olarak işaretle** |
| `promote_gate_override_required` | Terfi kapısı takıldı; gerekçe gerekiyor | Nedeni giderin ya da **Geçersiz kılma gerekçesi** yazın |
| `promote_blocked` | Kesin engel (ör. DEMO versiyon) | Gerekçeyle geçilmez; gerçek bir versiyon üretin |
| `two_person_rule` | Projede iki kişi kuralı açık | **Onay iste**; başka biri onaylar |
| `self_approval_forbidden` | Kendi isteğinizi onaylayamaz ya da reddedemezsiniz | Projede `model:approve` yetkisi olan başka biri (**Onaylayıcı**, **Bakımcı**, **Sahip** ya da yönetici) onaylamalı |
| `mock_version_not_allowed` | DEMO versiyonla bu işlem yapılamaz | Gerçek bir sağlayıcıyla eğitin |
| `hf_publish_token_missing` | Hub yayın token'ı tanımlı değil | Yönetici ya da platform operatörü yazma yetkili yayın token'ı girer |
| `dossier_incomplete` | Uyum dosyasında eksik madde var | **Uyum dosyası** sekmesindeki eksikleri tamamlayın |
| `base_license_unknown` | Taban modelin lisansı katalog kaydında yok | Lisansı Hugging Face'teki model sayfasından doğrulayın; kayıt için yöneticinize başvurun |
| `hub_source_not_ready` | Seçilen kaynağın dışa aktarımı yok | Önce ilgili dışa aktarımı tamamlayın |
| `export_already_running` | Aynı versiyon ve hedefte çalışan dışa aktarım var | Bitmesini bekleyin |
| `llama_cpp_not_configured` | GGUF için llama.cpp yolu tanımlı değil (host) | `LLAMA_CPP_DIR` ve `LLAMA_QUANTIZE` tanımlanmalı |
| `target_not_supported_on_host` | Bu hedef Mac'te (`local-process`) koşamaz (ör. vLLM'e hazır) | Hedefi CUDA'lı bir kurulumda çalıştırın |
| `target_requires_causal_lm` | Hedef metin üreten model ister | **Paketli arşiv (zip)** kullanın |

### Silme ve onay metni

| Kod | Ne demek | Ne yapmalı |
|---|---|---|
| `confirmation_mismatch` | Onay için yazılan ad eşleşmiyor | Kaydın adını (checkpoint'te `step-N`) birebir yazın |
| `checkpoint_protected` | Korumalı checkpoint silinemez | Önce **Korumayı kaldır** |
| `checkpoint_best` | Koşunun en iyi checkpoint'i | Bilinçliyseniz **Yine de sil** |
| `checkpoint_in_use` | Checkpoint bir model versiyonunun ağırlığı | Önce o versiyonları arşivleyin |
| `version_in_use` | Veri versiyonu eğitim, set, etiketleme ya da RAG tarafından kullanılıyor | Silmek yerine veri setini arşivleyin |
| `suite_is_gold` | Gold set silinemez | Önce gold işaretini kaldırın |

### Hesap, yetki ve güvenlik

| Kod | Ne demek | Ne yapmalı |
|---|---|---|
| `invalid_credentials` | E-posta ya da parola hatalı | Tekrar deneyin; art arda hata hız sınırına takılır |
| `login_rate_limited` | Çok fazla hatalı deneme (HTTP 429) | `Retry-After` süresi kadar bekleyin |
| `session_revoked` | Oturum kapatıldı (parola değişti, MFA sıfırlandı…) | Yeniden giriş yapın |
| `permission_denied` | Rolünüz bu işleme yetmiyor (HTTP 403) | Eksik yetki `detail.permission` içinde yazar (ör. `model:promote`); rolünüzü proje sahibi ya da yönetici değiştirir |
| `project_archived` | Proje arşivlenmiş; değişiklik yapılamaz (HTTP 409) | Proje sahibi ya da yönetici projeyi arşivden çıkarmalı |
| `api_token_not_allowed` | İşlem API token'ıyla yapılamaz | Arayüzden oturum açarak yapın |
| `api_token_scope_missing` | Token'ın gereken kapsamı yok | Doğru kapsamlı yeni token oluşturun |
| `mfa_code_invalid` | Kod hatalı ya da süresi geçmiş | Cihaz saatinin doğru olduğunu kontrol edip yeni kodu girin |
| `mfa_locked` | 5 hatalı koddan sonra ikinci adım kilitli | 15 dakika bekleyin |
| `mfa_setup_required` | Rolünüz için MFA zorunlu ama kurulu değil | Yeniden giriş yapıp kurulumu tamamlayın |
| `oidc_local_account_exists` | Aynı e-postalı yerel hesap var; SSO ona otomatik bağlanmaz | Yöneticiye başvurun |

## Log okuma ve destek

### Hatayı nerede görürsünüz

- Ön-uçuş paneli: iş başlamadan önceki engeller ve uyarılar, her biri kendi koduyla.
- Başarısız koşu kartı: **Olası neden**, **Ne yapmalı**, **Log: son hata satırları** ve çevrilmeden duran **Ham çıktı** bloğu; altında **Tüm loglar** ve **Klonla ve düzelt**.
- Koşu sayfasının **Loglar** sekmesi: koşunun canlı çıktısı; seviye filtresi ve log içinde arama vardır.
- Dışa aktarım ayrıntısı: **Son loglar** ve **Kullanılan araçlar**.
- Çıkarım oturumu: **Motor** sekmesinde **Motor çıktısı**.

### Logları okumak

1. Önce özet cümleye ve koda bakın; çoğu durumda ne yapılacağı oradadır.
2. Ham çıktıda bir yığın izi varsa asıl neden en alttaki istisna satırıdır; üstündeki satırlar çağrı zinciridir.
3. Loglar sekmesinde seviye filtresiyle yalnızca hata ve uyarıları gösterin; "error", "out of memory" gibi kelimelerle arayın.
4. Bir ayarın adı geçiyorsa (bir metrik ya da alan adı) koşuyu klonlayıp o ayarı değiştirin.

> **Teknik ayrıntı:** Sunucu taraflı loglar yöneticinin işidir: `make logs` bütün servisleri, `docker logs -f akort-api-1` yalnızca API'yi izler. Mac'te worker'lar host üzerinde koştuğu için çıktıları `make worker-host` komutunun çalıştığı terminaldedir. Her API yanıtı `X-Request-ID` başlığı taşır; aynı kimlik sunucu logunda da geçer.

### Destek isterken ne paylaşmalı

- Adres: koşu, değerlendirme ya da oturum sayfasının adresi; iş kimliği adresin içindedir (ör. `/app/runs/<iş-kimliği>`).
- Kod ve mesaj: ekrandaki hata metni ve kodu; API kullanıyorsanız yanıttaki `request_id`.
- Ham çıktının son satırları: yığın izinin en alt kısmı yeterlidir.
- Bağlam: şablon, taban model, veri seti versiyonu, değiştirdiğiniz ayarlar ve ön-uçuşun ne dediği; kurulum türü (**Ayarlar → Sistem → Compute sağlayıcı**).
- Rapor: koşu sayfasındaki **Rapor** sekmesinden **Markdown indir** ya da **Konfigürasyon** sekmesinden **Reprodüksiyon paketi**; çıkarım için **Rapor (zip)**. Bu paketler sır içermez.

> **Dikkat:** Raporlar ve paketler yapılandırmanızı içerir; sistem istemi ve örnek istemler gibi alanlar iş bilgisi taşıyabilir. Paylaşmadan önce gözden geçirin.

### Asla paylaşmayın

- Parolanız, MFA kodları ve kurtarma kodları.
- API token'ları (`akt_` ile başlar), Hugging Face (`hf_`) ve Kaggle token'ları.
- `.env` dosyasının içeriği (`SECRET_KEY`, `MINIO_ROOT_PASSWORD`, veritabanı parolası).
- Süreli indirme bağlantıları: bağlantıyı alan herkes süre dolana kadar dosyayı indirebilir.
- Kısıtlı ya da Gizli sınıflı veri setlerinden satırlar ve kişisel veri.

> **Not:** Platform sırları arayüzde göstermez: **Arkada gerçekte ne çalışıyor** panelinde ortam değişkenlerinin yalnızca adı görünür, kayıtlı token'lar maskelenir. Risk, terminal çıktısını ya da yapılandırma dosyalarını kopyalarken ortaya çıkar.

## Kontrol listesi

- Hata kodunu okudunuz ve bu bölümdeki tablodan anlamına baktınız.
- Başarısız işte **Ham çıktı**'nın en alt istisna satırını buldunuz.
- Kuyrukta bekleyen işte önce [Altyapı](/app/infrastructure) sayfasına baktınız.
- Kapalı modelde token'ın ve Hugging Face erişim onayının aynı hesaba ait olduğunu doğruladınız.
- Destek isterken adres, kod, `request_id` ve rapor paylaştınız; hiçbir sır paylaşmadınız.
