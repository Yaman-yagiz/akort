# Modeller, registry, dışa aktarım ve yayın

Eğitim bittikten sonra ağırlıklar bir **model versiyonu** olarak kayda geçer; versiyon doğrulanır, kapılardan geçerek terfi eder, ihtiyaç duyulan biçimde dışa aktarılır ve gerekirse Hugging Face Hub'a yayınlanır. Bu bölüm versiyon durumlarını, terfi kapılarını (gold set ve uyum dosyası), iki kişi onayını, model kartını, hangi dışa aktarım hedefinin ne zaman kullanılacağını, LoRA birleştirmeyi, GGUF quantization seviyelerini, Hub yayınının kurallarını ve indirilen dosyaların nasıl doğrulanacağını anlatır.

## Model ve model versiyonu

- **Model** (ince ayarlı model): bir projeye ait, adı olan bir kayıttır. Taban modeli, görev tipini ve modaliteyi taşır. Ağırlık içermez; versiyonların çatısıdır.
- **Model versiyonu**: bir modelin numaralı (v1, v2, …) bir sürümüdür. Tamamlanmış bir eğitim koşusuna ve o koşunun bir **checkpoint**'ine bağlıdır. Oluşturulduğu andaki eğitim metriklerinin bir kopyasını, durumunu, notlarını ve DEMO olup olmadığını saklar.

Versiyonun "ağırlığı" kaynak checkpoint'tir. Değerlendirme, çıkarım oturumu, dışa aktarım ve yayın hep bu checkpoint'i kullanır; checkpoint silinmişse bu işlemler yapılamaz.

> **Not:** Model kayıtları ve terfi akışı platformun kendi veritabanında tutulur; MLflow yalnızca deney takibi için kullanılır, MLflow Model Registry kullanılmaz.

### Versiyon nasıl oluşur

İki yol vardır:

1. Otomatik: [Yeni eğitim](/app/runs/new) formunda **Üretilecek model adı** alanını doldurduysanız, eğitim başarıyla bittiğinde en iyi checkpoint'ten **Taslak** durumunda bir versiyon kendiliğinden oluşur. Alan boş bırakılırsa versiyon oluşturulmaz. Hiperparametre taramalarında her denemenin versiyonu tarama formundaki model adıyla (boşsa tarama adıyla) kaydedilir.
2. Elle: eğitimin sayfasındaki **Versiyon oluştur** düğmesiyle. Pencerede **Mevcut model** ya da **Yeni model** seçilir, **Kaynak checkpoint** listesinden bir checkpoint (en iyisi işaretlidir) ve isteğe bağlı **Notlar** girilir. Model ile koşu aynı projede olmalıdır; silinmiş bir checkpoint'ten versiyon oluşturulamaz.

Elle yol, en iyi checkpoint yerine başka bir adımı (ör. aşırı uyum başlamadan önceki checkpoint'i) kayda geçirmek için kullanışlıdır.

### Nerede görülür

- [Modeller](/app/models): modeller ve versiyonları. Üstteki görünüm seçicide **Model bazında** ve **Tüm versiyonlar** vardır.
- [Registry](/app/registry) (**Tüm versiyonlar** görünümü): projedeki bütün versiyonlar; **Durum** filtresi ve **DEMO versiyonları göster** anahtarı.
- **Model versiyonu** sayfası (`/app/models/versions/<id>`): sekmeler **Detay**, **Değerlendirmeler**, **Dosyalar**, **Dışa Aktarımlar**, **Model kartı**, **Uyum dosyası**. Sağdaki **Yayına hazırlık** listesi terfi için neyin tamam, neyin eksik olduğunu gösterir.

## Versiyon durumları ve yaşam döngüsü

| Kod | Arayüzde | Anlamı |
|---|---|---|
| `draft` | **Taslak** | Yeni oluştu; henüz incelenmedi |
| `validated` | **Doğrulandı** | Bir insan sonuçları inceledi ve terfiye aday olarak işaretledi |
| `promoted` | **Yayında** | Modelin geçerli, onaylı versiyonu. Bir modelde aynı anda yalnızca bir versiyon bu durumdadır |
| `archived` | **Arşivlendi** | Artık kullanılmıyor |

> **Dikkat:** Arayüzdeki **Yayında** etiketi `promoted` (terfi edilmiş) durumudur; Hugging Face Hub'a yayınlanmış olmak anlamına gelmez. Hub yayını ayrı bir dışa aktarım işidir (bkz. [Hugging Face Hub'a yayın](/app/docs/modeller#hugging-face-hub-a-yayin)).

İzin verilen geçişler:

| Şu andaki durum | Gidebileceği durumlar |
|---|---|
| Taslak | Doğrulandı, Arşivlendi |
| Doğrulandı | Yayında (kapılarla), Taslak, Arşivlendi |
| Yayında | Arşivlendi |
| Arşivlendi | Taslak |

Başka bir geçiş `invalid_model_status_transition` ile reddedilir. Taslak bir versiyon doğrudan terfi edemez: önce **Doğrulandı olarak işaretle** düğmesiyle doğrulanır. Doğrulama bir kapıdan geçmez; değerlendirmeyi inceledikten sonra verdiğiniz bir karardır.

Bir versiyon terfi ettiğinde, aynı modelin o ana kadar **Yayında** olan versiyonu kendiliğinden **Arşivlendi** olur.

### Elle arşivleme ve arşivden çıkarma

Versiyon sayfasının başlığındaki **Arşivle** düğmesi versiyonu arşivler (`model:delete`: Bakımcı, Sahip ya da yönetici). Arşivleme hiçbir şeyi silmez:

- Ağırlıklar, checkpoint'ler, ölçümler ve model kartı yerinde kalır.
- Versiyon listelerde **Arşivlendi** rozetiyle görünmeye devam eder.
- Değerlendirme başlatma ve çıkarım oturumu açma pencerelerinde sunulmaz; terfi edilemez.

**Yayında** olan bir versiyonu arşivlemeden önce pencere uyarır: arşivlenirse modelin yayındaki versiyonu kalmaz. Arşivlenmiş versiyonun sayfasında **Arşivden çıkar** düğmesi onu **Taslak**'a geri alır. Her iki işlem de denetim kaydına yazılır. API'de aynı iş durum ucuyla yapılır (`POST /api/v1/model-versions/{id}/status`, gövde `{"status": "archived"}` ya da `{"status": "draft"}`).

### Versiyonu silme

Versiyon sayfasının başlığındaki **Sil** düğmesi versiyonu kalıcı olarak siler (`model:delete`, arşivlemedeki gibi; temizlik olduğu için arşivlenmiş projede de çalışır). Onaylamak için versiyonun tam adını yazarsınız, örneğin `log-siniflandirici v2`. Versiyon kaydı ve model kartı silinir; silme denetim kaydına `model_version.delete` olarak yazılır. Ağırlıklar silinmez: eğitimin checkpoint'ine aittir. Versiyonu kalmayan eğitimi kendi sayfasından silebilirsiniz; checkpoint'leri ve depodaki dosyaları da onunla gider (bkz. [Eğitimi silme](/app/docs/egitim-nasil-calisir#egitimi-silme)).

Şu durumlarda versiyon silinmez ve pencere nedenini söyler:

- **Yayında** ise (`version_promoted`): önce arşivleyin;
- ondan dışa aktarım yapılmışsa (`version_has_exports`): onları **Dışa Aktarımlar** sayfasından silin;
- değerlendirilmişse (`version_has_evaluations`): sonuçlar, değerlendirme seti silinince gider;
- ağırlıklarından eğitim başlamışsa (`version_has_derived_trainings`): o eğitimler nereden başladıklarını kaybederdi;
- bir RAG indeksi onunla gömme yapıyorsa (`version_used_by_rag`): indeksi içeren korpusu silin;
- bekleyen bir onay isteği varsa (`version_approval_pending`).

Versiyonu kullanmış çıkarım oturumları ve RAG ölçümleri kaydettikleri kaynağı korur. Silinen versiyonun numarası yeniden verilmez: v2 silinirse sonraki versiyon v3 olur. API'de: `POST /api/v1/model-versions/{id}/delete`, gövde `{"confirm_name": "<model adı> v<numara>"}`.

## Terfi (promote) ve kapılar

Doğrulanmış bir versiyonda **Promote et** düğmesi **Promote kapısı** penceresini açar (`model:promote`: Bakımcı, Sahip ya da yönetici; düğme yalnızca bu yetkiyle görünür). Pencere iki kapıyı birlikte değerlendirir ve sonucu üç tondan biriyle söyler:

- **Promote edilebilir:** kapılar geçiyor.
- **Gerekçeyle promote edilebilir:** bir kapı takıldı ama yazılı gerekçeyle geçilebilir.
- **Promote engellendi:** gerekçeyle bile geçilemez.

### Gold set kapısı

**Gold set**, projede "altın standart" olarak işaretlenmiş tek değerlendirme setidir (bir projede en fazla bir tane). Kapı şu soruyu sorar: *bu versiyon, şu an yayındaki versiyondan gold sette daha mı iyi?* Gold set'i tanımlamak ve değerlendirme koşmak için [Değerlendirme](/app/docs/degerlendirme) bölümüne bakın.

Kapı, adayın ve yayındaki versiyonun gold set üzerindeki en son tamamlanmış değerlendirmesini alır ve setin birincil metriğini (setin ayarında belirtilen; yoksa sonuçtan çıkarılan) karşılaştırır. "Daha iyi"nin yönü metriğe göre belirlenir: doğrulukta büyük, kayıpta ya da WER'de küçük değer iyidir.

| Durum | Sonuç |
|---|---|
| Projede gold set yok | Geçer; kapı uygulanmaz (ölçüm yapılmadan geçildiği **Yayına hazırlık** listesinde yazar) |
| Aday gold sette değerlendirilmemiş | Gerekçe ister |
| Modelin yayında versiyonu yok | Geçer (ilk terfi) |
| Yayındaki versiyonun gold sonucu yok | Geçer; karşılaştırma yapılamadı |
| Aday ile yayındaki versiyon farklı hassasiyetle ölçülmüş (`precision_mismatch`, yalnızca `llm-sft`; ör. biri 4-bit, biri bf16 tabanla ya da yayındakinin hassasiyeti kayıtlı değil) | Gerekçe ister; karşılaştırma geçersiz sayılır. Yayındaki versiyonu gold sette yeniden değerlendirin |
| Birincil metrik iki tarafta karşılaştırılamıyor | Geçer; kapı uygulanmaz |
| Aday daha iyi | Geçer. Fark ölçüm belirsizliğinden küçükse bu ayrıca yazılır |
| Değerler birebir aynı | Gerekçe ister (daha iyi olduğu gösterilmedi) |
| Fark ölçüm belirsizliğinin altında | Gerekçe ister |
| Aday daha kötü | Gerekçe ister |
| DEMO (mock) versiyon | Kesin engel |

Kapı yalnızca iki sayıyı karşılaştırmaz, farkın gerçek mi yoksa gürültü mü olduğunu da söyler:

- İki versiyon aynı gold set örneklerini cevapladığı için kapı, örnek bazındaki (eşleştirilmiş) farkın, yani aday eksi yayındakinin, %95 aralığını hesaplar. Aralık sıfırı içeriyorsa fark gürültü sayılır. Terfi penceresi bu aralığı **Eşleştirilmiş fark (%95)** satırında gösterir.
- Eşleştirilmiş sonuç yapılamıyorsa (ROUGE-L ya da WER gibi örnek bazında puanı olmayan bir metrik, ya da eşleştirilemeyen tahmin dosyaları) eski işaretler karar verir: güven aralıklarının örtüşmesi ya da farkın en küçük saptanabilir farkın (*minimum detectable difference*) altında kalması.

Örneğin 51 örneklik bir gold sette yüzde 5'lik bir fark gürültüden ayrılamayabilir. Aday daha iyiyse terfi yine serbesttir ama kapı "fark ölçüm belirsizliğinden küçük" notunu ekler; aday daha kötü, eşit ya da farkı gürültü düzeyinde ve iyileşme gösterilemiyorsa terfi gerekçe ister. Pencere aday ile yayındaki versiyonu metrik metrik bir tabloda gösterir; ikisinde de ölçüldüyse **gecikme** farkı (p50, p95, ortalama) da tablodadır: kalite artarken gecikme de artmış olabilir.

### Kanıt kapısı: uyum dosyası

İkinci kapı, versiyonun nasıl üretildiğinin belgelenip belgelenmediğini denetler. Versiyon sayfasındaki **Uyum dosyası** sekmesi (teknik dosya), AB Yapay Zekâ Yasası Ek XI'in yapısını izleyen 15 madde içerir ve her madde beş durumdan birindedir:

| Durum | Anlamı |
|---|---|
| **ölçüldü** | Platform kendisi ölçtü (hesaplama miktarı, süre, veri hash'leri, metrikler) |
| **beyan** | Bir insan beyan etti (lisans, amaçlanan kullanım) |
| **dayandırıldı** | Doğrudan ölçülemedi; yönetmeliğin izin verdiği başka bir ölçüme dayandırıldı. Örneğin Apple MPS güç ölçmez; enerji maddesi uydurulmuş bir kWh yerine hesaplama miktarına işaret eder |
| **eksik** | Gerekli ama yok: kapı geçmez |
| **kapsam dışı** | Platformun kapsamında değil, gerekçesi yazılı (çekişmeli test ve sistem mimarisi maddeleri) |

Eksik maddeler varsa terfi engellenir ve pencerede maddeler adıyla, tamamlanacakları yere bağlantıyla listelenir. Sık görülen eksikler:

| Eksik | Nerede tamamlanır |
|---|---|
| Model beyanları: **Amaçlanan kullanım**, **Kabul edilebilir kullanım politikası** (zorunlu); **Bilinen sınırlar**, **İletişim** (isteğe bağlı) | **Uyum dosyası** sekmesindeki **Model beyanları** formu |
| Veri seti datasheet'inde yanıtsız sorular | Veri setinin datasheet'i ([Veri setleri ve etiketleme](/app/docs/veri)) |
| Taban modelin ya da veri setinin lisansı kayıtlı değil | Katalog / veri seti kaydı |
| Veri setinde train/eval sızıntı taraması yapılmamış | Veri setinin sayfası |
| Kanıt satırı tam olan bir değerlendirme yok | Versiyonu bir sette değerlendirin ([Değerlendirme](/app/docs/degerlendirme)) |
| Taban modelin parametre sayısı kayıtlı değil | Taban model kataloğu |

**Uyum dosyası** sekmesinde dosya **Markdown indir** ile indirilebilir; kimin indirdiği denetim kaydına geçer. Sekmenin altında **Terfi kaydı** durur. Dosya Ek XI'in yapısını izler ve kanıtları gösterir; hukuki bir uygunluk değerlendirmesi değildir.

> **Not:** Kanıt kapısı terfide gerekçeyle geçilebilir, Hub yayınında geçilemez: ağırlıklar bir kez dışarı çıktıktan sonra dosyayı tamamlamanın anlamı kalmaz.

### Gerekçeyle geçme (override)

Kapı gerekçe istiyorsa pencerede **Geçersiz kılma gerekçesi** alanı çıkar (en fazla 1000 karakter). Gerekçe yazmadan **Promote et**'e basarsanız alan işaretlenir ve odak ona gider. Gerekçe:

- denetim kaydına sıradan terfiden ayrı bir işlem olarak (**Zorlamalı terfi**, `model_version.promote_override`) yazılır,
- uyum dosyasının **Terfi kaydı**'na düşer.

İki kapı birden takıldıysa iki neden birlikte yazılır; gerekçe yazan kişi hangi eksiği atladığını görerek karar verir. Terfi kapıda durdurulduğunda (kesin engel ya da gerekçesiz deneme) `gate.blocked` webhook olayı gönderilir.

> **İpucu:** Gerekçe, sonradan okuyacak birine *neden* bu riski aldığınızı anlatmalı: "Gold sette fark gürültü düzeyinde ama yeni versiyon gecikmede %30 daha iyi; üretim gecikme sınırı nedeniyle terfi ediyoruz." gibi.

### İki kişi kuralı ve onaylar

Yönetici bir proje için **İki kişi kuralı**'nı açabilir ([Projeler](/app/projects) sayfasında projenin **Yönetişim** penceresi). Kural açıkken **terfi** ve **Hub yayını** doğrudan yapılmaz; isteyen kişiden başka birinin onayını bekler.

1. Versiyon sayfasında düğme **Promote et** yerine **Onay iste** olur. Kapı gerekçe istiyorsa gerekçe **istekte** yazılır ve onaylayana gösterilir.
2. İstek oluşturulurken kapı denetlenir: kesin engeli olan (ör. DEMO versiyon, taslak durum, Hub yayınında eksik uyum dosyası) bir istek **oluşturulmaz**; onaylayan kişi yürütülemeyecek bir işle karşılaşmaz. Aynı işlem için ikinci bir bekleyen istek açılamaz.
3. İstek [Onaylar](/app/approvals) sayfasına düşer (kenar çubuğunda **Yönetim** bölümü).
4. Projede `model:approve` yetkisi olan, isteyenden başka biri (**Onaylayıcı**, **Bakımcı**, **Sahip** ya da yönetici) **Onayla ve yürüt** der. Hub yayınını onaylamak ayrıca `export:publish` ister (**Bakımcı**, **Sahip**, yönetici); **Onaylayıcı** yayın isteğini yalnızca reddedebilir. Kapı onay anında yeniden değerlendirilir: arada dosya eksildiyse ya da daha iyi bir versiyon terfi ettiyse istek **Başarısız** kapanır ve nedeni yazılır.
5. Onaylanan terfi hemen yürütülür; onaylanan Hub yayını dışa aktarım kuyruğuna alınır.

Kurallar: kendi isteğinizi onaylayamaz ya da reddedemezsiniz (yalnızca **İsteği iptal et** diyebilirsiniz); **Reddet** için not zorunludur; onay API token'ıyla verilemez. İstek durumları: **Bekliyor**, **Yürütüldü**, **Reddedildi**, **İptal edildi**, **Başarısız**.

### DEMO (mock) versiyonlar

Demo kurulumunda (`mock` sağlayıcı) eğitim gerçekten koşmaz; arayüzü denemek için sahte metrikler üretilir ve gerçek ağırlık yoktur. Bu koşulardan doğan versiyonlar **DEMO** rozetiyle işaretlenir ve:

- **promote edilemez** (gerekçeyle bile): sahte bir sonucun "yayında" olarak kayda girmesi engellenir,
- dışa aktarılamaz ve Hub'a yayınlanamaz,
- çıkarım oturumu seçicisinde listelenmez,
- **Registry**'de varsayılan olarak **gösterilir** (**DEMO versiyonları göster** kutusu açık gelir; API'de `include_mock` varsayılanı `true`); gizlemek için kutuyu kapatın.

Versiyon sayfasında DEMO versiyon için değerlendirme, dışa aktarım ve yayın düğmeleri gösterilmez.

## Model kartı

**Model kartı** sekmesi, versiyonun otomatik üretilmiş kartını gösterir. Kart iki yerde kullanılır: arayüzde ve Hub yayınında deponun `README.md` dosyası olarak. Bu yüzden Hugging Face kart biçimindedir: YAML ön bilgisi (lisans, taban model, etiketler, değerlendirildiyse `model-index`) ve İngilizce gövde (Hub'ın ortak dili).

Kartta yer alan bölümler: model ayrıntıları, kullanım örneği, eğitim yöntemi ve hiperparametreler, eğitim sırasında ölçülenler ve kütüphane sürümleri, değerlendirme sonuçları, eğitim verisi, sınırlar ve amaçlanan kullanım, ölçülmüş hata kipleri, ölçülmeyenler, mevcut dışa aktarım biçimleri ve lisans.

Karta yalnızca gerçekten ölçülmüş ya da kayıtlı değerler yazılır; bilinmeyen alan "bilinmiyor" olarak işaretlenir. Değerlendirilmemiş bir model için `model-index` bölümü hiç üretilmez; boş bir metrik listesi Hub'da "değerlendirilmiş" gibi görünürdü.

Kart her görüntülemede ve her dışa aktarımda güncel kayıtlardan yeniden üretilir; yeni bir değerlendirme ya da dışa aktarım karta kendiliğinden yansır. Yazma yetkiniz varsa sekmedeki **Kartı düzenle** düğmesi metni otomatik kartla açar; **Kartı kaydet** düzenlemeyi saklar, **Otomatik karta dön** düzenlemeyi kaldırır. Sekme başlığının altında kartın **Otomatik üretilen** mi **Düzenlenmiş** mi olduğu yazar. API ucu: `PUT /api/v1/model-versions/{id}/card` (`edited_markdown`; boş metin otomatik karta döner).

> **Dikkat:** Düzenlenmiş bir kart kaydedildiyse, gösterilen ve yayına giden kart o düzenlenmiş metindir; sonradan eklenen değerlendirmeler ya da dışa aktarımlar karta kendiliğinden yansımaz.

Kart, Hub yayınında `README.md` olur ve **Paketli arşiv (zip)** içinde `MODEL_CARD.md` olarak taşınır: lisans ve kısıtlar ağırlıklardan ayrılmaz.

## Dışa aktarım

Platform üretim servisi sunmaz; model **dışa aktarılır ve indirilir**. Dışa aktarım ayrı bir iştir: kuyruğa girer, kendi konteynerinde (Mac'te host üzerinde bir süreç olarak) koşar ve API'yi bekletmez. Versiyon sayfasında **Dışa aktarım başlat** düğmesi **Hedef** seçtiğiniz pencereyi açar; işler [Dışa Aktarımlar](/app/exports) sayfasında listelenir. Hugging Face Hub bu listede yoktur: depo, kaynak ve görünürlük sorulduğu için versiyon sayfasındaki **Hugging Face Hub’a yayınla** penceresinden başlatılır.

### Hedefler

| Hedef (arayüz) | Kod | Ne üretir | Ne ister | GPU kuyruğu | Mac'te |
|---|---|---|---|---|---|
| **Yalnızca adapter** | `adapter-only` | LoRA ağırlıkları, `adapter_config.json`, `README.md`, `LICENSE_NOTICE.txt` | LoRA adaptörü | Hayır | Evet |
| **Birleştirilmiş safetensors** | `merged-safetensors` | Adaptörü taban modele birleştirilmiş tam model: safetensors, tokenizer, `config.json`, `generation_config.json` | LoRA, metin üreten model | Evet | Evet |
| **GGUF (llama.cpp)** | `gguf` | Seçilen her quantization için ayrı bir `.gguf` dosyası | LoRA, metin üreten model, llama.cpp | Hayır | Evet (llama.cpp yolu bildirilmeli) |
| **vLLM’e hazır** | `vllm-ready` | Birleştirilmiş model + vLLM ile yüklenebilirlik doğrulaması | LoRA, metin üreten model, CUDA | Evet | Hayır |
| **Ollama Modelfile** | `ollama-modelfile` | GGUF dosyası + `Modelfile` | GGUF ile aynı | Hayır | Evet (llama.cpp yolu bildirilmeli) |
| **Paketli arşiv (zip)** | `bundle-zip` | Ağırlıklar, model kartı, metrikler, eğitim ayarı ve sha256 listesi tek zip'te | Yalnızca bir checkpoint (her şablon) | Hayır | Evet |
| **Hugging Face Hub** | `huggingface-hub` | Hub deposuna yükleme | Bkz. [Hugging Face Hub'a yayın](/app/docs/modeller#hugging-face-hub-a-yayin) | Hayır | Evet |

"GPU kuyruğu" sütunu birleştirme ve vLLM yüklemesi gibi bellek isteyen adımları gösterir; detayda **GPU kuyruğunu kullanır** olarak yazar. DGX Spark gibi birleşik bellekli kurulumlarda bütün konteyner işleri zaten tek GPU kuyruğundan geçer.

**vLLM’e hazır** doğrulaması, modeli çıkarım oturumuyla aynı motorda açar ve onunla aynı host RAM'i (~3.200 MB) ister. Otomatik sınır (boş bellek eksi 1,5 GB) bunun altındaysa konteyner hiç başlatılmaz. İş `launch_failed` ile kapanır; metin gereken ve verilebilecek belleği söyler. Masaüstü açık bir iş istasyonunda diğer uygulamaları kapatıp yeniden deneyin. Bu ön kontrol sayesinde iş, yarı yolda nedeni belirsiz bir "bellek yetersiz (OOM)" hatasıyla düşmez.

Tablodaki ilk beş hedef, LoRA adaptörü olan ve metin üreten (causal LM) bir model ister; dönüştürme betikleri modeli `AutoModelForCausalLM` ile yükler. Tam model üreten şablonlardan (sınıflandırıcı, embedding, görüntü ya da ses modelleri, tam ince ayar) gelen bir versiyon için bu hedefler oluşturma anında reddedilir:

- `target_requires_adapter`: hedef LoRA adaptörü ister, şablon tam model üretir.
- `target_requires_causal_lm`: hedef metin üreten model ister, şablon başka bir görev tipi üretir.

Bu modeller için **Paketli arşiv (zip)** her zaman çalışır; dosyaları **Dosyalar** sekmesinden tek tek de indirebilirsiniz. Şablonların ne ürettiği için [Eğitim şablonları](/app/docs/sablonlar) bölümüne bakın.

Oluşturma anında ayrıca şunlar denetlenir: versiyon DEMO değil, kaynak checkpoint var ve silinmemiş, aynı versiyon için aynı hedefte çalışan başka bir iş yok (`export_already_running`), hedef bu kurulumda koşabiliyor (`target_not_supported_on_host`). Ağ çıkışı kapalı bir kurulumda taban modeli yükleyen hedefler, model yerel önbellekte yoksa kuyruğa alınmaz.

### LoRA adaptörünü birleştirmek (merge) ne demek

LoRA eğitimi taban modelin ağırlıklarını değiştirmez; bazı katmanların yanına iki küçük matris (A ve B) ekler ve yalnızca onları eğitir. Çıkarımda bir katmanın etkin ağırlığı şudur:

```
W' = W + (lora_alpha / r) × B × A
W: taban ağırlık (d × k)   B: d × r   A: r × k   r: LoRA rank'ı
```

**Birleştirme**, bu toplamı bir kez hesaplayıp sonucu (`W'`) taban modelin yerine yazmaktır. Platform bunu PEFT'in `merge_and_unload()` işleviyle yapar.

| | Yalnızca adapter | Birleştirilmiş model |
|---|---|---|
| Boyut | Küçük (rank'a göre genelde onlarca–yüzlerce MB) | Taban modelin tam boyutu |
| Kullanmak için | Taban model + PEFT kütüphanesi gerekir | Standart bir model gibi yüklenir; PEFT gerekmez |
| Çok görev | Aynı taban üzerinde birden çok adaptör tutulabilir | Her görev için tam bir kopya |
| Çıkarım hızı | Adaptör hesabı ek yük getirebilir | Ek yük yok |
| Geri dönüş | Adaptör ayrı durur | Birleştirme geri alınamaz; ama kaynak checkpoint platformda kalır |

Ne zaman hangisi: aynı taban modeli zaten kullanan bir ortama göndereceksiniz ya da birden çok görev adaptörü tutacaksanız **Yalnızca adapter**; modeli PEFT bilmeyen bir araçta (llama.cpp, Ollama, standart bir transformers betiği) kullanacaksanız ya da GGUF'a çevirecekseniz birleştirilmiş model.

> **Not:** Genel bilgi olarak, 4-bit quantize edilmiş bir taban üzerinde (QLoRA) eğitilen adaptör, 16 bitlik tabana birleştirildiğinde eğitimdekiyle birebir aynı sayıları üretmez; fark genelde küçüktür. Kalite kritikse birleştirilmiş modeli de değerlendirin. Eğitim sırasındaki quantization ile dışa aktarım quantization'ı ayrı şeylerdir: ilki ağırlıkların eğitimde belleğe nasıl yükleneceğini, ikincisi eğitimden sonra üretilen dosyanın biçimini belirler (bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri)).

### Yalnızca adapter

Checkpoint'teki teslim edilebilir dosyalar kopyalanır. Eğitim durumu dosyaları (`optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`, `training_args.bin`) ve platform içi manifest dosyaları pakete girmez: checkpoint'ten eğitime devam etmek için gereklidirler, teslim edilen pakette işleri yoktur ve `optimizer.pt` tek başına ağırlıklardan büyük olabilir. Checkpoint'te `adapter_config.json` yoksa iş başarısız olur. `README.md` ve `LICENSE_NOTICE.txt` taban modelin lisansını taşır.

### Birleştirilmiş safetensors

Taban model yüklenir, adaptör birleştirilir ve sonuç safetensors biçiminde kaydedilir; tokenizer ve `generation_config.json` da eklenir. Çıktı eksiksiz değilse (config, generation_config, safetensors ya da tokenizer dosyası yoksa) iş başarısız olur. Veri tipi API'den `dtype` ile seçilebilir (`bfloat16` ya da `float16`); arayüzden başlatılan işte varsayılan `bfloat16`'dır. GPU kuyruğunda koşar.

Ne zaman: modeli transformers, vLLM ya da TGI gibi standart araçlarla kullanacaksanız; Hub'a tam model yayınlayacaksanız (Hub yayınının **Birleştirilmiş tam model** kaynağı bu hedefin çıktısıdır). Bu versiyondan açılan çıkarım oturumu da varsayılan olarak bu çıktıyı sunar: LoRA çalışırken uygulanmadığı için eşzamanlı isteklerde daha hızlıdır ([Ağırlıklar: birleştirilmiş model ya da adaptör](/app/docs/cikarim#agirliklar-birlestirilmis-model-ya-da-adaptor)).

### GGUF ve quantization seviyeleri

GGUF, llama.cpp ekosisteminin tek dosyalık model biçimidir: ağırlıklar, tokenizer ve meta veri aynı dosyadadır. llama.cpp, Ollama ve benzeri araçlar CPU'da ve Apple Silicon'da bu biçimle çalışır.

Platformdaki adımlar:

1. Taban model CPU'da `float16` olarak yüklenir, adaptör birleştirilir.
2. llama.cpp'nin `convert_hf_to_gguf.py` betiğiyle F16 bir GGUF üretilir.
3. Seçilen her quantization için `llama-quantize` çalıştırılır; her biri ayrı bir çıktı (artifact) olarak kaydedilir.

Desteklenen seviyeler (arayüzde **Quantization seçenekleri**; varsayılan `Q4_K_M`):

| Seviye | Ağırlık başına bit (yaklaşık) | Kalite | Ne zaman |
|---|---|---|---|
| `F16` | 16 | Kayıpsız | Referans; başka araçlarla kendiniz quantize edecekseniz |
| `Q8_0` | 8,5 | Neredeyse kayıpsız | Kalite öncelikli, bellek yeterli |
| `Q5_K_M` | 5,67 | Yüksek | Kalite/boyut dengesinde üst seçenek |
| `Q4_K_M` | 4,83 | Yüksek | En yaygın seçim: kalite/boyut dengesi |

Bit değerleri platformun quantization kataloğundan gelir (llama.cpp'nin yayımladığı ölçümler). Kabaca dosya boyutu:

```
boyut ≈ parametre sayısı × ağırlık başına bit / 8
7 milyar parametre:  F16 ≈ 14 GB · Q8_0 ≈ 7,4 GB · Q5_K_M ≈ 5,0 GB · Q4_K_M ≈ 4,2 GB
```

Gerçek boyut, bazı tensörler farklı hassasiyette tutulduğu için bundan biraz sapar.

> **Teknik ayrıntı:** `Q8_0` ağırlıkları 32'lik bloklar halinde 8 bitlik tam sayılara çevirir ve her blok için 16 bitlik bir ölçek saklar: `(32 × 8 + 16) / 32 = 8,5` bit/ağırlık. "K" ailesi (K-quants) blokları alt bloklara bölüp ölçekleri de quantize eder; `_M` (medium) sürümleri hassasiyete daha duyarlı bazı tensörleri bir üst seviyede tutar. Bu yüzden `Q4_K_M`'nin etkin bit sayısı 4 değil 4,83'tür.

Eğitilmiş bir versiyonun dışa aktarımında arayüz bir işte tek seviye seçtirir; API (`config.quantizations`) ve **Taban modelden GGUF** penceresi tek işte birden çok türe izin verir. İmatrix ve kalite ölçümü de API'de eğitilmiş versiyonlar için kullanılabilir. Her GGUF çıktısının boyutu, sha256'sı ve onu üreten llama.cpp sürümü (`llama_cpp_commit`) kaydedilir.

Konteyner yolunda llama.cpp imajla gelir. Mac'te (`local-process`) ise llama.cpp'nin nerede olduğunu `.env`'de bildirmeniz gerekir; bildirilmemişse iş kuyruğa alınmadan `llama_cpp_not_configured` ile reddedilir:

```bash
brew install llama.cpp                            # llama-quantize
git clone https://github.com/ggml-org/llama.cpp   # convert_hf_to_gguf.py
```

```
LLAMA_CPP_DIR=/Users/<siz>/llama.cpp
LLAMA_QUANTIZE=/opt/homebrew/bin/llama-quantize
```

`LLAMA_CPP_DIR` kaynak deposunu göstermelidir; dönüştürücü betik oradadır.

### Taban modelden GGUF (eğitimsiz)

Katalogdaki bir dil modelini eğitmeden GGUF serisine çevirmek için [Dışa Aktarımlar](/app/exports) sayfasındaki **Taban modelden GGUF** düğmesini kullanın. Açık bir modelin kendi GGUF serisini yayınlamak ya da bir modeli llama.cpp ve Ollama ile denemek için uygundur. İş, üst çubukta seçili projede kaydedilir. Kalibrasyon ve değerlendirme veri setleri de o projeden seçilir.

Adımlar:

1. Model Hugging Face'ten indirilir (kapılı modellerde indirme token'ı kullanılır) ya da yerel klasörden okunur. Ağırlıklar paylaşılan HF önbelleğine iner.
2. `convert_hf_to_gguf.py` ile **BF16** bir referans GGUF üretilir; F16 da seçilebilir. Açık modellerin çoğu BF16 yayınlanır.
3. İstenirse **önem matrisi (imatrix)** hesaplanır. Seçilen veri setinin metin alanından alınan kalibrasyon metni `Q8_0` üzerinde `llama-imatrix` ile işlenir. imatrix, düşük bitli türlerde hangi ağırlıkların daha önemli olduğunu söyler ve kaliteyi belirgin artırır. `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS` ve `IQ2_S` onsuz üretilemez; arayüz bunları imatrix açılana kadar engeller.
4. İstenirse kalite ölçülür. Referansın token olasılıkları değerlendirme metninde kaydedilir; sonra her tür aynı metinde `llama-perplexity --kl-divergence` ile karşılaştırılır.
5. Her tür sırayla üretilir, ölçülür, yüklenir ve yerel kopyası silinir. 9B'lik bir modelin tam serisi (~100 GB) çalışma alanında birikmez; nesne deposunda yer olması yeterlidir.

Hazır seriler: **Önerilen** dört türdür (`Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`). **Tam seri** yaygın topluluk serilerini izler: BF16'dan `IQ2_S`'ye 19 tür. Eski nesil `Q4_1`/`Q5_x` ve yalnızca deneysel `IQ1` türleri bu serinin dışındadır, ama elle seçilebilir.

Kalite tablosu (iş ayrıntısında):

| Sütun | Anlamı |
|---|---|
| KLD (ort.) | Türün token olasılıklarının referanstan ortalama sapması (Kullback-Leibler). Küçük olan iyidir; perplexity'den hassastır, çünkü iki model aynı perplexity'yi tutturup farklı tokenlara olasılık verebilir. |
| KLD %99 | En kötü %1'lik tokenlardaki sapma: nadir ama büyük hataları gösterir. |
| Aynı token | İki modelin en olası tokeni aynı seçtiği tokenların yüzdesi. |
| PPL, PPL / referans | Değerlendirme metnindeki perplexity ve referansa oranı. |

> **Dikkat:** Kalibrasyon ve değerlendirme için aynı metni kullanmayın; imatrix o metne göre ayarlandığı için ölçüm iyimser çıkar. Farklı bir veri seti ya da farklı bir bölüm (split) seçin. Arayüz aynı versiyon ve bölüm seçilince uyarır.

Değerlendirme metnini, modelin kullanılacağı işe benzeyen metinden seçin. llama.cpp referansın olasılıklarını yalnızca bir tabana kadar saklar (en olası tokenin logitinin 16 altı). Modelin çok olasılık dışı bulduğu bir metinde, örneğin talimat modeline verilen düz metinde, gerçek sonraki token çoğu zaman bu tabanın altında kalır ve kaydedilen referanstan yeniden hesaplanan perplexity, referansın kendi değerinden düşük çıkar. Bu durumda kalite tablosu ve model kartı taslağı bunu belirtir: düz Türkçe metinde Gemma 4 12B'nin referansı 127,7 yerine 106,3 verdi. **PPL / referans** sütunu her zaman referansın kendi perplexity değerini kullanır. KLD ve aynı token oranı doğru kalır, ama modelin olasılık dışı bulduğu bir metni anlatır; bunları yalnızca aynı metinde ölçülmüş dosyalarla karşılaştırın.

Aynı modelin başka bir yayınının sizin metninizde nasıl sonuç verdiğini görmek için GGUF dosyalarını **Başka GGUF dosyalarıyla karşılaştır** alanına yazın: en fazla dört dosya, her satıra bir tane, `sahip/depo/depodaki/yol.gguf` biçiminde ya da dosyanın Hugging Face adresiyle. Alan, değerlendirme metni seçildiğinde görünür. İş başlamadan önce her dosya Hub'da aranır. Seri ölçüldükten sonra her dosya deponun o anki commit'inde indirilir, aynı metinde aynı referansa göre ölçülür ve silinir; hiçbir zaman yüklenmez ya da yayımlanmaz. Kalite tablosu bunları ölçüldükleri commit'le birlikte **Aynı metindeki diğer GGUF dosyaları** başlığı altında listeler; model kartı taslağı da bir tablo olarak ekler. Başka bir modelin ya da başka bir tokenizer'ın dosyası karşılaştırılamaz: satırında bu yazar ve dışa aktarım devam eder. Karşılaştırma için işlerin ağ erişimi açık olmalıdır.

Her çıktının yanında taban modelin lisans ve bildirim dosyaları (`LICENSE`, `NOTICE`, varsa `TRADEMARK.md` ve ek koşullar), `<önek>.imatrix.gguf` ve `<önek>.quality.json` da kaydedilir. Kalite raporu kalibrasyon ve değerlendirme metninin satır sayısını ve SHA-256 özetini içerir; yayında hangi metinle ölçüldüğü belgelenmiş olur. Dosya adı öneki boş bırakılırsa depo adı kullanılır. Bir modeli yeniden dağıtacaksanız lisansın adlandırma kuralına uyun: bazı lisanslar türetilmiş modelin adının sizin adınızla başlamasını ister.

Mac'te `llama-imatrix` ve `llama-perplexity`, `LLAMA_QUANTIZE` ile aynı dizinde aranır (Homebrew üçünü de `bin` altına kurar).

İşin belleğinin yaklaşık dörtte üçünden büyük bir dosya, imatrix ve kalite adımlarında diskten okunur (`--no-repack`). Bazı türlerde (`Q4_0`, `Q4_K`, `IQ4_NL`, Arm'da `Q8_0`) llama.cpp aksi hâlde ağırlıkları bellekte daha hızlı bir düzene kopyalar; bu kopya diske taşınamaz. 16 GB bellekli bir makinede 27B bir `Q4_K_M` (15 GB) işi bellek yetersizliği (OOM) hatasıyla bitirirdi. Diskten okumak daha yavaştır ama adım tamamlanır; iş günlüğü bunu belirtir.

Büyük bir tensörü nicemlemek de bellek ister: `llama-quantize` tensörün 8 GB'a kadar bir dilimini bellekte tutar ve sözlüğü büyük bir model bu dilimi doldurur (Muse Glimmer 1.5'in token tablosu toplamda yaklaşık 10 GB istedi). İşin bir bellek sınırı varsa Akort dilimi küçültür: sınırın 4 GB eksiği. Dosyalar aynı çıkar, yalnızca daha çok geçişte üretilir; iş günlüğü bunu belirtir. Bellek yine yetmezse hata, işin sınırını ve onu belirleyen ayarları söyler (`TRAINING_JOB_MEMORY_HEADROOM_MB`, `TRAINING_JOB_MEMORY_LIMIT_MB`).

Tamamlanan bir seri, iş ayrıntısındaki **Hugging Face’e yayınla** düğmesiyle bir Hub deposuna yüklenir. Bunun için yayın token'ı ve `export:publish` yetkisi gerekir; iki kişi kuralı açıksa onay istenir.

- Model kartı (README.md) sunucunun taslağıyla gelir. Taslakta YAML üst bilgisi (`base_model_relation: quantized`), kalite sütunlu dosya tablosu, ölçüm ve imatrix yöntemi, llama.cpp ve Ollama ile kullanım ile kaynak bilgisi bulunur.
- Lisansın istediği bildirimleri ve adlandırma kurallarını siz tamamlarsınız; taslaktaki "Before publishing" notu bunu hatırlatır.
- Herkese açık depoda **erişim kapısı (gated)** açılabilir: indirenler önce koşulları kabul eder.
- Depoya GGUF dosyaları, lisans dosyaları, imatrix, kalite raporu, kart ve `SHA256SUMS` gider.
- Dosyalar sunucuda tek tek indirilip yüklenir ve silinir. Seri onlarca GB olsa da disk ikinci bir kopya kadar dolmaz.
- Deponun görünürlüğü yayına uyar. Var olan özel bir depoya **Herkese açık** seçilerek yayın yapılırsa depo açılır. Erişim kapısı ve görünürlük ilk dosya yüklenmeden önce ayarlanır: yeni bir depo özel olarak oluşturulur, önce kapısı açılır, sonra herkese açılır; böylece dosyalar yüklenirken depo hiçbir an kapısız olarak açık kalmaz.

### Büyük bir model, parça parça

Bir modelin bütün serisi diske her zaman bir seferde sığmaz. 27B'lik bir modelde indirme (55 GB), BF16 referans (55 GB) ve nesne deposundaki sekiz hazır tür (~140 GB) toplamda ~300 GB eder. Taban modelden yapılan bir dışa aktarım, hiçbir şey indirmeden önce diski iki an için kontrol eder: dönüştürme (henüz inmemiş dosyalar ve referans) ve önem matrisi (referans ve Q8_0'ı; ortak önbellek indirmeyi tutuyorsa indirme de). Biri bile boş alana sığmıyorsa iş hemen durur ve ne kadar alan gerektiğini söyler. İkisi de alt sınırdır; hazır türler ve aynı diskteki nesne deposu bunun üstüne eklenir. Böyle bir model, her biri bir ya da iki türden oluşan parçalarla üretilir:

1. İlk parçayı **Dönüşümü sonraki parça için sakla** açık başlatın. Bu parça modeli indirip dönüştürür, önem matrisini ve referans olasılıklarını hesaplar, kendi türlerini üretir. BF16 referans, önem matrisi ve referans olasılıkları ortak model önbelleğinde, `akort-gguf-series/` altında kalır. İndirilen ağırlıklar referans oluşur oluşmaz silinir; onların yerini referans tutar.
2. Parçayı **Var olan depoya ekle** açık yayımlayın (aşağıda), depoyu kontrol edin, sonra dışa aktarımı silip nesne deposundaki yerini boşaltın.
3. Aynı modelin sonraki parçasını aynı ayarlar ve aynı dosya adı önekiyle, saklama yine açık başlatın. Bu parça saklanan dosyaları kullanır; yalnızca kendi türlerini üretir, ölçer ve yükler.
4. Son parçada **Son parça: bitince saklanan dosyaları sil** seçeneğini de açın.

Saklanan bir dosya ancak hâlâ uyuyorsa yeniden kullanılır: aynı model, ara tür ve dosya adı öneki, aynı llama.cpp sürümü; önem matrisi ve referans olasılıkları için de aynı metin ve aynı parça ayarları. Bunlardan biri farklıysa dosya yeniden üretilir; böylece serideki her dosya aynı girdilerden çıkar. İki dışa aktarım aynı saklanan dosyaları aynı anda kullanamaz; ikincisi bir mesajla durur. Dosya saklamak ortak model önbelleğini (`TRAINING_HF_CACHE_VOLUME`, varsayılan olarak tanımlı) gerektirir; her işin kendi önbelleği olan bir kurulum bu seçeneği reddeder.

Saklanan dosyalar son parça silene kadar BF16 referans kadar yer tutar (27B'de 55 GB). Bir seriden vazgeçerseniz silme seçeneği açık son bir parça çalıştırın ya da `akort_hf-cache` biriminde `akort-gguf-series/` altındaki model klasörünü silin.

**Var olan depoya ekle** açıkken yayın, parçanın dosyalarını deponun içindekilere ekler:

- `SHA256SUMS` önceki satırları korur, yenileri eklenir.
- Kalite raporuna (`<önek>.quality.json`) bu parçanın satırları eklenir. Başka bir referansa karşı, başka bir metinle ya da özgün modelin başka bir revizyonundan ölçülmüş bir parça, hiçbir büyük dosya yüklenmeden reddedilir.
- Seçenek açıkken **Taslağı bu depo adıyla yeniden oluştur** depoyu okur; kart depodaki bütün dosyaları ve ölçülen bütün satırları listeler.
- Depo henüz yoksa ilk parça onu özel olarak oluşturur. Önceki parçaları özel tutun; son parçada **Herkese açık** (ve erişim kapısı) seçin.
- Ücretsiz bir Hugging Face hesabında özel depolama için bir sınır vardır (yaklaşık 100 GB). Büyük bir seri son parçadan önce bu sınırı aşabilir; yayın o zaman "The Hugging Face account's private storage is full" iletisiyle durur ve hiçbir şey commit edilmez. O parçayı **Herkese açık** (lisans gerektiriyorsa erişim kapısıyla) yayınlayın: depo yüklemeden önce açıldığı için dosyaları herkese açık depolamaya sayılır.

### vLLM’e hazır

Birleştirilmiş safetensors çıktısını üretir, ardından vLLM ile modeli gerçekten yükleyip tek bir kısa istem (16 token, sıcaklık 0) üreterek doğrular. Doğrulama `bfloat16`, CUDA graph'sız (eager) ve varsayılan olarak `max_model_len` 2048 ile yapılır; API'den `max_model_len` ve `verify_load` değiştirilebilir. Doğrulama başarısız olursa iş **Başarısız** olur. Sonuç (yüklendi mi, yükleme süresi, örnek çıktı) dışa aktarım detayında **Kullanılan araçlar** altında görünür.

vLLM'in bellek payı (`gpu_memory_utilization`) kartın **o anki** boş belleğine göre ayarlanır. Üst sınır `VLLM_GPU_MEMORY_UTILIZATION`'dır. Ayrık GPU'da pay (boş bellek − 768 MB) / toplam bellekten, birleşik bellekte (boş RAM − işletim sistemi payı) / toplam bellekten büyük olamaz. Masaüstü, açık bir çıkarım oturumu ya da başka bir iş kartın bir kısmını tutuyorsa pay kendiliğinden küçülür. Hiç yer yoksa iş açık bir hatayla durur (`Not enough free memory for the vLLM check (GPU)`): koşan eğitimin ya da oturumun bitmesini bekleyin ya da denetimi `verify_load` ile kapatın. Payın neye göre seçildiği dışa aktarım günlüğünde yazar.

Ne zaman: modeli bir vLLM sunucusunda açacaksanız ve "bu dosyalar bu vLLM sürümünde açılıyor mu?" sorusunun cevabını teslimden önce istiyorsanız. Doğrulama, çıkarım oturumlarıyla aynı imajda (vLLM `v0.28.0`) yapılır. CUDA gerektirdiği için Mac'te çalışmaz; orada **Birleştirilmiş safetensors**'ı kullanıp doğrulamayı CUDA'lı bir makinede yapın.

### Ollama Modelfile

GGUF hedefiyle aynı adımları izler ve ek olarak bir `Modelfile` yazar:

```
FROM ./model-Q4_K_M.gguf
PARAMETER temperature 0.7
# Base model: <taban model> (<lisans>)
```

`Modelfile`, seçilen GGUF dosyalarından F16 olmayan ilkini gösterir. Sıcaklık varsayılan olarak 0,7'dir; API'den `temperature` ve `system_prompt` (verilirse `SYSTEM` satırı eklenir) ayarlanabilir. İki dosyayı aynı dizine indirdikten sonra Ollama'da genellikle şöyle kullanılır: `ollama create benim-modelim -f Modelfile`, ardından `ollama run benim-modelim`.

### Paketli arşiv (zip)

Her şablon için çalışan tek hedeftir: adaptör, metin üreten model ya da GPU istemez; girdisi yalnızca checkpoint dizinidir. Sınıflandırıcı, embedding, görüntü, ses ya da tabular bir modeli teslim etmenin yolu budur.

```
model/               ağırlıklar ve konfigürasyon (doğrudan from_pretrained)
MANIFEST.json        her dosyanın boyutu ve sha256'sı
metrics.json         koşunun nihai metrikleri
training_config.json eğitimi üreten konfigürasyon
MODEL_CARD.md        model kartı
README.md            bu model tipinin nasıl yükleneceği (görev tipine göre yükleyici sınıfı)
LICENSE_NOTICE.txt   taban model lisansı
```

Eğitim durumu dosyaları pakete girmez. Zip sıkıştırmasız (STORED) yazılır: ağırlık dosyaları zaten sıkıştırılamaz, sıkıştırmaya çalışmak büyük modellerde dakikalar kaybettirir.

### Dışa aktarım işini izleme ve yönetme

İş durumları: **Kuyrukta**, **Hazırlanıyor**, **Çalışıyor**, **Tamamlandı**, **Başarısız**, **İptal edildi**.

[Dışa Aktarımlar](/app/exports) sayfasında bir satıra tıklayınca detay açılır: süre, taban model lisansı, GPU kuyruğu kullanıp kullanmadığı, **Kullanılan araçlar** (kütüphane sürümleri, llama.cpp sürümü, vLLM doğrulaması), **Çıktılar** ve **Son loglar**. Detayın adresi paylaşılabilir (**Bağlantıyı kopyala**).

- İptal: kuyruktaki iş hemen iptal edilir; çalışan işte konteyner durdurulur ve yarım çıktılar silinir.
- Silme: **Dışa aktarımı sil**, işi ve nesne deposundaki çıktılarını kalıcı olarak siler. Onay için `<hedef>-<kimliğin ilk 8 karakteri>` (ör. `gguf-1a2b3c4d`) yazılır. Çalışan bir iş silinemez, önce iptal edilir. Çalışan bir Hub yayınının kaynağı olan ya da kuyrukta bekleyen veya yüklenmekte olan bir çıkarım oturumunun indireceği dışa aktarım (`export_in_use`) ve tamamlanmış bir Hub yayınının kaydı (`publication_record_protected`) silinemez.

## Hugging Face Hub'a yayın

Hub yayını, ağırlıkları ve model kartını bir Hugging Face deposuna yükleyen dışa aktarım hedefidir (`huggingface-hub`). Ağırlıkları platformun dışına, ağ üzerinden çıkaran tek dışa aktarımdır ve geri alınamaz: depo sonradan silinse bile ağırlıklar indirilmiş, önbelleklenmiş ya da indekslenmiş olabilir. Bu yüzden kuralları diğer hedeflerinkinden sıkıdır. Yayın konteyneri hiçbir şey hesaplamaz; platformun zaten ürettiği dosyaları yükler.

### Yayın token'ı

Yayın, indirme token'ından ayrı, yazma (Write) yetkili bir Hugging Face token'ıyla yapılır. Yönetici ya da platform operatörü bunu [Ayarlar](/app/settings) sayfasında **Kimlik bilgileri** altındaki **Hugging Face yayın token’ı** alanına girer.

- Token şifreli saklanır ve geri gösterilmez. Yalnızca Hub yayın işine verilir; eğitim ve değerlendirme konteynerleri onu görmez. Yayın konteynerinde de `config.json`'a yazılmaz ve loglara düşmez.
- Kapalı modelleri indirmek için kullanılan **Hugging Face indirme token’ı** yayın için kullanılmaz; indirme token'ı okuma yetkili tutulabilsin diye ikisi ayrıdır.
- Arayüz token'ın yetkisini gösterir; yalnızca okuma yetkili bir yayın token'ı girildiyse uyarır.

### Engelleyiciler

Yayın penceresi açılır açılmaz engelleri listeler; depo adını yazıp göndermenizi beklemez.

| Kod | Tür | Anlamı | Ne yapmalı |
|---|---|---|---|
| `mock_version_not_allowed` | Engel | DEMO versiyon; ağırlıklar gerçek eğitimden gelmiyor | Gerçek bir sağlayıcıyla eğitin |
| `no_source_checkpoint` | Engel | Kaynak checkpoint yok ya da silinmiş | Checkpoint'i olan bir versiyon kullanın |
| `hf_publish_token_missing` | Engel | Yayın token'ı tanımlı değil | Yönetici **Hugging Face yayın token’ı**'nı girsin |
| `base_license_unknown` | Engel | Taban modelin lisansı bilinmiyor; hakkınız olmayan ağırlıkları dağıtma riski | Kataloğa lisansı işleyin |
| `dossier_incomplete` | Engel (gerekçeyle geçilemez) | Uyum dosyasında eksik madde var | Eksik maddeleri tamamlayın |
| `no_publishable_source` | Engel | Yüklenecek kaynak yok (tam model üreten şablon, birleştirme/GGUF dışa aktarımı da yok) | Dosyaları **Dosyalar** sekmesinden ya da **Paketli arşiv (zip)** ile alın |
| `version_not_validated` | Uyarı | Versiyon **Doğrulandı** ya da **Yayında** değil | Engel değildir: taslağı özel bir depoya yüklemek meşru bir kullanımdır |

Gönderim sırasında yapılandırma da denetlenir: depo adı boş olamaz, `kullanıcı/depo` biçiminde ve tek `/` içermeli (`hub_repo_id_*` kodları); seçilen kaynak hazır olmalı (`hub_source_not_ready`).

### Yayın penceresinin alanları

| Alan | Açıklama |
|---|---|
| **Depo** | `kullanıcı-adı/model-adı` ya da `kuruluş/model-adı`. Her iki parça harf ya da rakamla başlar; harf, rakam, `-`, `_`, `.` içerebilir; en fazla 96 karakter. Depo yoksa oluşturulur |
| **Ne yüklenecek** | **LoRA adapter (checkpoint’ten)** · **Birleştirilmiş tam model** · **GGUF dosyaları**. Yalnızca hazır olan kaynaklar listelenir: adaptör, versiyon LoRA üreten bir şablondan geliyorsa; diğer ikisi, o versiyon için tamamlanmış bir **Birleştirilmiş safetensors** ya da **GGUF** dışa aktarımı varsa |
| **Görünürlük** | **Özel** (varsayılan) ya da **Herkese açık** |
| **Commit mesajı** | En fazla 200 karakter; boşsa `Upload from Akort` |
| **Doğrudan commit yerine pull request aç** | Depo sizin değilse ya da önce inceleme istiyorsanız |

**Yüklenecekler** kutusu ne gideceğini özetler: seçilen ağırlıklar, `README.md` olarak üretilen model kartı ve taban model lisansı ile koşulları. Model kartı **kapatılamaz**; lisans ve kısıtlar ağırlıklarla birlikte gitmek zorundadır. Kart üretilemezse yayın durdurulur.

Depoya yüklenmeyenler: eğitim durumu dosyaları (`optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`, `training_args.bin`), platform içi manifest dosyaları ve `.lock`/`.tmp` dosyaları.

### Özel ve herkese açık depo

Varsayılan **Özel**'dir; yanlışlıkla herkese açmak geri alınamayan tek hatadır. **Herkese açık** seçildiğinde pencere kırmızı bir uyarı gösterir (*"Herkes bu ağırlıkları indirebilecek. Depoyu sonradan silmek, daha önce indirilmiş, önbelleklenmiş veya indekslenmiş kopyaları geri getirmez."*), düğmenin metni **Herkese açık yayınla** olur ve onay penceresi bir kez daha sorar.

> **Dikkat:** Platform depoyu "varsa kullan" kipinde oluşturur. Hugging Face API'sinin davranışı gereği görünürlük ayarı yalnızca yeni oluşturulan depoya uygulanır; zaten var olan herkese açık bir depoya **Özel** seçerek yüklemek onu özel yapmaz. Var olan bir depoya yüklemeden önce görünürlüğünü Hub'da kontrol edin.

### Adım adım yayın

1. Yöneticiden yazma yetkili yayın token'ının tanımlandığından emin olun.
2. Versiyonun **Uyum dosyası** sekmesinde eksik madde kalmadığını ve taban model lisansının kayıtlı olduğunu doğrulayın.
3. Tam model ya da GGUF yayınlayacaksanız önce ilgili dışa aktarımı (**Birleştirilmiş safetensors** ya da **GGUF (llama.cpp)**) çalıştırıp tamamlanmasını bekleyin.
4. Versiyon sayfasında **Hugging Face Hub’a yayınla** düğmesine basın (`export:publish`: Bakımcı, Sahip ya da yönetici); engel varsa pencerede **Yayınlanamaz** başlığıyla görünür.
5. **Depo**, **Ne yüklenecek**, **Görünürlük** ve gerekirse diğer alanları doldurun; engel yoksa **Yayına hazır** rozeti görünür.
6. **Özel olarak yayınla** (ya da **Herkese açık yayınla**) deyip onay penceresini onaylayın. İki kişi kuralı açıksa düğme **Onay iste** olur ve yayın onaylandığında kuyruğa girer.
7. İşi [Dışa Aktarımlar](/app/exports) sayfasında izleyin. Konteyner yüklemeye başlamadan önce yüklenecek dosyaların listesini ve toplam boyutu loga yazar; iş bitmeden neyin dışarı çıkacağını **Son loglar**'da görürsünüz.
8. Tamamlanınca dışa aktarım detayındaki **Çıktılar** tablosunda **Aç** bağlantısı depoyu açar.

Yayın kaydı (depo adresi, commit ve varsa pull request adresi, görünürlük, kaynak ve yüklenen her dosyanın sha256'sı) platformda saklanır ve silinemez: dışarı çıkmış ağırlıkların tek izidir. Depoyu kaldırmak gerekirse Hub üzerinden silin.

### Yükleme hızı ve ağ kopmaları

Büyük bir yayın (örneğin 9B'lik bir modelin GGUF serisi, ~70 GB) saatler sürebilir. Yavaş ya da kopan bir bağlantıda da tamamlanabilmesi için iki önlem vardır:

- Bağlantı sayısı sabittir. Yükleme istemcisi dosyaları parçalara bölüp birden çok bağlantıdan gönderir. Kendi haline bırakılırsa onlarca bağlantı açabilir; yavaş ya da paylaşılan bir hatta (ör. birkaç MB/s'lik bir Wi-Fi) bu bağlantılar zaman aşımına uğrar ve yükleme neredeyse durur. Bu yüzden yayın aynı anda en fazla `HUB_UPLOAD_CONCURRENCY` kadar bağlantı açar (varsayılan 4). Hızlı bir hatta (gigabit, veri merkezi) yayın yavaş geliyorsa platform operatörü değeri `.env`'de yükseltebilir; `0` sabitlemeyi kaldırır ve seçimi istemciye bırakır. Yeni değer, servisler `./run.sh` ile yeniden başlatıldıktan sonraki yayınlara uygulanır.
- Ağ koptuğunda yükleme yeniden denenir. Bir dosyanın yüklenmesi ya da son commit ağ hatasıyla düşerse iş 15, 30, 60, 120 ve 240 saniye arayla yeniden dener; önceden gönderilmiş parçalar tekrar gönderilmez. Her deneme loga `network error (...): ...; retrying in 30 s (2/5)` gibi bir satır yazar; satırda hata, bekleme süresi ve deneme sırası görünür. Yetki, kota ya da geçersiz istek gibi 4xx hataları yeniden denenmez.

## İndirme ve doğrulama

### Dosyaları indirme

- **Dosyalar** sekmesi (versiyon sayfası): kaynak checkpoint'in dosyaları ve versiyona bağlı kayıtlı çıktılar; kayıtlı çıktılarda boyut ve **SHA256** sütunu.
- [Dışa Aktarımlar](/app/exports): tamamlanmış tek dosyalık çıktılarda (GGUF, zip) listede **İndir** düğmesi vardır. Klasör çıktılarında (adaptör, birleştirilmiş model) düğme detayı açar; detaydaki **Çıktılar** tablosunda yol, boyut, SHA256 ve **İndir** bulunur.

İndirme düğmesi, nesne deposundan süreli bir indirme bağlantısı üretir (varsayılan ömür 3600 saniye, `PRESIGNED_URL_TTL_SECONDS`) ve yeni sekmede açar. Versiyon sayfasında aynı anda bir `curl` komutu panoya kopyalanır. 2 GB'tan büyük dosyalarda uyarı çıkar. Her bağlantı üretimi denetim kaydına yazılır; yalnızca o versiyonun kendi nesneleri (checkpoint, dışa aktarım çıktıları, değerlendirme çıktıları) için bağlantı üretilir.

Klasör çıktılarında tabloda `_manifest.json` görünür: klasördeki her dosyanın adını, boyutunu ve sha256'sını listeler. Klasördeki tek tek dosyalar da API'nin aynı ucuyla indirilebilir (`read` kapsamlı bir API token'ı yeter):

```bash
curl -sS -G "https://<akort-adresi>/api/v1/model-versions/<versiyon-id>/download-url" \
  -H "Authorization: Bearer $AKORT_API_TOKEN" \
  --data-urlencode "bucket=exports" \
  --data-urlencode "path=exports/<versiyon-id>/merged-safetensors/<is-id>/merged/config.json"
```

Yanıt `url` (süreli bağlantı), `expires_in`, `size_bytes` ve hazır `curl`/`wget` komutlarını döndürür. Dosya yollarını `_manifest.json`'daki adlarla birleştirerek kurarsınız.

### Bütünlüğü doğrulama

İndirdiğiniz her dosyanın sha256'sını platformun kaydettiği değerle karşılaştırın:

```bash
shasum -a 256 model-Q4_K_M.gguf     # macOS
sha256sum model-Q4_K_M.gguf         # Linux
```

Bir klasörü ya da açılmış bir zip paketini toplu doğrulamak için (`_manifest.json` ve `MANIFEST.json` aynı `files` yapısını kullanır):

```python
import hashlib
import json
import pathlib

root = pathlib.Path("merged")          # indirdiğiniz klasör ya da açılmış zip
manifest = json.loads((root / "_manifest.json").read_text())  # zip'te: MANIFEST.json


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


for item in manifest["files"]:
    path = root / item["name"]
    if not path.exists():
        print(f"EKSIK   {item['name']}")
    elif sha256(path) != item["sha256"]:
        print(f"FARKLI  {item['name']}")
    else:
        print(f"TAMAM   {item['name']}")
```

### Çalıştığını doğrulama

Hash, dosyanın bozulmadan geldiğini gösterir; modelin beklendiği gibi çalıştığını göstermez. Teslimden önce genel araçlarla kısa bir deneme yapın:

- Birleştirilmiş model ya da zip içindeki `model/`: transformers ile `AutoModelForCausalLM.from_pretrained("<dizin>")` ve kısa bir üretim.
- Yalnızca adapter: taban modeli yükleyip `peft.PeftModel.from_pretrained(taban, "<adapter-dizini>")`.
- GGUF: llama.cpp ile `llama-cli -m model-Q4_K_M.gguf -p "Merhaba"`.
- vLLM: `vllm serve <dizin>`; **vLLM’e hazır** hedefi bu denemeyi sizin yerinize zaten yapmıştır.

Platform içinde modeli denemek için versiyonu bir çıkarım oturumunda açabilirsiniz; oturum dışa aktarılan dosyayı değil, versiyonun kaynak checkpoint'ini yükler (bkz. [Çıkarım oturumları](/app/docs/cikarim)). Quantize edilmiş bir GGUF'un kalitesini ölçmek istiyorsanız aynı istemleri hem oturumda hem GGUF dosyasında deneyip karşılaştırın.

## Kontrol listesi

- Versiyon doğru checkpoint'ten mi oluştu? (Otomatik versiyon en iyi checkpoint'i alır; farklısı için **Versiyon oluştur**.)
- Değerlendirmeyi inceleyip versiyonu **Doğrulandı olarak işaretle** ile işaretlediniz mi?
- Projede gold set var mı ve versiyon gold sette değerlendirildi mi? Fark gürültü düzeyinde mi?
- **Uyum dosyası**'nda eksik madde kaldı mı? Model beyanları dolu mu, lisanslar kayıtlı mı?
- Gerekçeyle terfi ediyorsanız gerekçe sonradan okuyana yeterli mi?
- Doğru dışa aktarım hedefini seçtiniz mi? (LoRA + metin üreten model değilse **Paketli arşiv (zip)**.)
- GGUF'ta boyut/kalite dengesine uygun seviyeyi seçtiniz mi? (Genelde `Q4_K_M`; kalite öncelikliyse `Q8_0`.)
- Hub yayınında depo **Özel** mi, var olan bir deponun görünürlüğünü kontrol ettiniz mi?
- İndirdiğiniz dosyaların sha256'larını doğruladınız mı?
