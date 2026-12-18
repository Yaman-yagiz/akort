# Veri setleri ve etiketleme

Bu bölüm, veriyi platforma nasıl getireceğinizi, platformun onu nasıl denetleyip böldüğünü ve etiketlemeyi nasıl yapacağınızı anlatır. 13 veri formatının her birini örnek satırla görecek, doğrulama raporunu ve sızıntı taramasını okumayı, bölmenin (split) arkasındaki hesabı ve iyi veri hazırlamanın temel kurallarını öğreneceksiniz.

## Temel kavramlar

### Veri seti ve versiyon

**Veri seti**, bir projeye ait adlandırılmış bir veri kaydıdır: adı, formatı, lisansı, gizlilik sınıfı ve açıklaması vardır. Verinin kendisi veri setinde değil, **versiyonlarında** durur. Her versiyon (`v1`, `v2`…) kendi dosyalarını, satır sayısını, istatistiklerini ve train/validation/test bölmesini taşır.

Benzetme: veri seti bir defterin kapağıdır; versiyonlar o defterin tarihli, mühürlü kopyalarıdır.

### Versiyonlar neden değiştirilemez

Bir versiyon doğrulamadan geçip **Hazır** olduğunda değiştirilemez (immutable) olur. Ona dosya eklenemez, dosyası silinemez, yeniden bölünemez. Veriyi değiştirmek isterseniz **Yeni versiyon** açarsınız; eski versiyon olduğu gibi kalır.

Bunun nedeni tekrarlanabilirliktir. Bir modelin "hangi veriyle eğitildiği" sorusunun cevabı bir versiyon kimliğidir. Versiyon sonradan değişebilseydi:

- Üç ay önceki eğitimi aynı veriyle tekrar koşamazdınız.
- İki eğitimin skorunu karşılaştırırken farkın modelden mi veriden mi geldiğini bilemezdiniz.
- Değerlendirme sonucunun hangi test setiyle ölçüldüğü belirsizleşirdi.

> **Teknik ayrıntı:** Her hazır versiyonun iki parmak izi vardır. `content_hash`, satırların içeriğinden hesaplanır ve satır sırasından bağımsızdır (her satırın SHA-256'sı sıralanıp yeniden özetlenir). `split_hash`, bölme ayarını ve her satırın hangi bölüme düştüğünü kapsar. İki eğitim ancak ikisi de eşitse aynı veriyle eğitilmiş ve aynı veriyle ölçülmüş sayılır. Bu değerler veri seti sayfasının **Detay** sekmesinde **İçerik hash** ve **Split hash** olarak görünür.

### Versiyon durumları

| Durum | Anlamı | Ne yapabilirsiniz |
|---|---|---|
| **Yükleniyor** | Versiyon açık, dosya bekliyor | Dosya yükleyin, silin, **Doğrulamayı başlat** |
| **Doğrulanıyor** | CPU worker'ı doğrulama hattını koşuyor | Bekleyin; 10 dakikadan uzun takılan versiyon API ile yeniden başlatılabilir (`POST /api/v1/dataset-versions/{id}/revalidate`) |
| **Hazır** | Doğrulandı, bölündü, kilitlendi | Eğitimde, değerlendirmede, etiketlemede kullanın |
| **Geçersiz** | Hata bulundu | Satır satır hata listesini okuyun, dosyayı düzeltip aynı adla yeniden yükleyin, **Yeniden doğrula** |

Geçersiz versiyonda aynı adla yüklenen dosya eskisinin yerine geçer; yeni versiyon açmanız gerekmez.

## Desteklenen formatlar

Format, verinin satır yapısını ve **hangi eğitim şablonuyla kullanılabileceğini** belirler. Her satır bir JSON nesnesidir. Platform 13 format tanır:

| Format | Şablon | Modalite | Zorunlu alanlar | İsteğe bağlı |
|---|---|---|---|---|
| `instruction` | LLM SFT (`llm-sft-lora`) | Metin | `instruction`, `output` | `input` |
| `messages` | LLM SFT | Metin | `messages` (rol + içerik listesi) | — |
| `sharegpt` | LLM SFT | Metin | `conversations` (from + value listesi) | — |
| `preference` | Tercih optimizasyonu (`llm-orpo-lora`: ORPO/DPO/KTO) | Metin | `prompt`, `chosen`, `rejected` | `system` |
| `raw-text` | Devam eğitimi (`llm-continued-pretrain`) | Metin | `text` (en az 32 karakter) | — |
| `text-classification` | Metin sınıflandırma | Metin | `text` (en az 3 karakter), `label` | — |
| `token-classification` | Varlık tanıma (NER) | Metin | `tokens`, `tags` (eşit uzunlukta) | — |
| `embedding-triplet` | Embedding ince ayarı | Metin | `anchor`, `positive` | `negative` |
| `rerank-pair` | Yeniden sıralama (cross-encoder) | Metin | `query`, `document`, `label` (0–1) | — |
| `tabular` | Tablo sınıflandırma (gradient boosting) | Tablo | `label` + en az bir özellik kolonu | — |
| `image-classification` | Görsel sınıflandırma | Görsel | `image_path`, `label` | `width`, `height` |
| `asr-manifest` | Whisper LoRA (ASR) | Ses | `audio_path`, `text`, `duration`, `sample_rate`, `language` | `speaker_id` |
| `audio-classification` | Ses sınıflandırma | Ses | `audio_path`, `label`, `duration` | — |

Şablonların ayrıntısı için [Eğitim şablonları](/app/docs/sablonlar) bölümüne bakın. Yalnızca değerlendirme yapan `evaluation-only` şablonu bir format beyan etmez.

### Sohbet ve talimat verisi

Üç format da aynı şablona (LLM SFT) girer; fark, verinin ne kadar yapılandırıldığıdır.

**`instruction`**: tek tur soru-cevap. `input` varsa talimatın altına boş bir satırla eklenir ve ikisi birlikte kullanıcı mesajı olur.

```json
{"instruction": "Bu log satırındaki saldırı türünü söyle.", "input": "GET /admin?id=1 OR 1=1", "output": "SQL enjeksiyonu denemesi."}
```

**`messages`**: çok turlu sohbet, OpenAI biçiminde. İzinli roller: `system`, `user`, `assistant`, `tool`.

```json
{"messages": [{"role": "system", "content": "Kısa yanıt veren bir SOC asistanısın."}, {"role": "user", "content": "Phishing e-postasını nasıl doğrularım?"}, {"role": "assistant", "content": "Gönderen alan adını, SPF/DKIM sonucunu ve bağlantıların gerçek hedefini kontrol edin."}]}
```

**`sharegpt`**: aynı yapı, farklı alan adları. `from` değerleri `human`/`user` → kullanıcı, `gpt`/`assistant` → asistan, `function`/`tool` → araç, `system` → sistem olarak çevrilir.

```json
{"conversations": [{"from": "human", "value": "Brute force nedir?"}, {"from": "gpt", "value": "Parolayı olası tüm değerleri deneyerek bulma saldırısıdır."}]}
```

`messages` ve `sharegpt` için doğrulayıcının rol sırası kuralları:

- `system` yalnızca ilk mesaj olabilir.
- Sistem dışındaki ilk mesaj `user` olmalı, son mesaj `assistant` olmalı (eğitim hedefi asistan yanıtıdır).
- Art arda iki `user` ya da iki `assistant` mesajı olamaz.
- Hiçbir mesajın içeriği boş olamaz.

> **Dikkat:** `instruction` satırına bir `system` alanı eklerseniz doğrulama hata vermez ama eğitim onu **kullanmaz**; bu formatta sistem istemi yalnızca şablonun `system_prompt` ayarından gelir. Satıra özel sistem istemi gerekiyorsa `messages` formatını kullanın.

### Tercih verisi

Aynı isteme verilmiş iki yanıttan hangisinin daha iyi olduğunu öğretir. `system` doluysa o satır için şablondaki sistem isteminin yerine geçer.

```json
{"prompt": "Şüpheli bir oturum açmayı nasıl incelerim?", "chosen": "Kaynak IP'yi, zamanı ve kullanıcının olağan konumunu karşılaştırın; MFA kayıtlarına bakın.", "rejected": "Önemli değil, geçin.", "system": null}
```

`chosen` ile `rejected` birebir aynıysa satır reddedilir (`identical_pair`): tercih sinyali yoktur.

### Ham metin

Devam eğitimi (continued pretraining) için düz belge metni. Etiket yoktur; model metnin devamını tahmin etmeyi öğrenir.

```json
{"text": "Güvenlik duvarı kuralları, gelen ve giden trafiği kaynak, hedef ve port bilgisine göre süzer..."}
```

### Metin sınıflandırma

`label` metin, sayı ya da **liste** olabilir. Liste, çok etiketli veri demektir; doğrulama `multi_label` uyarısı verir ve eğitimde `problem_type = multi_label` seçmeniz gerekir. `single_label` seçilirse ön-uçuş işi `multi_label_data` hatasıyla reddeder. Görsel sınıflandırmada da aynıdır.

```json
{"text": "Hesabınız askıya alındı, hemen giriş yapın.", "label": "phishing"}
{"text": "Acil: fatura ekte, makroları etkinleştirin.", "label": ["phishing", "zararli_ek"]}
```

### Token sınıflandırma (NER)

Her token'ın bir etiketi vardır; iki dizi aynı uzunlukta olmalıdır. BIO şeması (`B-` başlangıç, `I-` devam, `O` dışarıda) kullanılıyorsa doğrulama tutarlılığı da denetler: kendi türünde bir `B-` olmadan başlayan her `I-` etiketi `broken_bio_sequence` uyarısı üretir.

```json
{"tokens": ["Saldırı", "185.220.101.4", "adresinden", "geldi"], "tags": ["O", "B-IP", "O", "O"]}
```

### Embedding üçlüleri

`anchor` (sorgu), `positive` (ilgili metin) ve isteğe bağlı `negative` (ilgisiz ama benzer görünen metin).

```json
{"anchor": "Fidye yazılımı nasıl yayılır?", "positive": "Fidye yazılımı çoğunlukla e-posta ekleri ve açık RDP üzerinden yayılır.", "negative": "Fidye ödemeleri genellikle kripto parayla yapılır."}
```

Hiçbir satırda `negative` yoksa `no_hard_negatives` uyarısı çıkar: bu durumda kayıp fonksiyonu olarak `multiple_negatives_ranking` kullanılmalıdır (aynı batch'teki diğer örnekler negatif sayılır).

### Yeniden sıralama çiftleri

`label` 0 ile 1 arasında bir sayıdır: ikili (0/1) ya da dereceli (ör. 0.5).

```json
{"query": "VPN bağlantısı kopuyor", "document": "VPN istemcisinde MTU değerini düşürmek kopmaları azaltabilir.", "label": 1}
```

### Tablo verisi

`label` dışındaki her alan bir özellik kolonudur. Sayılar sayı olarak, kategoriler metin olarak verilir; eksik değer için `null` yazın.

```json
{"sure_sn": 12.5, "protokol": "tcp", "bayt": 5120, "label": "normal"}
```

Satırlar farklı kolon kümeleri taşıyorsa `inconsistent_columns` uyarısı çıkar ve eksik kolonlar boş değer olarak işlenir.

### Görsel ve ses verisi

Bu üç formatta JSONL dosyası bir **manifesttir**: her satır, ayrıca yüklenen bir medya dosyasına göreli yolla işaret eder.

```json
{"image_path": "gorseller/0001.png", "label": "giris_ekrani", "width": 1280, "height": 720}
{"audio_path": "ses/0001.wav", "text": "Sunucuya yetkisiz erişim denemesi algılandı.", "duration": 3.2, "sample_rate": 16000, "language": "tr", "speaker_id": "k01"}
{"audio_path": "ses/alarm_01.wav", "label": "alarm", "duration": 2.5}
```

Kurallar:

- Yol göreli olmalıdır: `/` ile başlayamaz, `..` içeremez.
- Aynı dosya manifestte iki kez geçemez.
- `duration` 0'dan büyük ve en fazla 3600 saniye; `sample_rate` pozitif tam sayı olmalıdır.
- Medya dosyaları **Dosyalar** sekmesinden **Medya (asset)** rolüyle yüklenir. Eşleştirme yolun **son parçasıyla** yapılır: `ses/0001.wav` satırı, `0001.wav` adlı yüklenmiş dosyayı arar. Bu yüzden farklı klasörlerdeki dosyaların adları da benzersiz olmalıdır.

Manifestte geçip yüklenmemiş her dosya bir hatadır (`asset_not_found`) ve versiyon geçersiz olur; eksik dosya eğitimin ortasında değil, doğrulamada yakalanır. Yüklenip hiçbir satırın istemediği dosya ise yalnızca uyarıdır.

### Dosya biçimi ve kodlama

- Dosya **JSON Lines** (satır başına bir JSON nesnesi) ya da **tek bir JSON dizisi** (`[{...}, {...}]`) olabilir. Dizi, doğrulamada JSON Lines'a dönüştürülür; satır numaraları korunur.
- Kodlama **UTF-8** olmalıdır. UTF-8 olmayan dosya, hatalı baytın satır numarasıyla reddedilir. Platform olası kodlamayı da söyler (ör. "büyük olasılıkla Windows-1254 (Türkçe)"). Excel'de **CSV UTF-8**, Not Defteri'nde **UTF-8** seçerek kaydedin.
- Başta UTF-8 BOM işareti varsa kabul edilir ve kaldırılır.
- Satırlar yalnızca `\n` ile bölünür. Metin içindeki U+2028 gibi Unicode ayırıcılar satır sonu sayılmaz.
- Dosya seçicisi `.jsonl` ve `.json` kabul eder. CSV dosyası doğrudan yüklenemez; CSV yalnızca Kaggle içe aktarmasında okunur.

> **İpucu:** Format seçtiğinizde ekranda **Zorunlu alanlar** ve bir **Örnek satır** görünür. Örnek dosya mevcutsa **Örnek dosyayı indir** düğmesi tam bir örnek JSONL verir; en hızlı yol onu kendi verinizle değiştirmektir.

## Veri yükleme

### Veri seti oluşturma sihirbazı

[Veri seti oluştur](/app/datasets/new) sayfası dört adımlıdır:

1. **1 · Dosya**: Dosyayı seçin ya da sürükleyin. Dosyanın yalnızca başı okunur ve format tespiti için sunucuya gönderilir; asıl yükleme formu gönderdiğinizde yapılır.
2. **2 · Format**: Tespit edilen formatla dolar. Elle değiştirirseniz ve tespitle çelişirse uyarı görürsünüz.
3. **3 · Bilgiler**: **Veri seti adı**, **Açıklama**, **Sınıflandırma** (gizlilik sınıfı), **Lisans**, **Saklama notu**, **Anonimleştirme yapıldı**.
4. **4 · Bölme (split)**: **Eğitim oranı**, **Doğrulama oranı**, **Test oranı**, **Seed** ve formata göre **Etikete göre tabakala** ya da **Konuşmacıya göre grupla**. Ayrıntı: [Bölme](/app/docs/veri#bolme-train-validation-test).

**Doğrulamayı başlat** düğmesi veri setini ve `v1`'i oluşturur, dosyayı yükler ve doğrulamayı kuyruğa alır. Veri seti oluşturmak ve düzenlemek projede `dataset:write` yetkisi ister (**Katkıcı** ve üstü).

Veri seti oluşturulduktan sonra yükleme ya da doğrulama düşerse (ör. bağlantı koptu, disk eşiği aşıldı) form sizi veri setinin **Dosyalar** sekmesine götürür ve nedeni bildirir: `v1` açık kalır, dosyayı oradan yeniden yükleyip **Doğrulamayı başlat**'a basarsınız. Formdan yeniden denemek aynı adla ikinci bir veri seti isterdi ve reddedilirdi.

### Otomatik format algılama

Dosyanın ilk 256 KB'ı okunur ve en fazla 200 satır incelenir. Karar iki adımlıdır:

1. **Anahtar imzası:** Her formatın zorunlu alanları satırlarda aranır (`conversations` → `sharegpt`, `chosen` + `rejected` + `prompt` → `preference`…). Birden çok format uyarsa en çok alanı isteyen, yani en özgül olan kazanır: `{"text", "label"}` hem `raw-text` hem `text-classification` imzasına uyar; iki alanlı imza öne geçer.
2. **Gerçek doğrulama:** Aday formatlar platformun kendi doğrulayıcısından geçirilir. Önizlemede geçerli görünen satır, yüklemeden sonra da geçerlidir; ikisi aynı kodu kullanır.

Bir format satırların en az %80'inde eşleşirse **Tespit edilen format** olarak seçilir. Ekranda kaç örnek satırın doğrulamadan geçtiği, varsa ilk hatalar, bu veriyle eğitilebilecek şablonlar ve ilk 5 satırın önizlemesi görünür. Hiçbir şey kaydedilmez.

### Boyut ve sayı sınırları

| Sınır | Değer |
|---|---|
| Tek adımda yükleme (Dosyalar sekmesi) | Dosya başına en fazla 200 MiB |
| Parçalı yükleme (sihirbaz) | Toplam en fazla 20 GiB; sihirbaz 8 MiB'lık parçalar kullanır |
| Parça boyutu (API) | En fazla 64 MiB; son parça hariç her parça en az 5 MiB; en fazla 10.000 parça |
| Disk eşiği | Disk kullanımı eşiği (varsayılan %85) aşmışsa yükleme reddedilir |
| Proje depolama kotası | Proje için tanımlıysa veri seti yüklemeleri de kotaya sayılır |
| Doğrulama hata listesi | Dosya başına ilk 100 hata raporlanır |

### Dosya rolleri ve yeni versiyon

Var olan bir veri setine veri eklemek için **Yeni versiyon** açın (isterseniz bir **Not** yazın), sonra **Dosyalar** sekmesinden dosya yükleyip **Doğrulamayı başlat**'a basın. Bir versiyon birden çok dosya içerebilir; hepsi aynı formatta olmalıdır.

Her dosyanın bir **Rol**'ü vardır:

| Rol | Anlamı |
|---|---|
| **Veri (otomatik split)** | Varsayılan. Satırlar platformun bölme ayarıyla dağıtılır |
| **Eğitim** / **Doğrulama** / **Test** | Bölmeyi siz belirlersiniz: dosyanın tüm satırları o bölüme gider |
| **Medya (asset)** | Görsel/ses dosyası; JSONL olarak okunmaz |

Bir versiyonda en az bir dosya **Eğitim**, **Doğrulama** ya da **Test** rolündeyse platform kendi bölmesini yapmaz; bu durumda **Veri** rolündeki dosyaların satırları eğitime gider.

Yeni versiyon, bölme ayarını (oranlar, seed, tabakalama, gruplama, sızıntı eşiği) son **Hazır** versiyondan devralır; hazır versiyon yoksa son versiyondan. Farklı bir ayar istiyorsanız versiyonu API ile açın (`POST /api/v1/datasets/{id}/versions`, `split_config` alanı); verilen ayar devralınanın yerine geçer.

> **Dikkat:** Ayar aynı kalsa da veriye satır eklemek bölmeyi değiştirebilir; ayar değişirse `split_hash` kesin değişir. İki versiyonla eğitilen modeller ancak `split_hash` aynıysa aynı test setiyle ölçülmüş sayılır.

İki hazır versiyon arasındaki farkı (eklenen/çıkan satır, bölüm değiştiren satır, sınıf dağılımı farkı) şu an yalnızca API verir: `GET /api/v1/dataset-versions/{id}/diff?against={önceki_id}`. Satırlar içerikleriyle eşlenir; yalnızca sıra değişikliği fark sayılmaz.

### Hugging Face ve Kaggle'dan içe aktarma

[Veri Setleri](/app/datasets) listesindeki **İçeri aktar** düğmesi uzak kaynaktan veri çeker:

1. Kaynağı seçin (**Hugging Face** ya da **Kaggle**) ve **Kaynak kimliği**ni `sahip/veri-seti-adı` biçiminde yazın (ör. `stanfordnlp/imdb`). Ad alanı olmayan eski takma adlar (`imdb`) kabul edilmez.
2. Hedef **Format**'ı seçip **İncele**'ye basın. Kolonlar ve örnek satırlar okunur; hiçbir şey kaydedilmez.
3. Hugging Face'te **Config / split**, Kaggle'da **Arşivdeki dosya** seçin. Boş bırakırsanız ilk config ve `train` split'i (yoksa ilki) ya da arşivdeki ilk CSV/TSV kullanılır. Var olmayan bir split istenirse sessizce başkasına düşülmez, hata verilir.
4. **Alan eşlemesi**'ni kontrol edin: platform kolon adlarından öneri üretir; emin olamadığı alanı boş bırakır. Zorunlu alan eşlenmeden içe aktarma başlamaz.
5. İnceleme kaynaktaki toplam satır sayısını da getirir. **Tüm satırları al** varsayılan olarak açıktır; yalnızca bir kısmını almak istiyorsanız kapatıp **Satır sınırı**'nı girin. **İçeri aktar**'a basın; iş kuyruğa alınır.
6. İsteğe bağlı iki seçenek daha var:
   - **Ek kolonları koru:** Eşlenmeyen kolonlar satırda kendi adlarıyla ek alan olarak kalır; eğitim betikleri onları okumaz. Bölmede gruplama (`group_by`), RAG korpusunda bağlam öneki ya da sorgu kümesinin kaynak metni için kullanılır. Şema alanı adını taşıyan (`output` gibi) ya da zaten eşlenmiş bir kolon korunamaz.
   - **Tekrarlayan satırları çıkar:** Eşlenen ve korunan alanları birebir aynı olan satırlardan yalnızca biri alınır. Çıkarılan satır sayısı veri seti kartına yazılır.

> **Teknik ayrıntı:** Bölme ataması yalnızca şema alanlarından hesaplanır; korunan ek kolonlar satırın bölümünü değiştirmez. Aynı soru-cevap eşlemesiyle, ek kolonlarla yeniden içe aktarılan bir veri seti, eğitimde kullanılanla **aynı** test bölümünü üretir. RAG ölçümünü ince ayarlı modelin görmediği sorularla yapmak bu sayede mümkündür (bkz. [Sorgu kümesini bir veri setinden kurmak](/app/docs/rag#sorgu-kumesini-bir-veri-setinden-kurmak)).

Çekilen satırlar normal yüklemeyle **aynı** doğrulama hattından geçer. Zorunlu alanı boş kalan satırlar atlanır ve sayısı veri seti kartına yazılır. İçe aktarılan versiyon varsayılan ayarla bölünür (0.8 / 0.1 / 0.1, seed 42, tabakalama yok).

Sınırlar:

- **Satır sınırı:** varsayılan olarak kaynağın tamamı alınır; tek içe aktarmada üst sınır 200.000 satırdır (kaynak daha büyükse ilk 200.000 satır alınır ve diyalog bunu söyler).
- **İçe aktarılabilen formatlar:** `text-classification`, `instruction`, `preference`, `raw-text`, `embedding-triplet`, `rerank-pair`, `tabular`. `embedding-triplet` içe aktarmasında `negative` de eşlenmelidir. `tabular`'da eşlenmeyen kolonlar olduğu gibi özellik olarak aktarılır.
- **İçe aktarılamayanlar:** `messages` ve `sharegpt` (iç içe sohbet yapısı düz kolon eşlemesiyle üretilemez; önce `instruction` olarak alıp dönüştürün), `token-classification` (token–etiket hizası korunamaz), görsel ve ses formatları (medya dosyası gerekir).
- **Hugging Face:** veri setinin Hugging Face datasets-server önizlemesinin açık olması gerekir. Kısıtlı (gated) depolar için Hugging Face'te koşulları kabul edip **Ayarlar > Kimlik bilgileri**'nden **Hugging Face indirme token’ı** girin.
- **Kaggle:** yalnızca veri setleri (`sahip/veri-seti`) desteklenir; yarışmalar (`c/...`) desteklenmez. Arşivden tek bir CSV/TSV okunur. Herkese açık veri setleri token'sız iner; özel veri setleri için Kaggle token'ı gerekir. Bu token'ı bir yönetici ya da platform operatörü **Ayarlar → Kimlik bilgileri → Kaggle token'ı** alanından girer (yeni Kaggle token'ları `KGAT_` ile başlar); bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

> **Not:** Kaggle CSV'sinde sayısal kolonlar sayıya çevrilir, boş hücre `null` olur. Baştaki sıfırı olan değerler (`01234` gibi posta kodları) metin kalır.

## Doğrulama ve kalite

### Doğrulama ne denetler

Doğrulama yükleme anında, CPU worker'ında yapılır; eğitim başladığında değil. Hat sırasıyla şunları yapar:

1. Dosyaları okur, UTF-8 ve JSON geçerliliğini denetler.
2. Her satırı formatın kurallarına göre doğrular (zorunlu alanlar, türler, rol sırası, eşit uzunlukta diziler, değer aralıkları).
3. JSON dizisini JSON Lines'a çevirir, BOM'u kaldırır.
4. Manifest ile yüklenen medya dosyalarını karşılaştırır.
5. Bölmeyi hesaplar, `content_hash` ve `split_hash`'i üretir.
6. Sızıntı taramasını ve tekrar sayımını yapar.
7. Bölme manifestini yazar, versiyonu **Hazır** yapıp kilitler, veri seti kartını üretir.

Tek bir hata versiyonu **Geçersiz** yapar. **Doğrulama hataları** tablosu her hatanın dosyasını, satır numarasını, kodunu ve açıklamasını gösterir.

### Uyarılar

Uyarılar versiyonu geçersiz yapmaz ama okunmalıdır. **İstatistikler** sekmesinde listelenir.

| Kod | Ne zaman | Ne anlama gelir |
|---|---|---|
| `single_class` | Tek sınıf var | Sınıflandırma öğrenilemez |
| `severe_class_imbalance` | Azınlık sınıfı metinde %1'in, görselde %2'nin altında | Accuracy yanıltıcı olur; PR-AUC ve sabit TPR'de FPR'ye bakın |
| `multi_label` | `label` liste olan satırlar var (metin ya da görsel sınıflandırma) | Eğitimde `problem_type = multi_label` seçin; seçilmezse ön-uçuş reddeder |
| `length_bias` | Tercih çiftlerinin %80'inden fazlasında (ya da %20'sinden azında) seçilen yanıt daha uzun | Model içerik yerine uzunluğu öğrenebilir |
| `small_corpus` | Ham metin 500 bin karakterin, ASR toplam süresi 10 dakikanın altında | Eğitimin etkisi sınırlı olabilir |
| `broken_bio_sequence` | `B-` olmadan başlayan `I-` etiketleri | NER etiketlemesi tutarsız |
| `no_negatives` / `too_few_pairs_per_query` | Rerank verisinde hiç negatif yok / sorgu başına ortalama 2'den az belge | Sıralama öğrenilemez ya da zayıf öğrenilir |
| `inconsistent_columns` | Tablo satırlarında farklı kolon kümeleri | Eksik kolonlar boş değer olur |
| `mixed_sample_rates` | Ses dosyalarında farklı örnekleme hızları | Eğitim ön işlemesi modelin hızına (bugün 16 kHz) çevirir |
| `split_leakage` | Train ile validation/test arasında yakın kopya | Değerlendirme iyimser çıkabilir |
| `empty_split` | İstenen bir bölüm boş kaldı | Bu veriyle eğitim koşar ama **değerlendirilemez** |
| `normalized_to_jsonl` / `bom_removed` | Dosya dönüştürüldü | Bilgi amaçlı |

### İstatistikler

**İstatistikler** sekmesi **Sınıf dağılımı**'nı (etiketli formatlarda), **Uzunluk dağılımı**'nı (karakter histogramı, p50 ve p95) ve ses verisinde süre histogramını gösterir. **Detay** sekmesinde bölümlere düşen satır sayıları, seed ve **Tekrar eden satırlar** sayısı yer alır.

Ses formatlarında doğrulamadan sonra ayrı bir analiz daha koşar: en fazla 5.000 dosya gerçekten açılır; okunamayan ya da eksik dosyalar (`broken_audio_files`), manifest süresiyle gerçek süresi 0,25 saniyeden ve %10'dan fazla farklı olanlar (`duration_mismatch`) ve ortalama sessizlik oranı raporlanır. ASR manifestinde ayrıca saniye başına karakter oranı aykırı olan kayıtlar (medyanın üçte birinin altı ya da üç katının üstü) listelenir; bunlar çoğu zaman yanlış eşleşmiş transkripttir.

### Veri seti kartı ve datasheet

**Veri seti kartı** doğrulamadan sonra otomatik üretilir: özet, köken (dosya yükleme, Hugging Face ya da Kaggle; alan eşlemesi; türetildiği versiyon; etiketleme projesi), bölme, sınıf dağılımı, uzunluk ve ses istatistikleri, sızıntı taraması ve saklama notu. Kartı elle düzenleyebilirsiniz; düzenlenmiş metin otomatik üretimle ezilmez, **Otomatik karta dön** ile geri alınır.

**Datasheet** sekmesi iki yarıdan oluşur ve ikisi karıştırılmaz:

- **Ölçülen:** platformun kaydı (köken, satır, lisans, sızıntı çifti, azınlık sınıf oranı, platformda etiketlendiyse etiketleme kökeni ve altın örnek isabeti). Düzenlenemez.
- **Beyan:** Gebru ve arkadaşlarının *Datasheets for Datasets* çalışmasından 14 soru, 10'u zorunlu: amaç, oluşturan, örneklerin neyi temsil ettiği, örnekleme, kişisel/hassas veri, bilinen eksikler, toplama yöntemi, rıza ya da hukuki dayanak, temizleme adımları, etiketleme. Sizin veriniz için anlamsız bir soru **Uygulanmaz** olarak işaretlenebilir ama gerekçe yazmak zorunludur.

Zorunlu sorular yanıtsızsa bu veriyle eğitilen modellerin uyum dosyası tamamlanamaz (bkz. [Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller)).

### Sızıntı taraması

**Sızıntı (leakage)**, test ya da doğrulama setindeki bir örneğin eğitim setinde de (birebir ya da çok benzer hâliyle) bulunmasıdır.

Neden tehlikeli: Değerlendirme, modelin *görmediği* örneklerde ne yaptığını ölçmek içindir. Test örneği eğitimde de varsa model onu ezberlemiş olabilir; skor, genelleme yerine ezberi ölçer. Sonuç, sahada tekrarlanmayan iyimser bir sayıdır. Kopyalar çoğu zaman masumdur: aynı şablondan üretilmiş e-postalar, iki kez kaydedilmiş log satırları, aynı soru için biraz farklı yazılmış cevaplar.

Platform taramayı her doğrulamada, her formatta kendiliğinden yapar:

1. Her satırdan formatına göre bir metin çıkarılır: `instruction` için talimat + girdi + çıktı, sohbetlerde tüm mesaj içerikleri, `preference`'ta istem + iki yanıt, `embedding-triplet`'te `anchor` + `positive`, `rerank-pair`'de sorgu + belge, NER'de token'lar, tabloda etiket hariç tüm özellik adları ve değerleri.
2. Metin normalize edilir: Unicode NFKC, küçük harf, noktalama silinir, boşluklar tekleştirilir.
3. Metin 5 kelimelik kayan pencerelere (5-gram "shingle") bölünür.
4. İki satırın benzerliği bu kümelerin Jaccard benzerliğidir: `J(A, B) = |A ∩ B| / |A ∪ B|`.
5. Benzerliği eşiğin (varsayılan `0.8`) üzerinde olan her train–eval çifti sızıntı sayılır.

Sonuç **Sızıntı taraması** olarak görünür: kaç yakın kopya çifti bulunduğu ve en benzer beş çiftin bölümü, benzerlik oranı ve metin önizlemesi. `leaked_eval_ratio`, sızıntılı örnek içeren validation+test satırlarının oranıdır.

> **Teknik ayrıntı:** Her train satırının 128 permütasyonlu bir MinHash imzası çıkarılır ve bir LSH indeksine konur. MinHash'in temel özelliği, iki imzanın bir bileşende eşleşme olasılığının Jaccard benzerliğine eşit olmasıdır; LSH bu sayede her eval satırı için yalnızca aday train satırlarını getirir ve tüm çiftleri karşılaştırmak gerekmez. Adaylar tam Jaccard ile yeniden ölçülür, böylece yanlış pozitif raporlanmaz. LSH olasılıksal bir yöntemdir; genel bilgi olarak, eşiğe çok yakın bir çifti nadiren kaçırabilir. Raporda en fazla 50 çift listelenir; sayı her zaman tamdır.

Sınırlar:

- 5 kelimeden kısa metinlerde tüm metin tek bir parça olur; bu durumda yalnızca normalize edilmiş hâli **tamamen aynı** olan satırlar eşleşir.
- Görsel ve ses sınıflandırmada tarama dosya **yolunu** karşılaştırır, içeriği değil: aynı görüntünün farklı adla iki kez bulunmasını yakalamaz.
- Eşik arayüzde sabit 0.8'dir. Farklı bir eşik (0.5–1.0) yalnızca API ile verilir (`POST /api/v1/dataset-versions/{id}/validate`, `leakage_threshold`).

Sızıntı bulunursa yapılacaklar: çakışan örnekleri temizleyip yeni versiyon açın ya da birbirine bağlı örnekleri aynı bölüme düşürmek için gruplu bölme kullanın (aşağıda).

**Tekrar eden satırlar** ayrı bir sayımdır: normalize edilmiş metni birebir aynı olan satırlar, bölümden bağımsız olarak sayılır. Yüksek tekrar, modelin bazı örnekleri fazladan ağırlıkla öğrenmesi demektir.

## Bölme: train, validation, test

### Neden üç ayrı bölüm

- **Train (eğitim):** Modelin ağırlıkları bu satırlarla güncellenir.
- **Validation (doğrulama):** Eğitim sırasında periyodik ölçüm, erken durdurma ve en iyi checkpoint seçimi bu bölümle yapılır. Kararlar ona bakılarak verildiği için zamanla "dolaylı olarak görülmüş" olur.
- **Test:** Yalnızca sonunda, bir kez ölçmek içindir. Değerlendirmeler varsayılan olarak `test` bölümünü kullanır; bölüm yoksa ya da boşsa başka bir bölüme sessizce düşmez, hata verir.

Platform eğitimde yalnızca `train` bölümünü öğretir, `validation` bölümünü ölçüm için kullanır. Değerlendirme ayrıntıları için [Değerlendirme](/app/docs/degerlendirme) bölümüne bakın.

### Oranlar ve seed

| Alan | Varsayılan | Aralık |
|---|---|---|
| **Eğitim oranı** (`train_ratio`) | 0.8 | 0–1, sıfırdan büyük olmalı |
| **Doğrulama oranı** (`validation_ratio`) | 0.1 | 0–1 |
| **Test oranı** (`test_ratio`) | 0.1 | 0–1 |
| **Seed** (`seed`) | 42 | 0 – 2.147.483.647 |

Üç oranın toplamı tam 1.0 olmalıdır; sayfa toplamı canlı gösterir. Bölme deterministiktir: aynı içerik ve aynı seed her zaman aynı ayrımı üretir, satır sırası değişse bile. Seed'i değiştirmek farklı bir ayrım ve farklı bir `split_hash` üretir.

> **Teknik ayrıntı:** Her satırın içeriğinden bir anahtar (`row_key`, alanların sıralı JSON'unun SHA-256'sı) hesaplanır. `SHA-256(seed + ":" + anahtar)` değerinin ilk 8 baytı [0, 1) aralığında bir sayıya çevrilir. Sayı `train_ratio`'nun altındaysa satır train'e, `train_ratio + validation_ratio`'nun altındaysa validation'a, değilse test'e gider. Sonuç: birebir aynı iki satır her zaman aynı bölüme düşer. Oranlar her satırın bağımsız bir "zar atışıyla" tutturulduğu için **yaklaşıktır**; 100 satırlık bir veri setinde test bölümü 10 değil 7 ya da 13 satır olabilir.

### Tabakalı bölme

**Tabakalı (stratified)** bölme, her sınıfı kendi içinde aynı oranlarla böler; böylece nadir bir sınıf test bölümünden kaybolmaz ve bölümlerdeki sınıf oranları birbirine benzer. Her sınıfın satırları hash sırasına dizilir ve `round(n × oran)` noktalarından kesilir. Çok küçük sınıflarda en az bir örnek eğitimde kalır; bu yüzden birkaç örnekli bir sınıf validation ya da test'te hiç görünmeyebilir.

Arayüzde **Etikete göre tabakala** kutusu yalnızca `text-classification` için görünür ve varsayılan olarak açıktır (`stratify_by = label`). Başka formatlarda (ör. görsel sınıflandırmada `label`) API'deki `split_config.stratify_by` alanını kullanın.

### Gruplu bölme

**Gruplu bölme** (`group_by`), aynı gruba ait satırları aynı bölüme koyar: aynı konuşmacının kayıtları, aynı belgeden çıkarılmış sorular, aynı kullanıcının mesajları. Bu, sızıntının en sinsi türünü önler: model test'te aynı konuşmacının sesini ya da aynı belgenin cümlelerini tanır, genelleme yapmış gibi görünür.

Arayüzde **Konuşmacıya göre grupla** kutusu yalnızca `asr-manifest` için görünür ve varsayılan olarak açıktır (`group_by = speaker_id`). Diğer durumlarda API kullanılır. Grup alanı formatın şeması dışında bir alan da olabilir (ör. satırlarınıza eklediğiniz `kaynak_belge`); doğrulama bu ek alanları korur.

> **Dikkat:** Gruplar bölümlere bütün olarak dağıtılır. Grup sayısı azsa (ör. 4 konuşmacı) bütün gruplar aynı bölüme düşebilir; platform bu durumda `empty_split` uyarısı verir. Grup sayısı bölüm sayısından çok daha fazla olmalıdır. `speaker_id` taşımayan ASR satırlarının hepsi tek bir grup sayılır; veride konuşmacı bilgisi yoksa **Konuşmacıya göre grupla** kutusunu kapatın.

Belirttiğiniz `stratify_by` ya da `group_by` alanı veride hiç yoksa versiyon `split_config_invalid` hatasıyla geçersiz olur ve mevcut alanlar listelenir; yazım hatası sessizce yanlış bir bölmeye dönüşmez. İkisi birlikte verilirse gruplama uygulanır.

### Bölmeyi kendiniz belirlemek

Dışarıdan hazır gelen bir test setiniz varsa (ör. bir kıyaslama setinin resmî test bölümü) dosyaları **Eğitim**, **Doğrulama** ve **Test** rolleriyle yükleyin. Platform bu durumda kendi bölmesini yapmaz; sızıntı taraması yine çalışır.

## Tokenizasyon önizlemesi

LLM şablonlarında (SFT, tercih optimizasyonu, devam eğitimi) eğitim kuyruğa alınmadan önce **Tokenizasyon ve label mask önizlemesi**'nin oluşturulup onaylanması gerekir. Önizleme veri setine değil, veri seti + taban model + şablon ayarları üçlüsüne bağlıdır; bu yüzden [Yeni eğitim](/app/runs/new) formunda yapılır. Burada veri açısından önemini anlatıyoruz; ayarların kendisi [Eğitim parametreleri](/app/docs/egitim-parametreleri) bölümündedir.

### Token nedir

Model metni karakter ya da kelime olarak değil, **token** olarak görür. Token, tokenizer'ın sözlüğündeki bir parçadır: sık bir kelime tek token olabilir, nadir bir kelime ya da Türkçe bir ek birkaç token'a bölünür. Uzunluk sınırları, bellek ve hız hep token sayısıyla ölçülür. Genel bilgi olarak, aynı metin farklı tokenizer'larda farklı sayıda token tutar; bu yüzden önizleme seçtiğiniz taban modelin tokenizer'ıyla yapılır.

### Bağlam uzunluğu ve kırpma

`max_seq_length`, bir örnekte modele verilecek en fazla token sayısıdır (SFT'de varsayılan 1024, aralık 128–1.048.576; gerçek sınırı modelin bağlamı ve bellek belirler: bağlamı aşan değerde ön kontrol uyarır). Daha uzun örnekler **sondan kesilir** (truncation). SFT'de sonda asistan yanıtı ve bitiş token'ı bulunduğu için kesilen şey tam da modelin öğrenmesi gereken kısımdır: yanıtlar yarım kalır, model bitirmeyi öğrenemez. Sınırı çok yüksek tutmak ise belleği ve süreyi artırır.

Önizleme şunları gösterir:

- **Uygulanmış template:** sohbet şablonu uygulanmış ham metin.
- **Token'lar:** her token; **Loss’a dahil** olanlar, **Maskeli (loss dışı)** olanlar ve **Özel token**'lar ayrı işaretlenir.
- Örnek başına **Token sayısı**, **Loss token sayısı**, **Loss oranı** ve **Kesilecek** işareti.
- **Token uzunluğu dağılımı:** en fazla 2.000 satır üzerinde min, max, ortalama, p50/p90/p95/p99 ve **max_seq_length üzerinde** kalan satır sayısı.

Önemli uyarılar: örneklerin %10'undan fazlası kesilecekse `many_truncated_samples`; bir örnekte loss'a giren hiç token yoksa `no_loss_tokens`; satırdan metin çıkarılamadıysa `empty_content`; tüm örneklerin uzunluğu aynıysa `uniform_token_length` (genellikle içerik gelmiyor, yalnızca şablon iskeleti sayılıyor demektir).

> **İpucu:** p95 uzunluğuna bakın. `max_seq_length`'i p95'in biraz üstüne koymak çoğu durumda iyi bir başlangıçtır. Birkaç aşırı uzun örnek varsa onları veriden çıkarmak, sınırı herkes için yükseltmekten genellikle daha ucuzdur.

## Etiketleme

[Etiketleme](/app/labeling) sayfası, hazır bir veri seti versiyonundaki satırları insanlara etiketletir. Çıktı, aynı veri setinin **yeni ve değiştirilemez bir versiyonudur**; kaynak versiyonun üzerine yazılmaz.

### Görev türleri ve proje oluşturma

| Görev tipi | Kaynak format | Etiketleyici ne yapar | Çıktı |
|---|---|---|---|
| **Metin sınıflandırma** | `text-classification` | Şemadaki etiketlerden birini (ya da **Çoklu etiket** açıksa birkaçını) seçer | `label` alanı güncellenmiş satırlar |
| **Transcript düzeltme** | `asr-manifest` | Sesi dinler, **Orijinal metin**'i düzeltir | `text` alanı düzeltilmiş manifest + ses dosyaları |

Üçüncü bir tür, **Yargıç puanlama (insan referansı)**, bir değerlendirmeden üretilir ve veri seti versiyonu üretmez (aşağıda).

**Etiketleme projesi oluştur** penceresinde: **Proje adı**, **Görev tipi**, veri seti ve **Kaynak veri seti versiyonu** (hazır olmalı), metin sınıflandırmada **Etiketler** (virgülle ayrılır, 2–30 etiket) ve **Çoklu etiket**. Etiket şeması proje oluşturulduktan sonra değiştirilemez. Bir proje en fazla 100.000 satır içerebilir.

> **Not:** Kaynak `text-classification` formatında olduğu için doğrulama her satırda `label` ister. Henüz etiketlenmemiş metinler için geçici bir değer (ör. `"etiketsiz"`) kullanmanız gerekir; bu değer çalışma alanında **Gerçek** satırında görünür ve doğrulamada `single_class` uyarısı üretir. Mevcut etiketleri gözden geçirme işinde bu satır yararlıdır; bağımsız etiketleme istiyorsanız etiketleyicinin ona demirlenebileceğini akılda tutun.

### Çalışma alanı ve kısayollar

Sıradaki bekleyen görev otomatik gelir. Klavye kısayolları:

| Tuş | İşlem |
|---|---|
| `1`–`9` | İlk dokuz etiketten birini seç (çoklu etikette aç/kapat) |
| `Enter` | **Etiketle** (kaydet) |
| `U` | **Belirsiz işaretle** |
| `S` | **Atla** |
| `Ctrl+Enter` | Metin kutusundayken kaydet |

Transcript düzeltmede ses oynatıcısı, **Orijinal metin** ve düzenlenebilir **Metin** alanı vardır. İlerleme çubuğu etiketlenen, **Atlanan**, **Belirsiz** ve **Kalan** sayılarını gösterir. **Belirsiz** işaretlenen ve atlanan görevler çıktıya girmez. Atlanan görev sıraya geri dönmez ama sonradan etiketlenebilir; etiketlenmiş bir görev atlanamaz (etiketi değiştirmek için yeniden etiketleyin) ve dışa aktarılıp kapanan projede görev atlanmaz.

### Yönerge ve altın örnekler

**Etiketleme yönergesi** çalışma alanının en üstünde görünür. Yazılı olmayan bir yönerge, her etiketleyicinin kafasındaki farklı bir yönergedir; etiketler arası tutarsızlığın en yaygın kaynağı budur.

**Altın örnekler**, doğru cevabı bilinen görevlerdir ve kuyruğa sıradan görevlerden ayırt edilemeyecek şekilde karışır. **Altın örnek isabeti** ilerleme çubuğunun altında görünür; yanlış cevaplanan örnekler tek tek listelenir. Yanlışlar farklı örneklere dağılmışsa sorun etiketleyicilerin dikkatindedir; herkes **aynı** örnekte yanılıyorsa sorun yönergededir: o örnek, yönergeden çıkarılamayan bir karar istiyordur.

Yönerge (`guideline_md`, en fazla 20.000 karakter) ve altın örnekler (`golden_examples`, en fazla 200) şu an proje oluşturma penceresinde değil, API ile verilir: `POST /api/v1/labeling/projects`. Altın örneğin beklenen cevabı şemadan geçmek zorundadır.

### Birden fazla etiketleyici ve uyum

Aynı projede birden çok kişi çalışabilir. Görevler kişiye atanmaz; herkes sıradaki bekleyen görevi alır. **Her görevde tek bir etiket saklanır**: aynı görevi sonradan etiketleyen kişi öncekinin üzerine yazar. Bu yüzden platform etiketleme projelerinde etiketleyiciler arası uyum (inter-annotator agreement) hesaplamaz.

Uyum ölçüsü platformda **yargıç–insan** karşılaştırmasında kullanılır. Tamamlanmış bir LLM-as-judge değerlendirmesinden bir **Yargıç puanlama (insan referansı)** projesi üretilir (varsayılan 50 örnek, seed 42); insanlar yargıcın puanını görmeden aynı örnekleri puanlar ve aradaki **Cohen kappa** hesaplanır:

`κ = (p_gözlenen − p_şans) / (1 − p_şans)`

Ham eşleşme oranı, iki tarafın rastgele de aynı cevabı verebileceğini yok sayar; kappa şansa düşen kısmı çıkarır. 0 "şanstan iyi değil", 1 "tam uyum", negatif "şanstan kötü" demektir. Puan ölçeği sıralı olduğu için **doğrusal ağırlıklı** kappa kullanılır: 4 yerine 5 demek, 1 yerine 5 demekten daha küçük bir anlaşmazlık sayılır. 20 örneğin altında sonuç "yetersiz örnek" olarak işaretlenir; pratik taban 0,60, kritik alanlarda 0,85'tir. **Belirsiz** olarak işaretlenen bir puanlama puan sayılmaz ve hesaba katılmaz. Ayrıntılar [Değerlendirme](/app/docs/degerlendirme) bölümündedir.

### Label Studio ile alışveriş

**Label Studio JSON indir** görevleri (varsa etiketleriyle) Label Studio biçiminde verir; dışarıda çalışmak için kullanılır. **Label Studio JSON yükle** dışarıda yapılan etiketleri görev numarasıyla eşleyip geri alır; her görevin ilk etiket sonucu okunur ve şemaya uymayanlar hata olarak raporlanır.

### Etiketlerden yeni versiyon üretme

**Yeni veri seti versiyonu üret** düğmesi:

1. Etiketlenmiş (belirsiz olmayan) görevleri kaynak satırın diğer alanlarıyla birlikte `labeled.jsonl` dosyasına yazar. Etiketlenmemiş, atlanan ve belirsiz görevler **çıktıya girmez**.
2. Aynı veri setinde yeni bir versiyon açar; kökenine kaynak versiyonu, etiketleme projesini ve şemayı yazar.
3. Transcript düzeltmede ilgili ses dosyalarını yeni versiyona kopyalar.
4. Kaynak versiyonun bölme ayarını devralır ve doğrulamayı kendiliğinden başlatır.

Bu işlem bir kez yapılır: proje **Tamamlandı** durumuna geçer ve etiketlemeye kapanır.

## Silme, arşivleme ve saklama

### Arşivleme ve kalıcı silme

| İşlem | Kim | Ne olur |
|---|---|---|
| **Arşivle** | Bakımcı, Sahip ya da yönetici (`dataset:delete`) | Veri seti listelerden kalkar, salt-okunur olur. Dosyalar **silinmez**, ad kilitli kalır |
| **Kalıcı olarak sil** | Bakımcı, Sahip ya da yönetici (`dataset:delete`) | Tüm versiyonlar ve dosyalar nesne deposundan silinir; geri alınamaz |
| **Versiyonu sil** | Katkıcı ve üstü (hazır versiyonda Bakımcı, Sahip ya da yönetici) | Tek versiyonun dosyaları silinir; veri setinin tek versiyonu silinemez |
| **Dosyayı sil** | Katkıcı ve üstü | Yalnızca henüz hazır olmayan versiyonda |

Arşivleme ve kalıcı silme veri setinin adını birebir yazmanızı, versiyon silme `<veri seti adı> v<no>` yazmanızı ister. Bu işlemlerin hepsi denetim kaydına yazılır. Nesne deposu diski gecikmeli boşaltabilir; boş alan hemen artmayabilir.

Bir eğitimde, hiperparametre taramasında, değerlendirme paketinde, etiketleme projesinde ya da RAG korpusunda kullanılan versiyon **silinemez** (`version_in_use`): silinseydi modelin "hangi veriyle eğitildi, hangi veriyle ölçüldü" kaydı kopardı. Eğitim kayıtları platformdan silinmediği için, bir eğitimde kullanılmış veri kalıcı olarak silinemez; yalnızca arşivlenebilir.

### Gizlilik sınıfı

**Sınıflandırma** dört düzeydir: **Herkese açık**, **Kurum içi** (varsayılan), **Gizli**, **Kısıtlı**. **Kısıtlı** veri setlerinde süreli indirme bağlantısı varsayılan olarak 5 dakika geçerlidir (diğerlerinde 1 saat) ve satır içeriğine her erişim (önizleme, etiketleme görevi, ses dosyası) denetim kaydına yazılır. Sınıf **Detay** sekmesindeki **Yönetim** panelinden değiştirilebilir; değişiklik de denetime yazılır. Roller ve denetim için [Yönetim ve güvenlik](/app/docs/yonetim) bölümüne bakın.

### Saklama ve kişisel veri

**Saklama notu** serbest metindir: verinin ne kadar süre tutulacağını ve kimin sorumlu olduğunu yazarsınız. Not veri seti kartında görünür; platform bu nota göre otomatik silme **yapmaz**. Veriyi zamanında silmek elle yapılan bir iştir.

> **Dikkat:** Platform otomatik anonimleştirme yapmaz. **Anonimleştirme yapıldı** kutusu bir beyandır, denetim değildir. Kişisel veri (ad, T.C. kimlik numarası, e-posta, telefon, IP adresi, konum, sağlık bilgisi) içeren veriyi yüklemeden önce temizleyin ya da maskeleyin. Bir eğitimde kullanılan veri sonradan silinemeyeceği için, silme talebi gelebilecek kişisel veriyi eğitim verisine koymamak en güvenli yoldur. KVKK gibi düzenlemelere uygunluk veriyi yükleyenin sorumluluğundadır; datasheet'teki kişisel veri ve rıza sorularını dürüstçe yanıtlayın.

## İyi veri pratikleri

Bu bölümdeki sayılar platform kuralı değil, **genel ML bilgisidir**; görevin zorluğuna, taban modele ve verinin kalitesine göre çok değişir. Platformun kendi uyarı eşikleri ayrıca belirtilmiştir.

### Ne kadar veri gerekir

| Görev | Kaba başlangıç noktası (genel bilgi) | Platformun uyarısı |
|---|---|---|
| LLM SFT (LoRA) | Birkaç yüz ile birkaç bin özenli örnek; biçim ve üslup öğretmek için çoğu zaman yeterli. Literatürde (LIMA, 2023) yaklaşık 1.000 seçilmiş örnekle iyi sonuçlar raporlanmıştır | — |
| Tercih optimizasyonu | Birkaç yüz ile birkaç bin çift | `length_bias` |
| Devam eğitimi | Milyonlarca token mertebesi; az veriyle etkisi zayıftır | 500 bin karakterin altında `small_corpus` |
| Metin / görsel / ses sınıflandırma | Sınıf başına en az birkaç yüz örnek iyi bir hedeftir; kolay görevlerde daha azı yetebilir | Azınlık sınıfı %1 (metin) / %2 (görsel) altında `severe_class_imbalance` |
| NER | Birkaç yüz ile birkaç bin cümle; her varlık türü için yeterli örnek | `broken_bio_sequence` |
| Embedding / rerank | Birkaç bin çift; rerank'te sorgu başına birden çok belge | Sorgu başına 2'den az belgede `too_few_pairs_per_query` |
| ASR (Whisper LoRA) | Saatler mertebesinde ses | Toplam 10 dakikanın altında `small_corpus` |

Genel kural: az ama temiz veri, çok ama gürültülü veriden iyidir. SFT modele yeni bilgi öğretmenin verimli bir yolu değildir; güncel ya da kurum içi bilgiyi modele sordurmak için [RAG — Bilgi erişimi](/app/docs/rag) bölümüne bakın.

### Sınıf dengesizliği

Bir sınıf verinin %98'iyse, her şeye o sınıfı diyen model %98 accuracy alır ve hiçbir işe yaramaz. Yapılacaklar:

- **Sınıf dağılımı** grafiğine bakın; ölçüm için accuracy yerine sınıf başına precision/recall, macro-F1 ya da PR-AUC kullanın.
- Tabakalı bölme kullanın ki nadir sınıf test'te de bulunsun.
- Sınıflandırma şablonlarındaki `class_weighting = balanced` ayarı nadir sınıfın kaybını ağırlıklandırır (metin, NER, görsel ve ses sınıflandırmada varsayılan `none`, tablo sınıflandırmada `balanced`; bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri)).
- Mümkünse nadir sınıftan daha fazla gerçek örnek toplayın; genel bilgi olarak bu, yeniden örneklemeden çoğu zaman daha etkilidir.

### Gürültülü etiketler

Yanlış etiketler modelin öğrenebileceği tavanı düşürür ve test setindeyse ölçümü bozar. Belirtileri: modelin "yanlış" bulduğu örneklerin aslında doğru olması, altın örnek isabetinin düşük olması, aynı metne farklı etiketler verilmiş olması. Çare: net bir yönerge, altın örnekler, tartışmalı örneklerde **Belirsiz işaretle** (belirsiz görevler çıktıya girmez) ve test setini eğitim setinden daha özenli etiketlemek.

### Çeşitlilik ve kapsam

Model, eğitim verisinde gördüğü dağılıma genelleşir. Sahada karşılaşacağınız durumları kapsayın: farklı uzunluklar, üsluplar, kaynaklar, zaman aralıkları, konuşmacılar, aksanlar, görüntü koşulları. Aynı şablondan üretilmiş binlerce örnek, yüz farklı gerçek örnekten daha az bilgi taşıyabilir; **Tekrar eden satırlar** sayısı ve sızıntı taraması bu konuda ilk ipucudur. Datasheet'teki "bilinen eksikler" sorusu, kapsamadığınız grupları kayda geçirmek içindir.

### Sohbet verisinde sistem istemi

Sistem istemi modelin rolünü ve üslubunu belirler. Eğitimde kullandığınız sistem istemini çıkarımda da kullanın; ikisi farklıysa model eğitimde öğrendiği davranışı tam göstermeyebilir. Platformda üç yol vardır:

- Şablonun `system_prompt` ayarı: `instruction` satırlarının hepsine eklenir; `messages`/`sharegpt` satırlarında ise yalnızca satırda sistem mesajı yoksa eklenir.
- Satıra özel sistem mesajı: `messages`/`sharegpt` içinde ilk mesaj olarak.
- `preference` satırındaki `system` alanı o satır için şablon ayarının yerine geçer.

### Sohbet şablonu uyumu

Her sohbet modelinin, rolleri özel token'larla ayıran kendi **chat template**'i vardır. SFT verisi bu şablonla metne çevrilir; çıkarımda da aynı şablon kullanılmalıdır. Platform varsayılan olarak taban modelin şablonunu kullanır (`chat_template_source = base_model`); taban modelin şablonu yoksa özel şablon girmeniz istenir. Tokenizasyon önizlemesindeki **Uygulanmış template** alanı, verinizin modele tam olarak nasıl gittiğini gösterir: rol başlıklarını, bitiş token'ını ve hangi kısmın loss'a girdiğini orada kontrol edin. Varsayılan `train_on_completions_only = true` ile yalnızca asistan yanıtları loss'a girer; kullanıcı ve sistem mesajları maskelenir.

## Kontrol listesi

- Dosya UTF-8, satır başına bir JSON nesnesi (ya da tek bir JSON dizisi).
- Format, kullanmak istediğiniz şablonun kabul ettiği format.
- Format tespiti örnek satırların tamamını geçerli buluyor.
- Görsel/ses veride manifestteki her dosya **Medya (asset)** rolüyle yüklendi; dosya adları benzersiz.
- Sınıflandırmada tabakalama açık; birbirine bağlı örnekler (konuşmacı, belge, kullanıcı) için gruplu bölme düşünüldü.
- Versiyon **Hazır**; uyarılar, özellikle `split_leakage` ve `empty_split`, okundu.
- Sınıf dağılımı ve uzunluk dağılımı beklentiyle uyumlu.
- Gizlilik sınıfı, lisans ve saklama notu girildi; kişisel veri temizlendi.
- Datasheet'in zorunlu soruları yanıtlandı.
- LLM şablonlarında tokenizasyon önizlemesi incelendi: kesilen örnek oranı düşük, loss maskesi doğru.
