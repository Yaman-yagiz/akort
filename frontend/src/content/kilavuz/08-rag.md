# RAG — Bilgi erişimi

Bu bölüm RAG'i (Retrieval-Augmented Generation, getirmeyle zenginleştirilmiş üretim), ince ayarın yerine ya da yanında ne zaman kullanıldığını ve Akort'un **Retrieval** sayfasında bir RAG boru hattını uçtan uca nasıl kurup ölçeceğinizi anlatır. Parçalama, gömme, arama stratejileri, yeniden sıralama, yanıt üretimi ve retrieval metrikleri platformdaki varsayılanlarıyla birlikte tek tek ele alınır.

## RAG nedir?

Bir dil modeli yalnızca eğitimde gördüğü bilgiyi "bilir". RAG, modele soruyu sormadan önce bir belge koleksiyonundan (korpus) soruyla ilgili parçaları **getirir** ve bu parçaları istemin içine koyar. Model yanıtı bu bağlamdan üretir.

Benzetme: kapalı kitap sınavı yerine açık kitap sınavı. Modelin ezberi yerine, doğru sayfayı bulup okuma yeteneğine güvenirsiniz. Bu yüzden RAG'in kalitesi iki ayrı soruya bölünür:

1. **Getirme (retrieval):** Doğru parça gerçekten ilk sıralara geldi mi?
2. **Üretim (generation):** Model, getirilen parçalardan doğru yanıtı çıkardı mı?

Getirme başarısızsa en iyi model bile doğru yanıtı veremez. Akort'un RAG desteği bu yüzden önce getirmeyi ölçer; yanıt üretimi isteğe bağlı ikinci adımdır.

## Ne zaman RAG, ne zaman ince ayar?

Bu tablo genel ML pratiğini özetler; platforma özgü bir kural değildir.

| İhtiyaç | RAG | İnce ayar |
|---|---|---|
| Sık değişen bilgi (mevzuat, ürün belgesi, zafiyet kayıtları) | Uygun: belgeyi güncellersiniz, modeli yeniden eğitmezsiniz | Zayıf: her güncellemede yeniden eğitim |
| Yanıtın hangi belgeye dayandığını göstermek | Uygun: getirilen parçalar bilinir | Zayıf: bilgi ağırlıklara gömülüdür |
| Halüsinasyonu azaltmak | Yardımcı olur (model bağlama bağlanır) ama ortadan kaldırmaz | Tek başına çözmez |
| Biçim, ton, görev davranışı (ör. belirli bir şablonda yanıt) | Zayıf | Uygun |
| Alanın jargonunu "anlamak" (ör. arama modelinin) | Gömme modelini ince ayarlayarak | Uygun |

> **Not:** Ölçülmüş bir örnek (Türkçe hukuk soru-cevap verisi, Qwen2.5 1.5B, 200 test sorusu): RAG ile taban modelin ROUGE-L'i 0,301, aynı veriyle 3 epoch ince ayarlanmış modelinki 0,309 çıktı; fark gürültü düzeyinde. Kapalı kitapta ince ayar belirgin fark yarattı: 0,107'ye karşı 0,243. Aynı ince ayar, 12 talimat izleme sınamasında geçilen sayısını 5'ten 0'a düşürdü. RAG ile kullanılan taban model ise talimatlara uymayı sürdürerek aynı kalitede cevap verdi. Ayrıntı: [Talimat koruma karışımı](/app/docs/egitim-parametreleri#talimat-koruma-karisimi-instruction-mix) ve [Talimat izleme koruması](/app/docs/egitim-parametreleri#talimat-izleme-korumasi-instruction-guard).

Çoğu gerçek sistemde ikisi birlikte kullanılır: üretici model görev davranışı için ince ayarlanır, bilgi RAG ile verilir; getirme bileşenleri (gömme modeli ve yeniden sıralayıcı) ise kendi verinizle ince ayarlanabilir. Akort bu getirme bileşenlerinin ikisini de eğitir (bkz. [Kendi embedding ve reranker modelinizi eğitmek](/app/docs/rag#kendi-embedding-ve-reranker-modelinizi-egitmek)).

## Platformda RAG'in kapsamı

> **Not:** Retrieval sayfası bir ölçüm aracıdır. Kurduğunuz indeksi denemek için çıkarım oturumunun sohbet ekranında **Belgelerle sohbet** vardır (bkz. [Belgelerle sohbet](/app/docs/rag#belgelerle-sohbet)). İkisi de geliştirme amaçlıdır: kurumlara açık, sürekli çalışan bir RAG servisi yoktur.

Sayfanın yanıtladığı soru şudur: *"İnce ayarladığım gömme modeli (ya da seçtiğim arama stratejisi, parçalama ayarı, yeniden sıralayıcı) bu korpusta gerçekten daha iyi getiriyor mu?"*

Sayfa kenar çubuğunda **Retrieval** adıyla, [Retrieval](/app/rag) adresindedir. Üstte bir **Korpus** seçici, altında soldan sağa bir akış oluşturan beş sekme vardır: **Korpuslar**, **İndeksler**, **Sorgu kümeleri**, **Değerlendirmeler** ve **İki değerlendirmeyi karşılaştır**. Korpus, indeks, sorgu kümesi ve değerlendirme oluşturmak `rag:run` (Katkıcı ve üstü), korpusu silmek `dataset:delete` (Bakımcı, Sahip) ister.

## Boru hattı bir bakışta

```
veri seti versiyonu (JSONL)
  → korpus: parçalama (parça boyutu, çakışma, isteğe bağlı bağlam öneki)
  → indeks: her parçanın gömmesi (gömme modeli, önek, normalize) → pgvector
  → sorgu kümesi: sorgular + ilgili parça numaraları (+ isteğe bağlı referans yanıt)
  → değerlendirme: sorgu gömme → arama (anlamsal / anahtar kelime / hibrit)
                  → isteğe bağlı yeniden sıralama (cross-encoder)
                  → ilk K parça → retrieval metrikleri
                  → isteğe bağlı: ilk N parça + soru → çıkarım oturumu → yanıt → yanıt metrikleri
  → karşılaştırma: aynı sorgu kümesindeki iki değerlendirme yan yana
```

## Korpus: belgeden parçaya

### Kaynak veri

Korpus, doğrulanmış (`ready`) bir veri seti versiyonundan oluşturulur. Versiyonun manifest ve medya (asset) dışındaki **bütün** JSONL dosyalarının satırları okunur; bölüm (train/validation/test) ayrımı gözetilmez. Her satırın **Metin alanı** (varsayılan `text`) belge metnidir; bu alanı taşımayan ya da metin olmayan satırlar atlanır, JSON olarak okunamayan satırlar da atlanır.

Korpus oluşturulunca parçalar veritabanına yazılır ve her parçaya 0'dan başlayan bir **sıra numarası** (*ordinal*) verilir. Sorgu kümeleri ilgili parçaları bu numarayla gösterir.

> **Dikkat:** Parçalama geri alınamaz bir karardır. Ayarları değiştirmek için yeni bir korpus kurarsınız ve yeni korpusta parça numaraları değişir; eski sorgu kümesi yeni korpusta kullanılamaz (bkz. [Sık sorunlar](/app/docs/rag#sik-sorunlar)).

### Parçalama nasıl çalışır?

Belgeleri parçalamanın nedeni şudur: gömme modelleri sınırlı uzunlukta metin okur ve uzun bir belgenin tek bir vektörü, içindeki pek çok konunun ortalaması olur. Küçük, tek konulu parçalar hem modelin sınırına sığar hem de daha keskin vektörler üretir.

Platformun parçalayıcısı (`services/rag.py · split_text`):

1. Belge parça boyutuna sığıyorsa tek parça olur.
2. Sığmıyorsa metin cümlelere ve paragraflara bölünür. Cümle sınırı, `.`, `!` ya da `?` işaretinden sonra gelen ve küçük harfle devam etmeyen boşluktur; boş satır (iki satır sonu) her zaman sınırdır.
3. Cümleler, parça boyutunu aşmayacak şekilde art arda eklenir.
4. Tek başına parça boyutunu aşan bir cümle (ya da cümle sınırı olmayan uzun blok) karakter bazında kayan pencereyle bölünür.
5. Hiçbir parça, bağlam öneki dahil, parça boyutunu aşmaz.

Cümle bölücü Türkçeye uyarlanmıştır: sıra sayıları (`"Bu 2. cümledir"`, `"2024. yılında"`), unvan ve kısaltmalar (`Prof.`, `Dr.`, `Doç.`, `bkz.`, `örn.`), ad baş harfleri (`A. Yılmaz`) ve Roma rakamlı sıra sayıları (`II. Dünya`) cümleyi bitirmez.

### Parça boyutu (`chunk_size`)

- **Ne yapar:** Parça başına azami **karakter** sayısı (token değil).
- **Varsayılan / aralık:** 512; 64–4000 (arayüzde 64'lük adımlarla).
- **Artırırsanız:** Her parça daha fazla bağlam taşır, parça sayısı ve indeks maliyeti düşer; ama vektör birden çok konunun ortalamasına dönüşür ve gömme modelinin azami uzunluğunu aşan kısım kesilir (model o metni hiç görmez).
- **Azaltırsanız:** Vektörler keskinleşir; ama bir yanıt iki parçaya bölünebilir ve tek parça yanıtı taşımaz hale gelir.
- **Tipik değerler (genel pratik):** Kısa SSS ve kayıt metinleri için 256–512, uzun teknik belgeler için 512–1500 karakter. Platformun token tahmini `karakter / 4`'tür; gerçek token sayısı modelin tokenizer'ına göre değişir.
- **Ne zaman değiştirilir:** İndeks ayrıntısında **Kesilen parçalar** sıfırdan büyükse küçültün; sorgu bazında kırılımda yanıtın sistematik olarak iki parçaya bölündüğünü görüyorsanız büyütün ya da çakışmayı artırın.

### Parça çakışması (`chunk_overlap`)

- **Ne yapar:** Komşu parçalar arasında tekrarlanan metin miktarı (karakter). Sınırda kalan bir bilginin iki parçaya bölünüp kaybolmasını önler.
- **Varsayılan / aralık:** Arayüzde 64; 0–1000 ve parça boyutundan küçük olmalı (aksi halde `invalid_chunk_overlap`).
- **Platformdaki davranış:** Çakışma karakter dilimi olarak değil, **tam cümle** olarak taşınır: önceki parçanın sonundan, çakışma bütçesine sığan son cümleler sonraki parçanın başına eklenir. Tek bir cümle bile sığmıyorsa çakışma uygulanmaz; yarım cümle taşınmaz. Cümle sınırı olmayan uzun bloklarda ise karakter penceresi `parça boyutu − çakışma` adımıyla ilerler.
- **Sık hata:** Çakışmayı tipik cümle uzunluğundan küçük vermek. Bu durumda çakışma neredeyse hiç uygulanmaz ve önizleme `overlap_ineffective` uyarısı verir. Çakışmayı parça boyutunun yarısından büyük vermek ise indeks ve gömme maliyetini yaklaşık iki katına çıkarır (`overlap_over_half`).

### Bağlam zenginleştirme

Bir parça tek başına alındığında hangi belgeden geldiği kaybolabilir: "Azaltma: etkilenen modülü devre dışı bırakın" cümlesi hangi zafiyetten söz ettiğini söylemez. Bağlam zenginleştirme, belgenin üst bilgisini her parçanın başına bir önek olarak ekler:

- **Bağlam alanları** (`context_fields`): Satırdaki alan adları, virgülle (ör. `title, section`); en fazla 5 alan.
- **Belge başlığını her parçaya ekle** (`context_from_heading`): Belgenin ilk satırını başlık sayar (ilk satır 200 karakterden uzunsa başlık sayılmaz).

Önek, parçanın bütçesinden yer kaplar: içerik payı `parça boyutu − önek uzunluğu` olur ve önek parça boyutunun en fazla %40'ını kaplayabilir (sığmayan bağlam parçası atılır, yarım kesilmez). Önek bütçeyi daraltınca çakışma da en fazla daralan bütçenin yarısına indirilir (`overlap_clamped_by_context`).

İkisi de varsayılan olarak kapalıdır, çünkü bir bedeli vardır: aynı önek çok sayıda parçada tekrarlandığında o parçaların gömmeleri birbirine yakınsar ve anlamsal arama hangisinin daha ilgili olduğunu ayırt edemez (*bağlam seyrelmesi*). Sentetik bir güvenlik korpusunda yapılan bir ölçümde başlık eklemek anlamsal nDCG'yi 0,166'dan 0,067'ye düşürdü, anahtar kelime aramasını değiştirmedi. Bu sonuç korpusa bağlıdır; kendi korpusunuzda iki korpus kurup ölçün.

> **İpucu:** Bağlam zenginleştirme özellikle anahtar kelime ve hibrit aramada işe yarayabilir: başlıktaki bir kimlik (ör. bir CVE numarası) her parçada aranabilir hale gelir. Önizlemedeki **Bağlam payı** %30'u geçiyorsa (`context_dominates`) önek parçaya baskın çıkıyor demektir.

### Parça önizlemesi ve uyarılar

Korpus formunun yanındaki **Parça önizlemesi**, ayarları değiştirdiğiniz anda versiyonun ilk 200 satırını aynı parçalama fonksiyonundan geçirir ve ilk 8 parçayı gösterir; hiçbir şey kaydedilmez. Gösterilenler: parça sayısı (örnek tüm veriyi kapsamıyorsa tahmini toplam), **Ort. karakter**, **Token / parça**, **Bağlam payı**, **Örnek satır**.

| Uyarı | Anlamı | Ne yapmalı |
|---|---|---|
| `text_field_not_found` | Hiçbir satırda bu alan yok | Önizlemede listelenen alanlardan doğrusunu seçin |
| `text_field_missing_in_some_rows` | Bazı satırlar atlanacak | Veri temizliğini kontrol edin |
| `no_chunks` | Bu ayarlarla hiç parça çıkmıyor | Metin alanını ve veriyi kontrol edin |
| `overlap_over_half` | Çakışma parça boyutunun yarısından fazla | Çakışmayı azaltın |
| `overlap_ineffective` | Çakışma belge içi sınırların %20'sinden azında uygulanabildi | Çakışmayı cümle boyunun üstüne çıkarın ya da çakışmasızlığı kabul edin |
| `overlap_clamped_by_context` | Bağlam öneki yüzünden çakışma kırpıldı | Parça boyutunu büyütün ya da bağlamı kısaltın |
| `context_not_applied` | Bağlam istendi ama hiçbir parçaya eklenemedi | Alan adlarını ve uzunluğunu kontrol edin |
| `context_dominates` | Bağlam parça metninin %30'undan fazlası | Bağlamı kısaltın ya da parça boyutunu büyütün |

## İndeks: gömme (embedding)

Gömme modeli, bir metni sabit uzunlukta bir sayı vektörüne çevirir; anlamca yakın metinlerin vektörleri birbirine yakın düşer. İndeks, bir korpusun bütün parçalarının tek bir modelle üretilmiş vektörleridir. Aynı korpus birden çok modelle indekslenebilir; karşılaştırmanın bütün anlamı da budur.

### İndeks oluşturma

**İndeksler** sekmesindeki **Bir modelle indeksle** paneli iki alan ister:

- **Etiket:** Bu indekse verdiğiniz ad ("taban model", "v3 ince ayarlı"). Korpus içinde benzersiz olmalı.
- **Gömme modeli:** Listeden katalogdaki bir gömme modeli, bu projede eğittiğiniz bir gömme modeli versiyonu ya da **Hugging Face kimliği gir…** (varsayılan `sentence-transformers/all-MiniLM-L6-v2`). Elle kimlikte dosya yolu, URL, `..` ya da `~` kabul edilmez (`invalid_model_ref`).

İndeks **Bekliyor** → **Çalışıyor** → **Hazır** / **Başarısız** / **İptal edildi** durumlarından geçer. Tabloda boyut, gömülen parça sayısı ve gömmenin çalıştığı cihaz (**GPU** / **CPU**) görünür; bir satıra tıklayınca **İndeks ayrıntısı** paneli açılır.

Süren bir indekslemeyi ya da değerlendirmeyi durum sütunundaki **İptal et** durdurur. Kuyruktaki iş hemen iptal edilir; çalışan işin konteyneri birkaç saniye içinde durdurulur ve sonuç yazılmaz. İptal edilen yeniden indekslemede indeksin önceki vektörleri silinmez. API: `POST /api/v1/rag/indexes/<indeks>/cancel` ve `POST /api/v1/rag/evaluations/<değerlendirme>/cancel`; bitmiş işte `409 rag_terminal`.

API'de (`POST /api/v1/rag/corpora/<korpus>/indexes`) karşılıkları `base_model_id` (katalogdaki taban model, yöneticinin tanımladığı yerel yol dahil), `model_version_id` (platformda eğittiğiniz versiyon) ve `model_ref`'tir. Model versiyonu yalnızca `embedding-finetune` şablonuyla eğitilmişse kabul edilir (`model_version_template_mismatch`); ağırlıkları kaynak checkpoint'ten indirilir.

> **Teknik ayrıntı:** Gömme, ayrı bir konteynerde (`akort/rag-index:1`, `training/rag_index/embed.py`) `sentence-transformers` ile, 64'lük toplu işlerle üretilir. GPU zorunlu değildir. `RAG_DEVICE=auto` (varsayılan) iken GPU şeridinde eğitim, değerlendirme, GPU dışa aktarımı ya da açık çıkarım oturumu yoksa iş GPU kuyruğuna gider ve konteyner GPU alır; GPU meşgulse CPU kuyruğuna gider. Birleşik bellekli tek şeritli kurulumda (DGX Spark) bütün konteyner işleriyle aynı kuyruğa girer ve GPU alır. Konteyner çalıştığı cihazı bildirir; kayıtta `device` olarak durur. Vektör boyutu modelden okunur.

### Hangi gömme modeli?

Katalogdaki gömme modelleri:

| Model | Hub kimliği | Gizli boyut | Bağlam | Not |
|---|---|---|---|---|
| Multilingual E5 Small | `intfloat/multilingual-e5-small` | 384 | 512 | Çok dilli, küçük; e5 önekleri otomatik |
| BGE-M3 | `BAAI/bge-m3` | 1024 | 8192 | Çok dilli; katalogda bellek ölçümü yok |

Arayüzdeki varsayılan `all-MiniLM-L6-v2` hızlı bir başlangıç noktasıdır, ancak genel bilgi olarak İngilizce ağırlıklı veriyle eğitilmiştir; Türkçe korpuslarda çok dilli bir modeli de indeksleyip karşılaştırın (bkz. [Sık sorunlar](/app/docs/rag#sik-sorunlar)).

### Önek mantığı (e5: `query:` / `passage:`)

Bazı model aileleri, eğitildikleri biçim gereği belge ve sorguyu farklı öneklerle bekler. e5 ailesinde belge `"passage: "`, sorgu `"query: "` ile başlamalıdır; önek verilmezse model olduğundan kötü ölçülür (bir e5-base ölçümünde recall@10 öneksiz 0,888, önekle 0,912 çıktı).

Platform öneki **otomatik** seçer:

- Model adı ayrı bir `e5` parçası içeriyorsa (ör. `intfloat/multilingual-e5-small`, `intfloat/e5-base-v2`) **e5** politikası uygulanır: parçalara `"passage: "`, sorgulara `"query: "`.
- Adında `instruct` geçen e5 sürümleri öneksiz kalır; onların istediği görev tanımlı biçim uydurulmaz.
- Diğer bütün modeller (BGE-M3, MiniLM dahil) öneksizdir.
- İnce ayarlı bir model versiyonunda politika, versiyonun taban modelinin adından çıkarılır.

Uygulanan politika indeks kaydına yazılır ve sorgular değerlendirmede **aynı** politikanın sorgu tarafıyla gömülür. İndeks ayrıntısındaki **Önek politikası**, **Parça öneki** ve **Sorgu öneki** alanları bunu gösterir.

### Normalize ve benzerlik ölçüsü

Vektörler varsayılan olarak **L2 normalize** edilir (birim uzunluk; arayüz her zaman normalize indeks kurar, API'de `normalized: false` verilebilir). Arama **kosinüs benzerliği** kullanır:

```
kosinüs(a, b) = (a · b) / (‖a‖ × ‖b‖)      benzerlik = 1 − kosinüs uzaklığı
```

Normalize vektörlerde kosinüs benzerliği iç çarpıma eşittir (genel bilgi). Sorgu bazında kırılımda her parçanın yanında görünen sayı, anlamsal aramada bu benzerliktir.

### Kesme (truncation) ölçümü

Her gömme modelinin bir azami dizi uzunluğu (token) vardır; bunu aşan metin uyarısız kesilir ve sonu gömmeye hiç girmez. Platform, gömmeden önce her parçanın token sayısını modelin kendi tokenizer'ıyla sayar ve indeks ayrıntısında gösterir:

- **Modelin azami dizi uzunluğu (token)**
- **Kesilen parçalar:** Kaç parçanın bu sınırı aştığı.
- **Modelin bir parçada gördüğü ortalama pay:** `ortalama( min(1, azami uzunluk / token sayısı) )`.

Kesilen parça varsa panel bir uyarı gösterir: daha küçük parça ya da daha uzun bağlamlı bir model kullanın.

### Vektör deposu: pgvector

Vektörler platformun zaten çalışan PostgreSQL'inde, `pgvector` eklentisiyle saklanır; tek makinelik bir kurulumda ayrı bir vektör veritabanı servisine gerek yoktur. Desteklenen en büyük gömme boyutu **1536**'dır; daha büyük vektör üreten model `embedding_too_large` ile reddedilir. Daha küçük vektörler 1536'ya sıfırla doldurulur; bu kosinüs benzerliğini birebir korur.

> **Teknik ayrıntı:** Değerlendirmede arama tam (exact) kosinüs aramasıdır, yaklaşık (ANN/HNSW) değil. Önce indeksin satırları süzülür, sonra hepsinin uzaklığı hesaplanıp sıralanır; eşit uzaklıkta sıra parça numarasıyla belirlenir. Yaklaşık arama, ölçülen modelden bağımsız bir gürültü ekler: yaklaşık aramayla aynı model iki kez ölçüldüğünde recall@10 0,774 ile 0,850 arasında oynadı. Ölçümde kesinlik zorunlu olduğu için ANN yolu bilinçli olarak yoktur.

## Sorgu kümesi (gold set)

Sorgu kümesi, retrieval ölçümünün doğru cevap anahtarıdır: her sorgu için hangi parçaların ilgili olduğu. **Sorgu kümeleri** sekmesinde **Sorgu kümesi adı** ve **Sorgular (JSON)** alanlarıyla oluşturulur:

```json
[
  {
    "query": "SSH kaba kuvvet saldırısı nasıl anlaşılır?",
    "relevant_chunk_ordinals": [12, 40],
    "reference_answer": "Aynı kaynaktan kısa sürede çok sayıda başarısız SSH girişi.",
    "note": "kimlik doğrulama günlükleri"
  }
]
```

| Alan | Zorunlu | Sınır | Anlamı |
|---|---|---|---|
| `query` | Evet | 1–2000 karakter | Sorgu metni |
| `relevant_chunk_ordinals` | Hayır | En fazla 200 numara | İlgili parçaların sıra numaraları (0'dan başlar) |
| `reference_answer` | Hayır | En fazla 8000 karakter | Uçtan uca ölçümde yanıtın karşılaştırılacağı referans |
| `note` | Hayır | En fazla 500 karakter | Kendi notunuz |

- Kümede en fazla 2000 sorgu olabilir. Küme adı korpus içinde benzersizdir.
- Korpusta bulunmayan bir numara verilirse küme reddedilir (`ordinal_out_of_range`); sessizce sıfır recall üretmez.
- Sorgu kümesi bir korpusa aittir. Bir değerlendirmede indeks ile sorgu kümesi aynı korpustan olmalıdır (`corpus_mismatch`).
- İlgili parçası olmayan sorgular retrieval metriklerinin ortalamasına girmez (recall onlar için tanımsızdır); yanıtları yine üretilebilir.

> **İpucu:** RAG'in ne kazandırdığını ölçmek için aynı sorgu kümesini aynı oturumla iki kez değerlendirin: bir kez **Bağlama giren parça** 5 ile, bir kez 0 ile (kapalı kitap). Getirilen parçalar ikisinde de ölçülür; yalnızca yanıt isteminin bağlamı değişir. Getirme hiçbir parça bulamadıysa bu kapalı kitap sayılmaz: model boş bağlamla sorulur ve "bağlamda yok" demesi beklenir.

### Sorgu kümesini bir veri setinden kurmak

Soru-cevap veri setleri çoğu zaman sorunun üretildiği kaynak metni de taşır. Örneğin bir hukuk veri setinde her sorunun yanında, sorunun dayandığı kanun metni bir `context` kolonunda durur. **Sorgu kümeleri** sekmesindeki **Veri setinden oluştur** paneli ilgi etiketlerini bu kolondan kurar. Bir sorunun ilgili parçaları, kaynak metninin korpustaki parçalarıdır (belge düzeyinde ilgi).

| Alan | Varsayılan | Anlamı |
|---|---|---|
| **Bölüm** | `test` | Hangi bölümün soruları alınır. İnce ayarlı bir modeli ölçecekseniz `test` seçin: eğitimde görülen sorular ezberden cevaplanır ve ölçüm şişer. |
| **Soru kolonu** | `instruction` | Sorgu metni |
| **Kaynak metin kolonu** | `context` | Korpusun kurulduğu metinle **aynı** metni taşıyan kolon (boşluk farkları önemsizdir) |
| **Referans cevap kolonu (isteğe bağlı)** | `output` | Uçtan uca ölçümde yanıtın karşılaştırılacağı cevap |
| **En fazla sorgu** | 2000 | Eşleşen satır daha fazlaysa sabit tohumla (seed 42) kararlı bir örneklem alınır |

Panel sonuçta bir döküm gösterir: kaç satır okundu, kaçı eşleşti, kaçının kaynak metni korpusta bulunamadı ve kaç belgeye bağlandı. Hiçbir satır eşleşmezse küme kurulmaz (`no_matching_queries`). Parçalar kaynak satırlarıyla artık örtüşmüyorsa, örneğin korpusun kaynağı değiştiyse, küme yanlış etiketlerle kurulmaz (`corpus_rows_mismatch`). Bir belge 200'den fazla parçaya bölünmüşse o belgeye dayanan sorular eksik etiketle alınmaz, kümeye hiç girmez.

Tipik akış (hukuk veri seti örneği):

1. Korpus için veri setini `raw-text` olarak içe aktarın, `text` alanını `context`'e eşleyin, `kaynak` kolonunu **Ek kolonları koru** ile alın ve **Tekrarlayan satırları çıkar**'ı açın. 13.954 sorunun dayandığı 240 kanun metni 240 satır olarak gelir.
2. Korpusu bu versiyondan kurun ve **Bağlam alanları**'na `kaynak` yazın. Her parça hangi kanundan geldiğini taşır.
3. Sorular için veri setini eğitimdeki eşlemeyle (`instruction` ← `soru`, `output` ← `cevap`) yeniden içe aktarın ve `context` kolonunu koruyun. Bölme, eğitimdeki veri setiyle aynı olur.
4. **Veri setinden oluştur** ile `test` bölümünden sorgu kümesini kurun.

> **İpucu:** Parça numaralarını bulmak için korpusun parçalarını `GET /api/v1/rag/corpora/<korpus>/chunks?limit=200&offset=0` ile listeleyebilirsiniz; arayüzde kurulmuş bir korpusun parçalarını gezmek için ayrı bir ekran yoktur. Sorguları, korpusu bilen birinin yazması ve ilgili parçaları gerçekten okuyarak işaretlemesi ölçümün kalitesini belirler.

## Getirme stratejileri

**Değerlendirmeler** sekmesindeki **Arama stratejisi** üç seçenek sunar. Hangisinin daha iyi olduğu korpusa ve sorgu tipine bağlıdır; aynı indeks üzerinde üçünü de ölçebilirsiniz.

### Anlamsal (`vector`)

Sorgu, indeksin modeliyle (ve aynı önek politikasıyla) gömülür; en yüksek kosinüs benzerliğine sahip parçalar getirilir. Eş anlamlıları ve farklı ifadeleri yakalar; ürün kodu, hata numarası, CVE kimliği gibi "kelimenin kendisinin önemli olduğu" sorgularda zayıftır.

### Anahtar kelime (`keyword`)

PostgreSQL tam metin araması. Gömme modeli kullanılmaz. Türkçeye göre ayarlanmıştır:

1. Türkçe harfler katlanır (`ı, İ → i`, `ğ → g`, `ş → s`, `ç → c`, `ö → o`, `ü → u`, şapkalı harfler düz harfe) ve küçük harfe çevrilir; belge ve sorgu aynı kuralla işlenir.
2. Kesme işaretinden sonraki ek atılır (`Iğdır'ın` → `Iğdır`).
3. Soru ve işlev kelimeleri (`ne`, `nasıl`, `hangi`, `mi`, `ve`, `ile`, `için`; karışık korpuslar için İngilizce `the`, `what`, `how` vb.) ve tek harfler atılır.
4. Kalan her kelimenin ilk 5 harfi önek olarak aranır (`baslar` → `basla:*`). Bu, eklemeli dilde "hasat/hasadı", "kuruldu/kurulur" gibi çekimleri yakalamak için bilinen basit bir kök bulma yöntemidir (F5).
5. İki harfli kelimeler (`AB`, `ay`) ve rakam içeren kelimeler (`XK-4471`, `1923`, `v2.6`) **tam** eşlenir; `XK-4471`, `XK-4472` ile eşleşmez.
6. Terimler **VEYA** ile birleştirilir ve `ts_rank_cd` puanıyla sıralanır.

Kimlik ve numara sorgularında iyi sonuç verir; eş anlamlıları kaçırır. Kırılımda görünen puan `ts_rank_cd` değeridir ve kosinüs benzerliğiyle aynı ölçekte değildir.

### Hibrit (`hybrid`, RRF)

Anlamsal ve anahtar kelime aramasından her biri istenen aday sayısının iki katını getirir (`2 × İlk K`; yeniden sıralama açıksa `2 × rerank_top_n`); alt sıralardan yukarı çıkabilecek adaylar böylece kesilmez. İki sıralama **Reciprocal Rank Fusion** ile birleştirilir:

```
RRF_puanı(d) = Σ  1 / (60 + sıra_s(d))      (s: her bir sıralama; d o sıralamada yoksa katkısı 0)
```

RRF yalnızca **sıraları** kullanır; kosinüs benzerliği ile `ts_rank_cd` gibi farklı ölçekteki puanları normalize etmek gerekmez. `k = 60` literatürdeki yaygın varsayılandır ve platformda sabittir.

Bir test korpusunda yapılan ölçümde tam kimlik sorgularında (`CVE-2024-3094` gibi) anahtar kelime araması, doğal dil sorgularında ise anlamsal arama açık ara öndeydi; hibrit, kimlik sorgularında ikisinin arasında kaldı, doğal dil sorgularında anlamsal aramayla aynı sonucu verdi. Bu bir garanti değil, tek bir korpustaki gözlemdir: kendi sorgu karışımınızda ölçün.

### Yeniden sıralama (cross-encoder)

Bi-encoder (gömme modeli) sorguyu ve parçayı ayrı ayrı vektöre çevirir; hızlıdır ama ikisi arasındaki ince etkileşimi göremez. Cross-encoder sorgu ile parçayı aynı ileri geçişte okuyup tek bir ilgililik puanı üretir; daha isabetlidir ama her aday için ayrı hesap gerekir. Tipik desen: bi-encoder geniş bir aday kümesi getirir, cross-encoder bunları yeniden sıralar.

Değerlendirme formundaki **Yeniden sıralayıcı (isteğe bağlı)** alanından katalogdaki bir yeniden sıralama modelini (ör. `BAAI/bge-reranker-v2-m3`) ya da bu projede `cross-encoder-rerank` şablonuyla eğitilmiş bir versiyonu seçersiniz. Arşivlenmiş versiyonlar listelenmez. Seçince **Yeniden sıralanacak aday** alanı açılır; varsayılanı 30'dur ve **İlk K**'dan küçük olamaz. Tabloda yeniden sıralanan değerlendirmeler "yeniden sıralandı · N aday" rozetiyle görünür. Aynı ayar API'de şöyle verilir:

```json
POST /api/v1/rag/evaluations
{
  "index_id": "<indeks>",
  "query_set_id": "<sorgu kümesi>",
  "top_k": 10,
  "retrieval_mode": "vector",
  "rerank_top_n": 50,
  "reranker_model_ref": "BAAI/bge-reranker-v2-m3"
}
```

1. Seçilen stratejiyle `rerank_top_n` (yoksa `top_k`) aday getirilir. `rerank_top_n`, `top_k`'dan küçük olamaz (`invalid_rerank_top_n`); aralık 1–200.
2. Her (sorgu, aday parça) çifti cross-encoder'a verilir.
3. Adaylar cross-encoder puanına göre yeniden sıralanır ve ilk `top_k` parça ölçülür. Kırılımda görünen puan artık cross-encoder puanıdır.

Yeniden sıralayıcı bir Hub kimliği (`reranker_model_ref`) ya da `cross-encoder-rerank` şablonuyla eğitilmiş bir model versiyonu (`reranker_model_version_id`) olabilir. Katalogda `BAAI/bge-reranker-v2-m3` bulunur.

> **İpucu:** Yeniden sıralayıcının katkısını ölçmenin yolu, aynı indeks ve sorgu kümesiyle biri yeniden sıralamalı, biri yeniden sıralamasız iki değerlendirme koşup **İki değerlendirmeyi karşılaştır** sekmesinde yan yana koymaktır. `rerank_top_n` adayın tavanıdır: ilgili parça ilk `rerank_top_n` adayda yoksa yeniden sıralayıcı onu kurtaramaz.

## Yanıt üretimi (uçtan uca)

Projede **hazır** bir çıkarım oturumu varsa değerlendirme formunda **Yanıt üreten oturum** alanı görünür. Varsayılan seçim **Yanıt üretme (yalnızca getirme)**'dir. Bir oturum seçerseniz her sorgu için getirilen (varsa yeniden sıralanmış) ilk N parça bağlam olarak oturuma verilir ve yanıt üretilir. Oturumlar için [Çıkarım oturumları](/app/docs/cikarim) bölümüne bakın.

| Alan | Varsayılan | Aralık | Ne yapar |
|---|---|---|---|
| **Bağlama giren parça** (`context_top_n`) | 5 | 0–50, en fazla **İlk K** | Yanıt istemine giren parça sayısı. **0**: kapalı kitap taban çizgisi; soru bağlamsız ve varsayılan sistem istemi olmadan sorulur (kendi sistem isteminizi yazdıysanız o gönderilir) |
| **Yanıt (token)** (`max_tokens`) | 256 | 1–8192 | Yanıtın azami token sayısı |
| **Sistem istemi** (`system_prompt`) | Aşağıdaki varsayılan | En fazla 4000 karakter | Modelin davranış talimatı |

### İstem şablonu

Oturumun OpenAI uyumlu `/v1/chat/completions` ucuna sıcaklık 0 ile şu mesajlar gönderilir:

```
system: Yalnızca verilen bağlamdaki bilgilere dayanarak yanıtla. Yanıt bağlamda yoksa bunu
        açıkça söyle. Answer only from the given context; if the answer is not there, say so.
user:   Bağlam:
        [1] <1. parçanın metni>

        [2] <2. parçanın metni>
        ...

        Soru: <sorgu>
```

**Sistem istemi** alanını boş bırakırsanız yukarıdaki varsayılan kullanılır. Parçalar, bağlam öneki dahil korpusta saklandıkları metinle gider.

### Kaynak gösterme

Parçalar istemde `[1]`, `[2]` diye numaralanır; böylece modelden yanıtında bu numaralara atıf yapmasını isteyebilirsiniz (ör. sistem istemine "her cümlenin sonunda kaynağın numarasını köşeli parantezle yaz" ekleyerek). Varsayılan istem atıf istemez ve platform atıfların doğruluğunu denetlemez. Yanıtın parçalara dayanıp dayanmadığı ise kelime düzeyinde ölçülür (aşağıda [Kaynağa dayanma](#kaynaga-dayanma)). Hangi parçaların bağlama girdiğini kırılımda görürsünüz.

### Kaynağa dayanma

Uçtan uca değerlendirmede her cevap, modele verilen parçalarla karşılaştırılır. Kapalı kitapta model parça görmez; cevap yine getirilen ilk 5 parçaya karşı denetlenir. İki gösterge vardır ve ikisi de bir dil modeline hakemlik yaptırmadan, açık kurallarla hesaplanır (`services/rag_grounding.py`):

| Gösterge | Nasıl hesaplanır |
|---|---|
| **Kaynak desteği** | Cevaptaki içerik kelimelerinin parçalarda geçme oranı (0–1). Kelimeler normalize edilir; 3 harften kısalar ve sık kullanılan kelimeler atılır. Türkçe ekler için kelimenin ilk 5 harfi eşleştirilir ("sözleşmesini" ~ "sözleşme") |
| **Kaynakta olmayan sayı** | Cevapta geçip parçaların hiçbirinde geçmeyen sayı. Binlik ayırıcı yok sayılır ("1.000" = "1000") |

**Yanıt kalitesi** paneli ortalama desteği ve kaynakta olmayan sayı içeren cevap sayısını gösterir; kırılımda her cevabın kendi değerleri yazar. Belgelerle sohbet de aynı fonksiyonu kullanır (`POST /api/v1/rag/grounding`).

Göstergeler, hukuk verisiyle yapılmış dört kayıtlı değerlendirmede (200 soru) sınandı:

| Değerlendirme | Kaynak desteği (ort.) | Kaynakta olmayan sayı içeren cevap |
|---|---|---|
| Taban model, RAG ile | 0,88 | 16 / 200 |
| İnce ayarlı model, RAG ile | 0,83 | 1 / 200 |
| İnce ayarlı model, kapalı kitap | 0,67 | 26 / 200 |
| Taban model, kapalı kitap | 0,48 | 91 / 200 |

RAG cevapları kaynaklarla belirgin biçimde daha çok örtüşüyor; kapalı kitapta kaynakta olmayan sayı 2–6 kat daha sık. Desteği 0,5'in altında kalan cevapların ROUGE-L'i de daha düşük çıktı (ince ayarlı modelde 0,22'ye karşı desteği 0,8 ve üstü olanlarda 0,34). İnce ayarlı modelin RAG ile işaretlenen tek cevabı gerçek bir uydurmaydı: soruyla ilgisiz bir kanunun "74. maddesi"ni kaynak gösteriyordu.

> **Dikkat:** İki gösterge de kelime düzeyindedir, anlam denetimi değildir. Parçadaki kelimelerle yanlış bir cümle kuran cevap yüksek destek alır; yazıyla yazılmış sayılar ("sekiz") denetlenmez. Göstergeleri "okunacak cevap" işareti olarak kullanın, doğruluk hükmü olarak değil.

### Yanıt metrikleri

Yanıtlar yalnızca `reference_answer`'ı olan sorgularda puanlanır; diğerlerinin yanıtı saklanır ama puanlanmaz. **Yanıt kalitesi** paneli şunları gösterir:

| Gösterge | Anlamı |
|---|---|
| **ROUGE-L** / **Tam eşleşme** | Ham metin üzerinde (değerlendirme setleriyle aynı kural) |
| **ROUGE-L (normalize)** / **Tam eşleşme (normalize)** | NFKC, `I/İ/ı → i`, küçük harf, noktalama silinmiş; "Parametreli sorgular." ile "parametreli sorgular" aynı sayılır |
| **Gecikme p50 (ms)** / **Gecikme p95 (ms)** | Yanıt üretim süresi |
| **Ort. yanıt (token)** | Ortalama üretilen token |
| **Yanıtsız sorgu** | Oturumun hata döndürdüğü sorgular; hata soruyu düşürmez, kaydedilir |

ROUGE-L kelime örtüşmesini ölçer; doğru ama farklı ifade edilmiş yanıtları cezalandırır (bkz. [Değerlendirme](/app/docs/degerlendirme)). RAG yanıtları için yargıç model ile puanlama yoktur.

## Belgelerle sohbet

Uçtan uca değerlendirme bir sorgu kümesini toplu ölçer. **Belgelerle sohbet** aynı boru hattını tek tek sorularla dener: bir çıkarım oturumunun sohbet ekranında bir indeks seçersiniz, her mesajda o indeksten ilgili parçalar getirilir ve isteme konur, cevabın altında hangi parçaların kullanıldığı görünür. Geliştirme amaçlıdır: indeksin ve modelin gerçek sorularda nasıl davrandığını görmek içindir.

### Gereken oturumlar

| Oturum | Ne yapar | Ne zaman gerekir |
|---|---|---|
| Sohbet oturumu (metin üreten model) | Cevabı yazar | Her zaman; sohbet bu oturumun ekranındadır |
| Gömme oturumu (indeksi kuran model, ör. `BAAI/bge-m3`) | Sorguyu vektöre çevirir | **Yalnız vektör** ya da **Hibrit (vektör + kelime)** aramada |
| Yeniden sıralama oturumu (ör. `BAAI/bge-reranker-v2-m3`) | Adayları puanlar | **Yeniden sırala** açıksa |

Sorgu, indeksi kuran modelle **aynı model** tarafından gömülmelidir. Başka bir modelin vektörü bu indekste anlamsızdır: arama hata vermez ama ilgisiz parça getirir. Platform bu yüzden indeksin modelini sunmayan gömme oturumunu reddeder (`rag_embedding_session_mismatch`) ve vektör boyutu tutmazsa aramayı durdurur. Gömme oturumu indekslemeyle aynı kütüphaneyle (sentence-transformers) çalışır; sohbetteki sorgu vektörü değerlendirmedekiyle aynı yoldan üretilir.

Gerekli oturum hazır değilse sohbet nedenini söyler ve **Gömme oturumunu hazırla** (ya da **Yeniden sıralama oturumunu hazırla**) düğmesini gösterir. Düğme oturumu kuyruğa alır; oturum **Hazır** olunca mesajı yeniden gönderin. Gömme ve yeniden sıralama oturumlarının kendileri için [Gömme ve yeniden sıralama oturumları](/app/docs/cikarim#gomme-ve-yeniden-siralama-oturumlari) bölümüne bakın.

### Ayarlar

Ayarlar sohbet ekranının sağındaki **Üretim ayarları** panelindedir ve sekmeye özel saklanır.

| Alan | Varsayılan | Ne yapar |
|---|---|---|
| **Korpus** | Kapalı (yalnız model) | Seçilmezse sohbet RAG'siz, düz çalışır |
| **İndeks** | — | Yalnızca **hazır** indeksler listelenir |
| **Arama yolu** | Yalnız vektör | Yalnız vektör, Hibrit ya da Yalnız kelime ([Getirme stratejileri](/app/docs/rag#getirme-stratejileri)) |
| **Getirilen parça** | 5 | İsteme konan parça sayısı (1–10) |
| **Yeniden sırala** | Kapalı | Açılırsa adaylar yeniden sıralama oturumunda puanlanır |
| **Yeniden sıralanacak aday** | 30 | Yeniden sıralamaya giren aday sayısı (5–100) |

Varsayılanlar ölçümden gelir. Hukuk korpusunda (1.392 soru, bge-m3 indeksi) doğru belgenin ilk 1 ve ilk 5 parçada gelme oranı:

| Kurgu | İlk 1 | İlk 5 |
|---|---|---|
| Yalnız vektör | 0,756 | 0,914 |
| Hibrit | 0,695 | 0,898 |
| Hibrit + yeniden sıralama (30 aday, bge-reranker-v2-m3) | 0,879 | 0,968 |

Sohbetteki arama değerlendirmeyle aynı sonucu verir: aynı 150 soruda üç yolun üçünde de ilk 10 parçanın sırası kayıtlı değerlendirmeyle birebir aynı çıktı. Test için kullanılan Mac'te (M5 Pro, 48 GB, MPS; bkz. [test ortamları](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.tr.md)) arama süresi (p50) yalnız vektörde 39 ms, hibritte 135 ms, hibrit + 30 adayın yeniden sıralanmasında 1,2 sn oldu; cevabın üretimi buna eklenir.

Bu korpusta yeniden sıralama olmadan vektör araması hibritten iyi çıktı; kelime araması tek başına gürültü kattı. En iyi kurgu hibrit + yeniden sıralamadır, ama ikinci bir oturum ister; bu yüzden varsayılan kapalıdır. Kendi korpusunuzda sırayı [Retrieval değerlendirmesi](/app/docs/rag#retrieval-degerlendirmesi-metrikler) ile ölçün.

### İstem

Her mesajda istem, uçtan uca değerlendirmedeki [istem şablonu](/app/docs/rag#istem-sablonu) ile aynı fonksiyondan kurulur: sistem istemi "yalnızca verilen bağlamdaki bilgilere dayanarak yanıtla", kullanıcı mesajı numaralı parçalar ve soru. Böylece sohbette gördüğünüz davranış ölçtüğünüz davranışla aynıdır.

- **Sistem istemi** alanına bir şey yazarsanız varsayılan sistem isteminin yerine o gider.
- Ekranda sorunuz yalın görünür; modele giden metin parçaları da içerir.
- Önceki sorular ve cevaplar geçmiş olarak gider, ama önceki mesajların parçaları gitmez: her mesaj kendi parçalarıyla sorulur.

### Kaynaklar

Cevabın altındaki **N kaynak** satırına tıklayınca bağlama giren parçalar sırasıyla açılır: numara (istemdeki `[1]`, `[2]` ile aynı), parçanın bağlam öneki (ör. kanun ve madde) ve arama ya da yeniden sıralama puanı. Her cevap parçalara karşı denetlenir ve altında **Kaynak desteği** yazar. Cevapta parçalarda geçmeyen bir sayı varsa *"Kaynakta olmayan sayılar: 8 — cevabı kaynaklarla karşılaştırın"* uyarısı çıkar. Hesap uçtan uca değerlendirmedekiyle aynıdır ([Kaynağa dayanma](#kaynaga-dayanma)).

Cevap korpusta yoksa model bunu her zaman söylemez. Hukuk korpusunda olmayan bir soruda ("Tüketicinin cayma hakkı kaç gündür?") taban model de ince ayarlı model de, "bağlamda yoksa söyle" talimatına rağmen uydurma bir süre yazdı. Bu yüzden cevabı kaynaklarla karşılaştırın.

Düşük puan da "cevap korpusta yok" demek değildir. Hukuk sorgu kümesinde (1.392 soru, hepsinin cevabı korpusta) en iyi yeniden sıralama puanı 0,2'nin altında kalan 36 sorunun 29'unda doğru parça ilk 5'te geldi. Platform bu yüzden puana göre uyarı göstermez.

> **Not:** Sohbet oturumu ince ayarlı bir modelse, model sistem isteminden çok eğitim verisindeki kalıbı izleyebilir. Hukuk SFT modelinde "yalnızca bağlamdan yanıtla" talimatı taban modele göre daha zayıf izlendi. Modelin talimat izleme durumunu [Talimat izleme sınaması](/app/docs/cikarim#talimat-izleme-sinamasi) ile ölçün.

### API

Arama tek başına da çağrılabilir (`rag:run`):

```json
POST /api/v1/rag/indexes/{index_id}/search
{
  "query": "Kira sözleşmesi nasıl feshedilir?",
  "top_k": 5,
  "retrieval_mode": "hybrid",
  "rerank": true,
  "rerank_top_n": 30
}
```

Yanıt `hits` (parça numarası, puan, metin, bağlam, kaynak satırı), `prompt` (`system` ve `user`: sohbet oturumuna gidecek mesajlar) ve kullanılan oturumların kimliklerini verir. `retrieval_mode` verilmezse `vector` kullanılır. `embedding_session_id` ve `rerank_session_id` verilmezse projedeki hazır, uygun oturum kullanılır.

| HTTP | Kod | Neden |
|---|---|---|
| 409 | `rag_embedding_session_required` | İndeksin modelini sunan hazır gömme oturumu yok |
| 409 | `rag_embedding_session_mismatch` | Seçilen gömme oturumu başka bir model sunuyor |
| 409 | `rag_rerank_session_required` | Yeniden sıralama açık ama hazır yeniden sıralama oturumu yok |
| 422 | `rag_index_not_ready` | İndeks henüz hazır değil |

## Tüm RAG parametreleri

| Parametre | Varsayılan | Aralık | Ne yapar | Ne zaman değiştirilir |
|---|---|---|---|---|
| **Metin alanı** (`text_field`) | `text` | ≤ 80 karakter | Belge metnini taşıyan JSONL alanı | Veri başka alanda tutuyorsa |
| **Parça boyutu** (`chunk_size`) | 512 | 64–4000 karakter | Parça başına azami karakter | Kesme varsa küçült; yanıtlar bölünüyorsa büyüt |
| **Parça çakışması** (`chunk_overlap`) | 64 (arayüz) | 0–1000, < parça boyutu | Komşu parçalarda tekrarlanan tam cümleler | `overlap_ineffective` uyarısında |
| **Bağlam alanları** (`context_fields`) | Boş | ≤ 5 alan | Her parçaya eklenen üst bilgi | Parçalar kimliğini kaybediyorsa; ölçerek |
| **Belge başlığını her parçaya ekle** (`context_from_heading`) | Kapalı | — | İlk satırı önek yapar | Ayrı başlık alanı yoksa; ölçerek |
| **Etiket** (indeks) | — | 1–120 karakter | İndeksin adı | — |
| **Gömme modeli** (`model_ref`) | `sentence-transformers/all-MiniLM-L6-v2` (arayüz) | HF kimliği, ≤ 300 karakter | Parça ve sorgu vektörlerini üretir | Dil ve alan uyumuna göre |
| `normalized` | `true` | — | Vektörleri birim uzunluğa getirir | Yalnızca API |
| Gömme boyutu | Modelden | ≤ 1536 | Vektör boyutu | — |
| **İlk K** (`top_k`) | 10 | 1–100 | Getirilip ölçülen parça sayısı | Yanıta kaç parça gireceğine göre |
| **Arama stratejisi** (`retrieval_mode`) | Anlamsal | Anlamsal / Anahtar kelime / Hibrit (RRF) | Getirme yöntemi | Sorgu tipine göre; ölçerek |
| **Yeniden sıralanacak aday** (`rerank_top_n`) | Yeniden sıralayıcı seçilince formda 30; API'de yok | 1–200, ≥ `top_k` | Yeniden sıralanacak aday sayısı | İlgili parça ilk K sıranın biraz altında kalıyorsa |
| `reranker_model_ref` / `reranker_model_version_id` | Yok | HF kimliği ya da versiyon | Cross-encoder | **Yeniden sıralayıcı (isteğe bağlı)** listesinden (katalog ya da proje versiyonu) |
| **Bağlama giren parça** (`context_top_n`) | 5 | 0–50, ≤ `top_k` | Yanıt istemine giren parça | Modelin bağlam penceresine göre; 0 ile RAG'siz taban çizgisi |
| **Yanıt (token)** (`max_tokens`) | 256 | 1–8192 | Yanıt uzunluğu | Uzun yanıt bekleniyorsa |
| **Sistem istemi** | Yukarıdaki varsayılan | ≤ 4000 karakter | Yanıt davranışı | Atıf ya da biçim istiyorsanız |
| RRF sabiti | 60 | Sabit | Hibrit füzyon | Değiştirilemez |
| Hibrit aday penceresi | `2 × top_k` (yeniden sıralamada `2 × rerank_top_n`) | Sabit | Her taraftan getirilen aday | Değiştirilemez |
| Bağlam öneki tavanı | Parça boyutunun %40'ı | Sabit | Önekin azami payı | Değiştirilemez |
| Anahtar kelime öneki | İlk 5 harf | Sabit | F5 kök bulma | Değiştirilemez |

## Retrieval değerlendirmesi: metrikler

### Metriklerin tanımı

Her değerlendirme, `k ∈ {1, 3, 5, 10}` değerlerinden **İlk K**'yı aşmayanlar ve İlk K'nın kendisi için beş metrik üretir; yalnızca gerçekten getirilen sıralar ölçülür. İlgililik ikilidir (ilgili / değil); her metrik sorgular üzerinden ortalanır.

| Metrik | Formül (tek sorgu) | Sezgi |
|---|---|---|
| `recall@k` | `ilk k'daki ilgili sayısı / toplam ilgili sayısı` | İlgili parçaların ne kadarı ilk k'ya girdi? RAG'de genellikle en önemli metrik: getirilmeyen bilgi yanıta giremez |
| `precision@k` | `ilk k'daki ilgili sayısı / k` | İlk k'nın ne kadarı işe yarar? Bağlamdaki gürültüyü gösterir |
| `hit_rate@k` | İlk k'da en az bir ilgili varsa 1, yoksa 0 | "En az bir doğru parça geldi mi?" |
| `mrr@k` | `1 / ilk ilgili parçanın sırası` (ilk k'da yoksa 0) | İlk doğru parça ne kadar yukarıda? |
| `ndcg@k` | `DCG@k / IDCG@k`, `DCG = Σ rel_i / log2(i + 1)` | Sıralamanın tamamının kalitesi; yukarıdaki doğrular daha değerli |

`IDCG@k`, `min(k, toplam ilgili)` ilgili parçanın en üstte olduğu ideal sıralamanın DCG'sidir. Sonuçta ayrıca `evaluated_queries` (ilgili parçası olan, yani ölçülen sorgu sayısı) yazılır.

**Örnek:** Bir sorgunun ilgili parçaları `{12, 40}`, getirilen ilk 5 parça `[7, 12, 3, 40, 9]`.

```
recall@5    = 2 / 2 = 1,00
precision@5 = 2 / 5 = 0,40
hit_rate@5  = 1
mrr@5       = 1 / 2 = 0,50                    (ilk ilgili 2. sırada)
DCG@5       = 1/log2(3) + 1/log2(5) = 0,631 + 0,431 = 1,062
IDCG@5      = 1/log2(2) + 1/log2(3) = 1,000 + 0,631 = 1,631
ndcg@5      = 1,062 / 1,631 ≈ 0,651
recall@1    = 0,   hit_rate@1 = 0,   mrr@1 = 0
```

Değerlendirmeler tablosu her ölçüm için recall@10 ve nDCG@10'u gösterir; İlk K 10'dan küçükse ölçülen en büyük k gösterilir ve yanında *"top_k=5 ile ölçüldü"* gibi bir not durur.

> **Not:** Değerlendirmeler sayfasındaki metriklerden farklı olarak Retrieval metrikleri güven aralığı taşımaz. 30 sorguluk bir kümede recall@10'daki 0,05'lik fark büyük olasılıkla gürültüdür (bkz. [Değerlendirme](/app/docs/degerlendirme) bölümündeki belirsizlik anlatımı). Karar vermeden önce sorgu sayısını artırın ve sorgu bazında kırılıma bakın.

### Sorgu bazında kırılım

Değerlendirmeler tablosunda bir satıra tıklayınca **Sorgu bazında** paneli açılır: solda sorgu listesi (yeşil nokta: ilk K'da en az bir ilgili parça var; kırmızı: yok) ve "x/y İsabet" özeti, sağda seçili sorgunun getirdiği parçalar sıra numarası, parça numarası, puanı ve metniyle. İlgili olanlar **Beklenen** rozetiyle yeşil, ilk K'ya giremeyen ilgili parçalar en altta **Iskaladı** rozetiyle kırmızı gösterilir. Uçtan uca ölçümde **Model yanıtı** ve **Referans yanıt** da yan yana durur.

"Neden isabet etmedi?" sorusunun yanıtı çoğu zaman buradadır: kaçırılan parçanın metni ile ilk sıraya çıkan parçanın metnini karşılaştırın.

### Karşılaştırma

**İki değerlendirmeyi karşılaştır** sekmesinde **Taban** ve **Aday** olarak iki tamamlanmış değerlendirme seçip **Karşılaştır**'a basarsınız. Tablo her metrik için taban, aday, **Fark** (`aday − taban`) ve **Göreli** fark (`fark / taban`) gösterir: recall her ölçülen k'da, nDCG ve MRR başlık k'sında (10 ya da daha küçük İlk K). İki ölçüm de uçtan uca ise yanıt puanları da karşılaştırılır; gecikme ve token sayısı oturumun motoruna bağlı olduğu için karşılaştırılmaz.

İki değerlendirme **aynı sorgu kümesini** kullanmalıdır; aksi halde istek `query_set_mismatch` ile reddedilir. Bunun bir sonucu: sorgu kümeleri korpusa bağlı olduğundan, farklı parçalama ayarlarıyla kurulmuş iki korpus bu ekranda karşılaştırılamaz (aşağıya bakın).

## Kendi embedding ve reranker modelinizi eğitmek

Platform retrieval hattının iki eğitilebilir parçasını da eğitir:

- **`embedding-finetune`** (Embedding İnce Ayarı): `sentence-transformers` ile, üçlü (*triplet*) biçimindeki veriyle karşıtsal (contrastive) öğrenme. Bi-encoder'ı, alanınızdaki "bu sorgu bu belgeye yakın olmalı" ilişkisine göre ayarlar.
- **`cross-encoder-rerank`** (Yeniden Sıralama, Cross-Encoder): sorgu-belge çiftleriyle eğitilen yeniden sıralayıcı.

Şablonların parametreleri ve veri biçimleri [Eğitim şablonları](/app/docs/sablonlar) bölümündedir. Eğitimin ölçtüğü metrikler (eğitim üçlüleri üzerindeki recall@k, MRR) "anchor'a en yakın positive'i buluyor mu?" sorusunu yanıtlar; gerçek bir korpusta doğru parçayı getirip getirmediğini söylemez. 150 üçlüde mükemmel skor alan bir model 50 bin parçalık bir korpusta işe yaramayabilir. Bu yüzden önerilen akış:

1. Taban modelle korpusu indeksleyin (etiket: "taban").
2. Eğittiğiniz versiyonla aynı korpusu indeksleyin (API: `model_version_id`; etiket: "v1 ince ayarlı").
3. Aynı sorgu kümesi, aynı İlk K ve aynı stratejiyle iki değerlendirme koşun.
4. **İki değerlendirmeyi karşılaştır** sekmesinde farka ve sorgu bazında kırılıma bakın.

Yeniden sıralayıcı için aynı akışı yeniden sıralamasız / yeniden sıralamalı iki değerlendirmeyle yapın (`reranker_model_version_id`).

> **Dikkat:** Sorgu kümesindeki sorguları ya da onlara çok benzeyenleri gömme modelinin eğitim verisine koyarsanız ölçüm sızıntıya uğrar ve ince ayarlı model olduğundan iyi görünür. Eğitim üçlülerini ve değerlendirme sorgularını ayrı kaynaklardan üretin.

## Sık sorunlar

### Yanlış parça getiriliyor

1. **Sorgu bazında** kırılımda kaçırılan (**Iskaladı**) parçayı ve ilk sıraya çıkan parçayı okuyun. İlgili parça gerçekten soruyu yanıtlıyor mu? Etiketleme hatası, düşündüğünüzden sık görülür.
2. İndeks ayrıntısında **Kesilen parçalar**'a bakın. İlgili bilgi parçanın sonundaysa ve parça kesiliyorsa, model o kısmı hiç görmemiştir.
3. Model e5 ailesindense **Önek politikası** "e5" mi? Önek desteğinden önce kurulmuş indeksler öneksiz olabilir; yeniden indeksleyin.
4. Sorgular kimlik, kod ya da numara içeriyorsa **Anahtar kelime** ya da **Hibrit (RRF)** stratejisini deneyin.
5. İlgili parça ilk 20–50 adayda ama ilk 10'da değilse yeniden sıralayıcı deneyin.
6. Hepsi yetmiyorsa gömme modelini kendi verinizle ince ayarlayın.

### Parça çok büyük ya da çok küçük

- Parça çok büyükse kesilen parça sayısı yüksektir; bir parça birden çok konuyu kapsar ve doğru parça getirilse bile yanıt bağlamda kaybolur; precision@k düşüktür. **Parça boyutu**'nu küçültün ya da daha uzun bağlamlı bir model seçin.
- Parça çok küçükse yanıt iki parçaya bölünür; sorguyla eşleşen parça yanıtın kendisini taşımaz; hit rate iyi ama uçtan uca yanıt kötüdür. **Parça boyutu**'nu büyütün ya da **Parça çakışması**'nı cümle boyunun üstüne çıkarın.

Parçalama ayarlarını karşılaştırmak için her ayar için ayrı bir korpus kurmanız gerekir. Parça numaraları korpusa özgü olduğundan her korpus için ilgili parçaları yeniden işaretlenmiş ayrı bir sorgu kümesi gerekir ve karşılaştırma sekmesi bu ikisini yan yana koymaz; sayıları siz karşılaştırırsınız. Bu durumda ilgililik etiketleri de korpustan korpusa değiştiği için farkı temkinli yorumlayın.

> **İpucu:** Parçalama karşılaştırmasında recall@k'yı, aynı karakter bütçesine denk gelecek k'larda karşılaştırmak daha adildir (ör. 512 karakterlik parçada k=10 ile 1024 karakterlik parçada k=5 aynı bağlam uzunluğunu verir). Bu genel bir ölçüm önerisidir; platform bu dönüşümü kendisi yapmaz.

### Türkçe metinde embedding seçimi

- Arayüzdeki varsayılan `all-MiniLM-L6-v2` İngilizce ağırlıklıdır (genel bilgi). Türkçe korpusta en az bir çok dilli modeli de indeksleyip karşılaştırın: katalogda `intfloat/multilingual-e5-small` (küçük, hızlı, e5 önekleri otomatik) ve `BAAI/bge-m3` (daha büyük, 8192 token bağlam) vardır.
- Model seçimini sezgiyle değil, kendi sorgu kümenizle yapın: aynı korpus, aynı sorgu kümesi, farklı indeksler.
- Türkçenin eklemeli yapısı anahtar kelime aramasını zorlaştırır; platformun anahtar kelime araması bu yüzden Türkçe harf katlama ve 5 harflik önek eşlemesi kullanır. Anlamsal modeliniz Türkçede zayıfsa **Hibrit (RRF)** iyi bir dengeleyici olabilir.
- Büyük bir model (ör. bge-m3) CPU'da yavaş indeksler. Test için kullanılan Linux iş istasyonunda (16 çekirdekli CPU, 8 GB'lık RTX 4060) bge-m3 indeksi CPU'da 48 dakika sürdü; bge-reranker-v2-m3 ile 19.470 çiftin yeniden sıralanması CPU'da 6 saati aştı, GPU'da 19 dakika sürdü. GPU boşken başlatılan iş GPU'da koşar; CPU kuyruğunun süre sınırı `CPU_JOB_TIMEOUT_HOURS`'tur ([Donanım, bellek ve kapasite](/app/docs/donanim)).

### Bütün sorgularda recall sıfır ya da çok düşük

- Parça numaraları başka bir korpusa göre yazılmış olabilir; numaralar 0'dan başlar ve yalnızca kümenin bağlı olduğu korpusta geçerlidir.
- **Metin alanı** yanlış seçildiyse korpus beklediğiniz metni içermiyor olabilir; korpusun parçalarını listeleyip kontrol edin.
- Anahtar kelime stratejisinde sorgu yalnızca soru/işlev kelimelerinden oluşuyorsa arama terimi kalmaz ve sonuç boş döner.

### İndeks ya da değerlendirme başarısız

| Kod / belirti | Neden |
|---|---|
| `invalid_model_ref` | Model referansı bir HF depo kimliği değil (yol, URL, `..`) |
| `model_version_template_mismatch` | Versiyon gömme için `embedding-finetune`, yeniden sıralama için `cross-encoder-rerank` şablonuyla eğitilmemiş |
| `model_version_weights_missing` | Versiyonun checkpoint'i yok ya da silinmiş |
| `embedding_too_large` | Model 1536'dan büyük vektör üretiyor |
| `index_not_ready` | Değerlendirme, hazır olmayan bir indeksle başlatıldı |
| `corpus_mismatch` | İndeks ile sorgu kümesi farklı korpuslardan |
| `invalid_context_top_n` | **Bağlama giren parça** İlk K'dan büyük |
| Ağ çıkışı kapalı ve model önbellekte yok | İş kuyruğa alınmadan reddedilir |

Başarısız indeks ve değerlendirmelerde kırmızı kutu, kök nedeni (konteyner çıktısındaki son istisna satırı) ve konteyner çıktısının sonunu ayrı ayrı gösterir.

> **Not:** Korpus seçicinin yanındaki **Korpusu sil** düğmesi (`dataset:delete`: Bakımcı, Sahip ya da yönetici) korpus adını birebir yazdırır; API'de `DELETE /api/v1/rag/corpora/<korpus>` gövdesinde `confirm_name`. Korpusla birlikte parçalar, indeksler, vektörler, sorgu kümeleri ve değerlendirmeler kalıcı olarak silinir; kaynak veri seti versiyonu silinmez. Ne kadarının silindiği denetim kaydına yazılır.

## Kontrol listesi

- Korpus doğru **Metin alanı**ndan kuruldu mu; önizlemede kırmızı uyarı kalmadı mı?
- İndeks ayrıntısında **Kesilen parçalar** sıfır ya da kabul edilebilir mi; e5 modellerinde önek politikası "e5" mi?
- Sorgu kümesi, korpusu bilen biri tarafından, ilgili parçalar okunarak hazırlandı mı; yeterince sorgu var mı (metrikler güven aralığı taşımaz)?
- Taban model ile aday model aynı korpus, aynı sorgu kümesi, aynı İlk K ve aynı stratejiyle mi ölçüldü?
- Anlamsal, anahtar kelime ve hibrit stratejiler kendi sorgu karışımınızda denendi mi?
- Yeniden sıralayıcı kullanılıyorsa katkısı ayrı bir değerlendirmeyle ölçüldü mü?
- Uçtan uca ölçümde referans yanıtlar yazıldı mı; normalize ROUGE-L ile birlikte birkaç yanıt elle okundu mu?
- Değerlendirme sorguları gömme modelinin eğitim verisinden ayrı mı?
