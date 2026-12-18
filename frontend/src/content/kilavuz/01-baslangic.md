# Başlarken

Bu sayfa Akort'u hiç kullanmamış biri için yazıldı. Platformun ne işe yaradığını ve neyi bilerek yapmadığını, bir modelin veriden yayına kadar geçtiği adımları, arayüzde neyin nerede olduğunu ve rolünüzün size neye izin verdiğini öğreneceksiniz. Sayfanın sonunda küçük bir veri setiyle ilk modelinizi eğitip değerlendirecek ve sonucu nasıl okuyacağınızı göreceksiniz.

## Akort nedir

Akort, tek bir makinede çalışan bir model eğitim laboratuvarıdır (arayüzdeki alt başlık: *Model Eğitim Laboratuvarı*). Hazır bir modeli kendi verinizle ince ayarlar (fine-tune), sonucu ölçer, önceki sonuçlarla karşılaştırır ve modeli laboratuvar dışında kullanılabilecek bir dosyaya dönüştürürsünüz. Bu işlerin hepsi kendi donanımınızda yapılır.

Platformun kapsadıkları:

- **Veri:** JSONL yükleme, satır satır doğrulama, tekrarlanabilir train/doğrulama/test bölmesi, sızıntı taraması ve platform içinde etiketleme.
- **Eğitim:** 12 sürümlü şablon (LLM ince ayarı, metin/ses/görsel/tablo sınıflandırma, embedding, reranker, konuşma tanıma…), canlı metrikler ve hiperparametre taramaları.
- **Ölçüm:** Bir baseline'a karşı değerlendirme, %95 güven aralıkları, gold set ve LLM-as-judge.
- **Yayına hazırlık:** Model versiyonları, terfi (promote) kapısı, iki kişi kuralı, dışa aktarım ve Hugging Face Hub'a yayın.
- **Yan kollar:** Retrieval (RAG) ölçümü ve geliştirme amaçlı çıkarım oturumları.

### Veriniz nerede durur

Yüklediğiniz veri, checkpoint'ler, değerlendirme çıktıları ve dışa aktarılan dosyalar platformun kurulu olduğu makinedeki nesne deposunda (MinIO) tutulur. Proje, koşu ve versiyon gibi kayıtlar aynı makinedeki PostgreSQL veritabanındadır. Eğitim ve değerlendirme de aynı makinede koşar.

Dışarıyla temas eden adımlar bellidir ve hepsi sizin bir eyleminizle başlar:

- **Hugging Face Hub'a yayın:** Ağırlıklar ve model kartı makineden çıkar. Onay penceresi bunu açıkça yazar. Projede iki kişi kuralı açıksa yayın ikinci bir kişinin onayını da bekler.
- **Uzak kaynaktan veri alma (Hugging Face, Kaggle) ve taban model indirme:** Bu adımlarda veri dışarıdan içeri gelir. Yönetici eğitim işlerinin ağ çıkışını kapatabilir (`ALLOW_TRAINING_EGRESS=false`). Bu durumda modelin önceden önbellekte olması gerekir; değilse ön-uçuş kontrolü bunu söyler.

> **Teknik ayrıntı:** İşlerin nasıl koşacağını kurulumdaki `COMPUTE_PROVIDER` belirler. `local-docker` NVIDIA kartlı makinelerde ve DGX Spark'ta kullanılır; her işi kendi konteynerinde çalıştırır. `local-process` Apple Silicon Mac'ler içindir: Docker macOS'ta GPU'ya erişemediği için iş, host üzerinde bir alt süreç olarak koşar. `mock` demo kipidir. Varsayılan kurulumda GPU kuyruğu aynı anda bir iş çalıştırır, diğerleri sıra bekler. DGX Spark kurulum profilinde altı yuva vardır: işler bellek bütçesine sığdıkça yan yana koşar. Hangi sağlayıcının etkin olduğunu [Altyapı](/app/infrastructure) sayfasında görebilirsiniz.

### Bilinçli sınırlar: platform ne yapmaz

| Yapmaz | Neden, yerine ne var |
|---|---|
| Modeli sürekli açık bir uç üzerinden **servis etmez**. | Üretim servisi kapsam dışıdır. Model dışa aktarılır ve üretimde ayrı bir sistemde çalıştırılır. Denemek için süreli bir **çıkarım oturumu** açabilirsiniz (varsayılan ömrü 120 dakika). Bkz. [Çıkarım oturumları](/app/docs/cikarim). |
| **Retrieval** sayfası bir arama servisi değildir. | Orası bir ölçüm ve geliştirme yeridir; arama ucu yalnızca Akort API'si üzerinden, yetkiyle ve belgelerle sohbet için çağrılır. Eğittiğiniz retriever'ın getirmeyi gerçekten iyileştirip iyileştirmediğini orada ölçersiniz. Bkz. [RAG](/app/docs/rag). |
| Sizin yazdığınız kodu ya da komutu **çalıştırmaz**. | Yalnızca sürümlü 12 şablon vardır ve siz bunların parametrelerini doldurursunuz. Konteyner imajı ve giriş noktası şablon kaydından gelir. Kullanıcıdan gelen hiçbir metin komut olarak çalıştırılmaz. Bkz. [Şablonlar](/app/docs/sablonlar). |
| **Sahte metrik üretmez.** | Sayılar gerçek koşulardan gelir. Demo (`mock`) kipinde gerçek bir koşudan kaydedilmiş olaylar yeniden oynatılır. Bu koşular her yerde **DEMO** rozetiyle görünür ve registry'ye terfi edilemez. Demo kipinde değerlendirme de başlatılamaz. |
| Ölçülmemiş bir değeri ölçülmüş gibi **göstermez**. | Tahmin yapılamayan yerde "Ölçülmedi" yazar. Eksik kanıt gizlenmez, **Eksik kanıt** rozetiyle gösterilir. |
| Yargıç (LLM-as-judge) olarak **harici bir API kullanmaz**. | Gold set'iniz üçüncü bir tarafa gitmesin diye yargıç, makinede yüklenen bir modeldir. Bkz. [Değerlendirme](/app/docs/degerlendirme). |
| Veriyi **otomatik anonimleştirmez**. | **Anonimleştirme yapıldı** kutusu yalnızca bir beyandır ve sorumluluk veriyi yükleyendedir. |
| Kaydedilen sırları (ör. Hugging Face token'ı) **geri göstermez**. | Yönetici dahil kimse sırrın tamamını göremez, yalnızca maskeli son karakterler görünür. Yeni bir değer kaydedilir. |
| **Bayesian hiperparametre araması** yapmaz. | Grid ve random tarama vardır. Bkz. [Taramalar](/app/docs/taramalar). |

Bazı yetenekler donanıma bağlıdır. Örneğin 4-bit/8-bit quantization `bitsandbytes` kütüphanesini, o da CUDA'yı gerektirir; Apple Silicon makinede ön-uçuş kontrolü bu ayarı engeller. Ayrıntılar [Donanım, bellek ve kapasite](/app/docs/donanim) bölümünde.

Kılavuzda geçen ölçümler (süreler, bellek kullanımı, saniyedeki token sayısı) Akort'un geliştirildiği üç test makinesinden birinde alındı ve metin hangisi olduğunu söyler: 8 GB'lık RTX 4060 kartlı bir Linux iş istasyonu, bir NVIDIA DGX Spark ve bir Apple Silicon MacBook Pro. Donanımları [Test ortamları](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.tr.md) sayfasında listelenir. Bu sayılar o makinede ne olduğunu gösterir; sizin donanımınızda sonuç farklı olabilir.

## Büyük resim: bir modelin yaşam döngüsü

```
Proje
 └─ Veri seti ──► Versiyon (doğrulanır, kilitlenir, bölünür)
        ▲                │
   (Etiketleme)          ▼
                Eğitim = şablon + taban model + parametreler
                         │  ön-uçuş kontrolü → kuyruk
                         ▼
                Koşu: canlı metrikler, loglar, checkpoint'ler
                         ▼
                Model versiyonu (Taslak)
                         ▼
                Değerlendirme (değerlendirme seti + baseline)
                         ▼
                Doğrulandı → terfi kapısı (gold set) → Yayında
                         ▼
                Dışa aktarım / Hugging Face Hub yayını

Yan kollar:  RAG ölçümü (retriever gerçekten iyi mi?)
             Çıkarım oturumu (modeli süreli bir oturumda deneme)
```

| Kavram | Ne demek | Ayrıntı |
|---|---|---|
| **Proje** | Çalışmaların en üst kabıdır: veri setleri, eğitimler, modeller ve değerlendirmeler bir projeye aittir. Proje oluştururken seçtiğiniz **Alan** (Siber güvenlik, Sağlık, Genel) değerlendirme metriklerini ve uyarıları belirler. | [Yönetim ve güvenlik](/app/docs/yonetim) |
| **Veri seti** ve **versiyon** | Veri seti bir ad ve bir formattan oluşur, içerik ise versiyonlarda durur. Doğrulamadan geçen versiyon **Hazır** olur ve kilitlenir. Veriyi değiştirmek yeni bir versiyon açmak demektir, böylece eski versiyonla eğitilmiş modelin kökeni bozulmaz. | [Veri setleri ve etiketleme](/app/docs/veri) |
| **Format** | Her satırın yapısıdır (ör. `text-classification`, `instruction`, `messages`). Hangi şablonların kullanılabileceğini format belirler. | [Veri setleri ve etiketleme](/app/docs/veri) |
| **Split** | Versiyon doğrulanırken satırlar bir kez train, doğrulama ve test bölümlerine ayrılır. Aynı seed ve aynı içerik her zaman aynı bölmeyi üretir. Eğitim train ve doğrulama bölümlerini kullanır, değerlendirme varsayılan olarak test bölümünü ölçer. | [Veri setleri ve etiketleme](/app/docs/veri) |
| **Etiketleme** (isteğe bağlı) | Ham veriyi platform içinde etiketlersiniz. Sonuç, yeni ve değiştirilemez bir veri seti versiyonudur. | [Veri setleri ve etiketleme](/app/docs/veri) |
| **Şablon** | Sürümlü, sabit bir eğitim tarifidir; 12 tane vardır. Siz yalnızca parametreleri doldurursunuz. | [Eğitim şablonları](/app/docs/sablonlar) |
| **Taban model** | Üzerine ince ayar yapılan hazır modeldir ve katalogdan seçilir. Katalog, her modelin hangi donanımda doğrulandığını gösterir. | [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir) |
| **Parametreler** | Şablonun ayarlarıdır: öğrenme oranı, epoch, batch… Varsayılanlar şablondan gelir ve sunucu bunları makinenin yeteneğine göre ayarlar. Aralık dışındaki değerler reddedilir. | [Eğitim parametreleri](/app/docs/egitim-parametreleri) |
| **Ön-uçuş kontrolü** | Formdaki her değişiklikte sunucuda çalışan denetimdir: VRAM tahmini, veri ile şablonun uyumu, disk, kuyruk. Engelleyici bir bulgu varsa iş kuyruğa alınmaz. | [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir) |
| **Eğitim (iş) ve koşu** | Kuyruğa aldığınız eğitim bir koşu üretir. Koşunun canlı metrikleri, logları ve checkpoint'leri olur. | [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir) |
| **Checkpoint** | Eğitim sırasında belirli adımlarda kaydedilen ağırlıklardır. "En iyi" checkpoint'i şablonun en iyi model metriği belirler. Saklama politikası en iyi ve son N checkpoint dışındakileri siler. | [Eğitim parametreleri](/app/docs/egitim-parametreleri) |
| **Tarama** | Aynı şablonla birden çok parametre kombinasyonunu sırayla koşturur (grid ya da random). | [Hiperparametre taramaları](/app/docs/taramalar) |
| **Model** ve **model versiyonu** | Model, ince ayarlı modelinizin adıdır. Versiyon ise bir koşunun belirli bir checkpoint'inden üretilmiş kayıttır. Durumları **Taslak**, **Doğrulandı**, **Yayında** ve **Arşivlendi**'dir. | [Modeller ve yayın](/app/docs/modeller) |
| **Değerlendirme seti** | Hangi veri versiyonunun hangi bölümünün hangi metriklerle ölçüleceğini sabitler. Aynı setle ölçülen sonuçlar birbiriyle karşılaştırılabilir. | [Değerlendirme](/app/docs/degerlendirme) |
| **Baseline** | Sonucun karşılaştırıldığı referanstır: **Çoğunluk sınıfı**, **Rastgele**, **Önceki versiyon** ya da **Yok**. Baseline olmadan tek başına bir F1 değerinin iyi mi kötü mü olduğu söylenemez. | [Değerlendirme](/app/docs/degerlendirme) |
| **Gold set** | Projede en fazla bir tane olabilir. Terfi kapısı bu setteki değerlendirmeye bakar. | [Değerlendirme](/app/docs/degerlendirme) |
| **Terfi (promote) ve onay** | **Doğrulandı** durumundaki bir versiyonu **Yayında** durumuna geçirmeden önce bir kapı çalışır. Kapı geçmezse terfi ancak yazılı bir gerekçeyle yapılır. İki kişi kuralı açıksa ikinci bir kişinin [Onaylar](/app/approvals) sayfasından onaylaması gerekir. | [Modeller ve yayın](/app/docs/modeller) |
| **Dışa aktarım** | Versiyonu laboratuvar dışında kullanılacak biçime çevirir: yalnızca adapter, birleştirilmiş safetensors, GGUF, vLLM'e hazır paket, Ollama Modelfile, zip paket ya da Hugging Face Hub yayını. | [Modeller ve yayın](/app/docs/modeller) |
| **RAG (Retrieval)** | Eğittiğiniz embedding ya da reranker modelinin getirme kalitesini korpus, indeks ve sorgu kümesiyle ölçer. | [RAG — Bilgi erişimi](/app/docs/rag) |
| **Çıkarım oturumu** | Bir taban modeli ya da eğittiğiniz bir versiyonu süreli bir oturumda açarsınız. Sohbet ekranında denersiniz, kapasitesini ölçersiniz ve değerlendirme setlerini ona karşı koşarsınız. | [Çıkarım oturumları](/app/docs/cikarim) |

## Arayüz turu

### Yan menü

Menü yaşam döngüsünün sırasını izler:

| Bölüm | Öğeler | Ne için |
|---|---|---|
| (başlıksız) | **Panel** | Projede şu an sizi bekleyenler: çalışan işler, dikkat gerektirenler, son eğitimler, şablon başına en iyi sonuç, makine durumu. |
| **Veri** | **Veri Setleri** · **Etiketleme** | Veri yükleme, doğrulama, versiyonlar ve etiketleme projeleri. |
| **Deney** | **Eğitimler** (altında **Taramalar** ve **Karşılaştır**) · **Değerlendirmeler** · **Retrieval** | Eğitim başlatma ve izleme, koşuları karşılaştırma, ölçüm. |
| **Model** | **Modeller** (altında **Çıkarım**) · **Dışa Aktarımlar** | Versiyonlar, terfi, dışa aktarım, çıkarım oturumları. |
| **Yönetim** (katlanabilir) | **Onaylar** · **Projeler** · **Donanım** · **Altyapı** · **Denetim Kayıtları** · **Ayarlar** | Onay istekleri, proje yönetişimi, kapasite planlama, sistem durumu, hesap ve kurulum ayarları. **Denetim Kayıtları** yalnızca yönetici ve güvenlik denetçisine görünür. |

Bilmeniz gereken birkaç ayrıntı:

- **Rozetler:** **Eğitimler**'in yanındaki sayı o an çalışan eğitimleri, **Onaylar**'ın yanındaki sayı bekleyen onayları gösterir. **Yönetim** grubu kapalıyken bile bekleyen onay sayısı grup başlığında görünür.
- **Registry**, Modeller sayfasının *Tüm versiyonlar* görünümüdür; ayrı bir menü öğesi değildir.
- Menünün altında VRAM, **Kuyruk uzunluğu** ve **Disk** için küçük bir gösterge bulunur. Kısa ekranlarda bu gösterge gizlenir, aynı bilgiler [Altyapı](/app/infrastructure) sayfasında da vardır.
- En alt satırda menüyü daraltma, tema, dil (TR/EN) ve **Çıkış yap** düğmeleri yer alır. Menü daraltılınca proje seçici ve alt öğeler (Taramalar, Karşılaştır, Çıkarım) gizlenir; bunlara komut paletinden ya da kısayollarla ulaşabilirsiniz.
- Mobilde menü bir çekmecedir ve sayfa değişince kendiliğinden kapanır.

### Proje seçici

Menünün en üstünde **Proje** başlığı altında bir seçim kutusu ve **Tüm projeler** bağlantısı durur. Seçtiğiniz proje *etkin proje* olur. Listeler bu projeye göre süzülür, yeni kayıtlar da bu projede oluşturulur. Seçim tarayıcınızda saklanır. Hiç seçim yapmadıysanız listedeki ilk proje kendiliğinden seçilir. [Projeler](/app/projects) sayfasında da kartın **Etkin yap** düğmesiyle seçebilirsiniz; etkin projenin kartında düğme **Etkin proje** yazar.

> **İpucu:** Başka bir projeye ait bir kaydı açtığınızda (ör. bir veri setinde **Bu veriyle eğit** dediğinizde ya da başka projedeki bir koşuyu klonladığınızda) etkin proje o kaydın projesine geçer ve ekranda bunu söyleyen bir not çıkar. İş, kaydın kendi projesinde kuyruğa alınır.

### Üst çubuk: arama ve komut paleti

Ekranın üst ortasındaki arama kutusu (*Sayfa, proje, veri seti veya eğitim ara...*) komut paletini açar. Paleti her yerden `⌘K` ile (Windows/Linux'ta `Ctrl+K`) de açabilirsiniz. Sonuçlar dört gruptadır:

- **Bu sayfada:** Bulunduğunuz sayfanın eylemleri. Örneğin bir koşuda **Bu koşuyu karşılaştır** ya da çalışan bir işte **Eğitimi iptal et**.
- **Eylemler:** Örneğin **Yeni eğitim**, **Veri seti oluştur**, **Koşuları karşılaştır**, **Klavye kısayolları**, tema, **Tablo yoğunluğunu değiştir** ve dil.
- **Sayfalar:** Menüdeki her sayfa.
- **Kayıtlar:** Proje, veri seti ve eğitim adlarında canlı arama.

Üst çubuğun sağında klavye simgesi (**Klavye kısayolları**), bu kılavuzu açan **Kılavuz** bağlantısı (kitap simgesi) ve Ayarlar'a giden dişli simgesi bulunur.

### Klavye kısayolları

Gezinme kısayolları iki tuşludur: önce `g`, hemen ardından bir harf. Bir metin alanına yazarken çalışmazlar. Tam listeyi `?` tuşuyla açabilirsiniz.

| Kısayol | Gider | Kısayol | Gider |
|---|---|---|---|
| `g d` | Panel | `g e` | Değerlendirmeler |
| `g v` | Veri Setleri | `g q` | Retrieval |
| `g l` | Etiketleme | `g m` | Modeller |
| `g r` | Eğitimler | `g x` | Dışa Aktarımlar |
| `g n` | Yeni eğitim | `g a` | Onaylar |
| `g w` | Taramalar | `g p` | Projeler |
| `g c` | Karşılaştır | `g h` / `g i` / `g s` | Donanım / Altyapı / Ayarlar |

Yeni eğitim formunda `Ctrl/⌘ + Enter`, form kuyruğa alınabilir durumdaysa işi kuyruğa alır.

### Tema, dil ve görünüm

- **Tema:** Ay/güneş simgesi açık ve koyu tema arasında geçiş yapar.
- **Dil:** Menünün altındaki TR/EN düğmesi arayüz dilini değiştirir. Seçim tarayıcıda saklanır ve sunucuya gönderilmez.
- **Tablo yoğunluğu:** **Ayarlar → Görünüm** bölümünden ya da komut paletinden değiştirilir.

### Bu kılavuz

Kılavuzu her sayfadan üst çubuktaki **Kılavuz** bağlantısıyla ya da komut paletinde "Kılavuz" yazarak açarsınız. Sayfanın solunda bölümler dört grupta listelenir: **Başlangıç**, **Model geliştirme**, **Kullanım ve işletim** ve **Başvuru**. Üstteki **Kılavuzda ara…** kutusu bütün bölümlerde arar. Geniş ekranlarda sağdaki **Bu sayfada** listesiyle bölümün başlıklarına atlayabilirsiniz. Bölüm sonundaki **Önceki** ve **Sonraki** bağlantıları sırayla okumanızı kolaylaştırır. Kılavuz arayüz diliyle açılır: Türkçe arayüzde bu ayrıntılı sürüm, İngilizce arayüzde aynı bölümlerin daha kısa İngilizce sürümü görünür.

Okurken şu kurallar geçerlidir:

- **Kalın** yazılmış düğme ve alan adları ekranda gördüğünüz metnin aynısıdır.
- `Kod biçimindeki` adlar API alanları, yapılandırma anahtarları ya da şablon anahtarlarıdır.
- Kutucukların dört türü vardır: **İpucu** pratik bir öneridir. **Dikkat** veri ya da emek kaybı riskini gösterir. **Not** yan bilgidir. **Teknik ayrıntı** arka planda ne olduğunu mühendis gözüyle anlatır.
- Platformun davranışını anlatan cümleler kodla karşılaştırılarak yazıldı. Genel makine öğrenmesi bilgisi verilen yerlerde bu ayrıca belirtilir.

## Roller ve yetkiler

Ne yapabileceğinizi iki tür rol belirler:

- **Küresel rol** hesabınıza verilir: **Yönetici**, **Güvenlik denetçisi**, **Platform operatörü**, **Araştırmacı** ya da **Gözlemci** (salt okunur hesap). Kurum genelindeki işleri ve proje oluşturmayı belirler.
- **Proje rolü** proje üyeliğinize verilir: **Sahip**, **Bakımcı**, **Katkıcı**, **Onaylayıcı** ya da **İzleyici**. O projede ne yapabileceğinizi belirler. Projeyi oluşturan sahibidir.

| İşlem | İzleyici | Onaylayıcı | Katkıcı | Bakımcı | Sahip |
|---|---|---|---|---|---|
| Projenin veri setlerini, eğitimlerini, raporlarını okuma | ✓ | ✓ | ✓ | ✓ | ✓ |
| Veri seti, eğitim, tarama, değerlendirme, dışa aktarım ve çıkarım oturumu başlatma | — | — | ✓ | ✓ | ✓ |
| Bekleyen bir onayı onaylama ya da reddetme (kendi isteği hariç) | — | ✓ | — | ✓ | ✓ |
| Aşama yükseltme, Hub'a yayın, silme ve arşivleme (veri, eğitim, checkpoint, model) | — | — | — | ✓ | ✓ |
| Üyeler ve proje rolleri, projeyi arşivleme | — | — | — | — | ✓ |

İki kişi kuralını, kotaları ve kullanıcıları yönetici yönetir. Kimlik bilgilerini (sırlar), webhook'ları, model kataloğunu ve altyapı işletimini yönetici ile platform operatörü yönetir; platform operatörü proje verisine yalnızca üye olduğu projelerde, proje rolü kadar erişir. [Denetim Kayıtları](/app/audit) yönetici ve güvenlik denetçisine açıktır. Kurumunuz kendi rollerini de tanımlayabilir. Ayrıntı ve tam tablo: [Yönetim ve güvenlik](/app/docs/yonetim#kullanicilar-ve-roller).

- Bir işlem için yetkiniz yoksa ilgili düğme (**Eğitim başlat**, **Veri seti oluştur**, **Set oluştur** vb.) size gösterilmez; sayfayı adresinden açarsanız hangi yetkinin gerektiği yazar.
- Platformda kendi kendine kayıt olunmaz. Hesapları yönetici **Ayarlar → Kullanıcılar** bölümünden açar. Kurumsal giriş (SSO) etkinse kullanıcı ilk girişinde oluşur.
- Bir projeyi göremiyorsanız yöneticiden ya da proje sahibinden sizi projeye üye eklemesini isteyin.
- API token'ları hiçbir zaman yönetici yetkisi taşımaz. Token, sahibinin yalnızca üyesi olduğu projelerde ve kapsamı kadar iş yapar.

> **Not:** İki adımlı doğrulama (MFA), API token'ları, SSO, kotalar ve iki kişi kuralının ayrıntıları [Yönetim ve güvenlik](/app/docs/yonetim) bölümündedir. Kurulumda bazı roller için MFA zorunlu kılınabilir (`MFA_REQUIRED_ROLES`). Bu durumda o roldeki, MFA'sı olmayan kullanıcı parolasını girdikten sonra uygulamaya alınmadan önce kurulum ekranına yönlendirilir.

## İlk modeliniz: adım adım

Bu bölümde küçük bir **metin sınıflandırıcı** eğiteceksiniz: log satırlarını saldırı türüne göre etiketleyen bir model. Bu senaryo ilk deneme için uygun, çünkü:

- Model küçüktür (katalogdaki *BERTurk Base (cased)* yaklaşık 110 milyon parametreli bir encoder'dır), bu yüzden eğitim bir LLM ince ayarına göre çok daha kısa sürer.
- Tokenizasyon önizlemesi gerektirmez, form kısa kalır.
- Sonuç, **Çoğunluk sınıfı** baseline'ına karşı net biçimde okunur.

Ön koşullar: çalışacağınız projede proje rolünüz en az **Katkıcı** olmalı (yönetici her projede yetkilidir); yeni proje oluşturacaksanız küresel rolünüz **Araştırmacı** ya da **Yönetici** olmalı. Platform demo (`mock`) kipinde olmamalı, aksi halde son adımdaki değerlendirme başlatılamaz.

> **İpucu:** [Panel](/app) sayfasındaki **İlk modelinize 5 adım** kartı bu yolun kısa bir haritasıdır: Proje → Veri seti → Eğitim → Değerlendirme → Dışa aktarım. Hangi adımın tamamlandığını, sıradakinin ne olduğunu gösterir ve her adıma giden bir düğme sunar.

### 1. Giriş yapın

Karşılama sayfasında **Giriş yap**'a basın, **Oturum aç** ekranında **E-posta** ve **Parola** alanlarını doldurun. Kurumsal giriş (SSO) etkinse ayrıca kimlik sağlayıcının adını taşıyan bir *"… ile giriş yap"* düğmesi görünür. Hesabınızda iki adımlı doğrulama açıksa parolanın ardından 6 haneli kod istenir. Giriş yapınca **Panel** açılır.

### 2. Bir proje seçin ya da oluşturun

Menüdeki proje seçicide çalışacağınız proje görünüyorsa bu adımı atlayın. Yoksa:

1. **Tüm projeler** bağlantısına (ya da **Yönetim → Projeler**) gidin ve **Proje oluştur**'a basın.
2. **Proje adı** alanını doldurun. **Alan** olarak bu senaryo için *Siber güvenlik* uygun. **Açıklama** isteğe bağlıdır.
3. Oluşturduktan sonra proje seçicide bu projenin seçili olduğunu kontrol edin.

> **Not:** Alan seçimi değerlendirmede neyin öne çıkarılacağını değiştirir. Siber güvenlikte sınıf dengesizliği tipik olduğu için platform accuracy yerine PR-AUC ve sabit TPR'deki FPR gibi göstergeleri vurgular. Bkz. [Değerlendirme](/app/docs/degerlendirme).

### 3. Veri dosyasını hazırlayın

`text-classification` formatında her satır tek bir JSON nesnesidir ve iki alan taşır: `text` (en az 3 karakter) ve `label`. Örnek bir `loglar.jsonl`:

```json
{"text": "Failed password for root from 203.0.113.7 port 52144 ssh2", "label": "brute_force"}
{"text": "GET /urun.php?id=1' OR '1'='1 HTTP/1.1", "label": "sql_injection"}
{"text": "Accepted publickey for deploy from 10.0.4.12 port 50122 ssh2", "label": "normal"}
{"text": "GET /ara?q=%3Cscript%3Ealert(1)%3C/script%3E HTTP/1.1", "label": "xss"}
{"text": "Session opened for user backup by (uid=0)", "label": "normal"}
```

- `label` bir metin ya da sayı olabilir. Birden çok etiket taşıyan satırlarda `label` bir liste olur ve veri *çok etiketli* sayılır.
- Dosya seçicisi `.jsonl` ve `.json` uzantılı dosyaları kabul eder. Her satırda tek bir JSON nesnesi bulunmalıdır.
- Formatın beklediği yapıdan emin değilseniz yükleme ekranındaki **Örnek dosyayı indir** düğmesi o formatın örnek dosyasını verir.

> **Dikkat:** Tek bir hatalı satır (eksik `label`, 3 karakterden kısa metin, bozuk JSON) bütün versiyonu **Geçersiz** yapar. Doğrulama hataları satır numarası, kod ve açıklamayla listelenir.

> **İpucu:** Değerlendirme, test bölümünü ölçer. Test oranı 0.1 iken 50 satırlık bir dosyada test bölümüne yaklaşık 5 satır düşer, bu kadar azla ölçülen bir sayının güven aralığı çok geniş olur. Genel bir kural olarak her sınıftan en az birkaç düzine örnekle başlayın. Bu, platformun koyduğu bir sınır değildir, ölçümün anlamlı olması içindir.

### 4. Veri setini yükleyin ve doğrulayın

1. [Veri Setleri](/app/datasets) sayfasında **Veri seti oluştur**'a basın.
2. **1 · Dosya:** Dosyanızı seçin ya da sürükleyip bırakın. Platform ilk satırlardan formatı tespit eder, ilk satırları önizler ve örnek satırların kaçının doğrulamadan geçtiğini yazar. **Bu veriyle eğitilebilir:** satırında bu formatı kabul eden şablonlar listelenir. Dosya bu aşamada henüz yüklenmez.
3. **2 · Format:** Tespit edilen formatla (`text-classification`) dolar. Elle farklı bir format seçerseniz form, doğrulamanın muhtemelen başarısız olacağı konusunda uyarır.
4. **3 · Bilgiler:** **Veri seti adı** dosya adından gelir. **Sınıflandırma** varsayılan olarak *Kurum içi*'dir. **Lisans**, **Saklama notu** ve **Anonimleştirme yapıldı** alanlarını gerektiği gibi doldurun.
5. **4 · Bölme (split):** **Eğitim oranı** 0.8, **Doğrulama oranı** 0.1 ve **Test oranı** 0.1, **Seed** 42'dir. Oranların toplamı 1 olmalıdır. **Etikete göre tabakala** açık kalsın: her bölümde sınıf oranları korunur ve nadir sınıflar test bölümünden kaybolmaz.
6. **Doğrulamayı başlat**'a basın.

Platform veri setini ve ilk versiyonunu (v1) oluşturur, dosyayı yükler ve doğrulamayı kuyruğa alır. Ardından veri setinin detay sayfası açılır. Versiyonun durumu **Yükleniyor** → **Doğrulanıyor** → **Hazır** (ya da **Geçersiz**) sırasıyla ilerler.

Detay sayfasında **Detay**, **İstatistikler**, **Dosyalar**, **Versiyonlar**, **Datasheet** ve **Veri seti kartı** sekmeleri bulunur. Eğitimden önce **İstatistikler** sekmesine bakın: **Sınıf dağılımı** dengesizliği, **Sızıntı taraması** ise train ile değerlendirme bölümleri arasındaki yakın kopyaları gösterir. Yakın kopya varsa değerlendirme sonuçları iyimser çıkabilir.

> **Teknik ayrıntı:** 8 MB'tan büyük dosyalar 8 MB'lık parçalar halinde yüklenir. Doğrulama `cpu` kuyruğunda koşar. Doğrulama başarılı olduğunda versiyon kilitlenir (immutable) ve içerik hash'i ile split hash'i kaydedilir. Aynı içerik ve aynı seed her zaman aynı bölmeyi verir, bu yüzden iki koşunun aynı test bölümünde ölçülüp ölçülmediği hash'ten anlaşılır.

### 5. Versiyonları anlayın

İlk versiyon (v1) veri setiyle birlikte kendiliğinden oluştu. Veriyi değiştirmek isterseniz detay sayfasındaki **Yeni versiyon** düğmesi boş bir versiyon açar. Dosyaları **Dosyalar** sekmesinden yükleyip doğrularsınız ve önceki versiyonlar olduğu gibi kalır. Eğitim yalnızca **Hazır** durumdaki bir versiyonla başlatılabilir.

Ayrıntılar (uzak kaynaktan alma, manifestli ses/görsel verisi, datasheet, etiketleme): [Veri setleri ve etiketleme](/app/docs/veri).

### 6. Yeni eğitim formunu doldurun

Formu açmanın üç yolu vardır: veri seti detayındaki **Bu veriyle eğit** düğmesi (veri seti ve uygun şablon seçili gelir), [Eğitimler](/app/runs) sayfasındaki **Eğitim başlat** düğmesi ya da `g n` kısayolu. [Yeni eğitim](/app/runs/new) sayfası tek bir sayfadır ve bölümlere ayrılmıştır. Solda (dar ekranda üstte) bölümler arası gezinme şeridi, sağda yapışkan **Özet ve ön-uçuş** paneli bulunur.

**Ne yapmak istiyorsunuz?** Şablonlar gruplara ayrılmış kartlar olarak listelenir (**Metin üretimi (LLM)**, **Metin anlama**, **Ses**, **Görsel**, **Tablo**, **Değerlendirme**). Form boş açıldığında `llm-sft-lora` seçili gelir. **Metin anlama** grubundan metin sınıflandırma kartını (`text-classification`, açıklaması *"Metinleri etiketlere ayırın"*) seçin. Kartlardaki **Uyumlu veri: N** rozeti bu projede o şablona uygun kaç veri seti olduğunu gösterir. Aynı bölümde iki ad alanı vardır:

- **Eğitim adı** (zorunlu), örneğin `log-siniflandirma-v1`.
- **Üretilecek model adı**, örneğin `log-siniflandirici`. Bu alanı doldurun.

> **Dikkat:** **Üretilecek model adı** boş bırakılırsa eğitim bittiğinde model versiyonu kendiliğinden oluşturulmaz. Versiyonu sonradan koşu sayfasından elle oluşturabilirsiniz (9. adım), ama dışa aktarım ve terfi bir versiyon ister.

**Veri seti:** Yalnızca şablonun kabul ettiği formattaki veri setleri listelenir. Veri setinizi seçin. **Versiyon** listesinde yalnızca **Hazır** versiyonlar görünür ve biri kendiliğinden seçilir.

**Taban model:** Liste seçilen göreve göre süzülür. Her satırda modelin hangi donanımda doğrulandığı yazar (*bu makinede doğrulandı*, *… üzerinde ölçüldü* ya da *doğrulanmamış*). **Yalnızca bu makinede doğrulanmış modeller** filtresi listeyi daraltır. Bu makinede doğrulanmış model yoksa platform tüm modelleri listeler ve VRAM tahmininin daha belirsiz olduğunu not eder. *BERTurk Base (cased)* seçin.

**Ayarlar:** Varsayılanlar şablondan gelir ve sunucu bunları makinenin yeteneğine göre ayarlar. Bu şablonun bazı varsayılanları şunlardır: `num_epochs` 3, `learning_rate` 2e-5, `per_device_batch_size` 16, `max_seq_length` 256 ve en iyi checkpoint'i seçen metrik olarak `metric_for_best_model` = `f1_macro`. Açıklaması olan parametrelerin yanındaki (i) düğmesi parametrenin ne yaptığını ve **Etkisi**'ni açar. **Gelişmiş ayarlar (N)** kutusu işaretlenince gelişmiş alanlar da gösterilir. İlk denemede varsayılanlara dokunmayın. Ne zaman neyi değiştireceğiniz [Eğitim parametreleri](/app/docs/egitim-parametreleri) bölümündedir.

### 7. Ön-uçuş kontrolünü ve önizlemeyi okuyun

Formda her değişiklik yaptığınızda sunucu iki şeyi yeniden hesaplar.

**Özet ve ön-uçuş** paneli (sağda):

- **Özet satırları:** Görev, Veri, Taban model, işi alacak **Makine** ve gerçekten kullanılacak **Eğitim arka ucu**.
- **VRAM göstergesi:** Tahmini bellek ve dağılımı (ağırlıklar, aktivasyon, optimizer, gradyan…). Bölgeler **Güvenli**, **Sınırda** ve **Kapasiteyi aşıyor**'dur. Kapasite aşılırsa iş kuyruğa alınmaz. Öneriler **Uygula** düğmesiyle forma tek tıkla yazılır.
- **Tahmini adım** ve **Tahmini süre:** Süre, bu donanımda ölçülmüş benzer koşulardan hesaplanır. Bu şablon, model ve donanım üçlüsünde daha önce tamamlanmış bir koşu yoksa **Ölçülmedi** yazar; ilk koşu bu ölçümü üretir.
- **Kuyruğa almak için:** Eksiklerin listesi (eğitim adı, veri seti versiyonu, taban model…). Her maddeye tıklayınca ilgili bölüme gidilir.
- **Bulgular:** Engelleyici olanlar **Kuyruğa alınamaz** başlığı altında, ardından uyarılar ve notlar gelir. Düzeltmesi bilinen bulguların yanında **Düzeltme: …** ve **Uygula** düğmesi bulunur. Her şey yolundaysa *"Kontroller başarılı. Eğitim kuyruğa alınabilir."* yazar.

Karşınıza çıkabilecek tipik bulgular:

| Bulgu | Anlamı |
|---|---|
| Veri seti versiyonu … durumunda. Önce doğrulamanın tamamlanması gerekir. | Versiyon henüz **Hazır** değil. |
| Tahmini VRAM …, kapasite …. Bu yapılandırma kuyruğa alınamaz. | Batch, dizi uzunluğu ya da model sığmıyor. Önerileri uygulayın. |
| … train/eval yakın kopya çifti var; değerlendirme sonuçları iyimser çıkabilir. | Sızıntı taraması yakın kopya buldu. |
| Kuyruktaki iş sayısı: …. GPU eşzamanlılığı 1; bu iş sırasını bekleyecek. | Engel değildir, iş sıraya girer. |
| Bu iş ~… ayıracak; şu an bütçede … boş. Kuyrukta bekler, yer açılınca kendiliğinden başlar. | Engel değildir. Çok yuvada koşan işler ve oturumlar belleği tutuyor; iş yer açılınca başlar. |
| Disk kullanımı …, eşik …. Yeni iş kuyruğa alınmıyor. | Eski checkpoint'leri temizlemek gerekir. |
| Ağ çıkışı kapalı ve '…' paylaşılan Hugging Face önbelleğinde yok. | Model önce önbelleğe indirilmeli ya da bu iş için ağ çıkışına izin verilmeli. |

**Arkada gerçekte ne çalışıyor** paneli (formun altında): Eğitim konteynerine verilecek konfigürasyon dosyasının kendisidir ve gerçek çalıştırmayla aynı sunucu kodundan üretilir. Yanında **Image**, **Giriş noktası**, **Kuyruk**, **Çalışan kullanıcı**, **Bağlamalar** ve **Çıkış kodları** yer alır. Sır değerleri gösterilmez, yalnızca değişkenin adı ve nereden geldiği yazar.

**Özet ve ön-uçuş** panelindeki **Kodu al** düğmesi aynı kurulumu API ile tekrarlamak için hazır bir kod verir. Token koda yazılmaz, `$AKORT_TOKEN` ortam değişkeninden okunur.

Hazır olduğunuzda **Kuyruğa al**'a basın (ya da `Ctrl/⌘ + Enter`). *"Eğitim kuyruğa alındı."* bildirimi çıkar ve koşunun sayfası açılır.

> **Teknik ayrıntı:** Ön-uçuş yalnızca arayüzde çalışan bir kontrol değildir. Kuyruğa alma isteği geldiğinde sunucu aynı kontrolü yeniden çalıştırır ve engelleyici bir bulgu varsa işi `preflight_failed` hatasıyla reddeder. Konfigürasyon şablonun şemasına göre tip ve aralık doğrulamasından geçer. Aralık dışındaki değerler forma girilse bile kabul edilmez.

### 8. Koşuyu izleyin

Koşu sayfasının üstünde durum, aşama ve özet sayılar bulunur.

- **Durum:** **Kuyrukta**, **Hazırlanıyor**, **Çalışıyor**, **Tamamlandı**, **Başarısız**, **İptal edildi** ya da **Bağlantı koptu**. Kuyruktaysa **Kuyruk sırası** yazar.
- **Aşamalar:** Model yükleniyor → Tokenize ediliyor → Ön işleme → Eğitiliyor → Değerlendiriliyor → Kaydediliyor → Tamamlandı.
- **Sayılar:** Çalışırken **Adım** (ilerleme çubuğuyla), **Tahmini kalan süre**, epoch ve **İşlem hızı** görünür. Koşu bitince bunların yerini **Toplam süre** ve **Birincil metrik** alır. **Tepe VRAM** ve ortalama GPU kullanımı her durumda gösterilir; işin host RAM tepesi ölçüldüyse onların altında durur.

Sekmeler:

| Sekme | İçerik |
|---|---|
| **Metrikler** | Canlı grafikler: birincil metrik başta, ardından değerlendirme, eğitim (loss, öğrenme oranı) ve sistem grupları. |
| **Kanıt** | **Tekrarlanabilirlik** (imaj, hızlandırıcı, commit, split hash, kütüphane sürümleri) ve **Ön-uçuş kalibrasyonu** (tahmin edilen ile ölçülen tepe bellek arasındaki sapma). |
| **Rapor** | Kaynak tüketimi ve tek parça koşu raporu (**Markdown indir**). |
| **Loglar** | Canlı log akışı: seviye filtresi, **Log içinde ara**, **Otomatik kaydırma**. |
| **Checkpoint’ler** | Kaydedilen adımlar, **En iyi** ve **Korumalı** rozetleri. |
| **Üretim örnekleri** | Metin üreten şablonlarda eğitim sırasında üretilen istem/çıktı çiftleri. |
| **Konfigürasyon** | Koşunun künyesi (şablon, seed, süre, MLflow run, sağlayıcı) ve işe giden tam konfigürasyon. |

İlk üç sekme karar vermek için gereken bilgiyi taşır. Diğer dördü ham kayıtlardır ve bir tık derindedir. Sayfa başlığındaki **Reprodüksiyon paketi** düğmesi git commit'i, kütüphane sürümlerini, konfigürasyonu, seed'i, veri hash'lerini ve ölçümleri içeren paketi indirir.

> **Teknik ayrıntı:** Metrikler, loglar ve aşama değişimleri sayfaya sunucudan itilir (Server-Sent Events). Sayfa yoklama yapmaz, sunucu yeni bir olay olduğunda gönderir.

Bir şey ters giderse:

- **Eğitimi iptal et:** Konteyner mevcut adımı bitirir, bir checkpoint yazar ve temiz çıkar.
- **Başarısız** bir koşuda **Olası neden** ve **Ne yapmalı** açıklamaları ile son hata satırları gösterilir. **Klonla ve düzelt** düğmesi formu aynı ayarlarla açar. Bellek yetmezliğinde (OOM) platform konfigürasyonu bir kez kendiliğinden düşürüp işi yeniden kuyruğa alabilir. Bu durumda koşuda **Otomatik düşürme uygulandı** notu görünür.
- **Bağlantı koptu** durumunda **Checkpoint’ten devam et** ile son checkpoint'ten sürdürebilirsiniz.

Ayrıntılar: [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

### 9. Model versiyonunu bulun

Koşu tamamlandığında üstte bir **Sonraki adım** şeridi çıkar.

- **Üretilecek model adı** verdiyseniz eğitim, en iyi checkpoint'ten **Taslak** durumunda bir versiyon oluşturmuştur. Şeritte *log-siniflandirici v1* gibi bir düğme görünür. Koşu sayfasındaki **Birincil metrik** kutusunun altında yazan *"Kaydedilen model: en iyi checkpoint (adım N)"* notu versiyonun hangi adımdan geldiğini söyler.
- Model adı vermediyseniz şeritteki **Versiyon oluştur** düğmesini kullanın. Açılan pencerede **Mevcut model** ya da **Yeni model** seçersiniz.

Versiyon sayfasında **Detay**, **Değerlendirmeler (N)**, **Dosyalar**, **Dışa Aktarımlar** ve **Model kartı** sekmeleri bulunur. Aynı versiyonları [Modeller](/app/models) sayfasından da bulabilirsiniz.

### 10. Bir değerlendirme seti oluşturun

Değerlendirme seti hangi verinin hangi metriklerle ölçüleceğini sabitler. Eğitim sürerken de oluşturabilirsiniz.

1. [Değerlendirmeler](/app/evaluations) sayfasında **Set oluştur**'a basın.
2. **Set adı** girin, örneğin `log-test`.
3. **Görev tipi** olarak `text-classification` seçin.
4. **Veri Setleri** ve **Versiyon** alanlarında eğitimde kullandığınız veri setini ve aynı **Hazır** versiyonu seçin.
5. Projenin terfi kapısında bu setin kullanılmasını istiyorsanız **Gold set** kutusunu işaretleyin. Projede yalnızca bir gold set olabilir.
6. **Oluştur**'a basın.

Aynı versiyonu seçmek burada güvenlidir, çünkü set, eğitimin hiç görmediği **test** bölümünü ölçer. Eğitim yalnızca train ve doğrulama bölümlerini kullanır. Test bölümü boşsa set oluşturulmaz ve platform hangi bölümlerin dolu olduğunu söyler; değerlendirme sessizce başka bir bölüme geçmez.

> **Teknik ayrıntı:** Bu pencereden oluşturulan sette birincil metrik, metin sınıflandırmada `f1_macro`, diğer görevlerde `eval_loss`'tur. Ölçülen bölüm `test`, varsayılan baseline ise `majority`'dir. Setin sürümü, ayarlarından hesaplanan bir parmak izidir. Ayarı farklı iki setin sonuçları doğrudan karşılaştırılamaz.

### 11. Değerlendirmeyi başlatın

Değerlendirmeyi koşu sayfasındaki **Değerlendir** düğmesinden, versiyon sayfasından ya da Değerlendirmeler sayfasındaki **Değerlendirme başlat** düğmesinden başlatabilirsiniz. Pencerede şunları seçersiniz:

- **Değerlendirilecek:** **Model versiyonu** (ya da hazır bir çıkarım oturumu varsa **Çıkarım oturumu**).
- **Model versiyonu:** *log-siniflandirici v1*.
- **Değerlendirme seti:** Görevle uyuşan set **önerilen** olarak işaretlenir. Setin görev tipi modelinkiyle uyuşmazsa sonucun anlamlı olmayabileceği yazılır.
- **Baseline:** Sınıflandırmada **Çoğunluk sınıfı** iyi bir başlangıçtır. Seçenekler **Çoğunluk sınıfı**, **Rastgele**, **Önceki versiyon** ve **Yok**'tur.

**Değerlendirme başlat**'a basın. *"Değerlendirme kuyruğa alındı."* bildirimi çıkar.

> **Not:** Versiyon oluşturmadan koşu sayfasından değerlendirme başlatırsanız en iyi checkpoint değerlendirilir. Bu sonuç bir model versiyonuna bağlı değildir ve terfi kapısında sayılmaz.

### 12. Sonuçları okuyun

Değerlendirme raporunun üstünde başlık metrikleri bulunur. Her metriğin altında iki satır yer alır:

- **Baseline farkı:** *"Δ Çoğunluk sınıfı karşısında +…"* biçiminde yazar. Model, her satıra en sık sınıfı söyleyen basit bir kuralı ne kadar geçiyor, onu gösterir. Fark küçükse model veriden pek bir şey öğrenmemiş olabilir.
- **Kanıt satırı:** Örneğin `n=51 örnek · %95 GA [0,414, 0,677] · ölçüldü`. Sayının kaç örnek üzerinde ölçüldüğünü ve güven aralığını gösterir. Aralık genişse iki versiyon arasındaki küçük bir fark gürültü olabilir.

Sekmeler: **Sonuçlar** (karışıklık matrisi ile sınıf bazında **Kesinlik**, **Duyarlılık**, **F1**), **PR-AUC**, **Kalibrasyon**, **Hata analizi**, **Trend**, **Örnek farkı** ve yargıç kullanıldıysa **Yargıç**. **PR-AUC** ve **Kalibrasyon** sekmeleri yalnızca ilgili veri varsa görünür. İlk okumada karışıklık matrisine bakın: hangi sınıflar birbirine karışıyor? Bir hücreye tıklayınca o hücredeki örnekler açılır. Ardından **Hata analizi** sekmesindeki **En yanlış örnekler** listesini (gerçek etiket, tahmin, skor) okuyun. Genel deneyim şudur: en yüksek skorla yapılan yanlışlar çoğu zaman modelden çok veri ya da etiket sorununa işaret eder.

Rapor okunduktan sonra **Sonraki adım** şeridinde **Versiyona git** ve **Terfi kapısını aç** düğmeleri çıkar. Terfi yalnızca **Doğrulandı** durumundaki bir versiyondan yapılır. Önce versiyon sayfasında **Doğrulandı olarak işaretle**, sonra terfi kapısı. Kapı, terfi ve dışa aktarım [Modeller ve yayın](/app/docs/modeller) bölümünde anlatılır. Metriklerin anlamı ve güven aralıkları [Değerlendirme](/app/docs/degerlendirme) bölümündedir.

### Bir LLM ile ilk deneme: neler değişir

Aynı yol bir dil modeli için de geçerlidir. Değişen noktalar şunlardır:

- **Şablon:** **Metin üretimi (LLM)** grubundaki `llm-sft-lora`. Kabul ettiği formatlar `instruction`, `messages` ve `sharegpt`'dir. `instruction` formatında bir satır şöyle görünür (`input` isteğe bağlıdır ve `null` olabilir):

  ```json
  {"instruction": "Bu log satırındaki saldırı türünü açıkla.", "input": "Failed password for root from 203.0.113.7", "output": "SSH üzerinden root hesabına parola deneme saldırısı (brute force)."}
  ```

- **Taban model:** Katalogdaki küçük bir model, örneğin *Qwen2.5 0.5B Instruct*. Model kapalı (gated) bir Hugging Face deposundaysa yöneticinin **Ayarlar → Kimlik bilgileri** bölümüne bir Hugging Face token'ı girmesi gerekir; yoksa ön-uçuş bunu söyler.
- **Tokenizasyon önizlemesi:** `llm-sft-lora`, `llm-orpo-lora` ve `llm-continued-pretrain` şablonlarında zorunludur. **Tokenizasyon ve label mask önizlemesi** bölümünde **Önizlemeyi oluştur**'a basın. Uygulanan sohbet şablonunu, token'ları ve loss'a dahil edilen kısımları inceleyin, ardından **Önizlemeyi onayla**'ya basın. Ayarlarda bir şeyi değiştirdiğinizde onay düşer ve önizlemeyi yeniden onaylamanız gerekir.
- **Bellek:** VRAM burada daha belirleyicidir. Apple Silicon makinede 4-bit/8-bit quantization kullanılamaz ve sunucu varsayılanları buna göre ayarlar. Formdaki bilgi kutusu neyin neden değiştiğini yazar.
- **Değerlendirme:** Seti `llm-sft` görev tipiyle oluşturun. Birincil metrik `eval_loss`'tur. **Çoğunluk sınıfı** ve **Rastgele** baseline'ları yalnızca sınıflandırmada hesaplanır, burada **Önceki versiyon** ile karşılaştırın.

> **Teknik ayrıntı:** Önizleme onayı yalnızca arayüzde tutulmaz. Sunucu, iş kuyruğa alınırken önizlemenin parmak izinin bu şablon, veri versiyonu, taban model ve konfigürasyon için kendi ürettiği önizlemeyle eşleştiğini doğrular. Eşleşmeyen bir parmak izi kabul edilmez.

## Kontrol listesi

1. Rolünüzü biliyorsunuz ve doğru proje seçili.
2. Veri dosyanız seçtiğiniz formatın zorunlu alanlarını taşıyor ve her satır geçerli.
3. Versiyon **Hazır** durumda, **İstatistikler** sekmesindeki sınıf dağılımına ve sızıntı taramasına baktınız.
4. Eğitim formunda **Üretilecek model adı** dolu.
5. **Özet ve ön-uçuş** panelinde engelleyici bulgu yok, VRAM göstergesi **Güvenli** ya da **Sınırda**.
6. Koşu **Tamamlandı**, bir model versiyonu var.
7. Değerlendirme bir baseline'a karşı yapıldı ve kanıt satırındaki `n` ile güven aralığını okudunuz.

## Sonra ne okumalı

- Verinizi hazırlamak, formatlar, versiyonlar ve etiketleme için: [Veri setleri ve etiketleme](/app/docs/veri)
- Bir eğitimin arka planda nasıl koştuğu, kuyruk, ön-uçuş ve hata türleri için: [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir)
- Öğrenme oranı, batch, LoRA gibi ayarları neden ve ne zaman değiştireceğiniz için: [Eğitim parametreleri](/app/docs/egitim-parametreleri)
- 12 şablonun her birinin ne yaptığı ve hangi veriyi istediği için: [Eğitim şablonları](/app/docs/sablonlar)
- Birden çok ayarı sistematik denemek için: [Hiperparametre taramaları](/app/docs/taramalar)
- Metriklerin, baseline'ın, güven aralıklarının ve yargıcın ayrıntıları için: [Değerlendirme](/app/docs/degerlendirme)
- Terfi kapısı, dışa aktarım hedefleri ve Hub yayını için: [Modeller ve yayın](/app/docs/modeller)
- Retriever ölçümü için: [RAG — Bilgi erişimi](/app/docs/rag) · Modeli denemek için: [Çıkarım oturumları](/app/docs/cikarim)
- Bellek tahmini ve donanım sınırları için: [Donanım, bellek ve kapasite](/app/docs/donanim)
- Kullanıcılar, MFA, token'lar, kotalar ve iki kişi kuralı için: [Yönetim ve güvenlik](/app/docs/yonetim)
- Terimler için [Sözlük](/app/docs/sozluk), takıldığınız yerler için [SSS ve sorun giderme](/app/docs/sss)
