<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-lockup-white.svg">
    <img src="docs/assets/logo-lockup.svg" alt="Akort" height="72">
  </picture>
</p>

<p align="center">
  <strong>Kendi yapay zekâ modellerinizi kendi donanımınızda, ekipçe eğitin, değerlendirin ve yayına hazırlayın.</strong>
</p>

<p align="center">
  <a href="https://github.com/Yaman-yagiz/akort/actions/workflows/ci.yml?query=branch%3Amain"><img alt="CI" src="https://github.com/Yaman-yagiz/akort/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/Yaman-yagiz/akort/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Yaman-yagiz/akort?label=release&color=f2892f"></a>
  <a href="LICENSE"><img alt="Lisans: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776ab">
  <img alt="Docker Compose" src="https://img.shields.io/badge/runs%20on-Docker%20Compose-2496ed">
  <img alt="Arayüz: İngilizce ve Türkçe" src="https://img.shields.io/badge/UI-English%20%C2%B7%20T%C3%BCrk%C3%A7e-555">
</p>

<p align="center">
  <a href="https://yaman-yagiz.github.io/akort/demo/">Canlı demo</a> ·
  <a href="https://yaman-yagiz.github.io/akort/tr/">Belgeler</a> ·
  <a href="#hızlı-başlangıç">Hızlı başlangıç</a> ·
  <a href="docs/install.tr.md">Kurulum rehberi</a> ·
  <a href="docs/architecture.md">Mimari</a> ·
  <a href="docs/security.md">Güvenlik</a> ·
  <a href="README.md">English</a>
</p>

<p align="center">
  <img src="docs/assets/screenshots/tr/run-detail.webp" alt="Akort'ta tamamlanmış bir eğitim: aşamalar, adım sayısı, loss, en yüksek GPU belleği ve eğitim/doğrulama loss eğrileri" width="900">
</p>

Akort, küçük ve orta ölçekli bir modeli ham veri setinden indirilebilir, sunulabilir ya
da yayımlanabilir bir modele kadar götüren, kendi sunucunuza kurduğunuz bir web
platformudur. Veri setleri ve etiketleme, eğitim, hiperparametre taramaları,
değerlendirme, model kaydı, dışa aktarım, deneme çıkarım oturumları ve RAG değerlendirmesi
tek yerde durur. Tek bir makinede çalışır (bir ya da birden fazla NVIDIA GPU'lu bir Linux
sunucu veya iş istasyonu, NVIDIA DGX Spark ya da Apple Silicon Mac) ve birkaç kişi aynı
anda tarayıcıdan kullanır.

**Kurmadan deneyin:** [tarayıcı demosu](https://yaman-yagiz.github.io/akort/demo/) kayıtlı veriler üzerinde gerçek
arayüzdür ve her bölümü gezdiren rehberli bir turla açılır. Orada hiçbir şey çalışmaz;
model eğitmek için Akort'u kurun ([Hızlı başlangıç](#hızlı-başlangıç)).

*Akort*, bir çalgıyı doğru sese ayarlamaktır. Bir modele ince ayar yapmak da aynı zanaat.

## Kimler için

Akort, kendi modellerini kendi denetimindeki donanımda eğitip kullanmak isteyenler içindir:
tek iş istasyonuyla çalışan bir araştırmacı, bir GPU sunucusunu paylaşan küçük bir ekip,
bir üniversite laboratuvarı, verisini bulut API'sine gönderemeyen bir şirket. Eğitim
döngüsü yazmanız gerekmez. Bir görev şablonu seçer, bir veri seti versiyonu belirler ve
formu doldurursunuz; platform, hiçbir şey çalışmadan önce formu makineye göre denetler.

Eğitimi birden fazla GPU'ya ya da makineye yaymanız gerekiyorsa ya da tek kişilik bir
masaüstü uygulaması arıyorsanız önce [Ne zaman başka bir araç](#ne-zaman-başka-bir-araç)
bölümünü okuyun.

## Neden Akort

- Bir ekip tek bir GPU makinesini parola paylaşmadan, birbirinin işine karışmadan
  kullanır. Hesaplar, proje bazında roller, denetim kaydı, MFA, OIDC ile tek oturum açma ve
  kapsamlı API token'ları vardır.
- Eğitim her zaman gerçektir. Her sayı gerçek bir eğitimden gelir; hiçbir şey simüle
  edilmez, tahmin edilip ölçülmüş gibi gösterilmez. GPU yoksa açıkça demo olarak
  işaretlenmiş bir kip kayıtlı bir eğitimi oynatır.
- Bir iş başarısız olmadan önce uyarır. Bellek ön-uçuş kontrolü her formu makineye göre
  denetler; sığmayacak işi kuyruğa almaz ve somut bir öneri verir ("4-bit'e geçin",
  "max_seq_length 512"). İş yine de belleği aşarsa batch yarıya indirilerek bir kez
  yeniden denenir.
- Donanımı tahmin etmez, ölçer. Host ajanı gerçek CPU, RAM, disk ve GPU'ları okur;
  kapasite hesaplayıcı "bu modeli burada eğitebilir miyim?" sorusunu 24 donanım profili
  için yanıtlar.
- Koşular varsayılan olarak tekrarlanabilir. Her koşu veri seti versiyonunu, ayarlarını,
  kod sürümünü, ortam parmak izini ve konteyner imajını saklar; tekrar paketi koşuyu
  yeniden kurar.
- Çıktılar bilinenden fazlasını iddia etmez. Değerlendirilmemiş bir modelin kartında
  metrik tablosu olmaz, kimsenin belirtmediği bir lisans uydurulmaz. GGUF dışa aktarımları
  önem matrisi (imatrix) ve her dosya için özgün ağırlıklara karşı ölçülmüş kalite bilgisi
  taşıyabilir.

## Ekran görüntüleri

| | |
|:---:|:---:|
| <img src="docs/assets/screenshots/tr/datasets.webp" alt="Yakın kopya uyarısı, içerik özeti, lisans ve eğitim/doğrulama/test bölmesiyle bir veri seti versiyonu" width="440"> | <img src="docs/assets/screenshots/tr/new-run.webp" alt="Görev şablonları ve özet ile ön-uçuş paneliyle yeni eğitim formu" width="440"> |
| **Veri setleri**: versiyonlar, sızıntı kontrolleri, bölmeler ve datasheet'ler | **Yeni eğitim**: görev şablonları, ön ayarlar ve bellek ön-uçuş kontrolü |
| <img src="docs/assets/screenshots/tr/registry.webp" alt="Birincil metriği, veri setinden dışa aktarıma soy ağacı ve terfi kontrol listesiyle bir model versiyonu" width="440"> | <img src="docs/assets/screenshots/tr/hardware.webp" alt="RTX 4090'da Qwen3 8B için eğitim ve çıkarım belleğini tahmin eden kapasite hesaplayıcı" width="440"> |
| **Registry**: soy ağacı, terfi kontrol listesi, model kartları | **Donanım**: bu model eğitimde ve çıkarımda sığar mı? |

## Hızlı başlangıç

Demo profili GPU istemez ve platformu tanımanın en hızlı yoludur. Docker Engine 26+
(macOS'ta Docker Desktop), Compose v2 ve yaklaşık 20 GB boş disk gerekir; NVIDIA'da gerçek
eğitim için CUDA iş imajlarına yaklaşık 45 GB daha ayırın.

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
git checkout "$(git describe --tags --abbrev=0)"   # son sürüm: hazır imajlar
./run.sh --demo      # GPU'suz her makinede: arayüzü kayıtlı bir eğitimle deneyin
```

<http://localhost:8080> adresini açın ve `admin@example.com` ile giriş yapın. İlk
çalıştırma bütün sırları ve ilk yönetici parolasını üretir; parolayı bir kez ekrana yazar
ve `.env`'de `SEED_ADMIN_PASSWORD` olarak saklar. Ardından üst çubuktaki **Kılavuz**'u
açın: ilk bölüm, küçük bir veri setinden eğitilmiş ve değerlendirilmiş bir modele kadar
adım adım ilerler.

Gerçek eğitim için makinenizin profilini başlatın:

```bash
./run.sh --nvidia    # Linux + NVIDIA GPU
./run.sh --spark     # NVIDIA DGX Spark; ofis ağına HTTPS ile açılır
./run.sh --mac       # Apple Silicon: servisler Docker'da, eğitim host'ta (MPS)
```

Her sürüm imajlarını x86_64 ve arm64 için GitHub Container Registry'de yayımlar.
`./run.sh`, çalıştığınız sürümün imajlarını derlemek yerine çeker; NVIDIA ve DGX Spark'ta
buna eğitim, dışa aktarım ve çıkarım imajları da dahildir ve ilk seferde yaklaşık
20–26 GB tutar. İmajları makinede derlediği durumlar: siz istediğinizde
(`./run.sh --build`, internetsiz kurulumlar için), iki sürüm arasındaki bir commit'te
olduğunuzda ya da çekme başarısız olduğunda.

`./run.sh`'i yeniden çalıştırmak kurulumu yerinde günceller: yeni imajları getirir,
veritabanı migration'larını uygular ve her servis sağlıklı olana kadar bekler.
[Kurulum rehberi](docs/install.tr.md) her profil için sürücüleri,
[hazır imajları](docs/install.tr.md#hazır-imajlar), TLS'i, yedekleri ve güncellemeyi
anlatır.

## Özellikler

- Veri setleri: yükleme ya da Hugging Face ve Kaggle'dan içe aktarma; doğrulama,
  versiyonlama, eğitim/doğrulama/test bölmeleri, datasheet'ler ve tokenizasyon önizlemesi.
- Etiketleme: metin sınıflandırma ve ses dökümü düzeltme için etiketleme projeleri; LLM
  hakemini denetleyen insan puanları.
- Eğitim: 11 şablon. LLM SFT (LoRA/QLoRA), tercih ayarı (ORPO/DPO/KTO), devam eğitimi,
  metin sınıflandırma, varlık tanıma (NER), gömme, cross-encoder yeniden sıralama, görsel
  sınıflandırma, Whisper ASR, ses sınıflandırma ve tablo (LightGBM/XGBoost). NVIDIA'da
  isteğe bağlı Unsloth arka ucu.
- Taramalar: deneme bütçesi içinde grid ve seed'li rastgele arama.
- Değerlendirme: altın setler, güven aralıklı görev metrikleri, insan puanlarıyla
  denetlenen LLM hakemi ve koşu karşılaştırması.
- Registry (model kaydı): model versiyonları, aşamalar, iki kişilik onay, model kartları ve
  soy ağacı.
- Dışa aktarım: LoRA adapter, birleştirilmiş safetensors, GGUF (önem matrisi ve kalite
  ölçümüyle), Ollama Modelfile, vLLM'e hazır ağırlıklar, kendine yeten bir paket ve açık
  kontrollerden geçen Hugging Face Hub yayını. Açık taban modeller eğitim olmadan da GGUF'a
  dönüştürülebilir.
- Çıkarım: vLLM, TensorRT-LLM ya da llama.cpp ile (Mac'te transformers) süreli deneme
  oturumları, OpenAI uyumlu uç ve kapasite ölçümleri.
- RAG: korpuslar, pgvector indeksleri, sorgu kümeleri, recall/MRR/nDCG ve taban modelle
  ince ayarlı modelin karşılaştırması.
- İşletim: geri yükleme tatbikatlı yedekler, Prometheus ve Grafana, ofis ağı için TLS ve
  durağan veride şifreleme.

Arayüz ve uygulama içi kılavuz İngilizce ve Türkçe kullanılabilir.

## Desteklenen donanım

Akort belirli bir kart için yapılmadı: çalıştığı makineyi (CPU, RAM, disk ve her NVIDIA
GPU) ölçer ve her işi ona göre boyutlandırır.

| Makine | Profil | Eğitim nerede koşar |
|---|---|---|
| Bir ya da birden fazla NVIDIA GPU'lu Linux (x86_64), Ampere ya da daha yeni (RTX 30xx, 40xx, 50xx ve veri merkezi kartları) | `nvidia` | Konteynerlerde. Her iş tek kart kullanır; birden fazla kartta iş, sığdığı en boş karta gider |
| NVIDIA DGX Spark (arm64, birleşik bellek) | `spark` | Tek bellek havuzunu paylaşan konteynerlerde, bellek bütçesi içinde yan yana birden fazla iş |
| Apple Silicon Mac (M serisi) | `mac` | MPS ile host süreçlerinde. 4-bit QLoRA yok: bitsandbytes CUDA ister |
| GPU'suz herhangi bir makine | `demo` | Eğitim yok: kayıtlı bir koşu oynatılır |

Hangi boyutta modelin eğitilebileceği GPU belleğine bağlıdır. İş kuyruğa alınmadan önce
bellek ön-uçuş kontrolü bu makine için yeşil, sarı ya da kırmızı gösterir; kapasite
hesaplayıcı aynı soruyu başka donanımlar için yanıtlar. Bir ölçü vermek gerekirse 8 GB'lık
referans karta (RTX 4060) 0,5–3B modellerde rahatça, 7–8B modellerde kısa dizi uzunluğuyla
QLoRA sığar; sınıflandırıcılar, NER, yeniden sıralayıcılar, Whisper small/medium ve
ViT-Base de sığar. Daha büyük kartlar ve birleşik bellek daha büyük modelleri ve daha uzun
dizileri taşır. Tek bir iş birden fazla karta bölünmez; çok GPU'lu ya da çok makineli
eğitim için [Ne zaman başka bir araç](#ne-zaman-başka-bir-araç) bölümüne bakın.

Yayın öncesinde test paketi ve canlı uçtan uca testler üç makinede çalıştırıldı: RTX 4060
(8 GB) takılı bir x86_64 Linux iş istasyonu, bir NVIDIA DGX Spark ve bir Apple Silicon
Mac. [Test ortamları](docs/test-environments.tr.md) bu makineleri anlatır; belgelerdeki
her ölçüm bunlardan birinde alındı ve metin hangisinde alındığını söyler. GPU
nesline göre sürücü ve CUDA taban imajı seçimi [kurulum rehberinde](docs/install.tr.md).

## Nasıl çalışır

```
 Tarayıcı ──► nginx ──► FastAPI (API) ──► PostgreSQL + pgvector
                           │                    Valkey (iş kuyrukları)
                           │                    MinIO (S3: veri setleri, checkpoint'ler, export'lar)
                           ▼
                  arq worker'ları (GPU kuyruğu, CPU kuyruğu)
                           │
                           ▼
     Versiyonlanmış şablonlardan iş konteynerleri (eğitim, değerlendirme, export,
     RAG, çıkarım), macOS'ta ise host süreçleri
```

- API hiçbir zaman eğitim çalıştırmaz ve kendisine gelen hiçbir komutu yürütmez. İşler
  yalnızca bu depoda versiyonlanmış şablonlardan başlar.
- İş konteynerleri yetkileri düşürülmüş, yeni yetki kazanamayan, kök dosya sistemi salt
  okunur ve yalnızca kendi işine kapsamlı, kısa ömürlü depolama kimliğiyle çalışır.
- Sırlar (Hugging Face token'ları, depolama anahtarları) veritabanında şifreli durur ve
  API hiçbir yanıtta geri döndürmez.
- Her şema değişikliği bir Alembic migration'ıdır; önemli her işlem denetim kaydına düşer.

Ayrıntı: [docs/architecture.tr.md](docs/architecture.tr.md), [docs/security.tr.md](docs/security.tr.md)
ve [mimari karar kayıtları](docs/ADR/README.tr.md).

## Ne zaman başka bir araç

Akort, tek bir makineyi paylaşan bir ekip için yapıldı. Çok GPU'lu ya da çok düğümlü
dağıtık eğitim gerekiyorsa [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) ya da
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) gibi kod öncelikli bir kütüphane daha
uygundur. Hızlı yerel ince ayar ve sohbet için tek kullanıcılık bir masaüstü uygulaması
istiyorsanız [Unsloth](https://github.com/unslothai/unsloth) iyi bir seçimdir; Akort,
Unsloth'u bir eğitim arka ucu olarak kullanabilir.

## Belgeler

- [Belge sitesi](https://yaman-yagiz.github.io/akort/tr/): aşağıdaki belgeler ve kılavuz
  tek yerde, aranabilir biçimde, Türkçe ve İngilizce
- [Kurulum rehberi](docs/install.tr.md): profiller, GPU kurulumu, TLS, verinin başka bir diskte tutulması, güncelleme
- [Mimari](docs/architecture.tr.md) ve [karar kayıtları](docs/ADR/README.tr.md)
- [Güvenlik modeli ve bilinen sınırlar](docs/security.tr.md)
- [Yedekler ve geri yükleme tatbikatları](docs/backup.tr.md)
- [İşletim kılavuzu](docs/operations.tr.md)
- Uygulama içi kılavuz (üst çubukta **Kılavuz**; Türkçe ve İngilizce) her ekranı anlatır

## Yardım almak

- Uygulama içi kılavuzla başlayın. Son bölüm olan SSS ve sorun giderme, sık görülen hata
  mesajlarını ve karşılarında ne yapacağınızı anlatır.
- Sorularınızı ve hata bildirimlerinizi
  [issue takipçisine](https://github.com/Yaman-yagiz/akort/issues) yazın. Hata bildirimi
  formu sürümü, kurulum profilini, makineyi ve günlükleri sorar (form İngilizcedir).
- Güvenlik açıklarını herkese açık bir issue ile değil, [SECURITY.md](SECURITY.md)'deki
  yolla, gizli olarak bildirin.

Issue'larda, pull request'lerde ve projenin diğer bütün alanlarında
[davranış kuralları](CODE_OF_CONDUCT.md) geçerlidir.

## Proje durumu

Akort 1.0 ilk herkese açık sürümdür; her sürümde neyin geldiğini
[değişiklik günlüğü](CHANGELOG.md) (İngilizce) listeler. Akort açık kaynak yapılmadan önce
gerçek iş yükleriyle geliştirildi ve kullanıldı. Bazı arayüzler küçük sürümler arasında
hâlâ değişebilir.

## Katkı

Hata bildirimlerine, önerilere, belge düzeltmelerine ve pull request'lere açığız.
Geliştirme ortamı, geçmesi gereken kontroller ve birkaç temel kural (örneğin: simüle eğitim
yok, her şema değişikliği bir Alembic migration'ıdır) için
[CONTRIBUTING.md](CONTRIBUTING.md)'yi okuyun. Belgeler [yazım ilkelerine](docs/writing-style.tr.md)
göre yazılır.

## Teşekkür

Akort başka açık kaynak çalışmaların üzerine kuruludur; bunlardan bazıları: FastAPI,
SQLAlchemy ve Alembic, PostgreSQL ve pgvector, Valkey, MinIO, React ve Vite, PyTorch,
Hugging Face Transformers, PEFT, TRL ve Datasets, Unsloth, llama.cpp, vLLM ve TensorRT-LLM.
Her bileşen kendi lisansını korur; bkz. [NOTICE](NOTICE).

## Lisans

Akort [Apache License 2.0](LICENSE) ile lisanslanmıştır. Telif © 2026 Yağız Yaman.
