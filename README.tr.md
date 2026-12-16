# Akort

**Kendi yapay zekâ modellerinizi tek makinede, ekipçe eğitin, değerlendirin ve yayına hazırlayın.**

Akort, küçük ve orta ölçekli bir modelin bütün yaşamını tek yerden yöneten, kendi
sunucunuza kurduğunuz bir web platformudur: veri setleri, etiketleme, eğitim,
hiperparametre taramaları, değerlendirme, model kaydı, dışa aktarım, deneme çıkarım
oturumları ve RAG değerlendirmesi. Tek hızlandırıcılı tek bir makinede çalışır (NVIDIA
iş istasyonu, NVIDIA DGX Spark ya da Apple Silicon Mac) ve birkaç kişi aynı anda
tarayıcıdan kullanabilir.

*Akort*, bir çalgıyı doğru sese ayarlamaktır. Bir modele ince ayar yapmak da aynı zanaat.

[English README](README.md) · [Kurulum](docs/install.tr.md) · [Mimari](docs/architecture.md) · [Güvenlik](docs/security.md) · [Katkı](CONTRIBUTING.md)

---

## Neden Akort

- **Tek makine, birçok kişi.** Hesaplar, proje bazında roller, denetim kaydı, MFA ve API
  token'ları. Küçük bir ekip tek bir GPU sunucusunu parola paylaşmadan, birbirinin
  işine basmadan kullanır.
- **Yalnızca gerçek eğitim.** Her metrik gerçek bir eğitimden gelir. Hiçbir şey
  simüle edilmez, tahmin ölçülmüş gibi gösterilmez. GPU yoksa açıkça "demo" diye
  işaretlenmiş bir kip kayıtlı bir eğitimi oynatır.
- **Düşmeden önce söyler.** Bellek ön kontrolü formdaki her değişiklikte VRAM'i tahmin
  eder; sığmayacak işi kuyruğa almaz ve somut öneri verir ("4-bit'e geçin",
  "max_seq_length 512"). İş yine de belleği aşarsa batch yarıya indirilerek bir kez
  yeniden denenir.
- **Tahmin değil, ölçülmüş donanım.** Host ajanı gerçek CPU, RAM, disk ve GPU'yu okur.
  Kapasite hesaplayıcı "bu modeli bu makinede eğitebilir miyim?" sorusunu 23 donanım
  profilinin her biri için yanıtlar.
- **Varsayılan olarak tekrarlanabilir.** Her koşu veri seti versiyonunu, ayarlarını,
  kod sürümünü, ortam parmak izini ve konteyner imajını saklar; tekrar paketi koşuyu
  yeniden kurar.
- **Dürüst model kartları.** Hugging Face biçiminde model kartları: değerlendirilmemiş
  modele metrik tablosu konmaz, bilinmeyen lisans uydurulmaz.

## Neler yapar

| Alan | İçerik |
|---|---|
| **Veri setleri** | Yükleme, Hugging Face ve Kaggle'dan içe aktarma, doğrulama, versiyonlama, eğitim/doğrulama/test bölmeleri, datasheet, tokenizasyon önizlemesi |
| **Etiketleme** | Metin sınıflandırma ve ses dökümü düzeltme projeleri; LLM hakemini denetleyen insan puanları |
| **Eğitim** | 11 şablon: LLM SFT (LoRA/QLoRA), tercih ayarı (ORPO/DPO/KTO), devam eğitimi, metin sınıflandırma, varlık tanıma (NER), gömme, cross-encoder yeniden sıralama, görsel sınıflandırma, Whisper ASR, ses sınıflandırma, tablo (LightGBM/XGBoost). NVIDIA'da isteğe bağlı Unsloth arka ucu |
| **Taramalar** | Deneme bütçesi içinde grid ve seed'li rastgele arama |
| **Değerlendirme** | Altın setler, güven aralıklı görev metrikleri, insan puanlarıyla denetlenen LLM hakemi, koşu karşılaştırması |
| **Model kaydı** | Model versiyonları, aşamalar, onaylar, model kartları, soy ağacı |
| **Dışa aktarım** | Adapter, birleştirilmiş safetensors, GGUF, Ollama Modelfile, vLLM'e hazır, kendine yeten paket ve açık kontrollerden geçen Hugging Face Hub yayını |
| **Çıkarım** | vLLM, TensorRT-LLM ya da llama.cpp ile (Mac'te transformers) süreli deneme oturumları, OpenAI uyumlu uç, kapasite ölçümleri |
| **RAG** | Korpuslar, pgvector'da indeksler, sorgu kümeleri, recall/MRR/nDCG, taban ve ince ayarlı model karşılaştırması |
| **İşletim** | Geri yükleme tatbikatlı yedekler, Prometheus ve Grafana, ofis ağı için TLS, OIDC ile tek oturum açma |

Arayüz İngilizce ve Türkçe kullanılabilir.

## Hızlı başlangıç

Docker 26+ (macOS'ta Docker Desktop), Compose v2 ve yaklaşık 20 GB boş disk gerekir (CUDA eğitim imajları için
+40 GB).

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./run.sh --demo      # GPU'suz her makinede: arayüzü kayıtlı bir eğitimle deneyin
```

<http://localhost:8080> adresini açın. İlk çalıştırma bütün sırları ve ilk yönetici
parolasını rastgele üretir; parolayı bir kez ekrana yazar ve `.env`'de
`SEED_ADMIN_PASSWORD` olarak saklar. Yönetici hesabı `admin@example.com`'dur.

Gerçek eğitim için makinenizin profilini seçin:

```bash
./run.sh --nvidia    # Linux + NVIDIA GPU (eğitim imajları gerekir, aşağıya bakın)
./run.sh --spark     # NVIDIA DGX Spark; ofis ağına HTTPS ile açılır
./run.sh --mac       # Apple Silicon: servisler Docker'da, eğitim host'ta (MPS)
```

[Kurulum rehberi](docs/install.tr.md) her profili adım adım anlatır: sürücüler,
eğitim imajlarının derlenmesi, macOS'ta host worker'ları, TLS, yedekler ve güncelleme.

## Donanım

Akort'un sabit bir hedef kartı yoktur: çalıştığı makineyi ölçer ve her işi ona göre
boyutlandırır. Uçtan uca şu makinelerde çalıştırıldı:

| Makine | Profil | Eğitim nerede koşar |
|---|---|---|
| NVIDIA DGX Spark (GB10, 128 GB birleşik bellek) | `spark` | Konteynerlerde, bellek bütçesi içinde yan yana en fazla 6 iş |
| x86_64 Linux + NVIDIA RTX 4060 (8 GB) | `nvidia` | Konteynerlerde, sırayla tek iş |
| Apple Silicon Mac (M serisi) | `mac` | MPS ile host süreçlerinde. 4-bit QLoRA yok: bitsandbytes CUDA ister |
| GPU'suz herhangi bir makine | `demo` | Eğitim yok: kayıtlı bir koşu oynatılır |

8 GB'lık bir karta sığanlar: 0,5–3B modellerde rahatça QLoRA, kısa dizi uzunluğunda
7–8B; ayrıca sınıflandırıcılar, NER, yeniden sıralayıcılar, Whisper small/medium ve
ViT-Base. Ön kontrol, işi kuyruğa almadan önce yeşil, sarı ya da kırmızı gösterir.

## Mimari

```
 Tarayıcı ──► nginx ──► FastAPI (API) ──► PostgreSQL + pgvector
                           │                    Redis (iş kuyrukları)
                           │                    MinIO (S3: veri setleri, checkpoint'ler, export'lar)
                           ▼
                  arq worker'ları (GPU kuyruğu, CPU kuyruğu)
                           │
                           ▼
     Versiyonlanmış şablonlardan iş konteynerleri (eğitim, değerlendirme, export,
     RAG, çıkarım) — macOS'ta host süreçleri
```

API hiçbir zaman eğitim çalıştırmaz ve kendisine gelen hiçbir komutu yürütmez. İşler
yalnızca bu depoda versiyonlanmış şablonlardan, yetkileri düşürülmüş, kök dosya sistemi
salt okunur ve kısa ömürlü, kapsamı daraltılmış depolama kimliği taşıyan konteynerlerde
başlar. Ayrıntı: [docs/architecture.md](docs/architecture.md) ve
[mimari karar kayıtları](docs/ADR/).

## Ne zaman başka bir araç

Akort, tek bir makineyi paylaşan küçük bir ekip için yapıldı. Çok GPU'lu ya da çok
düğümlü dağıtık eğitim gerekiyorsa [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)
ya da [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) gibi kod öncelikli bir
kütüphane daha uygundur. Hızlı yerel ince ayar ve sohbet için tek kullanıcılık bir
masaüstü uygulaması istiyorsanız [Unsloth](https://github.com/unslothai/unsloth) iyi bir
seçimdir. Akort, Unsloth'u bir eğitim arka ucu olarak kullanabilir.

## Belgeler

- [Kurulum rehberi](docs/install.tr.md): profiller, GPU kurulumu, TLS, verinin başka bir diskte tutulması, güncelleme
- [Mimari](docs/architecture.md) ve [karar kayıtları](docs/ADR/)
- [Güvenlik modeli ve bilinen sınırlar](docs/security.md)
- [Yedekler ve geri yükleme tatbikatları](docs/backup.md)
- [İşletim kılavuzu](docs/operations.md)
- Uygulama içi kılavuz (üst çubukta **Kılavuz**; Türkçe ve İngilizce) her ekranı anlatır

## Katkı

Hata bildirimlerine, önerilere ve pull request'lere açığız. Geliştirme ortamı,
geçmesi gereken testler ve birkaç temel kural (örneğin: simüle eğitim yok, her şema
değişikliği bir Alembic migration'ıdır) için [CONTRIBUTING.md](CONTRIBUTING.md)'yi
okuyun. Güvenlik açıklarını herkese açık bir issue ile değil, [SECURITY.md](SECURITY.md)'deki
yolla bildirin.

## Lisans

Akort [Apache License 2.0](LICENSE) ile lisanslanmıştır. Telif © 2026 Yağız Yaman.
İsteğe bağlı bileşenler kendi konteynerlerinde kendi lisanslarıyla çalışır; bkz.
[NOTICE](NOTICE).
