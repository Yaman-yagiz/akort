# ADR-0014: Ofis içi tek makine, kurulum profilleri ve çıkarım

**Durum:** Kabul · **Tarih:** 2026-09-27 · **Ek:** 2026-10-01 (geliştirme amaçlı çıkarım)

## Bağlam

Platform müşteri kurumlarına kurulmayacak. Şirketin kendi ofisinde eğitim, kıyaslama,
geliştirme ve dışa aktarım için kullanılacak; ileride çıkarım (inference) için de
kullanılabilir. Donanım:

- **Ofis sunucusu:** NVIDIA DGX Spark (GB10, aarch64, 128 GB birleşik bellek). Ekip
  arayüze kendi bilgisayarından, ofis ağı üzerinden erişir.
- **Diğer güçlü makineler:** Linux + NVIDIA ekran kartlı x86_64 iş istasyonları (Arch).
- **Geliştirme:** geliştiricinin Mac'i (Apple Silicon) ya da Arch makinesi.

Önceki belgeler kurumsal çok kiracılı bir kurulumu varsayıyordu: Spark'ı yalnızca GPU
worker'ı yapıp kontrol düzlemini ayrı bir x86 sunucuya taşımak, kurum IdP'si, SIEM, ZTNA
gibi. Kurulum girişleri de dağınıktı. `run.sh`, `Makefile` ve yedekleme/geri yükleme
betikleri compose katmanlarını ayrı ayrı seçiyordu. Bu yüzden `make up` ve
`scripts/restore.sh` Spark bellek korumalarını ve veri dizini katmanını sessizce
düşürüyordu.

## Karar

1. **Tek makine, her şey bir arada.** Ofis sunucusunda (Spark) Postgres, Redis, MinIO,
   MLflow, API, web ve worker'lar aynı makinede koşar. Kontrol düzlemini ayırmak bir
   seçenek olarak kalır, hedef değildir.

2. **Dört kurulum profili**, tek kaynaktan: `scripts/compose.sh`.

   | Profil | Makine | Katmanlar | Sağlayıcı |
   |---|---|---|---|
   | `spark` | DGX Spark ofis sunucusu | temel + gpu + spark | `local-docker` |
   | `nvidia` | Linux + NVIDIA iş istasyonu | temel + gpu | `local-docker` |
   | `mac` | Apple Silicon geliştirme | temel + hostworker | `local-process` (ADR-0008) |
   | `demo` | GPU'suz | temel | `mock` (ADR-0005) |

   Profil ilk kurulumda seçilir ya da makineden çıkarılır ve `.env`'e
   (`AKORT_PROFILE`) yazılır. `run.sh`, bütün `make` hedefleri ve yedekleme/geri
   yükleme aynı sarmalayıcıyı çağırır. `AKORT_DATA_DIR` doluysa veri dizini katmanı
   her komutta eklenir.

3. **Ofis ağına açılan yüzey:** yalnızca web arayüzü (nginx) ve S3 API. Tarayıcı
   dosyaları imzalı adresle doğrudan MinIO'dan indirir ve yükler; imzasız istek
   reddedilir. API, MLflow (kimlik doğrulaması yok; artifact'ları root kimliğiyle
   sunar), MinIO konsolu, Prometheus ve Grafana her zaman `127.0.0.1`'e bağlanır.
   Bunlara SSH tüneliyle erişilir. Geliştirme makinesinde web de yerel kalır.

   **TLS** (ağa açık ilk kurulumda varsayılan): nginx arayüzü 443'te, S3 API'yi 9443'te
   sunar. 9443, MinIO'ya Host başlığını değiştirmeden iletir; imza Host'a bağlıdır.
   Böylece MinIO'nun düz portu da yerelde kalır ve ofis ağında yalnızca web konteyneri
   görünür. Sertifika kurum içi, ad kısıtlamalı bir CA'dan gelir (`make certs`).
   CA yalnızca bu kurulumun adlarını ve özel IP bloklarını imzalayabilir; kurumun
   kendi sertifikası da kullanılabilir. VPN ya da ofis ağı tek başına yeterli
   sayılmadı: parolalar ve 30 dakikalık oturum belirteçleri aynı ağdaki herkesin
   görebileceği açık metin olurdu.

4. **İlk kurulum güvenli varsayılanlarla gelir** (`scripts/init_env.sh`):
   - Bütün sırlar ve ilk yönetici parolası rastgele üretilir.
   - Bilinen parolalı demo hesaplar yalnızca `mac` ve `demo` profillerinde açılır.
   - Ağa açık kurulum `ENVIRONMENT=prod` olur ve uygulama varsayılan ya da zayıf bir
     sırla açılmayı reddeder (`app/core/config.py`).
   - Var olan bir `.env`'in sırlarına hiç dokunulmaz.

5. **Birleşik bellekte tek şerit.** Spark'ta konteyner başlatan her iş (eğitim,
   değerlendirme, dışa aktarım, RAG) GPU kuyruğunda sırayla koşar
   (`UNIFIED_MEMORY_SINGLE_LANE`).
   - Her işin tavanı tek başına makineye sığar: eğitim 0,75 × bellek, CPU konteyneri
     48 GB, vLLM 0,5 × bellek; her birine 12 GB pay eklenir. İki iş birlikte sığmaz.
   - Eğitim kapasitesini düşürmek yerine eş zamanlılık kaldırıldı. Bedeli: dışa
     aktarım, koşan eğitimin bitmesini bekler. Ofisteki tipik akış zaten sıralıdır
     (eğit → değerlendir → dışa aktar).

   **Not (2026-10-14):** Spark profili sonradan **bellek defterine** geçti. Tek şerit
   (`UNIFIED_MEMORY_SINGLE_LANE`) duruyor, ama GPU kuyruğu 6 yuvalıdır
   (`GPU_WORKER_MAX_JOBS=6`) ve her iş tahmini belleği iş bütçesine sığıyorsa başlar,
   sığmıyorsa bekler (`services/admission.py`). İşler artık yan yana koşabilir; her işin
   CUDA tavanı kendi ayırmasının 1,3 katıdır. Defter etkinken oturum paylarının toplam
   üst sınırı (aşağıda 3. madde) 0,5 yerine 0,8'dir. Yukarıdaki karar tarihsel kayıt
   olarak korunur; güncel davranış `docs/hardware/dgx-spark.tr.md` §4'tedir.

## Çıkarım (inference)

### Ek karar (2026-10-01): geliştirme amaçlı çıkarım platformda

Kurumlara servis bu ADR'nin kapsamı **dışında** kalır. Ofiste model denemek, ölçmek ve
raporlamak için platform **süreli çıkarım oturumu** açar. Bu bir üretim servisi değildir:

1. **Model kaynağı:** katalogdaki taban model (metin üreten ya da yalnızca çıkarım için
   işaretli, ör. `nvidia/Qwen3.6-35B-A3B-NVFP4`) veya kayıt defterindeki model
   versiyonu. Versiyon, kaynak checkpoint'iyle açılır: LoRA ise taban + adaptör
   (vLLM `--enable-lora`), tam ağırlıksa doğrudan.
2. **Motor:** NVIDIA'da (local-docker) vLLM `v0.28.0`. İmaj `akort/inference-vllm:1`,
   dışa aktarım doğrulamasıyla aynı Dockerfile'dan gelir; böylece "vLLM'de açılır" hükmü
   aynı motor sürümü için verilir. Mac'te (local-process) transformers sunucusu
   (`training/inference/hf_server.py`) çalışır. Bu sunucu OpenAI uyumlu alt küme verir ve
   istekleri sırayla işler. Demo sağlayıcıda oturum açılmaz. Motor ayarları beyaz
   listelidir: tipli alanlar bilinen bayraklara çevrilir, konteyner de listeyi ayrıca
   denetler. Kullanıcıdan komut ya da serbest bayrak alınmaz. DGX Spark devreye alma
   kılavuzunun Faz 8 komutu hazır ayar olarak gelir (`spark-qwen36-nvfp4`).
3. **Kaynak modeli ("çıkarım + bir iş"):** oturum, GPU kuyruğunda bir başlatma işiyle
   açılır. Motor hazır olunca izleme kirası (supervision lease) CPU worker'ındaki canlı
   tutma görevine devredilir. Bu görev kirayı yeniler. Süre dolunca (TTL) ya da durdurma
   istenince oturumu kapatır, ölen motoru başarısız sayar. Oturum açıkken:
   - Oturum bellek payını (`gpu_memory_utilization`) tutar. Sonraki GPU işlerinin CUDA
     tavanı `min(ayar, 1 − pay − pay_marjı)` olur. Marj birleşik bellekte 0,05, ayrık
     GPU'da 0,02'dir. Kalan pay `INFERENCE_MIN_JOB_FRACTION`'dan (0,15) azsa iş
     nedeniyle reddedilir.
   - Oturumların toplam payı birleşik bellekte `min(0,5, VLLM_GPU_MEMORY_UTILIZATION)`,
     ayrık GPU'da 0,9 ile sınırlıdır. Kuyruktaki oturumlar da bu toplama sayılır.
4. **Erişim:** motorun portu yayımlanmaz. Konteyner izole ağdadır, Mac'te 127.0.0.1'e
   bağlanır. Erişim Akort API'sinin vekilinden geçer
   (`/api/v1/inference/sessions/{id}/v1/chat/completions`, `/completions`, `/models`).
   Kimlik mevcut oturumdan ya da API anahtarından (`training:write`) gelir. `model`
   alanı oturumun modeline sabitlenir, `max_tokens` bağlam uzunluğunu aşamaz. Üretim
   isteği araştırmacı rolü ister.
5. **Ölçüm:** oturuma karşı değerlendirme seti koşulur (llm-sft; uç logit vermediği için
   loss ölçülmez). Bu yolla NVFP4 ile BF16 aynı sette karşılaştırılabilir. RAG uçtan uca
   ölçümde getirilen parçalarla oturum yanıt üretir; yanıt referansa karşı ROUGE-L ve
   tam eşleşmeyle puanlanır. Kapasite ölçümü (kılavuz Faz 5) eşzamanlılık
   1/4/8… için TTFT, gecikme, akış başına ve toplam token/sn değerlerini motorun `usage`
   alanından ölçer. Rapor zip'i model kimliğini, motor ayarlarını, `vllm serve` komutunu,
   ölçümleri ve değerlendirmeleri tek pakette verir.

### Kapsam dışı (kurumlara servis)

Sürekli açık uç, kota/ücretlendirme, Prometheus'a istek metrikleri, earlyoom'un servis
süreçlerine göre ayarı ve ayrı servis portu (8000) düzeni bu sürümde **yoktur**. Kurumlara
servis gerektiğinde bu ADR yeniden açılır. Ayrık GPU'lu çoklu kartta çıkarım ayrı bir karta
sabitlenebilir. Spark'ta sürekli servis için ayrı makine önerilir (273 GB/s bant genişliği).

## Sonuçlar

- Kurulum tek komutla yapılır: `./run.sh --spark` (ofis sunucusu), `--nvidia`, `--mac`
  ya da `--demo`. Sonraki komutlar profili `.env`'den okur.
- `make up-gpu`, `up-spark` ve `up-hostworker` adları korunur. Artık profili
  kaydedip `make up`'ı çağırırlar.
- Kurumsal çok kiracılı özellikler kapsam dışına çekildi: SIEM, ZTNA/ZPA, kurum
  IdP'si zorunluluğu ve KVKK akışı `docs/security.md`'de "gerekirse" olarak
  durur. OIDC istemcisi (ADR-0013) duruyor. Ofiste bir kimlik sağlayıcı varsa
  bağlanabilir.
