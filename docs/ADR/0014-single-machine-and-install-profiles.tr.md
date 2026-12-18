# ADR-0014: Kurulum başına tek makine, kurulum profilleri ve geliştirme amaçlı çıkarım

[English](0014-single-machine-and-install-profiles.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09-27 · **Ekler:** 2026-10-01 (geliştirme amaçlı çıkarım), 2026-10-14 (birleşik bellekte bellek defteri)

## Bağlam

Akort'u, onu kullanan kişiler kendi denetimlerindeki donanıma kurar. Eğitim, kıyaslama,
geliştirme ve dışa aktarım için kullanılır; ileride modelleri denemek (çıkarım) için de.
Üç tür makine göz önünde tutularak tasarlandı ve aynı makinelerde test edildi
([test ortamları](../test-environments.tr.md)):

- bir ekibin kendi bilgisayarlarından yerel ağ üzerinden eriştiği ortak bir sunucu;
  testlerde bir NVIDIA DGX Spark (GB10, aarch64, 128 GB birleşik bellek);
- Linux ve NVIDIA kartlı x86_64 iş istasyonları;
- geliştirme için bir Apple Silicon Mac.

Önceki bir tasarım çok kiracılı (multi-tenant) bir kurumsal kurulum varsayıyordu: GPU
makinesi yalnızca worker, kontrol düzlemi ayrı bir x86 sunucuda, bir kurumsal kimlik
sağlayıcı, SIEM, ZTNA ve benzerleri. Kurulum giriş noktaları da dağınıktı. `run.sh`,
`Makefile` ve yedekleme ve geri yükleme betikleri compose dosyalarını her biri kendi
başına seçiyordu; bu yüzden `make up` ve `scripts/restore.sh`, DGX Spark bellek
korumalarını ve veri dizini katmanını sessizce düşürüyordu.

## Karar

1. Her şey tek makinede çalışır. Ortak sunucuda Postgres, Redis, MinIO, MLflow, API, web
   uygulaması ve worker'lar aynı makinede koşar. Kontrol düzlemini ayırmak bir hedef
   değil, bir seçenek olarak kalır. (MLflow sonradan isteğe bağlı oldu,
   [ADR-0019](0019-optional-mlflow.tr.md).)

2. Dört kurulum profili vardır ve tek bir yerde tanımlanır: `scripts/compose.sh`.

   | Profil | Makine | Compose katmanları | Sağlayıcı |
   |---|---|---|---|
   | `spark` | DGX Spark sunucusu | base + gpu + spark | `local-docker` |
   | `nvidia` | Linux + NVIDIA iş istasyonu | base + gpu | `local-docker` |
   | `mac` | Apple Silicon geliştirme | base + hostworker | `local-process` ([ADR-0008](0008-local-process-provider.tr.md)) |
   | `demo` | GPU yok | base | `mock` ([ADR-0005](0005-compute-provider-interface.tr.md)) |

   Profil ilk kurulumda seçilir ya da makineden çıkarılır ve `.env`'e yazılır
   (`AKORT_PROFILE`). `run.sh`, bütün `make` hedefleri ve yedekleme ile geri yükleme aynı
   sarmalayıcıyı çağırır. `AKORT_DATA_DIR` ayarlıysa veri dizini katmanı her komuta
   eklenir.

3. Yerel ağa yalnızca iki şey açılır: web arayüzü (nginx) ve S3 API'si. Tarayıcı dosyaları
   imzalı URL'lerle doğrudan MinIO'dan indirir ve yükler; imzasız istek reddedilir. API,
   MLflow (kimlik doğrulaması yoktur ve artifact'ları root kimliğiyle sunar), MinIO
   konsolu, Prometheus ve Grafana her zaman `127.0.0.1`'e bağlıdır ve SSH tüneliyle
   erişilir. Geliştirme makinesinde web uygulaması da yerel kalır.

   Ağa açılan ilk kurulumda TLS varsayılandır. nginx arayüzü 443'te, S3 API'sini 9443'te
   sunar. 9443, Host başlığını değiştirmeden MinIO'ya iletir, çünkü imza Host'a bağlıdır.
   Böylece MinIO'nun düz portu da yerel kalır ve ağda yalnızca web konteyneri görünür.
   Sertifika, iç ve ad kısıtlı bir CA'dan gelir (`make certs`); bu CA yalnızca bu kurulumun
   adlarını ve özel IP bloklarını imzalayabilir. Kurumun kendi sertifikası da
   kullanılabilir. Tek başına bir VPN ya da güvenilen bir ofis ağı yeterli görülmedi:
   parolalar ve 30 dakikalık oturum belirteçleri, aynı ağdaki herkesin okuyabileceği düz
   metin olarak dolaşırdı.

4. İlk kurulum güvenli varsayılanlarla gelir (`scripts/init_env.sh`):
   - Bütün sırlar ve ilk yönetici parolası rastgele üretilir.
   - Parolası bilinen demo hesapları yalnızca `mac` ve `demo` profillerinde oluşturulur.
   - Ağa açılan bir kurulum `ENVIRONMENT=prod` alır ve uygulama varsayılan ya da zayıf bir
     sırla başlamayı reddeder (`app/core/config.py`).
   - Mevcut bir `.env`'deki sırlara asla dokunulmaz.

5. Birleşik bellekte tek şerit vardır. DGX Spark'ta konteyner başlatan her iş (eğitim,
   değerlendirme, dışa aktarım, RAG) GPU kuyruğunda sırayla koşar
   (`UNIFIED_MEMORY_SINGLE_LANE`).
   - Her işin bellek tavanı makineye tek başına sığar: eğitim belleğin 0,75'i, bir CPU
     konteyneri 48 GB, vLLM belleğin 0,5'i ve her birine 12 GB pay eklenir. İki iş aynı
     anda sığmaz.
   - Eğitim kapasitesini düşürmek yerine eşzamanlılık kaldırıldı. Bedeli, bir dışa
     aktarımın koşan eğitimin bitmesini beklemesidir. Olağan akış zaten sıralıdır: eğit,
     değerlendir, dışa aktar.

   2026-10-14 eki: `spark` profili bellek defterine geçti. Tek şerit
   (`UNIFIED_MEMORY_SINGLE_LANE`) duruyor, ama GPU kuyruğunda 6 yuva var
   (`GPU_WORKER_MAX_JOBS=6`). Bir iş, tahmini belleği iş bütçesine sığarsa başlar, sığmazsa
   bekler (`services/admission.py`); böylece işler artık yan yana koşabilir. Her işin CUDA
   tavanı kendi ayırdığı belleğin 1,3 katıdır. Defter etkinken çıkarım oturumlarının
   toplam payının üst sınırı (Çıkarım, madde 3) 0,5 yerine 0,8'dir. Yukarıdaki metin özgün
   karar olarak korunuyor; güncel davranış [DGX Spark rehberinin](../hardware/dgx-spark.tr.md)
   birleşik bellek bölümünde anlatılır.

## Çıkarım

### Ek (2026-10-01): geliştirme amaçlı çıkarım

Bir kuruma model sunmak bu kararın dışında kalır. Modelleri denemek, ölçmek ve raporlamak
için Akort süreli çıkarım oturumları açar. Bunlar bir üretim servisi değildir.

1. Model kaynağı: katalogdan bir taban model (metin üreten ya da yalnızca çıkarım için
   işaretlenmiş, örneğin `nvidia/Qwen3.6-35B-A3B-NVFP4`) ya da registry'den bir model
   versiyonu. Versiyon kaynak checkpoint'inden açılır: LoRA için taban model artı adaptör
   (vLLM `--enable-lora`), tam ince ayar için doğrudan ağırlıklar.
2. Motor: NVIDIA'da (`local-docker`) vLLM `v0.28.0`. `akort/inference-vllm:1` imajı dışa
   aktarım doğrulamasıyla aynı Dockerfile'dan oluşturulur; böylece "vLLM'de açılıyor"
   kararı aynı motor sürümüyle verilir. Mac'te (`local-process`) bunun yerine bir
   transformers sunucusu (`training/inference/hf_server.py`) çalışır; OpenAI uyumlu bir
   alt küme sunar ve istekleri tek tek işler. Demo sağlayıcısında oturum açılmaz. Motor
   ayarları izin listesindedir: tipli alanlar bilinen bayraklara çevrilir ve konteyner
   listeyi kendi başına bir kez daha denetler. Kullanıcıdan komut ya da serbest biçimli
   bayrak alınmaz. Bir DGX Spark kurulum kılavuzundaki `nvidia/Qwen3.6-35B-A3B-NVFP4`
   için vLLM ayarları hazır ayar olarak gelir (`spark-qwen36-nvfp4`).
3. Kaynaklar ("çıkarım artı bir iş"): oturum, GPU kuyruğundaki bir başlatma işiyle açılır.
   Motor hazır olunca gözetim kirası (lease) CPU worker'ındaki bir canlı tutma görevine
   devredilir. Bu görev kirayı yeniler, süre dolduğunda (TTL) ya da durdurma istendiğinde
   oturumu kapatır ve ölen bir motoru başarısız olarak işaretler. Bir oturum açıkken:
   - Oturum kendi bellek payını (`gpu_memory_utilization`) tutar. Sonraki GPU işlerinin
     CUDA tavanı `min(ayar, 1 − pay − pay_marjı)` olur. Marj birleşik bellekte 0,05, ayrık
     GPU'da 0,02'dir. Kalan pay `INFERENCE_MIN_JOB_FRACTION` (0,15) altındaysa iş bir
     gerekçeyle reddedilir.
   - Oturumların toplam payı birleşik bellekte `min(0.5, VLLM_GPU_MEMORY_UTILIZATION)`,
     ayrık GPU'da 0,9 ile sınırlıdır. Kuyruktaki oturumlar da bu toplama sayılır.
4. Erişim: motorun portu yayınlanmaz. Konteyner yalıtılmış bir ağdadır; Mac'te sunucu
   127.0.0.1'e bağlanır. Erişim Akort API vekili üzerinden olur
   (`/api/v1/inference/sessions/{id}/v1/chat/completions`, `/completions`, `/models`).
   Kimlik mevcut oturumdan ya da bir API anahtarından (`training:write`) gelir. `model`
   alanı oturumun modeline sabitlenir ve `max_tokens` bağlam uzunluğunu aşamaz. Üretim
   isteği araştırmacı rolü gerektirir.
5. Ölçüm: oturuma karşı bir değerlendirme seti koşturulabilir (llm-sft; uç logit
   döndürmediği için loss ölçülmez). Böylece NVFP4 ile BF16 aynı set üzerinde
   karşılaştırılabilir. Uçtan uca RAG ölçümünde oturum, getirilen parçalardan bir yanıt
   üretir ve yanıt referansa göre ROUGE-L ve tam eşleşmeyle puanlanır. Kapasite ölçümü,
   motorun `usage` alanından 1, 4, 8 ve daha yüksek eşzamanlılıkta TTFT'yi, gecikmeyi,
   akış başına ve toplam token/s değerlerini ölçer. Rapor zip'i model kimliğini, motor
   ayarlarını, `vllm serve` komutunu, ölçümleri ve değerlendirmeleri tek pakette verir.

### Kapsam dışı: bir kuruma model sunmak

Sürekli açık bir uç, kota ve faturalama, Prometheus'ta istek metrikleri, servis süreçleri
için earlyoom ayarı ve ayrı bir servis portu (8000) bu sürümde yok. Model sunmak
gerektiğinde bu ADR yeniden açılır. Birden fazla ayrık GPU varsa çıkarım ayrı bir karta
sabitlenebilir. Sürekli açık bir servis için DGX Spark yerine ayrı bir makine önerilir;
Spark'ın bellek bant genişliği 273 GB/s'dir.

## Sonuçlar

- Kurulum tek komuttur: `./run.sh --spark` (ortak sunucu), `--nvidia`, `--mac` ya da
  `--demo`. Sonraki komutlar profili `.env`'den okur.
- `up-gpu`, `up-spark` ve `up-hostworker` make hedefleri korunur. Artık profili kaydedip
  `make up`'ı çağırırlar.
- Çok kiracılı kurumsal özellikler kapsam dışına alındı: SIEM, ZTNA/ZPA, zorunlu bir
  kurumsal kimlik sağlayıcı ve KVKK uyum akışı. [Güvenlik modeli](../security.tr.md) bilinçli
  olarak dışarıda bırakılanları listeler. OIDC istemcisi ([ADR-0013](0013-oidc-sso.tr.md))
  kalır: bir kimlik sağlayıcınız varsa bağlayabilirsiniz.
