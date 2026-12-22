# Eğitim nasıl çalışır

Bu bölüm, yeni eğitim formunda **Kuyruğa al** düğmesine bastığınız andan model versiyonunun oluştuğu ana kadar arka planda olan her şeyi anlatır. Önce kullanıcı gözüyle (ekranda ne görürsünüz, neden bekler, neden reddedilir), sonra mühendis gözüyle (hangi süreç, hangi konteyner, hangi dosya, hangi olay) ilerler. Parametrelerin kendisi [Eğitim parametreleri](/app/docs/egitim-parametreleri), bellek hesabı [Donanım, bellek ve kapasite](/app/docs/donanim) bölümündedir.

## Büyük resim

Eğitim asla web sunucusunun (API) içinde koşmaz. API yalnızca isteği denetler, bir iş kaydı açar ve işi kuyruğa yazar. Asıl eğitimi bir **worker** süreci, ayrı bir konteynerde (ya da Mac'te ayrı bir süreçte) başlatır ve izler.

1. **Ön-uçuş:** Form her değiştiğinde (kısa bir gecikmeyle) sunucu yapılandırmayı denetler; hata varsa düğme iş açmaz.
2. **İş kaydı:** **Kuyruğa al** ile ön-uçuş sunucuda bir kez daha koşar, geçerse veritabanında `queued` durumunda bir iş (`TrainingJob`) açılır.
3. **Kuyruk:** İş, Redis üzerindeki `gpu` kuyruğuna yazılır. GPU worker'ı aynı anda `GPU_WORKER_MAX_JOBS` kadar iş alır: varsayılan 1, DGX Spark'ta 6. Değer 1'den büyükse iş, başlamadan önce bellek defterinden tahmini kadar bellek ayırır; bütçe doluysa **Bellek bekliyor** aşamasında yer açılmasını bekler (bkz. [Bellek defteri](/app/docs/donanim#bellek-defteri-ayni-anda-birden-fazla-gpu-isi)).
4. **Hazırlık:** Worker işi alır (`preparing`), bir koşu (`TrainingRun`) ve MLflow run'ı açar, iş dizinini kurar, veri setini kopyalar, `config.json` dosyasını yazar ve işe özel geçici bir S3 kimliği alır.
5. **Başlatma:** Konteyner (ya da süreç) başlar (`running`). İçindeki betik modeli yükler, veriyi tokenize eder ve eğitir.
6. **Canlı akış:** Betik ilerleme, metrik, checkpoint ve log olaylarını API'ye gönderir; API bunları kaydeder ve tarayıcınıza anlık iter.
7. **Hüküm ve son işlem:** Süreç bir çıkış koduyla biter. Önce durum yazılır (`completed`, `failed`, `cancelled`), sonra repro paketi, saklama politikası, model versiyonu ve log arşivi gibi son adımlar yapılır.

```text
Tarayıcı ──► API: ön-uçuş ──► iş kaydı (queued) ──► Redis "gpu" kuyruğu
                                                         │
               GPU worker (GPU_WORKER_MAX_JOBS) ◄───────┘
                           │ hazırlık: run, MLflow, iş dizini, config.json, S3 kimliği
                           │ (çok yuvada) bellek defteri: tahmini kadar ayır, sığmazsa bekle
                           ▼
                 Eğitim konteyneri / süreci ── olaylar ──► API ──► veritabanı + SSE ──► Tarayıcı
                           │                                └──► MLflow (metrik, parametre)
                           └── checkpoint dosyaları ──► MinIO (artifacts kovası)
```

## Kuyruğa almadan önce: ön-uçuş

Ön-uçuş (preflight), bir işin kuyruğa girmeden **neden çalışmayacağını** söyleyen sunucu tarafı denetimdir. Amaç basit: hatayı, iş kuyrukta yarım saat bekleyip model yüklenirken düştüğünde değil, tıkladığınız anda öğrenmek. [Yeni eğitim](/app/runs/new) sayfasındaki **Özet ve ön-uçuş** panelinde sonucunu görürsünüz; her şey yolundaysa *"Kontroller başarılı. Eğitim kuyruğa alınabilir."* yazar.

### Ön-uçuş neyi denetler

Her bulgunun bir önemi vardır: **hata** işi engeller, **uyarı** bilgilendirir ama engellemez, **bilgi** yalnızca durumu söyler.

| Denetim | Kod | Önem | Ne zaman çıkar |
|---|---|---|---|
| Şablon eğitim şablonu mu | `template_not_trainable` | hata | `evaluation-only` eğitim olarak gönderildiyse |
| Proje kotası | `quota_exceeded` | hata | Aylık GPU-saat ya da depolama kotası dolduysa |
| Veri seti hazır mı | `dataset_not_ready` | hata | Versiyon doğrulamayı bitirmediyse |
| Format uyumu | `format_mismatch`, `dataset_format_config_mismatch` | hata | Şablon bu formatı kabul etmiyorsa ya da config'teki format veri setininkiyle çelişiyorsa |
| Modalite | `modality_mismatch`, `model_modality_mismatch` | hata | Metin şablonuna ses verisi, ya da görsel modeli gibi |
| Model ve şablon | `model_template_mismatch` / `model_task_unverified` | hata / uyarı | Metin üreten şablona encoder modeli seçildiyse / katalogda bu görev işaretli değilse |
| Erken durdurma | `early_stopping_without_validation` | hata | `early_stopping_patience` açık ama validation bölümü boşsa |
| Quantization desteği | `quantization_unsupported` | hata | Seçilen quantization bu taban model için kataloglanmamışsa |
| bitsandbytes | `bitsandbytes_unavailable` | hata | Düğüm CUDA/ROCm değilken 4-bit, 8-bit ya da `paged_*`/`*_8bit` optimizer seçildiyse |
| Kapalı (gated) model | `hf_token_missing`, `gated_repo_access_denied` | hata | Token yoksa ya da tanımlı token bu depoya erişemiyorsa |
| Bellek tahmini | `vram_exceeded` / `vram_tight` | hata / uyarı | Tahmin kapasiteyi aşıyorsa / kapasitenin %85'ine ulaşıyorsa |
| `max_vram_mb` sınırı | `soft_vram_limit_exceeded` | uyarı | Tahmin sizin koyduğunuz yumuşak sınırın üstündeyse |
| Doğrulama kaydı | `model_not_verified`, `model_verified_on_other_gpu` | uyarı | Model hiç ölçülmediyse ya da başka bir kartta ölçüldüyse |
| Train/eval sızıntısı | `split_leakage` | uyarı | Bölümler arasında yakın kopya varsa |
| Ağ çıkışı | `egress_model_not_cached` ve benzerleri | hata / uyarı | `ALLOW_TRAINING_EGRESS=false` iken model önbellekte yoksa |
| Disk eşiği | `disk_threshold_exceeded` | hata | Disk kullanımı eşiği (varsayılan %85) aştıysa |
| Kuyruk | `queue_not_empty` | bilgi | Önünüzde bekleyen ya da koşan iş varsa |
| Bellek bütçesi (çok yuvada) | `memory_budget_too_small` / `memory_wait` | hata / bilgi | Tahmin makinenin iş bütçesini aşıyorsa / şu an bütçede yer yoksa (iş bekler, yer açılınca başlar) |

Engelleyen bir bulgu varsa **Kuyruğa al** iş açmaz; API `preflight_failed` koduyla yanıt verir ve hataları listeler. Disk eşiği ayrıca `disk_threshold_exceeded` koduyla (HTTP 507) reddedilir ve eşik aşıldığı anda bir kez webhook olayı olarak bildirilir.

> **İpucu:** Pek çok bulgunun yanında **Uygula** düğmesi vardır. Sunucu, sorunu giderecek alan değişikliğini (örneğin `quantization='none'` ve `optim='adamw_torch'`) yapısal olarak gönderir; arayüz onu tek tıkla forma yazar. Açık seçiminiz sessizce değiştirilmez, düzeltmeyi siz uygularsınız.

> **Teknik ayrıntı:** Ön-uçuş `services/training_jobs.py` içindeki `preflight` fonksiyonudur. Form onu `POST /api/v1/training/preflight` ucundan çağırır; **Kuyruğa al** da `create_job` içinde aynı fonksiyonu yeniden çağırır; ikisi ayrışamaz. Kota ve erken durdurma bundan önce ayrıca denetlenir (`quota_exceeded` HTTP 409, `early_stopping_without_validation` HTTP 422). Tokenizasyon önizlemesi zorunlu şablonlarda (örneğin `llm-sft-lora`) onay parmak izi de sunucuda doğrulanır: parmak izi bu veri seti, taban model ve render ayarları için sunucunun ürettiği önizlemeden gelmelidir, rastgele bir dize kabul edilmez.

### Makineye göre varsayılanlar

LLM şablonlarında quantization varsayılanı `auto`'dur: ön kontrol bf16 LoRA sığıyorsa onu, sığmıyorsa QLoRA'yı (`4bit-nf4`) seçer ve işin kaydına seçilen değeri yazar; optimizer varsayılanı `paged_adamw_8bit`'tir. İşi alacak düğüm bitsandbytes desteklemiyorsa (Apple Silicon, yalnızca CPU), sunucu **göndermediğiniz** alanları `quantization='none'` ve `optim='adamw_torch'` ile doldurur (bf16 LoRA). Formda açıkça seçtiğiniz bir değer değiştirilmez; o durumda ön-uçuş `bitsandbytes_unavailable` hatası verir ve düzeltmeyi önerir.

### "Arkada gerçekte ne çalışıyor" önizlemesi

Formun altındaki **Arkada gerçekte ne çalışıyor** paneli, eğitim konteynerinin alacağı `config.json` dosyasının kendisini gösterir. Bu bir örnek değildir: önizleme ile gerçek koşu aynı sunucu fonksiyonunu (`build_container_payload`) çağırır. Yanında imaj, giriş noktası (`python -u /app/train.py`), kuyruk (her eğitim için `gpu`), çalışan kullanıcı (`trainer`, uid 1000), bağlamalar, çıkış kodları ve ortam değişkenleri listelenir. Sır değerleri (token, S3 anahtarları) gösterilmez; yalnızca değişkenin adı ve nereden geldiği yazar. `run_id` ve `mlflow_run_id` kuyruğa alınırken üretildiği için önizlemede yer tutucudur.

### Süre tahmini

Özet panelindeki **Tahmini süre** bir formülden değil, **ölçümden** gelir: aynı şablon, aynı taban model ve aynı GPU modelinde tamamlanmış (DEMO olmayan) en son 20 koşunun ölçülen adım/sn değerlerinin medyanı.

```text
tahmini süre ≈ toplam adım / medyan(adım/sn) + medyan(hazırlık ve değerlendirme payı)
toplam adım  = ceil(train satırı / etkin batch) × num_epochs   (max_steps verildiyse onunla sınırlı)
etkin batch  = per_device_batch_size × gradient_accumulation_steps
```

- Geçmiş koşular aynı `max_seq_length`, batch, birikim, quantization ve gradient checkpointing ile yapıldıysa ölçüm doğrudan kullanılır. Değilse adım hızı etkin batch oranıyla ölçeklenir ve ekranda bunun ölçeklendiği yazar.
- Aralık (**Aralık … – …**) en hızlı ve en yavaş koşudan gelir; `n=` kaç koşudan ölçüldüğünü söyler.
- Geçmiş yoksa sayı uydurulmaz: *"Bu şablon + model + donanımda tamamlanmış koşu yok; ilk koşu ölçecek."*

## İşin yaşam döngüsü

### Durumlar

| Durum (`kod`) | Ekranda | Anlamı |
|---|---|---|
| `queued` | Kuyrukta | Kayıt açıldı, worker bekleniyor |
| `preparing` | Hazırlanıyor | Worker işi aldı; veri kopyalanıyor, kimlik alınıyor, konteyner başlatılıyor |
| `running` | Çalışıyor | Konteyner ya da süreç koşuyor |
| `completed` | Tamamlandı | Betik 0 koduyla çıktı |
| `failed` | Başarısız | Betik hata koduyla çıktı ya da iş hazırlanamadı/başlatılamadı |
| `cancelled` | İptal edildi | Kullanıcı iptal etti (kuyrukta ya da koşarken) |
| `orphaned` | Bağlantı koptu | Worker'ın kalp atışı kesildi ya da worker durduruldu; son checkpoint'ten devam önerilir |

`completed`, `failed` ve `cancelled` terminal durumlardır. `orphaned` bir tahmindir: kalp atışı 90 saniye (`HEARTBEAT_STALE_SECONDS`) gelmezse süpürücü işi bu duruma alır. Koşucu hâlâ yaşıyorsa (örneğin Mac uykudan uyandı) bir sonraki kalp atışında işi geri alır ve bunu zaman çizelgesine bir düzeltme olayı (`reclaimed_from_orphaned`) olarak yazar.

```text
queued ──► preparing ──► running ──► completed
   │           │            ├──► failed
   │           │            └──► cancelled
   ├──► cancelled (kuyruktayken iptal)
   └──► failed    (hazırlık / başlatma hatası preparing'den de gelir)
* ──► orphaned (bayat kalp atışı)      orphaned ──► preparing / running (koşucu yaşıyorsa)
```

> **Teknik ayrıntı:** Geçişler `services/job_state.py` içinde açıkça listelenir; listede olmayan bir geçiş `InvalidStateTransition` hatası fırlatır. OOM sonrası yeniden deneme ve checkpoint'ten devam aynı işi geri çevirmez, **yeni bir iş** açar; eski iş kendi hükmüyle kalır.

### Aşamalar

İş koşarken üst şeritte bir de **aşama** görürsünüz. Aşamayı konteynerdeki betik bildirir:

| Aşama | Ekranda |
|---|---|
| `waiting_for_memory` | Bellek bekliyor (bunu betik değil platform yazar: çok yuvada iş, bellek defterinde yer bekliyor) |
| `loading_model` | Model yükleniyor |
| `tokenizing` | Tokenize ediliyor |
| `preprocessing` | Ön işleme |
| `training` | Eğitiliyor |
| `evaluating` | Değerlendiriliyor |
| `saving` | Kaydediliyor |
| `done` | Tamamlandı |

### Çıkış kodları ve hata kodları

Konteynerle platform arasındaki sözleşme dört çıkış kodudur: `0` başarı, `1` genel hata, `2` OOM, `3` iptal (SIGTERM sonrası temiz çıkış). Docker konteyneri `OOMKilled` bayrağıyla ölmüşse kod ne olursa olsun `2` sayılır. İptal istenmiş konteyner sinyalle ölürse (Docker'da 137 ya da 143) iptal sayılır.

| Hata kodu | Ekranda | Tipik kaynak |
|---|---|---|
| `oom` | GPU belleği yetersiz (OOM) | Çıkış kodu 2 |
| `data_error` | Veri hatası | Hazırlıkta veri kopyalanamadı, ya da betik veri hatası bildirdi (örneğin *"The training split is empty."* ya da eğitim örneklerinin yarısından fazlasında cevabın `max_seq_length`'te tümüyle kesilmesi) |
| `non_finite_loss` | Kayıp NaN (eğitim bozuldu) | Kayıp, gradyan normu ya da değerlendirme kaybı NaN/sonsuz oldu; betik eğitimi o adımda durdurdu. Ağırlıklar geri dönmez şekilde bozulduğu için devam edilmez |
| `runtime` | Çalışma zamanı hatası | Çıkış kodu 1, betiğin bildirdiği istisna |
| `validation` | Doğrulama hatası | Yapılandırma doğrulanamadı |
| `cancelled` | İptal edildi | Çıkış kodu 3 ya da kuyrukta iptal |
| `orphaned` | Worker bağlantısı koptu | Bayat kalp atışı, worker durduruldu |
| `infrastructure` | Altyapı hatası | S3 kimliği alınamadı, konteyner başlatılamadı, süre sınırı aşıldı |
| `post_processing` | Eğitim sonrası işlem hatası | Eğitim bitti ama son adımlardan biri başarısız (durum yine `completed`) |
| `disk_full` | Disk doldu (koşu sırasında durduruldu) | Eğitim sürerken disk `DISK_RUNTIME_STOP_PERCENT` eşiğini (varsayılan %95) aştı; eğitim checkpoint yazılarak durduruldu. Yer açıp son checkpoint'ten devam edin |

## Kuyruklar, sıra ve kota

### arq kuyrukları

Platform tek makine için tasarlanmıştır ve kuyruk olarak Redis üzerinde **arq** kullanır (ADR-0002). İki worker türü vardır:

| Kuyruk | Worker | Eşzamanlılık | Ne koşar |
|---|---|---|---|
| `gpu` | `worker-gpu` | `GPU_WORKER_MAX_JOBS` (varsayılan **1**; DGX Spark'ta 6, bellek defteriyle) | Tüm eğitimler (GPU istemeyen şablonlar dahil), değerlendirmeler, GPU isteyen dışa aktarımlar (`merged-safetensors`, `vllm-ready`), çıkarım oturumunun başlatılması; GPU şeridi boşken başlatılan RAG indeksleme ve değerlendirmesi |
| `cpu` | `worker-cpu` | `CPU_WORKER_MAX_JOBS` (varsayılan 4; DGX Spark kurulum profilinde 1) | Veri doğrulama ve içe aktarma, ses analizi, diğer dışa aktarımlar, GPU meşgulken başlatılan RAG işleri, çıkarım oturumunu durdurma ve kapasite ölçümü, talimat izleme sınaması, webhook |

Bir işin en uzun süresi GPU kuyruğunda `TRAINING_JOB_TIMEOUT_HOURS` (varsayılan 24), CPU kuyruğunda `CPU_JOB_TIMEOUT_HOURS` (varsayılan 6) saattir. Süreyi aşan işin konteyneri durdurulur ve iş `failed` olur.

RAG işinin kuyruğunu `RAG_DEVICE` belirler. `auto` (varsayılan) seçildiğinde iş, eğitim, değerlendirme, GPU dışa aktarımı ya da açık çıkarım oturumu yoksa GPU kuyruğuna gider ve gömme konteyneri GPU alır; GPU meşgulse CPU kuyruğuna gider. `cpu` her zaman CPU kuyruğudur. `gpu` CUDA düğümü varsa her zaman GPU kuyruğudur; iş, koşan eğitimin bitmesini bekler. Kayıt, işin gerçekten çalıştığı cihazı (`device`) taşır. Fark büyüktür: 8 GB'lık referans kartlı iş istasyonunda (RTX 4060, bkz. [Test ortamları](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.tr.md)) bge-reranker-v2-m3 ile 19.470 sorgu-parça çiftini yeniden sıralamak CPU'da 6 saatlik iş sınırını aştı, GPU'da 19 dakika sürdü.

Beklenmedik bir hatayla düşen yürütücünün konteyneri durdurulur, iş nedeniyle kapanır (`runner_error`). Yürütücünün silemediği iş dizinlerini CPU worker 10 dakikada bir siler: dizinin kaydı bitmiş ve bir saatten eski olmalı, dizine ait bir konteyner de olmamalı.

Sık yapılan bakım işleri iki worker sürecinin içinde, kendi döngülerinde koşar ve iş yuvası tutmaz; bu yüzden uzun bir eğitim sürerken de çalışır: sahipsiz iş taraması (dakikada bir), düğüm kalp atışı (15 saniyede bir), sistem durumu (10 saniyede bir), gözetim süpürmesi (dakikada bir), çıkarım oturumlarının kira denetimi (30 saniyede bir) ve sahipsiz iş dizini temizliği (10 dakikada bir). Seyrek işler CPU worker'da arq zamanlanmış görevi (cron) olarak koşar ve o sırada çalışan bir iş bitene kadar gecikebilir: checkpoint GC saatte bir; yarım kalmış yüklemelerin temizliği ve denetim kaydı saklama süresinin uygulanması günde bir. Kodda `maintenance` adlı bir kuyruk sabiti vardır ve altyapı API'si onun uzunluğunu da raporlar, ama ona bağlı ayrı bir worker yoktur.

Varsayılan kurulumda GPU kuyruğunun eşzamanlılığı 1'dir: ikinci eğitim, birincisi bitene kadar `queued` bekler. `GPU_WORKER_MAX_JOBS` 1'den büyükse işler bellek defterinin izin verdiği kadar yan yana koşar; sığmayan iş `preparing` durumunda, **Bellek bekliyor** aşamasında bekler ve yer açılınca kendiliğinden başlar. Hiperparametre taramalarının denemeleri de normal eğitim işleridir ve aynı kuyruktan geçer ([Hiperparametre taramaları](/app/docs/taramalar)).

> **Not:** Birleşik bellekli makinede (DGX Spark) `UNIFIED_MEMORY_SINGLE_LANE=true` iken konteyner başlatan **her** iş (dışa aktarım ve RAG dahil) GPU kuyruğuna gider. Neden: eğitim, GGUF dönüşümü ve gömme üretimi aynı bellek havuzunu kullanır; hepsi aynı bellek defterinden geçer ve CPU kuyruğu defterin dışında havuzu tüketemez. DGX Spark kurulum profili GPU kuyruğuna 6 yuva verir: sığan işler yan yana koşar, sığmayan bekler. Ayrıntı: [Donanım, bellek ve kapasite](/app/docs/donanim#dgx-spark-birlesik-bellek).

### GPU kartı

Makinede birden fazla NVIDIA kartı varsa yeni eğitim formunda, **Kuyruk önceliği** alanının yanında **GPU kartı** alanı çıkar. **Otomatik**, işi en çok boş belleği olan karta yerleştirir. Belirli bir kart seçilirse iş yalnızca o kartta koşar; kart doluysa sırasını bekler. Ön-uçuş kapasiteyi seçilen kartın belleğiyle karşılaştırır. Koşu sayfasındaki **GPU kartı** satırı koşunun hangi kartta koştuğunu yazar. Tek kartlı makinede alan görünmez. API'de `device_index` (boş = Otomatik). Bir eğitim iki karta bölünmez. Ayrıntı: [Birden fazla GPU kartı](/app/docs/donanim#birden-fazla-gpu-karti).

### Sıra ve öncelik

İş kaydında bir `priority` alanı vardır: varsayılan 100, aralık 1–1000; **küçük değer daha acildir**. OOM sonrası yeniden deneme bir azaltılmış öncelikle gelir. Yeni eğitim formunda **Kuyruk önceliği** alanıdır (iş adının yanında); API'de `POST /api/v1/training/jobs` gövdesinde `priority`.

Kuyruk sırası şu puana göre belirlenir:

```text
puan = kuyruğa girme zamanı − (1000 − öncelik) saat        küçük puan önce çalışır
```

- Aynı öncelikteki işler geliş sırasıyla alınır. Çıkarım oturumu, değerlendirme ve dışa aktarım gibi diğer işler varsayılan öncelikle (100) aynı kurala girer.
- Daha acil bir iş, önündeki işlerden en çok öncelik farkı kadar saat önce geldiyse onların önüne geçer. Örnek: öncelik 50 olan iş, 49 saat önce gelmiş öncelik 100'lü işin önüne geçer, 51 saat önce gelmiş olanın önüne geçmez.
- Hiçbir iş ileriye ertelenmez; kuyruk boşsa her iş hemen başlar. Koşan iş durdurulmaz, öncelik yalnızca bekleyenlerin sırasını belirler.

Eğitim sayfasındaki **Kuyruk sırası** aynı kuralla hesaplanır. Kuyruk projeler arasında paylaşılır; [Altyapı](/app/infrastructure) sayfasında her işin sırası görünür, üyesi olmadığınız projelerin iş adları gizlenir.

### Proje kotaları

Yönetici, **Projeler → Yönetişim → Kural ve kota** altında iki kota tanımlayabilir: **Aylık GPU-saat kotası** ve **Depolama kotası (GiB)**. Kota iş **oluşturulurken** uygulanır: aşılmışsa yeni iş kuyruğa alınmaz (`quota_exceeded`), ama koşmakta olan iş kesilmez; kuyruğa girmiş işi yarıda kesmek harcanan GPU saatini boşa atardı.

- **GPU-saat:** bu takvim ayında (UTC) projenin koşularının süresi. Biten koşuda ölçülen süre, süren koşuda başlangıçtan bu yana geçen süre, sahipsiz kalan koşuda son kalp atışına kadar olan süre sayılır; DEMO koşuları 0'dır.
- **Depolama:** silinmemiş checkpoint'ler, koşu artifact'leri, dışa aktarım çıktıları ve veri seti dosyaları (GiB, 1024³ bayt).

## Compute sağlayıcıları

Worker konteyneri doğrudan başlatmaz; bir **ComputeProvider** arayüzü üzerinden başlatır (ADR-0005). Hangisinin kullanılacağını `COMPUTE_PROVIDER` ayarı belirler; kurulum profili bunu kendisi yazar.

| Sağlayıcı | Kurulum profili | Eğitim nerede koşar | GPU | Ne zaman |
|---|---|---|---|---|
| `local-docker` | `--spark`, `--nvidia` | Allowlist'teki imajdan başlatılan Docker konteyneri | NVIDIA (CUDA) | NVIDIA kartlı Linux makineler ve DGX Spark. Ağ yalıtımı, kapsamlı kimlik ve konteyner sıkılaştırması tam uygulanır |
| `local-process` | `--mac` | Host üzerinde ayrı bir Python süreci (`make worker-host`) | Apple Silicon (MPS) ya da CPU | Docker macOS'ta Metal cihazını konteynere geçiremediği için (ADR-0008) |
| `mock` | demo; `COMPUTE_PROVIDER` boşsa varsayılan | Hiçbir model eğitilmez; kayıtlı bir olay akışı oynatılır | Yok | GPU'suz makinede arayüzü ve orkestrasyonu uçtan uca denemek, testler |

### mock ve DEMO modu

`mock` sağlayıcı gerçek eğitimin **yerine geçmez**. Daha önce gerçek bir koşudan kaydedilmiş olay akışını (fixture JSONL) hızlandırılmış oynatır, olayları gerçek konteynerle aynı uç üzerinden gönderir ve checkpoint dosyalarını MinIO'ya gerçekten yazar. Böylece arayüz, saklama politikası ve indirme akışları GPU'suz denenebilir.

Bu koşular `is_mock=true` işaretlenir ve her yerde **DEMO** rozetiyle görünür. DEMO versiyonlar promote edilemez, dışa aktarılamaz, Hub'a yayınlanamaz, değerlendirilemez ve sonraki bir eğitimin başlangıç noktası olamaz. Süre tahmini, kota ve yap/satın al hesabı DEMO koşularını saymaz.

> **Dikkat:** DEMO koşusundaki loss eğrisi, VRAM ve GPU değerleri bu makinenin ölçümü değildir; kayıttan oynatılan ya da ondan türetilen değerlerdir. Tekrarlanabilirlik hükmü de mock koşu için her zaman *Tekrarlanamaz* olur.

### local-process güvenlik sınırları

Mac'te konteyner yalıtımı olmadığı için tek savunma hattı allowlist'tir: betik yalnızca şablon kaydındaki `python -u /app/train.py` biçimindeki giriş noktasından, `training/` ağacının içinden çözülür; kabuk kullanılmaz; süreç kendi süreç grubunda, açıkça listelenmiş sınırlı bir ortam değişkeni kümesiyle başlar. Sağlayıcı bir konteynerin içinde çalıştırılırsa açıkça hata verir; worker'ın da host üzerinde olması gerekir.

## İş konteyneri

Bu bölüm `local-docker` içindir; `local-process` farkları ayrıca belirtilir.

### İmaj

Her şablonun sabit bir imajı vardır (örneğin `akort/training-llm-sft-lora:1`; Unsloth arka ucu seçildiyse aynı adın `-unsloth` eki almış hali). Worker yalnızca allowlist'teki imajları başlatır ve imajı **asla çekmez (pull)**: imaj makinede hazır olmalıdır. NVIDIA kartlı makinelerde ve DGX Spark'ta `./run.sh`, kurulu sürümün hazır imajlarını çekip bu adlarla etiketler; çekemediğini makinede derler. İmaj yoksa iş `infrastructure` hatasıyla düşer ve mesaj ne yapılacağını söyler (`./run.sh`; elle derlemek için `make build-training-all build-export`, DGX Spark'ta `make build-training-spark`).

### İş dizini ve config.json

Worker her koşu için `HOST_WORKSPACE_ROOT` altında koşu kimliğiyle bir dizin açar ve konteynere `/workspace` olarak bağlar:

```text
/workspace/
  config.json     platformun ürettiği, şema doğrulanmış yapılandırma
  data/           veri seti dosyaları ve split manifest'i (_splits.jsonl)
  output/         checkpoints/, versions.json, pip-freeze.txt
  cache/hf/       paylaşılan önbellek yoksa model indirme yeri
  logs/           log parçaları
```

`config.json` içinde şablon anahtarı, çözülmüş yapılandırma, veri seti özeti (format, içerik ve split hash'leri, dosya listesi), taban model bilgisi (`hf_id` ya da `local_path`), tahmini adım sayısı, devam edilecek checkpoint öneki, başlangıç ağırlıklarının öneki, eğitim arka ucu (`hf` ya da `unsloth`) ve artifact öneki (`runs/<run_id>`) bulunur. Split'ler platformda bir kez hesaplanır; konteyner onları yeniden hesaplamaz, yalnızca uygular. Konteyner `datasets` kovasına hiç erişmez: veri seti dosyalarını worker iş dizinine kopyalar.

İş bittiğinde (başarılı ya da değil) iş dizini silinir; kalıcı olan her şey MinIO'dadır.

### Kapsamlı S3 kimliği

Konteyner MinIO'nun root kimliğini almaz. Worker her iş için MinIO STS'ten **yalnızca o işin öneklerine yetkili, süreli** bir kimlik alır (`S3_CREDENTIAL_MODE=scoped`, varsayılan). Bir eğitim konteyneri:

- `artifacts/runs/<run_id>/` altına yazabilir (checkpoint, üretim örnekleri, log),
- devam ettiği ya da başlangıç aldığı checkpoint'in önekini okuyabilir,
- başka bir projenin verisini okuyamaz, hiçbir nesneyi silemez.

Eğitim kimliğinin ömrü `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS` (varsayılan 168 saat) kadardır; çalışan bir eğitim kimliğini yenileyemediği için bu değer eğitim süre sınırından kısa olamaz (platform başlangıçta bunu denetler). Kimlik alınamazsa iş başlamaz ve `failed` / `infrastructure` olur. Geçici kimlik API yanıtlarında, loglarda, `config.json`'da ve repro paketinde yer almaz.

### Ağ: egress ve isolated

| `ALLOW_TRAINING_EGRESS` | Docker ağı | Erişebildiği | Model nereden |
|---|---|---|---|
| `true` (varsayılan) | `TRAINING_NETWORK` (`akort_egress`) | İnternet, MinIO, MLflow, API; Postgres ve Redis **yok** | Hugging Face'ten indirilebilir |
| `false` | `TRAINING_ISOLATED_NETWORK` (`akort_isolated`, `internal: true`) | Yalnızca MinIO, MLflow, API | Yalnızca paylaşılan önbellekten |

Ağ yoksa ya da koşulları tutmuyorsa (isolated ağ `internal` değilse, egress ağına Postgres ya da Redis bağlıysa) konteyner başlatılmaz. Ağ çıkışı kapalıyken Hugging Face kütüphaneleri çevrimdışı kipe alınır (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`); ön-uçuş model önbellekte değilse işi kuyruğa almadan söyler. Bu ayar kurulum düzeyindedir; iş başına değişmez.

> **Not:** `local-process` (Mac) yolunda ağ düzeyinde yalıtım yapılamaz. Ağ çıkışı kapalıysa süreç yalnızca Hugging Face çevrimdışı kipine alınır ve ön-uçuş bunu uyarı olarak gösterir.

### Paylaşılan Hugging Face önbelleği

`TRAINING_HF_CACHE_VOLUME` bir named volume adı ya da mutlak host yolu olarak verilirse konteynere `/cache/hf` olarak bağlanır ve tüm koşular aynı model dosyalarını kullanır. Boşsa her koşu modeli kendi iş dizinine (`/workspace/cache/hf`) yeniden indirir ve koşu bitince bu kopya silinir. Mac'te önbellek `HOST_WORKSPACE_ROOT/hf-cache` altındadır ve koşular arasında paylaşılır.

### Hugging Face token'ı yalnızca gereken işe

Kayıtlı Hugging Face token'ı her işe verilmez. Karar iş başlarken verilir (`services/hf_access.py`):

- Taban model katalogda kapalı (`requires_hf_token`) ve yerel yolu yoksa işe **indirme token’ı** `HF_TOKEN` olarak verilir.
- Herkese açık modelle çalışan eğitim hiçbir token görmez.
- **Yayın token’ı** yalnızca Hub'a yayın işine verilir; eğitim konteyneri onu hiç görmez.

Gerekçe: konteyner kullanıcının seçtiği modeli işler ve Hub'dan gelen bir model teorik olarak kod çalıştırıp ortamdaki token'ı okuyabilir. Eğitim betikleri modeli ayrıca `trust_remote_code=False` ile yükler. Token ayarları için [Yönetim ve güvenlik](/app/docs/yonetim) bölümüne bakın.

### Konteyner sıkılaştırması

Her iş konteyneri şu Docker seçenekleriyle başlar (`job_container_hardening`):

| Seçenek | Değer | Ne sağlar |
|---|---|---|
| `cap_drop` | `ALL` | Tüm Linux yetkileri düşer; GPU erişimi yetki değil aygıt bağlamasıdır |
| `security_opt` | `no-new-privileges:true` | setuid ikilileriyle yetki yükseltilemez |
| `read_only` | `JOB_READ_ONLY_ROOTFS=true` | Kök dosya sistemi salt okunur; kod imaja ya da kütüphanelere yazamaz |
| `tmpfs` | `/tmp` ve `/home/trainer`, `JOB_TMPFS_SIZE` (4g) | Yazılabilir geçici alan; `noexec` yok çünkü torch/triton derlediği çekirdeği `/tmp`'den yükler |
| `pids_limit` | `JOB_PIDS_LIMIT` (8192, en az 256) | Süreç bombası host'u düşüremez |
| `ipc_mode` | `private` | Host'un paylaşılan bellek alanı görülmez |
| `shm_size` | `JOB_SHM_SIZE` (8g) | DataLoader işçileri ve vLLM için `/dev/shm` |

Yazılabilir yerler yalnızca bağlı iş dizini, HF önbelleği, `/tmp` ve `$HOME`'dur. Konteyner `trainer` (uid 1000) kullanıcısıyla koşar. GPU isteyen şablonlara tüm GPU'lar aygıt olarak bağlanır; GPU istemeyen şablonlara (örneğin tablo sınıflandırma) bağlanmaz.

> **Dikkat:** Bir şablon kök dosya sisteminde bir yere yazmaya çalışıp *"Read-only file system"* hatasıyla düşerse geçici çözüm `JOB_READ_ONLY_ROOTFS=false`'tur. Şablonların böyle bir yere yazması beklenmez; bu ayarı kullanmak zorunda kaldıysanız hangi şablonun nereye yazmaya çalıştığını projeye bir hata kaydıyla (GitHub issue) bildirin.

### Bellek korumaları

Bellek tavanları konteyner başlamadan önce ve model yüklenmeden önce kurulur:

- **Süreç başına CUDA tavanı:** `TRAINING_CUDA_MEMORY_FRACTION` sıfırdan büyükse eğitim betiği model yüklenmeden önce `torch.cuda.set_per_process_memory_fraction(oran)` uygular (`training/common/memory_guard.py`). Aşım, sürücüye gitmeden `OutOfMemoryError` olur, betik 2 koduyla çıkar ve platform OOM yolunu işletir. Varsayılan 0 (kapalı); DGX Spark profilinde 0.75.
- **Başlatma kapısı:** `TRAINING_MIN_MEM_AVAILABLE_MB` sıfırdan büyükse host'ta bu kadar boş bellek yoksa konteyner başlatılmaz; en fazla `TRAINING_MEMORY_WAIT_SECONDS` beklenir, sonra iş nedeniyle `failed` olur.
- **Host RAM sınırı:** her iş konteyneri (eğitim, değerlendirme, dışa aktarım, RAG, çıkarım oturumu) başlarken host'un o anki boş belleği (MemAvailable) eksi 1,5 GB kadar cgroup sınırı alır, en az 2 GB (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`, varsayılan; pay `TRAINING_JOB_MEMORY_HEADROOM_MB`). Sabit bir değer verilebilir, `0` sınırı kapatır. Aşımda çekirdek host'u değil konteyneri durdurur (`OOMKilled`) ve iş **Host RAM’i yetersiz (OOMKilled)** (`host_oom`) ile kapanır. Bu GPU OOM'u değildir: batch küçültülerek yeniden denenmez, çünkü model yüklemesi ve veri host RAM'indedir. Sınır iş günlüğünün başında `[memory_guard] Host RAM limit: … MB (cgroup)` satırında yazar. İş konteynerine glibc'nin `MALLOC_MMAP_THRESHOLD_` değişkeni de verilir (`TRAINING_JOB_MALLOC_MMAP_THRESHOLD`, varsayılan 131072 bayt, `0` kapalı). Bu değişkenle büyük tahsisler `mmap` ile yapılır ve serbest kalınca hemen geri verilir. Değişken olmadan, 4-bit modeli bf16 checkpoint'ten yüklerken açılan tamponlar serbest kalsa da konteynerin belleğinde kalır. Aynı referans iş istasyonunda Qwen3-1.7B ile koşan Unsloth işinin anonim belleği bu ayarla 3,6 GB yerine 1,7 GB oldu; ayar kapalıyken iş, 5 GB boş belleği olan bu makinede `host_oom` ile duruyordu. Birleşik bellekte (DGX Spark) GPU işlerine uygulanmaz: orada CUDA tahsisi cgroup'a sayılmaz ve yukarıdaki CUDA tavanı geçerlidir.
- **GPU istemeyen işlerin sabit RAM sınırı:** `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` verilmişse (DGX Spark profilinde 48 GB) bu işlerde otomatik sınırın yerine geçer.
- **Çıkarım oturumu payı:** açık bir vLLM oturumu belleğin bir payını tutuyorsa sonraki işin CUDA tavanı o pay kadar düşer; yer kalmadıysa iş başlatılmaz.

Neden ve ne zaman gerektiği [Donanım, bellek ve kapasite](/app/docs/donanim#dgx-spark-birlesik-bellek) bölümündedir.

## Konteynerin içinde: eğitim betiği

Örnek olarak birincil şablon `llm-sft-lora`'nın betiği (`training/llm_sft_lora/train.py`) anlatılır; diğer şablonlar aynı ortak kodu (`training/common/`) kullanır. Model, veri ve kayıp fonksiyonu şablona göre değişir; olay sözleşmesi değişmez.

### 1. Başlangıç

1. `/workspace/config.json` okunur ve olay göndericisi (`Reporter`) başlar. CUDA bellek tavanı burada, model yüklenmeden önce uygulanır.
2. Aşama `loading_model` bildirilir; tüm yapılandırma MLflow'a parametre olarak yazılır.
3. `seed` (varsayılan 42) Python, NumPy ve torch'a verilir. `deterministic` açıksa torch deterministik algoritmalara zorlanır.

### 2. Model yükleme

- Tokenizer ve model, katalogdaki `local_path` ya da `hf_id`'den yüklenir; `HF_TOKEN` yalnızca işe verilmişse kullanılır.
- `quantization='4bit-nf4'` ise bitsandbytes NF4 (double quant açık, hesaplama dtype'ı `bnb_4bit_compute_dtype`), `8bit` ise LLM.int8() yüklemesi yapılır; ardından model k-bit eğitime hazırlanır.
- Ağırlık dtype'ı: CUDA'da `bf16` açıksa bfloat16, değilse float16. CUDA dışında (MPS, CPU) model **float32** yüklenir; karma hassasiyet yalnızca CUDA'da açılır.
- LoRA katmanları `lora_r`, `lora_alpha`, `lora_dropout` ve hedef modüllerle eklenir. Log'a eğitilebilir parametre oranı yazılır: *"LoRA parameters: x / y (z%)"*.
- `training_backend` Unsloth'a çözüldüyse model Unsloth çekirdekleriyle kurulur; tokenizer, veri işleme ve olaylar aynıdır.

### 3. Veri yükleme ve tokenizasyon

Aşama `tokenizing` olur. Satırlar `data/` altından, platformun split manifest'ine göre train/validation/test bölümlerine ayrılır ve veri setinin **kayıtlı** formatına göre (`instruction`, `messages`, `sharegpt`) mesaj listesine çevrilir. Her örneğe chat template uygulanır, `max_seq_length`'te kesilir ve `train_on_completions_only` açıksa yalnızca asistan yanıtlarının token'ları loss'a girer (diğerleri `-100` ile maskelenir). Bu, tokenizasyon önizlemesinde gördüğünüz mantığın aynısıdır. `packing` açıksa örnekler tek akışa çevrilip `max_seq_length` uzunluğunda bloklara bölünür. Eğitim bölümü boşsa betik `data_error` bildirip 1 koduyla çıkar.

### 4. Eğitim döngüsü ve olaylar

Eğitimi Hugging Face `Trainer` yürütür; platforma bağlantı `PlatformCallback` üzerindendir:

| Ne zaman | Ne olur |
|---|---|
| Her `logging_every_n_steps` adımda | Loss ve diğer değerler `metric` olayı olarak (eğitim değerleri `train/`, değerlendirme değerleri `eval/` önekiyle), ardından `progress` (adım, epoch, toplam adım, ETA, hız) ve `heartbeat` gönderilir |
| Her `eval_every_n_steps` adımda | Validation bölümünde değerlendirme; aşama `evaluating` (değer 0 ise ya da validation bölümü yoksa periyodik değerlendirme yapılmaz) |
| Her `save_every_n_steps` adımda | Checkpoint yazılır, MinIO'ya yüklenir, `checkpoint` olayı gönderilir (erken durdurma açıkken kayıt adımı değerlendirme adımına hizalanabilir) |
| Her `sample_every_n_steps` adımda | `sample_prompts` istemleriyle üretim örnekleri alınır (**Üretim örnekleri** sekmesi) |
| Her adımda | İptal bayrağı okunur; 25 adımda bir API'ye de sorulur |

Hız ve ETA bu sürecin kendi koştuğu adımlardan hesaplanır: `adım/sn` sürecin başından beri ortalamadır, `ETA = (toplam adım − adım) / adım/sn`. SFT'de `token/sn = etkin batch × max_seq_length × adım/sn` olarak hesaplanır; dizileriniz `max_seq_length`'ten kısaysa bu bir üst sınırdır.

> **Teknik ayrıntı:** `Reporter` olayları arka plandaki bir iş parçacığında biriktirir ve 50 olayda ya da en geç 2 saniyede bir `POST /internal/runs/{run_id}/events/batch` ucuna, işe özel kısa ömürlü JWT ile gönderir (3 deneme). Eğitim döngüsü ağ yüzünden bloklanmaz; kuyruk 10.000 olayı aşarsa olay atlanır ve bu stderr'e yazılır. Metrikler aynı anda MLflow'a da yazılır (MLflow'da `/` yerine `_`). Loglar stdout'a basılır, sır gibi görünen ortam değişkeni değerleri maskelenir ve 60 saniyede bir `runs/<run_id>/logs/` altına parça parça yüklenir.

### 5. Checkpoint'ler

Her checkpoint `output/checkpoints/checkpoint-N` altına yazılır, yanına bir `manifest.json` (adım, epoch, metrik, dosya listesi, iptal checkpoint'i mi) eklenir ve `artifacts/runs/<run_id>/checkpoints/step-N/` önekine yüklenir. Checkpoint'e yalnızca **kendi adımında ölçülmüş** metrik yazılır; o adımda değerlendirme yapılmadıysa değer boş kalır.

Yüklemesi eksiksiz biten eski checkpoint'lerin **yerel kopyası** eğitim sürerken silinir; iş dizininde yalnızca son checkpoint, en iyisi (erken durdurma sonunda geri yüklenir) ve talimat izleme korumasının geri döneceği son iyi checkpoint kalır. Böylece uzun bir tam ince ayar diski doldurmaz; aksi halde örneğin 16 checkpoint × 1,3 GB iş bitene kadar diskte kalırdı. Bir dosyası yüklenemeyen checkpoint silinmez. Saklama politikası (`keep_best_n`, `keep_last_n`) bundan bağımsızdır ve MinIO'daki kopyalara uygulanır.

API, gelen checkpoint yolunun koşunun kendi öneki (`runs/<run_id>/`) altında olduğunu doğrular; değilse kaydı reddeder. **En iyi** rozeti ölçüme dayanır: metriğin yönüne göre (loss'ta düşük, F1'de yüksek iyi) en iyi değerli checkpoint seçilir. Hiç metrik yoksa rozet takılmaz ama koşu yine de **son** checkpoint'e bağlanır; model versiyonu ve değerlendirme bu checkpoint'i kullanır.

### 6. Bitiş

Adım tabanlı değerlendirmede son adım, son checkpoint kaydedilmeden **önce** ölçülür; böylece son checkpoint de kendi metriğini taşır ve **en iyi** seçilebilir; aksi halde son checkpoint metriksiz kalırdı ve rozet daha önceki bir adımda takılı kalırdı. Aşama `saving` olur, son model iş dizinine kaydedilir, validation varsa ve iş iptal edilmediyse son bir değerlendirme yapılır (son adımda zaten ölçüldüyse aynı model ikinci kez ölçülmez; erken durdurmada en iyi checkpoint geri yüklenmişse bu ölçüm `final_metrics` olayıyla özet olarak gider, grafiğe nokta eklemez) ve aşama `done` olur. Betik çıkış kodunu döndürür: iptal edildiyse 3, başarılıysa 0. OOM istisnası yakalanırsa `oom` hatası bildirilip 2, diğer istisnalarda yığın izi log'a yazılıp 1 döner.

> **Not:** İş dizini koşu bitince silinir. Kalıcı ağırlıklar MinIO'ya yüklenmiş checkpoint'lerdir; model versiyonu, değerlendirme ve dışa aktarım bunları kullanır.

## Konteyner bittikten sonra

### Hüküm önce, son işlem sonra

Worker önce yalnızca **hükmü** yazar: süre, durum, hata kodu ve mesajı. Hata mesajında betiğin bildirdiği özgül hata (örneğin `KeyError: …`) genel "çalışma zamanı hatası" cümlesinin önüne geçer. Kaynak rezervasyonu bırakılır, düğüm tekrar *Çevrimiçi* olur ve tarayıcıya durum itilir. Ardından son işlem adımları **ayrı ayrı** korunarak yapılır; birinin başarısız olması diğerlerini atlatmaz ve işin durumunu değiştirmez:

| Adım | Ne zaman | Ne yapar |
|---|---|---|
| repro paketi | her zaman | Tekrarlanabilirlik paketini yazar (aşağıda) |
| saklama politikası | tamamlandı ya da iptal | `keep_best_n` (varsayılan 1) ve `keep_last_n` (varsayılan 2) dışındaki checkpoint'leri siler; korumalı ve koşunun kullandığı checkpoint silinmez |
| VRAM profili | tamamlandı | Ölçülen tepe belleği taban modelin profiline yazar; sonraki tahmin ölçümden düşükse onunla yükselir |
| model versiyonu | tamamlandı | **Üretilecek model adı** verildiyse `draft` bir model versiyonu oluşturur |
| OOM yeniden deneme | çıkış kodu 2 | Küçültülmüş yapılandırmayla yeni bir iş açar (aşağıda) |
| log arşivi | her zaman | Tüm logları `runs/<run_id>/logs/run.jsonl` olarak MinIO'ya yazar |

Bir adım başarısız olursa iş `completed` kalır ama ekranda *"Eğitim tamamlandı ancak son işlem adımları başarısız oldu."* ve etkilenen adımın adı görünür (`post_processing`). Son olarak MLflow run'ı `FINISHED` ya da `FAILED` kapatılır, `run.completed` / `run.failed` webhook'u gönderilir ve iş dizini silinir.

Son işlemin bittiği an koşuya yazılır (`post_processed_at`, API'de işin `run` alanında) ve tarayıcıya `post_processed` olayı itilir. Hüküm bundan birkaç saniye önce geldiği için koşu sayfası bu arada *"Eğitim bitti; model versiyonu ve tekrar üretilebilirlik paketi hazırlanıyor"* der ve **Versiyon oluştur** düğmesini göstermez. Böylece kendiliğinden oluşacak versiyonun ikinci bir kopyası açılmaz. İşaret gelince versiyon, checkpoint listesi (saklama politikası uygulanmış hâli) ve uyarılar tazelenir. API ile çalışan bir istemci de türetilmiş çıktıları okumadan önce bu alanı beklemelidir. Son işlemi hiç koşmayan işlerde (hazırlıkta düşen, sahipsiz kalan) alan boş kalır; sayfa bitişten sonra en fazla iki dakika bekler.

### Model versiyonu

Formda **Üretilecek model adı** boş bırakılırsa model versiyonu oluşturulmaz; doldurulduysa o addaki ince ayarlı model (yoksa açılarak) bir sonraki versiyon numarasıyla, `draft` durumunda, koşunun en iyi (ya da son) checkpoint'ine bağlı olarak oluşur. Metriklerin anlık görüntüsü versiyona kopyalanır, denetim kaydı ve model kartı üretilir. Sonrası (değerlendirme, promote, dışa aktarım) için [Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller) bölümüne bakın.

### MLflow kaydı

MLflow isteğe bağlıdır ve varsayılan olarak kapalıdır (`MLFLOW_TRACKING_URI` boş). Kapalıyken bu bölümdeki kayıt yapılmaz, koşu yine eksiksiz platformda tutulur. Açıkken:

Worker her koşu için `project-<proje_id>` deneyinde, iş adıyla bir MLflow run'ı açar ve düzleştirilmiş yapılandırmayı parametre olarak yazar; metrikleri konteyner yazar. MLflow erişilemezse eğitim engellenmez: izleme kaybolur, iş kaybolmaz. MLflow'un model registry'si kullanılmaz; model versiyonlarının doğruluk kaynağı platformun veritabanıdır.

### Tekrarlanabilirlik ve koşu raporu

**Reprodüksiyon paketi** (koşu sayfasının başlığındaki **Reprodüksiyon paketi** düğmesi) git commit'i, kütüphane sürümleri (`versions.json`), `pip freeze` çıktısı, çözülmüş yapılandırma, seed, veri hash'leri, imajın değişmez kimliği ve ölçümleri (süre, tepe VRAM, ortalama GPU kullanımı, son metrikler) içerir. Paket üç hükümden birini gerekçesiyle verir:

| Hüküm | Ne düşürür |
|---|---|
| **Tekrarlanabilir** | Engel ve uyarı yok |
| **En iyi çaba** | İmaj kimliği çözülemedi ya da kayıt defterine itilmemiş, eğitim imajında commit etiketi yok ya da imaj kirli ağaçtan derlenmiş, deterministik kip kapalı, beyan edilen ve ölçülen hızlandırıcı farklı, split hash'i yok |
| **Tekrarlanamaz** | Mock koşu, git commit'i saptanamadı, çalışma ağacı kirli, veri setinin içerik hash'i yok, konteyner sürümlerini bildirmedi |

Commit konteyner içinde depodan okunamaz (imajda `.git` yok); imajlar derlenirken yazılır. `make up`, `./run.sh` ve `make build-training*` commit'i (çalışma ağacı kirliyse sonuna `-dirty`) imajın `org.opencontainers.image.revision` etiketine koyar. **Kanıt** sekmesi iki commit gösterir: **Commit** platformun (API ve worker imajı), **Eğitim imajı commit’i** eğitim kodunun derlendiği commit. İmajlar ayrı derlendiği için ikisi farklı olabilir; bu bir sorun değildir, ikisi de kayıtlıdır. Bu etiketi taşımayan eski imajlarla koşu *Tekrarlanamaz* (commit saptanamadı) ya da *En iyi çaba* (eğitim imajında etiket yok) çıkar; imajları yeniden derleyin. Kirli ağaçtan derlenmiş platform imajı *Tekrarlanamaz* verir: değişiklikleri commit edip yeniden derleyin.

Mac'te (`local-process`) imaj kullanılmadığı için imaj kimliği hiçbir zaman çözülmez; hüküm en iyi ihtimalle *En iyi çaba* olur. Orada worker depodan çalıştığı için commit doğrudan git'ten okunur. **Rapor** sekmesindeki koşu raporu ise bunları ve kaynak tüketimini tek parça Markdown'da toplar; yeni bir sayı üretmez, kayıtlı olmayan alan için *"ölçülmedi"* yazar.

## İzleme

### Canlı akış

Eğitim detay sayfası ([Eğitimler](/app/runs) → bir koşu) yoklama yapmaz; sunucu iter (SSE). Her kabul edilen olay veritabanına yazılır ve Redis yayın kanalı üzerinden `/api/v1/runs/{run_id}/stream` akışına gider. Kuyruk ve GPU durumu ayrıca `/api/v1/system/stream` akışından gelir.

> **Teknik ayrıntı:** Tarayıcının `EventSource`'u başlık gönderemez. Uzun ömürlü oturum belirteci URL'ye (ve sunucu erişim kaydına) yazılmasın diye istemci önce `POST /api/v1/stream-tickets` ile 60 saniye geçerli, tek kullanımlık bir bilet alır ve akışı onunla açar.

### Loglar

Konteynerin stdout/stderr çıktısını worker da okur: satırlar 20'lik gruplar halinde ya da en geç 1 saniyede bir kaydedilir. İçinde `traceback`, `error`, `exception` ya da `cuda out of memory` geçen satırlar `ERROR` seviyesinde işaretlenir. Veritabanında koşu başına son 2000 satır tutulur (**Loglar** sekmesi); tamamı koşu bitince MinIO'daki arşive yazılır. tqdm gibi ilerleme çubuklarının yalnızca son hali kaydedilir. Birebir aynı satır en fazla 5 kez kaydedilir. Sonrakiler sayılır ve akışın sonuna tek bir özet satırı düşülür: *"[platform] Aşağıdaki satır N kez daha tekrarlandı; ilk 5 tanesinden sonrası kayda yazılmadı: …"*. Bu kuralın nedeni: 8-bit QLoRA'da bitsandbytes her matris çarpımında bir uyarı basar; 45 adımlık bir eğitim 235 bin log satırı üretebilir ve hepsini kaydetmek işi yavaşlatır.

### Metrikler

Metrikler **Metrikler** sekmesinde zaman serisi olarak görünür. Veritabanında koşu başına en fazla 20.000 metrik satırı tutulur; sınır aşılınca seri, ilk/son nokta ve her kovanın en küçük/en büyük değeri korunarak seyreltilir. Tam seri MLflow'dadır.

### GPU telemetrisi

Worker konteyner koşarken 5 saniyede bir sağlayıcıdan GPU örneği alır: kullanılan/toplam bellek, kullanım yüzdesi, sıcaklık, güç, frekans düşürme (throttling) ve sistem RAM'i. Koşunun **Tepe VRAM** değeri bu örneklerin en büyüğüdür. Aynı aralıkla işin host belleği de konteynerin cgroup'undan okunur: anonim ve paylaşımlı bellek (geri kazanılabilir dosya önbelleği sayılmaz, çünkü sınıra dayanan iş onu boşaltır). En büyüğü koşunun **Tepe host RAM** değeridir; GPU örneği gelmeyen düğümde de ölçülür, Mac'te (yerel süreç sağlayıcısı) ölçülmez. Örnekler 5 saniye aralıklıdır; daha kısa bir sıçrama tepeye girmeyebilir. Ölçülemeyen değer uydurulmaz: macOS GPU kullanım yüzdesini ayrıcalık olmadan bildirmez, bu yüzden Mac'te kullanım `—` görünür (sıfır değil). Mac'te bellek, eğitim süreç ağacının ayak izinden ölçülür; NVIDIA'da NVML'den, DGX Spark'ta sistem havuzundan okunur ([Donanım, bellek ve kapasite](/app/docs/donanim#telemetri-ve-olcum-kaynaklari)).

### Kalp atışı ve sahipsiz işler

Worker hazırlık boyunca ve koşu boyunca 5 saniyede bir kalp atışı yazar; konteynerden gelen her olay da kalp atışı sayılır. CPU worker'ındaki süpürücü dakikada bir çalışır:

- `preparing` ya da `running` olup 90 saniyedir kalp atışı gelmeyen iş `orphaned` olur (*"Worker'ın kalp atışı kesildi. Son checkpoint'ten devam edebilirsiniz."*).
- `queued` görünüp 180 saniyedir kuyruk sisteminde (arq) karşılığı olmayan iş bir kez aynen yeniden kuyruğa alınır; ikinci kez kaybolursa `failed` / `infrastructure` olur.

### İş gözetimi ve süre sınırı

Konteyner, onu başlatan koşucudan bağımsız yaşar. Sahipsiz bir konteynerin belleği tutmasını önlemek için iki katman vardır (`workers/supervision.py`):

1. **Kira:** Koşucu konteyneri beklerken Redis'te 90 saniyelik bir kira tutar ve 30 saniyede bir yeniler. arq koşucuyu iptal ederse (süre sınırı ya da worker kapanışı) konteyner durdurulur: SIGTERM, 30 saniye sonra SIGKILL. Süre sınırı aşıldıysa iş `failed` / `infrastructure`, worker durdurulduysa `orphaned` olur.
2. **Süpürücü:** Her iki worker dakikada bir, kirası olmayan ve 120 saniyeden eski konteynerleri durdurur ve kaydı *"sahipsiz kalan eğitim durduruldu"* nedeniyle kapatır.

GPU kuyruğundaki bir işin en uzun süresi `TRAINING_JOB_TIMEOUT_HOURS`'tur (varsayılan 24 saat). Sınır takılan işi yakalayan bir güvenlik ağıdır; uzun bir eğitimin yarım kalması için bir neden değildir:

- **Erken uyarı:** Ön-uçuş, ölçüme dayalı süre tahmini sınırı aşıyorsa uyarır ve kaç kez devam gerekeceğini söyler. Ölçüm yoksa (model bu donanımda ilk kez koşuyorsa) sayı uydurulmaz; bunun yerine koşu sırasında worker dakikada bir ETA'ya bakar ve sınır aşılacaksa koşu sayfasına bir kez *"Eğitim süre sınırını aşacak"* uyarısı düşer: kaç saat süreceği ve yaklaşık hangi adımda duracağı yazar. Aynı anda `run.time_limit_risk` webhook olayı gönderilir.
- **Sınır dolunca otomatik devam:** Eğitim sınırda checkpoint yazarak durur ve iş `failed` / `infrastructure` olur (*"Eğitim 24 saatlik süre sınırını aştı ve durduruldu"*). Ardından platform aynı **Checkpoint’ten devam et** yolundan yeni bir iş açıp kuyruğa alır; kaynak işin sayfasında *"Otomatik devam"* bilgisi ve devam işine bağlantı görünür, `run.auto_resumed` webhook olayı gönderilir. Arka arkaya en fazla `TRAINING_AUTO_RESUME_MAX` (varsayılan 3) otomatik devam yapılır; elle açılan bir devam sayacı sıfırlar, `0` özelliği kapatır.
- **Devam edilmeyen durumlar:** Son devamdan bu yana yeni checkpoint yazılmadıysa (eğitim takılmış olabilir), checkpoint eğitim durumunu (`trainer_state.json`) taşımıyorsa, şablon devamı desteklemiyorsa ya da sınıra ulaşıldıysa devam açılmaz ve nedeni kaynak işin sayfasında yazar. Worker kapanışı (`orphaned`) otomatik devam ettirilmez; arayüz elle devam önerir.

## İptal, devam ve yeniden deneme

### İptal

**Eğitimi iptal et** düğmesi eğitimin adını birebir yazmanızı ve bir gerekçe girmenizi ister. Sonra:

1. İş kuyruktaysa hemen `cancelled` olur (*"Kuyruktayken iptal edildi."*).
2. Koşuyorsa worker iki saniye içinde isteği görür ve konteynere SIGTERM gönderir. Betik bayrağı bir sonraki adımda okur, eğitimi durdurur, bir **iptal checkpoint’i** yazar ve 3 koduyla çıkar.
3. Konteyner `JOB_CONTAINER_STOP_GRACE_SECONDS` (varsayılan 120 saniye) içinde çıkmazsa zorla sonlandırılır. İş yine `cancelled` olur; mesaj iptal checkpoint'inin yazılmamış olabileceğini ve son yüklenen checkpoint'in geçerli olduğunu söyler. Süreç iptal sırasında kendi hatasıyla çökerse (3 dışında bir çıkış kodu) iş `failed` olur ve mesaj çöküşün iptal sırasında olduğunu yazar. İptal istenmiş iş OOM ile bitse de küçültülerek yeniden denenmez.

İptal edilen koşuya da saklama politikası uygulanır; checkpoint'ler kalır ve devam edilebilir.

### Eğitimi silme

Bitmiş (iptal edilmiş, başarısız ya da tamamlanmış) bir eğitimi projede `training:delete` yetkisi olan silebilir (**Bakımcı**, **Sahip** ya da yönetici). Eğitimin sayfasındaki **Eğitimi sil** düğmesi (yalnızca bu yetkiyle görünür) adını birebir yazmanızı ister. Eğitimin koşuları, metrikleri, logları, checkpoint'leri ve depodaki dosyaları (`runs/<koşu>/`) kalıcı olarak silinir; bu eğitim için açılmış ve başka kullanımı olmayan model kaydı da gider. Veri seti silinmez. Silme denetim kaydına `training_job.delete` olarak yazılır.

Soy ağacı korunur, bu yüzden şunlar silinmez:

- bekleyen ya da koşan eğitim (`job_active`): önce iptal edin;
- bir taramanın denemesi (`job_in_sweep`): taramayla birlikte yönetilir;
- model versiyonu üretmiş eğitim (`job_has_model_versions`): önce versiyonlarını silin (bkz. [Versiyonu silme](/app/docs/modeller#versiyonu-silme));
- checkpoint'i değerlendirmede kullanılmış eğitim (`job_has_evaluations`).

> **İpucu:** Bir veri seti, onu kullanan bir eğitim varken silinemez. Bozuk bir eğitimi sildikten sonra veri setini de silip doğru eşlemeyle yeniden içe aktarabilirsiniz.

### Checkpoint'ten devam

**Checkpoint’ten devam et** düğmesi bağlantısı kopan (`orphaned`), iptal edilen ve devam önerilen nedenle başarısız olan (`disk_full`; süre sınırı ya da yürütücü hatasıyla `infrastructure`) işlerde görünür. Bir eğitimi duraklatmak için iptal edin: eğitim checkpoint yazarak durur, sonra bu düğmeyle sürdürülür. Koşunun silinmemiş en son checkpoint'inden başlayan **yeni bir iş** açar (adı `… (resume @adım)`, etiketi `resumed`; zincirde ad uzamaz, yalnızca son adım yazar); API üzerinden belirli bir checkpoint de seçilebilir. Optimizer durumu ve adım sayacı checkpoint'ten geri yüklenir. Kaynak iş hâlâ kuyrukta ya da koşuyorsa devam açılmaz; aynı checkpoint'ten zaten bekleyen bir devam işi varsa ikincisi açılmaz. Bağlantısı kopan işler için [Altyapı](/app/infrastructure) sayfasındaki **Bağlantısı kopan job’lar** listesinde **Devam ettir** düğmesi de vardır.

Devam ile **Önceki bir versiyondan başla** farklıdır: ikincisinde yalnızca ağırlıklar alınır, optimizer sıfırdan kurulur ve adım sayacı 0'dan başlar. İkisi aynı işte birlikte istenemez.

### OOM sonrası otomatik düşürme

Çıkış kodu 2 (OOM) olan bir iş için platform **bir kez** küçültülmüş yapılandırmayla yeni bir iş açar (adı `… (auto-downscaled)`, etiketi `auto-downscaled`) ve kuyruğa alır:

```text
per_device_batch_size > 1 ise:  yeni batch = batch // 2
                                gradient_accumulation_steps × (batch // yeni batch), en fazla 64
                                → etkin batch çoğunlukla korunur (tek sayılı batch'te ya da 64 sınırında küçülür)
batch zaten 1 ise:              max_seq_length × 0.75, 8'in katına aşağı yuvarlanır, en az 128
                                (yalnızca max_seq_length ≥ 256 ise)
ikisi de mümkün değilse:        yeniden deneme yapılmaz
```

Bellek **model yüklenirken** (ilk adımdan önce) yetmediyse yukarıdaki kural uygulanmaz: batch ve dizi uzunluğu yüklemeyi küçültmez. Bu durumda yeniden deneme yalnızca quantization açılarak yapılır: `quantization` `none` ise `4bit-nf4` olur, diğer ayarlar korunur. Model zaten quantize edilmişse, şablonda quantization alanı yoksa ya da makine 4-bit'i (bitsandbytes) desteklemiyorsa yeniden deneme açılmaz. Ayrıntı: [Eğitim parametreleri](/app/docs/egitim-parametreleri).

Yeniden deneme kaynak işin başlangıç noktasını korur (aynı checkpoint ya da aynı versiyonun ağırlıkları). Yeniden denemenin kendisi OOM'a düşerse ikinci bir deneme yapılmaz. Koşu sayfasında **Otomatik düşürme uygulandı** rozeti görünür; koşu raporu da istediğiniz değil, sığan ayarlarla eğitildiğini yazar.

> **Dikkat:** `max_seq_length` küçültülürse uzun örnekler daha erken kesilir; sonuç sizin tasarladığınız eğitim değildir. Bellek sorununu kalıcı çözmek için [Donanım, bellek ve kapasite](/app/docs/donanim) bölümündeki tahmin ve önerilerle yapılandırmayı baştan doğru kurun.

## Başarısızlık metinleri ve en sık hatalar

Her başarısız işin yanında kararlı bir **özet kodu** ve ayrı bir **Ham çıktı** bloğu gösterilir: özet arayüz dilinde kurulur, konteyner ve betik çıktısı olduğu gibi (çevrilmeden) gösterilir (`services/failure_text.py`). En sık görülenler:

| Ekranda | Ne demek | Ne yapmalı |
|---|---|---|
| GPU belleği yetmedi (OOM) | Model ya da batch belleğe sığmadı | Otomatik düşürme işini bekleyin ya da batch, `max_seq_length`, quantization'ı düşürün |
| Eğitim betiği bir veri hatası bildirdi | Boş bölüm, tek sınıf, yanlış format gibi | Ham çıktıdaki cümleyi okuyun; veri setini ve split'i düzeltin |
| Konteyner çalışma zamanı hatasıyla sonlandı | Betik bir istisnayla düştü | Ham çıktıdaki yığın izine ve **Loglar** sekmesine bakın |
| Eğitim konteyneri başlatılamadı | İmaj yok, Docker'a erişilemiyor, ağ yok, bellek kapısı, oturum payı | Ham çıktıdaki nedeni izleyin; imajı derleyin ya da açık oturumu durdurun |
| İş bir altyapı hatası nedeniyle tamamlanamadı | Örneğin işe özel S3 kimliği alınamadı | MinIO'nun ve worker'ın durumuna bakın |
| Eğitim … saatlik süre sınırını aştı ve durduruldu | `TRAINING_JOB_TIMEOUT_HOURS` doldu | Son checkpoint'ten devam edin ya da süre sınırını yükseltin |
| Worker'ın kalp atışı kesildi | Worker düştü, makine uyudu, ağ koptu | Worker'ı başlatın; **Checkpoint’ten devam et** |
| Eğitimi yürüten worker yoktu; sahipsiz kalan eğitim durduruldu | Worker zorla öldü ya da makine yeniden başladı; konteyner kirasız kaldı | Son checkpoint'ten devam edin |
| Eğitim tamamlandı ancak son işlem adımları başarısız oldu | Eğitim bitti; örneğin versiyon ya da repro paketi yazılamadı | Mesajdaki adım adına bakın; checkpoint'ler yerindedir |
| İş, kuyruk kaydını ikinci kez kaybetti | Redis ya da GPU worker'ı işi almıyor | Redis'i ve GPU worker'ını kontrol edip işi yeniden başlatın |

Mac'te sık görülen bir ön-uçuş hatası `bitsandbytes_unavailable`'dır; **Uygula** ile bf16 LoRA'ya geçin. Yanlış kurulumlar (Mac'te worker'ın konteynerde koşması, Linux'ta Docker soketine erişilememesi) worker açılışında log'a yazılır; ilk iş beklenmeden fark edilsin diye. Diğer sorunlar için [SSS ve sorun giderme](/app/docs/sss).

## Metrikler neden backend'de hesaplanır

Değerlendirme konteyneri yalnızca tahmin üretir (`predictions.jsonl`); F1, PR-AUC, kalibrasyon, WER/CER, recall@k gibi puanlar backend'de `app/services/metrics_compute.py` içinde hesaplanır (ADR-0006). Gerekçeler:

- **Tek tanım:** Aynı metrik her görev ve her model için aynı koddan gelir; konteyner başına ayrı uygulama sessiz tutarsızlık üretirdi.
- **Test edilebilirlik:** Saf fonksiyonlardır, GPU ve konteyner olmadan test edilir.
- **Yeniden puanlama:** Eşik değiştiğinde ya da yeni bir metrik eklendiğinde model yeniden çalıştırılmaz; kayıtlı tahminler yeniden puanlanır.
- **Alan kuralları:** Proje alanına özgü kurallar (örneğin siber güvenlikte accuracy'nin gizlenmesi) tek yerde uygulanır.

Eğitim sırasında da bazı metrikler gerekir (örneğin ASR'de adım başına WER). Bunun için aynı dosya `training/common/metrics.py`'ye kopyalanır ve iki kopyanın aynı kaldığını bir test denetler. Eğitim sırasında grafiğe düşen `eval/` değerleri bir izleme aracıdır; bir modeli karşılaştırırken esas alınacak sayılar [Değerlendirme](/app/docs/degerlendirme) bölümündeki koşulardan gelir.

## Kontrol listesi

- **Özet ve ön-uçuş** panelinde engelleyen bulgu yok; uyarıları okudunuz.
- Tokenizasyon önizlemesini onayladınız (zorunlu şablonlarda).
- Model versiyonu istiyorsanız **Üretilecek model adı** dolu.
- **Arkada gerçekte ne çalışıyor** panelinde imaj, ağ ve token satırları beklediğiniz gibi.
- Önünüzde iş varsa sıra bekleyeceğinizi biliyorsunuz (GPU eşzamanlılığı 1; çok yuvada işiniz bellek bütçesine sığdığında başlar).
- Koşarken **Metrikler**, **Loglar** ve tepe VRAM'i izleyin; iptal gerekirse checkpoint yazılacağını bilin.
- Bittiğinde **Kanıt** ve **Rapor** sekmelerinden tekrarlanabilirlik hükmüne ve tahmin–ölçüm sapmasına bakın.
