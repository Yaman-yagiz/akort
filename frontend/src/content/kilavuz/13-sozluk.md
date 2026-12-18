# Sözlük

Bu bölüm, platformda ve kılavuzun diğer bölümlerinde karşılaşacağınız terimleri kısa tanımlarla toplar: genel makine öğrenmesi kavramları, büyük dil modelleri (LLM), RAG ve Akort'a özgü kavramlar. Her terimin yanında İngilizcesi ya da kısaltması, platformda nerede karşınıza çıktığı ve ayrıntılı anlatımın bulunduğu bölüm yer alır.

Terimler Türkçe alfabe sırasındadır. Türkçede olmayan Q ve W harfleri Latin alfabesindeki yerlerine konmuştur. "Bkz." ile başlayan satırlar aynı kavramın başka bir adla anlatıldığı yeri gösterir.

> **İpucu:** Kılavuzun üstündeki arama kutusu bütün bölümlerde arar. Bir terimi burada bulamazsanız İngilizcesiyle de deneyin: arayüzdeki alan adlarının çoğu İngilizcedir (`learning_rate`, `max_seq_length` gibi).

## A

**Accuracy** (doğruluk) — Doğru tahminlerin toplam örneğe oranı: `accuracy = doğru / toplam`. Sınıflar dengesizse yanıltır: örneklerin %99'u "normal" olan bir veride her şeye "normal" diyen model %99 alır. Platformda sınıflandırma değerlendirmelerinde raporlanır; azınlık sınıfı %1'in altındaysa veri doğrulaması uyarır ve *Siber güvenlik* alanındaki projelerde PR-AUC ile sabit TPR'de FPR öne çıkar. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**AdamW** — Adam optimizer'ının ağırlık azaltmayı gradyandan ayrı uygulayan sürümü; LLM ince ayarında yaygın standarttır. Her parametre için gradyanın ve karesinin hareketli ortalamasını tutar; fp32'de bu, parametre başına yaklaşık 8 bayt ek bellek demektir. Platformda **Optimizer** (`optim`) alanında `adamw_torch`, `adamw_8bit` ve `paged_adamw_8bit` olarak bulunur. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Adaptör** (adapter) — Taban modelin ağırlıklarına dokunmadan eklenen küçük, eğitilebilir katmanlar; LoRA'nın ürettiği şey. LoRA kullanan şablonların checkpoint'i bir adaptördür; **Yalnızca adapter** dışa aktarım hedefi onu `adapter_config.json` dosyasıyla birlikte paketler. Adaptör yalnızca eğitildiği taban modelin üzerine yüklenebilir. Bkz. [Modeller ve yayın](/app/docs/modeller).

**Ağırlık azaltma** (weight decay) — Her adımda ağırlıkları sıfıra doğru küçük bir oranda çeken düzenlileştirme: `w ← w − lr × weight_decay × w`. Büyük ağırlıkları cezalandırarak aşırı öğrenmeyi azaltır. Platformda **Ağırlık azaltma** (`weight_decay`) alanı; varsayılan 0.0, aralık 0–1. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Akıl yürütme** (reasoning) — Bazı modellerin (Qwen3, DeepSeek-R1 gibi) yanıttan önce ayrı bir "düşünce" metni üretmesi. Çıkarım oturumunda **Düşünce ayrıştırıcı** (`reasoning_parser`) bu metni yanıttan ayırır; sohbette **Düşünce** başlığıyla ayrı gösterilir. Düşünce de üretilen token'lara dahildir ve **En fazla token** sınırından pay alır. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Aktivasyon** (activation) — Her katmanın ileri geçişte ürettiği ara çıktılar; geri yayılımda gradyan hesabı için bellekte tutulur. Payı batch boyutu ve dizi uzunluğuyla büyür. Ön-uçuş kontrolündeki **VRAM dağılımı**'nda **Aktivasyon** kalemi olarak görünür; **Gradyan checkpoint** bu payı küçültür. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**Alan** (proje alanı, domain) — Proje oluştururken seçilen *Siber güvenlik*, *Sağlık* ya da *Genel*. Değerlendirmede hangi metriklerin öne çıkacağını ve hangi uyarıların gösterileceğini belirler; örneğin *Sağlık* alanında sınıflandırma değerlendirmelerinde kalibrasyon her zaman hesaplanır. Bkz. [Başlarken](/app/docs/baslangic).

**Altın örnek** (golden example) — Etiketlemede doğru cevabı önceden bilinen görev. Kuyruğa sıradan görevlerden ayırt edilemeyecek biçimde karışır; isabet oranı etiketleyicinin dikkatini ya da yönergenin belirsizliğini ölçer. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Anahtar kelime araması** (keyword search) — Sorgudaki kelimeleri belgede birebir arayan getirme yöntemi. Platformda Retrieval değerlendirmesindeki **Arama stratejisi** seçeneklerinden biridir; PostgreSQL tam metin aramasıyla (`ts_rank_cd`) ve Türkçe harf katlamasıyla çalışır. Kimlik ve kod sorgularında (ör. `CVE-2024-3094`) iyi sonuç verir, eş anlamlı kelimelerde zayıf kalır. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**API token'ı** (API token) — Betiklerin ve CI hatlarının platforma parolasız erişmesi için kapsamı sınırlı, süreli anahtar; `akt_` ile başlar. **Ayarlar → API tokenları** panelinde oluşturulur, yalnızca bir kez gösterilir, en fazla 365 gün geçerlidir. Kapsamları `read`, `datasets:write`, `training:write`, `models:write`; token hiçbir zaman yönetici yetkisi taşımaz. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**Araç çağrısı** (tool calling, function calling) — Modelin bir yanıt yerine yapılandırılmış bir "şu aracı şu argümanlarla çağır" isteği üretmesi. Çıkarım oturumunda **Araç çağrısı ayrıştırıcı** bu çıktıyı OpenAI biçimine çevirir; **Otomatik araç seçimi** açıksa model tanımlı aracı kendisi çağırabilir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Aşırı öğrenme** (overfitting) — Modelin eğitim verisini ezberleyip yeni veride kötüleşmesi. Belirtisi: eğitim kaybı düşmeye devam ederken doğrulama kaybının yükselmesi. Erken durdurma, ağırlık azaltma, dropout, daha az epoch ve daha çok veri başlıca çarelerdir. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

## B

**Bağlam penceresi** (context window) — Modelin tek seferde görebildiği en fazla token: sistem istemi, konuşmanın tamamı ve üretilecek yanıt buna sığmalıdır. Çıkarım oturumunda **Bağlam uzunluğu (token)** (`max_model_len`, varsayılan hazır ayarda 4096) ile, eğitimde **Azami dizi uzunluğu (token)** (`max_seq_length`, SFT'de varsayılan 1024, aralık 128–32768) ile belirlenir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Bağlantı koptu** (orphaned) — Eğitimi yürüten worker'dan 90 saniye kalp atışı gelmediğinde işin aldığı durum. İş kaybolmaz: koşu sayfasındaki **Checkpoint’ten devam et** ya da [Altyapı](/app/infrastructure) sayfasındaki **Devam ettir** ile son checkpoint'ten sürdürülür. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Baseline** (karşılaştırma tabanı) — Bir sonucun karşılaştırıldığı referans. Değerlendirme başlatırken **Çoğunluk sınıfı**, **Rastgele**, **Önceki versiyon** ya da **Yok** seçilir; ilk ikisi yalnızca sınıflandırmada hesaplanır. Baseline'sız bir sayı "iyi mi kötü mü" sorusunu yanıtlamaz. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Batch** (batch size) — Bir ileri/geri geçişte birlikte işlenen örnek sayısı. Platformda **Cihaz başına batch** (`per_device_batch_size`, varsayılan 1, aralık 1–8); etkin batch `per_device_batch_size × gradient_accumulation_steps` formülüyle hesaplanır (varsayılanla 1 × 8 = 8). Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Bellek payı** (`gpu_memory_utilization`) — vLLM motorunun bir çıkarım oturumu için ayırdığı GPU belleği oranı (ağırlıklar + KV cache). Oturum açık kaldıkça bu payı tutar ve sonraki işler o kadar az bellekle başlar; bir işe en az %15 kalmalıdır. Oturumların toplam payı birleşik bellekte %50'yi aşamaz; bellek defteri açıksa (DGX Spark profilinin varsayılanı) bu dış sınır %80'dir ve asıl sınırı defterin bütçesi koyar. Mac'teki transformers motorunda pay uygulanmaz. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**bf16 / fp16** (bfloat16, float16) — 16 bitlik kayan noktalı sayı biçimleri. bf16, fp32 ile aynı üs aralığını korur ve taşma riski düşüktür; fp16 daha hassastır ama dar aralıklıdır. Platformda **bf16 hesaplama** (`bf16`) varsayılan açıktır; birleştirilmiş dışa aktarım `bfloat16` ya da `float16` yazar. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**Bi-encoder** — Sorguyu ve belgeyi ayrı ayrı vektöre çeviren model; benzerlik iki vektör arasında ölçülür. Belge vektörleri önceden hesaplanabildiği için hızlıdır; RAG'in ilk getirme adımı budur. Platformda gömme modelleri bi-encoder'dır ve `embedding-finetune` şablonuyla eğitilir. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Birincil metrik** (primary metric) — Bir koşunun, versiyonun ya da değerlendirme setinin "esas" kabul edilen metriği ve yönü (düşük mü iyi, yüksek mi). Sunucu belirler; arayüzde **Birincil** rozetiyle işaretlenir. Değerlendirme setinde sınıflandırma için `f1_macro`, diğer görevlerde `eval_loss` varsayılandır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Birleşik bellek** (unified memory) — CPU ile GPU'nun aynı fiziksel belleği paylaşması (Apple Silicon, DGX Spark). Eğitim, çıkarım oturumu ve işletim sistemi aynı havuzdan beslenir; taşma bir Python OOM hatası yerine makinenin kilitlenmesiyle sonuçlanabilir. Platform bu yüzden oturum paylarını sınırlar ve DGX Spark'ta konteyner işlerini ancak ortak bellek bütçesine sığdıklarında başlatır (bellek defteri). Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**bitsandbytes** — 4-bit ve 8-bit quantization ile 8-bit optimizer'ları sağlayan kütüphane; CUDA (ve ROCm) çekirdeklerine bağlıdır. Apple Silicon'da yoktur; bu yüzden Mac'te `4bit-nf4`, `8bit` ve `paged_*`/`*8bit` optimizer'lar ön-uçuşta `bitsandbytes_unavailable` ile engellenir. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**BLEU** — Üretilen metinle referans arasındaki n-gram örtüşmesine dayalı, makine çevirisinden gelen metrik. Platformda hesaplanmaz; üretken görevlerde ROUGE-L, tam eşleşme, kayıp ve isteğe bağlı yargıç puanı kullanılır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Bölme** (split) — Veri setinin eğitim (train), doğrulama (validation) ve test bölümlerine ayrılması. Varsayılan oranlar 0.8 / 0.1 / 0.1, seed 42; aynı seed ve içerik her zaman aynı bölmeyi üretir. **Etikete göre tabakala** sınıf oranlarını bölümler arasında korur. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

## C

**CER** (character error rate, karakter hata oranı) — Konuşma tanımada düzenleme mesafesinin referanstaki karakter sayısına oranı. Platform ham (`cer_raw`) ve normalize (`cer_normalized`) iki değer raporlar; normalizasyonda Türkçe kurallar varsayılan açıktır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Chat template** (sohbet şablonu) — Sistem/kullanıcı/asistan mesajlarını modelin eğitimde gördüğü özel token'larla tek bir metne çeviren kalıp. Yanlış şablon, modelin sohbet biçimini bozar. Platformda **Sohbet şablonu kaynağı** (`chat_template_source`: `base_model`, `custom`); sonucu tokenizasyon önizlemesinde **Uygulanmış template** olarak görürsünüz. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Checkpoint** — Eğitimin belirli bir adımında kaydedilen ağırlıklar (ve devam için gereken optimizer durumu). Platformda **Checkpoint aralığı (adım)** (`save_every_n_steps`, varsayılan 100) ile yazılır; koşu sayfasının **Checkpoint’ler** sekmesinde **En iyi** ve **Korumalı** rozetleriyle listelenir. Model versiyonu bir checkpoint'ten oluşturulur. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Cohen kappa** — İki puanlayıcının uyumunu şansa göre düzelten ölçü. Platformda LLM yargıcının insan referans kümesiyle uyumunu ölçer; sıralı ölçekte ağırlıklı hesaplanır. Pratik taban 0.60, kritik alanlarda 0.85 kabul edilir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Compute sağlayıcı** (compute provider) — İş konteynerlerini başlatan katman; kurulumda `COMPUTE_PROVIDER` ile seçilir. `local-docker` (NVIDIA, işler Docker konteynerinde), `local-process` (Apple Silicon, işler host'ta süreç olarak) ve `mock` (DEMO: gerçek eğitim yok). Hangisinin etkin olduğu **Ayarlar → Sistem**'de görünür. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Cross-encoder** — Sorgu ile belgeyi tek girdi olarak birlikte okuyup bir ilgililik puanı üreten model. Bi-encoder'dan yavaş ama daha isabetlidir; bu yüzden yalnızca ilk getirmenin bulduğu adayları yeniden sıralamak için kullanılır. Platformda `cross-encoder-rerank` şablonuyla eğitilir. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

## Ç

**Çıkarım** (inference) — Eğitilmiş bir modeli yeni girdiler üzerinde çalıştırıp çıktı almak; eğitimin tersine ağırlıklar değişmez. Platformda **Çıkarım** sayfası ([Çıkarım](/app/inference)) bunun geliştirme amaçlı yeridir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Çıkarım oturumu** (inference session) — Bir taban modeli ya da model versiyonunu süreli olarak açan geliştirme ortamı: sohbet, kapasite ölçümü, OpenAI uyumlu uç ve rapor. NVIDIA'da vLLM, Mac'te transformers motoruyla çalışır; DEMO kurulumda açılamaz. Durumlar: Kuyrukta → Yükleniyor → Hazır → Duruyor → Durduruldu / Başarısız. Kurumlara sürekli hizmet veren bir servis değildir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Çift quantization** (double quantization) — 4-bit quantization'da her blok için tutulan ölçek sabitlerinin de quantize edilmesi; QLoRA makalesine göre parametre başına yaklaşık 0,4 bit kazandırır. Platformda **Çift quantization** (`bnb_4bit_use_double_quant`) varsayılan açıktır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

## D

**Datasheet** — Veri setinin ölçülen ve beyan edilen bilgilerini yan yana tutan belge (Gebru ve ark., *Datasheets for Datasets*). Beyan kısmında 14 soru vardır, 10'u zorunludur; anlamsız bir soru gerekçesiyle **Uygulanmaz** işaretlenir. Eksik datasheet, o veriyle eğitilen modelin uyum dosyasında eksik madde olarak görünür. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Değerlendirme seti** (evaluation suite) — Bir ölçümün tanımı: veri seti versiyonu, görev tipi, ölçülen bölüm ve metrik ayarları. Modeller değişir, set sabit kalır; ayarlardan hesaplanan **set sürümü** parmak izi farklı ölçümlerin yanlışlıkla karşılaştırılmasını önler. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**DEMO** (mock) — `mock` compute sağlayıcısıyla üretilmiş kayıtların rozeti. Bu kurulumda gerçek eğitim yapılmaz; daha önce kaydedilmiş gerçek bir koşunun olay akışı hızlandırılarak oynatılır. DEMO versiyonlar terfi edilemez, dışa aktarılamaz, Hub'a yayınlanamaz ve başka bir eğitimin başlangıç noktası olamaz; DEMO kurulumda değerlendirme ve çıkarım oturumu da açılmaz. Bkz. [Başlarken](/app/docs/baslangic).

**Denetim kaydı** (audit log) — Kim, neyi, ne zaman, hangi sonuçla yaptı kaydı; değiştirilemez. Başarısız girişler, rol ve gizlilik değişiklikleri, indirme bağlantıları, zorlamalı terfiler ve yıkıcı işlemler yazılır. Yönetici ve güvenlik denetçisinin gördüğü [Denetim Kayıtları](/app/audit) sayfasından JSONL/CSV olarak dışa aktarılır; reddedilen her yetki isteği `permission.denied` olarak yazılır. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**Devam eğitimi** (continued pretraining) — Bir modeli etiketsiz ham metinle, sohbet şablonu olmadan, bir alanın dilini öğrenmesi için eğitmeye devam etmek. Platformda `llm-continued-pretrain` şablonu `raw-text` formatıyla çalışır ve tüm token'lar kayba girer. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**Devam ettirme** (resume) — Yarıda kalan bir eğitimi checkpoint'teki ağırlık, optimizer, zamanlayıcı ve adım sayacıyla aynen sürdürmek; aynı şablonu ister. Önceki bir versiyondan başlamaktan (zincirleme) farklıdır. Platformda **Checkpoint’ten devam et**. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Dışa aktarım** (export) — Model versiyonunu platform dışında kullanılacak biçime çevirmek: **Yalnızca adapter**, **Birleştirilmiş safetensors**, **GGUF (llama.cpp)**, **vLLM’e hazır**, **Ollama Modelfile**, **Paketli arşiv (zip)** ve **Hugging Face Hub**. Her biri ayrı bir iştir ve [Dışa Aktarımlar](/app/exports) sayfasında izlenir. Bkz. [Modeller ve yayın](/app/docs/modeller).

**Disk eşiği** — Veri diskinin doluluk sınırı (varsayılan %85). Aşılınca yeni işler ve yüklemeler `disk_threshold_exceeded` ile reddedilir; çalışan iş kesilmez. Durum [Altyapı](/app/infrastructure) sayfasındaki disk kartında görünür. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**Doğrulama** — Platformda üç ayrı anlamı vardır: (1) veri seti versiyonunun biçim ve içerik denetimi (**Doğrulamayı başlat**, sonuç **Hazır** ya da **Geçersiz**); (2) eğitim sırasında periyodik ölçümün yapıldığı doğrulama bölümü (validation split); (3) model versiyonunun **Doğrulandı** durumu. Doğrulama bölümü erken durdurma ve en iyi checkpoint seçimi için kullanıldığından nihai ölçüm test bölümünde yapılır. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Doğrulanmış model** (verified) — Katalogdaki bir modelin belirli bir GPU'da gerçekten koşmuş olması. Rozet makineye bağlıdır: Mac'te doğrulanan model başka bir GPU için doğrulanmış sayılmaz. Eğitim formunda **Yalnızca doğrulanmış modeller** filtresi; doğrulanmamış modelde ön-uçuş `model_not_verified` uyarısı verir. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**DPO** (Direct Preference Optimization) — Tercih çiftlerinden (seçilen/reddedilen yanıt) öğrenen, bir referans modele göre göreli olasılığı artıran yöntem. Platformda `llm-orpo-lora` şablonunun **Yöntem** (`method`) seçeneklerinden biridir; **Beta (tercih ağırlığı)** referanstan ne kadar uzaklaşılabileceğini ayarlar. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Dropout** — Eğitimde rastgele seçilen bağlantıları geçici olarak sıfırlayan düzenlileştirme. Platformda **LoRA dropout** (`lora_dropout`, aralık 0–0.5). Boş bırakılırsa Unsloth'ta 0, Hugging Face'te 0.05 olur; Unsloth'un hızlı LoRA yolu yalnızca dropout 0 iken kullanılır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Duyarlılık** (recall) — Gerçek pozitiflerin ne kadarının yakalandığı: `TP / (TP + FN)`. Kaçırmanın pahalı olduğu işlerde (saldırı, hastalık tespiti) öne çıkar. Değerlendirme raporunda sınıf bazında gösterilir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Düzenlileştirme** (regularization) — Modelin ezberlemesini sınırlayan teknikler toplamı. Platformda karşılıkları: ağırlık azaltma, dropout, erken durdurma, etiket yumuşatma (`label_smoothing`), NEFTune gürültüsü ve tablo şablonunda L2 düzenlileştirme (`reg_lambda`). Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

## E

**Eğitim arka ucu** (`training_backend`) — LLM eğitimini koşturan kütüphane: `auto`, `hf` (Transformers + PEFT) ya da `unsloth`. `auto`, NVIDIA düğümünde Unsloth imajı hazırsa ve yapılandırma uygunsa Unsloth'u, değilse Hugging Face'i seçer; Mac'te her zaman Hugging Face'tir. Üretilen adaptör iki yolda da aynıdır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Embedding** — Bkz. **Gömme**.

**EOS ve PAD token** — EOS (end of sequence) modele "burada dur" demeyi öğreten özel token'dır; PAD, farklı uzunluktaki dizileri aynı boya getiren dolgu token'ıdır ve kayba girmez. Platformda **EOS token** (`eos_token`), **Dolgu (pad) token** (`pad_token`) ve **Dolgu yönü** (`padding_side`, varsayılan `right`); değerleri tokenizasyon önizlemesinde görünür. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Epoch** — Eğitim bölümünün baştan sona bir kez gezilmesi. Platformda **Epoch sayısı** (`num_epochs`, ortak varsayılan 3, aralık 0.1–20; tercih şablonunda 1); **Azami adım sayısı** (`max_steps`) verilirse epoch sayısı yok sayılır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Erken durdurma** (early stopping) — Doğrulama metriği belirli sayıda ölçüm boyunca iyileşmezse eğitimi durdurmak. Platformda **Erken durdurma sabrı** (`early_stopping_patience`, 0 = kapalı); periyodik değerlendirme ve dolu bir validation bölümü gerektirir, yoksa iş kuyruğa alınmaz. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Eşleştirilmiş fark** (paired difference) — Aynı örneklerde ölçülmüş iki sonucun örnek örnek hesaplanan farkı. Platform örnekleri birlikte yeniden örnekler (eşleştirilmiş bootstrap) ve kazananı yalnızca farkın %95 aralığı sıfırı içermediğinde söyler. Zor bir örnek iki model için de zor olduğundan bu aralık, iki ayrı aralığın düşündürdüğünden daha dardır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Eşzamanlı dizi** (`max_num_seqs`) — vLLM motorunun aynı anda işlediği en fazla istek. Artırmak toplam verimi yükseltir ama her dizi KV cache'ten pay alır. Varsayılan hazır ayarda 8; transformers motorunda istekler zaten sırayla işlenir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Etiketleme** (labeling) — Ham veriden etiketli veri üretmek. [Etiketleme](/app/labeling) sayfasında metin sınıflandırma ve transcript düzeltme görevleri yapılır; çıktı yeni ve değiştirilemez bir veri seti versiyonudur. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

## F

**F1 skoru** — Kesinlik ve duyarlılığın harmonik ortalaması: `F1 = 2 × P × R / (P + R)`. *Makro* F1 sınıf başına F1'lerin düz ortalamasıdır ve nadir sınıfı da eşit sayar; *mikro* tüm tahminleri birlikte sayar; *ağırlıklı* sınıf büyüklüğüyle ağırlıklandırır. Sınıflandırma setlerinde birincil metrik `f1_macro`'dur. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**FLOP** (floating point operation) — Kayan noktalı işlem sayısı; bir eğitimin hesaplama miktarının ölçüsü. Koşu sayfasının **Rapor** sekmesindeki **Toplam FLOP** değeri eğitim kütüphanesinin kendi sayacından (`train/total_flos`) gelir; enerjinin ölçülemediği makinede uyum dosyası bu değere dayanır. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Format** (veri formatı) — Veri seti satırlarının yapısı: `text-classification`, `instruction`, `messages`, `sharegpt`, `preference`, `raw-text`, `embedding-triplet`, `rerank-pair`, `tabular`, `token-classification`, `asr-manifest`, `audio-classification`, `image-classification`. Hangi şablonları kullanabileceğinizi format belirler; eğitim formu yalnızca uyumlu veri setlerini listeler. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**fp8** — 8 bitlik kayan noktalı sayı biçimi. Platformda en çok vLLM'in **KV cache tipi** seçeneği olarak görünür: token başına önbellek belleğini yarıya indirir, doğruluk biraz düşebilir. FP8 hesaplama Ada ve sonrası NVIDIA GPU'ları ister. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

## G

**Gated model** (kapalı depo) — Hugging Face'te indirmek için lisans koşullarının kabul edilmesi ve çoğu zaman depo sahibinin onayı gereken model (ör. Meta Llama). Platform, böyle bir modelle eğitim ya da oturum başlatmadan önce tanımlı indirme token'ının depoya erişip erişemediğini sınar; erişemiyorsa işi kuyruğa almadan `gated_repo_access_denied` ile reddeder. Bkz. [SSS ve sorun giderme](/app/docs/sss).

**Gecikme** (latency) — Bir isteğin yanıtlanma süresi. Değerlendirme raporu ortalama, p50, p95, p99, en yüksek ve saniyedeki örnek sayısını yazar; terfi penceresi aday ile yayındaki versiyonun gecikme farkını da gösterir. p95, isteklerin %95'inin bu sürenin altında kaldığı değerdir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**GGUF** — llama.cpp ve Ollama'nın kullandığı tek dosyalık model biçimi. Platformda **GGUF (llama.cpp)** dışa aktarım hedefi `F16`, `Q8_0`, `Q5_K_M`, `Q4_K_M` seçenekleriyle üretir; yalnızca metin üreten (causal LM) modeller içindir. GGUF ile eğitim yapılmaz; eğitimden sonra üretilir. Bkz. [Modeller ve yayın](/app/docs/modeller).

**Gold set** — Projede "altın standart" olarak işaretlenen değerlendirme seti; bir projede en fazla bir tane olur. Terfi kapısı adayı ve yayındaki versiyonu bu sette karşılaştırır. Retrieval sayfasında sorgu kümeleri de "gold set" olarak anılır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Gömme** (embedding) — Bir metni anlamını taşıyan sabit uzunlukta bir sayı vektörüne çevirmek ya da bu vektörün kendisi. Anlamca yakın metinlerin vektörleri birbirine yakındır. Platformda RAG indeksleri **Gömme modeli** ile üretilir; kendi gömme modelinizi `embedding-finetune` şablonu ve `embedding-triplet` verisiyle eğitebilirsiniz. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Görev tipi** (task type) — Bir modelin ne yaptığının sınıfı: `llm-sft`, `llm-preference`, `llm-pretrain`, `text-classification`, `token-classification`, `embedding`, `reranking`, `asr`, `audio-classification`, `image-classification`, `tabular-classification`. Hangi metriklerin hesaplanacağını ve hangi değerlendirmenin koşulabileceğini belirler. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**Gradyan** (gradient) — Kaybın her ağırlığa göre türevi: ağırlığı hangi yönde ve ne kadar değiştirirsek kaybın en hızlı azalacağını söyler. Optimizer her adımda ağırlıkları gradyanın tersi yönünde, öğrenme oranıyla ölçeklenmiş bir miktar kaydırır. VRAM dağılımında **Gradyan** kalemi olarak görünür. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Gradyan biriktirme** (gradient accumulation) — Birkaç küçük batch'in gradyanlarını toplayıp tek bir optimizer adımı atmak; büyük batch'in etkisini az bellekle verir. Platformda **Gradyan biriktirme adımı** (`gradient_accumulation_steps`, varsayılan 8, aralık 1–64). Adım tabanlı ayarlar optimizer adımını sayar. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Gradyan checkpoint** (gradient checkpointing) — Aktivasyonların bir kısmını saklamak yerine geri geçişte yeniden hesaplamak; belleği belirgin azaltır, eğitimi yavaşlatır. Platformda **Gradyan checkpoint** (`gradient_checkpointing`) varsayılan açıktır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Gradyan kırpma** (gradient clipping) — Gradyan vektörünün boyu bir eşiği aşarsa onu eşiğe ölçeklemek; ani sıçramaların eğitimi bozmasını önler. Platformda **Gradyan kırpma eşiği** (`max_grad_norm`, varsayılan 1.0, en fazla 10). Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Greedy** (açgözlü çözümleme) — Her adımda en olası token'ı seçen üretim; aynı girdi her zaman aynı çıktıyı verir. Sohbette **Sıcaklık** 0 yapıldığında bu davranış elde edilir; LLM yargıcı puanlarını tekrarlanabilir olsun diye örneklemesiz üretir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Güven aralığı** (confidence interval) — Ölçülen bir değerin, veri yeniden örneklense büyük olasılıkla düşeceği aralık. Platform her metriğin yanına %95 aralığı yazar: oranlarda Wilson, diğerlerinde bootstrap yöntemiyle. Aynı örneklerde ölçülmüş iki sonuç, iki aralığın örtüşüp örtüşmediğine göre değil **eşleştirilmiş farkın** aralığına göre karşılaştırılır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

## H

**Halüsinasyon** (hallucination) — Modelin akıcı ama yanlış ya da uydurma bilgi üretmesi. Yüksek sıcaklık riski artırır. Platformda RAG yanıt üretiminin varsayılan sistem istemi modele yalnızca verilen bağlamdan yanıtlamasını, yanıt yoksa bunu söylemesini ister. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Ham çıktı** — Başarısız bir işin kartında, konteynerin ve betiğin kaydedildiği gibi duran (çevrilmeyen) çıktısı: yığın izi, betiğin bildirdiği hata, son satırlar. Özet cümle arayüz dilindedir; asıl nedeni çoğu zaman bu blok söyler. Bkz. [SSS ve sorun giderme](/app/docs/sss).

**Hazır ayar** (preset) — Çıkarım oturumunun motor ayarlarını tek seçimle dolduran şablon: **Varsayılan** ve **DGX Spark · Qwen3.6-35B-A3B NVFP4**. Ayarlar beyaz listelidir; serbest bayrak yazılamaz. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Hibrit arama** (hybrid search, RRF) — Anlamsal ve anahtar kelime aramasının sıralamalarını birleştirmek. Platformda **Hibrit (RRF)** stratejisi her sonuca her sıralamadan `1 / (60 + sıra)` puan verir ve toplar (Reciprocal Rank Fusion, k=60); puanlar değil sıralar kullanıldığı için ölçek farkı sorun olmaz. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Hiperparametre** (hyperparameter) — Eğitimden önce sizin seçtiğiniz, modelin kendisinin öğrenmediği ayarlar: öğrenme oranı, batch, epoch, LoRA rank gibi. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Hit-rate@k** — İlk k sonuçta en az bir ilgili parça bulunan sorguların oranı. Retrieval değerlendirmesinde recall@k, MRR ve nDCG ile birlikte raporlanır. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Host ajanı** (host agent) — Makinenin gerçek CPU, RAM, disk ve GPU değerlerini ölçen küçük süreç (`make agent`). Konteyner içinden yapılan ölçüm macOS'ta Docker VM'ini gösterir; ajan gerçek makineyi ölçer. Sonuç [Donanım](/app/hardware) sayfasının **Ölçülen donanım** sekmesindedir. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**Hugging Face Hub** — Model ve veri setlerinin paylaşıldığı çevrimiçi depo. Platform modelleri oradan indirir, veri setlerini [Veri Setleri](/app/datasets) sayfasındaki **İçeri aktar** ile çeker ve model versiyonlarını **Hugging Face Hub’a yayınla** ile oraya yükler; bu, ağ dışına çıkan tek dışa aktarım hedefidir. Bkz. [Modeller ve yayın](/app/docs/modeller).

## I

**Isınma oranı** (warmup) — Öğrenme oranının eğitimin başında 0'dan tepe değerine kademeli çıkarıldığı adım oranı; ilk adımlardaki büyük, gürültülü güncellemeleri yumuşatır. Platformda **Isınma oranı** (`warmup_ratio`, varsayılan 0.03, aralık 0–0.5); `constant` zamanlayıcı ısınmayı uygulamadığı için bu ikili reddedilir, `constant_with_warmup` seçilmelidir. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

## İ

**İki kişi kuralı** (two-person rule) — Bir projede terfi ve Hub yayınının, isteyenden başka birinin onayını beklemesi. Yönetici projenin **Yönetişim** penceresinden açar; açıkken düğme **Onay iste** olur ve istek [Onaylar](/app/approvals) sayfasına düşer. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**İnce ayar** (fine-tuning) — Önceden eğitilmiş bir modeli kendi verinizle küçük bir öğrenme oranıyla eğitmeye devam etmek. *Tam ince ayar* bütün ağırlıkları günceller; LoRA gibi yöntemler yalnızca küçük ek katmanları. Platformda LLM şablonları LoRA kullanır; LoRA'sız kodlayıcı şablonlarında (ör. metin sınıflandırma) tüm ağırlıklar eğitilir. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**İndeks** (RAG index) — Bir korpusun bütün parçalarının bir gömme modeliyle vektöre çevrilmiş hali. Aynı korpus birden fazla modelle indekslenebilir; karşılaştırmanın amacı budur. Durumlar: Bekliyor → Kuyrukta → Çalışıyor → Hazır / Başarısız. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**int8** (8-bit) — Ağırlıkların 8 bitlik tam sayılarla tutulması; 16 bite göre belleği yaklaşık yarıya indirir. Platformda eğitim **Quantization** alanının `8bit` seçeneğidir ve bitsandbytes ister. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**İstem** (prompt) — Modele verilen girdi metni. LLM SFT'de istem kısmı varsayılan olarak kayıptan maskelenir (**Yalnızca yanıttan öğren**); tercih verisinde `prompt` alanıdır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**İş** (job) — Platformun arka planda yürüttüğü her birim: eğitim, değerlendirme, dışa aktarım, RAG indeksleme ve değerlendirmesi, çıkarım oturumu, veri doğrulama. Her işin bir kimliği (UUID) vardır; eğitim işinin kimliği koşu sayfasının adresinde görünür. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

## J

**JSONL** (JSON Lines) — Her satırında tek bir JSON nesnesi bulunan metin dosyası; platformun ana veri biçimi. Satırlar yalnızca `\n` ile bölünür ve dosya katı UTF-8 olarak okunur; kodlama hatası satır numarasıyla raporlanır. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

## K

**Kalibrasyon** (calibration) — Modelin verdiği olasılıkların gerçek sıklıklarla ne kadar örtüştüğü: "%80 eminim" dediği tahminlerin yaklaşık %80'i doğru mu? Platform **Kalibrasyon** sekmesinde Brier skoru, beklenen kalibrasyon hatası (ECE) ve güvenilirlik diyagramı gösterir; setin `compute_calibration` ayarıyla açılır, *Sağlık* alanında her zaman hesaplanır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Kanıt** (evidence) — İki yerde geçer. Değerlendirmede her metriğin altındaki **kanıt satırı**: örnek sayısı, güven aralığı ve yöntemi, split hash'i, set sürümü ve kaynağı. Koşu sayfasındaki **Kanıt** sekmesi ise tekrarlanabilirlik hükmünü (**Tekrarlanabilir**, **En iyi çaba**, **Tekrarlanamaz**) ve ön-uçuş VRAM tahmininin (Unsloth'ta host RAM tahmininin de) ölçülen tepeyle karşılaştırmasını gösterir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Kapasite ölçümü** (benchmark) — Çıkarım oturumunda eşzamanlılık arttıkça toplam verimin nasıl değiştiğini ölçen test. Seviyeler 1'den 64'e kadar seçilir; sonuç ilk token süresi ve gecikme p50/p95, akış başına ve toplam token/sn'dir. transformers motoru istekleri sırayla işlediği için gerçek kapasite ölçümü vLLM ile yapılır. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Karışıklık matrisi** (confusion matrix) — Satırları gerçek sınıflar, sütunları tahmin edilen sınıflar olan tablo; hangi sınıfın hangisiyle karıştırıldığını gösterir. Değerlendirme raporunun **Sonuçlar** sekmesinde bir hücreye tıklayınca o hücredeki örneklere inersiniz. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Kayıp** (loss) — Modelin tahmininin hedeften ne kadar uzak olduğunu ölçen ve eğitimin küçültmeye çalıştığı sayı; dil modellerinde doğru sonraki token'ın olasılığının negatif logaritmasıdır (çapraz entropi). Platformda eğitim grafiğinde **Loss**, değerlendirmede `eval_loss` olarak görünür. Kayıp bir görev metriği değildir. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Kesinlik** (precision) — Pozitif dediklerinizin ne kadarının gerçekten pozitif olduğu: `TP / (TP + FP)`. Yanlış alarmın pahalı olduğu işlerde öne çıkar. Değerlendirme raporunda sınıf bazında gösterilir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Kimlik bilgileri** (credentials) — Platformun dış servislere erişmek için kullandığı token'lar: **Hugging Face indirme token’ı**, **Hugging Face yayın token’ı** ve **Kaggle token’ı**. **Ayarlar → Kimlik bilgileri** panelinde yönetici ve platform operatörü (`credentials:manage`) yazar; kaydedilen değer şifreli saklanır ve bir daha hiç kimseye gösterilmez. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**Klonlama** — Bir koşunun ayarlarını yeni eğitim formuna taşıyıp değiştirerek yeniden başlatmak. Başarısız koşunun kartında **Klonla ve düzelt** düğmesiyle yapılır. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Komut paleti** (command palette) — ⌘K (Windows/Linux'ta Ctrl+K) ile açılan arama kutusu: sayfalar, eylemler ve kayıtlar arasında hızlı geçiş. Bkz. [Başlarken](/app/docs/baslangic).

**Konteyner sıkılaştırma** (container hardening) — İş konteynerlerinin dar yetkiyle çalıştırılması: tüm Linux yetkileri düşürülür (`cap_drop ALL`), yetki yükseltmesi kapalıdır (`no-new-privileges`), kök dosya sistemi salt okunurdur, süreç sayısı sınırlıdır ve IPC host'la paylaşılmaz. Hub'dan gelen bir modelin konteynerde kod çalıştırması riskine karşı bir önlemdir; Mac'teki host süreçlerine uygulanamaz. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**Korpus** (corpus) — RAG için parçalara bölünmüş belge koleksiyonu. Hazır bir veri seti versiyonundan, metin alanı ve parçalama ayarlarıyla oluşturulur. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Kosinüs benzerliği** (cosine similarity) — İki vektör arasındaki açının kosinüsü: `cos = (a · b) / (|a| × |b|)`; 1 aynı yön, 0 ilgisiz demektir. Platformda vektörler pgvector'da tutulur ve sorgu ile parça arasındaki benzerlik `1 − kosinüs uzaklığı` olarak raporlanır. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Koşu** (run) — Bir eğitim işinin tek bir yürütülmesi. [Eğitimler](/app/runs) sayfasında listelenir; durumlar Kuyrukta, Hazırlanıyor, Çalışıyor, Tamamlandı, Başarısız, İptal edildi ve Bağlantı koptu'dur. **Rapor** sekmesi koşuyu tek parça Markdown **koşu raporu**nda toplar. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Kota** (quota) — Proje başına aylık GPU-saat ve depolama (GiB) sınırı; yönetici **Yönetişim → Kural ve kota**'dan tanımlar. İş oluşturulurken uygulanır: aşılmışsa yeni iş `quota_exceeded` ile reddedilir, çalışan iş kesilmez. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**KTO** (Kahneman-Tversky Optimization) — Çift yerine "istenen / istenmeyen" etiketli yanıtlardan öğrenen tercih yöntemi. Platformda `llm-orpo-lora` şablonunun **Yöntem** seçeneklerinden biridir; batch içindeki diğer örneklere dayandığı için **Cihaz başına batch** en az 2 olmalıdır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Kurtarma kodu** (recovery code) — İki adımlı doğrulamada telefonunuza erişemediğinizde kullanılan tek kullanımlık kod. MFA açılırken 10 tane bir kez gösterilir; sunucu yalnızca özetlerini saklar. Girişte **Kurtarma kodu kullan** ile girilir. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**Kuyruk** (queue) — İşlerin sırasını tutan yapı (Redis üzerinde arq). `gpu` kuyruğunun eşzamanlılığı (`GPU_WORKER_MAX_JOBS`) varsayılan kurulumda 1'dir: eğitimler, değerlendirmeler ve oturum başlatmaları tek tek koşar. DGX Spark profilinde 6 yuva vardır ve işler bellek defterinin bütçesine sığdıkça yan yana koşar. `cpu` kuyruğu veri doğrulama, RAG ve diğer hafif işleri yürütür. Kuyruk durumu [Altyapı](/app/infrastructure) sayfasında görünür. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**KV cache** — Üretim sırasında önceki token'ların dikkat anahtar ve değerlerinin saklandığı bellek; her yeni token'da yeniden hesaplanmalarını önler. Boyutu bağlam uzunluğu ve eşzamanlı istek sayısıyla büyür. Çıkarım oturumunda **KV cache tipi** (`fp8` belleği yarıya indirir); Donanım sayfasının çıkarım hesabında ayrı kalemdir. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

## L

**Lisans** (license) — Bir modeli ya da veriyi kullanma ve dağıtma koşulları. Platform taban model lisansını katalogda tutar; lisansı bilinmeyen modelin türevi Hub'a yayınlanamaz (`base_license_unknown`) ve eksik lisans uyum dosyasında eksik madde olur. Bkz. [Modeller ve yayın](/app/docs/modeller).

**LLM** (large language model, büyük dil modeli) — Büyük metin koleksiyonları üzerinde sonraki token'ı tahmin etmek üzere eğitilmiş, metin üreten model. Platformdaki LLM şablonları `llm-sft-lora`, `llm-orpo-lora` ve `llm-continued-pretrain`'dir. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**LLM-as-a-judge** — Bkz. **Yargıç model**.

**Log** — Bir işin zaman damgalı çıktı satırları. Koşu sayfasının **Loglar** sekmesi canlı akar; seviye filtresi ve log içinde arama vardır. Dışa aktarımların ayrıntısında **Son loglar**, oturumlarda **Motor çıktısı** bulunur. Bkz. [SSS ve sorun giderme](/app/docs/sss).

**Logit** — Modelin her olası token ya da sınıf için softmax'tan önce ürettiği ham puan. Çıkarım oturumunun ucu logit vermediği için oturuma karşı değerlendirmede kayıp ölçülmez. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**LoRA** (Low-Rank Adaptation) — Bir ağırlık matrisini dondurup yanına iki küçük matrisin çarpımını eklemek: `W' = W + (alpha / r) × B × A`. Yalnızca A ve B eğitilir; bellek ve disk ihtiyacı küçülür. Platformda **LoRA rank (r)** (`lora_r`, varsayılan 16, aralık 4–128), **LoRA alpha** (32, en az r kadar), **LoRA dropout** (boş: Unsloth'ta 0, Hugging Face'te 0.05) ve **Adapter katmanları** (`attention+mlp`). Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

## M

**Merge** (birleştirme) — LoRA adaptörünü taban ağırlıklara kalıcı olarak eklemek (`W + (alpha / r) × B × A`) ve tek parça bir model elde etmek. Platformda **Birleştirilmiş safetensors** dışa aktarımı bunu `bfloat16` ya da `float16` olarak üretir ve GPU kuyruğunu kullanır. Bkz. [Modeller ve yayın](/app/docs/modeller).

**MFA** (multi-factor authentication, iki adımlı doğrulama) — Girişte paroladan sonra bir kimlik doğrulayıcı uygulamanın ürettiği 6 haneli kodun (TOTP) istenmesi. **Ayarlar → Hesap → İki adımlı doğrulama → Aç** ile kurulur; yönetici `MFA_REQUIRED_ROLES` ile roller için zorunlu yapabilir. SSO kullanıcılarının MFA'sını kimlik sağlayıcı yürütür. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**MinIO / S3** — Büyük dosyaların (veri setleri, checkpoint'ler, dışa aktarımlar, MLflow dosyaları) tutulduğu S3 uyumlu nesne deposu; kovalar `datasets`, `artifacts`, `exports` ve `cache`'tir. Varsayılan ayarda (`S3_CREDENTIAL_MODE=scoped`) işler depoya yalnızca kendi öneklerine yetkili, süreli kimliklerle erişir. İndirme bağlantıları süreli üretilir. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**MLflow** — Deney takip aracı; platformda isteğe bağlıdır ve varsayılan olarak kapalıdır (açmak: `.env`'de `MLFLOW_TRACKING_URI=http://mlflow:5000`). Her eğitim koşusu MLflow'da bir run olarak açılır (proje başına `project-<proje-kimliği>` deneyi); parametreler ve metrikler oraya da yazılır. Platform MLflow'un model registry'sini kullanmaz; versiyonların doğruluk kaynağı platformun kendi veritabanıdır. MLflow erişilemezse eğitim engellenmez. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Mock** — Bkz. **DEMO**.

**Modalite** (modality) — Verinin türü: Metin, Ses, Tablo, Görüntü. Veri setinin modalitesi şablonunkiyle eşleşmezse ön-uçuş `modality_mismatch` ile engeller. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Model kartı** (model card) — Bir model versiyonunu dışarıya anlatan, Hugging Face biçiminde ve İngilizce, otomatik üretilip düzenlenebilen belge. Versiyon sayfasının **Kart** sekmesindedir; Hub yayınında `README.md` olarak yüklenir. Koşu raporundan farkı: kart versiyonu, rapor koşuyu anlatır. Bkz. [Modeller ve yayın](/app/docs/modeller).

**Model versiyonu** (model version) — Bir koşunun belirli bir checkpoint'inden üretilen, kökeni izlenebilir model kaydı. Durumları **Taslak**, **Doğrulandı**, **Yayında** ve **Arşivlendi**'dir; terfi yalnızca doğrulanmış versiyondan yapılır. Eğitim formunda **Üretilecek model adı** boş bırakılırsa versiyon oluşturulmaz. Bkz. [Modeller ve yayın](/app/docs/modeller).

**MoE** (mixture of experts, uzman karışımı) — Her token için katmandaki "uzman" alt ağlardan yalnızca birkaçını çalıştıran mimari. Toplam parametre büyük, token başına çalışan parametre küçüktür; "35B-A3B" adı yaklaşık 35 milyar toplam, 3 milyar etkin parametre demektir. Çıkarım oturumunda **MoE çekirdeği** ayarı bu katmanları yürütür. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**MRR** (mean reciprocal rank) — Her sorgu için ilk ilgili sonucun sırasının tersinin (`1 / sıra`) sorgular üzerindeki ortalaması. İlk ilgili parça 1. sıradaysa 1, 2. sıradaysa 0.5 katkı verir. Retrieval değerlendirmesinde raporlanır. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

## N

**nDCG@k** (normalized discounted cumulative gain) — Sıralamanın kalitesini, ilgili sonuçların üst sıralarda olmasını ödüllendirerek ölçen metrik; ideal sıralamaya oranlanır, 1 en iyidir. Retrieval değerlendirmesinde raporlanır. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**NEFTune** — SFT sırasında gömme vektörlerine küçük rastgele gürültü ekleyerek talimat takibini iyileştirmeyi amaçlayan teknik. Platformda **NEFTune gürültüsü** (`neftune_noise_alpha`, varsayılan boş, aralık 0–20). Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**NF4** (4-bit NormalFloat) — Sinir ağı ağırlıklarının normal dağılımına göre tasarlanmış 4 bitlik sayı biçimi; QLoRA'nın temelidir. Platformda LLM şablonlarının **Quantization** varsayılanı `auto`'dur; bf16 LoRA sığmadığında `4bit-nf4` seçilir. NF4 bitsandbytes ister. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**NVFP4** — NVIDIA'nın yeni nesil GPU'lar için tanımladığı 4 bitlik kayan noktalı biçim. Platform katalogunda `Qwen3.6-35B-A3B-NVFP4` yalnızca çıkarım içindir: eğitilemez ve yalnızca vLLM ile (NVIDIA, `local-docker`) açılır. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

## O

**Onay** (approval) — İki kişi kuralı açık projede terfi ya da Hub yayını için oluşturulan istek. İsteyen kişi yalnızca iptal edebilir; başka bir kişi **Onayla ve yürüt** dediğinde kapı o anda yeniden değerlendirilir. Ret için gerekçe zorunludur. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**OOM** (out of memory) — Belleğin yetmemesi. Eğitimde GPU belleği yetmezse konteyner çıkış kodu 2 ile biter ve platform yapılandırmayı bir kez küçültüp işi yeniden kuyruğa alır (**Otomatik düşürme**). Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

**Optimizer** — Gradyanlara bakarak ağırlıkları güncelleyen algoritma. Platformda **Optimizer** (`optim`): `paged_adamw_8bit` (LLM şablonlarında varsayılan), `adamw_torch`, `adamw_8bit`, `adafactor`. *Paged* ve *8bit* olanlar bitsandbytes ister; Mac'te `adamw_torch` kullanılır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**ORPO** (Odds Ratio Preference Optimization) — Tercih çiftlerinden öğrenen, ayrı bir referans model gerektirmeyen, SFT ile tercih öğrenmesini tek adımda birleştiren yöntem. Platformda `llm-orpo-lora` şablonunun varsayılan **Yöntem**'idir. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Otomatik düşürme** (auto-downscale) — OOM ile düşen bir eğitimin daha küçük bir yapılandırmayla bir kez yeniden kuyruğa alınması. Yeni koşunun adına `(auto-downscaled)` eklenir ve **Otomatik düşürme uygulandı** rozeti taşır; koşu raporu hangi ayarın küçültüldüğünü yazar. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Overfitting** — Bkz. **Aşırı öğrenme**.

## Ö

**Öğrenme oranı** (learning rate) — Her optimizer adımında ağırlıkların gradyan yönünde ne kadar kaydırılacağı. Çok yüksekse kayıp sıçrar ya da ıraksar, çok düşükse model yeterince öğrenmez. Platformda **Öğrenme oranı** (`learning_rate`, ortak varsayılan 2e-4, aralık 1e-6 – 1e-3; tercih şablonunda 5e-6). Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Öğrenme oranı zamanlayıcısı** (LR scheduler) — Öğrenme oranının eğitim boyunca nasıl değişeceği. Platformda **Öğrenme oranı zamanlayıcısı** (`lr_scheduler`): `cosine` (varsayılan), `linear`, `constant`, `constant_with_warmup`. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Ömür** (TTL, time to live) — Bir çıkarım oturumunun hazır olduktan sonra açık kalacağı süre. **Ömür (dakika)** alanı; varsayılan 120, en fazla 1440 dakika. Süre dolunca oturum durur ve belleği boşaltır; sohbet okunabilir kalır ama yeni mesaj gönderilemez. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Ön eğitim** (pretraining) — Bir modelin çok büyük, etiketsiz metin koleksiyonu üzerinde sıfırdan eğitilmesi. Platform ön eğitim yapmaz; ön eğitilmiş taban modelleri ince ayarlar ya da devam eğitimiyle alana uyarlar. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**Ön-uçuş kontrolü** (preflight) — Bir iş kuyruğa alınmadan önce koşan denetimler: veri seti durumu ve formatı, taban model uyumu, VRAM tahmini, bitsandbytes, kapalı model erişimi, disk eşiği, kota, kuyruk durumu. Hata düzeyindeki bir bulgu işi engeller (`preflight_failed`); uyarılar ve bilgi notları engellemez. Yeni eğitim formunda **Ön-uçuş kontrolü** panelinde görünür. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Önek önbelleği** (prefix caching) — Aynı başlangıcı (ör. uzun bir sistem istemi) paylaşan isteklerde o kısmın KV cache'ini yeniden kullanmak; ilk token süresini kısaltır. Çıkarım oturumunun **Önek önbelleği** ayarı (vLLM). Bkz. [Çıkarım oturumları](/app/docs/cikarim).

## P

**Packing** (örnekleri paketle) — Kısa eğitim örneklerini uç uca ekleyip `max_seq_length` uzunluğunda bloklar yapmak; dolgu israfını azaltır. Platformda **Örnekleri paketle** (`packing`, varsayılan kapalı); SFT'de **Yalnızca yanıttan öğren** ile birlikte açılamaz. Devam eğitiminde açıkken önizlemedeki uzunluklar belge başınadır, blok başına değil. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Parça** (chunk) — RAG'de bir belgenin bölündüğü, tek başına gömülüp getirilen metin parçası. Platformda **Parça boyutu** (karakter, varsayılan 512) ve **Parça çakışması** (varsayılan 64) ile ayarlanır; bölme cümle sınırlarına saygı duyar. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Perplexity** (şaşkınlık) — Dil modelinin bir metni ne kadar "beklediği": `perplexity = exp(eval_loss)`. Düşük daha iyidir. Platform onu kayıptan türetir ve kanıt satırında **türetildi** diye işaretler. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**pgvector** — PostgreSQL için vektör saklama ve benzerlik araması eklentisi. Platform RAG vektörlerini ayrı bir vektör veritabanı yerine bununla, diğer verilerle aynı veritabanında tutar. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**PR-AUC** — Precision-recall eğrisinin altındaki alan. Sınıf dengesizliği yüksekken ROC-AUC'den daha bilgilendiricidir; *Siber güvenlik* projelerinde öne çıkan göstergedir. Değerlendirme raporunun **PR-AUC** sekmesinde eğriyle birlikte gösterilir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Prefill ve decode** — Bir LLM isteğinin iki aşaması. *Prefill* istemin tamamını tek seferde işleyip KV cache'i doldurur (ilk token süresini belirler); *decode* yanıtı token token üretir (akış hızını belirler). Oturumdaki **Parçalı prefill** uzun istemleri parça parça işler; böylece bir uzun istem diğerlerinin üretimini bekletmez. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Proje** (project) — Çalışmaların en üst kabı: her veri seti, eğitim ve model bir projeye aittir. Kenar çubuğundaki proje seçici bütün sayfaları filtreler. Üyelik, kota ve iki kişi kuralı proje düzeyindedir. Bkz. [Başlarken](/app/docs/baslangic).

**Promote** — Bkz. **Terfi**.

## Q

**QLoRA** — Taban modeli 4-bit NF4 ile dondurup üzerine 16 bitlik LoRA adaptörleri eğitmek; büyük modelleri küçük GPU'larda ince ayarlamayı mümkün kılar. Platformun LLM şablonları bf16 LoRA bellek yetmediğinde QLoRA'ya geçer (`auto`); QLoRA CUDA ister. QLoRA adaptörü bf16 tabanla sunulduğunda kalite kaybedebilir. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Quantization** (nicemleme) — Ağırlıkları daha az bitle temsil ederek bellek ve hız kazanmak; karşılığında bir miktar doğruluk kaybı olabilir. Platformda iki ayrı katalog vardır: eğitimde model yüklenirken kullanılan biçimler (`4bit-nf4`, `8bit`, `none`) ve eğitimden sonra dışa aktarımda üretilen biçimler (GGUF seçenekleri gibi). Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

## R

**RAG** (retrieval-augmented generation) — Modele soruyla birlikte bir bilgi kaynağından getirilmiş ilgili parçaları vererek yanıt ürettirmek. Platformdaki [Retrieval](/app/rag) sayfası bir ölçüm yeridir, sorgu servisi değildir: korpus, indeks, sorgu kümesi, değerlendirme ve karşılaştırma sekmelerinden oluşur. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Recall@k** — İlk k sonuçta getirilen ilgili parçaların, o sorgunun bütün ilgili parçalarına oranı; sorgular üzerinde ortalanır. Retrieval değerlendirmesinin temel metriğidir. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Registry** — Proje genelindeki bütün model versiyonlarının ve terfi durumlarının listelendiği [Registry](/app/registry) sayfası. **Durum** filtresi ve **DEMO versiyonları göster** kutusuyla daraltılır. Bkz. [Modeller ve yayın](/app/docs/modeller).

**Reprodüksiyon paketi** — Bir koşuyu yeniden üretmek için gereken her şey: git commit, kütüphane sürümleri, yapılandırma, seed, veri hash'leri ve ölçümler. Koşu sayfasının **Konfigürasyon** sekmesinden **Paketi indir** ile alınır. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Reranker** — Bkz. **Yeniden sıralayıcı**.

**ROC-AUC** — Farklı eşiklerde doğru pozitif oranını yanlış pozitif oranına karşı çizen eğrinin altındaki alan; 0.5 rastgele, 1 kusursuz ayrımdır. Dengesiz veride iyimser görünebilir; PR-AUC ile birlikte okunmalıdır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Rol** (role) — Yetkilerin adlandırılmış kümesi. **Küresel rol** hesaba verilir (Yönetici, Güvenlik denetçisi, Platform operatörü, Araştırmacı, Gözlemci); **proje rolü** üyeliğe (Sahip, Bakımcı, Katkıcı, Onaylayıcı, İzleyici). Yönetici kendi rollerini de tanımlayabilir. Bkz. **Yetki**, [Yönetim ve güvenlik](/app/docs/yonetim).

**ROUGE-L** — Üretilen metin ile referans arasındaki en uzun ortak alt diziye dayalı örtüşme ölçüsü (F1 biçiminde). Platform örnek başına ROUGE-L F1'i hesaplayıp ortalar; LLM SFT değerlendirmelerinde ve RAG yanıt puanlamasında kullanılır. Kelime örtüşmesini ölçer, talimat takibini değil. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**RRF** — Bkz. **Hibrit arama**.

## S

**Sabit TPR'de FPR** (FPR at fixed TPR) — Gerçek pozitiflerin belirli bir oranını (ör. %95) yakalamak için katlanmanız gereken yanlış alarm oranı. Alarm üreten sistemlerde operasyonel maliyeti doğrudan söyler. Platform varsayılan olarak 0.9, 0.95 ve 0.99 noktalarında hesaplar; **PR-AUC** sekmesinde alarm hacmiyle birlikte görünür. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**safetensors** — Ağırlıkları yalnızca sayı olarak saklayan, yüklenirken kod çalıştırmayan dosya biçimi (pickle tabanlı biçimlerin aksine). Platformda **Birleştirilmiş safetensors** dışa aktarım hedefi bu biçimi üretir. Bkz. [Modeller ve yayın](/app/docs/modeller).

**Saklama politikası** (retention) — Bir koşunun hangi checkpoint'lerinin diskte tutulacağı. Platformda **Checkpoint saklama** (`retention`): en iyi N (`keep_best_n`, varsayılan 1) ve son N (`keep_last_n`, varsayılan 2); en iyi checkpoint politika tarafından silinmez. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

**Seed** (tohum) — Rastgele sayı üretecinin başlangıç değeri; aynı seed aynı karıştırma ve başlatmayı verir. Platformda eğitim `seed`'i ve bölme seed'i varsayılan 42'dir. Birebir aynı sayılar için **Deterministik çalıştırma** (`deterministic`) da açılmalıdır; bu eğitimi yavaşlatır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**SFT** (supervised fine-tuning, denetimli ince ayar) — Bir LLM'i istem-yanıt örnekleriyle "bu soruya böyle yanıt ver" diye eğitmek. Platformda `llm-sft-lora` şablonu `instruction`, `messages` ve `sharegpt` formatlarını kabul eder ve varsayılan olarak yalnızca yanıt token'larından öğrenir. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**Sıcaklık** (temperature) — Üretimde olasılık dağılımını keskinleştiren (düşük) ya da düzleştiren (yüksek) ayar: logitler sıcaklığa bölünüp softmax uygulanır. 0'da her adımda en olası token seçilir. Sohbette **Sıcaklık** varsayılan 0.7, aralık 0–2; eğitimdeki üretim örneklerinde **Örnek sıcaklığı** 0.7. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Sınıf dengesizliği** (class imbalance) — Bazı sınıfların diğerlerinden çok daha seyrek olması. Azınlık sınıfı %1'in altındaysa veri doğrulaması `severe_class_imbalance` uyarısı verir. Sınıflandırma şablonlarında **Sınıf ağırlıklandırma** (`class_weighting`: `none` ya da `balanced`) seyrek sınıfa daha çok ağırlık verir. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Sızıntı** (leakage) — Değerlendirme verisinin bir kısmının eğitimde de bulunması; sonuçları iyimser gösterir. Platform eğitim ve değerlendirme bölümleri arasındaki yakın kopyaları normalize 5-gram'lar üzerinde MinHash ve Jaccard benzerliğiyle (varsayılan eşik 0.8) arar; bulursa İstatistikler sekmesinde ve ön-uçuşta `split_leakage` uyarısı çıkar. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Sistem istemi** (system prompt) — Modelin bütün konuşma boyunca uyacağı rol, dil ve biçim talimatı. Eğitimde **Sistem istemi** (`system_prompt`, en fazla 4000 karakter), sohbette **Sistem istemi** alanı; her mesajda konuşmanın başına eklenir ve bağlamdan yer kaplar. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Sorgu kümesi** (query set) — RAG ölçümünde kullanılan sorular ve her sorunun ilgili parça numaraları (`relevant_chunk_ordinals`); isteğe bağlı `reference_answer` uçtan uca yanıt puanlamasını açar. Bir kümede en fazla 2000 sorgu, sorgu başına en fazla 200 ilgili parça olabilir. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Spekülatif çözümleme** (speculative decoding, MTP) — Modelin birkaç sonraki token'ı önceden tahmin edip tek adımda doğrulaması; doğru tahminler üretimi hızlandırır, çıktı değişmez. DGX Spark hazır ayarı 3 token'lık MTP (multi-token prediction) kullanır. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Split** — Bkz. **Bölme**.

**SSO / OIDC** (tek oturum açma) — Kurumun kimlik sağlayıcısıyla (Entra ID, Okta, Google Workspace, Keycloak gibi) OpenID Connect üzerinden giriş. `OIDC_ISSUER` tanımlıysa giriş sayfasında bir düğme çıkar; yeni SSO kullanıcısının rolü sağlayıcıdan gelmezse Gözlemci'dir. Aynı e-postalı yerel hesaba otomatik bağlanmaz. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**Sweep** — Bkz. **Tarama**.

## Ş

**Şablon** (template) — Platformun koşturabildiği, versiyonlu ve izin listesindeki eğitim tarifi; siz yalnızca parametreleri doldurursunuz, rastgele kod çalıştırılmaz. 12 şablon vardır (`llm-sft-lora`, `text-classification`, `asr-whisper-lora` gibi); her biri belirli veri formatlarını kabul eder. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

## T

**Tabakalama** (stratification) — Bölme yapılırken her bölümde sınıf oranlarının korunması; nadir sınıfların test bölümünden kaybolmasını önler. Veri seti oluştururken **Etikete göre tabakala**. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Taban model** (base model) — İnce ayarın başladığı, önceden eğitilmiş model. Platform katalogundan seçilir; kurulumla gelen katalogda Qwen2.5 0.5B/1.5B Instruct, Llama 3.2 1B/3B Instruct (kapalı), Mistral 7B Instruct, BERTurk, Whisper ve gömme modelleri gibi kayıtlar vardır. Adında "Instruct" geçen modeller sohbet/talimat için zaten ince ayarlanmıştır. Bkz. [Eğitim şablonları](/app/docs/sablonlar).

**Talimat verisi** (instruction data) — İstem ve beklenen yanıt çiftleri. Platformda `instruction` formatı (`instruction`, `output` alanları), çok turlu sohbetler için `messages` ve `sharegpt` formatları vardır. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Tam eşleşme** (exact match) — Üretilen yanıtın referansla birebir aynı olduğu örneklerin oranı. Kısa, kapalı uçlu yanıtlarda anlamlıdır; serbest metinde neredeyse her zaman sıfırdır. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Tarama** (hyperparameter sweep) — Aynı şablonu farklı hiperparametre kombinasyonlarıyla koşturup sonuçları sıralamak. [Taramalar](/app/sweeps) sayfasında **Izgara** (tüm kombinasyonlar) ya da **Rastgele** strateji; en fazla 50 deneme. Her deneme sıradan bir eğitim işidir ve ön-uçuştan geçer. Bkz. [Hiperparametre taramaları](/app/docs/taramalar).

**Tercih verisi** (preference data) — Aynı isteme verilmiş iki yanıttan hangisinin tercih edildiğini gösteren örnekler. Platformda `preference` formatı `prompt`, `chosen` (seçilen) ve `rejected` (reddedilen) alanlarını taşır; ORPO, DPO ve KTO bununla eğitilir. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Terfi** (promote) — Bir model versiyonunu **Yayında** durumuna almak; bir modelin aynı anda tek yayındaki versiyonu olur. **Promote et** iki kapıyı denetler: gold set karşılaştırması ve uyum dosyası; takılırsa gerekçe ister ya da engeller. Bkz. [Modeller ve yayın](/app/docs/modeller).

**Test bölümü** (test split) — Eğitim ve model seçimi sırasında hiç bakılmayan, son ölçüm için ayrılan bölüm. Değerlendirme setleri varsayılan olarak bu bölümü ölçer. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Token** — Modelin metni böldüğü parça; bir kelime çoğunlukla 1–3 token'dır ve Türkçe metin İngilizceden daha çok token tutar. Bağlam, `max_seq_length`, üretim uzunluğu ve hız hep token cinsindendir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Token/sn** (throughput) — Saniyede işlenen ya da üretilen token sayısı. Eğitimde **İşlem hızı**, sohbette her yanıtın altındaki akış hızı, kapasite ölçümünde akış başına ve toplam verim olarak görünür. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**Tokenizasyon önizlemesi** — LLM şablonlarında eğitimden önce zorunlu adım: uygulanmış sohbet şablonunu, token'ları, kayba giren ve maskelenen kısımları ve kesilecek örnekleri gösterir. Onay sunucuda bir parmak iziyle doğrulanır; veri seti, taban model ya da şablon ayarları değişirse yeniden onay gerekir. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Tokenizer** — Metni token'lara ve geri çeviren bileşen; her model kendi tokenizer'ıyla gelir ve başkasınınki kullanılamaz. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**top-k** — İki anlamı vardır. RAG'de getirilen ilk k parça (**İlk K**, varsayılan 10). Üretimde yalnızca en olası k token arasından seçmek; platformun sohbet ekranında bu ayar yoktur. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**top-p** (nucleus sampling) — Üretimde yalnızca olasılıkları toplamı p'ye ulaşan en olası token'lar arasından seçmek; düşük olasılıklı kuyruğu keser. Sohbette **Top-p** varsayılan 1 (kısıt yok), aralık 0.05–1; sıcaklık 0 iken etkisizdir. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**transformers** — Hugging Face'in model kütüphanesi. Platformda eğitimlerin Hugging Face arka ucunun temelidir; Mac'te (`local-process`) çıkarım oturumlarının motorudur. O motorda istekler sırayla işlenir ve bellek payı uygulanmaz. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**TTFT** (time to first token, ilk token süresi) — İsteğin gönderilmesinden yanıtın ilk parçasının gelmesine kadar geçen süre; çoğunlukla prefill süresidir. Sohbette her yanıtın altında ve kapasite ölçümünde p50/p95 olarak görünür. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**TTL** — Bkz. **Ömür**.

## U

**Unsloth** — NVIDIA GPU'larda LoRA eğitimini hızlandıran çekirdekler sunan kütüphane. Platformda **Eğitim arka ucu** `auto` ya da `unsloth` iken, Unsloth imajı derlenmişse kullanılır; 8-bit quantization'ı desteklemez ve Mac'te yoktur. Ürettiği adaptör Hugging Face yoluyla aynı biçimdedir. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).

**Uyum dosyası** (dossier, teknik dosya) — Bir modelin nasıl üretildiğinin AB Yapay Zekâ Yasası Ek XI yapısındaki 15 maddelik kanıt dosyası; her madde **ölçüldü**, **beyan**, **dayandırıldı**, **eksik** ya da **kapsam dışı**dır. Versiyon sayfasının **Uyum dosyası** sekmesindedir. Eksik madde terfiyi gerekçeye bağlar, Hub yayınını ise tamamen engeller. Hukuki uygunluk değerlendirmesi değildir. Bkz. [Modeller ve yayın](/app/docs/modeller).

## Ü

**Üretim örnekleri** (samples) — Eğitim sırasında belirli aralıklarla sabit istemlere üretilen yanıtlar; modelin davranışının nasıl değiştiğini kayıptan bağımsız gösterir. Platformda **Örnek istemler** (`sample_prompts`), **Üretim örneği aralığı (adım)** ve koşu sayfasının **Üretim örnekleri** sekmesi; örnekleme eğitimin rastgelelik durumunu bozmaz. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

## V

**Vektör** (vector) — Sabit uzunlukta sayı dizisi; gömme modellerinin çıktısı. RAG'de her parça ve her sorgu bir vektördür; benzerlik iki vektör arasındaki kosinüsle ölçülür. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Veri seti** (dataset) — Eğitim ya da değerlendirme için kullanılan, bir formata ve modaliteye sahip örnek koleksiyonu. [Veri Setleri](/app/datasets) sayfasında JSONL yükleyerek ya da Hugging Face/Kaggle'dan alarak oluşturulur. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**Veri seti versiyonu** (dataset version) — Bir veri setinin değiştirilemez anlık görüntüsü; içerik ve bölme hash'leri taşır. Durumlar: Yükleniyor → Doğrulanıyor → **Hazır** ya da **Geçersiz**; eğitim ve değerlendirmede yalnızca **Hazır** versiyonlar kullanılır. Veriyi değiştirmek yeni versiyon üretir; böylece eski versiyonla eğitilmiş modelin kökeni bozulmaz. Bkz. [Veri setleri ve etiketleme](/app/docs/veri).

**vLLM** — Yüksek verimli LLM sunucu motoru (sayfalanmış KV cache, toplu işleme). Platformda NVIDIA kurulumunda (`local-docker`) çıkarım oturumlarının motorudur ve **vLLM’e hazır** dışa aktarımı modelin vLLM ile yüklenebildiğini doğrular. CUDA ister; Mac'te çalışmaz. Bkz. [Çıkarım oturumları](/app/docs/cikarim).

**VRAM** — GPU'nun belleği; birleşik bellekli makinelerde sistem belleğinin GPU'ya ayrılabilen kısmı. Eğitimde ağırlıklar, gradyanlar, optimizer durumu, aktivasyonlar ve ek yükle dolar. Ön-uçuş tahmini **Güvenli**, **Sınırda** ya da **Kapasiteyi aşıyor** der; sonuncusu işi engeller. Bkz. [Donanım, bellek ve kapasite](/app/docs/donanim).

## W

**Webhook** — Bir olay olduğunda platformun belirlediğiniz adrese imzalı bir HTTP isteği göndermesi. Olaylar: `run.completed`, `run.failed`, `run.time_limit_risk`, `run.auto_resumed`, `gate.blocked`, `disk.threshold`, `approval.requested`, `approval.decided` ve izleme alarmları `alert.firing` ile `alert.resolved`. Yönetici ya da platform operatörü (`webhooks:manage`) **Ayarlar**'dan tanımlar. Bkz. [Yönetim ve güvenlik](/app/docs/yonetim).

**WER** (word error rate, kelime hata oranı) — Konuşma tanımada `(değiştirme + silme + ekleme) / referans kelime sayısı`. Platform ham (`wer_raw`) ve normalize (`wer_normalized`) iki değer raporlar; düşük daha iyidir ve 1'i aşabilir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Worker** — Kuyruktaki işleri alıp yürüten arka plan süreci. GPU worker'ı varsayılan kurulumda tek seferde bir iş koşturur (DGX Spark profilinde bellek bütçesine sığdıkça birkaç iş); CPU worker'ı birkaç işi birlikte koşturabilir. Mac'te worker'lar host'ta `make worker-host q=gpu` ve `make worker-host q=cpu` ile başlatılır. Bkz. [Eğitim nasıl çalışır](/app/docs/egitim-nasil-calisir).

## Y

**Yargıç model** (LLM-as-a-judge) — Üretken bir modelin yanıtlarını bir rubriğe göre puanlayan başka bir LLM. Platformda yalnızca `llm-sft` setlerinde, setin `metric_config.judge` ayarıyla açılır; rubrik en fazla 6 ölçüt içerir, örnekleme kapalıdır. Platform yargıcın kendisini de denetler ve **Yargıç geçerli**, **Tam doğrulanmadı** ya da **Güvenilir değil** hükmü verir. Bkz. [Değerlendirme](/app/docs/degerlendirme).

**Yeniden sıralayıcı** (reranker) — İlk getirmenin bulduğu adayları daha isabetli ama yavaş bir modelle (cross-encoder) yeniden sıralayan adım. Retrieval değerlendirmesinde **Yeniden sıralayıcı (isteğe bağlı)**; katkısı ayrı ölçülür. Kendi yeniden sıralayıcınızı `cross-encoder-rerank` şablonuyla eğitebilirsiniz. Bkz. [RAG — Bilgi erişimi](/app/docs/rag).

**Yetki** (permission) — Tek bir işlemin izni, `kaynak:eylem` biçiminde (ör. `training:run`, `dataset:delete`). Her API ucu bir yetki ister; yetkisi olmayanın isteği reddedilir ve denetime yazılır. Bkz. **Rol**.

## Z

**Zincirleme** (önceki versiyondan başlama) — Yeni bir eğitimi başka bir model versiyonunun ağırlıklarıyla başlatmak (ör. önce SFT, sonra DPO). Devam ettirmeden farkı: optimizer sıfırdan kurulur, adım sayacı 0'dan başlar ve şablon farklı olabilir. Eğitim formunda **Önceki bir versiyondan başla**; yalnızca `llm-sft-lora`, `llm-orpo-lora` ve `llm-continued-pretrain` zincirlenir ve taban model aynı olmalıdır. Bkz. [Eğitim parametreleri](/app/docs/egitim-parametreleri).
