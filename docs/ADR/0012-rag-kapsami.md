# ADR-0012: RAG — ne yapılır, ne yapılmaz

**Durum:** Kısmen değiştirildi (ADR-0016, 2026-10-04: geliştirme amaçlı belgelerle sohbet) · **Tarih:** 2026-09

## Bağlam

Platformda RAG ile ilgili hiçbir şey yoktu. Soru şuydu: bu yapıda RAG mantıklı mı?

Cevap ikiye ayrılıyor ve ayrımı yapmadan verilen her cevap yanlış olur.

### Platformun zaten yaptığı şey

Platform **iki retrieval bileşenini de eğitiyor**:

- `embedding-finetune` — bi-encoder, adayları getirir
- `cross-encoder-rerank` — cross-encoder, adayları yeniden sıralar

Bunlar modern bir retrieval hattının tam olarak iki parçası. Ama eğitildikten
sonra yapılabilen tek şey **dışa aktarmak**. Platform, eğittiğiniz retriever'ın
gerçekten daha iyi getirip getirmediğini **söyleyemiyor**.

Mevcut değerlendirme, eğitim üçlüleri üzerinde recall@k ve MRR ölçüyor. Bu,
"anchor'ına en yakın positive'i buluyor mu" sorusunu yanıtlar — gerçek bir
korpus üzerinde "doğru belgeyi getiriyor mu" sorusunu değil. İkisi aynı şey
değildir: 150 üçlüde mükemmel skor alan bir model, 50 bin parçalık bir
korpusta işe yaramayabilir.

**Bu gerçek bir boşluk.** Platform bir şeyi eğitiyor ama ölçemiyor.

### Kapsam dışı olan şey

Sözleşme §18 açık: **"Model serving / inference endpoint'i (export var,
serving yok)"**. Belgelerle sohbet eden bir RAG uygulaması tam olarak
serving'dir. Ayrıca 8 GB VRAM'de eğitim sürerken üretim için ikinci bir LLM
yüklemek zaten mümkün değil.

## Karar

**Retrieval değerlendirmesi yapılır, RAG sohbet uygulaması yapılmaz.**

Eklenen yetenek şu soruyu yanıtlar: *"İnce ayarladığım gömme modeli, taban
modele göre bu korpusta gerçekten daha iyi getiriyor mu?"*

| Yapılır | Yapılmaz |
|---|---|
| Korpus yükleme ve parçalama (chunking) | Sohbet arayüzü |
| Seçilen modelle indeksleme | Üretim (generation) |
| Sorgu kümesiyle retrieval ölçümü | Canlı `/query` servisi |
| İki model karşılaştırması (taban vs. ince ayarlı) | Bağlam penceresine doldurma |
| recall@k, MRR@k, nDCG@k, hit-rate | Prompt şablonu yönetimi |
| Reranker'ın katkısının ölçülmesi | Sohbet geçmişi |

Bu ayrım keyfi değil: ölçüm bir **değerlendirme** işidir ve platformun zaten
yaptığı şeydir; üretim bir **servis** işidir ve sözleşme onu kapsam dışı
bırakmıştır.

## Vektör deposu seçimi: Qdrant değil, pgvector

Değerlendirilen seçenekler:

| Seçenek | Artı | Eksi |
|---|---|---|
| **Qdrant** | Olgun ANN, yatay ölçek, zengin filtreleme | **Yedinci servis.** Tek makinede zaten 6 servis var. Bu ölçekte ANN'e gerek yok |
| **pgvector** | PostgreSQL **zaten çalışıyor**. HNSW indeksi milyonlarca vektöre yeter. Yedekleme ve işlem bütünlüğü bedava gelir | Postgres image'ı `pgvector/pgvector:pg16` olmalı |
| **FAISS / numpy (dosya)** | Bağımlılık yok, **tam** (exact) arama | Kalıcılık ve eşzamanlılık elle yönetilir; her sorguda diskten yükleme |

**pgvector seçildi.** Gerekçe:

- Bu platform **tek makine, tek kullanıcı** için tasarlandı. Beklenen korpus
  boyutu 10 bin – 1 milyon parça. pgvector HNSW bu aralıkta rahat çalışır;
  Qdrant'ın avantajı 10 milyon üstünde belirginleşir.
- Yeni bir servis eklemek yeni bir sağlık kontrolü, yeni bir yedekleme yolu,
  yeni bir hata kaynağı demek. Kazanç bunu karşılamıyor.
- Image değişikliği tek satır: `postgres:16-alpine` → `pgvector/pgvector:pg16`
  (aynı PostgreSQL 16, üzerine eklenti kurulu).
- Gömme vektörleri veri setiyle **aynı işlemde** yazılır; ayrı bir depoda
  tutulsaydı tutarsızlık ihtimali doğardı.

## Sonuçlar

- Eğitilen retriever artık **ölçülebiliyor**: aynı korpus ve aynı sorgu
  kümesiyle iki model yan yana karşılaştırılır.
- Reranker'ın katkısı ayrı ölçülür: bi-encoder tek başına vs. bi-encoder +
  cross-encoder. Reranker eklemenin maliyeti gerçekten karşılığını veriyor mu
  sorusu sayıyla yanıtlanır.
- Platform hâlâ **serving yapmıyor**. Bir üretim ucu eklemek istenirse bu
  ayrı bir karar olarak, kapsam genişletmesi olarak alınmalıdır.
  *Ek (2026-10-01, ADR-0014):* ölçüm amaçlı yanıt üretimi eklendi. Uçtan uca
  değerlendirmede getirilen parçalarla bir **çıkarım oturumu** yanıt üretir ve
  yanıt referansa karşı puanlanır. Canlı `/query` ucu yine yoktur.
- PostgreSQL image'ı değişti; mevcut kurulumlarda `./run.sh` yeniden derler,
  veri kaybı yoktur (aynı PGDATA biçimi).
  *Düzeltme (2026-10-01):* eski imaj Alpine (musl), yenisi Debian (glibc)
  tabanlıdır. İki libc metni farklı sıralar: eski veri dizinindeki metin
  indeksleri tutarsız kaldı, tekil kısıtlar kopyaları kaçırdı ve bazı sorgular
  satır atladı (terfi kapısı 500 döndü). `0025_index_integrity` migration'ı
  böyle bir veritabanında kopyaları yeniden adlandırarak ayırır, collation'lı
  indeksleri yeniden kurar ve proje başına tek gold seti veritabanı düzeyinde
  zorlar. Postgres imajının libc'si bir daha değişirse aynı adım gerekir.
