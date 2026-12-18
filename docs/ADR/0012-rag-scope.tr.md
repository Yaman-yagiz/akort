# ADR-0012: RAG kapsamı: ne yapılır, ne yapılmaz

[English](0012-rag-scope.md)

**Durum:** Kısmen yerini [ADR-0016](0016-chat-with-documents.tr.md)'ya bıraktı (2026-10-04, geliştirme amaçlı belgelerle sohbet) · **Tarih:** 2026-09

## Bağlam

Akort'ta RAG ile ilgili hiçbir şey yoktu ve soru, RAG'in bu yapıda anlamlı olup
olmadığıydı. Yanıt ikiye ayrılır; bu ayrımı yapmadan verilen her yanıt yanlıştır.

### Akort'un zaten yaptığı

Akort retrieval'ın iki bileşenini de eğitir:

- `embedding-finetune`: adayları getiren bir bi-encoder;
- `cross-encoder-rerank`: adayları yeniden sıralayan bir cross-encoder.

Bunlar modern bir retrieval hattının iki parçasıdır. Ama eğitimden sonra yapılabilecek tek
şey dışa aktarmaktı. Akort, eğittiğiniz retriever'ın gerçekten daha iyi getirip
getirmediğini söyleyemiyordu.

Mevcut değerlendirme, eğitim üçlüleri (triplet) üzerinde recall@k ve MRR ölçüyordu. Bu,
gerçek bir korpusta "doğru belgeyi getiriyor mu" sorusunu değil, "çapasına en yakın
pozitifi buluyor mu" sorusunu yanıtlar. İkisi aynı şey değildir: 150 üçlüde kusursuz puan
alan bir model, 50.000 parçalık bir korpusta işe yaramayabilir.

Bu gerçek bir açıktı: Akort ölçemediği bir şeyi eğitiyordu.

### Kapsam dışında kalan

Model sunmak (serving) baştan beri kapsam dışıydı: Akort modelleri dışa aktarır, sunmaz.
Belgelerle sohbet eden bir RAG uygulaması tam olarak serving'dir. Bir de donanım sınırı
var: test için kullanılan RTX 4060 gibi 8 GB'lık bir kartta
([test ortamları](../test-environments.tr.md)), koşan bir eğitimin yanına üretim için
ikinci bir LLM sığmaz.

## Karar

Retrieval değerlendirmesi yapılır; RAG sohbet uygulaması yapılmaz.

Eklenen özellik tek bir soruyu yanıtlar: ince ayar yaptığım gömme modeli bu korpusta taban
modelden gerçekten daha iyi getiriyor mu?

| Yapılan | Yapılmayan |
|---|---|
| Korpus yükleme ve parçalama | Sohbet arayüzü |
| Seçilen modelle indeksleme | Yanıt üretimi |
| Bir sorgu setiyle retrieval ölçümü | Canlı `/query` servisi |
| İki modeli karşılaştırma (taban ve ince ayarlı) | Bağlam penceresini doldurma |
| recall@k, MRR@k, nDCG@k, isabet oranı | İstem şablonu yönetimi |
| Yeniden sıralayıcının katkısını ölçme | Sohbet geçmişi |

Bu ayrım keyfi değil. Ölçmek bir değerlendirme işidir ve Akort bunu zaten yapar; üretmek
bir serving işidir ve kapsam dışıdır.

## Vektör deposu: Qdrant değil, pgvector

| Seçenek | Artısı | Eksisi |
|---|---|---|
| Qdrant | Olgun ANN araması, yatay ölçekleme, zengin filtreleme | Makinede zaten çalışan altı servisin yanına yedincisi; bu ölçekte ANN gerekmez |
| pgvector | PostgreSQL zaten çalışıyor. Milyonlarca vektör için bir HNSW indeksi yeterli. Yedekleme ve işlem bütünlüğü bedavaya gelir | Postgres imajı `pgvector/pgvector:pg16` olmalı |
| FAISS ya da numpy (dosya) | Bağımlılık yok, tam (exact) arama | Kalıcılık ve eşzamanlılık elle yönetilir; her sorguda diskten yükleme |

pgvector seçildi:

- Akort tek makine ve tek kullanıcı için tasarlandı. Beklenen korpus boyutu 10.000 ile
  1 milyon parça arasıdır. HNSW ile pgvector bu aralıkta rahat çalışır; Qdrant'ın avantajı
  10 milyonun üstünde belirginleşir.
- Yeni bir servis; yeni bir sağlık denetimi, yeni bir yedekleme yolu ve yeni bir hata
  kaynağı demektir. Kazanç bunu karşılamaz.
- İmaj değişikliği tek satırdır: `postgres:16-alpine` yerine `pgvector/pgvector:pg16`
  (aynı PostgreSQL 16, üzerine eklenti kurulmuş hali).
- Gömme vektörleri veri setiyle aynı işlemde (transaction) yazılır. Ayrı bir depo, ikisinin
  birbirinden kopma riskini doğururdu.

## Sonuçlar

- Eğitilen retriever artık ölçülebilir: iki model aynı korpus ve aynı sorgu setiyle yan
  yana karşılaştırılır.
- Yeniden sıralayıcının katkısı ayrıca ölçülür: tek başına bi-encoder ile bi-encoder artı
  cross-encoder karşılaştırılır. Yeniden sıralayıcı eklemenin gerçekten değip değmediği
  bir sayıyla yanıtlanır.
- Akort hâlâ model sunmaz. Bir üretim ucu istenirse bu, kapsam genişletmesi olarak ayrı bir
  kararla alınmalıdır. [ADR-0014](0014-single-machine-and-install-profiles.tr.md) sonradan
  ölçüm amaçlı yanıt üretimini ekledi: uçtan uca değerlendirmede bir çıkarım oturumu
  getirilen parçalardan bir yanıt üretir ve yanıt referansa göre puanlanır. Canlı bir
  `/query` ucu hâlâ yok.
- PostgreSQL imajı değişti. Mevcut kurulumlarda `./run.sh` imajı yeniden oluşturur ve veri
  dizininin biçimi aynı kalır. C kütüphanesi ise aynı kalmaz: eski imaj Alpine (musl),
  yenisi Debian (glibc) tabanlıdır ve ikisi metni farklı sıralar. Mevcut bir veri dizininde
  bu, metin indekslerini tutarsız bıraktı: benzersizlik kısıtları kopyaları kaçırdı ve bazı
  sorgular satır atladı (terfi kapısı 500 döndü). `0025_index_integrity` migration'ı böyle
  bir veritabanını onarır: kopyaları yeniden adlandırarak ayırır, sıralamaya (collation)
  bağlı indeksleri yeniden kurar ve proje başına tek gold set kuralını veritabanı
  düzeyinde zorunlu kılar. Postgres imajının libc'si yine değişirse aynı adım gerekir.
