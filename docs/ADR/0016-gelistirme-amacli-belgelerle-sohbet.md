# ADR-0016: Geliştirme amaçlı belgelerle sohbet

**Durum:** Kabul · **Tarih:** 2026-10-04 · **Değiştirdiği:** ADR-0012'nin "yapılmaz" listesinin bir kısmı

## Bağlam

ADR-0012 RAG'i ölçümle sınırladı: korpus, indeks, sorgu kümesi ve retrieval
değerlendirmesi vardı; sohbet arayüzü, canlı sorgu ucu ve istem yönetimi yoktu.
Gerekçe sözleşme §18'di ("serving yok") ve 8 GB VRAM'de ikinci bir modelin
yüklenememesiydi.

İki şey değişti:

1. ADR-0014 (ek, 2026-10-01) **geliştirme amaçlı çıkarım oturumunu** platforma
   aldı. Kurumlara servis yine kapsam dışı. Oturum süreli, API'nin vekili
   arkasında ve araştırmacı rolüyle açılıyor. RAG uçtan uca ölçümü de bu oturumla
   yanıt üretiyor.
2. Hukuk korpusunda (1.475 parça, 1.392 soru) ölçüm yapıldı. Kullanıcı aynı
   indeksi tek tek sorularla denemek istedi. Toplu ölçüm "ilk 5'te 0,968" der,
   ama hangi soruda neyin geldiğini, modelin bağlamı nasıl kullandığını
   göstermez. Bunu görmek için sorgu kümesi yazıp değerlendirme koşmak gerekiyordu.

Ayrıca sorgunun gömmesi için platformda bir yol yoktu. İndeksleme ve
değerlendirme sorguyu tek seferlik bir konteynerde gömüyor; her sohbet mesajı için
konteyner açmak saniyeler sürer.

## Karar

**Belgelerle sohbet, ADR-0014'ün geliştirme amaçlı çıkarım çerçevesinde yapılır.**
Kurumlara açık, sürekli çalışan bir RAG servisi yine yapılmaz.

| Yapılır (bu ADR) | Yine yapılmaz |
|---|---|
| Sohbet ekranında indeks seçmek; her mesajda getirme, kaynakları göstermek | Sürekli açık, kurumlara açık RAG ucu |
| Gömme ve yeniden sıralama **oturumu** (süreli, `pooling` motoru) | Kota, istek metrikleri, ücretlendirme |
| `POST /rag/indexes/{id}/search`: indekste canlı arama | Korpusa canlı belge ekleme (indeks yeniden kurulur) |
| İstem, uçtan uca ölçümdeki ile **aynı fonksiyondan** | Ayrı bir istem şablonu yönetimi |
| Sohbet geçmişi sekmede (tarayıcı), sunucuda değil | Sunucuda sohbet geçmişi |

Kurallar:

1. **Sorgu, indeksi kuran modelle gömülür.** Gömme oturumu indeksin modelini
   (katalog kaydı, Hub kimliği ya da model versiyonu) sunmuyorsa arama
   reddedilir (`rag_embedding_session_mismatch`); vektör boyutu tutmazsa da.
   Başka bir modelin vektörü hata vermez ama ilgisiz sonuç getirir; sessiz
   bozulmaya izin verilmez.
2. **Motor indekslemeyle aynı kütüphanedir.** `pooling` motoru
   (`training/rag_index/serve_pooling.py`) sentence-transformers'ın
   `SentenceTransformer` ve `CrossEncoder` sınıflarını kullanır; indeksleme de.
   vLLM'in gömme uygulaması havuzlama ya da normalizasyonda ufak farkla farklı
   vektör üretebilirdi. NVIDIA'da motor `akort/rag-index:1` imajında, Mac'te
   yerel süreçte koşar.
3. **İstem ölçülenle aynıdır.** Arama ucu `rag_answers.build_messages` ile
   kurulan mesajları döndürür; sohbet onları gönderir. Sohbette görülen davranış
   değerlendirmede ölçülen davranıştır.
4. **Gömme oturumu metin üretmez.** Sohbet, talimat sınaması, kapasite ölçümü ve
   oturuma karşı değerlendirme gömme oturumunu `inference_wrong_engine` ile
   reddeder; gömme ve yeniden sıralama uçları da metin üreten oturumu.
5. **Kaynak kabulü diğer oturumlarla aynıdır.** Mac'te ölçülen boş belleğe göre
   kabul edilir (ADR-0014 eki, bellek kabulü); NVIDIA'da bellek payı ayırmaz.

## Sonuçlar

- Kullanıcı indeksini ve modelini gerçek sorularla dener; cevabın altında hangi
  parçaların kullanıldığını ve puanlarını görür.
- Ölçülen varsayılanlar: yeniden sıralama yoksa yalnız vektör (hukuk korpusunda
  ilk 5'te 0,914; hibrit 0,898), en iyi kurgu hibrit + 30 adayın yeniden
  sıralanması (0,968). Yeniden sıralama ikinci bir oturum istediği için varsayılan
  kapalıdır.
- Gömme ve yeniden sıralama modelleri artık oturumda sunulabilir
  (`servable_tasks`: `embedding`, `reranking`). OpenAI uyumlu `/v1/embeddings` ve
  vLLM biçimli `/v1/rerank` uçları API'nin vekilinden geçer.
- Kurumlara RAG servisi gerekirse bu ADR ve ADR-0014 birlikte yeniden açılır:
  sürekli açık uç, kota ve izleme bu kararın dışındadır.
