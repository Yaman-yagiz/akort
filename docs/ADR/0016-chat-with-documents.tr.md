# ADR-0016: Geliştirme amaçlı belgelerle sohbet

[English](0016-chat-with-documents.md)

**Durum:** Kabul edildi · **Tarih:** 2026-10-04 · **Yerini aldığı:** [ADR-0012](0012-rag-scope.tr.md)'deki "yapılmayan" listesinin bir kısmı

## Bağlam

[ADR-0012](0012-rag-scope.tr.md) RAG'i ölçümle sınırlamıştı: korpus, indeks, sorgu seti ve
retrieval değerlendirmesi vardı; sohbet arayüzü, canlı sorgu ucu ve istem yönetimi yoktu.
Gerekçeler, model sunmanın kapsam dışı olması ve 8 GB'lık bir kartta eğitimin yanına
ikinci bir modelin sığmamasıydı.

İki şey değişti:

1. [ADR-0014](0014-single-machine-and-install-profiles.tr.md) (2026-10-01 eki) geliştirme
   amaçlı çıkarım oturumlarını ekledi. Bir kuruma model sunmak hâlâ kapsam dışı. Oturum
   sürelidir, API vekilinin arkasında durur ve araştırmacı rolü gerektirir. Uçtan uca RAG
   ölçümü de yanıtları bu oturumla üretir.
2. Test için kullanılan bir hukuk korpusunda (1.475 parça, 1.392 soru) ölçüm yapıldı ve
   kullanıcılar aynı indeksi tek tek sorularla denemek istedi. Toplu ölçüm "ilk 5'te
   0,968" diyordu, ama hangi soru için ne geldiğini ya da modelin bağlamı nasıl
   kullandığını göstermiyordu. Bunu görmek için bir sorgu seti yazıp değerlendirme
   koşturmak gerekiyordu.

Akort'ta tek bir sorguyu gömmenin bir yolu da yoktu. İndeksleme ve değerlendirme sorguyu
tek seferlik bir konteynerde gömer; her sohbet mesajı için bir konteyner başlatmak
saniyeler sürer.

## Karar

Belgelerle sohbet, ADR-0014'teki geliştirme amaçlı çıkarım çerçevesinde yapılır. Bir
kuruma açık, sürekli çalışan bir RAG servisi hâlâ yapılmaz.

| Yapılan (bu ADR) | Hâlâ yapılmayan |
|---|---|
| Sohbet ekranında indeks seçimi; her mesajda retrieval ve kaynakların gösterilmesi | Kuruma açık, sürekli çalışan bir RAG ucu |
| Bir gömme ve yeniden sıralama oturumu (süreli, `pooling` motoru) | Kota, istek metrikleri, faturalama |
| `POST /rag/indexes/{id}/search`: bir indekste canlı arama | Korpusa canlı belge ekleme (indeks yeniden kurulur) |
| İstem, uçtan uca ölçümdeki fonksiyonun aynısından gelir | Ayrı istem şablonu yönetimi |
| Sohbet geçmişi sunucuda değil, tarayıcı sekmesinde | Sunucuda sohbet geçmişi |

Kurallar:

1. Sorgu, indeksi kuran modelle gömülür. Gömme oturumu indeksin modelini (katalog kaydı,
   Hub kimliği ya da model versiyonu) sunmuyorsa arama `rag_embedding_session_mismatch`
   ile reddedilir; vektör boyutu tutmazsa da reddedilir. Başka bir modelden gelen vektör
   hata vermez ama ilgisiz sonuçlar döndürür; bu tür sessiz bozulmaya izin verilmez.
2. Motor, indekslemeyle aynı kütüphaneyi kullanır. `pooling` motoru
   (`training/rag_index/serve_pooling.py`), indeksleme gibi sentence-transformers'ın
   `SentenceTransformer` ve `CrossEncoder` sınıflarını kullanır. vLLM'in gömme uygulaması,
   pooling ya da normalizasyondaki küçük farklarla farklı vektörler üretebilirdi.
   NVIDIA'da motor `akort/rag-index:1` imajında, Mac'te yerel bir süreç olarak koşar.
3. İstem, ölçülen istemin aynısıdır. Arama ucu `rag_answers.build_messages` ile kurulan
   mesajları döndürür, sohbet de onları gönderir. Sohbette gördüğünüz davranış,
   değerlendirmenin ölçtüğü davranıştır.
4. Gömme oturumu metin üretmez. Sohbet, talimat testi, kapasite ölçümü ve bir oturuma
   karşı değerlendirme, gömme oturumunu `inference_wrong_engine` ile reddeder; gömme ve
   yeniden sıralama uçları da metin üreten bir oturumu aynı şekilde reddeder.
5. Kaynak kabulü diğer oturumlarla aynıdır. Mac'te oturum ölçülen boş belleğe göre kabul
   edilir (ADR-0014 ekindeki bellek kabulü); NVIDIA'da bellek payı ayırmaz.

## Sonuçlar

- Kullanıcılar indekslerini ve modellerini gerçek sorularla dener; her yanıtın altında
  hangi parçaların kullanıldığını ve puanlarını görür.
- Varsayılanlar, test hukuk korpusundaki ölçümlere göre seçildi. Yeniden sıralama olmadan
  en iyisi yalnızca vektör aramasıdır (ilk 5'te 0,914; hibrit 0,898). En iyi kurgu, hibrit
  arama ile 30 adayın yeniden sıralanmasıdır (0,968). Yeniden sıralama ikinci bir oturum
  gerektirdiği için varsayılan olarak kapalıdır.
- Gömme ve yeniden sıralama modelleri artık bir oturumda sunulabilir (`servable_tasks`:
  `embedding`, `reranking`). OpenAI uyumlu `/v1/embeddings` ve vLLM tarzı `/v1/rerank`
  uçları API vekilinden geçer.
- Bir kurum RAG servisi isterse bu ADR ile ADR-0014 birlikte yeniden açılır: sürekli açık
  bir uç, kota ve izleme bu kararın dışındadır.
