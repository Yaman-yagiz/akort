# ADR-0018: Birden fazla GPU: makine içinde kart seçimi; makineler arası birleştirme yok

**Durum:** Kabul · **Tarih:** 2026-10-15

## Bağlam

Kullanıcı iki senaryo sordu: birden fazla ekran kartını algılayıp gerektiğinde birlikte
kullanmak, gerekmediğinde işi seçilen kartta koşturmak. İnceleme, bunun iki ayrı soru
olduğunu gösterdi.

- **Makine içi.** İş konteyneri makinedeki bütün kartları alıyordu. Eğitim betiği modeli 0.
  karta sabitliyordu (`device_map={"": 0}`). Bellek defteri, telemetri ve ön kontrol de tek
  kart varsayıyordu. İki kartlı makinede ikinci kart boş kalıyor, ayrıca aynı anda koşan iki
  iş aynı karta binip OOM ile düşüyordu.
- **Makineler arası (Spark + Arch).** Ofisteki iki makine Wi-Fi ile bağlı. Ölçüm: ortalama
  28 ms, en kötü 88 ms gecikme; ~27 MB/s hız. İşlemci mimarileri farklı (arm64 GB10, x86
  masaüstü). Masaüstünde 15 GB RAM var ve kullanıcının günlük makinesi. Veri paralel eğitim
  her adımda gradyan eşitler; 1,5B bir modelde bu adım başına yüzlerce MB demektir. Bu
  bağlantıda iki makine, tek makineden yavaş eğitir.

## Karar

1. **Makineler arası birleştirme yapılmaz.**
   - Yeniden ele almak için gerekenler: en az 10 GbE (tercihen InfiniBand/RoCE) kablolu
     bağlantı, aynı mimari, ortak ağdan Postgres/Redis/S3 ve uzak worker kurulum katmanı.
   - DGX Spark için doğal yol, iki Spark'ın ConnectX-7 ile bağlanmasıdır (docs/hardware/dgx-spark.tr.md N4).
2. **Makine içinde kart seçimi yapılır** (`services/gpu_devices.py`):
   - **Envanter:** nabız (15 sn) her kartı `compute_nodes.meta_json["devices"]` alanına yazar
     (dizin, UUID, bellek, anlık kullanım).
   - **İstek:** eğitim ve çıkarım oturumu `device_index` ister; boş bırakılırsa Otomatik.
     Değerlendirme, dışa aktarım ve RAG otomatik yerleşir. Olmayan kart ön kontrolde
     `gpu_device_unknown` alır.
   - **Bütçe:** bellek defteri her kart için ayrı bütçe tutar. Otomatik iş sığdığı kartlardan
     en boşuna gider; kart istenen iş o kartta bekler. Defter kapalıyken (tek yuva) Otomatik
     iş, oturumların en az yer tuttuğu karta gider. Oturum payı ve ön kontrol kapasitesi
     kartın belleğine göredir.
   - **Konteyner:** yalnızca kendi kartını görür (`DeviceRequest(device_ids=[UUID])`; içeride
     `cuda:0`). Eğitim betikleri değişmez.
   - **Telemetri:** telemetri ve tepe bellek işin kartından okunur (`gpu_telemetry.device_index`).
3. **Tek işi iki karta bölmek (DDP/FSDP, vLLM tensör paralelliği) bu sürümde sunulmaz.** Bu
   yollar iki kartlı bir makinede doğrulanmadan açılmayacak.

## Sonuçlar

- Tek kartlı makinede (Arch RTX 4060, Spark GB10) davranış aynı kalır; seçici görünmez. Tek
  fark, konteynerin kartı UUID ile almasıdır. Bu iki makinede canlı doğrulandı: Otomatik ve
  "GPU 0" eğitimleri ile bir vLLM oturumu.
- Çok kart davranışı sahte iki kartlı NVML (24 GB + 12 GB) ile test edilir. İlk gerçek iki
  kartlı makinede canlı doğrulama yapılmalıdır.
- Migration 0036: `requested_device_index` / `device_index` alanları; bunlar
  `memory_reservations`, `training_jobs`, `training_runs`, `inference_sessions` ve
  `gpu_telemetry` tablolarına eklenir.
