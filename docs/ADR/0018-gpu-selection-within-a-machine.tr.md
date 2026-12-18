# ADR-0018: Birden fazla GPU: makine içinde kart seçimi, makineler arası birleştirme yok

[English](0018-gpu-selection-within-a-machine.md)

**Durum:** Kabul edildi · **Tarih:** 2026-10-15

## Bağlam

İki senaryo gündeme geldi: birden fazla ekran kartını algılayıp gerektiğinde birlikte
kullanmak ve bir işi seçilen bir kartta koşturmak. İnceleme bunların ayrı sorular olduğunu
gösterdi.

- Makine içinde. İş konteyneri makinedeki bütün kartları alıyordu. Eğitim betiği modeli
  0 numaralı karta sabitliyordu (`device_map={"": 0}`); bellek defteri, telemetri ve ön
  kontrol de tek kart varsayıyordu. İki kartlı bir makinede ikinci kart boşta kalıyor,
  aynı anda koşan iki iş aynı karta düşüp bellek yetersizliğinden (OOM) çöküyordu.
- Makineler arasında. İki Linux test makinesi
  ([test ortamları](../test-environments.tr.md)), yani DGX Spark ve RTX 4060'lı iş
  istasyonu, Wi-Fi ile bağlıydı: ortalama 28 ms, en kötü 88 ms gecikme ve yaklaşık
  27 MB/s aktarım hızı. CPU mimarileri farklı (arm64 GB10, x86_64) ve iş istasyonunda
  15 GB RAM var. Veri paralel eğitim gradyanları her adımda eşitler; 1,5B'lik bir model
  için bu, adım başına yüzlerce MB demektir. Bu bağlantı üzerinden iki makine, tek
  makineden daha yavaş eğitir.

## Karar

1. Makineler arası birleştirme yok.
   - Bunu yeniden düşünmek için gerekenler: en az 10 GbE kablolu bağlantı (tercihen
     InfiniBand ya da RoCE), aynı CPU mimarisi, ortak bir ağ üzerinde Postgres, Redis ve
     S3, uzak worker'lar için bir kurulum katmanı.
   - DGX Spark için doğal yol, ConnectX-7 ile bağlanmış iki Spark'tır (bkz.
     [DGX Spark rehberindeki](../hardware/dgx-spark.tr.md) yol haritası).
2. Makine içinde kart seçimi (`services/gpu_devices.py`):
   - Envanter: heartbeat (15 saniyede bir) her kartı `compute_nodes.meta_json["devices"]`
     alanına yazar (indeks, UUID, bellek, anlık kullanım).
   - İstek: eğitimler ve çıkarım oturumları bir `device_index` alır; boş bırakılırsa
     Otomatik demektir. Değerlendirme, dışa aktarım ve RAG otomatik yerleştirilir. Var
     olmayan bir kart ön kontrolde `gpu_device_unknown` alır.
   - Bütçe: bellek defteri her kart için ayrı bir bütçe tutar. Otomatik bir iş, sığdığı
     kartların en boşuna gider; kart isteyen bir iş o kartı bekler. Defter kapalıyken
     (tek yuva) Otomatik bir iş, oturumların en az yer kapladığı karta gider. Oturum payı
     ve ön kontrol kapasitesi seçilen kartın belleğine göre hesaplanır.
   - Konteyner: yalnızca kendi kartını görür (`DeviceRequest(device_ids=[UUID])`; içeride
     `cuda:0`). Eğitim betikleri değişmez.
   - Telemetri: telemetri ve en yüksek bellek kullanımı işin kartından okunur
     (`gpu_telemetry.device_index`).
3. Tek bir işi iki karta bölmek (DDP, FSDP, vLLM tensör paralelliği) bu sürümde sunulmaz.
   Bu yollar iki kartlı bir makinede doğrulanana kadar kapalı kalır.

## Sonuçlar

- Tek kartlı bir makinede (RTX 4060'lı iş istasyonu, DGX Spark'taki GB10) davranış aynı
  kalır ve seçici gösterilmez. Tek fark, konteynerin kartını UUID ile almasıdır. Bu, iki
  makinede de Otomatik ve "GPU 0" eğitimleri ve bir vLLM oturumuyla doğrulandı.
- Çok kartlı davranış, iki kartlı sahte bir NVML ile (24 GB ve 12 GB) test edilir. İlk
  gerçek iki kartlı makinede ayrıca doğrulanmalıdır.
- 0036 numaralı migration, `requested_device_index` ve `device_index` alanlarını
  `memory_reservations`, `training_jobs`, `training_runs`, `inference_sessions` ve
  `gpu_telemetry` tablolarına ekler.
