# ADR-0009: Eğitim ve export quantization kataloglarının ayrılması

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Quantization seçenekleri genişletilirken tek bir liste tutmak cazipti: kullanıcı bir
açılır menüden `4bit-nf4`, `Q4_K_M`, `AWQ`... seçsin. Bu liste yanlış olurdu.

Bu biçimler aynı soruyu yanıtlamaz:

- **Eğitim quantization'ı** modelin ağırlıklarının belleğe *nasıl yükleneceğini* belirler.
  Geri yayılım bu biçim üzerinden çalışmak zorundadır.
- **Export quantization'ı** eğitim *bittikten sonra* üretilen artifact'in biçimidir.

GGUF ile eğitim yapılamaz — llama.cpp bir çıkarım motorudur, gradyan hesaplamaz. Tek liste
kullanıcıya "Q4_K_M ile eğitebilirim" gibi çalışmayan bir seçenek sunardı.

## Karar

`app/services/quantization.py` içinde **iki ayrı katalog** tutulur:

- `TRAINING_QUANTIZATIONS` (10 giriş): bitsandbytes NF4/FP4/INT8, GPTQ, AWQ, HQQ,
  torchao-int8 ve quantize edilmemiş bf16/fp16/fp32.
- `EXPORT_QUANTIZATIONS` (41 giriş): 31 kademeli GGUF biçimi (F32 → TQ2_0) ile
  GPTQ, AWQ, FP8, torchao ve MLX.

Her eğitim girişi hangi arka uçlarda (`cuda` / `mps` / `rocm` / `cpu`) çalıştığını ve
önceden quantize edilmiş bir taban model gerektirip gerektirmediğini bildirir. API iki ucu
ayrı sunar: `/hardware/quantizations/training` ve `/hardware/quantizations/export`.

Geriye dönük uyumluluk için `quantization: "none"` değeri `none-bf16`'ya eşlenir
(`TRAINING_ALIASES`).

## Sonuçlar

- Arayüz iki ayrı seçici gösterir ve aralarındaki farkı açıkça anlatır.
- Arka uç filtresi sayesinde Apple Silicon'da bitsandbytes biçimleri **listelenmez**;
  seçilirse kapasite hesabı `bitsandbytes_unavailable` engeliyle reddeder.
- Katalogların tutarlılığı testle sabitlenir: anahtar tekilliği, GGUF'un eğitim
  listesinde bulunmaması, bit merdiveninin (Q2 < Q3 < ... < Q8) monotonluğu ve her
  girişin makul bir bayt/parametre değeri taşıması.
