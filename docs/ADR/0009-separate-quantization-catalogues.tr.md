# ADR-0009: Eğitim ve dışa aktarım için ayrı quantization katalogları

[English](0009-separate-quantization-catalogues.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Quantization seçenekleri genişletilirken tek bir liste cazip göründü: kullanıcı
`4bit-nf4`, `Q4_K_M` ya da `AWQ`'yu aynı açılır menüden seçer. Bu liste yanlış olurdu,
çünkü bu biçimler farklı sorulara yanıt verir:

- Eğitim quantization'ı, modelin ağırlıklarının belleğe nasıl yükleneceğini belirler.
  Geri yayılım bu biçim üzerinden çalışmak zorundadır.
- Dışa aktarım quantization'ı, eğitim bittikten sonra üretilen çıktının biçimidir.

GGUF ile eğitim yapılamaz: llama.cpp bir çıkarım motorudur, gradyan hesaplamaz. Tek bir
liste, `Q4_K_M` ile eğitim gibi işe yaramayan seçenekler sunardı.

## Karar

`app/services/quantization.py` iki ayrı katalog tutar:

- `TRAINING_QUANTIZATIONS` (10 kayıt): bitsandbytes NF4, FP4 ve INT8, GPTQ, AWQ, HQQ,
  torchao-int8 ile quantize edilmemiş bf16, fp16 ve fp32.
- `EXPORT_QUANTIZATIONS` (41 kayıt): kademeli 31 GGUF biçimi (F32'den TQ2_0'a kadar)
  ile GPTQ, AWQ, FP8, torchao ve MLX.

Her eğitim kaydı hangi arka uçlarda (`cuda`, `mps`, `rocm`, `cpu`) çalıştığını ve önceden
quantize edilmiş bir taban model gerekip gerekmediğini belirtir. API iki kataloğu ayrı
uçlardan sunar: `/hardware/quantizations/training` ve `/hardware/quantizations/export`.

Geriye dönük uyumluluk için `quantization: "none"` değeri `none-bf16`'ya eşlenir
(`TRAINING_ALIASES`).

## Sonuçlar

- Arayüz iki ayrı seçici gösterir ve aralarındaki farkı açıklar.
- Listeyi backend süzdüğü için bitsandbytes biçimleri Apple Silicon'da sunulmaz. Biri yine
  de seçilirse kapasite hesabı onu `bitsandbytes_unavailable` engeliyle reddeder.
- Katalogların tutarlılığını testler sabitler: benzersiz anahtarlar, eğitim listesinde
  GGUF olmaması, tek yönde artan bir bit merdiveni (Q2 < Q3 < … < Q8) ve her kayıtta
  makul bir parametre başına bayt değeri.
