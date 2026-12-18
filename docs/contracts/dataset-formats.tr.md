# Veri seti formatları

[English](dataset-formats.md)

Her şablon kabul ettiği formatı belirtir. **Doğrulama yükleme anında yapılır**, eğitim
başlarken değil: geçersiz bir versiyon `invalid` durumuna geçer ve arayüz satır satır
bir hata listesi gösterir.

Bütün formatlar JSONL'dir: her satırda bir JSON nesnesi, UTF-8.

## text-classification

```json
{"text": "GET /admin?id=1 OR 1=1 HTTP/1.1\" 200 4821", "label": "sql_injection"}
```

Doğrulama: `text` zorunludur ve en az 3 karakter olmalıdır; `label` zorunludur (metin ya
da sayı). Sınıf dağılımı, etiket kümesinin tutarlılığı ve metin uzunluklarının dağılımı
hesaplanır.

Uyarılar: tek sınıf varsa `single_class`; en küçük sınıf %1'in altındaysa
`severe_class_imbalance`. Bu durumda değerlendirme ağırlığı doğruluğa (accuracy) vermez.

## LLM SFT: her biri kendi doğrulayıcısıyla üç format

### instruction

```json
{"instruction": "Which attack type is in this log line?",
 "input": "GET /admin?id=1 OR 1=1",
 "output": "There are signs of SQL injection."}
```

`instruction` ve `output` boş olamaz; `input` metin ya da `null` olur.

### messages (OpenAI)

```json
{"messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}]}
```

Rollerin sırası denetlenir: `system` yalnızca ilk mesaj olabilir, konuşma `user` ile
başlar ve `assistant` ile biter, aynı rol arka arkaya iki kez gelemez. Hiçbir içerik boş
olamaz. Geçerli roller: `system`, `user`, `assistant`, `tool`.

### sharegpt

```json
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
```

`from` değerleri `messages` rollerine eşlenir (`human→user`, `gpt→assistant`) ve aynı
sıra kuralları geçerlidir.

### Tokenizasyondan sonra doğrulama

Eğitimden önce zorunlu bir adım olan tokenizasyon önizlemesi, bütün veri seti üzerinde
token uzunluklarının dağılımını ve `max_seq_length` değerinden uzun örneklerin oranını
raporlar. Bu oran %10'u aşarsa bir uyarı gösterilir.

## embedding-triplet

```json
{"anchor": "...", "positive": "...", "negative": "... | null"}
```

`anchor` ve `positive` zorunludur. Veri setinde hiç negatif örnek yoksa
`no_hard_negatives` uyarısı verilir; bu durumda MultipleNegativesRankingLoss ile eğitin.

## asr-manifest (ses)

```json
{"audio_path": "clips/0001.wav", "text": "merhaba dünya", "duration": 2.5,
 "speaker_id": "spk_01", "sample_rate": 16000, "language": "tr"}
```

Yapısal doğrulama: `audio_path` göreli olmalıdır (mutlak yollar ve `..` reddedilir) ve
tekrarlanamaz; `duration` 0 ile 3600 saniye arasındadır; `sample_rate` pozitiftir;
`text` ve `language` zorunludur.

Dosya analizi (CPU worker'ı, `analyze_audio_dataset`): toplam süre, süre histogramı,
örnekleme hızlarının dağılımı, mono/stereo oranı, bozuk ya da okunamayan dosyaların
listesi, sessizlik oranı, konuşmacı dağılımı, metin uzunluğunun süreye oranındaki aykırı
değerler ve manifestteki süre ile gerçek süre arasındaki uyuşmazlıklar.

## audio-classification

```json
{"audio_path": "clips/0001.wav", "label": "alarm", "duration": 2.5}
```

## Bölmenin (split) belirlenimciliği

Bölmeler `DatasetVersion` oluşturulurken **bir kez** hesaplanır ve MinIO'ya
`_splits.jsonl` manifesti olarak yazılır. Her koşuda yeniden hesaplanmaz.

- Bir satırın anahtarı, satır **içeriğinin** kanonik JSON'unun SHA-256 değeridir; satır
  sırası değişse bile aynı satır aynı bölüme düşer.
- `split_hash`, bölüm atamalarının ve bölme ayarının belirlenimci bir hash'idir.
- İki koşu ancak hem `content_hash` **hem de** `split_hash` aynıysa karşılaştırılabilir.
  Farklı bölmelerle eğitilmiş koşuları karşılaştırdığınızda arayüz bir uyarı gösterir.
- Tabakalı bölme (`stratify_by`) her sınıfı ayrı böler; küçük sınıflarda en az bir örnek
  train'de kalır.
- Gruplu bölme (`group_by`), bir grubun bütün örneklerini (örneğin aynı konuşmacıyı)
  aynı bölüme koyar.
- Dosyaların rolleri (`train`/`validation`/`test`) verilmişse bölme bu rollerden okunur
  ve yeniden hesaplanmaz (`source: explicit_files`).

## Sızıntı taraması

Train ile validation/test arasında bir yakın kopya taraması yapılır: normalize edilmiş
5-gram shingle'lar üzerinde LSH ile MinHash, varsayılan eşik 0.80. Normalizasyon:
Unicode NFKC, küçük harf, noktalama işaretlerinin ve fazla boşlukların atılması.

Bulunan örtüşmeler `DatasetVersion.stats_json.leakage` altına yazılır ve arayüzde uyarı
olarak gösterilir; eğitimin ön-uçuş kontrolü bunu `split_leakage` uyarısı olarak
tekrarlar. Veri setinin kendi içindeki birebir kopyalar da sayılır.

## Yükleme

- Küçük dosyalar: `POST /api/v1/dataset-versions/{id}/files`, tek adımda.
- Büyük dosyalar: çok parçalı (multipart) yükleme, `uploads` → `chunks/{n}` →
  `complete`. Sonuncusu dışında her parça en az 5 MiB olmalıdır (MinIO kısıtı).
- Tamamlanmamış yüklemeler 24 saat sonra iptal edilir ve MinIO'daki parçaları silinir.
- Doğrulama tamamlanınca versiyon **değiştirilemez** hale gelir: yeni dosya eklenemez.
