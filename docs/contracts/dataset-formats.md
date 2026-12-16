# Veri Seti Format Sözleşmeleri

Her şablon kabul ettiği formatı açıkça bildirir. **Doğrulama yükleme anında yapılır**,
eğitim başlarken değil. Geçersiz bir versiyon `invalid` olur ve satır düzeyinde hata
listesi gösterilir.

Tüm formatlar JSONL'dir (her satır bir JSON nesnesi, UTF-8).

## text-classification

```json
{"text": "GET /admin?id=1 OR 1=1 HTTP/1.1\" 200 4821", "label": "sql_injection"}
```

**Doğrulama:** `text` zorunlu ve en az 3 karakter; `label` zorunlu (metin veya sayı);
sınıf dağılımı, etiket kümesi tutarlılığı, karakter uzunluğu dağılımı hesaplanır.

**Uyarılar:** tek sınıf (`single_class`); azınlık sınıfı %1'in altındaysa
`severe_class_imbalance` — bu durumda değerlendirmede accuracy vurgulanmaz.

## LLM SFT — üç format, üç ayrı doğrulayıcı

### instruction

```json
{"instruction": "Bu log satırında hangi saldırı türü var?",
 "input": "GET /admin?id=1 OR 1=1",
 "output": "SQL enjeksiyonu belirtisi var."}
```

`instruction` ve `output` boş olamaz; `input` metin veya `null`.

### messages (OpenAI)

```json
{"messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}]}
```

**Rol sırası doğrulaması:** `system` yalnızca ilk mesaj olabilir; konuşma `user` ile
başlar, `assistant` ile biter; aynı rol art arda gelemez; hiçbir içerik boş olamaz.
Geçerli roller: `system`, `user`, `assistant`, `tool`.

### sharegpt

```json
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
```

`from` değerleri `messages` rollerine eşlenir (`human→user`, `gpt→assistant`) ve aynı
sıra kuralları uygulanır.

### Tokenize sonrası doğrulama

Tokenizasyon önizlemesi (eğitim öncesi zorunlu adım) tüm veri setinde token uzunluğu
dağılımını ve `max_seq_length` üstü örnek oranını raporlar. Oran %10'u aşarsa uyarı
gösterilir.

## embedding-triplet

```json
{"anchor": "...", "positive": "...", "negative": "... | null"}
```

`anchor` ve `positive` zorunlu. Hiç negatif yoksa `no_hard_negatives` uyarısı verilir
(bu durumda MultipleNegativesRankingLoss kullanılmalıdır).

## asr-manifest (ses)

```json
{"audio_path": "clips/0001.wav", "text": "merhaba dünya", "duration": 2.5,
 "speaker_id": "spk_01", "sample_rate": 16000, "language": "tr"}
```

**Yapısal doğrulama:** `audio_path` göreli olmalıdır (mutlak yol ve `..` reddedilir),
tekrar edemez; `duration` 0–3600 sn; `sample_rate` pozitif; `text` ve `language` zorunlu.

**Dosya analizi** (CPU worker, `analyze_audio_dataset`): toplam süre, süre histogramı,
sample rate dağılımı, mono/stereo oranı, kırık/okunamayan dosya listesi, sessizlik oranı,
konuşmacı dağılımı, metin uzunluğu/süre oranı aykırı değerleri, manifest süresi ile
gerçek süre uyuşmazlıkları.

## audio-classification

```json
{"audio_path": "clips/0001.wav", "label": "alarm", "duration": 2.5}
```

## Split determinizmi

Split'ler `DatasetVersion` oluşturulurken **bir kez** hesaplanır ve `_splits.jsonl`
manifest'i olarak MinIO'ya yazılır; her run'da yeniden hesaplanmaz.

- Satır anahtarı, satırın **içeriğinin** kanonik JSON'unun SHA-256'sıdır — satır sırası
  değişse bile aynı satır aynı split'e düşer.
- `split_hash`, split atamalarının ve split konfigürasyonunun deterministik hash'idir.
- İki run'ın karşılaştırılabilir olması için `content_hash` **ve** `split_hash` eşit
  olmalıdır; UI farklı split'li run'ları karşılaştırırken uyarı gösterir.
- Tabakalı (`stratify_by`) split her sınıfı ayrı böler; küçük sınıflarda en az bir örnek
  train'de kalır.
- Gruplu (`group_by`) split, aynı gruptaki (örneğin aynı konuşmacı) tüm örnekleri aynı
  bölüme koyar.
- Dosya rolleri (`train`/`validation`/`test`) verilmişse split bunlardan okunur ve
  yeniden hesaplanmaz (`source: explicit_files`).

## Sızıntı (leakage) taraması

Train ile validation/test arasında yakın kopya taraması yapılır: normalize edilmiş
5-gram shingle'lar üzerinde MinHash + LSH (eşik varsayılan 0.80). Normalizasyon: Unicode
NFKC, küçük harf, noktalama temizliği, fazla boşluk.

Bulunan çakışmalar `DatasetVersion.stats_json.leakage` altına yazılır ve UI'da uyarı
olarak gösterilir; eğitim ön-uçuş kontrolü de bunu `split_leakage` uyarısı olarak
tekrarlar. Ayrıca veri setinin kendi içindeki birebir tekrarlar sayılır.

## Yükleme

- Küçük dosyalar: `POST /api/v1/dataset-versions/{id}/files` (tek adım).
- Büyük dosyalar: çok parçalı yükleme — `uploads` → `chunks/{n}` → `complete`.
  Son parça dışındaki her parça en az 5 MiB olmalıdır (MinIO kısıtı).
- Yarım kalan yüklemeler 24 saat sonra iptal edilir ve MinIO'daki parçaları silinir.
- Doğrulama tamamlanınca versiyon **immutable** olur; yeni dosya eklenemez.
