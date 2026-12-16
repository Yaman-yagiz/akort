# ADR-0010: Kullanıcı token'ları arayüzden girilir ve şifreli saklanır

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Hugging Face token'ı başlangıçta yalnızca `HF_TOKEN` ortam değişkeninden okunuyordu. Bu,
işletim sırları (veritabanı parolası, `SECRET_KEY`) için doğru yaklaşımdır ama HF token'ı
farklı bir şeydir:

- Bir **kullanıcı** sırrıdır, bir dağıtım sırrı değil. Kişiye bağlıdır, döner, iptal edilir.
- Kurulum sırasında henüz mevcut değildir; kullanıcı kapalı bir modele ihtiyaç duyduğunda
  ortaya çıkar.
- `.env` dosyasına yazmak, onu konteyner ortam listesine, `docker inspect` çıktısına ve
  kazara bir `git add -f` ihtimaline maruz bırakır.

Kullanıcının isteği açıktı: token gömülü gelmesin, arayüzden girilip saklansın.

## Karar

`secret_references` tablosuna iki sağlayıcı tanımlandı:

- `env` — sır yalnızca ortam değişkenindedir; satır sadece bir referanstır.
- `managed` — sır arayüzden girilmiştir ve `ciphertext` alanında **şifreli** durur.

Şifreleme `SECRET_KEY`'den HKDF-SHA256 ile türetilen bir anahtarla Fernet (AES-128-CBC +
HMAC-SHA256) kullanır. Fernet seçildi çünkü nonce/IV yönetimini elle yazmak bu proje için
gereksiz bir risktir. Türetmede ayrı bir `info` etiketi kullanılır, böylece JWT imzasıyla
aynı baytlar paylaşılmaz.

**Değer geri okunamaz.** API yalnızca şunu döndürür: tanımlı mı, kaynağı ne, ne zaman ve
kim tarafından değiştirildi, ve maskeli bir ipucu (`••••••••mnop`). Yöneticinin kendisi
bile token'ı arayüzden geri alamaz.

Yazma yetkisi `admin`'e aittir; durum bilgisini `researcher` ve `viewer` da okuyabilir —
aksi halde kapalı bir modeli neden seçemediklerini göremezlerdi.

Arayüzden yönetilebilecek sırlar bir **allowlist** ile sınırlıdır. `SECRET_KEY`,
PostgreSQL ve MinIO parolaları bu listede **değildir** ve API üzerinden değiştirilemez.

## Sonuçlar

- Öncelik sırası: arayüzden girilen değer → `HF_TOKEN` ortam değişkeni → yok. Ortam
  değişkeni bilinçli bir yedek olarak kalır (CI, başsız kurulum) ve varsayılan olarak boştur.
- `SECRET_KEY` değişirse mevcut şifreli sırlar çözülemez. Bu durumda `decrypt_secret`
  `None` döner, uygulama çökmez, kullanıcı token'ı yeniden girmeye yönlendirilir.
- Denetim kaydına yalnızca maskeli ipucu yazılır; değer denetim tablosunda da geçmez.
  Canlı sistemde doğrulandı: düz metin ne `secret_references` ne `audit_logs` içinde
  bulunuyor.
- Token değişince kapalı modellerin ön-uçuş sonucu ve tokenizer önbelleği geçersizleşir.
