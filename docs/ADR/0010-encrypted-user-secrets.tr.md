# ADR-0010: Kullanıcı token'ları arayüzden girilir ve şifreli saklanır

[English](0010-encrypted-user-secrets.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Başta Hugging Face token'ı yalnızca `HF_TOKEN` ortam değişkeninden okunuyordu. Bu,
veritabanı parolası ya da `SECRET_KEY` gibi işletim sırları için doğru yaklaşımdır; ama HF
token'ı başka türden bir sırdır:

- Kuruluma değil, bir kullanıcıya aittir. Bir kişinin malıdır; o kişi onu yeniler ve
  iptal eder.
- Kurulum anında henüz yoktur. Biri kısıtlı (gated) bir model istediğinde gerekir.
- `.env`'e yazılırsa konteynerin ortam listesinde, `docker inspect` çıktısında ve kazara
  yapılan bir `git add -f`'te açığa çıkar.

Bu yüzden kurulumla birlikte hiçbir token gelmez: kullanıcı onu arayüzden girer, Akort
saklar.

## Karar

`secret_references` tablosunda iki sağlayıcı vardır:

- `env`: sır yalnızca bir ortam değişkenindedir; satır yalnızca bir referanstır.
- `managed`: sır arayüzden girilmiştir ve `ciphertext` alanında şifreli tutulur.

Şifreleme, `SECRET_KEY`'den HKDF-SHA256 ile türetilen bir anahtarla Fernet (AES-128-CBC
ve HMAC-SHA256) kullanır. Fernet seçildi, çünkü nonce ve IV'yi elle yönetmek bu projenin
almasına gerek olmayan bir risktir. Türetmede ayrı bir `info` etiketi kullanılır; böylece
anahtar, JWT imzalama anahtarıyla aynı baytları paylaşmaz.

Değer geri okunamaz. API yalnızca şunları döner: ayarlı olup olmadığı, kaynağı, ne zaman
ve kim tarafından değiştirildiği ve maskelenmiş bir ipucu (`••••••••mnop`). Bir yönetici
bile token'ı arayüzden geri alamaz.

Yazma yetkisi `admin`'dedir. `researcher` ve `viewer` durumu okuyabilir; yoksa kısıtlı bir
modeli neden seçemediklerini göremezlerdi. [ADR-0017](0017-rbac.tr.md)'den beri bir sırrı
değiştirmek `credentials:manage` yetkisini gerektirir ve oturum açmış her kullanıcı durumu
okuyabilir.

Arayüzden yönetilebilecek sırları bir izin listesi sınırlar. `SECRET_KEY` ile PostgreSQL ve
MinIO parolaları bu listede değildir ve API üzerinden değiştirilemez.

## Sonuçlar

- Öncelik sırası: arayüzden girilen değer, sonra `HF_TOKEN` ortam değişkeni, sonra hiçbiri.
  Ortam değişkeni bilinçli bir yedek olarak kalır (CI, arayüzsüz kurulumlar) ve varsayılan
  olarak boştur.
- `SECRET_KEY` değişirse saklanan sırlar artık çözülemez. Bu durumda `decrypt_secret`
  `None` döner, uygulama çökmez ve kullanıcıdan token'ı yeniden girmesi istenir.
- Denetim kaydına yalnızca maskelenmiş ipucu yazılır. Çalışan bir kurulumda denendi: açık
  metin ne `secret_references`'ta ne de `audit_logs`'ta bulunuyor.
- Token değişince kısıtlı modeller için önbelleğe alınmış ön kontrol sonucu ve tokenizer
  önbelleği geçersiz kılınır.
