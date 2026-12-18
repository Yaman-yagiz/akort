# ADR-0015: Yerel hesaplar için iki adımlı doğrulama (TOTP)

[English](0015-two-step-verification.md)

**Durum:** Kabul edildi · **Tarih:** 2026-10-02 · **İlgili:** [ADR-0013](0013-oidc-sso.tr.md) (SSO)

## Bağlam

Akort yerel ağdan erişilebilir olunca, acil durum yöneticisi dahil yerel hesapları
koruyan tek etken parola olur. Güvenlik modeli MFA'yı eksik olarak listeliyordu. SSO
kullanılan yerlerde MFA'yı kimlik sağlayıcı yürütür ([ADR-0013](0013-oidc-sso.tr.md));
ama SSO açıkken bile yerel yönetici hesabı durur ve en değerli hedef odur.

## Karar

1. TOTP (RFC 6238): HMAC-SHA1, 6 hane, 30 saniye. Bunlar yaygın doğrulayıcı
   uygulamaların hepsinin varsayılanıdır; başka değerlerde bazı uygulamalar sessizce yanlış
   kod üretir. Saat kayması için bir adım öncesi ve sonrası kabul edilir. Uygulama,
   `app/core/totp.py`, RFC'nin resmi test vektörleriyle test edilir ve dış kütüphane
   kullanmaz.
2. Kurtarma kodları: her biri 10 karakterlik (karıştırılabilecek karakterler olmadan),
   tek kullanımlık 10 kod. Yalnızca anahtarlı özetleri saklanır (`SECRET_KEY`'den türetilen
   bir alt anahtarla HMAC-SHA256); veritabanı sızsa bile kodlar çevrimdışı denenemez.
   Kodlar yalnızca onları üreten yanıtta görünür.
3. TOTP sırrı, MFA'ya özel bir alt anahtarla Fernet ile şifrelenir (`core/crypto`,
   `purpose`). Saklanan kullanıcı token'larıyla ([ADR-0010](0010-encrypted-user-secrets.tr.md))
   anahtar paylaşmaz.
4. Giriş iki adımlıdır ve parola tek başına oturum açmaz. Doğru parola, 5 dakikalık bir ara
   belirteç (`type=mfa`) döndürür; bu belirteç erişim belirteci olarak kabul edilmez. Oturum,
   kod ya da kurtarma kodu doğrulanınca açılır.
5. Zorunluluk role göre `MFA_REQUIRED_ROLES` ile belirlenir (örneğin `admin`,
   `admin,researcher` ya da `*`). Varsayılan boştur, yani MFA isteğe bağlıdır ve mevcut
   kurulumlar bir güncellemeyle kilitlenmez. Zorunlu bir roldeki, MFA'sı olmayan bir
   kullanıcı parolayla giriş yaptığında oturum açılmadan kurulum ekranına alınır (kurulum
   aynı ara belirteci `purpose=setup` ile kullanır). Politika sonradan açılırsa eski bir
   oturumun yenileme belirteci reddedilir. Zorunlu bir rolde MFA kapatılamaz.
6. Kaba kuvvet denemeleri sınırlanır. Aynı TOTP adımı ikinci kez kabul edilmez ve art arda
   `MFA_MAX_FAILED_ATTEMPTS` (5) yanlış kod, ikinci adımı `MFA_LOCKOUT_MINUTES` (15)
   boyunca kilitler. Hata sayacı her başarısızlıkta kalıcı olarak yazılır: istek bir
   hatayla bittiği için oturumu geri alınır, önce commit edilmezse denemeler hiç
   sayılmazdı. Başarısızlıklar ve kilit denetim kaydına yazılır (`auth.mfa_failed`,
   `auth.mfa_locked`).
7. MFA açılınca kullanıcının diğer oturumları kapanır, çünkü MFA olmadan açılmışlardı.
   İsteği yapan oturum yeni bir belirteçle devam eder.
8. MFA'yı kapatmak parola ve geçerli bir kod gerektirir. Yönetici sıfırlaması (kaybolan
   cihaz için) kullanıcının e-posta adresi yazılarak onaylanır; o kullanıcının bütün
   oturumlarını ve bekleyen ikinci adımı kapatır. Yönetici kendi MFA'sını bu yolla
   kaldıramaz.
9. SSO kullanıcıları kapsam dışıdır: MFA'larını kimlik sağlayıcıları yürütür (Google 2
   Adımlı Doğrulama, Entra koşullu erişim ve benzerleri) ve zorunluluk onlara uygulanmaz.
10. API token'ları MFA'yı yönetemez (`auth` etiketi token'lara kapalıdır). Token'lar ayrı
    kimliklerdir; MFA açılmadan önce oluşturulmuş token'lar Ayarlar'dan iptal edilene kadar
    çalışmaya devam eder.

## Değerlendirilip seçilmeyenler

- WebAuthn ve donanım anahtarı (passkey) oltalamaya dayanıklıdır ve daha güçlüdür. Ama
  tarayıcı API'si güvenli bağlam (HTTPS) ve bir alan adı (RP ID) ister; iç bir CA ile her
  makinenin ayrı kurulum gerektirir. TOTP her ortamda çalışır. WebAuthn ileride ikinci bir
  yöntem olarak eklenebilir.
- E-posta ya da SMS kodu, kurumda bir posta sunucusuna ya da SMS geçidine bağımlılık
  getirir ve güvenliği zayıftır (SIM değiştirme saldırısı).
- pyotp kütüphanesi: yaklaşık 40 satırlık bir algoritma için yeni bir bağımlılık eklemek
  yerine RFC vektörleriyle test edilmiş kendi uygulamamız tercih edildi.

## Doğrulama

- `tests/test_mfa.py` RFC 6238 vektörlerini, zaman penceresini, yeniden kullanımı, kurtarma
  kodlarının biçimini ve özetini ve politika matrisini kapsar. Gerçek Postgres ve Redis'e
  karşı şunları denetler: parolanın tek başına oturum açmaması, ara belirtecin erişim
  belirteci olmaması, kodun ve kurtarma kodunun yalnızca bir kez çalışması, 5 hatadan sonra
  kilit (429 ve Retry-After) ve denetim kayıtları, MFA açılınca diğer oturumların kapanması,
  kapatmanın parola ve kod istemesi, sırrın şifreli kalması ve yanıtlara sızmaması, zorunlu
  rolde oturumsuz kurulum, yönetici sıfırlaması ve API token'ının reddedilmesi.
- Arayüzde testler giriş adımlarını, zorunlu kurulumu (kodlar kaydedilene kadar oturum
  yok), Ayarlar panelini ve yönetici sıfırlamasını kapsar. Akış ayrıca gerçek bir TOTP
  koduyla tarayıcıda baştan sona denendi.
