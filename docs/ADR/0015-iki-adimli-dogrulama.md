# ADR-0015: Yerel hesaplar için iki adımlı doğrulama (TOTP)

**Durum:** Kabul · **Tarih:** 2026-10-02 · **İlgili:** [ADR-0013](0013-oidc-sso.md) (SSO)

## Bağlam

Platform ofis ağına açılırken yerel parolalı hesapların (özellikle acil durum yöneticisi)
tek etkeni paroladır. `docs/security.md` bunu "MFA: Yok" olarak taşıyordu. SSO
kullanan kurumda MFA'yı kimlik sağlayıcı yürütür (ADR-0013); ama SSO açık olsa da yerel
yönetici hesabı kalır ve o hesap en değerli hedeftir.

## Karar

1. **TOTP (RFC 6238)**: HMAC-SHA1, 6 hane, 30 sn. Bütün yaygın doğrulayıcı uygulamaların
   varsayılanı; başka değer bazı uygulamalarda sessizce yanlış kod üretir. Saat kayması
   için ±1 adım kabul edilir. Uygulama `app/core/totp.py`, RFC'nin resmi test
   vektörleriyle sınanır; harici kütüphane yoktur.
2. **Kurtarma kodları**: 10 adet, 10 karakter (karışan karakterler yok), tek kullanımlık.
   Yalnızca **anahtarlı özetleri** (HMAC-SHA256, `SECRET_KEY`'den türetilmiş alt
   anahtar) saklanır; veritabanı sızsa da çevrimdışı denenemez. Kodlar yalnızca üretildiği
   yanıtta görünür.
3. **Sır şifreli**: TOTP sırrı Fernet ile, MFA'ya özel alt anahtarla şifrelenir
   (`core/crypto`, `purpose`). Kurum token'larıyla aynı anahtarı paylaşmaz.
4. **Giriş iki adımlıdır ve parola tek başına oturum açmaz**: parola doğruysa 5 dakikalık
   bir ara belirteç (`type=mfa`) döner; erişim belirteci olarak kabul edilmez. Kod ya da
   kurtarma kodu doğrulanınca oturum açılır.
5. **Zorunluluk rol bazlıdır** (`MFA_REQUIRED_ROLES`: `admin`, `admin,researcher`, `*`).
   Varsayılan boş (isteğe bağlı): mevcut kurulumlar güncellemede kilitlenmez. Zorunlu
   rolde MFA'sı olmayan kullanıcı parolayla girince **oturum açılmadan** kurulum ekranına
   alınır (kurulum aynı ara belirteçle, `purpose=setup`). Politika sonradan açılırsa
   eski oturumun yenileme belirteci reddedilir. Zorunlu rolde MFA kapatılamaz.
6. **Kaba kuvvete karşı**: aynı TOTP adımı ikinci kez kabul edilmez; art arda
   `MFA_MAX_FAILED_ATTEMPTS` (5) hatalı kod ikinci adımı `MFA_LOCKOUT_MINUTES` (15)
   kilitler. Sayaç her hatada **kalıcı yazılır** (istek hatayla bittiği için oturum geri
   alınır; önce commit edilmezse kaba kuvvet hiç sayılmazdı). Hatalar ve kilit denetim
   kaydına yazılır (`auth.mfa_failed`, `auth.mfa_locked`).
7. **MFA açılınca diğer oturumlar kapanır**: MFA'sız açılmışlardı. İstek yapan oturum yeni
   belirteçle sürer.
8. **Kapatma** parola **ve** geçerli kod ister. **Yönetici sıfırlaması** (cihaz kayboldu)
   e-posta yazılarak onaylanır, hedefin bütün oturumlarını ve bekleyen ikinci adımını
   kapatır; yönetici kendi MFA'sını bu yoldan kaldıramaz.
9. **SSO kullanıcıları kapsam dışıdır**: MFA'yı kimlik sağlayıcı yürütür (Google 2 Adımlı
   Doğrulama, Entra koşullu erişim...). Zorunluluk onlara uygulanmaz.
10. **API token'ları MFA'yı yönetemez** (`auth` etiketi token'a kapalı). Token'lar ayrı
    kimliklerdir; MFA açılmadan önce üretilmiş token'lar çalışmaya devam eder (iptal
    Ayarlar'dan).

## Değerlendirilen ve seçilmeyenler

- **WebAuthn / donanım anahtarı (passkey):** oltalamaya dayanıklı ve daha güçlü; ama
  tarayıcı API'si güvenli bağlam (HTTPS) ve alan adı (RP ID) ister, kurum içi CA ile
  her makinede ayrı kurulum gerekir. TOTP her ortamda çalışır. İleride ikinci yöntem
  olarak eklenebilir.
- **E-posta/SMS kodu:** kurumda posta sunucusu ya da SMS ağ geçidi bağımlılığı ve zayıf
  güvenlik (SIM değişimi). Seçilmedi.
- **pyotp kütüphanesi:** 40 satırlık algoritma için bağımlılık eklemek yerine RFC test
  vektörleriyle sınanan kendi uygulamamız.

## Doğrulama

- `tests/test_mfa.py`: RFC 6238 vektörleri, pencere, tekrar kullanım, kurtarma kodu biçimi
  ve özeti, politika matrisi; gerçek Postgres/Redis ile: parolanın tek başına oturum
  açmaması, ara belirtecin erişim belirteci olmaması, kodun ve kurtarma kodunun bir kez
  çalışması, 5 hatada kilit (429 + Retry-After) ve denetim, açılınca diğer oturumların
  kapanması, kapatmanın parola ve kod istemesi, sırrın şifreli durması ve yanıtlara
  sızmaması, zorunlu rolde oturum açılmadan kurulum, yönetici sıfırlaması, API token'ının
  reddi.
- Arayüz: giriş adımları, zorunlu kurulum (kodlar kaydedilmeden oturum açılmaz), Ayarlar
  paneli ve yönetici sıfırlaması testleri; canlı tarayıcı gezintisi gerçek TOTP koduyla.
