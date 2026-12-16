# ADR-0013: Kurumsal SSO — Keycloak'ı barındırmadan OIDC istemcisi

**Durum:** Kabul · **Tarih:** 2026-09 · **Değiştirdiği:** [ADR-0004](0004-keycloak-cikarildi.md) (kısmen)

## Bağlam

ADR-0004, tek kişilik bir ev laboratuvarı için Keycloak'ı çıkarmış ve OIDC'yi "bu
sürümde implement edilmez" diye açık bir kapı olarak bırakmıştı. Ürün planının Faz 5'i
(kurumsal katman) bu varsayımı değiştirdi: platform bir ekibe ya da bir kuruma
kurulduğunda kullanıcılar zaten bir kimlik sağlayıcısında (Entra ID, Okta, Google
Workspace, kurumun kendi Keycloak'ı) yaşıyor. Onlara ikinci bir parola vermek hem
güvenlik (işten ayrılan kişinin erişimi elle kapatılmalı) hem de uyum açısından kötü.

Bu karar **sessizce değil**, açıkça yeniden açılıyor: ADR-0004'ün gerekçelerinden hangisi
hâlâ geçerli, hangisi değil, aşağıda yazıyor.

## Karar

1. Platform bir **OIDC istemcisi** olur; bir kimlik sağlayıcısı **barındırmaz**. Keycloak
   compose'a eklenmez — ADR-0004'ün kaynak gerekçesi (GPU ile yarışan ek JVM servisi)
   hâlâ geçerli. Kurum kendi IdP'sini getirir.
2. Akış: **Authorization Code + PKCE (S256)**, sunucu tarafında. İstemci sırrı yalnızca
   backend'de durur.
3. Platform yine **kendi JWT'sini** verir. IdP yalnızca "bu kişi kim" sorusunu yanıtlar;
   oturum, refresh rotasyonu ve RBAC ADR-0004'teki gibi uygulama içindedir.
4. SSO **varsayılan kapalıdır** (`OIDC_ISSUER` boş). Yerel parola girişi, SSO açıkken de
   yerel hesaplar için çalışır (acil durum yöneticisi).

## Güvenlik kararları

| Risk | Karşılık |
|---|---|
| CSRF / oturum sabitleme | `state` Redis'te 10 dk, **okunurken silinir** (tek kullanımlık) |
| ID token yeniden oynatma | `nonce` state ile birlikte saklanır ve token'daki ile karşılaştırılır |
| Sahte token | İmza IdP'nin JWKS'iyle doğrulanır; `iss`, `aud`, `exp` denetlenir |
| Token'ın URL'de sızması | Geri dönüşte URL'ye token değil, **60 sn'lik tek kullanımlık devir kodu** konur; arayüz onu POST ile token'a çevirir |
| Yerel hesabın ele geçirilmesi | IdP'de e-postasını değiştirebilen biri yerel yönetici hesabına bağlanamaz: **varsayılan olarak otomatik bağlama yoktur** (`oidc_local_account_exists`). Kimlik `(issuer, subject)` çiftidir, e-posta değil |
| IdP'de kapatılan kişi | SSO kullanıcısı yerel parolayla giremez; erişim IdP'yle birlikte kapanır |
| Gruptan çıkarılan kişi | Rol iddiası (`OIDC_ROLE_CLAIM`) varsa IdP **yetkilidir**: eşlenmiş gruptan çıkan kişi bir sonraki girişte rolünü kaybeder. (İlk sürümde eşleşme boş dönünce eski roller korunuyordu; test ile yakalandı.) |
| Etki alanı | `OIDC_ALLOWED_DOMAINS` ile yalnızca kurum e-postaları |
| İzlerde sızma | OIDC geri dönüş ucu OpenTelemetry izinden hariçtir: sorgu dizesi yetkilendirme kodu taşır |

## Uygulanmayanlar ve nedenleri

- **SCIM (otomatik kullanıcı sağlama/silme): yok.** SCIM, IdP'nin platforma kullanıcı
  açıp kapatması için platformda ayrı bir sunucu uç noktası kümesi ve IdP başına
  yapılandırma ister. Bu sürümde karşılığı: kullanıcı ilk SSO girişinde oluşur, IdP'de
  kapatılınca giremez; ama platformdaki kaydı ve API token'ları kendiliğinden
  **kapanmaz**. Bir API token'ı IdP oturumundan bağımsızdır: IdP'de kapatılan kişinin
  token'ı, yönetici kullanıcıyı platformda pasifleştirene (pasif kullanıcının
  token'ları reddedilir) ya da token'ı iptal edene kadar çalışır. Bu bilinçli bir
  sınırdır; token'ların en fazla 365 günlük ömrü onu sınırlar ve işten çıkış
  prosedürüne "platformda pasifleştir" adımı eklenmelidir.
- **SAML: yok.** Hedef IdP'lerin tümü OIDC konuşuyor; iki protokol iki saldırı yüzeyi.
- **Oturumun IdP'den geri çekilmesi (back-channel logout): yok.** Platform access
  token'ı 30 dakikada dolar; refresh'te kullanıcının durumu yeniden okunur.
- **MFA:** SSO kullanıcıları için IdP'nin sorumluluğundadır. Yerel hesaplar için TOTP
  2026-10-02'de eklendi ([ADR-0015](0015-iki-adimli-dogrulama.md)).

## Doğrulama

- `tests/test_oidc.py`: gerçek RSA imzalı token'larla state tekrarı, başka anahtarla
  imza, nonce uyuşmazlığı, yerel hesap ele geçirme, yerel parolayla atlatma, gruptan
  çıkarılma ve yapılandırma ucunun sır sızdırmaması.
- Canlı: `mock-oauth2-server` gerçek bir IdP olarak çalıştırıldı; tam giriş akışı, rol
  eşlemesi, URL'de token olmaması, devir kodu tekrarının reddi ve SSO kullanıcısının
  yerel parolayla giremeyişi doğrulandı.

## Sonuçlar

- ADR-0004 "kısmen değiştirildi" olarak işaretlenir: uygulama içi JWT ve RBAC geçerli;
  "OIDC implement edilmez" maddesi geçersiz.
- Yeni ayarlar: `OIDC_ISSUER`, `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET`,
  `OIDC_REDIRECT_URI`, `OIDC_FRONTEND_URL`, `OIDC_ROLE_CLAIM`, `OIDC_ROLE_MAP`,
  `OIDC_ALLOWED_DOMAINS`, `OIDC_DEFAULT_ROLE` (varsayılan `viewer`) — `.env.example`.
