# ADR-0013: Keycloak barındırmadan, bir OIDC istemcisiyle tek oturum açma

[English](0013-oidc-sso.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09 · **Yerini aldığı:** [ADR-0004](0004-in-app-jwt-instead-of-keycloak.tr.md) (kısmen)

## Bağlam

[ADR-0004](0004-in-app-jwt-instead-of-keycloak.tr.md) tek kişilik bir kurulum için
Keycloak'ı çıkarmış ve OIDC'yi "bu sürümde uygulanmadı" notuyla açık bir kapı olarak
bırakmıştı. Akort'u bir ekip ya da kurum için kurmak bu varsayımı değiştirir: kullanıcılar
zaten bir kimlik sağlayıcıda (IdP) tanımlıdır, örneğin Entra ID, Okta, Google Workspace
ya da kurumun kendi Keycloak'ı. Onlara ikinci bir parola vermek güvenlik açısından kötüdür,
çünkü ayrılan birinin erişimini birinin elle kapatması gerekir; uyumluluk açısından da
kötüdür.

Bu karar ADR-0004'ü açıkça yeniden açar. ADR-0004'ün gerekçelerinden hangilerinin hâlâ
geçerli olduğu, hangilerinin olmadığı aşağıda yazılıdır.

## Karar

1. Akort bir OIDC istemcisi olur; kimlik sağlayıcı barındırmaz. Keycloak compose
   dosyalarına eklenmez, çünkü ADR-0004'ün kaynak gerekçesi (GPU ile yarışan ek bir JVM
   servisi) hâlâ geçerlidir. Kurum kendi IdP'sini getirir.
2. Akış, sunucu tarafında PKCE (S256) ile Authorization Code'dur. İstemci sırrı yalnızca
   backend'de kalır.
3. Akort yine kendi JWT'sini üretir. IdP yalnızca "bu kişi kim" sorusunu yanıtlar; oturum,
   yenileme rotasyonu ve RBAC, ADR-0004'teki gibi uygulamanın içinde kalır.
4. SSO varsayılan olarak kapalıdır (`OIDC_ISSUER` boş). SSO açıkken yerel hesaplar
   parolayla giriş yapmaya devam eder; böylece her zaman bir acil durum yöneticisi vardır.

## Güvenlik kararları

| Risk | Önlem |
|---|---|
| CSRF, oturum sabitleme | `state` Redis'te 10 dakika yaşar ve okunduğu anda silinir (tek kullanımlık) |
| ID belirtecinin yeniden oynatılması | `nonce` state ile birlikte saklanır ve belirteçteki değerle karşılaştırılır |
| Sahte belirteç | İmza IdP'nin JWKS anahtarlarıyla doğrulanır; `iss`, `aud` ve `exp` denetlenir |
| Belirtecin URL'den sızması | Geri dönüş adresi belirteç değil, 60 saniyelik tek kullanımlık bir devir kodu taşır; arayüz bunu bir POST ile belirtece çevirir |
| Yerel hesabın ele geçirilmesi | IdP'de e-postasını değiştirebilen biri yerel yönetici hesabına bağlanamaz: varsayılan olarak otomatik eşleştirme yoktur (`oidc_local_account_exists`). Kimlik e-posta değil, `(issuer, subject)` ikilisidir |
| IdP'de devre dışı bırakılan kişi | SSO kullanıcısı yerel parolayla giriş yapamaz; erişim IdP hesabıyla birlikte kapanır |
| Gruptan çıkarılan kişi | Bir rol claim'i (`OIDC_ROLE_CLAIM`) tanımlıysa IdP belirleyicidir: eşlenmiş bir gruptan çıkarılan kişi bir sonraki girişte rolünü kaybeder; eşlenmiş grubu kalmazsa varsayılan rolü alır |
| Alan adı | `OIDC_ALLOWED_DOMAINS` ile yalnızca kurumun e-posta adresleri |
| İzlere sızma | OIDC geri dönüş ucu OpenTelemetry izlemesinin dışında tutulur, çünkü sorgu metni yetkilendirme kodunu taşır |

## Yapılmayanlar ve nedenleri

- SCIM (kullanıcıların otomatik açılıp kapatılması) yok. IdP'nin Akort'ta kullanıcı
  oluşturup devre dışı bırakabilmesi için Akort'ta ayrı bir sunucu ucu kümesi ve her IdP
  için ayrı yapılandırma gerekir. Bunun yerine şu var: kullanıcı ilk SSO girişinde
  oluşturulur ve IdP'de devre dışı bırakılınca giriş yapamaz. Ancak Akort'taki kaydı ve
  API token'ları otomatik olarak kapatılmaz. Bir API token'ı IdP oturumundan bağımsızdır:
  IdP'de devre dışı bırakılan kişinin token'ı, bir yönetici kullanıcıyı Akort'ta pasife
  alana (pasif kullanıcının token'ları reddedilir) ya da token'ı iptal edene kadar çalışır.
  Bu bilinçli bir sınırdır. Token'ların en fazla 365 günlük ömrü bunu sınırlar; işten
  ayrılma sürecine "Akort'ta pasife al" adımı eklenmelidir.
- SAML yok. Hedeflenen bütün IdP'ler OIDC konuşur; iki protokol iki saldırı yüzeyi
  demektir.
- Oturumun IdP tarafından sonlandırılması (back-channel logout) yok. Akort erişim
  belirteci 30 dakikada sona erer ve kullanıcının durumu her yenilemede yeniden okunur.
- SSO kullanıcılarının MFA'sı IdP'nin işidir. Yerel hesaplar için iki adımlı doğrulama
  sonradan geldi ([ADR-0015](0015-two-step-verification.tr.md)).

## Doğrulama

- `tests/test_oidc.py` gerçek RSA imzalı belirteçlerle şunları kapsar: state'in yeniden
  oynatılması, başka bir anahtarla atılmış imza, nonce uyuşmazlığı, yerel hesabın ele
  geçirilmesi, SSO'nun yerel parolayla atlatılması, gruptan çıkarılma ve yapılandırma
  ucunun sır sızdırmaması.
- Uçtan uca denemede `mock-oauth2-server` gerçek bir IdP olarak kullanıldı. Bütün giriş
  akışı, rol eşleme, URL'de belirteç olmaması, yeniden oynatılan devir kodunun reddedilmesi
  ve SSO kullanıcısının yerel parolayla giriş yapamaması denetlendi.

## Sonuçlar

- ADR-0004 "kısmen yerini yenisine bıraktı" olarak işaretlendi: uygulama içi JWT ve RBAC
  geçerliliğini korur, "OIDC uygulanmadı" satırı artık geçerli değildir.
- Yeni ayarlar, `.env.example` içinde açıklamalarıyla: `OIDC_ISSUER`, `OIDC_CLIENT_ID`,
  `OIDC_CLIENT_SECRET`, `OIDC_REDIRECT_URI`, `OIDC_FRONTEND_URL`, `OIDC_ROLE_CLAIM`,
  `OIDC_ROLE_MAP`, `OIDC_ALLOWED_DOMAINS` ve `OIDC_DEFAULT_ROLE` (varsayılan `viewer`).
