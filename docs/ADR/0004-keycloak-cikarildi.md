# ADR-0004: Keycloak yerine uygulama içi JWT

**Durum:** Kısmen değiştirildi — [ADR-0013](0013-oidc-sso.md) · **Tarih:** 2026-09

> OIDC istemcisi ADR-0013 ile eklendi. Uygulama içi JWT ve refresh rotasyonu bu kayıttaki
> gibi geçerlidir; "OIDC bu sürümde implement edilmez" maddesi geçersizdir. "Üç rol"
> modeli [ADR-0017](0017-rbac.md) ile yetki kataloğu, hazır/özel roller ve proje rollerine
> geçti. Keycloak hâlâ barındırılmaz.

## Bağlam

Ev makinesinde, kapalı ağda, az sayıda kullanıcı (başlangıçta tek kişi) çalışacak. Harici
bir kimlik sağlayıcısı (Keycloak) tam teşekküllü OIDC, federasyon ve kullanıcı yönetimi
sunuyor ama kendi veritabanı, kendi JVM'i ve kendi yükseltme döngüsüyle geliyor.

## Karar

FastAPI içinde JWT (access + refresh, rotasyonlu), argon2 parola hash'i ve veritabanında
RBAC kullanılır. Kimlik doğrulama mantığı `AuthProvider` arayüzü arkasında soyutlanır.

## Gerekçe

- **Ölçek uyumu:** Üç rol ve birkaç kullanıcı için Keycloak'ın işletme maliyeti kazanımdan
  büyük.
- **Kaynak:** Tek makinede GPU eğitimiyle yarışan her ek servis bellek ve CPU alıyor.
- **Geri dönüşü açık bir kapı:** `AuthProvider` arayüzü sayesinde ileride bir OIDC
  sağlayıcısı eklenebilir; bu sürümde **implement edilmez**.

## Sonuçlar

- Refresh token'lar rotasyonludur ve `jti` ile veritabanında izlenir; yeniden kullanım
  girişimi kullanıcının tüm token'larını iptal eder.
- `SECRET_KEY` değişirse tüm oturumlar geçersiz olur.
- Parola politikası minimumdur (en az 8 karakter); kurumsal politika gerekirse
  `AuthProvider` içinde uygulanır.
- MFA, parola sıfırlama e-postası ve hesap kilitleme **yoktur** — bkz.
  `docs/security.md`.
