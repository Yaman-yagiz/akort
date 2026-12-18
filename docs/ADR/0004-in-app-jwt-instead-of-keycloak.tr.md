# ADR-0004: Keycloak yerine uygulama içi JWT

[English](0004-in-app-jwt-instead-of-keycloak.md)

**Durum:** Kısmen yerini [ADR-0013](0013-oidc-sso.tr.md) ve [ADR-0017](0017-rbac.tr.md)'ye bıraktı · **Tarih:** 2026-09

> [ADR-0013](0013-oidc-sso.tr.md) bir OIDC istemcisi ekledi; "OIDC bu sürümde
> uygulanmadı" satırı artık geçerli değil. [ADR-0017](0017-rbac.tr.md) üç rolün yerine bir
> yetki kataloğu, yerleşik ve özel roller ve proje rolleri getirdi.
> [ADR-0015](0015-two-step-verification.tr.md) yerel hesaplara iki adımlı doğrulama
> ekledi. Rotasyonlu yenileme belirteciyle uygulama içi JWT burada anlatıldığı gibi
> çalışıyor; Keycloak hâlâ barındırılmıyor.

## Bağlam

Akort kapalı bir ağda, tek bir makinede ve az sayıda kullanıcıyla, başta tek kişiyle
başladı. Keycloak gibi harici bir kimlik sağlayıcı tam OIDC, federasyon ve kullanıcı
yönetimi sunar; ama kendi veritabanını, kendi JVM'ini ve kendi güncelleme döngüsünü de
beraberinde getirir.

## Karar

Kimlik doğrulama FastAPI'nin içindedir: rotasyonlu JWT erişim ve yenileme belirteçleri,
argon2 ile parola özeti ve veritabanında rol tabanlı erişim denetimi (RBAC). Kimlik
doğrulama mantığı bir `AuthProvider` arayüzünün arkasında durur.

## Gerekçe

- Üç rol ve birkaç kullanıcı için Keycloak'ı işletmenin maliyeti getirisinden büyüktür.
- Tek makinede her ek servis, GPU eğitiminden bellek ve CPU götürür.
- `AuthProvider` arayüzü ileride bir OIDC sağlayıcısına yer bırakır. Bu sürüm bunu
  uygulamaz.

## Sonuçlar

- Yenileme belirteçleri rotasyona girer ve veritabanında `jti` ile takip edilir. Birini
  yeniden kullanma girişimi, kullanıcının bütün belirteçlerini iptal eder.
- `SECRET_KEY` değişirse bütün oturumlar geçersiz olur.
- Parola politikası asgari düzeydedir (en az 8 karakter). Kurumsal bir politika
  gerekirse `AuthProvider` içinde uygulanır.
- MFA, e-postayla parola sıfırlama ve hesap kilitleme yoktur; bkz.
  [güvenlik modeli](../security.tr.md).
