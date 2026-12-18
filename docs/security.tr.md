# Güvenlik modeli ve bilinen sınırlar

[English](security.md)

Akort, güvenilen bir ağ içinde tek bir ekip için tek bir makinede çalışmak üzere
tasarlandı. Bu sayfa mevcut korumaları, kodda nerede olduklarını ve bilerek dışarıda
bırakılanları listeler. Bir kurulumu bir iş istasyonu ya da ofis ağı dışından erişilebilir
hale getirmeden önce okuyun. Bir güvenlik açığı bildirmek için
[SECURITY.md](../SECURITY.md) dosyasına bakın.

## Kurulum modeli

- Tek makine, tek kurum. Projeler ve roller dışında çok kiracılı (multi-tenant) bir
  yalıtım ve yüksek erişilebilirlik yoktur
  ([ADR-0014](ADR/0014-single-machine-and-install-profiles.tr.md)).
- Ağdan yalnızca nginx'e ulaşılır: arayüz (443, TLS yoksa 8080) ve imzalı indirmeler için
  S3 API'si (9443). API, MinIO konsolu, Prometheus, Grafana ve MLflow `127.0.0.1`
  adresine bağlanır.
- `ENVIRONMENT=prod` (`spark` profili ve `--lan` bunu ayarlar), varsayılan ya da zayıf
  bir sırla, demo hesaplarla ya da `CORS_ORIGINS=*` ile başlamayı reddeder ve
  `API_DOCS_ENABLED=true` verilmedikçe API belge sayfalarını kapatır.
- Akort açık internete karşı sertleştirilmemiştir. Dışarıdan erişilmesi gerekiyorsa onu
  bir VPN'in ya da kimlik doğrulayan bir ters vekil sunucunun (reverse proxy) arkasına
  koyun.

## Kimlik ve erişim

| Konu | Durum |
|---|---|
| Parolalar | Argon2; bilinmeyen bir e-posta, yanlış parola ile aynı sürede yanıtlanır |
| Giriş hız sınırı | Valkey'de IP ve e-posta başına, ayrıca nginx `limit_req` |
| MFA | On adet tek kullanımlık kurtarma koduyla TOTP; rol bazında zorunlu tutulabilir (`MFA_REQUIRED_ROLES`); beş yanlış kod ikinci adımı 15 dakika kilitler ([ADR-0015](ADR/0015-two-step-verification.tr.md)) |
| Tek oturum açma (SSO) | state, nonce ve PKCE ile OpenID Connect ([ADR-0013](ADR/0013-oidc-sso.tr.md)) |
| Oturumlar | Dönen yenileme token'ları; dönmüş bir token'ın yeniden kullanılması oturumu iptal eder; parola değişikliği diğer bütün oturumları kapatır; çıkış erişim token'ını da iptal eder |
| Roller | Yetki kataloğu (`resource:action`), küresel roller ve proje rolleri, özel roller. Her route yetkisini bildirir; bildirmeyen route kapalıdır ve bunu bir test zorunlu kılar ([ADR-0017](ADR/0017-rbac.tr.md)) |
| API token'ları | SHA-256 hash olarak saklanır, bir kez gösterilir, bir kapsamla sınırlıdır (`read`, `datasets:write`, `training:write`, `models:write`), en geç 365 günde sona erer, hiçbir zaman yönetici yetkisi taşımaz |
| Yıkıcı işlemler | Bir veri setini, modeli ya da checkpoint'i silmek, adının yazılmasını ve silme yetkisini ister |

Bilinen sınırlar: parola politikası yalnızca en küçük uzunluktan ibarettir (sızmış parola
ya da parola geçmişi denetimi yoktur); e-postayla kendi kendine parola sıfırlama yoktur;
etkin oturumları tek tek kapatmak için bir liste yoktur.

## Sırlar

- Kurulum sırları `.env` içinde durur. `SECRET_KEY` oturumları ve iş token'larını imzalar
  (her amaç için ayrı HKDF alt anahtarı); `ENCRYPTION_KEY` saklanan sırları şifreler.
  İkisi de kimsenin oturumu kapatılmadan yenilenebilir
  ([İşletim el kitabı](operations.tr.md#anahtarları-yenilemek)).
- Arayüzde girilen Hugging Face, Kaggle ve webhook sırları veritabanında şifreli tutulur
  (Fernet) ve API üzerinden hiçbir zaman geri okunamaz; yönetici tarafından da.
- Bir iş yalnızca ihtiyaç duyduğu token'ı alır: açık modeller için hiçbiri, kapalı
  (gated) modeller için bir okuma token'ı, yalnızca yayımlama işi için ayrı bir yazma
  token'ı.
- Her iş, yalnızca kendi yollarıyla sınırlı, kısa ömürlü nesne deposu kimlik bilgileri
  alır (MinIO STS); kök kimlik bilgilerine geri düşülmez.
- Loglar bilinen sır adlarını ve yapılandırmadaki sır değerlerini gizler.
- CI her push'ta bütün geçmiş üzerinde gitleaks çalıştırır.

## İşlerin çalıştırılması

- API hiçbir zaman eğitim çalıştırmaz ve aldığı bir komutu yürütmez. İşler yalnızca bu
  depoda sürümlenen şablonlardan başlar; imaj listesi bir izin listesidir ve imajlar
  istek üzerine hiçbir zaman çekilmez. Yalnızca kurulum (`./run.sh`) imaj çeker: projenin
  sürüm kayıt deposundan, commit'e göre çeker ve imajları izin listesindeki yerel adlarla
  yeniden etiketler.
- Worker'lar Docker'a yalnızca konteynerleri, imajları, ağları, volume'ları ve sistem
  bilgisini açan bir soket vekili üzerinden erişir; exec, build, swarm ve system
  çağrıları kapalıdır. API konteynerinin Docker'a hiç erişimi yoktur.
- Her iş konteyneri uid 1000 olarak; `cap_drop: ALL`, `no-new-privileges`, bir PID sınırı,
  özel bir IPC ad alanı, salt okunur bir kök dosya sistemi ve host'un boş belleğinden
  hesaplanan bir bellek sınırıyla çalışır.
- İş konteynerleri yalnızca nesne deposunun, API'nin ve (isteğe bağlı) MLflow'un
  bulunduğu kendi ağlarında durur; PostgreSQL ya da kuyruk hiçbir zaman bu ağlarda
  değildir. İnternet erişimi olmayan işler `internal` bir ağda koşar.
- Her konteynerin canlı bir gözetmeni vardır; bir worker durduğunda ya da öldüğünde
  konteynerleri bir dakika içinde durdurulur.
- Webhook'lar her hedef adresi çözümler ve denetler (loopback ve link-local adresler
  yasak, varsayılan olarak özel ağ aralıkları da), IP'yi sabitler, yönlendirmeleri
  izlemez ve HMAC ile imzalanır.

Bilinen sınır: soket vekili bir konteyner oluşturma isteğinin gövdesini incelemez; bu
yüzden bir worker'ı ele geçiren biri ayrıcalıklı (privileged) bir konteyner isteyebilir.
Rootless Docker ya da ayrı bir çalıştırıcı makine bu açığı kapatır.

## Veri

- Yedekler: manifest ve geri yükleme tatbikatlarıyla veritabanı ve nesneler
  ([Yedekler ve geri yükleme tatbikatları](backup.tr.md)). Anahtarlar hiçbir zaman
  yedekte bulunmaz; yalnızca parmak izleri bulunur.
- Durağan veri şifreleme isteğe bağlıdır: veri diski için LUKS, nesneler için SSE-S3
  ([Kurulum rehberi](install.tr.md#durağan-veri-şifreleme-isteğe-bağlı)).
- Hugging Face Hub'a yayımlamak geri alınamaz ve kapılarla korunur: demo versiyonlar
  yayımlanmaz, taban modelin lisansı bilinmelidir, depo varsayılan olarak özeldir ve
  `export:publish` yetkisi gerekir (Bakımcı ve Sahip). Projeler ikinci bir kişinin
  onayını zorunlu tutabilir.

Bilinen sınırlar: otomatik anonimleştirme, uçtan uca bir "unutulma hakkı" akışı ve
yayımlamadan önce ağırlıklarda kişisel veri taraması yoktur.

## Tedarik zinciri

- Python ve npm sürümleri sabitlenmiştir; npm kilit dosyası bütünlük hash'leri taşır.
  Python tarafında hash sabitleme yoktur.
- Her imaj derlendiği commit'i taşır (`org.opencontainers.image.revision`).
- CI, API ve web imajlarını Trivy ile tarar (düzeltmesi olan kritik açıklarda başarısız
  olur) ve CycloneDX SBOM'ları saklar. Haftalık bir iş akışı `pip-audit` ve `npm audit`
  çalıştırır ve destek bitiş (end-of-life) tarihlerini denetler.
- Sürüm imajları, GitHub'ın barındırdığı çalıştırıcılarda bir iş akışıyla derlenir ve
  bir SBOM, bir köken kanıtı (provenance attestation, `mode=max`) ve anahtarsız bir
  cosign imzasıyla GitHub Container Registry'de yayımlanır
  ([Kurulum rehberi](install.tr.md#hazır-imajlar)). Bir kurulum bunları commit'e göre
  çeker; `./run.sh --build` ise her şeyi makinede kaynaktan derler.
- İsteğe bağlı Unsloth imajları AGPL-3.0 lisanslı dosyalar içerir; varsayılan olarak ne
  yayımlanır ne derlenir.

## İzleme ve denetim

- Denetim kaydı, reddedilen erişimler dahil 40'tan fazla işlem türünü kaydeder.
  Güncelleme ya da silme endpoint'i yoktur, ama uygulamanın veritabanı rolü kaydı yine
  de değiştirebilir ve bir saklama işi eski satırları siler. Hash zinciri ya da SIEM'e
  aktarım yoktur.
- `/metrics`, `METRICS_TOKEN` ayarlanmadıkça açıktır; nginx üzerinden hiçbir zaman
  dışarı açılmaz.
- Prometheus, Alertmanager ve Grafana `monitoring` profiliyle gelir. Alarmlar platformun
  webhook'larına ulaşır; e-posta ya da SMS alıcısı yoktur.
