# Yönetim ve güvenlik

Bu bölüm platformu yöneten kişi içindir. Kimin neyi görebildiğini, girişin nasıl yapıldığını, token'ların ve sırların nasıl saklandığını, eğitim işlerinin makineden nasıl yalıtıldığını ve yapılan her işlemin nereye kaydedildiğini anlatır. Sonda, kurulumdan hemen sonra yapılacakları sıralayan bir kontrol listesi var.

## Erişim modeli: yetkiler ve roller

Platform her işlemi bir yetkiyle korur (`kaynak:eylem`, ör. `training:run`, `dataset:delete`). Bir isteğe izin verilip verilmeyeceğine üç koşul birlikte karar verir; biri sağlanmazsa istek reddedilir:

```text
izin = rolleriniz bu yetkiyi veriyor (küresel ya da o projede)  VE  (projeye ait işse) projeyi okuyabiliyorsunuz  VE  (API token'ıyla geldiyse) token'ın kapsamı yetiyor
```

| Katman | Ne belirler | Nerede ayarlanır |
|---|---|---|
| **Küresel rol** (kullanıcıya) | Kurum geneli işler: kullanıcılar, roller, denetim, sırlar, altyapı, proje oluşturma; yönetici ve denetçide bütün projeler | **Ayarlar → Kullanıcılar**, SSO'da kimlik sağlayıcı |
| **Proje rolü** (üyeliğe) | O projedeki veri, eğitim, değerlendirme, model, dışa aktarım, oturum ve onay işleri | **Projeler → Yönetişim → Üyeler** |
| **Token kapsamı** | Betik ya da CI hattı hangi işleri yapabilir | **Ayarlar → API tokenları** |

- Varsayılan durum kapalıdır: her API ucu hangi yetkiyi istediğini kendisi bildirir. Yetki bildirmeyen bir uç `route_permission_missing` hatasıyla kapalı kalır; bir test bütün uçları listeleyip bunu denetler.
- Reddedilen her istek denetim kaydına `permission.denied` (**Reddedildi**) olarak; eksik yetki, uç ve kullanıcı bilgisiyle yazılır. Hata mesajı eksik yetkiyi adıyla söyler.
- Bütün küresel rolleri salt okunur olan bir hesap (**Gözlemci**, **Güvenlik denetçisi**), proje rolü ne olursa olsun yalnızca okuyabilir.

> **Teknik ayrıntı:** Roller ve üyelikler her istekte veritabanından okunur, belirtecin içinden değil. Rolü değiştirdiğinizde ya da hesabı pasife aldığınızda bu bir sonraki istekte geçerli olur. Oturumdaki kullanıcının etkin yetkileri `GET /api/v1/auth/me` yanıtının `permissions` alanındadır; arayüz düğmeleri buna göre gösterir ya da gizler, asıl kararı sunucu verir. Yetki kataloğu `app/core/permissions.py` dosyasındadır.

## Projeler, üyelik ve kotalar

Her veri seti, eğitim, değerlendirme ve model bir projeye aittir. Proje, erişim sınırının çizildiği yerdir.

### Projeyi kimler görür

- **Yönetici** (tarayıcı oturumuyla): bütün projeleri görür.
- Diğer kullanıcılar yalnızca oluşturdukları (sahibi oldukları) ve üye oldukları projeleri görür. Proje seçilmeden açılan listeler (eğitimler, modeller…) de yalnızca bu projelerin kayıtlarını gösterir.
- Erişiminiz olmayan bir projeye yapılan istek 403 hatasıyla reddedilir ve denetim kaydına `project.access_denied` (**Reddedildi**) olarak yazılır.
- Bir projenin kaynağı (veri seti versiyonu, checkpoint, model versiyonu) başka bir projedeki işte kullanılamaz. Kaynağın projesine erişiminiz yoksa istek 403 ile reddedilir; erişiminiz olsa bile kaynak başka bir projede kullanılamaz. Tek istisna tarayıcı oturumuyla gelen yöneticidir; bu kullanım loglanır.

> **Not:** Projede ne yapabileceğinizi proje rolünüz belirler (aşağıda [Proje rolleri](#proje-rolleri)). Yönetici ve güvenlik denetçisi üye olmadan da bütün projeleri görür; denetçi yalnızca okur.

### Üye ekleme ve çıkarma

1. [Projeler](/app/projects) sayfasında proje kartındaki kalkan simgesine (**Yönetişim**) tıklayın.
2. **Üyeler** sekmesine geçin.
3. Kişinin e-postasını yazın, **Proje rolü**nü seçin ve **Ekle**'ye basın. Rolü sonradan tablodaki seçiciden değiştirebilirsiniz.

Üyeliği `project:members` yetkisi olanlar yönetir: proje sahibi ve yönetici. Projeyi oluşturan kişi kendiliğinden sahibi olur. Kurallar:

- Kendinizde olmayan bir yetkiyi taşıyan bir rolü başkasına veremezsiniz; yetki yükseltme yoktur. Örneğin proje sahibi, iki kişi kuralını değiştirebilen (`project:governance`) özel bir rolü kimseye veremez; bunu yönetici yapar.
- Projenin son sahibi çıkarılamaz ve rolü düşürülemez (`last_project_owner`). Önce başka bir üyeyi sahip yapın.
- Rol verilmeden eklenen kişi **Katkıcı** olur; salt okunur hesap **İzleyici** olur.

Yazdığınız e-postayla kayıtlı bir kullanıcı yoksa hata alırsınız. Kurumsal girişle (SSO) gelen kullanıcıların hesabı ilk girişte oluşur; üye olarak eklenmeden önce bir kez giriş yapmaları gerekir.

Üyeyi çıkarmak için **Üyeyi çıkar**'a basın ve onay için kişinin e-postasını yazın. Kişi projeye erişimini kaybeder; oluşturduğu kayıtlar silinmez. Ekleme, rol değişikliği ve çıkarma denetime `project.member_add`, `project.member_role_change` ve `project.member_remove` olarak yazılır.

### Arşivleme

- **Projeyi arşivle** için `project:archive` yetkisi gerekir (proje sahibi ve yönetici); onay için proje adını birebir yazarsınız. Arşivleme hiçbir veriyi silmez; proje varsayılan listeden kalkar ve projenin açık çıkarım oturumları durdurulur.
- Arşivlenmiş proje salt okunurdur: yeni veri seti, eğitim, değerlendirme, dışa aktarım ya da düzenleme isteği `project_archived` (409) ile reddedilir. Okuma, iptal ve durdurma, silme (temizlik), üyelik işlemleri ve arşivden çıkarma çalışmaya devam eder.
- Arşivden geri almak için **Arşivlenenleri göster** → **Arşivden çıkar** (yine `project:archive`); veri silinmediği için burada ad yazmanız istenmez.
- Projeyi kalıcı olarak silen bir işlem bilerek yoktur, çünkü proje veri setlerini, koşuları, modelleri ve denetim kayıtlarını birbirine bağlar.

### Kotalar

Kota, paylaşılan bir makinede bir projenin ötekilerin kaynağını tüketmesini önler. Kotaları **Yönetişim → Kural ve kota** sekmesinden yalnızca yönetici değiştirir; diğer kullanıcılar değerleri ve **Bu ayki kullanım** bilgisini salt okunur görür.

| Alan | Platform alanı | Aralık | Boş bırakılırsa |
|---|---|---|---|
| **Aylık GPU-saat kotası** | `quota_gpu_hours_month` | 0 – 100 000 | Sınırsız |
| **Depolama kotası (GiB)** | `quota_storage_gb` | 0 – 1 000 000 | Sınırsız |

Ondalık ayırıcı olarak virgül de kabul edilir (`12,5`). Alana sayı olmayan bir şey (ör. `12 saat`) ya da negatif bir değer yazılırsa alanın altında uyarı çıkar ve **Kaydet** kapalı kalır; kota sessizce sınırsıza çevrilmez.

```text
GPU-saat = Σ (bu takvim ayında, UTC, projenin koşularının GPU süresi) / 3600
depolama = silinmemiş checkpoint'ler + koşu artifact'leri + dışa aktarım çıktıları + veri seti dosyaları   (birim GiB = 1024³ bayt)
```

Bir koşunun GPU süresi şöyle sayılır: biten koşuda ölçülen süre, süren koşuda başlangıçtan bu ana kadar geçen süre, sahipsiz kalan (orphaned) koşuda son kalp atışına kadar geçen süre, demo koşuda 0. Arşivlenmiş veri setleri de depolama kotasına sayılır, çünkü arşivleme veriyi silmez.

Kota iş oluşturulurken uygulanır: eğitim ve tarama oluşturulurken iki kota da, veri yüklenirken depolama kotası (yüklenecek boyut dahil) denetlenir. `kullanım ≥ kota` ise yeni iş oluşturulmaz ve `quota_exceeded` hatası hangi kotanın ne kadar aşıldığını söyler. Çalışan bir iş yarıda kesilmez, çünkü o ana kadar harcanan GPU saati boşa giderdi. Kota değişiklikleri denetime önceki ve sonraki değerleriyle `project.governance_update` olarak yazılır.

> **Not:** Kotadan bağımsız olarak makine genelinde bir disk eşiği vardır (`DISK_USAGE_THRESHOLD_PERCENT`, varsayılan 85). Eşik aşılınca hangi projeden olursa olsun yeni iş ve yükleme alınmaz. Ayrıntı: [Donanım, bellek ve kapasite](/app/docs/donanim).

Aynı sekmedeki **İki kişi kuralı** için aşağıdaki [Onaylar](#onaylar-iki-kisi-kurali) bölümüne bakın.

## Kullanıcılar ve roller

### Küresel roller

Küresel rol kullanıcıya verilir; bir kullanıcının birden fazla küresel rolü olabilir (ör. Araştırmacı + Güvenlik denetçisi).

| Rol (arayüz) | Kod | Özet |
|---|---|---|
| **Yönetici** | `admin` | Bütün yetkiler, bütün projelerde |
| **Güvenlik denetçisi** | `security_auditor` | Denetim kayıtları ve dışa aktarımı, kullanıcılar ve roller; bütün projeleri salt okunur görür |
| **Platform operatörü** | `operator` | Altyapı işletimi, model kataloğu, kimlik bilgileri, webhook'lar; proje verisine yalnızca üyeliğiyle erişir |
| **Araştırmacı** | `researcher` | Proje oluşturur; üye olduğu projelerde proje rolü kadar yetkilidir |
| **Gözlemci** | `viewer` | Salt okunur hesap: üye olduğu projeleri okur, proje rolü ne olursa olsun yazamaz |

### Proje rolleri

Proje rolü üyeliğe verilir ve yalnızca o projede geçerlidir.

| Rol (arayüz) | Kod | Özet |
|---|---|---|
| **Sahip** | `owner` | Projede her şey: üyeler, arşiv, silme. İki kişi kuralı ve kota yöneticidedir |
| **Bakımcı** | `maintainer` | İçerik yönetimi: silme, aşama yükseltme, onay, Hub'a yayın; üyeleri yönetemez |
| **Katkıcı** | `contributor` | Veri, etiketleme, eğitim, değerlendirme, dışa aktarım ve oturum; silme, yükseltme ve onay yok |
| **Onaylayıcı** | `approver` | Projeyi okur ve onay isteklerini karara bağlar (dört göz) |
| **İzleyici** | `viewer` | Projeyi salt okunur görür |

### Yetki tablosu

| İşlem | Yetki | İzleyici | Onaylayıcı | Katkıcı | Bakımcı | Sahip |
|---|---|---|---|---|---|---|
| Projeyi ve kayıtlarını görme | `project:read` | ✓ | ✓ | ✓ | ✓ | ✓ |
| Veri yükleme, düzenleme, datasheet | `dataset:write` | ✗ | ✗ | ✓ | ✓ | ✓ |
| Kısıtlı veri setinin içeriğini (önizleme, indirme, etiketleme) görme | `dataset:restricted` | ✗ | ✗ | ✓ | ✓ | ✓ |
| Etiketleme görevi yapma, etiketleme projesi kurma | `labeling:annotate`, `labeling:manage` | ✗ | ✗ | ✓ | ✓ | ✓ |
| Eğitim, tarama, değerlendirme, RAG başlatma ve iptal | `training:run`, `evaluation:run`, `rag:run` | ✗ | ✗ | ✓ | ✓ | ✓ |
| Model versiyonu ve beyanlar, dışa aktarım, onay isteği açma | `model:write`, `export:run` | ✗ | ✗ | ✓ | ✓ | ✓ |
| Çıkarım oturumu açma, oturumla sohbet | `inference:run`, `inference:use` | ✗ | ✗ | ✓ | ✓ | ✓ |
| Aşama yükseltme (kalite kapısını gerekçeyle aşma dahil) | `model:promote` | ✗ | ✗ | ✗ | ✓ | ✓ |
| Onay isteğini onaylama/reddetme (Hub yayınını onaylamak ayrıca `export:publish` ister) | `model:approve` | ✗ | ✓ (yayında yalnızca ret) | ✗ | ✓ | ✓ |
| Hazır veri versiyonu, veri seti, eğitim, checkpoint, test seti, dışa aktarım silme; model versiyonu arşivleme | `dataset:delete`, `training:delete`, `evaluation:delete`, `export:delete`, `model:delete` | ✗ | ✗ | ✗ | ✓ | ✓ |
| Hugging Face Hub'a yayın | `export:publish` | ✗ | ✗ | ✗ | ✓ | ✓ |
| Proje bilgilerini güncelleme | `project:update` | ✗ | ✗ | ✗ | ✓ | ✓ |
| Arşivleme, üyelik ve proje rolleri | `project:archive`, `project:members` | ✗ | ✗ | ✗ | ✗ | ✓ |
| İki kişi kuralı ve kota | `project:governance` | ✗ | ✗ | ✗ | ✗ | ✗ (yönetici) |

Küresel yetkiler: kullanıcıları görme ve yönetme (`users:read`, `users:manage`), rolleri görme ve özel rol tanımlama (`roles:read`, `roles:manage`), denetim kayıtları (`audit:read`, `audit:export`), kimlik bilgileri (`credentials:manage`), webhook'lar (`webhooks:manage`), model kataloğu (`catalog:manage`), altyapıyı görme ve işletme (`infrastructure:read`, `infrastructure:operate`), proje oluşturma (`projects:create`), bütün projeleri okuma (`projects:read_all`) ve kendi API token'ını oluşturma (`api_tokens:use`). **Denetim Kayıtları** menü öğesi yalnızca `audit:read` yetkisi olana görünür.

### Özel roller

[Ayarlar](/app/settings) → **Roller ve yetkiler** paneli bütün rolleri ve yetkilerini gösterir. Bir satıra tıklarsanız rolün yetkileri kaynaklara göre gruplanmış olarak açılır.

- **Yeni rol** (`roles:manage`, yönetici): **Ad** (kimlik; küçük harf, rakam, `-`, `_`; sonradan değişmez), **Kapsam** (küresel ya da proje), **Başlık**, **Açıklama** ve yetkiler. Küresel rol **Salt okunur** işaretlenebilir.
- Proje rolü yalnızca proje yetkisi taşır; projeyi okuma her zaman dahildir. Küresel rolün proje yetkileri bütün projelerde geçerlidir.
- Hazır roller (kilit simgesiyle gösterilir) değiştirilemez ve silinemez (`role_builtin`); yetkileri platform sürümüyle birlikte gelir.
- Özel rol yalnızca hiçbir kullanıcıya ya da üyeliğe verilmemişse silinebilir (`role_in_use`); onay için rolün adını yazarsınız.
- Oluşturma, değiştirme ve silme denetime `role.create`, `role.update` (önceki ve sonraki yetkilerle) ve `role.delete` olarak yazılır.

Özel küresel rol kullanıcıya **Kullanıcıyı düzenle** penceresinden, özel proje rolü üyeye **Üyeler** sekmesinden verilir. SSO rol eşlemesinde (`OIDC_ROLE_MAP`) ve `MFA_REQUIRED_ROLES`'ta özel küresel rolün adı da kullanılabilir.

### Kullanıcı oluşturma

1. [Ayarlar](/app/settings) → **Kullanıcılar** paneli → **Kullanıcı oluştur**.
2. **E-posta**, **Görünen ad**, **Parola** (en az 8 karakter) ve **Roller** alanını (küresel rol) doldurun.
3. **Oluştur**.

Oluşturma formunda tek rol seçilir; birden fazla küresel rolü sonradan **Kullanıcıyı düzenle** ile verirsiniz. API (`POST /api/v1/users`) birden fazla rol kabul eder ve rol verilmezse `viewer` atar; proje rolü kullanıcıya değil üyeliğe verilir. Aynı e-posta ikinci kez kaydedilemez (`email_taken`). Kullanıcıyı oluşturduktan sonra onu çalışacağı projelere üye olarak ekleyin; eklemezseniz o projeleri göremez.

> **Dikkat:** Kurumsal girişle (SSO) girecek birine yerel hesap açmayın. Aynı e-postayla yerel bir hesap varsa SSO girişi o hesaba bağlanmaz ve `oidc_local_account_exists` hatasıyla reddedilir; bu, hesap ele geçirmeye karşı bilerek seçilmiş bir davranıştır. SSO kullanıcılarının hesabı ilk girişte kendiliğinden oluşur.

### Pasife alma, rol değiştirme, parola sıfırlama

**Ayarlar → Kullanıcılar** tablosunda satırın sonundaki kalem simgesi (**Kullanıcıyı düzenle**) bir pencere açar:

| Alan | Ne yapar |
|---|---|
| **Görünen ad** | Arayüzde görünen ad |
| **Roller** | Bir ya da birden fazla küresel rol (hazır ya da özel); en az biri seçili olmalı |
| **Aktif** | Kapatınca kullanıcı pasife alınır |
| **Yeni parola** | Boş bırakılırsa parola değişmez; en az 8 karakter. Yalnızca yerel hesaplarda görünür (SSO hesabının parolası kimlik sağlayıcıdadır) |

Yalnızca değiştirdiğiniz alanlar gönderilir. Kendi satırınızda düzenleme düğmesi yoktur; kendi parolanızı **Hesap** panelindeki **Parola değiştir** ile değiştirirsiniz.

Aynı işlemleri API'den de yapabilirsiniz. Yönetici bunun için oturum belirtecini kullanır; API token'ı kullanıcı yönetimine erişemez:

```bash
curl -s -X PATCH https://<sunucu>/api/v1/users/<kullanici-id> \
  -H "Authorization: Bearer <access_token>" -H 'Content-Type: application/json' \
  -d '{"is_active": false}'
```

| Amaç | Gövde |
|---|---|
| Pasife al / geri aç | `{"is_active": false}` / `{"is_active": true}` |
| Rolü değiştir | `{"roles": ["researcher"]}` |
| Parolayı sıfırla | `{"password": "en-az-8-karakter"}` |

- Pasif bir kullanıcının hiçbir isteği kabul edilmez: açık oturumu, yenileme belirteci ve API token'ları bir sonraki istekte reddedilir. Hesap ve geçmişi korunur; `{"is_active": true}` ile hesap yeniden açılır.
- Rol değişikliği denetim kaydına `user.role_change` olarak, önceki ve yeni rollerle yazılır.
- Yöneticinin yaptığı parola sıfırlaması, hesap ele geçirilmiş olabileceği için kullanıcının bütün oturumlarını kapatır ve `user.password_change` olarak yazılır.

> **İpucu:** İşten ayrılan birinin erişimini kapatmanın doğru yolu silmek değil, pasife almaktır: eğittiği modellerin ve yüklediği veri setlerinin "kim tarafından" bilgisi korunur.

### Kullanıcı silme

**Kullanıcılar** tablosunda çöp kutusu simgesi (**Kullanıcıyı sil**) → onay için kullanıcının e-postasını birebir yazın. Görünen ad yerine e-posta istenir, çünkü görünen ad benzersiz değildir.

- Silme **kalıcıdır**. Kullanıcının oluşturduğu kayıtlardaki sahiplik bilgisi boşalır; veri silinmez.
- Denetim kayıtları okunabilir kalır: işlemi yapanın e-postası ayrıca saklanır.
- Kendi hesabınızı silemezsiniz; düğme size gösterilmez.

### Son yönetici koruması

Platformun yöneticisiz kalmaması için şu üç işlem, geride başka aktif yönetici kalmayacaksa reddedilir (`last_admin`): son yöneticiyi silmek, pasife almak ya da yönetici rolünü kaldırmak.

## Giriş ve oturumlar

### Parola ile giriş

Parolalar argon2 ile özetlenerek saklanır; düz metin hiçbir yerde tutulmaz. Parola için tek kural uzunluktur: en az 8, en fazla 256 karakter.

Parolanızı **Ayarlar → Hesap → Parola değiştir** ile değiştirirsiniz (**Mevcut parola**, **Yeni parola**). Parola değişince diğer bütün oturumlarınız kapanır; bulunduğunuz oturum yeni belirteçlerle sürer. Yalnızca yenileme belirteçleri değil, daha önce verilmiş erişim belirteçleri de geçersiz olur.

> **Teknik ayrıntı:** Var olmayan bir e-postayla deneme, var olan bir hesaptaki yanlış parolayla aynı sürede yanıtlanır (sahte bir argon2 doğrulaması yapılır). Böylece yanıt süresinden bir e-postanın kayıtlı olup olmadığı anlaşılamaz.

### Oturum süreleri

| Belirteç | Ömür | Ayar |
|---|---|---|
| Erişim belirteci | 30 dakika | `ACCESS_TOKEN_TTL_MINUTES` |
| Yenileme belirteci | 14 gün | `REFRESH_TOKEN_TTL_DAYS` |
| MFA ara belirteci (parola doğru, kod bekleniyor) | 5 dakika | `MFA_CHALLENGE_TTL_MINUTES` (1–30) |

Arayüz erişim belirtecini süresi dolunca kendiliğinden yeniler. Yenileme belirteci her kullanımda yenisiyle değiştirilir (rotasyon) ve yenisinin ömrü yine 14 gündür. Böylece 14 gün boyunca hiç kullanılmayan oturum kapanır, düzenli kullanılan oturum sürer.

Kullanılmış (yerine yenisi verilmiş) bir yenileme belirteci tekrar gelirse belirteç çalınmış sayılır: kullanıcının bütün oturumları kapanır ve `auth.refresh_reused` kaydı yazılır. Aynı tarayıcıda iki sekmenin aynı anda yenileme yapması bundan ayrı tutulur (30 saniyelik pay); o zaman yalnızca ikinci istek reddedilir.

> **Dikkat:** **Çıkış yap** yalnızca bu oturumu kapatır: yenileme belirteci de, ona bağlı erişim belirteci de o anda geçersiz olur (erişim belirteci, verildiği oturumu taşır). Diğer cihazlardaki oturumlar sürer. Bir cihazınızın ele geçirildiğinden şüpheleniyorsanız parolanızı değiştirin: bu, bütün cihazlardaki oturumları kapatır. Arayüz belirteçleri tarayıcının yerel depolamasında (localStorage) tutar; paylaşılan bir bilgisayarda işiniz bitince çıkış yapın.

### Giriş hız sınırı

Kaba kuvvet ve parola deneme saldırılarına karşı girişte üç sayaç vardır. Hepsi Redis'te kayan bir zaman penceresinde (varsayılan 300 saniye, `LOGIN_RATE_LIMIT_WINDOW_SECONDS`) tutulur:

| Sayaç | Varsayılan sınır | Ayar | Neye karşı |
|---|---|---|---|
| Aynı adres + aynı e-posta, tüm denemeler | 10 | `LOGIN_RATE_LIMIT_PER_IP_EMAIL` | Tek hesaba kaba kuvvet. Başarılı giriş sıfırlar |
| Aynı adres, başarısız denemeler (tüm e-postalar) | 100 | `LOGIN_RATE_LIMIT_PER_IP` | Çok hesaba parola deneme |
| Aynı e-posta, başarısız denemeler (tüm adresler) | 50 | `LOGIN_RATE_LIMIT_PER_EMAIL` | Adres değiştiren saldırgan. Başarılı giriş sıfırlar |

Sınır aşılınca sunucu `429` ve `Retry-After` başlığıyla yanıt verir; arayüz "Çok fazla giriş denemesi" uyarısını gösterir. Her pencerede bir kez `auth.login_rate_limited` kaydı yazılır. Bir sayacı `0` yaparsanız o sayaç kapanır.

Oturum içinde mevcut parolayı isteyen işlemler (parola değiştirme, iki adımlı doğrulamayı kurma ve kapatma) da sınırlıdır. Hatalı denemeler, e-posta sayacıyla aynı sınır ve pencerede kullanıcı başına sayılır; her biri `auth.password_verify_failed` olarak yazılır (detayda hangi işlem olduğu yer alır). Sınır aşılınca yanıt `429 reauth_rate_limited` olur; doğru parola sayacı sıfırlar. Böylece çalınmış bir oturumla parola sınırsızca denenemez. nginx de giriş ucuna, istemci adresi başına dakikada 30 istek sınırı uygular (20 isteklik ani yük payıyla).

> **Teknik ayrıntı:** Redis'e ulaşılamazsa hız sınırı uygulanmaz ve `auth.rate_limit_unavailable` uyarısı loglanır. Bu bilerek seçildi: yerel parola girişi acil durumdaki erişim yoludur ve bir Redis kesintisi yöneticiyi dışarıda bırakmamalıdır. İstemci adresi nginx'in yazdığı `X-Real-IP`'den okunur; API portuna doğrudan erişen biri bu başlığı uydurabilir, bu yüzden e-posta başına sayaç ayrıca vardır.

### Kurumsal giriş (OIDC SSO)

Kurumunuzun kullanıcıları zaten bir kimlik sağlayıcıda tanımlıysa (Entra ID, Okta, Google Workspace, kurumun Keycloak'ı gibi OIDC destekleyen her sağlayıcı), platform için ikinci bir parola oluşturmak yerine o sağlayıcıyla giriş yapabilirler. Yalnızca OpenID Connect desteklenir; SAML desteklenmez.

SSO varsayılan olarak kapalıdır (`OIDC_ISSUER` boş). Açıldığında giriş ekranında **Kurumsal SSO ile giriş yap** düğmesi çıkar; düğmedeki adı `OIDC_PROVIDER_NAME` ile değiştirebilirsiniz. SSO açıkken de yerel hesaplar parolayla girebilir; bu yüzden acil durumlar için bir yönetici hesabını yerel tutun.

| Ayar | Ne yapar | Varsayılan |
|---|---|---|
| `OIDC_ISSUER` | Kimlik sağlayıcının issuer adresi; boşsa SSO kapalı | boş |
| `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET` | Sağlayıcıda tanımlı istemci | boş |
| `OIDC_REDIRECT_URI` | Sağlayıcının geri döndüğü backend adresi (arayüz adresi değil); sağlayıcıda kayıtlı olmalı | `http://localhost:8000/api/v1/auth/oidc/callback` |
| `OIDC_FRONTEND_URL` | Giriş bitince tarayıcının döndüğü arayüz adresi | `http://localhost:8080/login` |
| `OIDC_SCOPES` | İstenen kapsamlar | `openid email profile` |
| `OIDC_ROLE_CLAIM`, `OIDC_ROLE_MAP` | Grup/rol iddiası ve platform rollerine eşlemesi (JSON) | boş, `{}` |
| `OIDC_DEFAULT_ROLE` | Eşleşme yoksa verilen rol | `viewer` |
| `OIDC_ALLOWED_DOMAINS` | İzinli e-posta alan adları, virgülle | boş (hepsi) |
| `OIDC_LINK_EXISTING_ACCOUNTS` | Aynı e-postalı yerel hesaba bağlansın mı | `false` |

Rol eşlemesi örneği: `OIDC_ROLE_CLAIM=groups`, `OIDC_ROLE_MAP={"ml-yoneticiler": "admin", "ml-ekibi": "researcher"}`.

- Kullanıcı ilk SSO girişinde oluşur. Kullanıcıyı tanımlayan e-posta değil, sağlayıcının `(issuer, subject)` çiftidir.
- Rol iddiası (claim) yapılandırılmışsa ve belirteçte geliyorsa rollerin asıl kaynağı sağlayıcıdır: roller her girişte ondan yeniden yazılır. Eşlenen gruptan çıkarılan kişi bir sonraki girişinde rolünü kaybeder (eşleşen grup kalmazsa `OIDC_DEFAULT_ROLE` rolüne düşer).
- Sağlayıcı e-posta bildirmezse ya da e-postayı doğrulanmamış olarak işaretlerse giriş reddedilir. `OIDC_ALLOWED_DOMAINS` doluysa diğer alan adları reddedilir.
- SSO kullanıcısının kullanılabilir bir yerel parolası yoktur; yerel giriş ekranından giremez.
- SSO kullanıcısının iki adımlı doğrulamasını kimlik sağlayıcı yürütür; platformun MFA'sı ve `MFA_REQUIRED_ROLES` onlara uygulanmaz.

> **Dikkat:** Kimlik sağlayıcıda hesabı kapatılan kişi yeniden giriş yapamaz; ama platformdaki açık oturumu yenileme belirteciyle sürebilir ve API token'ları çalışmaya devam eder. Otomatik kullanıcı sağlama/silme (SCIM) ve sağlayıcıdan oturum geri çekme (back-channel logout) bu sürümde yoktur. İşten çıkış prosedürünüze "platformda pasife al" adımını ekleyin.

> **Teknik ayrıntı:** Akış sunucu tarafında, Authorization Code + PKCE ile yürür; istemci sırrı tarayıcıya gitmez. `state` ve `nonce` Redis'te 10 dakika tutulur ve okunur okunmaz silinir. ID token imzası sağlayıcının JWKS anahtarlarıyla doğrulanır (`iss`, `aud`, `exp`, `nonce` denetlenir). Platform belirteçleri URL'ye yazılmaz: geri dönüşte arayüze 60 saniyelik, tek kullanımlık bir devir kodu verilir ve arayüz onu ayrı bir POST ile belirtece çevirir.

### İki adımlı doğrulama (MFA)

İki adımlı doğrulama, parolanın yanına telefondaki kimlik doğrulayıcı uygulamanın ürettiği 6 haneli bir kodu ekler. Parola çalınsa bile kod olmadan oturum açılmaz. Yalnızca yerel (parolalı) hesaplar içindir.

Yöntem TOTP'dir (RFC 6238): HMAC-SHA1, 6 hane, 30 saniye. Google Authenticator, Microsoft Authenticator, 1Password, Bitwarden gibi yaygın uygulamaların ortak varsayılanı budur.

```text
kod = HOTP(sır, ⌊unix_zamanı / 30⌋)  →  6 hane
kabul edilen adımlar: şimdiki adım ± 1  (saat kayması için toplam ~90 saniye)
```

#### Açmak (her kullanıcı kendisi için)

1. [Ayarlar](/app/settings) → **İki adımlı doğrulama** paneli → **Aç**.
2. Parolanızı girin → **Devam**.
3. Kimlik doğrulayıcı uygulamayla QR kodunu okutun. Okutamıyorsanız gösterilen anahtarı uygulamaya elle girin (**Anahtarı kopyala**). Uygulamada görünen ad `MFA_ISSUER` ayarıdır (varsayılan `Akort`).
4. Uygulamanın gösterdiği kodu **Doğrulama kodu** alanına yazın → **Doğrula ve aç**. Kurulumu 15 dakika içinde onaylamazsanız baştan başlamanız gerekir.
5. 10 kurtarma kodu yalnızca bir kez gösterilir. **Kopyala** ya da **İndir (.txt)** ile saklayın, **Kodları güvenli bir yere kaydettim** kutusunu işaretleyip **Devam**'a basın.

MFA açılınca diğer cihazlardaki oturumlarınız kapanır, çünkü onlar MFA olmadan açılmıştı. Bulunduğunuz oturum sürer.

#### Girişte ikinci adım

Parola doğruysa oturum hemen açılmaz; **İki adımlı doğrulama** ekranı 6 haneli kodu ister. Kod, parola girildikten sonra 5 dakika içinde girilmelidir; süre dolarsa parolaya dönülür. Telefonunuz yanınızda değilse **Kurtarma kodu kullan** ile bir kurtarma kodu girin.

- Aynı kod ikinci kez kabul edilmez: gözetlenen ya da ağda yakalanan bir kod, geçerli olduğu süre içinde yeniden kullanılamaz.
- Her kurtarma kodu bir kez kullanılır. Kurtarma koduyla giriş, denetim kaydına kalan kod sayısıyla birlikte yazılır.

#### Kurtarma kodları

Kodlar `abcde-fghjk` biçimindedir; karışabilen karakterler (i, l, o, 0, 1) kullanılmaz. Sunucu kodların kendisini değil, anahtarlı özetlerini saklar; veritabanı sızsa bile kodlar çevrimdışı denenemez. Panel kalan kod sayısını gösterir ve 3 ya da daha az kalınca uyarır. **Yeni kurtarma kodları** geçerli bir kod ister ve eski kodların hepsini geçersiz kılar.

#### Zorunlu MFA (`MFA_REQUIRED_ROLES`)

MFA varsayılan olarak isteğe bağlıdır. Belirli roller için zorunlu kılmak isterseniz `.env` dosyasına şunu yazın:

```bash
MFA_REQUIRED_ROLES=admin              # yalnızca yöneticiler
MFA_REQUIRED_ROLES=admin,researcher   # yöneticiler ve araştırmacılar
MFA_REQUIRED_ROLES=*                  # herkes
```

- Rolü için MFA zorunlu olan ve MFA'sı kurulu olmayan kullanıcı, parolayla girdiğinde oturum açılmadan **İki adımlı doğrulamayı kurun** ekranına yönlendirilir; kurulumu bitirip kurtarma kodlarını kaydetmeden uygulamaya giremez.
- Politika sonradan açılırsa, MFA'sı olmayan kullanıcının mevcut oturumu yenilenmez (`mfa_setup_required`); kullanıcı MFA'yı yeniden girişte kurar.
- Zorunlu rolde MFA kapatılamaz (`mfa_required_by_policy`).
- SSO kullanıcıları kapsam dışıdır.

#### Kilitlenme

Art arda `MFA_MAX_FAILED_ATTEMPTS` (varsayılan 5, aralık 3–20) hatalı kod, ikinci adımı `MFA_LOCKOUT_MINUTES` (varsayılan 15, aralık 1–1440) dakika kilitler. Kilit parola doğru olsa da geçerlidir ve yanıt `429` + `Retry-After` olur. Her hatalı kod `auth.mfa_failed`, kilit `auth.mfa_locked` olarak denetime yazılır. Doğru kod sayacı sıfırlar.

> **Teknik ayrıntı:** Hata sayacı her hatalı denemede veritabanına kalıcı olarak yazılır. İstek hatayla bittiği için veritabanı işlemi geri alınır; sayaç önceden kaydedilmeseydi kaba kuvvet denemeleri hiç sayılmazdı. Giriş hız sınırı (Redis) ile MFA kilidi (kullanıcı kaydı) birbirinden bağımsızdır.

#### Yönetici sıfırlaması (cihaz kayboldu)

Telefonunu ve kurtarma kodlarını kaybeden kullanıcı için: **Ayarlar → Kullanıcılar** tablosunda kullanıcının satırındaki üstü çizili kalkan simgesi (**İki adımlı doğrulamayı sıfırla**) → onay için kullanıcının e-postasını yazın.

- Kullanıcının MFA'sı kaldırılır ve bütün oturumları kapanır. Rolü için zorunluysa sonraki girişte yeniden kurar.
- Yönetici kendi MFA'sını bu yoldan kaldıramaz; kendi kapatma akışını kullanır.
- `SECRET_KEY` değişmişse MFA sırları çözülemez ve kullanıcı `mfa_secret_unreadable` hatası alır; çözüm yine yönetici sıfırlamasıdır.
- İşlem `user.mfa_reset` olarak yazılır.

#### Kapatmak

**İki adımlı doğrulama** paneli → **Kapat**: hem parolanız hem de geçerli bir kod (ya da kurtarma kodu) gerekir. Rolünüz için zorunluysa kapatılamaz.

> **Not:** API token'ları MFA'yı göremez ve yönetemez; MFA ayarları yalnızca tarayıcı oturumuyla değiştirilir. MFA açılmadan önce oluşturulmuş API token'ları çalışmaya devam eder; gerekirse onları ayrıca iptal edin.

## API token'ları

API token'ı, bir CI hattının ya da betiğin bir kişinin parolasını kullanmadan platforma erişmesini sağlar. Her token dar bir kapsamla ve belirli bir süre için oluşturulur.

### Oluşturma

1. [Ayarlar](/app/settings) → **API tokenları** → **Token oluştur**.
2. **Ad** (nerede kullanıldığını anlatan bir ad, ör. "gitlab-ci eğitim"), **Kapsamlar** ve **Ömür (gün)** girin.
3. Token yalnızca bu pencerede ve yalnızca bir kez gösterilir. Kopyalayıp güvenli bir yere koyun ve **Kaydettim**'e basın.

Token'ı isteklerde `Authorization: Bearer akt_…` başlığıyla gönderin. Token `akt_` ile başlar; sunucu token'ın kendisini değil, yalnızca SHA-256 özetini saklar. Kaybedilen token geri getirilemez; iptal edip yenisini oluşturursunuz.

### Kapsamlar

| Kapsam | Ne yapabilir |
|---|---|
| `read` | Okuma: projeler, veri setleri, koşular, değerlendirmeler, modeller (token'a açık alanlardaki GET uçları) |
| `datasets:write` | Veri seti yükleme, doğrulama, datasheet ve etiketleme |
| `training:write` | Eğitim, tarama, değerlendirme, RAG ve çıkarım oturumu işlerini başlatma/iptal etme; oturumla OpenAI uyumlu sohbet |
| `models:write` | Model versiyonu durumu, beyanlar ve dışa aktarım |

Salt okunur hesap (**Gözlemci**, **Güvenlik denetçisi**) yalnızca `read` kapsamlı token oluşturabilir. Token, sahibinin yetkisinden fazlasını hiçbir zaman yapamaz: kapsam ile kullanıcının o projedeki yetkisi birlikte denetlenir.

### Ömür, sınırlar, iptal

- Ömür varsayılan olarak 90 gündür; en az 1, en fazla 365 gün olabilir. Süresiz token yoktur.
- Bir kullanıcının aynı anda en fazla 25 etkin token'ı olabilir.
- Liste token'ın kendisini değil, önekini (`akt_ab12cd34`), kapsamlarını, bitiş ve **Son kullanım** zamanını gösterir.
- İptal: **Tokenı iptal et** → token'ın adını yazın. Token'ı kullanan her betik anında erişimini kaybeder.
- Yönetici bütün kullanıcıların token'larını API'den listeleyebilir (`GET /api/v1/api-tokens?all=true`, oturumla) ve herhangi birini iptal edebilir. Arayüz yalnızca kendi token'larınızı listeler.
- Pasife alınan kullanıcının token'ları reddedilir. Parola değişikliği ise token'ları kapatmaz; token'lar ayrı kimliklerdir.

### Token ile yapılamayanlar

Token hiçbir zaman yönetici yetkisi taşımaz. Yönetici ya da denetçinin token'ı bile küresel rollerinden yalnızca okuma yetkilerini alır ve yalnızca kullanıcının üye olduğu projeleri görür. Böylece sızan bir token bütün projelere açılan bir anahtar olmaz.

Token ile hiç erişilemeyen alanlar: oturum ve MFA işlemleri, token yönetimi, kullanıcılar, kimlik bilgileri, denetim kayıtları, onaylar, yönetişim (iki kişi kuralı ve kotalar), webhook'lar ve canlı olay akışı. Projeler, donanım ve altyapı gibi alanlar token ile yalnızca okunur.

> **Teknik ayrıntı:** Kapsam iki yoldan denetlenir ve ikisinde de varsayılan durum kapalıdır. Ucun yetkisi bir kapsama eşlenir (`dataset:*`, `labeling:*` → `datasets:write`; `training:*`, `evaluation:*`, `rag:*`, `inference:*` → `training:write`; `model:*`, `export:*` → `models:write`; okuma yetkileri → `read`); kullanıcı, rol, sır, üyelik ve proje yönetimi yetkileri token ile kullanılamaz. İkinci olarak isteğin rota etiketi denetlenir: hiçbir kapsama atanmamış bir etikete (örneğin yeni eklenmiş bir uca) token ile yazma isteği reddedilir (`api_token_not_allowed`). Kapsamı eksik token `api_token_scope_missing` alır ve hata hangi kapsamın gerektiğini söyler.

## Kimlik bilgileri (Hugging Face, Kaggle)

Kapalı (gated) ya da özel bir Hugging Face deposundan model indirmek, Hub'a model yayınlamak ve özel Kaggle veri setlerini içe aktarmak için token gerekir. Bu token'lar bir kişiye ait sırlardır; imaja ya da depoya gömülmez, arayüzden girilir.

### Saklama: şifreli ve geri okunamaz

- Token veritabanında şifreli saklanır: `SECRET_KEY`'den HKDF-SHA256 ile türetilen ayrı bir anahtarla Fernet (AES-128-CBC + HMAC-SHA256).
- Kaydedildikten sonra token API üzerinden bir daha okunamaz, yönetici tarafından bile. API yalnızca şunları döndürür: **Tanımlı** / **Tanımlı değil**, kaynağı (**Uygulamadan girildi** / **Ortam değişkeninden**), maskeli son 4 karakter (**Kayıtlı token**), **Son değişiklik** ve **Değiştiren**.
- Durum bilgisini her kullanıcı görür (araştırmacı, kapalı bir modeli neden seçemediğini anlayabilsin diye). Kaydetmek, silmek ve sınamak `credentials:manage` ister: yönetici ve platform operatörü.
- Denetim kaydına değerin kendisi değil, yalnızca maskeli ipucu yazılır (`credential.set`, `credential.clear`).
- Arayüzden yönetilebilen sırlar sabit bir listeyle sınırlıdır. `SECRET_KEY`, veritabanı ve MinIO parolaları bu listede değildir; yalnızca ortamdan (`.env`) gelir.

> **Dikkat:** `SECRET_KEY` değişirse kayıtlı bütün token'lar (ve MFA sırları, webhook sırları) çözülemez hale gelir. Uygulama çökmez; token'lar **Tanımlı değil** görünür ve yeniden girilmeleri gerekir. `SECRET_KEY`'i kurulumdan sonra değiştirmeyin ve yedekten ayrı bir yerde saklayın.

### İndirme token'ı ve yayın token'ı

[Ayarlar](/app/settings) → **Kimlik bilgileri** panelinde üç bölüm vardır: iki Hugging Face token'ı ve bir Kaggle token'ı. Her biri ayrı girilir (**Token’ı kaydet**, **Token’ı değiştir**). Tanımlı token'ın başlık satırında `credentials:manage` yetkisi olana (yönetici, platform operatörü) **Sına** ve **Token’ı sil** düğmeleri görünür; silmenin neyi etkileyeceği **Token’ı sil**'e basınca açılan onay penceresinde yazar ve silmeyi orada onaylarsınız. Hugging Face token'ları:

| Token | Ne için | Gereken yetki |
|---|---|---|
| **Hugging Face indirme token’ı** (`hf_token`) | Yalnızca kapalı ya da özel depodan model indiren işlere verilir | Okuma yeterli ve önerilir |
| **Hugging Face yayın token’ı** (`hf_publish_token`) | Yalnızca Hub'a yayın işine verilir; eğitim ve değerlendirme konteynerleri bu token'ı görmez | Yazma gerekir |

Yayın token'ı tanımlı değilse Hub yayını kuyruğa alınmaz (`hf_publish_token_missing`); platform bu durumda indirme token'ını kullanmaz. Hugging Face token'ları `hf_` ile başlamalı, en az 20 karakter olmalı ve boşluk içermemelidir; aksi halde kayıt reddedilir. Bu yalnızca biçim denetimidir, token'ın geçerliliği kayıt anında sınanmaz.

İndirme token'ı için `.env` dosyasındaki `HF_TOKEN`, arayüz kullanılmayan (headless) kurulumlar ve CI için bilerek bırakılmış bir yedektir; arayüzden girilen değer önce gelir. Yayın ve Kaggle token'larının ortam değişkeni yedeği yoktur.

### Yetki rozeti ve uyarılar

Tanımlı her Hugging Face token'ının yanında bir yetki rozeti görünür: **Okuma yetkili** ya da **Yazma yetkili**. Rozet Hub'a sorularak belirlenir; token'ın kendisi yanıtta yer almaz. Sonuç 10 dakika önbellekte tutulur; Hub'a ulaşılamazsa rozet görünmez. Panel iki yanlış kurulumda uyarı verir:

- İndirme token'ı yazma yetkili ise: kapalı model kullanan işlere verildiği için okuma yetkili bir token önerilir.
- Yayın token'ı yalnızca okuma yetkili ise: Hub'a yayın yapamaz.

İnce ayarlı (fine-grained) token'da `repo.` ile başlayıp `.write` ile biten bir izin (depoya yazma) varsa token yazma yetkili sayılır.

### Token'ı sınama (**Sına**)

Tanımlı her token'ın yanında `credentials:manage` yetkisi olana (yönetici, platform operatörü) **Sına** düğmesi görünür. Token sunucuda gerçek servise sorulur; hiçbir şey yazılmaz, yayınlanmaz ya da indirilmez ve token ekrana gelmez. Sonuç, genel bir durumla (**Çalışıyor**, **Çalışıyor, uyarılar var**, **Sorun var**, **Sınanamadı**) ve satır satır ayrıntıyla gösterilir:

| Token | Ne sınanır |
|---|---|
| **Hugging Face indirme token’ı** | Hesap ve token adı (Hub `whoami`); yalnızca okuma yetkili mi; katalogdaki her kapalı (gated) modelin deposuna erişim var mı (`config.json` için HEAD isteği, en fazla 20 model). Erişimi olmayan depo uyarı olarak çıkar: token çalışıyordur, o depo için sahibinden izin istemeniz gerekir. |
| **Hugging Face yayın token’ı** | Hesap ve token adı; yazma yetkisi var mı; hangi alanlara (kişisel alan, organizasyonlar) depo yazabilir. |
| **Kaggle token’ı** | Kimlik isteyen salt okunur bir Kaggle ucu: token'sız ve geçersiz token'la 401 döner, geçerli token'la erişilir. |

Gereğinden geniş izinler için de uyarı verilir: klasik *Write* token hesabın tamamına yazabilir; ince ayarlı token'da işin gerektirmediği izinler (ör. Inference Endpoint oluşturma, fatura bilgisi) adlarıyla listelenir. Her sınama denetim kaydına `credential.test` olarak yazılır (sonuç kodları; token değil). Sınama, yetki rozetini de hemen günceller.

### Hangi işe hangi token verilir

Her iş başlarken platform, işin Hugging Face'e hangi yetkiyle erişeceğine karar verir ve token'ı yalnızca gerekiyorsa, ortam değişkeni olarak (`HF_TOKEN`) işin sürecine geçirir:

| Karar | Ne zaman | İşe verilen |
|---|---|---|
| `none` | Model herkese açık, yerel yoldan geliyor ya da Hub deposu değil | Hiçbir token |
| `download` | Katalog kaydı kapalı (token gerektiren) olarak işaretli ve yerel yolu yok; ya da katalogda olmayan bir depo token'sız okunamıyor | İndirme token'ı |
| `publish` | Yalnızca Hugging Face Hub'a yayın işi | Yayın token'ı |

Katalogda olmayan bir depo için platform Hub'a token'sız tek bir HEAD isteği atar (yalnızca `config.json`'un varlığını sorar, indirme yapmaz); sonuç 1 saat önbellekte tutulur. Hub'a ulaşılamazsa işin bozulmaması için indirme token'ı verilir. Bu karar eğitim, değerlendirme, dışa aktarım, RAG ve çıkarım oturumu işlerinin hepsinde uygulanır.

> **İpucu:** Hugging Face'te indirme için *Read* tipinde bir token, yayın için ayrı bir *Write* ya da yalnızca hedef organizasyona yazabilen *Fine-grained* token oluşturun. Kişisel, tam yetkili tek bir token'ı her iki yere de girmeyin: iş konteyneri kullanıcının seçtiği modeli çalıştırır ve kötü niyetli bir model eline geçen token'ı okuyabilir.

### Kaggle token'ı

Aynı paneldeki üçüncü bölüm **Kaggle token’ı**dır (`kaggle_token`). Herkese açık Kaggle veri setleri token'sız iner; özel veri setlerini içe aktarmak için gerekir. Token kaggle.com'da hesap ayarlarının API bölümünden oluşturulur; yeni token'lar `KGAT_` ile başlar. Hugging Face token'larıyla aynı kurallar geçerlidir: yalnızca yönetici ya da platform operatörü kaydeder ya da siler, şifreli saklanır, geri okunamaz.

Eski Kaggle anahtarları düz onaltılık olduğundan önek zorunlu tutulmaz; biçim denetimi yalnızca bariz hataları yakalar: boş olamaz, boşluk içeremez, en az 16 karakter olmalıdır. Kaggle token'ı için okuma/yazma yetki rozeti gösterilmez. Token silinirse yalnızca herkese açık Kaggle veri setleri içe aktarılabilir. Kaggle yarışmaları (`c/...`) token girilse de içe aktarılamaz. Veri içe aktarma için: [Veri setleri ve etiketleme](/app/docs/veri).

## İş izolasyonu

Eğitim, değerlendirme, dışa aktarım, RAG gömme ve çıkarım işleri, kullanıcının seçtiği modeli ve veriyi işleyen ayrı konteynerlerde çalışır. Hub'dan gelen bir model, yüklenirken kod çalıştırabilir. Bu yüzden iş konteyneri "güvenilmeyen kod çalışabilir" varsayımıyla sıkılaştırılır.

### Kullanıcı girdisi komut olarak çalıştırılmaz

- Kullanıcı yeni bir şablon yazamaz; yalnızca kayıtlı şablonların doğrulanmış parametrelerini doldurur. Konteynerin imajı ve başlatma komutu yalnızca depoda sürümlenen şablon kayıt defterinden gelir; API'den gelen hiçbir metin komut olarak yürütülmez. Parametreler doğrulanmış yapılandırma olarak iş dizinine yazılır.
- İmajlar izin listesindeki yerel derleme etiketleridir ve hiçbir zaman bir kayıt defterinden (registry) çekilmez (pull); böylece başka birinin aynı adlı imajı çalıştırılamaz.
- Docker soketine yalnızca worker konteynerleri erişir. API konteyneri Docker'a erişemez.
- Model kimliği (ör. `Qwen/Qwen2.5-1.5B-Instruct`) bir komut değil veridir. Kataloğa model eklenirken yalnızca `config.json` okunur ve mimari bir izin listesine karşı denetlenir; ağırlık ya da betik indirilmez.

### Konteynerin sıkılaştırılması

`local-docker` sağlayıcısında her iş konteyneri şu Docker seçenekleriyle başlatılır:

| Ayar | Ne yapar | Yapılandırma | Varsayılan |
|---|---|---|---|
| Özel IPC | Konteyner host'un paylaşılan bellek alanını görmez; kendi `/dev/shm`'i olur | `JOB_SHM_SIZE` | `8g` |
| `cap_drop: ALL` | Bütün Linux yetkileri düşürülür; GPU erişimi yetki değil aygıt bağlamadır | — | açık |
| `no-new-privileges` | setuid programlarıyla yetki yükseltilemez | — | açık |
| Süreç tavanı (`pids_limit`) | Süreç/iş parçacığı sayısı sınırlı; "süreç bombası" host'u düşüremez | `JOB_PIDS_LIMIT` (≥ 256) | 8192 |
| Salt okunur kök dosya sistemi | Kötü kod imaja ya da kütüphanelere bir şey yazamaz | `JOB_READ_ONLY_ROOTFS` | `true` |
| `tmpfs` (`/tmp` ve ev dizini) | Kök salt okunurken yazılabilir geçici alan; `nosuid,nodev` | `JOB_TMPFS_SIZE` | `4g` |

Yazılabilir yerler yalnızca bağlanan iş dizini, Hugging Face önbelleği, `/tmp` ve ev dizinidir. İmajlar root olmadan, uid 1000 `trainer` kullanıcısıyla çalışır. Eğitim konteyneri, olaylarını yalnızca kendi koşusuna yazmaya yetkili bir iş belirteci taşır.

> **İpucu:** Bir şablon kök dosya sisteminde bir yere yazmaya çalışıp "Read-only file system" hatasıyla düşerse geçici çözüm `JOB_READ_ONLY_ROOTFS=false` ayarıdır; şablonun düzeltilmesi için durumu bildirin.

### İş başına S3 kimliği

İş konteynerleri MinIO'ya root kimliğiyle erişmez. Worker her iş için MinIO'dan, oturum politikasıyla daraltılmış geçici bir kimlik alır: iş yalnızca kendi öneklerine yazar (kendi koşusu, kendi değerlendirmesi, kendi dışa aktarım dizini) ve yalnızca okuması gereken checkpoint'leri okur. Başka bir projenin verisini okuyamaz, hiçbir nesneyi silemez. Eğitim konteyneri veri seti kovasına hiç erişmez; veri dosyaları worker tarafından iş dizinine kopyalanır.

| Ayar | Ne yapar | Varsayılan |
|---|---|---|
| `S3_CREDENTIAL_MODE` | `scoped`: iş başına kısıtlı kimlik. `root`: işler MinIO'ya root kimliğiyle erişir, önerilmez | `scoped` |
| `SCOPED_CREDENTIALS_TTL_HOURS` | Değerlendirme, dışa aktarım ve RAG kimliğinin ömrü (1–8760) | 72 saat |
| `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS` | Eğitim kimliğinin ömrü; çalışan kimlik yenilenmez | 168 saat |

Geçici kimlik alınamazsa iş başlatılmaz; platform root kimliğine geri dönmez. Eğitim kimliğinin ömrü `TRAINING_JOB_TIMEOUT_HOURS`'tan (varsayılan 24) kısa olamaz; öyle ayarlanırsa platform açılışta hata verir, çünkü eğitim bitmeden kimliğin süresi dolar ve checkpoint'ler yüklenemezdi.

### Ağ ayrımı

| Durum | İşin ağı | Neye ulaşabilir |
|---|---|---|
| `ALLOW_TRAINING_EGRESS=true` (varsayılan) | `akort_egress` (`TRAINING_NETWORK`) | İnternet (model indirme), MinIO, MLflow, API. Postgres ve Redis bu ağda yoktur |
| `ALLOW_TRAINING_EGRESS=false` | `akort_isolated` (`TRAINING_ISOLATED_NETWORK`, `internal: true`) | Yalnızca MinIO, MLflow, API. İnternete çıkış yok |

- Worker her başlatmada ağı denetler: ağ yoksa, internete kapalı olması gereken ağ `internal` değilse ya da internete açık ağda Postgres veya Redis bağlıysa iş başlatılmaz.
- Ağ çıkışı kapalıyken iş Hugging Face çevrimdışı kipinde çalışır; model paylaşılan model önbelleğinde olmalıdır. Değilse ön-uçuş işi kuyruğa almadan "ağ çıkışı kapalı ve model önbellekte yok" der.
- Hub'a yayın işi tanımı gereği internete çıkar; bu ayardan bağımsız olarak çıkışı açık ağda çalışır.

> **Teknik ayrıntı:** İnternete açık işler veritabanı ve kuyrukla aynı ağda olsaydı, bir modelin yükleme kodu kuyruğa iş yazıp worker üzerinden Docker soketine ulaşabilirdi. Ayrı ağ bu yolu keser.

### `trust_remote_code` ve güvenilmeyen modeller

Bazı Hugging Face depoları kendi Python kodlarını taşır ve `trust_remote_code` açıkken bu kod yüklemede çalışır.

- Eğitim kodu ve tokenizasyon önizlemesi modeli `trust_remote_code=False` ile yükler (transformers'ın varsayılanı da budur).
- Bu seçeneğin açılabildiği tek yer çıkarım oturumudur: **Model deposundaki kodu çalıştır (trust_remote_code)** kutusu varsayılan olarak kapalıdır. **DGX Spark · Qwen3.6-35B-A3B NVFP4** hazır ayarı bu kutuyu açık getirir; oturumu başlatmadan önce kutuyu kontrol edin. Ayrıntı: [Çıkarım oturumları](/app/docs/cikarim).
- Genel bilgi: pickle tabanlı ağırlık dosyaları (`.bin`, `.pt`) yüklenirken de kod çalıştırabilir; `safetensors` biçimi çalıştırmaz. Platformun konteyner sıkılaştırması ve token ayrımı bu riski sınırlamak içindir, ortadan kaldırmaz. Kaynağını bilmediğiniz modellerde ağ çıkışını kapatmayı düşünün.

### Apple Silicon (`local-process`) sınırları

Mac'te eğitim bir konteyner değil, host üzerinde bir süreçtir. Bu yüzden yukarıdaki konteyner sıkılaştırması ve ağ düzeyinde yalıtım **uygulanamaz**: ağ çıkışı kapalıyken süreç yalnızca Hugging Face çevrimdışı kipine alınır ve ön-uçuş bunu uyarı olarak gösterir. İş başına S3 kimliği ve token ayrımı bu sağlayıcıda da geçerlidir.

## Denetim kayıtları

[Denetim Kayıtları](/app/audit) sayfası `audit:read` yetkisi olana açıktır: yönetici ve güvenlik denetçisi. Dışa aktarma için gereken `audit:export` yetkisi de ikisinde vardır. Sayfa "kim, ne zaman, neyi, hangi sonuçla yaptı" sorusunu yanıtlar.

API'de denetim kaydını düzenleyen ya da silen bir uç yoktur; yalnızca okuma ve dışa aktarma vardır. Tek silme yolu yapılandırılmış saklama süresidir (aşağıda) ve o temizlik de kayda geçer. Veritabanı düzeyinde kurcalamaya karşı bir imza zinciri bu sürümde yoktur; bu yüzden veritabanına doğrudan erişebilen kişi sayısını sınırlı tutun.

### Ne kaydedilir

Her satır: **Zaman**, **İşlem**, **Kullanıcı**, **Nesne**, **Sonuç** (**Başarılı** / **Reddedildi** / **Hata**), **IP**, tarayıcı bilgisi ve **Detay** (JSON). Önemli işlemler:

| Grup | İşlemler (kod) |
|---|---|
| Kimlik | `auth.login` (detayda yöntem: `password`, `password+totp`, `password+recovery`, `oidc`), `auth.login_failed`, `auth.login_rate_limited`, `auth.logout`, `auth.refresh_reused`, `auth.mfa_failed`, `auth.mfa_locked`, `auth.password_verify_failed` |
| Kullanıcılar | `user.create`, `user.update`, `user.role_change`, `user.delete`, `user.password_change`, `user.mfa_enable`, `user.mfa_disable`, `user.mfa_reset`, `user.mfa_recovery_codes` |
| Projeler | `project.create`, `project.update`, `project.archive`, `project.unarchive`, `project.member_add`, `project.member_role_change`, `project.member_remove`, `project.governance_update`, `project.access_denied` |
| Yetki ve roller | `permission.denied` (reddedilen her yetki isteği), `role.create`, `role.update`, `role.delete` |
| Veri | `dataset.delete`, `dataset.classification_change`, `dataset.download_url`, kısıtlı veri için `dataset.preview` ve `dataset.restricted_access` |
| Eğitim ve depolama | `training_job.create`, `training_job.cancel`, `checkpoint.delete`, `storage.purge_unregistered` |
| Modeller | `model_version.promote`, `model_version.promote_override` (gerekçeli zorlamalı terfi), `model_version.status_change`, `model_version.delete`, `model_version.dossier_export` |
| Dışa aktarım | `export.create`, `export.delete`, `artifact.download_url` |
| Sırlar ve token'lar | `credential.set`, `credential.clear`, `api_token.create`, `api_token.revoke` |
| Onaylar | `approval.request`, `approval.approve`, `approval.reject`, `approval.cancel` |
| Denetimin kendisi | `audit.export`, `audit.retention_purge` |
| Diğer | `webhook.*`, `inference_session.*`, `rag_corpus.*`, `evaluation_suite.delete`, `base_model.import` |

Arayüz işlem kodlarını okunur adlarla gösterir (ör. `auth.login` yerine **Giriş**, `model_version.promote_override` yerine **Zorlamalı terfi**).

> **Not:** **Kısıtlı** sınıflandırmalı veri setlerinin içeriğine yapılan her erişim (önizleme, etiketleme, indirme bağlantısı) kaydedilir ve indirme bağlantıları kısa ömürlüdür (300 saniye; diğer sınıflarda 3600 saniye). Sınıflandırma için: [Veri setleri ve etiketleme](/app/docs/veri).

### Filtreleme

Sayfanın üstündeki filtreler sunucu tarafında uygulanır:

- **İşlem**: gruplanmış açılır liste. Liste kaynak koddaki işlem tanımlarından gelir ve her değerin yanında kaç kayıt olduğunu gösterir; kodda tanımı kalmamış ama kayıtlarda geçen işlemler de listelenir.
- **Nesne türü**, **Sonuç**.
- **Kullanıcı**: işlemi yapanın e-postasında arar (kısmi eşleşme).
- **Başlangıç** / **Bitiş**: yerel saatle girilir, sunucuya UTC olarak gider.

### Dışa aktarma

Sağ üstteki **JSONL** ya da **CSV** düğmesi kaydı arşiv ya da SIEM için indirir. Yalnızca **İşlem** ve tarih filtreleri uygulanır (kullanıcı, nesne türü ve sonuç filtreleri dışa aktarıma girmez). Kayıtlar eskiden yeniye sıralanır. Dışa aktarma işlemi de `audit.export` olarak kayda geçer.

### Yıkıcı işlemlerde onay

Geri alınamaz işlemler (kullanıcı, veri seti, checkpoint, dışa aktarım, değerlendirme seti silme; proje arşivleme; MFA sıfırlama; token iptali; üye çıkarma) bir onay penceresi açar: **Onaylamak için yazın:** satırında gösterilen adı (kaynağın adını, kullanıcı için e-postasını) birebir yazmadan düğme etkin olmaz. Sunucu da aynı denetimi yapar (`confirmation_mismatch`); yalnızca arayüze güvenilmez.

Bu isteklerin gövdesi isteğe bağlı bir `reason` (gerekçe, en fazla 1000 karakter) alanı da taşıyabilir; verilirse denetim kaydının detayına yazılır. Arayüz gerekçeyi eğitim iptalinde (**İptal gerekçesi**) zorunlu olarak sorar. API ile yapılan silmelerde gerekçeyi `{"confirm_name": "...", "reason": "..."}` gövdesinde gönderebilirsiniz.

### Saklama süresi

Denetim kayıtları varsayılan olarak süresiz saklanır (`AUDIT_RETENTION_DAYS=0`). Bir gün sayısı verirseniz CPU worker her gün bu süreden eski kayıtları siler ve silmenin kendisini (`audit.retention_purge`: kaç kayıt, hangi tarihten önce) kayda yazar.

> **Dikkat:** Saklama süresini açmadan önce mevcut kaydı **JSONL** olarak dışa aktarıp arşivleyin. Silme geri alınamaz.

## Onaylar (iki kişi kuralı)

Bir projede **İki kişi kuralı** açıksa model versiyonunun terfisi ve Hugging Face Hub'a yayını doğrudan yapılmaz: bir onay isteği oluşur ve isteği açandan başka biri onaylayınca yürütülür. Ayrıntılı akış: [Modeller, registry, dışa aktarım ve yayın](/app/docs/modeller). Yönetimle ilgili noktalar:

- Kuralı yalnızca yönetici açıp kapatır (**Yönetişim → Kural ve kota**). Kuralın bağladığı kişi onu kapatamaz.
- İsteği açmak için `model:write` (katkıcı ve üstü) yeterlidir; doğrudan aşama yükseltme ise `model:promote` (bakımcı, sahip) ister. Kural açıkken doğrudan yükseltme yetkiden bağımsız olarak `two_person_rule` ile istek açmaya yönlendirilir.
- Onaylayan bu projede `model:approve` yetkisine sahip olmalıdır (**Onaylayıcı**, **Bakımcı**, **Sahip**, yönetici) ve istek sahibi olmamalıdır (`self_approval_forbidden`). Hub yayınını onaylamak ayrıca `export:publish` ister: yayın geri alınamaz, bu yüzden Onaylayıcı yayın isteğini yalnızca reddedebilir. İstek sahibi yalnızca isteğini iptal edebilir.
- **Onayla ve yürüt**'e basıldığında terfi kapısı o anki duruma göre yeniden değerlendirilir; arada bir dosya eksildiyse istek **Başarısız** durumuyla kapanır.
- Reddetmek için gerekçe yazmanız gerekir. Onay API token'ıyla yapılamaz: bir CI hattı kendi isteğini başka birinin token'ıyla onaylayamaz.
- Bekleyen ve geçmiş istekler [Onaylar](/app/approvals) sayfasındadır; her adım denetime `approval.*` olarak yazılır.

## Bildirimler (webhook)

Webhook, platformda bir olay olunca dış bir adrese (Slack/Teams kanalı, CI sistemi) imzalı bir HTTP isteği gönderir. Webhook'ları `webhooks:manage` yetkisi olanlar yönetir (yönetici ve platform operatörü): [Ayarlar](/app/settings) → **Webhooklar** → **Webhook ekle**.

| Olay | Ne zaman |
|---|---|
| `run.completed` | Eğitim koşusu başarıyla bitti |
| `run.failed` | Koşu başarısız oldu ya da worker bağlantısı koptu |
| `run.time_limit_risk` | Ölçülen ETA iş süresi sınırını aşıyor (koşu başına bir kez) |
| `run.auto_resumed` | Süre sınırı dolan eğitim son checkpoint'inden kendiliğinden devam etti |
| `gate.blocked` | Terfi ya da yayın kapısı bir versiyonu durdurdu |
| `disk.threshold` | Disk eşiği aşıldı; eşik geçişinde bir kez, eşiğin altına inince sıfırlanır |
| `approval.requested`, `approval.decided` | İki kişi kuralı: onay bekliyor / karar verildi |
| `alert.firing`, `alert.resolved` | İzleme alarmı tetiklendi / çözüldü: disk %85 üstü, GPU 83 °C üstü, GPU kuyruğunda 5'ten fazla iş, API 5xx oranı %5 üstü. İzleme profili (Prometheus + Alertmanager) açıkken gelir; kurulum geneli olduğu için yalnızca kapsamı boş webhook'lara gider |

- **Kapsam** boş bırakılırsa tüm projelerin olayları (ve disk uyarıları) gelir; bir proje seçilirse yalnızca onunkiler.
- **İmza sırrı** en az 16 karakterdir (**Üret** düğmesiyle de oluşturabilirsiniz) ve alıcıda aynı sır tanımlı olmalıdır. Sır ve tam URL şifreli saklanır, bir daha gösterilmez; liste maskeli URL gösterir (Slack ve Teams URL'leri yol içinde token taşır).
- Her istek `X-Akort-Event`, `X-Akort-Delivery`, `X-Akort-Timestamp` ve `X-Akort-Signature` başlıklarını taşır. İmza zaman damgasını da kapsar; alıcı imzayı doğrulamalı ve eski zaman damgalı istekleri reddetmelidir:

```text
X-Akort-Signature = "v1=" + hex( HMAC-SHA256( sır, "<X-Akort-Timestamp>." + gövde ) )
```

- Hedef adres gönderim anında çözülür ve denetlenir: loopback ve bulut metadata (link-local) adresleri her zaman engellidir; özel ağ adresleri (10.x, 172.16.x, 192.168.x…) yalnızca `WEBHOOK_ALLOW_PRIVATE_TARGETS=true` ise kabul edilir. Yönlendirmeler izlenmez.
- Başarısız gönderim toplam 5 denemeye kadar artan aralıklarla (30 sn, 2 dk, 10 dk, 30 dk) yeniden denenir. Yeniden deneme bağlantı hatalarında ve 5xx, 408, 425, 429 yanıtlarında yapılır; diğer 4xx yanıtları ve güvenlik nedeniyle engellenen hedefler kalıcı hata sayılır. **Gönderim geçmişi** içinden **Yeniden gönder** ile elle de gönderebilirsiniz. **Deneme bildirimi gönder**, alıcıyı kurarken imza doğrulamasını sınamak içindir.
- Bildirim gönderilemese bile olayı yaratan işlem (ör. eğitim) bundan etkilenmez.

## Veri saklama ve yedekleme

### Platformun kendiliğinden sildikleri

| Ne | Kural | Ayar |
|---|---|---|
| Politika dışı checkpoint'ler | Koşu bitince en iyi `keep_best_n` (varsayılan 1) ve son `keep_last_n` (varsayılan 2) checkpoint, korumalı checkpoint'ler ve koşunun en iyi (model versiyonuna kaynak olan) checkpoint'i kalır; diğerleri silinir | Eğitim yapılandırmasında; varsayılanlar `DEFAULT_KEEP_BEST_N`, `DEFAULT_KEEP_LAST_N` |
| Yarım kalan yüklemeler | 24 saatten eski, tamamlanmamış yüklemeler her gece iptal edilir ve parçaları silinir | — |
| Denetim kayıtları | Yalnızca `AUDIT_RETENTION_DAYS` > 0 ise | `AUDIT_RETENTION_DAYS` |

Kaydı olmayan checkpoint nesneleri saatlik temizlikte silinmez, yalnızca raporlanır. Silme ayrı ve onaylı bir adımdır; arayüzde düğmesi yoktur, API ile yapılır ve `infrastructure:operate` (yönetici ya da platform operatörü) ister: önce `GET /api/v1/infrastructure/storage/unregistered-checkpoints` neyin silineceğini ve ne kadar yer açılacağını listeler, sonra `POST /api/v1/infrastructure/storage/unregistered-checkpoints/purge` gövdesinde `prefixes` (ve isteğe bağlı `reason`) ile onaylanan önekler silinir. Her önek silmeden hemen önce yeniden denetlenir; arada kaydı oluşan atlanır (`skipped`). İşlem denetime `storage.purge_unregistered` olarak yazılır. API token'ı küresel yazma yetkisi taşımadığı için bu, oturum açmış kullanıcının erişim belirteciyle yapılır. Checkpoint saklama parametreleri için: [Eğitim parametreleri](/app/docs/egitim-parametreleri).

### Yedekleme

Yedek, veritabanını (platform ve MLflow) ve MinIO kovalarını (`datasets`, `artifacts`, `exports`) kapsar; model önbelleği ve Redis kuyruğu yedeklenmez.

```bash
make backup                                       # ./backups/<zaman> altına
make backup dest=/mnt/yedek                       # başka bir diske
make restore-drill b=backups/<zaman>              # yedeği geçici bir kurulumda geri yükleyip doğrula
```

- **`SECRET_KEY` ve `ENCRYPTION_KEY` yedekte bilerek yoktur**; yedek yalnızca anahtarların parmak izini taşır. Anahtarı şifreli verinin yanına koymak şifrelemeyi anlamsız kılardı. Anahtarı yedekten ayrı (parola kasası, kurumun sır yöneticisi) saklayın. Anahtar kaybolursa veri yine geri gelir; yalnızca şifreli sırlar (token'lar, webhook sırları, MFA sırları) yeniden girilmelidir.
- Tatbikat çalışan kuruluma dokunmaz. Geri yüklemesi denenmemiş bir yedeğe güvenilemez: tatbikatı yedeklemeyle aynı sıklıkta çalıştırın.
- Yedek dizini kullanıcı verisi içerir; şifreli bir ortama taşıyın.

Zamanlama, felakette geri dönüş ve sürüm uyumu için depodaki `docs/backup.md` belgesine bakın.

### Diskteki verinin şifrelenmesi

Veritabanı, veri setleri, checkpoint'ler ve dışa aktarımlar diskte düz durmamalıdır. Kurulumda iki katman vardır (depodaki `docs/install.tr.md`, "Durağan veri şifreleme"):

- Veri diski LUKS ile şifrelenir: PostgreSQL (vektör kolonları dahil) ve bütün birimler bu katmanla korunur.
- Nesne deposu şifrelemesi (SSE-S3): `.env` dosyasına `MINIO_KMS_SECRET_KEY` yazıldığında MinIO nesneleri diskte AES-256 ile saklar. Daha önce yazılmış nesneleri `make encrypt-objects` şifreler. İndirme, yükleme ve eğitim platformda aynen çalışır.

Şifrelemeyi sunucuda `make verify-encryption` ile denetleyebilirsiniz; eksik bir katman varsa komut onu yazar. **Nesne deposu anahtarı kaybolursa şifreli nesneler okunamaz**: `SECRET_KEY` gibi yedekten ayrı saklayın.

## Bu sürümde olmayanlar

Aşağıdaki korumalar bu sürümde yoktur. Kurulumunuzu bunlara güvenerek planlamayın:

| Yok | Bugünkü karşılığı |
|---|---|
| SAML | Yalnızca OIDC |
| SCIM, sağlayıcıdan oturum geri çekme | Kullanıcıyı platformda pasife alın |
| Etkin oturumları listeleme ve tek tek kapatma | Parola değişikliği ya da MFA sıfırlaması bütün oturumları kapatır |
| Boşta kalma zaman aşımı | Erişim belirteci 30 dakika; yenileme 14 gün kullanılmazsa düşer |
| Parola karmaşıklığı, geçmişi, ilk girişte zorunlu değişim | Yalnızca en az 8 karakter kuralı |
| Donanım anahtarı (WebAuthn/passkey), SMS/e-posta kodu | TOTP ve kurtarma kodları |
| Denetim kaydında imza zinciri | API'de düzenleme/silme ucu yok; veritabanı erişimini sınırlayın |

## Yönetici kontrol listesi

Kurulumdan hemen sonra, makineyi ağdaki diğer kullanıcılara açmadan önce:

1. **Sırları denetleyin**: ilk kurulumda `scripts/init_env.sh` `SECRET_KEY`, veritabanı/MinIO/Redis parolalarını ve ilk yönetici parolasını rastgele üretir ve yönetici parolasını bir kez yazdırır. Ağa açık kurulumda `ENVIRONMENT=prod` olmalıdır: bu kipte platform, depodaki örnek değerlerle, 32 karakterden kısa `SECRET_KEY`, 16 karakterden kısa Redis parolası, demo hesaplar (`SEED_DEMO_USERS`) ya da `CORS_ORIGINS=*` ile açılmaz.
2. **İlk yönetici parolasını değiştirin**: **Ayarlar → Hesap → Parola değiştir**. `.env`'deki `SEED_ADMIN_PASSWORD`'ü sonradan değiştirmek mevcut hesabın parolasını değiştirmez; yönetici hesabı yalnızca yoksa oluşturulur.
3. **Yönetici hesabında MFA'yı açın** ve kurtarma kodlarını bir parola kasasına koyun. Ardından `MFA_REQUIRED_ROLES=admin` (ya da `admin,researcher`) ayarlayın.
4. **İkinci bir yönetici oluşturun** (MFA'lı). Biri kilitlenirse diğeri sıfırlar; son yönetici koruması da tek hesaba bağlı kalmanızı önler.
5. **SSO kullanılacaksa**: `OIDC_*` ayarlarını yapın, `OIDC_ALLOWED_DOMAINS` ile kurum alan adını sınırlayın, rol eşlemesini (`OIDC_ROLE_CLAIM`, `OIDC_ROLE_MAP`) kurun ve varsayılan rolü `viewer` bırakın. Acil durum yöneticisini yerel hesap olarak tutun.
6. **Kullanıcıları en düşük yetkiyle açın** (çoğu kişi **Araştırmacı**, yalnızca okuyacaklar **Gözlemci**) ve projelere uygun proje rolüyle (çoğunlukla **Katkıcı**) üye ekleyin.
7. **Hugging Face token'larını ayırın**: indirme için *Read*, yayın için ayrı bir *Write*/*Fine-grained* token. Panelde **Okuma yetkili** / **Yazma yetkili** rozetlerinin beklendiği gibi olduğunu doğrulayın ve her token'ı **Sına** ile sınayın.
8. **İş izolasyonunu doğrulayın**: `S3_CREDENTIAL_MODE=scoped` ve `JOB_READ_ONLY_ROOTFS=true` kalsın. Kurum dışına veri çıkmaması gerekiyorsa modelleri önbelleğe indirdikten sonra `ALLOW_TRAINING_EGRESS=false` yapın.
9. **Kota ve iki kişi kuralını ayarlayın**: paylaşılan makinede her projeye GPU-saat ve depolama kotası koyun; üretime terfi edilecek modellerin projesinde **İki kişi kuralı**'nı açın.
10. **Denetim kaydını planlayın**: saklama süresi gerekiyorsa `AUDIT_RETENTION_DAYS`'i açmadan önce dışa aktarın; düzenli dışa aktarımı (JSONL) arşiv sürecinize ekleyin.
11. **Webhook kurun** (isteğe bağlı): `run.failed`, `disk.threshold` ve `approval.requested` olayları için bir kanal tanımlayın, **Deneme bildirimi gönder** ile imza doğrulamasını sınayın.
12. **Yedek alın ve tatbikat yapın**: `make backup` → `make restore-drill b=...`. `SECRET_KEY`'i, `ENCRYPTION_KEY`'i ve (açıksa) `MINIO_KMS_SECRET_KEY`'i yedekten ayrı saklayın. Diskteki şifrelemeyi `make verify-encryption` ile denetleyin.
13. **İşten çıkışları planlayın**: kullanıcıyı **Ayarlar → Kullanıcılar → Kullanıcıyı düzenle** ile pasife alın (oturumu ve API token'ları hemen reddedilir); SSO'da sağlayıcıdan kapatmak tek başına yetmez.
