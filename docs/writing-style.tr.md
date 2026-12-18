# Yazım ilkeleri

[English](writing-style.md)

Akort belgelerinin nasıl bir dille yazıldığını ve nedenini anlatır. README, bu klasördeki
belgeler, uygulama içi kılavuz (`frontend/src/content/`) ve arayüz metinleri için
geçerlidir.

## Kimler okuyor

Kendi modellerini kendi denetimlerindeki donanımda eğitip kullanmak isteyenler: tek iş
istasyonuyla çalışan bir araştırmacı, bir GPU sunucusunu paylaşan küçük bir ekip, bir
üniversite laboratuvarı, verisini bulut API'sine gönderemeyen bir şirket. Kimi PyTorch'u
çok iyi bilir, kimi hiç eğitim döngüsü yazmamıştır. Birçoğu İngilizceyi ikinci dil
olarak okur. Okurların hiçbiri kod yazılırken orada değildi.

## Üslup

- Okura "siz" diye seslenin. Önce ne yapması gerektiğini, sonra nedenini söyleyin.
- Sade kelimeler ve kısa cümleler kullanın, her cümlede tek bir fikir olsun. Genel bir
  iddia yerine somut bir örnek verin: "8 GB'lık bir karta 3B bir model için QLoRA sığar"
  cümlesi, "tüketici donanımında verimli" demekten çok daha fazlasını anlatır.
- Sınırlar konusunda dürüst olun. Bir şey yavaşsa, yaklaşıksa, test edilmemişse ya da
  eksikse bunu dipnotta değil, okurun bilmesi gereken yerde söyleyin.
- Sıcak bir dil kullanın ama lafı uzatmayın. Şaka, ünlem işareti ve emoji kullanmayın.
- Bir terimi ilk geçtiği yerde açıklayın ya da açıklandığı yere bağlantı verin.

## Yazılmayacaklar

- İç tarihçe: issue numaraları (`BUG-…`, `P8`), "canlı 2026-10-03:" gibi olay notları,
  projenin geliştirildiği makinelerin adları ve tek bir ekibin çalışma biçimine
  göndermeler. Hikâyeyi değil, ondan çıkan dersi yazın. Olay günlüğü yerine şöyle bir cümle
  kurun: "Yükleme, ağ hatasından sonra yeniden dener; eskiden kopan bir bağlantı 70 GB'lık
  bir yayını yarıda bırakıyordu."
- Pazarlama dili: "güçlü", "sağlam", "kusursuz", "son teknoloji", "her şeyi kapsayan",
  "zahmetsiz", "devrim niteliğinde", "sınıfının en iyisi", "oyunun kurallarını
  değiştiren", "potansiyelinizi açığa çıkarın" gibi sözler. İngilizce metinlerde
  [İngilizce sayfadaki](writing-style.tr.md) liste geçerlidir.
- Dolgu: "Bu bölümde … göreceğiz", "Şunu belirtmek gerekir ki…", cümle başında "Ayrıca",
  "Bunun yanı sıra", "Üstelik"; "basitçe", "kolayca" ve dolgu olarak kullanılan "sadece"
  ("sadece şu komutu çalıştırın"); bölümü baştan tekrar eden bir kapanış paragrafı.
- Metne makine üretimi havası veren alışkanlıklar: her maddenin başında kalın bir ifade,
  hep üç sıfattan oluşan listeler, iki cümlede bir uzun tire, soru biçiminde başlıklar, her
  paragrafın bir özet cümlesiyle bitmesi. Kalın yazıyı arayüz etiketleri (**Kuyruğa al**)
  ve seyrek kullanılan uyarılar için ayırın; tabloyu yalnızca gerçek karşılaştırmalarda
  kullanın.

## Sayılar ve donanım

Ölçülmüş her sayı nerede ölçüldüğünü söyler. Proje üç makinede geliştirildi ve test
edildi; bu makineler [Test ortamları](test-environments.tr.md) sayfasında anlatılıyor. Bir
ölçüm aktarırken oraya bağlantı verin ve cümleyi başka donanımda da işe yarayacak biçimde
kurun: "8 GB'lık referans kartta bu iş 12 dakika sürer; süre kabaca token sayısıyla
birlikte artar." Tek bir makinenin sonucunu Akort'un bir özelliğiymiş gibi sunmayın.

## Türkçe

Türkçe kılavuz ve belgeler Türkçe yazılır, kelimesi kelimesine çevrilmez. Türkçe arayüzün
terimlerini kullanın (`frontend/src/i18n/tr.ts`): eğitim, değerlendirme, veri seti, dışa
aktarım. Türk mühendislerin olduğu gibi kullandığı teknik kelimelere (LoRA, checkpoint,
GGUF, token) dokunmayın. Türkçe karakterlerin hepsini kullanın, doğal bir söz dizimiyle
yazın ve okura "siz" diye seslenin. Aynı kurallar burada da geçerlidir: iç tarihçe yok,
pazarlama dili yok.

## Pull request açmadan önce

Sayfayı, projeyi hiç görmemiş biri gözüyle okuyun. Bir cümleyi anlamak için yazarın
hafızası gerekiyorsa o cümleyi yeniden yazın.
