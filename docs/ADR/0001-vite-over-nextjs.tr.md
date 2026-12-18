# ADR-0001: Frontend için Next.js yerine Vite

[English](0001-vite-over-nextjs.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Arayüz, oturum açılarak kullanılan ve yoğun veri gösteren ekranlardan oluşur. Kapalı bir
ağda tek bir makinede çalışır; bu yüzden ne sunucu tarafında oluşturmaya (SSR) ne de arama
motorlarında görünürlüğe (SEO) ihtiyacı vardır. Docker Compose içinde tek bir servis olarak
kurulur.

## Karar

Frontend Vite, React 18 ve TypeScript ile yazılır. Üretim derlemesi, nginx'in sunduğu
statik bir pakettir.

## Gerekçe

- Next.js'in sunucu katmanının burada bir bedeli var ve karşılığında bir şey getirmiyor.
  İşletilecek ve izlenecek ikinci bir Node çalışma ortamı, güncellenecek ikinci bir
  bağımlılık ağacı ve yamalanacak ikinci bir saldırı yüzeyi demektir; buna karşılık SSR ya
  da SEO kazancı yoktur.
- Vite'ın anlık modül değişimi (HMR), geliştirme sırasında en çok değişen ekranlar olan
  ağır grafik ve tablo ekranlarında da hızlı kalır.
- Kurulum, `dist/` dizinini nginx'e kopyalamaktan ibarettir. Sağlık denetimi basittir,
  yeniden başlatma anlıktır, kaynak kullanımı yok denecek kadar azdır.
- Bütün veri FastAPI backend'inden geçer ve API sınırı net kalır. Next.js'in server
  action ve route handler'ları iş mantığını iki yere bölmeyi kolaylaştırırdı.

## Sonuçlar

- Bir özellik SSR gerektirirse (örneğin paylaşılabilir, herkese açık bir rapor sayfası)
  bu karar yeniden ele alınır.
- Rota bazlı kod bölme (`React.lazy`) ilk indirmeyi küçük tutar; Recharts gibi ağır
  kütüphaneler ayrı bir parçadadır.
- nginx derin bağlantıları `try_files ... /index.html` ile çözer.
