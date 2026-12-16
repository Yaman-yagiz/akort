# ADR-0001: Frontend için Next.js yerine Vite

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Arayüz, kapalı bir ağda tek makinede çalışan, oturum arkasındaki yoğun veri ekranlarından
oluşuyor. Sunucu tarafı render (SSR) ve arama motoru görünürlüğü (SEO) için hiçbir
gereksinim yok. Dağıtım hedefi Docker Compose içinde tek bir servis.

## Karar

Vite + React 18 + TypeScript kullanılır. Üretim çıktısı statik bir bundle'dır ve nginx
tarafından servis edilir.

## Gerekçe

- **Next.js'in sunucu katmanı burada bedava değil:** işletilecek ikinci bir Node çalışma
  zamanı, izlenecek ikinci bir process, güncellenecek ikinci bir bağımlılık ağacı ve
  yamanacak ikinci bir saldırı yüzeyi demek. Karşılığında SSR/SEO kazancı yok.
- **Dev döngüsü:** Vite'ın HMR'ı, yoğun grafik ve tablo ekranlarında belirgin şekilde
  hızlı; geliştirme sırasında en çok dokunulan yer burası.
- **Dağıtım:** `dist/` dizini nginx'e kopyalanır. Sağlık kontrolü basit, yeniden başlatma
  anlık, kaynak tüketimi ihmal edilebilir.
- **API sınırı net kalır:** Tüm veri erişimi FastAPI üzerindendir. Next.js'in server
  action / route handler'ları, iş mantığının iki yere dağılmasını kolaylaştırırdı.

## Sonuçlar

- SSR gerektiren bir ihtiyaç (örneğin paylaşılabilir public rapor sayfası) doğarsa bu
  karar yeniden değerlendirilir.
- İlk yükleme boyutu route bazlı kod bölme ile yönetilir (`React.lazy`), ağır kütüphaneler
  (Recharts) ayrı chunk'tadır.
- Derin bağlantılar nginx'te `try_files ... /index.html` ile çözülür.
