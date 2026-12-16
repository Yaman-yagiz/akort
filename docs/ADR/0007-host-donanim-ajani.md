# ADR-0007: Gerçek donanım ölçümü için host ajanı

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Platform, kullanıcıya "bu makinede hangi modeli eğitebilirsin?" sorusunu yanıtlıyor.
Yanıt yanlış olursa kullanıcı saatler süren bir OOM'a hazırlanmış olur. Dolayısıyla
hesabın girdisi olan CPU / RAM / disk / GPU değerlerinin **gerçek makineye** ait olması
gerekir.

Sorun ölçüldü: bu projenin geliştirme makinesinde API konteyneri 8 çekirdek, 4.8 GB RAM
ve 62.8 GB disk görüyordu. Gerçek makine 18 çekirdek, 48 GB RAM ve 926 GB disk. Fark bir
hata değil, Docker Desktop'ın macOS ve Windows'taki mimarisinin doğal sonucu: konteyner
ayrı bir Linux VM'inde çalışır ve host donanımını göremez. Linux'ta bile konteyner
cgroup limitlerini görür, host toplamlarını değil.

Sessizce yanlış değer göstermek, hiç göstermemekten kötüdür.

## Karar

Üç kademeli bir ölçüm zinciri ve **her ölçümün kaynağını taşıması** kararlaştırıldı.

### 1. Host ajanı (`agent/host_agent.py`) — tercih edilen

Host üzerinde çalışan, yalnızca standart kütüphaneyle yazılmış küçük bir HTTP sunucusu.

- `127.0.0.1` üzerinde dinler, dışarıya açılmaz.
- `AKORT_AGENT_TOKEN` ile Bearer kimlik doğrulaması ister.
- **Salt okunurdur**: hiçbir uç komut çalıştırmaz, dosya yazmaz. API'nin kullanıcıdan
  gelen string'i komut olarak yürütmeme kuralı (Bölüm 0.2) burada da geçerlidir.
- NVIDIA GPU telemetrisini `pynvml` ile, Apple GPU bilgisini `system_profiler` ile okur.
- Bellek bant genişliğini **gerçekten ölçer** (numpy ile STREAM-copy); tablodan okumaz.

### 2. Host mount (yalnızca Linux)

`infra/docker-compose.hostmetrics.yml` host `/proc` ve `/` dizinlerini **read-only**
bağlar; `psutil` `PROCFS_PATH` ile host değerlerini okur. Ajan gerektirmez ama GPU
telemetrisi vermez.

### 3. Konteyner içi okuma — son çare

Değer yine üretilir, ama `source: container` ve `trustworthy: false` ile işaretlenir ve
arayüzde açık bir uyarı gösterilir.

## Sonuçlar

- Her ölçüm `source` (`host-agent` / `host-mount` / `container` / `unknown`) ve
  `trustworthy` alanlarını taşır. Arayüz güvenilmeyen ölçümü rozetle ve uyarıyla gösterir.
- Güvenilmeyen bir ölçümden **donanım profili türetilmez** (`/hardware/detected` `null`
  döner). Uydurma profil üretmek yerine kullanıcı ajanı başlatmaya yönlendirilir.
- Ölçülmemiş bellek bant genişliği `null` kalır; bu durumda token/s tahmini **hiç
  gösterilmez** (Bölüm 0.2: uydurma metrik yasak). Apple M5 ailesinin profilleri bu
  nedenle bant genişliği taşımaz ve nedenini not olarak açıklar.
- Ajan isteğe bağlıdır; çalışmıyorsa platform çalışmaya devam eder, yalnızca ölçüm
  kalitesi düşer ve bu açıkça belirtilir.
