# ADR-0007: Gerçek donanımı bir host ajanı ölçer

[English](0007-host-hardware-agent.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Akort, "bu makinede hangi modeli eğitebilirim?" sorusunu yanıtlar. Yanıt yanlışsa
kullanıcı, koşunun saatler sonrasında bellek yetersizliği (OOM) hatasıyla karşılaşır. Bu
yüzden hesabı besleyen CPU, RAM, disk ve GPU değerleri gerçek makineden gelmelidir.

Aradaki fark ölçüldü. Geliştirmede kullanılan MacBook Pro'da
([test ortamları](../test-environments.tr.md)) API konteyneri 8 çekirdek, 4,8 GB RAM ve
62,8 GB disk görüyordu; makinenin kendisinde 18 çekirdek, 48 GB RAM ve 926 GB disk var.
Bu bir hata değil, Docker Desktop'ın macOS ve Windows'taki çalışma biçimidir: konteynerler
ayrı bir Linux sanal makinesinde koşar ve host donanımını göremez. Linux'ta bile konteyner
host'un toplamlarını değil, cgroup sınırlarını görür.

Yanlış bir değeri sessizce göstermek, hiçbir şey göstermemekten kötüdür.

## Karar

Ölçümler, tercih sırasına göre üç kaynaktan oluşan bir zincirden gelir ve her ölçüm hangi
kaynaktan geldiğini kaydeder.

### 1. Host ajanı (`agent/host_agent.py`), tercih edilen

Host üzerinde çalışan küçük bir HTTP sunucusu. Sunucunun kendisi Python'un standart
kütüphanesinden gelir; `psutil` gerektirir, `pynvml` ve numpy kuruluysa onları da kullanır.

- `127.0.0.1`'i dinler, makinenin dışına açılmaz.
- `AKORT_AGENT_TOKEN` ile Bearer kimlik doğrulaması ister.
- Salt okunurdur: hiçbir uç komut çalıştırmaz ya da dosya yazmaz. API'nin aldığı bir
  metni asla komut olarak çalıştırmaması kuralı
  ([temel kurallar](../../CONTRIBUTING.md#ground-rules)) burada da geçerlidir.
- NVIDIA GPU telemetrisini `pynvml` ile, Apple GPU bilgisini `system_profiler` ile okur.
- Bellek bant genişliğini bir tablodan okumaz, ölçer (numpy ile STREAM tarzı bir kopyalama
  testi).

### 2. Host bağlama (yalnızca Linux)

`infra/docker-compose.hostmetrics.yml` host'un `/proc` ve `/` dizinlerini salt okunur
bağlar; `psutil` host değerlerini `PROCFS_PATH` üzerinden okur. Ajana gerek yoktur, ama
GPU telemetrisi de yoktur.

### 3. Konteyner içinden okuma, son çare

Yine bir değer üretilir, ama `source: container` ve `trustworthy: false` olarak
işaretlenir ve arayüz açık bir uyarı gösterir.

## Sonuçlar

- Her ölçüm `source` (`host-agent`, `host-mount`, `container` ya da `unknown`) ve
  `trustworthy` alanlarını taşır. Arayüz güvenilmeyen bir ölçümü bir rozet ve uyarıyla
  gösterir.
- Güvenilmeyen bir ölçümden donanım profili türetilmez: `/hardware/detected` `null`
  döner ve uydurma bir profil yerine kullanıcıdan ajanı başlatması istenir.
- Ölçülmemiş bellek bant genişliği `null` kalır; bu durumda token/s tahmini hiç
  gösterilmez, çünkü Akort ölçmediği bir sayıyı göstermez. Aynı nedenle Apple M5 ailesi
  profillerinde bant genişliği yoktur ve bir not nedenini açıklar.
- Ajan isteğe bağlıdır. Çalışmıyorsa platform çalışmaya devam eder, ölçümler daha az
  güvenilir olur ve arayüz bunu açıkça söyler.
