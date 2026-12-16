# ADR-0003: MLflow Model Registry kullanılmıyor

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

MLflow, run/parametre/metrik/artifact takibi için kullanılıyor. MLflow'un ayrıca bir Model
Registry bileşeni var: model versiyonları, aşamalar (staging/production) ve geçiş akışı.

## Karar

MLflow **yalnızca** izleme için kullanılır. Model Registry **kullanılmaz**. Model
versiyonları, durumları ve promote akışı PostgreSQL'deki `ModelVersion` tablosunda yaşar.

## Gerekçe

- **Tek doğruluk kaynağı:** Model versiyonunun kaynak run'ı, checkpoint'i, metrik
  anlık görüntüsü, promote gerekçesi, export çıktıları ve audit kaydı zaten kendi
  şemamızda. Registry ikinci bir doğruluk kaynağı yaratır ve iki sistemi senkron tutmak
  gerekir.
- **Promote kapısı bize ait:** Gold set üzerinde değerlendirme, mevcut promoted versiyonla
  karşılaştırma ve gerekçeli override — bunların hiçbiri MLflow Registry'nin aşama
  modeline temiz oturmuyor.
- **Mock run izolasyonu:** DEMO run'lardan türeyen versiyonların promote edilemeyeceği
  kuralı kendi durum makinemizde açıkça ifade ediliyor.
- **Yetkilendirme:** RBAC ve satır düzeyi proje erişimi kendi katmanımızda; MLflow'un
  kendi yetkilendirmesi yok.

## Sonuçlar

- `TrainingRun.mlflow_run_id` bağlantıyı korur; metrik geçmişi MLflow'dan okunabilir.
- Frontend MLflow'a **doğrudan bağlanmaz**; metrikleri backend üzerinden alır.
- MLflow erişilemezse eğitim engellenmez; yalnızca izleme kaybı olur ve loglanır.
