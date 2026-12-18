# ADR-0019: MLflow isteğe bağlı bir aynadır, varsayılan olarak kapalıdır

[English](0019-optional-mlflow.md)

**Durum:** Kabul edildi · **Tarih:** 2026-10-17 · **İlgili:** [ADR-0003](0003-no-mlflow-model-registry.tr.md)

## Bağlam

MLflow ilk sürümden beri her kurulumda çalışıyordu.

- Worker her eğitim için bir MLflow koşusu açıyor ve parametrelerini yazıyordu; eğitim
  betiği de metrikleri canlı yazıyordu.
- Oysa Akort'un doğruluk kaynağı baştan beri PostgreSQL'dir: koşular, metrik serileri,
  model versiyonları. Model Registry kullanılmaz
  ([ADR-0003](0003-no-mlflow-model-registry.tr.md)).
- Arayüz MLflow'dan hiçbir şey okumuyordu. Kodda metrik okuyan bir yardımcı vardı, ama
  hiçbir yerden çağrılmıyordu.
- MLflow'da kimlik doğrulaması yoktur ve artifact'ları MinIO'nun root kimliğiyle sunar; bu
  yüzden yalnızca `127.0.0.1`'e bağlanıyor ve SSH tüneliyle açılıyordu.
- İki Linux test makinesinde ([test ortamları](../test-environments.tr.md)) MLflow,
  hepsi otomatik yazılmış 18 deney ve 170 koşu (DGX Spark) ile 68 deney ve 285 koşu
  (RTX 4060'lı iş istasyonu) biriktirmişti; bunlara MLflow arayüzünden bakan yoktu.

Sonuç olarak her kurulum, ürünün yararlanmadığı bir konteyner, bir imaj ve hazırlık
denetiminde bir bağımlılık taşıyordu.

## Karar

1. MLflow isteğe bağlı bir aynadır. Tek ayar `MLFLOW_TRACKING_URI`'dir:
   - Boş (yeni kurulumda varsayılan): kapalı. MLflow servisi başlamaz, Akort ona yazmaz ve
     `/health/ready` onu denetlemez.
   - `http://mlflow:5000`: Akort'un kendi MLflow servisi. `scripts/compose.sh` `mlflow`
     compose profilini kendisi açar. Profiller bayrak olarak geçirildiği için `.env`'deki
     `COMPOSE_PROFILES` ve komut satırındaki `--profile` çalışmaya devam eder.
   - Başka bir adres: kendi MLflow sunucunuz. Akort oraya yazar, yerel servis başlamaz.
2. Kapalıyken veri kaybolmaz. Geçmiş koşular PostgreSQL'in `mlflow` şemasında durur ve
   servis yeniden açılınca görünür.
3. Kullanılmayan metrik okuma yardımcısı kaldırıldı. MLflow'dan okuyan bir kod yolu yok.

## Sonuçlar

- Mevcut bir kurulumda MLflow'u kapatmak için `.env`'deki değeri boşaltın
  (`MLFLOW_TRACKING_URI=`) ve `mlflow` konteynerini durdurun. Açmak için değeri
  `http://mlflow:5000` yapın ve `./scripts/compose.sh up -d` çalıştırın.
- `MLFLOW_TRACKING_URI` eğitim konteynerine boş ulaşır. `Reporter` MLflow'a yazmaz;
  Hugging Face Trainer'ın MLflow entegrasyonu da zaten kapalıdır (`report_to=[]`).
- MLflow kapalıyken koşunun **Konfigürasyon** sekmesindeki **MLflow run** alanı boş kalır.
