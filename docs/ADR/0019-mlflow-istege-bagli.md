# ADR-0019: MLflow isteğe bağlı bir ayna; varsayılan kapalı

**Durum:** Kabul · **Tarih:** 2026-10-17 · **İlgili:** [ADR-0003](0003-mlflow-registry-kullanilmiyor.md)

## Bağlam

MLflow ilk sürümden beri her kurulumda çalışıyordu.

- Worker her eğitim için bir MLflow run'ı açıp parametreleri yazıyordu; eğitim betiği metrikleri
  canlı yazıyordu.
- Platformun doğruluk kaynağı ise baştan beri PostgreSQL'dir: koşular, metrik serileri, model
  versiyonları. Model Registry kullanılmaz (ADR-0003).
- Arayüz MLflow'dan hiçbir şey okumuyordu. Metrik okuma yardımcısı kodda vardı ama hiçbir yerden
  çağrılmıyordu.
- MLflow'da kimlik doğrulaması yok ve artifact'ları MinIO root kimliğiyle sunuyor. Bu yüzden
  yalnızca `127.0.0.1`'e bağlıydı ve SSH tüneliyle açılıyordu.
- Ölçüm (2026-10-17): Spark'ta 18 deney / 170 run, Arch'ta 68 / 285; hepsi otomatik yazılmıştı.
  Ofiste MLflow arayüzünü kullanan bilinmiyor.

Sonuç: her kurulumda bir konteyner, bir imaj ve hazırlık denetiminde bir bağımlılık taşınıyordu,
ama ürün bunlardan yararlanmıyordu.

## Karar

1. MLflow **isteğe bağlı bir ayna**dır. Tek ayar `MLFLOW_TRACKING_URI`'dir:
   - **Boş (yeni kurulumda varsayılan):** kapalı. MLflow servisi başlamaz, platform ona yazmaz,
     `/health/ready` ona bakmaz.
   - **`http://mlflow:5000`:** platformun kendi servisi. `scripts/compose.sh` `mlflow` compose
     profilini kendisi açar. Profiller bayrak olarak verilir; `.env`'deki `COMPOSE_PROFILES` ve
     komut satırındaki `--profile` korunur.
   - **Başka bir adres:** kurumun kendi MLflow sunucusu. Platform oraya yazar, yerel servis başlamaz.
2. Kapalıyken hiçbir veri kaybolmaz. Geçmiş run'lar PostgreSQL'in `mlflow` şemasında durur ve
   servis yeniden açılınca görünür.
3. Kullanılmayan metrik okuma yardımcısı kaldırıldı. MLflow'dan okuma yolu yoktur.

## Sonuçlar

- Spark ve Arch 2026-10-17'de kapatıldı: `.env`'de `MLFLOW_TRACKING_URI=`, `mlflow` konteyneri
  durduruldu. Açmak için değeri `http://mlflow:5000` yapıp `./scripts/compose.sh up -d` yeter.
- Eğitim konteynerine `MLFLOW_TRACKING_URI` boş gider. `Reporter` MLflow'a yazmaz; HF Trainer'ın
  MLflow eklentisi zaten kapalıdır (`report_to=[]`).
- Koşunun **Konfigürasyon** künyesindeki **MLflow run** alanı kapalıyken boş kalır.
