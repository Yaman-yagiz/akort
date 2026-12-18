# ADR-0003: MLflow Model Registry kullanılmaz

[English](0003-no-mlflow-model-registry.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09 · **İlgili:** [ADR-0019](0019-optional-mlflow.tr.md)

## Bağlam

MLflow koşuları, parametreleri, metrikleri ve artifact'ları takip eder. Bir de Model
Registry bileşeni vardır: model versiyonları, aşamalar (staging, production) ve aşamalar
arasındaki geçişler.

## Karar

MLflow yalnızca takip için kullanılır, Model Registry kullanılmaz. Model versiyonları,
durumları ve terfi (promote) akışı Akort'un PostgreSQL'deki kendi `ModelVersion`
tablosunda tutulur.

## Gerekçe

- Tek bir doğruluk kaynağı olur. Bir model versiyonunun kaynak koşusu, checkpoint'i,
  metrik özeti, terfi gerekçesi, dışa aktarım çıktıları ve denetim kaydı zaten Akort'un
  şemasındadır. Registry ikinci bir doğruluk kaynağı olurdu ve ikisini eşit tutmak
  gerekirdi.
- Terfi kapısı Akort'a aittir: gold set üzerinde değerlendirme, o an yayında olan
  versiyonla karşılaştırma ve yazılı gerekçe isteyen bir geçersiz kılma. Bunların hiçbiri
  MLflow registry'nin aşama modeline temiz biçimde oturmaz.
- DEMO (mock) koşulardan gelen versiyonlar terfi ettirilemez. Akort'un kendi durum
  makinesi bu kuralı açıkça ifade eder.
- Yetkilendirme (roller ve her projenin satırlarına erişim) Akort'un kendi katmanındadır.
  MLflow'un kendi yetkilendirmesi yoktur.

## Sonuçlar

- `TrainingRun.mlflow_run_id` MLflow koşusuna bağlantıyı tutar; metrik geçmişi orada
  görülebilir.
- Frontend MLflow'a hiç bağlanmaz; metrikleri backend'den alır.
- MLflow'a ulaşılamazsa eğitim engellenmez. Yalnızca takip kaybolur ve bu loglanır.
- MLflow sonradan varsayılan olarak kapalı, isteğe bağlı bir aynaya dönüştü
  ([ADR-0019](0019-optional-mlflow.tr.md)).
