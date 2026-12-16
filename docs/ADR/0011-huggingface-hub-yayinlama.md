# ADR-0011: Hugging Face Hub'a yayınlama

**Durum:** Kabul · **Tarih:** 2026-09

## Bağlam

Platform modeli eğitiyor, değerlendiriyor ve dışa aktarıyordu; ama çıktı yerel bir
dosyaydı. Eğitilen modeli paylaşmanın yolu dosyayı indirip elle yüklemekten geçiyordu —
ve elle yüklenen bir depoda model kartı, lisans ve köken bilgisi genellikle kayboluyor.

## Karar

Yayınlama **yeni bir export hedefi** olarak eklendi (`huggingface-hub`), ayrı bir job
tipi olarak değil. Böylece kuyruk, iptal, log akışı, artifact kaydı ve denetim zaten
çalışan yollardan geçer.

Yükleme kendi konteynerinde koşar (`akort/export-hf-hub:1`) ve **hiçbir şey hesaplamaz**:
platformun zaten ürettiği ağırlıkları ve model kartını alıp yükler. Yeni ağırlık üretmek
merge/gguf export'larının işidir.

### Neden ayrı ve küçük bir image

Bu, ağın dışına çıkan **tek** export hedefidir. CUDA tabanlı eğitim image'ı ~8 GB'dır ve
derleyici, CUDA kütüphaneleri, PyTorch içerir — bir dosya yüklemek için hiçbiri gerekmez.
`akort/training-base-cpu:1` üzerine yalnızca `huggingface_hub` kurulur.

### Kapılar

Yayınlama geri alınamaz. Depo silinse bile ağırlıklar indirilmiş, önbelleklenmiş ve
indekslenmiş olabilir. Bu yüzden diğer hedeflerden daha sert kuralları vardır
(`app/services/hub_publish.py`):

| Kural | Neden |
|---|---|
| DEMO (mock) sürüm yayınlanamaz | Ağırlıklar gerçek bir eğitimden gelmiyor |
| HF token'ı tanımlı olmalı | Yazma yetkisi gerekir (ADR-0010) |
| Taban model lisansı bilinmeli | Hakkınız olmayan ağırlıkları dağıtma riski |
| Kaynak checkpoint silinmemiş olmalı | Yüklenecek bir şey yok |
| Depo **varsayılan olarak özel** | Yanlışlıkla herkese açmak geri alınamayan tek hata |
| Doğrulanmamış sürüm → uyarı | Engel değil: taslağı özel bir depoya yüklemek meşru |

Model kartı **kapatılamaz**. Lisans ve kısıtların ağırlıklarla birlikte yolculuk etmesi
gerekir; `include_model_card` konfigürasyonda her zaman `true`'ya zorlanır.

### Arayüz

Kapılar form açılır açılmaz gösterilir — kullanıcı depo adını yazıp gönderdikten sonra
değil. "Herkese açık" seçildiğinde ne olacağı açık bir uyarıyla anlatılır ve gönder
düğmesi renk değiştirir.

## Sonuçlar

- Token yalnızca konteyner ortamına geçer; `config.json`'a yazılmaz, log'a düşmez.
- Yüklenecek dosya listesi yükleme **başlamadan önce** log'a yazılır: kullanıcı neyin
  dışarı çıkacağını iş bitmeden görür.
- Optimizer durumu, `trainer_state.json` gibi platform içi dosyalar yüklenmez.
- Hub'da ağırlıklar, `README.md` (model kartı) ve lisans dosyaları birlikte durur.
- Platform hâlâ **serving yapmaz**; yayınlama bir dağıtım adımıdır, bir servis değil.
