# ADR-0011: Hugging Face Hub'a yayın

[English](0011-hugging-face-hub-publishing.md)

**Durum:** Kabul edildi · **Tarih:** 2026-09

## Bağlam

Akort bir modeli eğitebiliyor, değerlendirebiliyor ve dışa aktarabiliyordu, ama sonuç
yerel bir dosyaydı. Paylaşmak için dosyayı indirip elle yüklemek gerekiyordu ve elle
yüklenen bir depoda model kartı, lisans ve köken bilgisi genellikle kayboluyordu.

## Karar

Yayın, ayrı bir iş türü olarak değil, yeni bir dışa aktarım hedefi (`huggingface-hub`)
olarak eklendi. Böylece kuyruk, iptal, log akışı, artifact kayıtları ve denetim kaydı zaten
çalışan yollardan geçer.

Yükleme kendi konteynerinde (`akort/export-hf-hub:1`) koşar ve hiçbir şey hesaplamaz:
Akort'un daha önce ürettiği ağırlıkları ve model kartını yükler. Yeni ağırlıkları
birleştirme ve GGUF dışa aktarımları üretir.

### Ayrı ve küçük bir imaj

Ağın dışına veri gönderen tek dışa aktarım hedefi budur. CUDA tabanlı eğitim imajı
yaklaşık 8 GB'tır ve bir derleyici, CUDA kütüphaneleri ve PyTorch içerir; bir dosya
yüklemek için bunların hiçbiri gerekmez. Yükleme imajı, `akort/training-base-cpu:1`
üzerine yalnızca `huggingface_hub` eklenerek oluşturulur.

### Kapılar

Yayın geri alınamaz. Depo silinse bile ağırlıklar çoktan indirilmiş, önbelleğe alınmış ve
dizinlenmiş olabilir. Bu yüzden bu hedefin kuralları diğerlerinden sıkıdır
(`app/services/hub_publish.py`):

| Kural | Neden |
|---|---|
| DEMO (mock) bir versiyon yayınlanamaz | Ağırlıklar gerçek bir eğitimden gelmez |
| Bir HF token'ı ayarlı olmalı | Yazma yetkisi gerekir ([ADR-0010](0010-encrypted-user-secrets.tr.md)) |
| Taban modelin lisansı bilinmeli | Aksi halde dağıtma hakkınız olmayan ağırlıkları dağıtabilirsiniz |
| Kaynak checkpoint silinmemiş olmalı | Yüklenecek bir şey kalmaz |
| Depo varsayılan olarak özeldir | Yanlışlıkla herkese açmak geri alınamayan tek hatadır |
| Doğrulanmamış versiyon uyarı alır | Engel değildir: özel bir depoya taslak yüklemek meşrudur |

Model kartı kapatılamaz. Lisans ve kısıtlar ağırlıklarla birlikte gitmelidir; bu yüzden
yapılandırmada `include_model_card` her zaman `true`'ya zorlanır.

### Arayüz

Form, kapıları kullanıcı depo adını yazıp gönderdikten sonra değil, açılır açılmaz
gösterir. **Herkese açık** seçildiğinde ne olacağını anlatan bir uyarı çıkar ve gönder
düğmesinin rengi değişir.

## Sonuçlar

- Token yalnızca konteynerin ortamına verilir. `config.json`'a yazılmaz ve loga düşmez.
- Yüklenecek dosyaların listesi yükleme başlamadan loga yazılır; kullanıcı iş bitmeden
  makineden neyin çıkacağını görür.
- Yalnızca Akort içinde anlamı olan dosyalar, örneğin optimizer durumu ve
  `trainer_state.json`, yüklenmez.
- Hub'da ağırlıklar, `README.md` (model kartı) ve lisans dosyaları bir arada durur.
- Akort hâlâ model sunmaz (serving). Yayın bir dağıtım adımıdır, bir servis değil.
