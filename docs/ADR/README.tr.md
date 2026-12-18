# Mimari karar kayıtları

[English](README.md)

Mimari karar kaydı (ADR), tek bir tasarım kararını anlatan kısa bir nottur: kararı
gerektiren durumu, neyin seçildiğini ve bunun sonuçlarını yazar. Kodu değiştirmeden önce
neden bu şekilde kurulduğunu anlamak için bu kayıtları okuyun. Değişikliğiniz Akort'un
yapısını ya da kapsamını değiştiriyorsa (yeni bir servis, yeni bir bağımlılık ya da farklı
bir güven sınırı gibi) aynı düzende (durum, tarih, bağlam, karar, sonuçlar) yeni bir kayıt
yazın ve yerini aldığı eski kaydı yeniden yazmak yerine "yerini yenisine bıraktı" diye
işaretleyin.

| No | Karar | Durum |
|---|---|---|
| [0001](0001-vite-over-nextjs.tr.md) | Frontend için Next.js yerine Vite | Kabul edildi |
| [0002](0002-arq-over-celery.tr.md) | İş kuyrukları için Celery yerine arq | Kabul edildi |
| [0003](0003-no-mlflow-model-registry.tr.md) | Akort kendi model registry'sini tutar; MLflow Model Registry kullanılmaz | Kabul edildi |
| [0004](0004-in-app-jwt-instead-of-keycloak.tr.md) | Keycloak yerine uygulama içi JWT kimlik doğrulaması | Kısmen yerini 0013 ve 0017'ye bıraktı |
| [0005](0005-compute-provider-interface.tr.md) | Bir `ComputeProvider` arayüzü ve kaydedilmiş bir koşuyu yeniden oynatan mock sağlayıcı | Kabul edildi |
| [0006](0006-metrics-computed-in-backend.tr.md) | Değerlendirme metrikleri backend'de hesaplanır | Kabul edildi |
| [0007](0007-host-hardware-agent.tr.md) | Gerçek donanımı bir host ajanı ölçer | Kabul edildi |
| [0008](0008-local-process-provider.tr.md) | Apple Silicon için `local-process` sağlayıcısı (eğitim host üzerinde) | Kabul edildi |
| [0009](0009-separate-quantization-catalogues.tr.md) | Eğitim ve dışa aktarım için ayrı quantization katalogları | Kabul edildi |
| [0010](0010-encrypted-user-secrets.tr.md) | Kullanıcı token'ları arayüzden girilir ve şifreli saklanır | Kabul edildi |
| [0011](0011-hugging-face-hub-publishing.tr.md) | Hugging Face Hub'a yayın bir dışa aktarım hedefidir | Kabul edildi |
| [0012](0012-rag-scope.tr.md) | RAG: retrieval ölçülür; sohbet servisi yok | Kısmen yerini 0016'ya bıraktı |
| [0013](0013-oidc-sso.tr.md) | Keycloak barındırmadan, bir OIDC istemcisiyle tek oturum açma | Kabul edildi |
| [0014](0014-single-machine-and-install-profiles.tr.md) | Kurulum başına tek makine, kurulum profilleri, geliştirme amaçlı çıkarım oturumları; DGX Spark'ta işler sonradan bir bellek bütçesiyle yan yana koşar (6 yuva) | Kabul edildi |
| [0015](0015-two-step-verification.tr.md) | Yerel hesaplar için iki adımlı doğrulama (TOTP ve kurtarma kodları), role göre zorunlu | Kabul edildi |
| [0016](0016-chat-with-documents.tr.md) | Geliştirme amaçlı belgelerle sohbet: gömme ve yeniden sıralama oturumları, canlı arama, ölçümdekiyle aynı istem | Kabul edildi |
| [0017](0017-rbac.tr.md) | Yetki tabanlı erişim: 40 yetkilik katalog, yerleşik ve özel roller, proje rolleri, varsayılan olarak kapalı rotalar | Kabul edildi |
| [0018](0018-gpu-selection-within-a-machine.tr.md) | Bir makinede birden fazla GPU: kart seçimi ve kart başına bütçe; makineler arası birleştirme yok | Kabul edildi |
| [0019](0019-optional-mlflow.tr.md) | MLflow isteğe bağlı bir aynadır, varsayılan olarak kapalıdır; tek ayar `MLFLOW_TRACKING_URI` | Kabul edildi |
