import type { TranslationSchema } from './en'

/**
 * Turkce arayuz metinleri. Hardcoded string yasak (Bolum 14.1).
 *
 * Tip olarak `TranslationSchema` (en.ts'ten turetilir) kullanilir: bir anahtar
 * eksikse veya fazlaysa derleme BASARISIZ olur. Iki dilin ayrismasi mumkun degil.
 */
export const tr: TranslationSchema = {
  app: {
    name: 'Akort',
    tagline: 'Model Eğitim Laboratuvarı',
    loading: 'Yükleniyor...',
    error: 'Bir hata oluştu',
    retry: 'Tekrar dene',
    refresh: 'Yenile',
    save: 'Kaydet',
    typeToConfirm: 'Onaylamak için yazın:',
    cancel: 'Vazgeç',
    close: 'Kapat',
    create: 'Oluştur',
    edit: 'Düzenle',
    delete: 'Sil',
    archive: 'Arşivle',
    search: 'Ara',
    filter: 'Filtrele',
    clear: 'Temizle',
    copy: 'Kopyala',
    copied: 'Kopyalandı',
    copyFailed: 'Panoya kopyalanamadı; metni seçip kopyalayın.',
    download: 'İndir',
    back: 'Geri',
    next: 'İleri',
    previous: 'Önceki',
    firstPage: 'İlk sayfa',
    lastPage: 'Son sayfa',
    confirm: 'Onayla',
    yes: 'Evet',
    no: 'Hayır',
    none: 'Yok',
    all: 'Tümü',
    details: 'Detay',
    optional: 'isteğe bağlı',
    required: 'zorunlu',
    unknown: 'Bilinmiyor',
    total: 'Toplam',
    of: '/',
    page: 'Sayfa',
    showMore: 'Daha fazla göster',
    showLess: 'Daha az göster',
    empty: 'Kayıt yok',
    notFound: 'Bulunamadı',
    forbidden: 'Yetkiniz yok',
    unauthorizedTitle: 'Bu sayfayı görüntüleme yetkiniz yok',
    unauthorizedBody: 'Erişim için proje yöneticisiyle iletişime geçin.',
    permissionRequired:
      'Bu sayfa için “{{permission}}” yetkisi gerekiyor. Proje sahibinden ya da yöneticiden isteyin.',
    theme: { dark: 'Koyu tema', light: 'Açık tema' },
    live: 'canlı',
    demoBadge: 'DEMO',
    demoTooltip: 'Mock sağlayıcıyla üretildi; registry’ye promote edilemez.',
    filterOptions: 'Seçenekleri filtrele',
    increase: 'Artır',
    decrease: 'Azalt',
    computeProviderPublic:
      'Kurulumda seçilir (COMPUTE_PROVIDER); giriş sonrası Altyapı sayfasında görünür.',
  },

  nav: {
    dashboard: 'Panel',
    projects: 'Projeler',
    datasets: 'Veri Setleri',
    labeling: 'Etiketleme',
    models: 'Modeller',
    runs: 'Eğitimler',
    sweeps: 'Taramalar',
    evaluations: 'Değerlendirmeler',
    registry: 'Registry',
    approvals: 'Onaylar',
    exports: 'Dışa Aktarımlar',
    rag: 'Retrieval',
    inference: 'Çıkarım',
    hardware: 'Donanım',
    infrastructure: 'Altyapı',
    audit: 'Denetim Kayıtları',
    settings: 'Ayarlar',
    docs: 'Kılavuz',
    sections: { work: 'Çalışma', model: 'Model', system: 'Sistem' },
    pages: {
      newDataset: 'Yeni veri seti',
      dataset: 'Veri seti',
      labelingWorkspace: 'Etiketleme çalışma alanı',
      newRun: 'Yeni eğitim',
      newSweep: 'Yeni tarama',
      run: 'Eğitim',
      compare: 'Eğitimleri karşılaştır',
      evaluation: 'Değerlendirme',
      modelVersion: 'Model versiyonu',
      inferenceSession: 'Çıkarım oturumu',
    },
  },

  docs: {
    title: 'Kılavuz',
    subtitle: 'Platformu ve arkasındaki ML/LLM kavramlarını adım adım anlatan kullanım kılavuzu.',
    chapters: 'Bölümler',
    chapter: 'Bölüm',
    onThisPage: 'Bu sayfada',
    searchPlaceholder: 'Kılavuzda ara…',
    searchLabel: 'Kılavuzda ara',
    searching: 'Aranıyor…',
    noResults: 'Sonuç yok. Farklı bir kelime deneyin.',
    results_one: '{{count}} sonuç',
    results_other: '{{count}} sonuç',
    previous: 'Önceki',
    next: 'Sonraki',
    missing: 'Bu bölüm bulunamadı.',
    readMore: 'Kılavuzda ayrıntılı anlatım',
  },
  notFound: {
    title: 'Sayfa bulunamadı',
    description: 'Bu adreste bir sayfa yok. Bağlantı eskimiş ya da yanlış yazılmış olabilir.',
    toDashboard: 'Panele dön',
    back: 'Geri dön',
    home: 'Ana sayfa',
    paletteHint: 'Bir şey mi arıyorsunuz? Tüm sayfaları ve kayıtları komut paletinden arayın.',
    openPalette: 'Komut paletini aç',
  },

  sweeps: {
    parallel: 'Hiperparametre etkisi',
    parallelHint:
      'Her çizgi bir deneme. Renk metriğin büyüklüğünü taşır; kesikli çizgi metrik üretmeyen denemedir.',
    worse: 'daha kötü',
    better: 'daha iyi',
    indistinguishable:
      '{{count}} deneme daha kazanandan bu farktan yakın; pratikte ayırt edilemiyorlar.',
    failedTrials: '{{count}} deneme düştü',
    budgetAndReproduction: 'Bütçe ve tekrarlanabilirlik',
    totalTime: 'Toplam süre',
    meanTime: 'Deneme başına ortalama',
    maxTime: 'En uzun deneme',
    queuedOfRequested: 'Kuyruğa alınan / istenen',
    rejectedCombinations:
      '{{count}} kombinasyon ön-uçuşta reddedildi; aramanın bu kısmı hiç gerçekleşmedi.',
    title: 'Hiperparametre Taramaları',
    subtitle: 'Aynı şablonu farklı konfigürasyonlarla koşturup sonuçları yan yana koyar.',
    designTitle: 'Her deneme SIRADAN bir eğitim işidir',
    designHint:
      'Ayrı bir koşturucu yoktur: her deneme ön-uçuş, bellek defteri, disk eşiği, kuyruk ve saklama politikasından aynen geçer. Makinenin bellek sınırı böylece kendiliğinden korunur (denemeler yuva ve bellek yettikçe yan yana, yetmezse sırayla koşar) ve bir deneme, tek başına başlatılmış bir eğitimden farklı davranmaz.',
    list: 'Taramalar',
    name: 'Ad',
    create: 'Tarama başlat',
    created: 'Tarama başlatıldı',
    empty: 'Henüz tarama yok',
    emptyHint: 'Bir şablon ve arama uzayı seçerek ilk taramayı başlatın.',
    strategy: 'Strateji',
    strategies: { grid: 'Izgara (tüm kombinasyonlar)', random: 'Rastgele (seed ile)' },
    trials: 'Deneme',
    rank: 'Sıra',
    metric: 'Metrik',
    metricHint:
      'Şablonun gerçekten raporladığı metrikler listelenir; yönü (büyük mü iyi, küçük mü) platform belirler.',
    noMetric: 'sonuç yok',
    downscaledRetry: 'küçültülmüş yeniden deneme',
    configuration: 'Konfigürasyon',
    leaderboard: 'Liderlik tablosu',
    leaderboardHint:
      'Metriği olmayan denemeler listeden ATILMAZ, sona konur ve sıra almazlar: "kötü sonuç" ile "sonuç yok" aynı şey değildir. Bir satıra tıklayarak o denemenin eğitim detayına gidebilirsiniz.',
    noTrials: 'Bu taramada deneme yok',
    noTrialsHint: 'Bütün kombinasyonlar ön-uçuşta reddedilmiş olabilir; aşağıdaki listeye bakın.',
    best: 'En iyi değer',
    margin: 'Kazananın farkı',
    marginHint: 'Birinci ile ikinci arasındaki fark.',
    range: 'Yayılım',
    rangeHint: 'En iyi ile en kötü deneme arasındaki fark.',
    scored: 'Puanlanan deneme',
    scoredHint: 'Metrik üretebilen deneme sayısı / toplam.',
    narrowMargin: 'Kazananın farkı dar',
    narrowMarginHint:
      'Birinci ile ikinci arasındaki fark ({{margin}}), denemelere yayılan farkın ({{range}}) %10\u2019undan küçük. Bu sıralama bir sonraki seed\u2019de değişebilir; kalıcı bir karar vermeden önce tekrarlayın.',
    definition: 'Tanım',
    seed: 'Seed',
    seedHint: 'Rastgele stratejide hangi kombinasyonların seçildiğini belirler.',
    maxTrials: 'En fazla deneme',
    maxTrialsHint: 'Izgara bu sayıyı aşarsa tarama KIRPILMAZ, reddedilir.',
    searchSpace: 'Arama uzayı',
    searchSpaceHint:
      'Alan adından değerlere JSON eşleme. Liste ({"lr": [1e-5, 5e-5]}) ya da aralık ({"lora_r": {"min": 8, "max": 32, "count": 3}}) verilebilir.',
    invalidJson: 'Arama uzayı geçerli JSON değil.',
    rejected: 'Reddedilen kombinasyonlar',
    rejectedHint:
      'Ön-uçuşun kabul etmediği konfigürasyonlar sessizce atılmaz; nedeniyle birlikte burada durur.',
    noRejected: 'Reddedilen kombinasyon yok',
    noRejectedHint: 'Arama uzayındaki tüm kombinasyonlar kuyruğa alındı.',
    status: 'Durum',
    statuses: { running: 'Sürüyor', completed: 'Tamamlandı', failed: 'Sonuç yok' },
    cancel: 'Taramayı durdur',
    cancelTitle: 'Tarama durdurulsun mu?',
    cancelDescription:
      'Bekleyen ve koşan {{count}} deneme iptal edilecek. Tamamlanmış denemeler ve sonuçları korunur.',
    cancelConsequence:
      'Kuyruktaki denemeler hemen iptal edilir; koşan deneme mevcut adımı bitirip checkpoint yazar ve durur.',
    cancelled: 'Tarama durduruldu',
    delete: 'Taramayı sil',
    deleteTitle: 'Tarama silinsin mi?',
    deleteDescription:
      'Hiç koşmamış denemeler (kuyruktayken iptal edilen, ön-uçuşta düşen) taramayla birlikte silinir. Koşmuş denemeler checkpoint, metrik ve model versiyonlarıyla birlikte Eğitimler sayfasında sıradan eğitim olarak kalır. Bu işlem geri alınamaz.',
    deleted: 'Tarama silindi',
    deletedDetailNoneKept: '{{deleted}} koşmamış deneme silindi.',
    deletedDetail:
      '{{deleted}} koşmamış deneme silindi; {{kept}} deneme Eğitimler sayfasında kaldı.',
    rankBy: 'Sıralama metriği',
    rankByHint: 'Metriği değiştirmek denemeleri yeniden koşturmaz; yalnızca sıralamayı değiştirir.',
    metricChanged: 'Sıralama metriği güncellendi',
    metricMissing: 'Tamamlanan denemelerin hiçbiri “{{metric}}” metriğini üretmedi',
    metricMissingHint:
      'Bu yüzden hiçbir deneme sıralanmadı. Denemelerin ürettiği metriklerden birini seçerek yeniden sıralayın: {{options}}',
    form: {
      title: 'Yeni hiperparametre taraması',
      subtitle:
        'Aynı şablonu farklı hiperparametrelerle sırayla koşturur; her deneme sıradan bir eğitim işidir.',
      taskDescription:
        'Taranacak şablonu seçin. Evaluation-only bir eğitim şablonu olmadığı için listede yoktur.',
      namePlaceholder: 'lr-taramasi',
      modelNameHint:
        'Denemelerin model versiyonları bu adla kaydedilir; boş bırakılırsa tarama adı kullanılır.',
      spaceTitle: 'Arama uzayı',
      spaceDescription:
        'Her satır bir alan ve denenecek değerleri. Izgara bütün kombinasyonları, rastgele strateji seed ile seçilen bir alt kümesini dener.',
      boundFieldsNote:
        'Tokenizasyon önizlemesini belirleyen alanlar (sohbet şablonu, sistem istemi, packing…) taranamaz; bunları sabit ayarlarda belirleyin.',
      fieldLabel: '{{n}}. taranan alan',
      choose: 'Alan seçin',
      mode: 'Değer biçimi',
      list: 'Liste',
      range: 'Aralık',
      values: 'Değerler',
      min: 'En az',
      max: 'En çok',
      count: 'Adet',
      log: 'Logaritmik',
      logHint:
        'Büyüklük mertebesi taranan alanlar için (öğrenme oranı): 1e-5 ile 1e-3 arası 3 değer 1e-5, 1e-4, 1e-3 olur.',
      addRow: 'Alan ekle',
      removeRow: '{{field}} satırını kaldır',
      asJson: 'Sunucuya gidecek arama uzayı (JSON)',
      rowErrors: {
        field: 'Bir alan seçin.',
        duplicate_field: 'Bu alan başka bir satırda zaten taranıyor.',
        empty: 'En az bir değer girin.',
        number: 'Değerler sayı olmalı (ör. 2e-5, 0.0001); virgül ya da boşlukla ayırın.',
        integer: 'Bu alan tam sayı ister.',
        duplicate_value: 'Aynı değer iki kez verilmiş; aynı deneme iki kez koşardı.',
        range_order: '“En az”, “En çok”tan küçük olmalı.',
        range_count: 'Adet 2 ile 10 arasında bir tam sayı olmalı.',
        range_log: 'Logaritmik aralıkta “En az” sıfırdan büyük olmalı.',
      },
      fixedTitle: 'Sabit ayarlar',
      fixedDescription:
        'Bütün denemelerde aynı kalan ayarlar (ör. epoch, max_steps). Taranan alanlar burada gizlenir.',
      previewDescription:
        'Bu şablon, kuyruğa almadan önce tokenizasyon ve label-mask önizlemesinin onaylanmasını ister. Tek onay bütün denemeleri kapsar.',
      searchTitle: 'Strateji ve sıralama',
      gridHint:
        'Izgara bütün kombinasyonları dener; deneme sayısını arama uzayı belirler (en fazla {{limit}}).',
      lowerIsBetter: 'Bu metrikte düşük değer daha iyidir.',
      higherIsBetter: 'Bu metrikte yüksek değer daha iyidir.',
      planTitle: 'Deneme planı',
      planDescription:
        'Her kombinasyon, eğitim başlatılırken uygulanan ön-uçuştan geçirildi; henüz hiçbir kayıt oluşturulmadı.',
      planIdle: 'Bir şablon ve en az bir geçerli arama alanı seçin.',
      planPending: 'Plan hesaplanıyor…',
      planSummary: '{{viable}} / {{requested}} deneme kuyruğa alınabilir',
      planCommon: 'Bütün denemeleri durduran sorun',
      rejectedTrials: 'Kendi nedeniyle reddedilen birleşimler',
      planEstimate:
        'Ölçülmüş geçmişe göre tahmini süre: {{duration}} ({{viable}} denemenin {{count}} tanesi için ölçüm var).',
      planNoEstimate: 'Süre tahmini yok: bu kurulum bu donanımda henüz ölçülmedi.',
      vram: 'VRAM',
      verdict: 'Ön-uçuş',
      trialOk: 'Kuyruğa alınır',
      trialRejected: 'Reddedilir',
      submitHint: '{{count}} deneme sırayla kuyruğa alınacak.',
      blockers: {
        name: 'Taramaya bir ad verin.',
        template: 'Bir şablon seçin.',
        space: 'Arama uzayında en az bir geçerli alan olmalı.',
        preview: 'Tokenizasyon önizlemesini oluşturup onaylayın.',
        noViable: 'Hiçbir deneme kuyruğa alınamıyor; plandaki nedenlere bakın.',
        plan: 'Deneme planı bekleniyor.',
        planError: 'Deneme planı kurulamadı; nedeni plan panelinde yazıyor.',
      },
    },
  },

  landing: {
    heroTitle: 'Kendi modellerinizi tek bir laboratuvardan yönetin',
    heroSubtitle:
      'Veri setinden eğitime, değerlendirmeden dışa aktarıma kadar tüm döngü; çalıştığı makinenin bellek gerçekliğine göre tasarlandı.',
    cta: 'Giriş yap',
    capabilitiesTitle: 'Yetenekler',
    capabilities: {
      dataTitle: 'Veri yönetimi',
      dataBody:
        'Yükleme anında format doğrulaması, deterministik split, sızıntı taraması ve veri seti kartı.',
      trainTitle: 'Eğitim',
      trainBody:
        'Versiyonlanmış şablonlar, belleğe göre seçilen varsayılanlar (gerekirse 4-bit), canlı log ve metrik akışı, checkpoint’ten devam.',
      vramTitle: 'VRAM ön-uçuş kontrolü',
      vramBody:
        'Eğitim başlamadan tahmini bellek kullanımı; kapasiteyi aşan konfigürasyon kuyruğa alınmaz.',
      evalTitle: 'Değerlendirme',
      evalBody:
        'Baseline zorunluluğu, alan-özel metrikler, hata analizi ve gold set promote kapısı.',
      exportTitle: 'Dışa aktarım',
      exportBody: 'Adapter, birleştirilmiş safetensors, GGUF ve vLLM doğrulamalı çıktı.',
      auditTitle: 'Denetim',
      auditBody: 'Değiştirilemez denetim kaydı, sır redaksiyonu ve rol tabanlı yetkilendirme.',
    },
    architectureTitle: 'Mimari',
    architectureBody:
      'Frontend yalnızca API ile konuşur. Eğitim ayrı worker container’ında, allowlist’teki şablonlarla çalışır. Büyük dosyalar nesne depolamada tutulur.',
    securityTitle: 'Güvenlik ilkeleri',
    security: {
      noShell: 'API hiçbir koşulda keyfi shell veya Docker komutu çalıştırmaz.',
      secrets: 'Sırlar yalnızca sunucu tarafında; hiçbir yanıtta veya log satırında yer almaz.',
      audit: 'Yıkıcı işlemler ad doğrulaması ve rol kontrolü gerektirir.',
      network: 'Eğitim konteynerinin ağ erişimi kısıtlıdır.',
    },
    liveStatus: 'Canlı altyapı durumu',
    statusUnreachable: 'Erişilemiyor',
    gpuLabel: 'GPU',
    gpuValue: 'Makinedeki kartlar · çalışılan makineye göre ölçülür',
    providerLabel: 'Sağlayıcı',
    queueLabel: 'Kuyruk',
  },

  auth: {
    loginTitle: 'Oturum aç',
    loginSubtitle: 'Laboratuvara erişmek için giriş yapın.',
    email: 'E-posta',
    password: 'Parola',
    submit: 'Giriş yap',
    logout: 'Çıkış yap',
    invalidCredentials: 'E-posta veya parola hatalı.',
    sessionExpired: 'Oturum süresi doldu, tekrar giriş yapın.',
    changePassword: 'Parola değiştir',
    currentPassword: 'Mevcut parola',
    newPassword: 'Yeni parola',
    passwordChanged: 'Parola güncellendi.',
    otherSessionsClosed: 'Diğer cihazlardaki oturumlar kapatıldı.',
    passwordMin: 'Parola en az 8 karakter olmalıdır.',
    mfa: {
      verifyTitle: 'İki adımlı doğrulama',
      verifySubtitle: 'Kimlik doğrulayıcı uygulamanızdaki 6 haneli kodu girin.',
      verifyRecoverySubtitle: 'Kayıtlı kurtarma kodlarınızdan birini girin.',
      setupTitle: 'İki adımlı doğrulamayı kurun',
      setupSubtitle:
        'Rolünüz için iki adımlı doğrulama zorunlu. Kurulumu tamamlayınca oturumunuz açılır.',
      codesTitle: 'Kurtarma kodları',
      code: 'Doğrulama kodu',
      recoveryCode: 'Kurtarma kodu',
      recoveryHint: 'Her kurtarma kodu yalnızca bir kez kullanılabilir.',
      useRecovery: 'Kurtarma kodu kullan',
      useApp: 'Uygulamadaki kodu kullan',
      verify: 'Doğrula',
      confirm: 'Doğrula ve aç',
      next: 'Devam',
      back: 'Girişe dön',
      expired: 'Doğrulama süresi doldu; yeniden giriş yapın.',
      scan: 'Kimlik doğrulayıcı uygulamayla (Google Authenticator, Microsoft Authenticator, 1Password…) QR kodunu okutun, sonra uygulamanın gösterdiği kodu girin.',
      qrAlt: 'İki adımlı doğrulama QR kodu',
      manual: 'QR okutamıyorsanız bu anahtarı uygulamaya elle girin:',
      account: 'Hesap: {{issuer}} · {{account}}',
      copySecret: 'Anahtarı kopyala',
      copied: 'Panoya kopyalandı',
      codesSubtitle:
        'Telefonunuza erişemezseniz bu kodlarla giriş yaparsınız. Her biri bir kez kullanılır ve bir daha gösterilmez; güvenli bir yere kaydedin.',
      copyCodes: 'Kopyala',
      downloadCodes: 'İndir (.txt)',
      saved: 'Kodları güvenli bir yere kaydettim',
      continue: 'Devam',
      codesFileHeader: 'Akort kurtarma kodları ({{account}}). Her kod bir kez kullanılır.',
    },
  },

  enterprise: {
    sso: {
      or: 'ya da',
      button: '{{provider}} ile giriş yap',
      defaultProvider: 'Kurumsal SSO',
      failed: 'Kurumsal giriş tamamlanamadı. Tekrar deneyin.',
      errors: {
        local_models_disabled:
          'Yerel model dizini tanımlı değil: .env’de LOCAL_MODELS_DIR’i mutlak bir yola ayarlayın ve servisleri yeniden başlatın.',
        local_model_path_invalid: 'Yol mutlak olmalı.',
        local_model_not_found: 'Yol bulunamadı.',
        local_model_path_outside:
          'Yol tanımlı yerel model dizinlerinin dışında ya da kökün dışına çıkan bir sembolik bağ içeriyor.',
        local_model_unrecognized:
          'Bu yol bir model değil: Hugging Face klasörü (config.json + .safetensors) ya da .gguf dosyası olmalı.',
        local_upload_bad_name: 'Geçersiz dosya adı.',
        local_upload_bad_type:
          'Bu dosya yüklenemez: yalnızca model dosyaları kabul edilir; pickle ağırlıklar ve .py dosyaları güvenlik nedeniyle reddedilir.',
        local_upload_bad_layout:
          'Tek bir .gguf dosyası ya da config.json ve en az bir .safetensors içeren bir Hugging Face klasörü seçin.',
        local_upload_too_large: 'Yükleme çok büyük.',
        local_upload_disk_full: 'Sunucunun diskinde bu yükleme için yer yok.',
        local_upload_not_found: 'Yükleme bulunamadı (iptal edilmiş ya da süresi dolmuş olabilir).',
        local_upload_chunk_too_large: 'Parça çok büyük.',
        local_upload_offset_mismatch:
          'Parça beklenen konumdan başlamıyor; yükleme kaldığı yerden sürecek.',
        local_upload_size_mismatch: 'Parça dosyanın bildirilen boyutunu aşıyor.',
        local_upload_incomplete: 'Yükleme tamamlanmadı; eksik dosyalar var.',
        local_upload_exists: 'Hedef dizin zaten var.',
        base_model_not_local:
          'Hugging Face katalog kayıtları buradan silinmez; yalnızca yerel modeller.',
        base_model_in_use:
          'Bu model kullanımda (açık oturum, eğitim, versiyon ya da RAG indeksi); önce oturumları durdurun.',
        local_model_files_not_owned:
          'Yalnızca tarayıcıdan yüklenen modelin dosyaları silinir; sunucudaki dizine ve Ollama deposuna dokunulmaz.',
        gguf_not_embeddable:
          'GGUF modeli gömme üretemez; indeks için Hugging Face klasörü olan bir gömme modeli seçin.',
        inference_engine_needs_llamacpp:
          'GGUF modeli yalnızca llama.cpp ile sunulur; motoru Otomatik bırakın.',
        inference_engine_needs_gguf:
          'llama.cpp yalnızca katalogdaki GGUF modellerini sunar; motoru Otomatik bırakın.',
        oidc_disabled: 'Kurumsal giriş bu kurulumda kapalı.',
        oidc_discovery_failed: 'Kimlik sağlayıcısına ulaşılamadı.',
        oidc_issuer_mismatch: 'Kimlik sağlayıcısı yapılandırması uyuşmuyor.',
        oidc_state_invalid: 'Giriş isteği geçersiz ya da süresi dolmuş. Yeniden başlatın.',
        oidc_nonce_mismatch: 'Giriş yanıtı bu isteğe ait değil. Yeniden başlatın.',
        oidc_token_invalid: 'Kimlik sağlayıcısının yanıtı doğrulanamadı.',
        oidc_token_missing: 'Kimlik sağlayıcısı kimlik bilgisi döndürmedi.',
        oidc_exchange_failed: 'Kimlik sağlayıcısıyla kod değişimi başarısız oldu.',
        oidc_email_missing: 'Kimlik sağlayıcısı e-posta bildirmedi.',
        oidc_email_unverified: 'E-posta adresiniz kimlik sağlayıcısında doğrulanmamış.',
        oidc_domain_not_allowed: 'Bu alan adına kurumsal giriş izni verilmemiş.',
        oidc_local_account_exists:
          'Bu e-postayla yerel bir hesap var. Güvenlik için otomatik bağlanmaz; yöneticinize başvurun.',
        oidc_handoff_invalid: 'Giriş kodunun süresi doldu. Yeniden giriş yapın.',
        oidc_missing_code: 'Kimlik sağlayıcısı girişi tamamlamadı.',
        access_denied: 'Kimlik sağlayıcısı erişimi reddetti.',
      },
    },
    tokens: {
      title: 'API tokenları',
      subtitle: 'CI hatları ve betikler için kapsamlı, süresi olan tokenlar.',
      create: 'Token oluştur',
      createHint: 'Token yalnızca bir kez gösterilir; sunucu yalnızca özetini saklar.',
      name: 'Ad',
      nameHint: 'Nerede kullanıldığını anlatan bir ad: "gitlab-ci eğitim".',
      scopes: 'Kapsamlar',
      lifetime: 'Ömür (gün)',
      lifetimeHint: 'Süresiz token yoktur; en fazla 365 gün.',
      neverAdmin:
        'Token hiçbir zaman yönetici yetkisi taşımaz; kullanıcı, sır, denetim ve onay işlemleri token ile yapılamaz.',
      viewerLimited:
        'Salt okunur hesap (Gözlemci, Güvenlik denetçisi) yalnızca okuma kapsamlı token oluşturabilir.',
      createdTitle: 'Token oluşturuldu',
      shownOnce: 'Bu token bir daha GÖSTERİLMEZ. Şimdi kopyalayıp güvenli bir yere kaydedin.',
      savedIt: 'Kaydettim',
      usage: 'İstek başlığında kullanın:',
      emptyTitle: 'Henüz token yok',
      emptyBody: 'Bir CI hattının eğitim başlatması ya da sonuç okuması için token oluşturun.',
      active: 'Etkin',
      revokedState: 'İptal edildi',
      expired: 'Süresi doldu',
      expires: 'Bitiş',
      lastUsed: 'Son kullanım',
      never: 'Hiç',
      revoke: 'Tokenı iptal et',
      revokeWarning: 'Bu tokenı kullanan her betik anında erişimini kaybeder. Geri alınamaz.',
      revoked: 'Token iptal edildi.',
    },
    approvals: {
      pageTitle: 'Onaylar',
      pageSubtitle: 'İki kişi kuralı: terfi ve yayın, isteyenden başka birinin onayını bekler.',
      pending: 'Bekleyen',
      history: 'Geçmiş',
      request: 'Onay iste',
      requested: 'Onay isteği oluşturuldu',
      requestedHint: 'Projede onay yetkisi olan başka biri onayladığında işlem yürütülür.',
      ruleTitle: 'Bu proje iki kişi onayı gerektirir',
      ruleHint:
        'Terfi doğrudan yapılmaz: bir onay isteği oluşur ve sizden başka biri onayladığında, kapı O ANDA yeniden değerlendirilerek yürütülür.',
      ruleHintPublish:
        'Yayın doğrudan başlamaz: bir onay isteği oluşur ve sizden başka biri onayladığında kuyruğa alınır.',
      ruleActive: 'Bu projede iki kişi kuralı açık. İşlem için onay isteği oluşturun.',
      ruleOff: 'Bu projede iki kişi kuralı kapalı; terfi ve yayın doğrudan yapılır.',
      requestedBy: '{{who}} istedi · {{when}}',
      waitingForOther: 'Başka birinin onayı bekleniyor',
      publishNeedsPermission:
        'Hub yayınını yalnızca yayın yetkisi olan biri (Bakımcı, Sahip, Yönetici) onaylayabilir; siz reddedebilirsiniz.',
      overrideReason: 'Kapı gerekçesi',
      approve: 'Onayla',
      reject: 'Reddet',
      cancel: 'İsteği iptal et',
      approveTitle: 'Onayla ve yürüt',
      approveHint:
        'Onayladığınızda işlem hemen yürütülür. Kapı bu anda yeniden değerlendirilir; dosya eksilmişse işlem başarısız kapanır.',
      approveAndRun: 'Onayla ve yürüt',
      rejectTitle: 'İsteği reddet',
      rejectHint: 'İstek sahibi neyi düzelteceğini bilmeli; gerekçe zorunludur.',
      note: 'Not',
      noteRequired: 'Ret için gerekçe yazın.',
      approved: 'Onaylandı ve yürütüldü.',
      rejected: 'İstek reddedildi.',
      cancelled: 'İstek iptal edildi.',
      failedTitle: 'Son onay isteği yürütülemedi',
      noneTitle: 'Bekleyen onay yok',
      noneBody: 'Bir terfi ya da yayın istendiğinde burada görünür.',
      selectProject: 'Önce bir proje seçin',
      selectProjectHint: 'Onaylar proje başınadır; üst bardan bir proje seçin.',
      openVersion: 'Versiyonu aç',
      action: 'İşlem',
      requester: 'İsteyen',
      decider: 'Karar veren',
      actions: {
        model_version: { promote: 'Terfi', publish: 'Hub yayını' },
      },
      pendingTitle: {
        model_version: {
          promote: 'Terfi onay bekliyor',
          publish: 'Hugging Face Hub yayını onay bekliyor',
        },
      },
      status: {
        pending: 'Bekliyor',
        executed: 'Yürütüldü',
        rejected: 'Reddedildi',
        cancelled: 'İptal edildi',
        failed: 'Başarısız',
      },
    },
    governance: {
      open: 'Yönetişim',
      title: '{{name}} · yönetişim',
      tab: 'Kural ve kota',
      adminOnly: 'Bu ayarları yalnızca yönetici değiştirir; kuralın bağladığı kişi onu kapatamaz.',
      twoPerson: 'İki kişi kuralı',
      twoPersonHint: 'Terfi ve Hub yayını, isteyenden başka birinin onayını bekler.',
      twoPersonBadge: 'İki kişi kuralı',
      gpuQuota: 'Aylık GPU-saat kotası',
      gpuQuotaHint: 'Aşılınca yeni eğitim kuyruğa alınmaz; çalışan iş kesilmez.',
      storageQuota: 'Depolama kotası (GiB)',
      storageQuotaHint:
        'Checkpoint, artifact, dışa aktarım ve veri seti dosyaları. Aşılınca yeni eğitim kuyruğa alınmaz.',
      unlimited: 'Sınırsız',
      usage: 'Bu ayki kullanım',
      usageHint:
        'GPU-saat takvim ayı başından sayılır; depolama silinmemiş checkpoint, artifact, dışa aktarım ve veri seti dosyalarıdır.',
      gpuUsed: 'GPU-saat',
      storageUsed: 'Depolama',
      hours: 'saat',
      exceeded: 'Aşıldı',
      saved: 'Yönetişim ayarları kaydedildi.',
      invalidLimit: '0 ya da daha büyük bir sayı girin; sınırsız için boş bırakın.',
    },
    members: {
      projectRole: 'Proje rolü',
      accountRole: 'Hesap rolü',
      projectRoleFor: '{{email}} için proje rolü',
      roleChanged: 'Proje rolü güncellendi: {{role}}.',
      tab: 'Üyeler',
      hint: 'Proje rolü üyenin bu projede ne yapabileceğini belirler. Salt okunur hesaplar (Gözlemci, Güvenlik denetçisi) rolden bağımsız yazamaz. Yönetici tüm projelere erişir.',
      emailPlaceholder: 'kisi@example.com',
      add: 'Ekle',
      added: 'Üye eklendi.',
      empty: 'Henüz üye yok.',
      remove: 'Üyeyi çıkar',
      removeWarning: 'Kişi bu projeye erişimini kaybeder. Oluşturduğu kayıtlar silinmez.',
      removed: 'Üye çıkarıldı.',
    },
    webhooks: {
      title: 'Webhooklar',
      subtitle:
        'Olay bildirimleri: koşu bitti, kapı takıldı, disk doldu, onay bekliyor, izleme alarmı.',
      create: 'Webhook ekle',
      created: 'Webhook eklendi.',
      name: 'Ad',
      url: 'URL',
      urlHint:
        'Tam URL şifreli saklanır ve bir daha gösterilmez. Loopback adresleri her zaman, iç ağ adresleri de kurulum izin vermedikçe (WEBHOOK_ALLOW_PRIVATE_TARGETS) güvenlik için engellidir.',
      project: 'Kapsam',
      projectHint: 'Boş bırakılırsa tüm projelerin olayları (ve disk uyarıları) gelir.',
      allProjects: 'Tüm projeler',
      secret: 'İmza sırrı',
      secretHint:
        'En az {{count}} karakter. Alıcı tarafta da aynı sır tanımlı olmalı; bir daha gösterilmez.',
      generate: 'Üret',
      secretGenerated: 'Sır üretildi ve panoya kopyalandı.',
      secretGeneratedShown:
        'Sır üretildi ama panoya kopyalanamadı; alanda gösteriliyor, seçip kopyalayın.',
      events: 'Olaylar',
      eventNames: {
        run_completed: 'Eğitim koşusu başarıyla bitti.',
        run_failed: 'Eğitim koşusu başarısız oldu ya da worker bağlantısı koptu.',
        run_time_limit_risk: 'Eğitimin tahmini bitişi iş süresi sınırını aşıyor.',
        run_auto_resumed: 'Süre sınırı dolan eğitim son checkpoint’inden kendiliğinden devam etti.',
        gate_blocked: 'Terfi ya da yayın kapısı bir versiyonu durdurdu.',
        disk_threshold: 'Disk eşiği aşıldı; yeni işler kuyruğa alınmıyor.',
        approval_requested: 'Bir işlem onay bekliyor.',
        approval_decided: 'Bir onay isteği onaylandı, reddedildi ya da başarısız oldu.',
        alert_firing:
          'İzleme alarmı tetiklendi (disk, GPU sıcaklığı, kuyruk birikmesi, API hataları).',
        alert_resolved: 'İzleme alarmı çözüldü.',
      },
      verifyTitle: 'Alıcı imzayı nasıl doğrular',
      verifyBody:
        'Her istek X-Akort-Signature ve X-Akort-Timestamp taşır. İmza zaman damgasını da kapsar; eski bir istek yeniden oynatılamaz.',
      lastDelivery: 'Son gönderim',
      active: 'Etkin',
      sendTest: 'Deneme bildirimi gönder',
      testQueued: 'Gönderim kuyruğa alındı.',
      history: 'Gönderim geçmişi',
      historyTitle: '{{name}} · gönderimler',
      historyHint: 'Başarısız gönderimler 5 kez, artan aralarla yeniden denenir.',
      noDeliveries: 'Henüz gönderim yok.',
      event: 'Olay',
      attempts: 'Deneme',
      error: 'Hata',
      when: 'Zaman',
      redeliver: 'Yeniden gönder',
      delete: 'Webhooku sil',
      deleteWarning: 'Bu adrese bir daha bildirim gönderilmez; gönderim geçmişi de silinir.',
      deleted: 'Webhook silindi.',
      emptyTitle: 'Henüz webhook yok',
      emptyBody: 'Eğitim bittiğinde ya da bir kapı takıldığında bir kanala haber verin.',
      status: {
        pending: 'Bekliyor',
        delivered: 'İletildi',
        retrying: 'Yeniden denenecek',
        failed: 'Başarısız',
        skipped: 'Atlandı',
      },
    },
    audit: {
      exportHint: 'İşlem ve tarih filtreleri uygulanır. Dışa aktarımın kendisi de kayda geçer.',
      exported: 'Denetim kaydı indirildi.',
    },
  },

  dashboard: {
    title: 'Panel',
    subtitle: 'Laboratuvarın anlık durumu',
    activeTrainings: 'Aktif eğitimler',
    noActiveTrainings: 'Şu anda çalışan eğitim yok.',
    queueStatus: 'Kuyruk durumu',
    recentRuns: 'Son çalıştırmalar',
    bestMetrics: 'En iyi metrikler',
    totalGpuHours: 'Toplam GPU saati',
    counts: {
      datasets: 'Veri seti',
      models: 'Model',
      runs: 'Çalıştırma',
      promoted: 'Promote versiyon',
      exports: 'Dışa aktarım',
    },
    diskUsage: 'Disk kullanımı',
    vramUsage: 'VRAM kullanımı',
    checkpointSpace: 'Checkpoint alanı',
    plannedBudget: 'Ön-uçuş kapasitesi',
    capacitySource: {
      node: 'ölçülen düğüm',
      nodeUnified: 'ölçülen düğüm, birleşik bellek',
      profile: 'donanım profili',
    },
    startTraining: 'Eğitim başlat',
    emptyTitle: 'Henüz hiçbir şey yok',
    emptyBody: 'Önce bir proje ve veri seti oluşturun, sonra ilk eğitiminizi başlatın.',
  },

  projects: {
    title: 'Projeler',
    subtitle: 'Çalışmalarınızı proje bazında ayırın',
    create: 'Proje oluştur',
    name: 'Proje adı',
    slug: 'Kısa ad (slug)',
    description: 'Açıklama',
    domain: 'Alan',
    domains: { cybersecurity: 'Siber güvenlik', health: 'Sağlık', general: 'Genel' },
    domainHint: 'Alan seçimi değerlendirme metriklerini ve uyarıları belirler.',
    emptyTitle: 'Henüz proje yok',
    emptyBody: 'İlk projenizi oluşturarak başlayın.',
    stats: {
      datasets: 'Veri seti',
      models: 'Model',
      runs: 'Çalıştırma',
      active: 'Aktif',
    },
    archiveWarning:
      'Projeyi arşivlemek için adını birebir yazın. Bu işlem denetim kaydına işlenir.',
    created: 'Proje oluşturuldu.',
    updated: 'Proje güncellendi.',
    archived: 'Proje arşivlendi.',
    archive: 'Projeyi arşivle',
    archiveConsequence:
      'Proje listelerden kalkar. Veri setleri, koşular, model versiyonları, dışa aktarımlar ve denetim kayıtları SİLİNMEZ; “Arşivlenenleri göster” ile görüp geri alabilirsiniz.',
    showArchived: 'Arşivlenenleri göster',
    archivedBadge: 'Arşivlendi',
    archivedOn: '{{date}} tarihinde arşivlendi',
    unarchive: 'Arşivden çıkar',
    makeActive: 'Etkin yap',
    activeProject: 'Etkin proje',
    unarchived: 'Proje arşivden çıkarıldı.',
    governanceForbidden: 'Bu bilgiyi görme yetkiniz yok.',
    governanceLoadFailed: 'Bilgi yüklenemedi.',
  },

  datasets: {
    import: {
      title: 'Uzak kaynaktan veri seti al',
      subtitle:
        'Kaynak önce incelenir (kolonlar ve örnek satırlar okunur, hiçbir şey kaydedilmez). Çekilen satırlar platformun kendi doğrulama hattından geçer.',
      ref: 'Kaynak kimliği',
      refHint: 'Biçim: sahip/veri-seti-adı',
      inspect: 'İncele',
      split: 'Config / split',
      file: 'Arşivdeki dosya',
      columns: 'Kolonlar',
      sample: 'Örnek satır',
      mapping: 'Alan eşlemesi',
      mappingMissing: 'Şu alanlar eşlenmeden import başlatılamaz: {{fields}}',
      limit: 'Satır sınırı',
      limitHint: 'Bir import işi diski doldurmamalı; üst sınır 200.000.',
      longField:
        '“{{column}}” kolonu örnek satırlarda ortalama {{chars}} karakter. İstemi uzatır; azami dizi uzunluğunu (varsayılan 1024 token) doldurursa cevap kesilir ve o örnek eğitilemez. Bu metin cevabı bulmak için gerekiyorsa uzun bağlamı istemde taşımak yerine RAG kullanın.',
      allRows: 'Tüm satırları al ({{rows}})',
      allRowsUnknown: 'Tüm satırları al (en fazla {{max}})',
      keepColumns: 'Ek kolonları koru',
      keepColumnsHint:
        'Seçilen kolonlar eğitimde kullanılmaz; satırda ek alan olarak kalır. Bölmede gruplama (group_by), RAG korpusunda bağlam öneki ya da sorgu kümesinin kaynak metni için kullanılabilir.',
      dropDuplicates: 'Tekrarlayan satırları çıkar',
      dropDuplicatesHint:
        'Eşlenen ve korunan alanları birebir aynı olan satırlardan yalnızca biri alınır. Örneğin 13.954 soruya eşlik eden 240 kanun metninden RAG korpusu kurarken.',
      allRowsHint:
        'Kaynaktaki bütün satırlar içe aktarılır. Kapatırsanız kaç satır alınacağını siz belirlersiniz.',
      totalRows: 'Kaynakta toplam {{rows}} satır var.',
      tooManyRows:
        'Kaynakta {{rows}} satır var; tek içe aktarmada en fazla {{max}} satır alınır. İlk {{max}} satır alınacak.',
      start: 'İçeri aktar',
      queued: 'Import kuyruğa alındı',
    },
    title: 'Veri Setleri',
    subtitle: 'Yükleme anında doğrulanır, split’ler bir kez hesaplanır',
    create: 'Veri seti oluştur',
    name: 'Veri seti adı',
    description: 'Açıklama',
    modality: 'Modalite',
    modalities: { text: 'Metin', audio: 'Ses', image: 'Görsel', tabular: 'Tablo' },
    taskType: 'Görev tipi',
    format: 'Format',
    formatHint: 'Format, hangi eğitim şablonlarının kullanılabileceğini belirler.',
    license: 'Lisans',
    tags: 'Etiketler',
    classification: 'Sınıflandırma',
    classifications: {
      public: 'Herkese açık',
      internal: 'Kurum içi',
      confidential: 'Gizli',
      restricted: 'Kısıtlı',
    },
    classificationHint:
      'Kısıtlı veri setlerinde indirme bağlantısı kısa sürelidir ve her erişim denetime yazılır.',
    retentionNote: 'Saklama notu',
    deidentified: 'Anonimleştirme yapıldı',
    deidentifiedHint:
      'Platform otomatik anonimleştirme yapmaz; bu sorumluluk veriyi yükleyendedir.',
    versions: 'Versiyonlar',
    version: 'Versiyon',
    newVersion: 'Yeni versiyon',
    upload: 'Dosya yükle',
    uploadHint: 'JSONL dosyası seçin. Büyük dosyalar parça parça yüklenir.',
    uploading: 'Yükleniyor',
    validating: 'Doğrulanıyor',
    warningsTitle: 'Uyarılar',
    validate: 'Doğrulamayı başlat',
    revalidate: 'Yeniden doğrula',
    statuses: {
      uploading: 'Yükleniyor',
      validating: 'Doğrulanıyor',
      ready: 'Hazır',
      invalid: 'Geçersiz',
    },
    rowCount: 'Satır sayısı',
    size: 'Boyut',
    contentHash: 'İçerik hash',
    splitHash: 'Split hash',
    split: 'Split',
    splitConfig: 'Split ayarları',
    trainRatio: 'Eğitim oranı',
    validationRatio: 'Doğrulama oranı',
    testRatio: 'Test oranı',
    stratifyBy: 'Tabakalama alanı',
    groupBy: 'Gruplama alanı',
    seed: 'Seed',
    leakageThreshold: 'Sızıntı eşiği',
    stats: 'İstatistikler',
    labelDistribution: 'Sınıf dağılımı',
    lengthStats: 'Uzunluk dağılımı',
    leakage: 'Sızıntı taraması',
    leakageNone: 'Train/eval arasında yakın kopya bulunamadı.',
    leakageFound: '{{count}} yakın kopya çifti bulundu.',
    leakageWarning:
      'Değerlendirme sonuçları iyimser çıkabilir. Çakışan örnekleri veri setinden çıkarmayı düşünün.',
    duplicates: 'Tekrar eden satırlar',
    validationErrors: 'Doğrulama hataları',
    errorLine: 'Satır',
    errorCode: 'Kod',
    errorMessage: 'Açıklama',
    preview: 'Önizleme',
    card: 'Veri seti kartı',
    cardEdit: 'Kartı düzenle',
    cardGenerated: 'Otomatik üretilen',
    cardEdited: 'Düzenlenmiş',
    files: 'Dosyalar',
    downloadUrl: 'İndirme bağlantısı',
    urlExpires: 'Bağlantı {{seconds}} saniye geçerlidir.',
    emptyTitle: 'Henüz veri seti yok',
    emptyBody: 'Bir JSONL dosyası yükleyerek başlayın.',
    archiveWarning: 'Silmek için veri seti adını birebir yazın.',
    created: 'Veri seti oluşturuldu.',
    createdUploadFailed:
      'Veri seti oluşturuldu ama dosya yükleme ya da doğrulama tamamlanmadı. Dosyayı Dosyalar sekmesinden yeniden yükleyin.',
    fileUploaded: 'Dosya yüklendi.',
    validationStarted: 'Doğrulama kuyruğa alındı.',
    lineage: 'Köken (lineage)',
    derivedFrom: 'Türeyen versiyon',
    listVersionCount_one: '{{count}} versiyon',
    listVersionCount_other: '{{count}} versiyon',
    listAllVersions: 'Tüm versiyonları gör ({{count}})',
  },

  flows: {
    nextSteps: {
      title: 'Sonraki adım',
      evaluate: 'Değerlendir',
      goToVersion: 'Versiyona git',
      openGate: 'Terfi kapısını aç',
      mockHint: 'DEMO koşu: değerlendirme gerçek ağırlık ister, bu yüzden burada sunulmaz.',
      postProcessing:
        'Eğitim bitti; model versiyonu ve tekrar üretilebilirlik paketi hazırlanıyor. Birkaç saniye içinde burada görünür.',
    },
    stageRail: {
      label: 'Koşu aşamaları',
      state: {
        complete: 'tamamlandı',
        active: 'sürüyor',
        failed: 'burada düştü',
        stopped: 'burada durdu',
        pending: 'ulaşılmadı',
      },
    },
    stats: {
      totalDuration: 'Toplam süre',
      primaryMetric: 'Birincil metrik',
    },
    failure: {
      title: 'Koşu başarısız',
      cause: 'Olası neden',
      fix: 'Ne yapmalı',
      excerpt: 'Log: son hata satırları',
      clone: 'Klonla ve düzelt',
      allLogs: 'Tüm loglar',
      guide: {
        host_oom: {
          cause:
            'Konteyner host RAM’ini aştı ve çekirdek tarafından durduruldu (GPU belleği değil). Platform her işe, başladığı anda boş olan RAM kadar sınır koyar; aynı anda koşan başka bir iş, tarayıcı ya da büyük bir model yüklemesi bu payı daraltır.',
          fix: 'Aynı anda koşan işler bitince yeniden deneyin ve makinedeki büyük uygulamaları kapatın. Batch küçültmek çoğu zaman yetmez: model yüklemesi ve veri host RAM’indedir. Sınır `TRAINING_JOB_MEMORY_LIMIT_MB` ile değiştirilebilir (Kılavuz: Eğitim nasıl çalışır).',
        },
        oom: {
          cause: 'GPU belleği yetmedi: batch, dizi uzunluğu ya da model sığmadı.',
          fix: 'Koşuyu klonlayıp batch boyutunu veya azami dizi uzunluğunu düşürün; gradient checkpointing açın ya da quantize bir ayar seçin. Formdaki VRAM tahmini değiştirdikçe güncellenir.',
        },
        data_error: {
          cause:
            'Eğitim verisi şablonun beklediği biçimde okunamadı (eksik alan, geçersiz etiket, bozuk satır).',
          fix: 'Veri seti versiyonunu açıp doğrulamayı çalıştırın ve bildirilen satırları düzeltin; sonra koşuyu düzeltilmiş versiyonla klonlayın.',
        },
        non_finite_loss: {
          cause:
            'Kayıp ya da gradyan normu NaN oldu ve ağırlıklar bozuldu. En sık neden: istem çok uzun olduğu için cevabın tamamı azami dizi uzunluğunda kesilen örnekler; ayrıca çok yüksek öğrenme oranı ya da fp16 taşması.',
          fix: 'Tokenizasyon önizlemesinde “cevabı kesilen örnek” uyarısına bakın: azami dizi uzunluğunu artırın ya da istemi uzatan alanı (ör. input) eşlemeden çıkarın. Öğrenme oranını düşürmek ve bf16 kullanmak da yardımcı olur.',
        },
        post_processing: {
          cause:
            'Eğitimin kendisi bitti; sonrasındaki bir adım (tekrarlanabilirlik paketi, model versiyonu ya da log arşivi) düştü.',
          fix: 'Checkpoint dosyaları sağlam. Versiyon eksikse Checkpoint sekmesinden oluşturun; diğerleri yeniden eğitim gerekmeden tekrar denenebilir.',
        },
        runtime: {
          cause:
            'Eğitim konteyneri eğitim kodundan ya da bir kütüphaneden gelen bir hatayla durdu.',
          fix: 'Aşağıdaki hata satırlarını okuyun: genelde sorunlu ayarı adıyla söyler (örneğin bir metrik adı). Koşuyu klonlayıp o ayarı değiştirin.',
        },
        orphaned: {
          cause: 'Worker nabız göndermeyi bıraktı; süreç ya da makine kesildi.',
          fix: 'Son checkpointten devam edin. Tekrarlarsa Altyapı sayfasından makineyi kontrol edin.',
        },
        infrastructure: {
          cause: 'Platform eğitim konteynerini başlatamadı ya da ona ulaşamadı (imaj, disk, ağ).',
          fix: 'Altyapı sayfasında boş disk alanını ve düğüm durumunu kontrol edin. Checkpoint varsa devam ettirin, yoksa koşuyu klonlayın.',
        },
        disk_full: {
          cause:
            'Disk eğitim sürerken durdurma eşiğini aştı; platform eğitimi checkpoint yazarak durdurdu.',
          fix: 'Eski checkpoint, dışa aktarım ya da veri seti versiyonlarını silerek yer açın, sonra son checkpoint’ten devam edin.',
        },
        validation: {
          cause: 'Konfigürasyon eğitim başlamadan reddedildi.',
          fix: 'Koşuyu klonlayın; form hangi alanın geçersiz olduğunu gösterir.',
        },
        unknown: {
          cause: 'Koşu belirli bir hata kodu bildirmedi.',
          fix: 'Aşağıdaki ve Loglar sekmesindeki satırları okuyup koşuyu klonlayarak yeniden deneyin.',
        },
      },
    },
    metrics: {
      primary: 'Birincil metrik: {{key}}',
      primaryBadge: 'Birincil',
      lowerBetter: 'düşük daha iyi',
      higherBetter: 'yüksek daha iyi',
      singlePoint: 'tek ölçüm · adım {{step}}',
      empty: 'Bu koşu için henüz metrik kaydedilmedi.',
      systemHint: 'Süre, hız, sayaç ve iyileştirici durumu — kalite ölçüsü değil.',
      groups: {
        evaluation: 'Değerlendirme',
        training: 'Eğitim',
        system: 'Sistem',
      },
      all: 'Tüm metrikler ({{count}})',
      allHint: 'Gruplu; aynı değerli eval_x / eval/x kopyaları bir kez gösterilir.',
    },
    evaluate: {
      description:
        'Modeli bir değerlendirme setinde puanlar ve sonucu bir baseline ile karşılaştırır.',
      target: 'Değerlendirilecek',
      version: 'Model versiyonu',
      suite: 'Değerlendirme seti',
      recommended: 'önerilen',
      checkpointHint:
        'Checkpoint sonucu bir model versiyonuna bağlı değildir ve terfi kapısında sayılmaz.',
      noVersions: 'Değerlendirilecek model versiyonu yok',
      noVersionsHint: 'Önce tamamlanmış bir koşudan versiyon oluşturun.',
      goToRuns: 'Eğitimlere git',
      noSuites: 'Bu projede değerlendirme seti yok',
      noSuitesHint: 'Değerlendirme seti, her versiyonun puanlandığı veriyi ve metrikleri sabitler.',
      taskMismatch: 'Bu set "{{suite}}" için, model ise "{{model}}"; sonuç anlamlı olmayabilir.',
      baselineHint: 'Sonuç bu baseline ile fark olarak raporlanır.',
      baselineGenHint:
        'Çoğunluk ve rastgele baseline yalnızca sınıflandırmada hesaplanır; önceki versiyonla karşılaştırın.',
      judgeFromSuite: 'LLM-as-judge set ayarında tanımlı.',
      judgeRuntime: 'Yargıç nerede çalışsın',
      judgeSessionOption: 'Oturumda: {{name}} ({{engine}})',
      judgeLocal: 'Değerlendirme konteynerinde yükle (transformers, bf16)',
      judgeSessionHint:
        'Puanlama oturuma paralel gider; yargıç yeniden yüklenmez. Oturum değerlendirme bitene dek açık kalmalı.',
      judgeLocalHint:
        'Yargıç her değerlendirmede konteynerde yeniden yüklenir ve çağrılar tek tek yapılır.',
      judgeNoSession:
        'Bu yargıç modeliyle hazır bir oturum yok; yargıç konteynerde yüklenecek. Oturum açarsanız puanlama paralel ve daha hızlı olur. Yalnızca çıkarım için kataloglanmış yargıçlar (NVFP4 gibi) oturum ister.',
      targetKinds: {
        version: 'Model versiyonu',
        session: 'Çıkarım oturumu',
      },
      session: 'Çıkarım oturumu',
      sessionHint:
        'Tahminler oturumun ucundan üretilir (ör. NVFP4 ile BF16 aynı sette). Uç logit vermediği için kayıp (loss) ölçülmez; yalnızca üretim setleri (llm-sft) listelenir.',
    },
    evaluations: {
      target: 'Değerlendirilen',
      headline: 'Başlık metriği',
      deltaVs: 'Δ {{baseline}} karşısında',
      sessionTarget: 'oturum',
    },
    createVersion: {
      description: '"{{run}}" koşusunun bir checkpointini model versiyonu olarak kaydeder.',
      model: 'Model',
      existing: 'Mevcut model',
      new: 'Yeni model',
      newHint: 'Projede bu adda model yoksa koşunun görev tipi ve taban modeliyle oluşturulur.',
      noCheckpoint: 'Bu koşunun kullanılabilir checkpointi yok',
      noCheckpointHint:
        'Versiyon ağırlık ister. Koşu checkpoint yazmadan bitmiş ya da checkpointler temizlenmiş olabilir.',
      notes: 'Notlar',
      created: 'v{{version}} oluşturuldu.',
    },
    version: {
      validate: 'Doğrulandı olarak işaretle',
      validated: 'Versiyon doğrulandı olarak işaretlendi.',
      draftTitle: 'Taslak versiyon terfi edilemez',
      draftHint:
        'Terfi yalnızca doğrulanmış versiyondan yapılır. Değerlendirmeyi inceledikten sonra doğrulandı olarak işaretleyin.',
      notEvaluated: 'Bu versiyon değerlendirilmedi',
      notEvaluatedHint: 'Terfi kapısı bu versiyonun gold set değerlendirmesine bakar.',
    },
    decision: {
      title: 'Karar',
      training: 'Eğitim (birincil metrik)',
      evaluation: 'Son değerlendirme',
      evaluateGold: 'Gold set ile değerlendir',
      vsIncumbent: 'Yayındaki versiyona göre',
    },
    readiness: {
      title: 'Yayına hazırlık',
      score: '{{passed}}/{{total}} hazır',
      optional: 'isteğe bağlı',
      open: 'Aç',
      state: {
        ok: 'tamam',
        todo: 'yapılacak',
        warn: 'gerekçe ister',
        blocked: 'engelli',
        info: 'bilgi',
        loading: 'denetleniyor',
      },
      goldEvaluated: 'Gold set ile değerlendirildi',
      goldMissing: 'Gold set ile değerlendirilmedi',
      otherEvaluations: 'Diğer setlerde {{count}} değerlendirme',
      evaluationRunning: 'Değerlendirme sürüyor',
      noGold: 'Projede gold set yok',
      noGoldHint: 'Gold set olmadan kapı ölçüm yapmadan geçer.',
      gateOpen: 'Terfi kapısı geçiyor',
      gateOverride: 'Kapı yalnızca yazılı gerekçeyle geçilir',
      gateBlocked: 'Terfi kapısı engelliyor',
      dossierComplete: 'Uyum dosyası tam',
      dossierMissing: 'Uyum dosyası: {{count}} madde eksik',
      draft: 'Durum: taslak (doğrulanmadı)',
      status: 'Durum: {{status}}',
      license: 'Taban model lisansı: {{license}}',
      exports: '{{count}} dışa aktarım',
      noExports: 'Henüz dışa aktarım yok',
      twoPerson: 'Terfi ikinci bir kişinin onayını ister.',
    },
    lineage: {
      dataset: 'Veri seti',
      run: 'Koşu',
      checkpoint: 'Checkpoint',
      version: 'Versiyon',
      exports: 'Dışa aktarım',
    },
    promote: {
      caption: 'Aday ile yayındaki versiyonun karşılaştırması',
      metric: 'Metrik',
      candidate: 'Aday',
      incumbent: 'Yayındaki',
      incumbentVersion: 'Yayındaki (v{{version}})',
      delta: 'Fark',
      verdict: 'Hüküm',
      better: 'Daha iyi',
      worse: 'Daha kötü',
      noise: 'Gürültü düzeyinde',
      noDifference: 'Fark yok',
      overlap: 'aralıklar örtüşüyor',
      noOverlap: 'aralıklar örtüşmüyor',
      pairedDifference: 'Eşleştirilmiş fark (%95)',
      pairedExcludesZero: '{{count}} ortak örnekte sıfırı içermiyor',
      pairedIncludesZero: '{{count}} ortak örnekte sıfırı içeriyor',
      latency: {
        title: 'Gecikme',
        p50_ms: 'Gecikme p50 (ms)',
        p95_ms: 'Gecikme p95 (ms)',
        mean_ms: 'Gecikme ortalama (ms)',
      },
      sampleCount: 'n = {{count}}',
      mdd: 'ayırt edilebilir en küçük fark {{value}}',
      underpowered: 'örnek yetersiz',
      noSignificance: 'Güven aralığı kaydedilmedi; farkın gerçek olup olmadığı bilinmiyor.',
    },
    models: {
      noVersions: 'Henüz versiyon yok.',
      completedRuns: 'Tamamlanmış eğitimler: {{count}}',
      goToRuns: 'Tüm eğitimler',
    },
  },

  palette: {
    title: 'Komut paleti',
    placeholder: 'Sayfa, proje, veri seti veya eğitim ara...',
    actions: 'Eylemler',
    pages: 'Sayfalar',
    records: 'Kayıtlar',
    context: 'Bu sayfada',
    compareRuns: 'Koşuları karşılaştır',
    requestPromotion: 'Terfi için onay iste',
    runPromoteGate: 'Terfi kapısını çalıştır',
    toggleDensity: 'Tablo yoğunluğunu değiştir',
    compareThisRun: 'Bu koşuyu karşılaştır',
    hint: 'Komut paleti',
  },
  trainingForm: {
    instructionMix: {
      title: 'Talimat koruma karışımı',
      description:
        "Alan verisine genel talimat örnekleri karıştırılır; model dil ve biçim talimatlarına uymayı unutmaz. Genel örnekler kendi biçimini ve sistem istemini korur. Çok epoch'lu, tek kalıplı eğitimlerde önerilir.",
      dataset: 'Genel talimat veri seti',
      version: 'Versiyon',
      off: 'Kapalı',
      ratio: 'Karışım oranı',
      ratioHint: 'Eğitim kümesinde genel örneklerin payı (0,01–0,5). Genelde 0,1–0,2.',
      keptVersion: 'Seçili versiyon: {{id}}… (veri setini seçerek değiştirebilirsiniz)',
      summary:
        "{{domain}} alan örneğine {{mixed}} genel örnek karışacak (eğitim kümesinin %{{share}}'i).",
    },
    stepNav: 'Form bölümleri',
    sections: {
      task: 'Görev',
      data: 'Veri',
      model: 'Taban model',
      config: 'Ayarlar',
      preview: 'Önizleme',
    },
    taskTitle: 'Ne yapmak istiyorsunuz?',
    taskDescription:
      'Bir görev seçin; veri seti ve taban model seçenekleri buna göre süzülür. Karttaki rozet bu projede uyumlu kaç veri seti olduğunu gösterir.',
    groups: {
      llm: 'Metin üretimi (LLM)',
      text: 'Metin anlama',
      audio: 'Ses',
      image: 'Görsel',
      tabular: 'Tablo',
      evaluation: 'Değerlendirme',
      other: 'Diğer',
    },
    templateNames: {
      'asr-whisper-lora': 'Whisper LoRA (ASR)',
      'audio-classification': 'Ses Sınıflandırma',
      'cross-encoder-rerank': 'Yeniden Sıralama (Cross-Encoder)',
      'embedding-finetune': 'Embedding İnce Ayarı',
      'evaluation-only': 'Yalnızca Değerlendirme',
      'llm-continued-pretrain': 'LLM Sürekli Ön-Eğitim (CPT)',
      'llm-orpo-lora': 'LLM Tercih Optimizasyonu (ORPO / DPO / KTO)',
      'llm-sft-lora': 'LLM SFT (QLoRA/LoRA)',
      'tabular-classification': 'Tablo Sınıflandırma (Gradient Boosting)',
      'text-classification': 'Metin Sınıflandırma',
      'token-classification': 'Varlık Tanıma (NER)',
      'vision-classification': 'Görsel Sınıflandırma',
    },
    templateHints: {
      'llm-sft-lora':
        'Talimat veya sohbet verisiyle bir dil modelini istediğiniz biçimde yanıt vermeye alıştırın.',
      'llm-orpo-lora':
        'İyi ve kötü yanıt çiftleriyle modeli tercih edilen davranışa hizalayın (SFT sonrası).',
      'llm-continued-pretrain': 'Ham alan metniyle modelin alan sözlüğünü ve bilgisini genişletin.',
      'text-classification': 'Metinleri etiketlere ayırın (ör. log satırı -> saldırı türü).',
      'token-classification': 'Metindeki varlıkları işaretleyin (IP, host, kullanıcı, CVE...).',
      'embedding-finetune':
        'Benzer metinleri yakınlaştıran bir embedding modeli eğitin (arama, kümeleme).',
      'cross-encoder-rerank':
        'Sorgu-belge çiftlerini puanlayarak arama sonuçlarını yeniden sıralayın.',
      'asr-whisper-lora':
        'Konuşmayı metne çeviren Whisper modelini kendi kayıtlarınızla uyarlayın.',
      'audio-classification': 'Ses kayıtlarını sınıflara ayırın (ör. uyarı seviyesi).',
      'vision-classification': 'Görselleri sınıflara ayırın (ör. ekran görüntüsü türü).',
      'tabular-classification':
        'Sayısal ve kategorik kolonlardan sınıf tahmin edin; GPU gerektirmez.',
      'evaluation-only': 'Eğitim yapmadan mevcut bir modeli değerlendirin.',
    },
    compatibleCount: 'Uyumlu veri: {{count}}',
    noCompatible: 'Veri gerekli',
    needData: 'Uygun veri setiniz yok mu?',
    createDataset: 'Veri seti oluştur',
    dataTitle: 'Veri seti',
    dataDescription:
      'Yalnızca bu görevin kabul ettiği formattaki veri setleri listelenir: {{formats}}.',
    datasetPlaceholder: 'Veri seti seçin',
    noReadyVersion:
      'Bu veri setinin hazır (doğrulanmış) bir versiyonu yok; doğrulamanın bitmesini bekleyin.',
    formatSynced: 'Veri formatı ({{format}}) konfigürasyona otomatik yazıldı.',
    modelTitle: 'Taban model',
    modelDescription:
      'Liste seçilen göreve göre süzülür. Her satır doğrulamanın hangi donanımda yapıldığını gösterir.',
    model: {
      placeholder: 'Taban model seçin',
      verifiedOnly: 'Yalnızca bu makinede doğrulanmış modeller',
      verifiedHere: 'bu makinede doğrulandı',
      verifiedOn: '{{gpu}} üzerinde ölçüldü',
      unverified: 'doğrulanmamış',
      thisMachine: 'bu makine',
      fallbackAll:
        'Bu makinede ({{machine}}) doğrulanmış model yok; tüm modeller listeleniyor. Listedeki ölçümler başka donanımda yapıldı ({{gpus}}); VRAM tahmini daha belirsizdir.',
      fallbackAllNoGpu:
        'Bu makinede ({{machine}}) doğrulanmış model yok; tüm modeller listeleniyor. Doğrulanmamış modellerde VRAM tahmini daha belirsizdir.',
      fallbackTask:
        'Katalogda bu görev için işaretlenmiş model yok; modalitedeki tüm modeller gösteriliyor.',
      empty:
        'Katalogda bu modalite için model yok. Donanım sayfasından bir Hugging Face modeli ekleyebilirsiniz.',
      noneVerified:
        "Bu GPU'da ({{machine}}) doğrulanmış model yok; liste bu yüzden boş. Tüm modelleri görmek için filtreyi kapatın.",
      turnOffFilter: 'Filtreyi kapat',
    },
    configTitle: 'Ayarlar',
    configDescription:
      'Varsayılanlar şablondan gelir ve bu makinenin yeteneğine göre sunucuda ayarlanır. (i) düğmesi parametrenin etkisini açar.',
    advancedToggle: 'Gelişmiş ayarlar ({{count}})',
    hardwareNote:
      'Bu makine {{machine}} ({{backend}}): bitsandbytes yok. Varsayılanlar bu makineye göre ayarlandı: {{changes}}.',
    previewNeedsSelection: 'Önizleme için önce veri seti ve taban model seçin.',
    summary: {
      title: 'Özet ve ön-uçuş',
      task: 'Görev',
      dataset: 'Veri',
      model: 'Taban model',
      trainingBackend: 'Eğitim arka ucu',
      machine: 'Makine',
      notSelected: 'seçilmedi',
      steps: 'Tahmini adım',
      duration: 'Tahmini süre',
      notMeasured: 'Ölçülmedi',
      durationRange: 'Aralık {{low}} – {{high}}',
      durationBasis: 'n={{count}} benzer koşu, bu donanımda ölçüldü',
      durationOverhead: 'hazırlık ve değerlendirme payı dahil ({{overhead}})',
      durationScaled:
        'Geçmiş koşular farklı ayarlarla ölçüldü; efektif batch farkına göre ölçeklendi.',
      reasons: {
        no_history: 'Bu şablon + model + donanımda tamamlanmış koşu yok; ilk koşu ölçecek.',
        no_steps: 'Adım sayısı için bir veri seti versiyonu seçin.',
        unknown_hardware: 'İşi alacak düğüm bilinmiyor; süre tahmin edilmez.',
      },
      vramPending: 'VRAM tahmini için taban model seçin.',
      vramNotApplicable: 'Bu şablon için GPU belleği tahmini yapılmaz.',
      getCode: 'Kodu al',
      shortcut: 'Ctrl/⌘ + Enter',
    },
    checklist: {
      title: 'Kuyruğa almak için',
      remaining: '{{count}} eksik',
      done: 'Tamam',
      missing: 'Eksik',
      project: 'Üstten bir proje seçin',
      task: 'Görev seçildi',
      dataset: 'Veri seti versiyonu',
      baseModel: 'Taban model',
      name: 'Eğitim adı',
      preview: 'Tokenizasyon önizlemesi onayı',
    },
    fix: {
      apply: 'Uygula',
      applied: 'Düzeltme uygulandı',
      label: 'Düzeltme: {{changes}}',
    },
    clone: {
      title: '{{name}} koşusundan klon',
      defaultName: '{{name}}-klon',
      notice:
        'Alanlar {{name}} işinin şablonu, veri seti, taban modeli ve konfigürasyonuyla dolduruldu. Değiştirip yeni bir iş olarak kuyruğa alabilirsiniz.',
      failed: 'Klonlanacak iş okunamadı; form varsayılanlarla açıldı.',
    },
    code: {
      title: 'Kodu al',
      description:
        'Bu formdaki kurulumu API ile tekrarlayın. Gövde, "Kuyruğa al" düğmesinin gönderdiği nesnenin aynısıdır.',
      language: 'Dil',
      tokenNote:
        'Token değeri koda yazılmaz; $AKORT_TOKEN ortam değişkeninden okunur. Token yalnızca gereken kapsamla oluşturulmalıdır.',
      tokenHint:
        'Ayarlar > API tokenları bölümünden bir token oluşturun ve AKORT_TOKEN olarak dışa aktarın.',
      previewHint:
        'Bu şablon onaylı bir tokenizasyon önizlemesi ister; önce önizlemeyi üretip çıktısını inceleyin.',
      createToken: 'API token oluştur',
      copied: 'Kopyalandı',
    },
    trainWithThis: 'Bu veriyle eğit',
    trainWithThisHint: 'Bu veri setini kabul eden şablonla yeni eğitim formunu açar.',
    projectSwitched: 'Aktif proje, açılan kaydın projesine alındı; iş o projede kuyruğa alınır.',
    dataset: {
      fileTitle: '1 · Dosya',
      fileDescription:
        'JSONL dosyanızı seçin. İlk satırlardan format tespit edilir ve önizlenir; dosya ancak formu gönderince yüklenir.',
      drop: 'Dosya seçin ya da buraya bırakın',
      dropHint: 'JSONL; her satır bir JSON nesnesi. Büyük dosyalar parça parça yüklenir.',
      change: 'Değiştirmek için tıklayın ya da başka bir dosya bırakın',
      emptyFile: 'Dosya boş görünüyor.',
      detecting: 'Format tespit ediliyor...',
      detected: 'Tespit edilen format: {{format}}',
      undetectedTitle: 'Format tespit edilemedi',
      undetected:
        'Satırlar bilinen formatların zorunlu alanlarını taşımıyor. Aşağıdan formatı elle seçin; örnek dosya beklenen yapıyı gösterir.',
      validRows: 'Örnek satırların {{valid}}/{{total}} tanesi platformun doğrulamasından geçiyor.',
      rowError: 'Satır {{line}}: {{message}}',
      trainsWith: 'Bu veriyle eğitilebilir:',
      otherCandidates: 'Diğer olası formatlar: {{formats}}',
      preview: 'İlk {{count}} satır',
      moreColumns: '· +{{count}} kolon daha',
      formatTitle: '2 · Format',
      formatDescription: 'Tespit edilen formatla dolar; gerekirse değiştirin.',
      formatPlaceholder: 'Format seçin',
      formatMismatch:
        'Seçilen format ({{selected}}) tespit edilen formatla ({{detected}}) aynı değil; doğrulama muhtemelen başarısız olur.',
      requiredKeys: 'Zorunlu alanlar',
      example: 'Örnek satır',
      downloadSample: 'Örnek dosyayı indir',
      noSample: 'Bu format için örnek dosya yok.',
      sampleMediaNote: 'Örnek yalnızca manifesti içerir; ses/görsel dosyaları ayrıca gerekir.',
      detailsTitle: '3 · Bilgiler',
      splitTitle: '4 · Bölme (split)',
      splitHint:
        'Tekrarlanabilir bölme: aynı seed ve aynı içerik her zaman aynı train/doğrulama/test ayrımını üretir.',
      splitSum: 'Toplam {{sum}} ✓',
      splitSumInvalid: 'Oranların toplamı 1 olmalı (şu an {{sum}}).',
      stratifyLabel: 'Etikete göre tabakala',
      stratifyHint: 'Her bölümde sınıf oranları korunur; nadir sınıflar test bölümünden kaybolmaz.',
      groupBySpeaker: 'Konuşmacıya göre grupla',
      groupHint: 'Aynı konuşmacının kayıtları tek bir bölümde kalır; sızıntı önlenir.',
    },
    params: {
      activation: 'Aktivasyon',
      algorithm: 'Algoritma',
      append_eos: 'Belge sonuna EOS ekle',
      apply_vad_trim: 'Sessizlik kırpma (VAD)',
      augmentation: 'Veri artırma',
      baseline: 'Karşılaştırma tabanı',
      baseline_model_version_id: 'Taban çizgi model versiyonu',
      beta: 'Beta (tercih ağırlığı)',
      bf16: 'bf16 hesaplama',
      bnb_4bit_compute_dtype: '4-bit hesap hassasiyeti',
      bnb_4bit_use_double_quant: 'Çift quantization',
      categorical_encoding: 'Kategorik kodlama',
      chat_template_source: 'Sohbet şablonu kaynağı',
      class_weighting: 'Sınıf ağırlıklandırma',
      color_jitter: 'Renk oynatma',
      colsample_bytree: 'Ağaç başına kolon oranı',
      compute_calibration: 'Kalibrasyon hesapla',
      compute_feature_importance: 'Özellik önemi hesapla',
      compute_permutation_importance: 'Permütasyon önemi hesapla',
      custom_chat_template: 'Özel sohbet şablonu',
      cutmix_alpha: 'CutMix alpha',
      dataloader_workers: 'Veri yükleyici işçi sayısı',
      dataset_format: 'Veri formatı',
      deterministic: 'Deterministik çalıştırma',
      early_stopping_patience: 'Erken durdurma sabrı',
      early_stopping_rounds: 'Erken durdurma turu',
      early_stopping_threshold: 'Erken durdurma eşiği',
      eos_token: 'EOS token',
      error_analysis_top_n: 'Hata analizi örnek sayısı',
      eval_every_n_steps: 'Değerlendirme aralığı (adım)',
      eval_k_values: 'Değerlendirme k değerleri',
      freeze_backbone_layers: 'Dondurulan omurga katmanları',
      freeze_encoder: 'Kodlayıcıyı dondur',
      freeze_encoder_layers: 'Dondurulan kodlayıcı katmanları',
      generation_max_new_tokens: 'Üretim uzunluğu (token)',
      gradient_accumulation_steps: 'Gradyan biriktirme adımı',
      gradient_checkpointing: 'Gradyan checkpoint',
      ignore_outside_in_metrics: "Metriklerde 'O' etiketini yok say",
      image_size: 'Görsel boyutu (px)',
      instruction_guard: 'Talimat izleme koruması',
      instruction_guard_every_n_steps: 'Talimat ölçüm aralığı (adım)',
      instruction_guard_max_drop: 'İzin verilen talimat düşüşü',
      label_all_subtokens: 'Tüm alt-tokenları etiketle',
      label_scheme: 'Etiket şeması',
      label_smoothing: 'Etiket yumuşatma',
      language: 'Dil',
      learning_rate: 'Öğrenme oranı',
      logging_every_n_steps: 'Kayıt aralığı (adım)',
      lora_alpha: 'LoRA alpha',
      lora_dropout: 'LoRA dropout',
      lora_r: 'LoRA rank (r)',
      loss: 'Kayıp fonksiyonu',
      lr_scheduler: 'Öğrenme oranı zamanlayıcısı',
      margin: 'Marj',
      max_depth: 'Azami ağaç derinliği',
      max_duration_seconds: 'Azami kayıt süresi (sn)',
      max_grad_norm: 'Gradyan kırpma eşiği',
      max_label_length: 'Azami etiket uzunluğu',
      max_samples: 'Azami örnek sayısı',
      max_seq_length: 'Azami dizi uzunluğu (token)',
      max_steps: 'Azami adım sayısı',
      max_vram_mb: 'VRAM yumuşak tavanı (MB)',
      method: 'Yöntem',
      metric_for_best_model: 'En iyi model metriği',
      min_child_samples: 'Yapraktaki asgari örnek',
      min_duration_seconds: 'Asgari kayıt süresi (sn)',
      missing_strategy: 'Eksik değer stratejisi',
      mixup_alpha: 'MixUp alpha',
      modules_to_save: 'Tam eğitilecek modüller',
      n_estimators: 'Ağaç sayısı',
      neftune_noise_alpha: 'NEFTune gürültüsü',
      negatives_per_query: 'Sorgu başına negatif sayısı',
      normalize_embeddings: 'Embeddingleri normalleştir',
      num_epochs: 'Epoch sayısı',
      num_leaves: 'Yaprak sayısı',
      optim: 'Optimizer',
      packing: 'Örnekleri paketle',
      pad_token: 'Dolgu (pad) token',
      padding_side: 'Dolgu yönü',
      per_device_batch_size: 'Cihaz başına batch',
      pooling: 'Havuzlama',
      precompute_ref_log_probs: 'Referans olasılıklarını önceden hesapla',
      problem_type: 'Problem tipi',
      quantization: 'Quantization',
      random_horizontal_flip: 'Rastgele yatay çevirme',
      random_resized_crop: 'Rastgele boyutlu kırpma',
      reg_lambda: 'L2 düzenlileştirme (lambda)',
      report_normalized_wer: 'Normalleştirilmiş WER raporla',
      retention: 'Checkpoint saklama',
      sample_every_n_steps: 'Üretim örneği aralığı (adım)',
      sample_max_new_tokens: 'Örnek üretim uzunluğu',
      sample_prompts: 'Örnek istemler',
      sample_temperature: 'Örnek sıcaklığı',
      save_every_n_steps: 'Checkpoint aralığı (adım)',
      seed: 'Seed',
      spec_augment: 'SpecAugment',
      subgroup_field: 'Alt grup alanı',
      subsample: 'Alt örnekleme oranı',
      system_prompt: 'Sistem istemi',
      target_modules: 'Hedef modüller',
      training_backend: 'Eğitim arka ucu',
      target_modules_preset: 'Adapter katmanları',
      target_sample_rate: 'Hedef örnekleme hızı (Hz)',
      task: 'Görev',
      tpr_operating_points: 'TPR çalışma noktaları',
      train_embeddings: 'Gömmeleri de eğit',
      train_on_completions_only: 'Yalnızca yanıttan öğren',
      triplet_margin: 'Üçlü marjı',
      turkish_normalization: 'Türkçe normalleştirme',
      use_feature_cache: 'Özellik önbelleği',
      warmup_ratio: 'Isınma oranı',
      weight_decay: 'Ağırlık azaltma',
    },
    /** Bos birakilinca sunucunun sectigi deger (ConfigForm yer tutucusu). */
    listPlaceholder: 'Satır başına bir değer',
    listMax: 'en çok {{max}} satır',
    autoPlaceholders: {
      lora_dropout: 'Otomatik: Unsloth 0, Hugging Face 0.05',
    },
  },
  hyper: {
    instruction_guard: {
      what: 'Her değerlendirme adımında oturumdaki talimat sınamasının aynısını (12 dil, biçim ve uzunluk talimatı, sıcaklık 0) o anki modelle koşar. Taban, adaptörü kapatılmış taban modeldir.',
      effect:
        '`measure`: sonucu `eval/instruction_pass_rate` metriği ve log satırı olarak yazar. `stop`: geçen sınama sayısı tabana göre izin verilen düşüşten fazla azalırsa eğitimi durdurur; o adımın checkpoint’i kaydedilmez, son iyi checkpoint geri yüklenir. Kayba bakan erken durdurma bu çöküşü göremez.',
      note: 'Her ölçüm 12 üretim ister; Apple Silicon’da 1.5B modelle yaklaşık 40 sn. Ölçüm aralığı ayrı verilebilir; ikisi de 0 iken açılamaz.',
    },
    instruction_guard_every_n_steps: {
      what: 'Talimat sınamasının kaç adımda bir koşacağı. 0: değerlendirme aralığı kullanılır.',
      effect:
        'Değerlendirmeden ayrı olduğu için doğrulama kaybı ölçülmez; yalnızca 12 sınama koşar. `stop` kipinde korumayı geçen her ölçümde adaptör ağırlıkları bellekte tutulur, kayıt seyrek olsa da son iyi durum geri yüklenir.',
      note: 'Hukuk SFT’sinde talimat izleme ilk 100 adımda çöktü; `stop` kipinde 50 gibi küçük bir değer verin.',
    },
    instruction_guard_max_drop: {
      what: '`stop` kipinde tabana göre en çok kaç sınamanın kaybedilebileceği (12 sınamadan).',
      effect:
        '0: tek bir kayıp eğitimi durdurur. Büyüdükçe daha geç durur. Taban 5/12 ve düşüş 2 ise geçen sınama 3’ün altına inince durur.',
    },
    learning_rate: {
      what: 'Optimizer güncellemesine uygulanan adım boyu. LoRA’da yalnızca adapter matrisleri güncellendiği için kullanılabilir aralık, tam ince ayara göre 1–2 kat büyüklükte daha yüksektir.',
      effect:
        'Çok yüksek: loss sıçrar veya ıraksar, bf16’da NaN görebilirsiniz. Çok düşük: loss düşer ama adapter yetersiz öğrenir ve GPU saati boşa gider. LoRA için tipik aralık 1e-4 – 3e-4; tercih optimizasyonunda (ORPO/DPO) çok daha düşük, 5e-6 civarıdır.',
      note: 'Efektif batch ile ölçeklenir. batch × accumulation değerini iki katına çıkarırsanız öğrenme oranını yaklaşık √2 katı artırın, sabit bırakmayın.',
    },
    per_device_batch_size: {
      what: 'Tek cihazda bir ileri/geri geçişe giren örnek sayısı. Aktivasyon belleğini belirleyen en büyük etkendir.',
      effect:
        'Artırmak VRAM’i dizi uzunluğuyla yaklaşık doğrusal büyütür ve GPU doyana kadar verimi artırır. Azaltmak, OOM’a karşı ilk kullanılacak koldur.',
      note: '8 GB’de 7B modeller için pratikte 1’e sabitlenir; kullanılabilir efektif batch’e gradient accumulation ile ulaşılır.',
    },
    gradient_accumulation_steps: {
      what: 'Bir optimizer adımından önce biriktirilen mikro-batch sayısı. Efektif batch = per_device_batch_size × bu değer.',
      effect:
        'Artırmak, VRAM neredeyse sabitken büyük batch’in gradyan gürültüsü avantajını verir; karşılığında optimizer adımı başına süre orantılı uzar. Toplam adım sayısı aynı oranda düşer.',
      note: 'Adım tabanlı tüm ayarların anlamını değiştirir: save_every_n_steps, eval_every_n_steps ve warmup mikro-batch’i değil optimizer adımını sayar.',
    },
    num_epochs: {
      what: 'Eğitim bölümünün kaç kez gezileceği.',
      effect:
        'Daha fazla epoch eğitim loss’unu düşürmeye devam eder, ama adapter ezberlemeye başladığında doğrulama loss’u yukarı döner. Küçük talimat setlerinde (~2 bin satırın altında) aşırı öğrenme genelde 2–3. epoch’ta görünür.',
      note: 'max_steps tanımlıysa yok sayılır.',
    },
    max_steps: {
      what: 'Optimizer adımı için kesin üst sınır. num_epochs’u geçersiz kılar.',
      effect:
        'Sınırlı bir duman testi için veya veri seti bir tam epoch’a izin vermeyecek kadar büyükken kullanışlıdır. LR zamanlayıcısı bu sayıya göre kurulur; değiştirmek azalma eğrisini de değiştirir.',
    },
    lr_scheduler: {
      what: 'Öğrenme oranının eğitim boyunca azalma biçimi.',
      effect:
        '`cosine` sıfıra yakın bir değere yumuşakça iner ve LoRA’da varsayılandır; `linear` başlarda biraz daha agresiftir; `constant` oranı sabit tutar, çoğunlukla devam ederken veya sondaj yaparken işlevlidir. `constant_with_warmup` yalnızca yükseliş yapar.',
      note: '`constant` ile son adımlar da tam boy güncelleme alır; bu, adapteri sonda daha gürültülü bırakma eğilimindedir.',
    },
    warmup_ratio: {
      what: 'Öğrenme oranının 0’dan tepe değerine çıkarıldığı adım oranı.',
      effect:
        'Yüksek LR ile az warmup ilk güncellemeleri dengesizleştirir; özellikle 4-bit ağırlıklarda quantization hatası zaten bir bozulma kaynağıdır. Çok fazla warmup ise adımları öğrenmeye yetmeyen bir oranda harcar.',
      note: 'Birkaç yüz adımlık koşularda 0.03 makul; kısa koşularda (<100 adım) 0.1 daha iyi sonuç verir.',
    },
    weight_decay: {
      what: 'Optimizer tarafından eğitilebilir parametrelere uygulanan L2 cezası.',
      effect:
        'LoRA’da eğitilebilir küme zaten çok küçük ve düşük ranklıdır; bu yüzden decay’in düzenlileştirme etkisi tam ince ayardakinin çok altındadır. ~0.1 üstündeki değerler genelde yalnızca yakınsamayı yavaşlatır.',
      note: 'LoRA’da sık sık 0 bırakılır. Düzenlileştirme için lora_dropout veya daha az epoch tercih edin.',
    },
    max_grad_norm: {
      what: 'Optimizer adımından önce uygulanan küresel gradyan normu kırpma eşiği.',
      effect:
        'Düşürmek, aykırı batch’lerden gelen loss sıçramalarını bastırır; karşılığında ilerleme yavaşlar. ~5 üstüne çıkarmak kırpmayı fiilen devre dışı bırakır.',
      note: 'Gürültülü bir veri setinde aralıklarla loss sıçraması görüyorsanız 0.5’e kırpmak, öğrenme oranını düşürmekten daha ucuz bir çözümdür.',
    },
    optim: {
      what: 'Optimizer uygulaması ve durum hassasiyeti.',
      effect:
        '`paged_adamw_8bit` optimizer durumunu 8-bit tutar ve bellek baskısında host RAM’e sayfalar — 7B QLoRA’yı 8 GB’a sığdıran şey budur. `adamw_torch` fp32 durum tutar ve eğitilebilir parametre başına yaklaşık 8 bayt maliyeti vardır. `adafactor` ikinci momenti bırakarak bellek kazanır, karşılığında yakınsama biraz bozulur.',
      note: 'Sayfalanmış optimizer CUDA gerektirir. Apple Silicon veya CPU’da platform otomatik olarak `adamw_torch`’a düşer.',
    },
    seed: {
      what: 'Ağırlık başlatma, veri karıştırma ve dropout maskeleri için seed.',
      effect:
        'Değiştirmek koşuyu değiştirir. Küçük bir veri setinde farklı seed’li iki koşu birkaç puan F1 farkı verebilir — bu yayılım gizlenecek bir gürültü değil, bilgidir.',
      note: 'Veri seti split’inin kendi seed’i vardır ve doğrulama anında sabitlenir; bunu değiştirmek train/eval satırlarını değiştirmez.',
    },
    deterministic: {
      what: 'Deterministik CUDA çekirdeklerini zorlar (`torch.use_deterministic_algorithms`).',
      effect:
        'Koşuyu tekrarlanabilir yapar; karşılığında verim düşer (tipik olarak %10–30 yavaşlama). Deterministik karşılığı olmayan bir çekirdek hata vermez, uyarı yazar (`warn_only`); o adım tam tekrarlanabilir olmayabilir.',
      note: 'İki konfigürasyonu karşılaştırıyorsanız ve farkın değişikliğe ait olduğundan emin olmak istiyorsanız açın.',
    },
    gradient_checkpointing: {
      what: 'İleri geçişteki ara aktivasyonları atar ve geri geçiş sırasında yeniden hesaplar.',
      effect:
        'Aktivasyon belleğini kabaca katman derinliğinin karekökü kadar azaltır — tipik olarak %40–60 daha az VRAM — karşılığında adım süresi yaklaşık %30 uzar.',
      note: '8 GB’de ~3B üstü her şey için zorunludur. Boş yeriniz varsa hız kazanmanın en hızlı yolu bunu kapatmaktır.',
    },
    max_seq_length: {
      what: 'Örnek başına token bütçesi. Daha uzun örnekler kırpılır.',
      effect:
        'Dikkat belleği bu değerin karesiyle, aktivasyon belleği doğrusal büyür. Yarıya indirmek genelde batch’i yarıya indirmekten daha büyük VRAM kazancıdır.',
      note: 'Önce tokenizasyon önizlemesine bakın: verinizin gerçek uzunluğunun altına kırpmak yanıtı sessizce keser ve modele erken durmayı öğretir.',
    },
    max_vram_mb: {
      what: 'Ön-uçuş tahmincisinin kullandığı yumuşak tavan; sürücünün dayattığı kesin bir sınır değildir.',
      effect:
        'Bu değerin üstündeki tahminler `high_vram_pressure` uyarısı üretir; cihaz kapasitesini aşan tahminler kuyruğa almayı tamamen engeller.',
    },
    quantization: {
      what: 'Taban model ağırlıklarının yüklendiği hassasiyet. Adapter’in kendisi her zaman bf16/fp16 eğitilir — quantization dondurulmuş tabana uygulanır.',
      effect:
        '`auto` (varsayılan) ön kontrolde karar verir: model bf16’ya sığıyorsa `none` (bf16 LoRA), sığmıyorsa `4bit-nf4` (QLoRA). `4bit-nf4` parametre başına ~0.55 bayt tutar ve 7B’yi 8 GB’a sığdıran tek yoldur. `8bit` bunu kabaca ikiye katlar, sadakat biraz artar. `none` (quantization yok, CUDA’da bf16) parametre başına 2 bayttır, en yüksek kalitedir ama 8 GB’de sizi ~1.5B ile sınırlar.',
      note: 'Model sunulurken (oturum, birleştirme, GGUF) adaptör bf16 tabana takılır. QLoRA adaptörü 4-bit tabanın yuvarlama hatasını da öğrenir; bf16 tabanda kalite düşebilir (ölçülen: 4-bit tabanda ROUGE-L 1,000, bf16’da 0,470). Bellek yetiyorsa bf16 LoRA sunulan modelle aynı hassasiyette eğitir. bitsandbytes biçimleri CUDA gerektirir.',
    },
    bnb_4bit_compute_dtype: {
      what: '4-bit ağırlıklar anlık olarak geri açıldıktan sonra matris çarpımında kullanılan hassasiyet.',
      effect:
        '`bfloat16` fp32 ile aynı üs aralığına sahiptir ve transformer’larda sık görülen aykırı aktivasyonları tolere eder. `float16` daha fazla mantis taşır ama aralığı dardır ve derin yığınlarda inf’e taşabilir.',
      note: 'Ampere ve sonrasında bfloat16 kullanın. bf16 desteklemeyen eski kartlarda float16 + daha düşük öğrenme oranı daha güvenli bir birleşimdir.',
    },
    bnb_4bit_use_double_quant: {
      what: 'Blok başına quantization sabitlerinin kendisini de quantize eder.',
      effect:
        'Parametre başına yaklaşık 0.4 bit kazandırır — 7B modelde ~0.3 GB — ve kalite kaybı ölçmesi zor olacak kadar küçüktür.',
      note: '8 GB’de fiilen bedavadır. Kapatmak için güçlü bir neden yoktur.',
    },
    bf16: {
      what: 'Eğitim hesabını bfloat16’da, fp32 ana ağırlıklarla çalıştırır.',
      effect:
        'fp32’ye göre aktivasyon belleğini kabaca yarıya indirir ve tensor çekirdeklerinde matris çarpımlarını hızlandırır; LoRA için pratikte kalite kaybı yoktur.',
      note: 'Ampere (sm_80) veya üstü gerekir. CUDA yoksa platform bunu otomatik kapatır.',
    },
    lora_r: {
      what: 'Düşük ranklı güncellemenin rankı. Eğitilebilir parametre sayısı bununla doğrusal olarak büyür.',
      effect:
        'Biçim ve üslup adaptasyonu için r=8–16 yeterlidir. Gerçekten yeni bir yetenek veya yeni bir alan sözlüğü öğretirken 32–64’e çıkmak işe yarar; karşılığında bellek artar ve küçük veri setlerinde aşırı öğrenme eğilimi yükselir.',
      note: 'Rank, model boyutundan çok veri seti boyutuyla etkileşir: 500 satırlık bir set r>16’yı nadiren haklı çıkarır.',
    },
    lora_alpha: {
      what: 'Adapter çıktısının ölçekleme payı; uygulanan ölçek alpha / r’dir.',
      effect:
        'r değişirken alpha/r sabit tutulursa efektif güncelleme büyüklüğü sabit kalır. Yalnızca alpha’yı artırmak adapter’in etkisini büyütür ve büyük ölçüde öğrenme oranını artırmak gibi davranır.',
      note: 'Yaygın kural alpha = 2×r’dir. Platform alpha < r’yi reddeder; bu birleşim güncellemeyi kendi rank bütçesinin altına ölçeklerdi.',
    },
    lora_dropout: {
      what: 'Eğitim sırasında adapter girdisine uygulanan dropout.',
      effect:
        'LoRA’nın elindeki asıl düzenlileştirici. Küçük veri setlerinde 0.05–0.1 işe yarar; ~0.2 üstünde yakınsamayı gözle görülür şekilde yavaşlatır.',
      note: 'Boş bırakılırsa eğitimi koşacak arka uca göre seçilir: Unsloth’ta 0 (hızlı LoRA yolu yalnızca dropout 0 iken açılır), Hugging Face’te 0.05. Girdiğiniz değer olduğu gibi kullanılır. Çıkarımda devre dışıdır; dışa aktarılan ağırlıklara etkisi yoktur.',
    },
    training_backend: {
      what: 'Taban modeli yükleyen ve LoRA katmanlarını kuran motor: Hugging Face (Transformers + PEFT) ya da Unsloth.',
      effect:
        'Unsloth NVIDIA GPU’larda kendi Triton çekirdeklerini kullanır; LoRA/QLoRA eğitimini genellikle daha hızlı ve daha az bellekle yapar. Tokenizer, veri işleme, checkpoint’ler ve kaydedilen adaptör aynıdır; değerlendirme ve tüm export’lar aynı çalışır. `auto`, düğümde NVIDIA GPU ve Unsloth imajı varsa, quantization 4-bit ya da none ise ve model mimarisi destekleniyorsa Unsloth’u, değilse Hugging Face’i seçer.',
      note: 'Unsloth `-unsloth` imajlarını ister (make build-training-unsloth). Hızlı LoRA yolu yalnızca lora_dropout 0 iken kullanılır; boş bırakılan dropout Unsloth’ta 0 olur. 8-bit quantization her zaman Hugging Face ile eğitilir.',
    },
    target_modules_preset: {
      what: 'Hangi doğrusal katmanların adapter alacağı.',
      effect:
        '`attention` (q,k,v,o) en hafifi ve üslup için genelde yeterlidir. `attention+mlp` ileri besleme izdüşümlerini ekler ve varsayılandır — olgusal kapasitenin büyük kısmı oradadır. `all-linear` her şeyi kapsar ve en çok belleği harcar.',
      note: 'attention’dan attention+mlp’e geçmek eğitilebilir parametreyi kabaca ikiye katlar ve genelde rank artırmaktan önce yapılacak daha iyi bir harcamadır.',
    },
    modules_to_save: {
      what: 'Adapter’larla birlikte tam hassasiyette eğitilen modüller; tipik olarak gömme katmanları ve LM başlığı.',
      effect:
        'Tokenizer’a yeni token eklendiğinde veya hedef alan, taban modelin kötü token’ladığı bir sözlük kullandığında gerekir. Bu modüller için tam parametre belleği harcanır; büyük sözlüklerde bu ciddi bir maliyettir.',
      note: '8 GB’de 7B bir modele embed_tokens eklemek genelde karşılanamaz.',
    },
    train_on_completions_only: {
      what: 'İstem token’larını loss dışında bırakır; yalnızca asistan sırası öğrenilir.',
      effect:
        'Talimat ince ayarında genelde istenen budur: aksi halde model kullanıcının sorusunu üretmeyi de öğrenir, bu kapasiteyi harcar ve yanıt öncesi gereksiz konuşmaya yol açabilir.',
      note: 'packing ile birlikte kullanılamaz — packing örnekleri birleştirip istem/yanıt sınırını yok eder.',
    },
    packing: {
      what: 'Kısa örnekleri tek tek doldurmak yerine tam uzunlukta dizilere birleştirir.',
      effect:
        'Satırları kısa veri setlerinde büyük verim kazancı — GPU dolgu hesaplamayı bırakır. Talimat verisinde tipik olarak 2–4 kat hızlanma.',
      note: 'Tüm token’ların loss’a girdiği devam eğitiminde güvenlidir. Yalnızca-yanıt maskelemesiyle birlikte güvensizdir.',
    },
    neftune_noise_alpha: {
      what: 'Eğitim sırasında gömme vektörlerine eklenen düzgün gürültünün büyüklüğü (NEFTune).',
      effect:
        'Bir düzenlileştirici gibi davranır; talimat takibinde akıcılık ve çeşitlilik ampirik olarak artar. 5–10 tipik değerlerdir; aşırı yüksek değer olgusal doğruluğu bozar.',
      note: 'Kapatmak için 0 yapın. Etkisi en çok küçük talimat setlerinde görülür.',
    },
    method: {
      what: 'Tercih optimizasyonu algoritması.',
      effect:
        '`orpo` referans model gerektirmez ve 8 GB’a sığar — tercih terimini SFT kaybının içine katar. `dpo` daha çok çalışılmış bir amaç fonksiyonudur ama referans model ister. `kto` çift yerine ikili (istenen/istenmeyen) etiketle çalışır.',
      note: '8 GB’de ~3B üstü modellerde rahatça sığan tek seçenek ORPO’dur.',
    },
    beta: {
      what: 'ORPO’da odds-ratio teriminin SFT kaybına göre ağırlığı; DPO/KTO’da örtük ödülün sıcaklığı.',
      effect:
        'Yüksek beta reddedilen yanıttan daha sert uzaklaştırır ama genel akıcılığı bozma riski taşır. Düşük beta modeli SFT davranışına yakın tutar ve tercihleri daha az değiştirir.',
      note: 'İki aile için de yaygın başlangıç noktası 0.1’dir.',
    },
    precompute_ref_log_probs: {
      what: 'Referans log-olasılıklarını eğitimden önce bir geçişle hesaplayıp önbelleğe alır.',
      effect:
        'İkinci modeli eğitim döngüsünden tamamen çıkarır; VRAM’i, fazladan bir veri seti geçişi ve disk önbelleği karşılığında takas eder.',
      note: 'Yalnızca referans sabit kaldığı sürece geçerlidir; taban modeli değiştirmek önbelleği geçersiz kılar.',
    },
    train_embeddings: {
      what: 'embed_tokens ve lm_head katmanlarını da tam hassasiyette eğitir.',
      effect:
        'Modelin token temsillerini alan sözlüğüne uyarlamasını sağlar. İki büyük matris için tam parametre belleği harcar ve katastrofik unutma riskini artırır.',
      note: 'Taban tokenizer’in kötü böldüğü çok sayıda terim varsa değer; üslup adaptasyonu için değmez.',
    },
    append_eos: {
      what: 'Paketlemeden önce her belgenin sonuna dizi-sonu token’i ekler.',
      effect:
        'Olmadan paketlenmiş belgeler birbirine karışır ve model bir belgenin nerede bittiğini hiç öğrenmez — üretimler durmadan devam etme eğilimi gösterir.',
    },
    class_weighting: {
      what: 'Kaybı sınıf sıklığıyla ters orantılı olarak yeniden ağırlıklar.',
      effect:
        '`balanced` azınlık sınıflarında duyarlılığı artırır; karşılığında kesinlik ve genel doğruluk düşer. 99/1 dağılımda bu, nadir sınıfı hiç tahmin etmeyen bir modelle tahmin eden bir model arasındaki fark olabilir.',
      note: 'Sıralama kalitesini değil çalışma noktasını değiştirir. Yalnızca sıralama önemliyse (PR-AUC) sonradan eşik seçmek genelde daha temizdir.',
    },
    label_smoothing: {
      what: 'Sert 0/1 hedefleri yumuşatır: doğru sınıf (1−ε)+ε/K, diğer her sınıf ε/K alır (PyTorch `label_smoothing`, K sınıf sayısı).',
      effect:
        'Aşırı güveni azaltır ve genelde kalibrasyonu iyileştirir; karşılığında ham doğrulukta küçük bir kayıp olur. 0.05–0.1 yaygın değerlerdir.',
      note: 'Tahmin olasılığına eşik uygulayacaksanız işlevlidir, çünkü o olasılıkları daha dürüst hale getirir.',
    },
    label_all_subtokens: {
      what: 'Bir kelimenin her alt-parçasının mı yoksa yalnızca ilkinin mi etiket taşıyacağı.',
      effect:
        'Yalnızca ilk alt-token’i etiketlemek standart kuraldır ve varlık düzeyi metriklerin hesaplanma biçimiyle örtüşür. Hepsini etiketlemek kaybı yoğunlaştırır ama modeli her alt-token’da yeni varlık başlatmaya eğilimli kılabilir.',
      note: 'Açıkken platform devam eden B- etiketlerini I-’ye çevirir; BIO zinciri geçerli kalır.',
    },
    ignore_outside_in_metrics: {
      what: '`O` etiketini F1 toplamından çıkarır.',
      effect:
        'Tipik NER verisinde token’ların %60–90’ı `O`’dur. Dahil etmek F1’i, yalnızca `O` tahmin eden bir modelin bile iyi görüneceği kadar şişirir.',
      note: 'Yalnızca `flat` etiket şemasında (token düzeyi F1) etkilidir. BIO/IOB2 şemasında seqeval varlık düzeyinde ölçer ve `O` zaten sayılmaz.',
    },
    freeze_encoder_layers: {
      what: 'Dondurulmuş tutulacak en alt transformer bloğu sayısı.',
      effect:
        'Alt katmanlar genel sözcüksel ve sözdizimsel özellikleri kodlar ve nadiren değişmesi gerekir. 4–6 katmanı dondurmak belleği azaltır ve eğitimi hızlandırır; küçük veri setlerinde doğruluk maliyeti düşüktür.',
    },
    negatives_per_query: {
      what: 'Eğitime giren sorgu başına negatif belge üst sınırı.',
      effect:
        'Daha fazla negatif karar sınırını keskinleştirir ama kaybı negatif sınıfa kaydırır ve her epoch’u yavaşlatır. Zor negatifler, çok sayıda kolay negatiften çok daha önemlidir.',
    },
    loss: {
      what: 'Uygunluk skorlarını uydurmak için kullanılan amaç fonksiyonu.',
      effect:
        '`binary_cross_entropy` her çifti bağımsız ele alır ve en güvenli varsayılandır. `mse` dereceli etiketleri doğrudan uydurur. `margin_ranking` parti içindeki sıralamayı optimize eder; bu, nDCG’nin ölçtüğü şeye daha yakındır.',
    },
    image_size: {
      what: 'Yeniden boyutlandırma sonrası girdi çözünürlüğü. Omurganın ön-eğitildiği değerle örtüşmeli, aksi halde konum gömmeleri aradeğerlenir.',
      effect:
        'Hesap ve aktivasyon belleği bu değerin karesiyle ölçeklenir. 224 → 448 kabaca 4 kat maliyet demektir.',
      note: 'Yüksek çözünürlük yalnızca ayırt edici ayrıntı karede gerçekten küçükse işe yarar.',
    },
    augmentation: {
      what: 'Eğitim zamanı görüntü dönüşümlerinin hazır şiddet profili.',
      effect:
        'Güçlü artırma küçük setlerde aşırı öğrenmeyi azaltır ama yakınsamayı yavaşlatır; ayırt edici özellik renk veya tam konumsa sinyali yok edebilir.',
      note: 'Yalnızca eğitim bölümüne uygulanır; doğrulama her zaman deterministik yeniden boyutlandırma ve merkez kırpma kullanır, böylece ölçüm kararlı kalır.',
    },
    mixup_alpha: {
      what: 'İki görüntüyü ve etiketlerini harmanlamak için kullanılan Beta dağılımı parametresi.',
      effect:
        'Güçlü bir düzenlileştirici gibi davranır ve kalibrasyonu iyileştirir. Yakınsamak için genelde daha fazla epoch ister; 0.2–0.4 yaygın bir aralıktır.',
      note: 'Çok etiketli problemlerde devre dışıdır; orada hedefleri karıştırmak iyi tanımlı değildir.',
    },
    cutmix_alpha: {
      what: 'Bir görüntüden dikdörtgen bir parçayı diğerinin üzerine yapıştırmak için Beta parametresi.',
      effect:
        'Mixup’a benzer ama yerel dokuyu korur; bu genelde evrişimli omurgalara daha uygundur. Etiket ağırlığı, gerçekten yapıştırılan alandan yeniden hesaplanır.',
    },
    dataloader_workers: {
      what: 'Görüntüleri çözüp dönüştüren CPU süreçlerinin sayısı.',
      effect:
        'Görsel veride darboğaz genelde GPU değil CPU’dur. Çok az işçi GPU’yu boş bırakır; çok fazla işçi bellek için yarışır ve küçük makinelerde tıkanmaya yol açabilir.',
      note: 'Makul bir başlangıç noktası fiziksel çekirdek sayısı eksi birdir.',
    },
    algorithm: {
      what: 'Tablo sınıflandırmada kullanılan model ailesi.',
      effect:
        '`lightgbm` en hızlısıdır ve kategorikleri yerel olarak işler. `xgboost` benzerdir ve NaN’ı yerel olarak işler. `random_forest` ayar gerektirmez ama genelde bir iki puan geridedir. `logistic_regression` elde bulundurmaya değer doğrusal bir taban çizgisidir.',
      note: 'Hiçbiri GPU kullanmaz. Eğitim yine diğer eğitimler gibi eğitim kuyruğunda bekler, ama VRAM’i boş bırakır.',
    },
    n_estimators: {
      what: 'Boosting turu (ağaç) üst sınırı.',
      effect:
        'Daha fazla ağaç eğitim hatasını düşürmeye devam eder; doğrulama hatası önce düzleşir sonra yükselir. Erken durdurma açıkken bu bir hedef değil, fiilen bir üst sınırdır.',
    },
    num_leaves: {
      what: 'LightGBM’de ağaç başına yaprak üst sınırı — yaprak bazlı büyümede asıl kapasite kolu.',
      effect:
        'Artırmak daha ince etkileşimleri yakalar ve daha hızlı aşırı öğrenir. Yaygın öneri 2^max_depth altında tutmaktır.',
      note: 'min_child_samples ile güçlü etkileşir; büyük veri setlerinde ikisini birlikte artırın.',
    },
    min_child_samples: {
      what: 'Bir yaprakta bulunması gereken en az örnek sayısı.',
      effect:
        'Ağaç modellerinde aşırı öğrenmeye karşı asıl kontrol. Artırmak daha yumuşak ve genel ağaçlar üretir; azaltmak modelin çok küçük bölgeler oymasına izin verir — dengesiz veride bu çoğu zaman tek tek azınlık satırlarını ezberlemek demektir.',
    },
    early_stopping_rounds: {
      what: 'Doğrulamada iyileşme olmadan bu kadar tur geçerse boosting’i durdurur.',
      effect:
        'n_estimators’ı hassas ayarlama ihtiyacını ortadan kaldırır. 0 yapmak kapatır; o durumda n_estimators her zaman sonuna kadar kullanılır.',
      note: 'Doğrulama bölümü gerektirir; yoksa ayarın etkisi olmaz.',
    },
    categorical_encoding: {
      what: 'Metin kolonlarının model girdisine nasıl çevrileceği.',
      effect:
        '`native` LightGBM/XGBoost’un kategoriler üzerinde doğrudan bölünmesine izin verir ve genelde en iyisidir. `ordinal` tamsayı atar; bu doğrusal modellere sahte bir sıralama dayatır ama ağaçlar için zararsızdır. `one_hot` doğrusal modeller için doğrudur ama yüksek kardinaliteli alanlarda kolon sayısını patlatır.',
      note: 'Lojistik regresyon `native` kullanamaz; platform bu birleşimi reddeder.',
    },
    missing_strategy: {
      what: 'Boş sayısal hücrelerin nasıl ele alınacağı.',
      effect:
        '`native` NaN’ı olduğu gibi geçirir ve ağaç ona özel bir bölünme yönü öğrenebilir — eksiklik çoğu zaman kendi başına bilgidir. `median` ve `zero` doldurur ve o sinyali yok eder.',
      note: '`native` yalnızca LightGBM ve XGBoost’ta desteklenir; diğerlerinde platform otomatik doldurur ve bunu loglar.',
    },
    compute_permutation_importance: {
      what: 'Her özelliği karıştırıp skordaki düşüşü ölçerek önem hesaplar.',
      effect:
        'Yüksek kardinaliteli özelliklere yanlı olan bölünme sayısı önemine göre daha güvenilirdir. Özellik başına ve tekrar başına tam bir değerlendirme geçişi maliyeti vardır.',
      note: 'Geniş veri setlerinde pahalı — yüzlerce kolonunuz varsa kapatın.',
    },
    eval_every_n_steps: {
      what: 'Doğrulama geçişleri arasındaki optimizer adımı aralığı.',
      effect:
        'Sık değerlendirme daha ince bir loss eğrisi verir ve aşırı öğrenmeyi erken yakalar, ama her geçiş doğrulama bölümü üzerinde tam bir ileri geçiş maliyetindedir.',
      note: 'Eğitim sırasında değerlendirmeyi tamamen kapatmak için 0 yapın.',
    },
    save_every_n_steps: {
      what: 'Checkpoint’ler arasındaki optimizer adımı aralığı.',
      effect:
        'Kısa aralıklar koşu düştüğünde daha az iş kaybettirir, ama her checkpoint disk ve yükleme süresi maliyetindedir. Saklama politikası sonra en iyi ve son N dışındakileri siler.',
    },
    logging_every_n_steps: {
      what: 'Loss ve verim değerlerinin ne sıklıkla gönderileceği.',
      effect:
        'Yalnızca canlı grafiğin çözünürlüğünü ve olay hacmini etkiler; eğitimin kendisine etkisi yoktur.',
    },
    metric_for_best_model: {
      what: 'Hangi checkpoint’in “en iyi” sayılacağını belirleyen metrik.',
      effect:
        'Saklama politikasından hangi checkpoint’in sağ çıkacağını ve model versiyonunun hangisinden üretileceğini belirler. Dengesiz veride accuracy seçmek, azınlık sınıfını yok sayan bir checkpoint’i seçer.',
    },
    problem_type: {
      what: 'Tek etiketli (sınıflar üzerinde softmax) veya çok etiketli (sınıf başına bağımsız sigmoid).',
      effect:
        'Kayıp fonksiyonunu ve çıktının anlamını değiştirir. Tek etiketli, olasılıkların toplamını bire zorlar; çok etiketli sıfır veya birden fazla sınıfın tetiklenmesine izin verir.',
    },
  },
  training: {
    noCompatibleDataset:
      'Bu projede bu şablonun kabul ettiği formatta hazır veri seti yok. Kabul edilenler: {{formats}}',
    title: 'Eğitimler',
    subtitle: 'Şablonlar versiyonludur; yalnızca parametreleri doldurursunuz',
    start: 'Eğitim başlat',
    newRun: 'Yeni eğitim',
    jobName: 'Eğitim adı',
    template: 'Şablon',
    templates: 'Şablonlar',
    baseModel: 'Taban model',
    verifiedOnly: 'Yalnızca doğrulanmış modeller',
    initFrom: 'Önceki bir versiyondan başla',
    initFromHint:
      'Seçilirse eğitim, o versiyonun ağırlıklarıyla başlar (SFT -> DPO). Bu bir DEVAM değildir: optimizer sıfırdan kurulur ve adım sayacı 0\u2019dan başlar. Boş bırakılırsa taban modelden başlanır.',
    initFromNone: 'Taban modelden başla',
    datasetVersion: 'Veri seti versiyonu',
    modelName: 'Üretilecek model adı',
    modelNameHint: 'Boş bırakılırsa model versiyonu oluşturulmaz.',
    priority: 'Kuyruk önceliği',
    priorityHint: '1–1000; küçük değer daha acildir. Varsayılan 100.',
    priorityInvalid: '1 ile 1000 arasında bir tam sayı girin.',
    config: 'Konfigürasyon',
    notStarted: 'Bu iş henüz başlamadı; koşu verisi yok.',
    report: 'Rapor',
    reportTitle: 'Koşu raporu',
    reportHint:
      'Beş sekmeye dağılmış bilgiyi tek parçada toplar ve sayılardan çıkarılan uyarıları yazar. Yeni bir sayı üretmez; ölçülmemiş alan "ölçülmedi" der.',
    reportDownload: 'Markdown indir',
    resources: 'Kaynak tüketimi',
    totalTokens: 'Toplam token',
    totalTokensHint: 'Ortalama hızdan türetilmiş tahmin',
    totalFlops: 'Toplam FLOP',
    gpuHours: 'GPU-saat',
    energy: 'Enerji',
    energyNotMeasured: 'Ölçülmedi',
    energyPowerNotReported:
      'Donanım güç ölçümü bildirmiyor (Apple MPS ve güç sayacı sunmayan bazı NVIDIA kartları).',
    energyRunInProgress: 'Koşu sürüyor; toplam enerji koşu bitince hesaplanır.',
    energyTelemetryExceedsRun:
      'Güç telemetrisi koşu süresini aşıyor; koşuya ait kısmı ayrılamadığı için toplam iddia edilmiyor.',
    energyPartialCoverage:
      'Telemetri koşunun yalnızca %{{percent}} kadarını kapsıyor; toplam enerji iddia edilmiyor.',
    energyNoWindow: 'Kesintisiz ölçüm penceresi yok.',
    carbon: 'Karbon',
    carbonHint: '{{region}} şebekesi, {{intensity}} g/kWh ({{year}} yıllık ortalama)',
    advanced: 'Gelişmiş ayarlar',
    preflight: 'Ön-uçuş kontrolü',
    preflightOk: 'Kontroller başarılı. Eğitim kuyruğa alınabilir.',
    preflightBlocked: 'Kuyruğa alınamaz',
    estimatedVram: 'Tahmini VRAM',
    hostRamEstimate: 'Tahmini host RAM (Unsloth): {{value}}',
    hostRamEstimateHint:
      'Unsloth katman sınırlarını GPU yerine host RAM’de tutar; uzun bağlamda sınır host RAM’dir.',
    capacity: 'Kapasite',
    vramBreakdown: 'VRAM dağılımı',
    vramZone: { green: 'Güvenli', yellow: 'Sınırda', red: 'Kapasiteyi aşıyor' },
    vramMethod: { analytic: 'analitik tahmin', calibrated: 'ölçümle kalibre edilmiş' },
    suggestions: 'Öneriler',
    applySuggestion: 'Uygula',
    estimatedSteps: 'Tahmini adım sayısı',
    tokenization: {
      title: 'Tokenizasyon ve label mask önizlemesi',
      description:
        'Eğitim başlamadan önce uygulanan chat template’i, token’ları ve loss’a dahil edilen bölümleri kontrol edin.',
      generate: 'Önizlemeyi oluştur',
      regenerate: 'Yeniden oluştur',
      approve: 'Önizlemeyi onayla',
      approved: 'Önizleme onaylandı',
      approveRequired: 'Bu şablonda önizleme onaylanmadan eğitim başlatılamaz.',
      renderedText: 'Uygulanmış template',
      tokens: 'Token’lar',
      inLoss: 'Loss’a dahil',
      notInLoss: 'Maskeli (loss dışı)',
      special: 'Özel token',
      tokenCount: 'Token sayısı',
      lossTokens: 'Loss token sayısı',
      lossRatio: 'Loss oranı',
      truncated: 'Kesilecek',
      padToken: 'pad_token',
      eosToken: 'eos_token',
      bosToken: 'bos_token',
      paddingSide: 'padding_side',
      lengthDistribution: 'Token uzunluğu dağılımı',
      overLimit: 'max_seq_length üzerinde',
      noLossRows:
        'İncelenen {{sampled}} satırın {{rows}} tanesinde (%{{percent}}) cevap {{max}} token sınırında tamamen kesiliyor: istem bu sınırı dolduruyor ve öğrenilecek tek token kalmıyor. Bu satırlar eğitimden çıkarılır.',
      noLossBlocked:
        'Satırların yarısından fazlası öğrenilemez durumda; bu ayarla eğitim başlatılamaz. Azami dizi uzunluğunu artırın ya da istemi uzatan alanı (ör. input) veri setinin eşlemesinden çıkarın.',
      sample: '{{index}}. örnek',
      warnings: {
        preference_pair_preview:
          'Gösterilen dizi: istem + seçilen yanıt. Reddedilen yanıt ({{rejected_tokens}} token) aynı istem maskesiyle ayrıca tokenize edilir. İstem her zaman maskelidir.',
        missing_rejected: 'Bu satırda “rejected” alanı boş; tercih çifti eksik.',
        pad_token_defaulted:
          'Tokenizer’da pad_token yok; eos_token ({{eos}}) pad olarak kullanılacak.',
        empty_content:
          'Bu satırdan metin çıkarılamadı; mesaj içeriği boş. Veri setinin alan adları seçilen formatla uyuşmuyor olabilir.',
        no_loss_tokens:
          'Bu örnekte loss’a giren hiçbir token yok. max_seq_length çok kısa ya da şablon uyumsuz olabilir.',
        sample_truncated: 'Örnek {{tokens}} token; max_seq_length ({{max}}) sonrası kesilecek.',
        all_tokens_in_loss:
          'Devam eğitiminde sohbet şablonu yoktur: TÜM token’lar loss’a girer, maskeleme uygulanmaz.',
        packing_enabled:
          '`packing` açık: eğitimde belgeler birleştirilip {{max}} token’lık bloklara bölünür. Aşağıdaki uzunluklar BELGE başınadır, blok başına değil; kesilme uyarıları bu nedenle geçerli olmayabilir.',
        empty_content_samples:
          'Gösterilen {{shown}} örneğin {{empty}} tanesinde metin yok. Veri seti formatı ile şablonun beklediği alanlar uyuşmuyor olabilir.',
        uniform_token_length:
          'Tüm örneklerin uzunluğu aynı ({{tokens}} token). Doğal metinde bu beklenmez; içerik gelmiyor olabilir.',
        many_truncated_samples:
          'Örneklerin {{percent}} kadarı max_seq_length ({{max}}) üzerinde ve kesilecek.',
      },
    },
    paramHelp: {
      toggle: 'ne işe yarar',
      effect: 'Etkisi',
    },
    runPreview: {
      title: 'Arkada gerçekte ne çalışıyor',
      description:
        'Aşağıdaki JSON, eğitim konteynerinin aldığı dosyanın kendisidir. Gerçek çalıştırmayla aynı sunucu kodundan üretilir — örnek değildir.',
      empty: 'Konfigürasyonu görmek için bir şablon seçin.',
      container: 'Konteyner',
      environment: 'Ortam',
      image: 'Image',
      entrypoint: 'Giriş noktası',
      queue: 'Kuyruk',
      user: 'Çalışan kullanıcı',
      mounts: 'Bağlamalar',
      exitCodes: 'Çıkış kodları',
      secretsHidden:
        'Sır değerleri gösterilmez. Burada yalnızca değişkenin adı ve nereden geldiği yer alır.',
      hidden: 'gizli',
    },
    vramParts: {
      model_weights_mb: 'Ağırlıklar',
      activations_mb: 'Aktivasyon',
      optimizer_state_mb: 'Optimizer',
      gradients_mb: 'Gradyan',
      lora_params_mb: 'LoRA',
      overhead_mb: 'Ek yük',
    },
    submit: 'Kuyruğa al',
    queued: 'Eğitim kuyruğa alındı.',
    queuePosition: 'Kuyruk sırası',
    statuses: {
      queued: 'Kuyrukta',
      preparing: 'Hazırlanıyor',
      running: 'Çalışıyor',
      completed: 'Tamamlandı',
      failed: 'Başarısız',
      cancelled: 'İptal edildi',
      orphaned: 'Bağlantı koptu',
    },
    stages: {
      queued: 'Kuyrukta',
      waiting_for_memory: 'Bellek bekliyor',
      loading_model: 'Model yükleniyor',
      tokenizing: 'Tokenize ediliyor',
      preprocessing: 'Ön işleme',
      training: 'Eğitiliyor',
      evaluating: 'Değerlendiriliyor',
      saving: 'Kaydediliyor',
      done: 'Tamamlandı',
    },
    errorCodes: {
      oom: 'GPU belleği yetersiz (OOM)',
      host_oom: 'Host RAM’i yetersiz (OOMKilled)',
      data_error: 'Veri hatası',
      non_finite_loss: 'Kayıp NaN (eğitim bozuldu)',
      runtime: 'Çalışma zamanı hatası',
      validation: 'Doğrulama hatası',
      cancelled: 'İptal edildi',
      orphaned: 'Worker bağlantısı koptu',
      infrastructure: 'Altyapı hatası',
      post_processing: 'Eğitim sonrası işlem hatası',
      disk_full: 'Disk doldu (koşu sırasında durduruldu)',
    },
    progress: 'İlerleme',
    step: 'Adım',
    epoch: 'Epoch',
    eta: 'Tahmini kalan süre',
    throughput: 'İşlem hızı',
    tokensPerSec: 'token/sn',
    samplesPerSec: 'örnek/sn',
    audioSecondsPerSec: 'ses-sn/sn',
    metrics: 'Metrikler',
    loss: 'Loss',
    learningRate: 'Öğrenme oranı',
    logs: 'Loglar',
    logLevel: 'Seviye',
    logSearch: 'Log içinde ara',
    autoScroll: 'Otomatik kaydırma',
    events: 'Zaman çizelgesi',
    checkpoints: 'Checkpoint’ler',
    checkpointStep: 'Adım',
    checkpointBest: 'En iyi',
    checkpointProtected: 'Korumalı',
    protect: 'Korumaya al',
    unprotect: 'Korumayı kaldır',
    deleteCheckpoint: 'Checkpoint sil',
    deleteCheckpointWarning: 'Silmek için "step-{{step}}" yazın.',
    checkpointDeleteConsequence:
      'Ağırlıklar nesne deposundan kalıcı olarak silinir; bu adımdan devam edilemez ve bu adımdan versiyon oluşturulamaz.',
    checkpointDeleteProtectedHint:
      'Bu checkpoint korumalı: sunucu silmeyi reddeder. Önce korumayı kaldırın.',
    checkpointDeleteBestHint:
      'Bu, koşunun en iyi checkpoint’i: bu koşudan versiyon oluşturma ve değerlendirme bunu kullanır. Yine de bilinçli olarak silebilirsiniz (örneğin versiyonunu arşivledikten sonra); sildikten sonra bu koşudan yeni versiyon oluşturulamaz.',
    checkpointDeleteBestForce: 'Yine de sil',
    checkpointDeleteInUse:
      'Bu checkpoint şu model versiyonlarının ağırlıkları: {{versions}}. Silinirse bu versiyonlar değerlendirilemez ve dışa aktarılamaz.',
    checkpointDeleted: 'step-{{step}} silindi',
    checkpointDeleteRefused: 'step-{{step}} silinemedi',
    checkpointProtectedToast: 'step-{{step}} korumaya alındı',
    checkpointUnprotectedToast: 'step-{{step}} korumadan çıkarıldı',
    checkpointProtectFailed: 'step-{{step}} koruması değiştirilemedi',
    cancel: 'Eğitimi iptal et',
    cancelWarning:
      'İptal isteği gönderilecek. Konteyner mevcut adımı bitirir, checkpoint yazar ve temiz çıkar.',
    cancelReason: 'İptal gerekçesi',
    cancelled: 'İptal isteği gönderildi.',
    deleteRun: 'Eğitimi sil',
    deleteRunWarning:
      'Eğitim kalıcı olarak silinir: koşuları, metrikleri, logları, checkpoint’leri ve depodaki dosyaları. Veri seti kalır. Model versiyonu üretmiş ya da checkpoint’i değerlendirilmiş bir eğitim silinemez.',
    runDeleted: 'Eğitim silindi.',
    resume: 'Checkpoint’ten devam et',
    resumeFrom: 'Devam edilecek checkpoint',
    resumed: 'Devam eğitimi kuyruğa alındı.',
    resumeSuggestion:
      'Bu eğitimin worker bağlantısı koptu. Son checkpoint’ten devam edebilirsiniz.',
    autoDownscaled: 'Otomatik düşürme uygulandı',
    autoDownscaledHint: 'OOM sonrası konfigürasyon düşürülüp bir kez yeniden kuyruğa alındı.',
    instructionGuard: {
      droppedTitle: 'Talimat izleme tabanın altına düştü',
      stoppedTitle: 'Talimat izleme koruması eğitimi durdurdu',
      body: 'Adım {{step}}: {{latest}}/{{total}} sınama geçti; taban model {{baseline}}/{{total}}, eşik {{floor}}.',
      restored:
        'Bu adımın checkpoint’i kaydedilmedi; korumayı geçen son durum (adım {{step}}) geri yüklendi ve o adımın checkpoint’i kullanılır.',
      noGoodCheckpoint:
        'Korumayı geçen bir checkpoint yoktu; elde bir model kalsın diye bu adım kaydedildi. Talimatlara uymadığını bilerek kullanın.',
      advice:
        'Model dil ve biçim talimatlarına uymayı unutuyor. Daha az epoch, korunacak talimatları içeren bir karışım ya da korumanın `stop` kipini deneyin.',
      guide: 'Kılavuzda nasıl önlenir',
    },
    overfit: {
      title: 'Aşırı öğrenme işareti',
      body: 'Doğrulama kaybı en iyi değerinden ({{best}}, adım {{bestStep}}) sonra art arda {{count}} değerlendirmede iyileşmedi; şu an {{latest}} (adım {{latestStep}}). Aynı sürede eğitim kaybı {{trainBefore}} → {{trainNow}} düştü. Model eğitim örneklerini ezberliyor olabilir: bildiği sorularda iyileşiyor, görmediklerinde iyileşmiyor.',
      advice:
        'Versiyonu adım {{bestStep}} civarındaki kontrol noktasından oluşturun. Sonraki eğitimde epoch sayısını azaltın ya da erken durdurmayı açın.',
      earlyStopOn:
        'Erken durdurma açık: sabır dolunca eğitim kendiliğinden durur ve en iyi model yüklenir.',
      guide: 'Kılavuz: aşırı öğrenme',
    },
    samples: 'Üretim örnekleri',
    samplesEmpty: 'Bu çalıştırmada üretim örneği yok.',
    samplePrompt: 'İstem',
    sampleOutput: 'Çıktı',
    repro: 'Reprodüksiyon paketi',
    reproDownload: 'Paketi indir',
    reproHint: 'Git commit, kütüphane sürümleri, config, seed, veri hash’leri ve ölçümler.',
    compare: 'Karşılaştır',
    compareTitle: 'Deney karşılaştırma',
    compareHint: 'En fazla 5 çalıştırma seçebilirsiniz.',
    compareSelect: 'Karşılaştırmaya ekle',
    compareParams: 'Parametre farkları',
    compareMetrics: 'Metrik eğrileri',
    compareSamples: 'Üretim örnekleri',
    compareDifferent: 'Farklı',
    compareSame: 'Aynı',
    differentSplitWarning:
      'Seçilen çalıştırmalar farklı veri seti veya split kullanıyor; metrikler doğrudan karşılaştırılamaz.',
    emptyTitle: 'Henüz eğitim yok',
    emptyBody: 'Bir veri seti ve taban model seçerek ilk eğitiminizi başlatın.',
    peakVram: 'Tepe VRAM',
    peakMemory: 'Tepe bellek',
    currentMemory: 'şu an {{value}}',
    peakMemoryKinds: {
      process_rss: 'Süreç RSS’i (Apple Silicon; VRAM değil)',
      process_unified: 'Eğitim sürecinin bildirimi (ayırıcı + RSS, birleşik bellek)',
      process_allocator: 'Eğitim sürecinin bildirimi (torch ayırıcısı)',
      unified_device_delta: 'Sistem belleğindeki artış (birleşik bellek; başka işler dahil)',
      gpu_memory: 'VRAM artışı (iş öncesine göre, NVML)',
      gpu_memory_total: 'Toplam VRAM kullanımı (NVML; iş öncesi ölçülemedi)',
      unknown: 'Ölçüm kaynağı bilinmiyor',
    },
    peakHostRam: 'Tepe host RAM: {{value}}',
    avgUtilization: 'Ortalama GPU kullanımı',
    duration: 'Süre',
    seed: 'Seed',
    mlflowRun: 'MLflow run',
    hostRam: 'Sistem RAM',
    vramTimeSeries: 'VRAM kullanımı (zaman serisi)',
  },

  registry: {
    title: 'Registry',
    subtitle: 'Proje genelindeki model versiyonları ve promote durumları',
    filterStatus: 'Durum',
    includeMock: 'DEMO versiyonları göster',
    promotedOnly: 'Yalnızca yayındakiler',
    noPromoted: 'Bu projede yayında model versiyonu yok.',
    emptyTitle: 'Registry boş',
    emptyBody: 'Tamamlanmış bir eğitimden model versiyonu oluşturun.',
    goldGate: 'Gold set kapısı',
  },

  models: {
    archive: {
      action: 'Arşivle',
      title: '{{name}} arşivlensin mi?',
      description:
        'Arşivlenen versiyon listelerde “arşivlendi” olarak kalır; değerlendirme, yükseltme ve oturum seçeneklerinde sunulmaz. Ağırlıklar ve ölçümler silinmez; versiyonu istediğinizde taslağa geri alabilirsiniz.',
      confirm: 'Arşivle',
      promotedWarning:
        'Bu versiyon şu an yükseltilmiş (canlı) versiyon. Arşivlenirse modelin yükseltilmiş versiyonu kalmaz.',
      done: 'Versiyon arşivlendi',
      restore: 'Arşivden çıkar',
      restored: 'Versiyon taslağa geri alındı',
    },
    delete: {
      action: 'Sil',
      title: '{{name}} silinsin mi?',
      description:
        'Versiyon kaydı ve model kartı kalıcı olarak silinir; geri alınamaz. Ağırlıklar kalır: eğitimin checkpoint’ine aittir ve eğitim silinince gider; eğitim de versiyonu kalmayınca silinebilir. Yayında olan, dışa aktarılmış ya da değerlendirilmiş bir versiyon ile eğitimlerin, bir RAG indeksinin ya da bir onay isteğinin kullandığı versiyon silinmez. Silinen versiyonun numarası yeniden verilmez.',
      done: 'Versiyon silindi',
    },
    title: 'Modeller',
    subtitle: 'İnce ayarlı modelleriniz ve versiyonları',
    create: 'Model oluştur',
    name: 'Model adı',
    baseModel: 'Taban model',
    taskType: 'Görev tipi',
    versions: 'Versiyonlar',
    version: 'Versiyon',
    createVersion: 'Versiyon oluştur',
    sourceRun: 'Kaynak çalıştırma',
    sourceCheckpoint: 'Kaynak checkpoint',
    statuses: {
      draft: 'Taslak',
      validated: 'Doğrulandı',
      promoted: 'Yayında',
      archived: 'Arşivlendi',
    },
    changeStatus: 'Durum değiştir',
    promote: 'Promote et',
    promoteGate: 'Promote kapısı',
    promoteAllowed: 'Promote edilebilir',
    promoteBlocked: 'Promote engellendi',
    overrideReason: 'Geçersiz kılma gerekçesi',
    overrideHint: 'Gerekçe denetim kaydına işlenir.',
    overrideRequired: 'Devam etmek için gerekçe yazmalısınız.',
    metrics: 'Metrikler',
    lineage: 'Köken',
    card: 'Model kartı',
    files: 'Dosyalar',
    filePath: 'Yol',
    fileSize: 'Boyut',
    fileHash: 'SHA256',
    downloadCommand: 'İndirme komutu',
    largeFileWarning: 'Bu dosya 2 GB’dan büyük; indirme uzun sürebilir.',
    licenseMissing: 'Taban modelin lisans bilgisi eksik.',
    license: 'Lisans',
    emptyTitle: 'Henüz model yok',
    emptyBody: 'Tamamlanmış bir eğitimden model versiyonu oluşturun.',
    mockCannotPromote: 'DEMO versiyonlar promote edilemez.',
    versionCount_one: '{{count}} versiyon',
    versionCount_other: '{{count}} versiyon',
    showAllVersions: 'Tüm versiyonlar ({{count}})',
    hideAllVersions: 'Yalnızca son versiyon',
    promoteNeedsReason: 'Gerekçeyle promote edilebilir',
    gateGaps: {
      datasheet: 'Veri seti datasheet’inde yanıtsız sorular',
      declarations: 'Model beyanlarında yanıtsız sorular',
      datasheetQuestions: {
        purpose: 'Amaç',
        creators: 'Oluşturan',
        instances: 'Bir örneğin neyi temsil ettiği',
        sampling: 'Örnekleme',
        sensitive_content: 'Kişisel ya da hassas içerik',
        known_gaps: 'Bilinen eksikler',
        collection_process: 'Toplama süreci',
        consent: 'Rıza ya da hukuki dayanak',
        collection_period: 'Toplama dönemi',
        cleaning: 'Temizleme ve filtreleme adımları',
        labeling: 'Etiketlerin nasıl üretildiği',
        intended_uses: 'Uygun kullanımlar',
        unsuitable_uses: 'Uygun olmayan kullanımlar',
        maintainer: 'Bakım sorumlusu',
      },
      declarationQuestions: {
        intended_use: 'Amaçlanan kullanım',
        acceptable_use_policy: 'Kabul edilebilir kullanım politikası',
        known_limitations: 'Bilinen sınırlar',
        contact: 'İletişim',
      },
      items: {
        base_model_license: 'Taban modelin lisansı kayıtlı değil',
        base_model_param_count: 'Taban modelin parametre sayısı kayıtlı değil',
        dataset_license: 'Veri setinin lisansı kayıtlı değil',
        dataset_leakage_scan: 'Veri setinde train/eval sızıntı taraması yapılmamış',
        training_data: 'Eğitim verisinin kaydı yok',
        training_job: 'Kaynak eğitim işi yok',
        run_duration_seconds: 'Eğitim süresi kayıtlı değil',
        run_energy: 'Eğitimin enerji tüketimi ölçülmemiş',
        evaluation_evidence_complete: 'Kanıt satırı tam olan bir değerlendirme yok',
      },
      unknown: 'Eksik madde ({{code}})',
      open: {
        datasheet: 'Datasheet’i doldur',
        declarations: 'Beyanları doldur',
        dataset: 'Veri setini aç',
        run: 'Koşu raporunu aç',
        evaluate: 'Değerlendir',
      },
    },
  },

  exports: {
    title: 'Dışa Aktarımlar',
    subtitle: 'Üretim servisi yoktur; model dışa aktarılır ve indirilir',
    create: 'Dışa aktarım başlat',
    target: 'Hedef',
    targets: {
      'adapter-only': 'Yalnızca adapter',
      'merged-safetensors': 'Birleştirilmiş safetensors',
      gguf: 'GGUF (llama.cpp)',
      'vllm-ready': 'vLLM’e hazır',
      'ollama-modelfile': 'Ollama Modelfile',
      'huggingface-hub': 'Hugging Face Hub',
      'bundle-zip': 'Paketli arşiv (zip)',
    },
    targetDescriptions: {
      'adapter-only': 'LoRA ağırlıkları, adapter_config.json ve README.',
      'merged-safetensors':
        'merge_and_unload() ile birleştirilmiş model; tokenizer, config.json ve generation_config.json eksiksiz.',
      gguf: 'convert_hf_to_gguf.py ve quantize. Her quantization ayrı bir çıktıdır.',
      'vllm-ready': 'Birleştirilmiş Hugging Face biçimi ve vLLM ile yüklenebilirlik doğrulaması.',
      'ollama-modelfile': 'GGUF ile birlikte üretilen Modelfile (GGUF hedefine bağlı).',
      'bundle-zip':
        'Ağırlıklar, model kartı, metrikler ve sha256 listesi tek bir zip içinde. Adapter, causal LM ya da GPU gerektirmez: her şablonun çıktısı için çalışır.',
    },
    publish: {
      confirmPrivate:
        '{{repo}} deposuna ÖZEL olarak yüklenecek. Ağırlıklar ve model kartı makinenizden dışarı çıkar.',
      confirmPublic: '{{repo}} deposuna HERKESE AÇIK yüklenecek. Bu işlem geri alınamaz.',
      title: 'Hugging Face Hub’a yayınla',
      description:
        'Ağırlıkları ve model card’ı bir Hub deposuna yükler. Makinenizden dışarıya çıkan tek export budur.',
      repoId: 'Depo',
      repoIdHint: 'kullanıcı-adı/model-adı biçimindedir. Yoksa oluşturulur.',
      repoIdInvalid: 'kullanıcı-adı/model-adı biçimini kullanın.',
      source: 'Ne yüklenecek',
      sourceHint: 'Yalnızca daha önce dışa aktardığınız biçimler yayınlanabilir.',
      sources: {
        adapter: 'LoRA adapter (checkpoint’ten)',
        merged: 'Birleştirilmiş tam model',
        gguf: 'GGUF dosyaları',
      },
      visibility: 'Görünürlük',
      private: 'Özel',
      public: 'Herkese açık',
      publicWarningTitle: 'Bu geri alınamaz',
      publicWarning:
        'Herkes bu ağırlıkları indirebilecek. Depoyu sonradan silmek, daha önce indirilmiş, önbelleklenmiş veya indekslenmiş kopyaları geri getirmez.',
      commitMessage: 'Commit mesajı',
      createPr: 'Doğrudan commit yerine pull request aç',
      createPrHint: 'Depo sizin değilse veya önce inceleme istiyorsanız kullanışlıdır.',
      included: 'Yüklenecekler',
      includedWeights: 'Seçilen ağırlıklar',
      includedCard: 'README.md — üretilen model card',
      includedLicense: 'Taban model lisansı ve koşulları',
      blocked: 'Yayınlanamaz',
      ready: 'Yayına hazır',
      submit: 'Özel olarak yayınla',
      submitPublic: 'Herkese açık yayınla',
      queued: 'Yayınlama kuyruğa alındı.',
      openRepo: 'Hugging Face’te aç',
    },
    quantizations: 'Quantization seçenekleri',
    statuses: {
      queued: 'Kuyrukta',
      preparing: 'Hazırlanıyor',
      running: 'Çalışıyor',
      completed: 'Tamamlandı',
      failed: 'Başarısız',
      cancelled: 'İptal edildi',
    },
    requiresGpu: 'GPU kuyruğunu kullanır',
    unavailableHere: 'bu kurulumda yok',
    toolVersions: 'Kullanılan araçlar',
    artifacts: 'Çıktılar',
    logTail: 'Son loglar',
    started: 'Dışa aktarım kuyruğa alındı.',
    cancelled: 'İptal isteği gönderildi.',
    emptyTitle: 'Henüz dışa aktarım yok',
    emptyBody: 'Bir model versiyonu seçip dışa aktarım başlatın.',
    duration: 'Süre',
    baseLicense: 'Taban model lisansı',
    detailOf: 'Dışa aktarım ayrıntısı',
    copyLink: 'Bağlantıyı kopyala',
    linkCopied: 'Bağlantı kopyalandı',
    closeDetail: 'Ayrıntıyı kapat',
    source: 'Kaynak',
    sourceBaseModel: 'Taban model (eğitimsiz)',
    publishGguf: {
      button: 'Hugging Face’e yayınla',
      description:
        'GGUF serisini, lisans dosyalarını, imatrix’i, kalite raporunu, model kartını ve SHA256SUMS’ı bir Hub deposuna yükler.',
      repoHint: 'kullanıcı/model-adı biçiminde; örnek: kullanıcı/{{example}}. Yoksa oluşturulur.',
      gated: 'Erişim kapısı (gated)',
      gatedHint:
        'İndirenler önce model kartındaki koşulları kabul eder. Bazı lisanslar kısıtların bağlayıcı biçimde aktarılmasını ister.',
      card: 'Model kartı (README.md)',
      cardHint:
        'Taslak dosya tablosunu, ölçümü ve kullanımı yazar. Lisansın istediği bildirimleri ve adlandırma kurallarını siz tamamlayın; “Before publishing” notunu silin.',
      redraft: 'Taslağı bu depo adıyla yeniden oluştur',
      streamed:
        'Dosyalar sunucuda tek tek indirilip yüklenir ve silinir; seri onlarca GB olsa da disk ikinci bir kopya kadar dolmaz.',
      append: 'Var olan depoya ekle (parça parça seri)',
      appendHint:
        'Bu parçanın dosyalarını deponun içindekilere ekler. Sağlama toplamı listesi ve kalite raporu birleştirilir; başka bir metinle ölçülmüş bir parça reddedilir. Kartı yeniden taslaklayın ki depodaki bütün dosyaları listelesin.',
    },
    baseGguf: {
      button: 'Taban modelden GGUF',
      title: 'Taban modeli GGUF’a çevir',
      description:
        'Katalogdaki bir dil modelini eğitmeden GGUF serisine çevirir. Her tür ayrı dosya olarak kaydedilir; istenirse önem matrisi (imatrix) ile ve kalite ölçümüyle.',
      noProject: 'Önce üst çubuktan bir proje seçin: iş ve veri setleri o projeden.',
      model: 'Taban model',
      outtype: 'Ara dosya türü',
      outtypeHint: 'Modelin kendi hassasiyeti; çoğu açık model BF16 yayınlanır.',
      prefix: 'Dosya adı öneki',
      prefixHint: 'Boş bırakılırsa depo adı kullanılır. Dosyalar: <önek>-Q4_K_M.gguf',
      types: 'Türler',
      presets: { recommended: 'Önerilen', full: 'Tam seri' },
      needsImatrix:
        '{{types}} önem matrisi olmadan üretilemez: aşağıda kalibrasyon veri setini açın ya da bu türleri çıkarın.',
      dataset: 'Veri seti',
      version: 'Versiyon (hazır)',
      field: 'Metin alanı',
      split: 'Bölüm (split)',
      allSplits: 'Tümü',
      chunks: 'Parça sayısı',
      chunksHint: 'Her parça “bağlam” kadar token.',
      context: 'Bağlam (token)',
      imatrix: {
        enable: 'Önem matrisi (imatrix) hesapla',
        hint: 'Kalibrasyon metni düşük bitli türlerin kalitesini artırır; IQ1/IQ2 onsuz üretilemez. Q8_0 üzerinde hesaplanır.',
      },
      evaluation: {
        enable: 'Kaliteyi ölç (KLD, perplexity)',
        hint: 'Her tür, bu metinde referans dosyaya karşı ölçülür. Kalibrasyon metninden farklı bir metin seçin.',
      },
      sameText:
        'Kalibrasyon ve değerlendirme aynı metni kullanıyor; ölçüm iyimser çıkar. Farklı bir veri seti ya da bölüm seçin.',
      compare: {
        title: 'Başka GGUF dosyalarıyla karşılaştır',
        hint: 'İsteğe bağlı, en fazla {{max}} dosya, her satıra bir tane: sahip/depo/depodaki/yol.gguf ya da dosyanın Hugging Face adresi. Her dosya indirilir, aynı değerlendirme metninde bu referansa göre ölçülür ve silinir; yayımlanmaz.',
        invalid: 'Bir depodaki GGUF dosyası değil: {{lines}}',
        tooMany: 'En fazla {{max}} dosya karşılaştırılabilir.',
      },
      series: {
        keep: 'Dönüşümü sonraki parça için sakla',
        keepHint:
          'Bütün serisi diske bir seferde sığmayan bir model için: her dışa aktarımda bir ya da iki tür üretin. Dönüştürülmüş referans, önem matrisi ve referans ölçümü model önbelleğinde kalır; bu modelin sonraki dışa aktarımı yalnızca kendi türlerini üretir.',
        release: 'Son parça: bitince saklanan dosyaları sil',
      },
      start_one: '{{count}} türü başlat',
      start_other: '{{count}} türü başlat',
      started: 'GGUF dönüşümü kuyruğa alındı.',
    },
    quality: {
      title: 'Kalite ölçümü',
      evaluation:
        'Referans {{reference}} (PPL {{ppl}}); {{chunks}} parça × {{tokens}} token, {{rows}} satır, metin özeti {{hash}}.',
      imatrix:
        'imatrix: {{chunks}} parça × {{tokens}} token, {{rows}} satır, {{on}} üzerinde; metin özeti {{hash}}.',
      notMeasured: 'Kalite ölçümü istenmedi; tabloda yalnızca boyutlar var.',
      type: 'Tür',
      kldMean: 'KLD (ort.)',
      kldP99: 'KLD %99',
      sameTop: 'Aynı token',
      ppl: 'PPL',
      compared: 'Aynı metindeki diğer GGUF dosyaları',
      comparedHint:
        'Aynı değerlendirme metninde bu referansa göre ölçüldü ve silindi; yayımlanmazlar.',
      file: 'Dosya',
      pplRatio: 'PPL / referans',
      referenceGap:
        'Bu metinde kaydedilen referans, perplexity değerini {{ppl}} yerine {{stored}} veriyor (%{{gap}}). Model, metindeki gerçek sonraki token’a çoğu zaman çok düşük bir olasılık verdi; llama.cpp bu olasılıkları bir taban değerle saklar. KLD ve aynı token oranı, modelin olasılık dışı bulduğu bir metni anlatır: bunları yalnızca aynı metinde ölçülmüş dosyalarla karşılaştırın. PPL oranı, referans geçişine göre hesaplanır.',
    },
  },

  demo: {
    badge: {
      title: 'Demo:',
      body: "örnek verilerle Akort'un bir kaydı. Burada hiçbir şey çalışmaz.",
    },
    tour: {
      label: 'Rehberli tur',
      start: 'Turu başlat',
      progress: 'Adım {{step}} / {{total}}',
      readGuide: 'Kılavuzda devamını okuyun',
      install: "Akort'u kurun",
      close: 'Kapat',
      back: 'Geri',
      next: 'İleri',
      done: 'Bitir',
      dashboard: {
        title: 'Platform tek bakışta',
        body: "Gösterge paneli projeleri, çalışan ya da sırada bekleyen işleri ve makinenin şu an ne kadar boş olduğunu gösterir. Bu ekranlar örnek verilerle çalışan Akort'tan kaydedildi; iş başlatacak bir düğme yalnızca ne yapacağını anlatır.",
      },
      datasets: {
        title: 'Veri setleri',
        body: "Bir dosya yükleyin ya da Hugging Face veya Kaggle'dan içe aktarın. Akort her versiyonu doğrular, eğitim, doğrulama ve test bölümlerine ayırır; bir test satırı eğitimde de varsa uyarır.",
      },
      hardware: {
        title: 'Sığar mı?',
        body: 'Akort çalıştığı makineyi ölçer ve bir işin belleğini iş başlamadan tahmin eder. Bu kayıttaki gibi ölçemediğinde bunu açıkça söyler ve neyi varsaydığını gösterir. Aynı soruyu başka bir makine için sormak üzere donanım profillerinden birini seçin.',
      },
      training: {
        title: 'Eğitim başlatma',
        body: 'Bir şablon, bir veri seti versiyonu ve bir taban model seçip formu doldurun. Bellek kontrolü formu makineye göre denetler; iş sığmayacaksa neyi değiştirmeniz gerektiğini söyler.',
      },
      run: {
        title: 'Biten bir koşu',
        body: "Bir koşunun kayıp eğrileri, checkpoint'leri ve raporu işin kendisinden gelir. Her koşu veri seti versiyonunu, ayarlarını ve ortamını saklar; böylece yeniden üretilebilir.",
      },
      evaluation: {
        title: 'Modeli ölçün',
        body: "Değerlendirme bir modeli altın sette güven aralıklarıyla puanlar ve bir taban çizgisiyle karşılaştırır. Burada aynı log sınıflandırıcının iki gerçek koşusu aynı altın sette ölçülüyor: 3 epoch sonra 51 test kaydının %71'ini, 10 epoch sonra hepsini doğru biliyor.",
      },
      registry: {
        title: 'Versiyonlar ve onaylar',
        body: 'Eğitilen modeller aşamaları, model kartları ve soy bilgisiyle versiyonlara dönüşür. Bir versiyonu üretime almak ölçülmüş bir kapıyı ve ikinci bir kişinin onayını gerektirebilir.',
      },
      gguf: {
        title: 'Kalitesi ölçülmüş GGUF',
        body: "Dışa aktarım bir modeli GGUF'a çevirir ve her dosyayı orijinal ağırlıklara göre ölçer: sonraki token olasılıklarının ne kadar saptığını (KLD) ve aynı tokeni ne sıklıkla seçtiğini. Buradaki Muse Glimmer 1.5 30B dışa aktarımı gerçektir; aynı modelin iki başka yayınıyla yan yana ölçülmüştür.",
      },
      inference: {
        title: 'Modeli deneyin',
        body: 'Test oturumu bir modeli vLLM ya da llama.cpp ile OpenAI uyumlu bir uç noktanın arkasında sunar: sohbet, kapasite ölçümü ve oturuma karşı değerlendirme için.',
      },
      guide: {
        title: 'Kılavuz',
        body: "Her ekranın yerleşik kılavuzda Türkçe ve İngilizce bir bölümü var. Bunların hepsini kendi donanımınızda çalıştırmak için Akort'u kurun: tek bir komut hazır imajları indirir.",
      },
    },
  },

  questionnaire: {
    required: 'zorunlu',
    unanswered: 'yanıtsız',
    annexHint: 'Bu cevap uyum dosyasında Ek XI maddesine veri sağlar.',
    notApplicable: 'Uygulanmaz (gerekçesini yazın)',
    notApplicableReason: 'Neden uygulanmaz? Gerekçesiz "uygulanmaz" kabul edilmez.',
    answerPlaceholder: 'Cevabınız...',
    saved: 'Kaydedildi',
    saveFailed: 'Kaydedilemedi',
  },
  datasheet: {
    tab: 'Datasheet',
    measured: 'Ölçülen',
    measuredHint: 'Platformun kaydı; düzenlenemez.',
    declared: 'Beyan',
    incomplete: 'Datasheet eksik',
    incompleteHint:
      '{{count}} zorunlu soru yanıtsız. Bu veriyle eğitilen modellerin uyum dosyası tamamlanamaz.',
    notDeclared: 'beyan edilmedi',
    notScanned: 'taranmadı',
    notMeasured: 'ölçülmedi',
    notLabeledHere: 'platformda etiketlenmedi',
    golden: 'altın isabet',
    fact: {
      source: 'Köken',
      rows: 'Satır',
      license: 'Lisans',
      leakage: 'Sızıntı çifti',
      balance: 'Azınlık sınıf oranı',
      labeling: 'Etiketleme',
    },
  },
  dossier: {
    tab: 'Uyum dosyası',
    title: 'Teknik dosya (Ek XI)',
    complete: 'Dosya tam',
    completeHint: 'Kapsam içindeki her maddenin kanıtı var.',
    incomplete: 'Dosya eksik',
    incompleteHint:
      'Eksik maddeler: {{items}}. Terfi ve yayın bu maddeler tamamlanana kadar engellenir.',
    download: 'Markdown indir',
    downloadFailed: 'Dosya indirilemedi',
    gaps: 'Eksik',
    nist: 'NIST AI RMF eşlemesi',
    nistHint: 'Yalnızca kaynağından doğrulanabilen alt kategoriler.',
    subcategory: 'Alt kategori',
    topic: 'Konu',
    items: 'Maddeler',
    state: 'Durum',
    declarations: 'Model beyanları',
    promotion: 'Terfi kaydı',
    notPromoted: 'Henüz terfi edilmedi.',
    gateTitle: 'Uyum dosyası eksik',
    gateHint: 'Aşağıdaki maddeler tamamlanmadan terfi, yalnızca gerekçe yazılarak yapılabilir:',
    markdown: {
      heading: 'Teknik dosya - {{model}} v{{version}}',
      generated: 'Üretildi: {{at}} · Şema: `{{schema}}` · Durum: {{status}}',
      summary: 'Özet',
      annexItems: 'Ek XI maddeleri',
      reason: 'gerekçe',
    },
    status: {
      measured: 'ölçüldü',
      declared: 'beyan',
      derived: 'dayandırıldı',
      missing: 'eksik',
      out_of_scope: 'kapsam dışı',
    },
  },
  compare: {
    title: 'Fark gerçek mi?',
    hint: 'Her metrik aynı örnekler üzerinde referans koşuya göre değerlendirilir. Kazanan yalnızca örnek bazındaki (eşleştirilmiş) farkın %95 aralığı sıfırı içermediğinde söylenir; örnek bazında skoru olmayan metriklerde (ROUGE-L, WER, AUC…) güven aralıkları örtüşmediğinde.',
    pairedDifference: 'Δ {{difference}} [{{low}} – {{high}}]',
    pairedHint:
      'Aynı {{count}} örnek üzerinde örnek bazındaki farkın aralığı (%95, eşleştirilmiş bootstrap).',
    pairedUnavailable: {
      unsupported_metric:
        'Bu metriğin burada örnek bazında skoru yok; hüküm güven aralıklarının örtüşüp örtüşmediğine göre verildi.',
      no_sample_ids:
        'Tahmin satırlarında örnek kimliği yok, iki koşu eşleştirilemedi; hüküm aralıkların örtüşüp örtüşmediğine göre verildi.',
      different_samples:
        'İki koşu aynı örnekler üzerinde ölçülmemiş; hüküm aralıkların örtüşüp örtüşmediğine göre verildi.',
      missing_values:
        'Bazı örneklerde bu metriğin değeri yok (örneğin okunamayan bir judge cevabı); hüküm aralıkların örtüşüp örtüşmediğine göre verildi.',
      predictions_unavailable:
        'Bir tahmin dosyası okunamadı; hüküm aralıkların örtüşüp örtüşmediğine göre verildi.',
    },
    sameSplit: 'aynı bölünme',
    differentSplit: 'farklı bölünme',
    noCommonSuite: 'ortak set sürümü yok',
    notEvaluated: 'Şu koşular henüz değerlendirilmedi: {{names}}',
    noMetrics:
      'Karşılaştırılacak kanıt satırı yok. Koşuları aynı değerlendirme setinde değerlendirin.',
    baseline: 'referans',
    makeBaseline: 'Referans yap',
    intervals: '%95 aralıklar',
    noInterval: 'aralık yok',
    trainingMetricsHint:
      'Eğitim sırasında ölçülen değerler; güven aralığı TAŞIMAZLAR ve fark hakkında hüküm verilmez.',
    verdict: {
      baseline: 'referans',
      better: 'daha iyi',
      worse: 'daha kötü',
      indistinguishable: 'ayırt edilemiyor',
      not_comparable: 'karşılaştırılamaz',
      no_interval: 'aralık yok',
    },
  },
  views: {
    title: 'Görünümler',
    save: 'Görünümü kaydet',
    saved: 'Görünüm kaydedildi',
    saveFailed: 'Görünüm kaydedilemedi',
    delete: 'Görünümü sil',
    deleteFailed: 'Görünüm silinemedi',
    name: 'Görünüm adı',
    namePlaceholder: 'Örnek: başarısız SFT',
  },
  runDetail: {
    stoppedEarly:
      'Erken durdurmayla bitti (sabır {{patience}}); planlanan adımların hepsi gerekmedi.',
    savedModelStep:
      'Kaydedilen model: en iyi checkpoint (adım {{step}}); grafik her adımın kendi ölçümünü gösterir.',
    summary: 'Özet',
    more: 'Ayrıntılar',
    vram: 'VRAM tahmini',
    onTarget: 'tuttu',
    offTarget: 'saptı',
    energy: 'Enerji',
    notMeasured: 'ölçülmedi',
  },
  evidence: {
    tab: 'Kanıt',
    reproducibility: 'Tekrarlanabilirlik',
    verdict: {
      reproducible: 'Tekrarlanabilir',
      best_effort: 'En iyi çaba',
      not_reproducible: 'Tekrarlanamaz',
    },
    noEnvironment: 'Bu koşu, ortam parmak izi eklenmeden önce tamamlanmış.',
    image: 'İmaj',
    tagOnly: 'yalnızca etiket, değişmez kimlik yok',
    accelerator: 'Hızlandırıcı',
    mismatch: 'uyuşmuyor',
    commit: 'Commit',
    dirty: 'kirli ağaç',
    imageCommit: 'Eğitim imajı commit’i',
    modelRef: 'Taban model',
    unknown: 'bilinmiyor',
    preflightCalibration: 'Ön-uçuş kalibrasyonu',
    estimated: 'Tahmin',
    measuredPeak: 'Ölçülen tepe',
    deviation: 'Sapma',
    zoneShifted: 'Bölge kaydı: {{predicted}} tahmin edildi, {{measured}} ölçüldü.',
    hostRam: 'Host RAM (iş konteyneri)',
    hostRamValues: 'tahmin {{estimated}} · ölçülen tepe {{measured}}',
    hostRamDeviation: 'sapma {{deviation}}',
    libraryVersions: 'Kütüphane sürümleri',
    condition: {
      quantization: 'Nicemleme',
      optim: 'Optimizer',
      gradient_checkpointing: 'Gradyan checkpoint',
      seq_len: 'Dizi uzunluğu',
      batch_size: 'Batch',
    },
    level: '%{{level}}',
    unit: { ornek: 'örnek', sozce: 'sözce', sorgu: 'sorgu', puanlanan_ornek: 'puanlanan örnek' },
    ci: 'GA',
    denominator: 'Payda',
    method: 'Yöntem',
    suiteVersion: 'Set sürümü',
    suiteVersionHint:
      'Set yapılandırmasından hesaplanır. İki sonuç ancak aynı sürümde doğrudan karşılaştırılabilir.',
    splitHash: 'Split hash',
    rowCount: 'Veri seti satırları',
    measuredSplit: 'Ölçülen: {{split}} bölümü, {{count}} örnek',
    measuredSubset: 'Ölçülen: {{split}} bölümündeki {{total}} örnekten {{count}} (örnek sınırı)',
    incomplete: 'Eksik kanıt',
    incompleteCount: '{{count}} metrikte eksik kanıt',
    missingFields: 'Eksik alanlar',
    field: {
      value: 'değer',
      sample_count: 'örnek sayısı',
      unit: 'birim',
      denominator: 'payda',
      ci_method: 'güven aralığı yöntemi',
      ci: 'güven aralığı',
      split_hash: 'split hash',
      suite_version: 'set sürümü',
      source: 'kaynak',
    },
    source: {
      measured: 'ölçüldü',
      derived: 'türetildi',
      estimated: 'tahmin',
    },
  },
  evaluations: {
    judgeVerdict: {
      trusted: 'Yargıç geçerli',
      unverified: 'Yargıç tam doğrulanmadı',
      untrusted: 'Yargıç güvenilir değil',
    },
    judgeVerdictHint: {
      trusted: 'Bütün geçerlilik kontrolleri ölçüldü ve geçti.',
      unverified:
        'Hiçbir kontrol düşmedi, ama bazıları hiç ölçülmedi. "Ölçülmedi" ile "geçti" aynı şey değildir; aşağıdaki listede hangilerinin eksik olduğu yazılı.',
      untrusted:
        'En az bir geçerlilik kontrolü düştü. Bu puanları karşılaştırmada kullanmadan önce aşağıdaki gerekçeleri okuyun.',
    },
    judgeChecks: 'Geçerlilik kontrolleri',
    judgeCheckStatus: {
      passed: 'geçti',
      failed: 'düştü',
      not_measured: 'ölçülmedi',
    },
    judgeCheckName: {
      discrimination: 'Ayırt etme',
      readability: 'Okunabilirlik',
      reference_discrimination: 'Referans ayırt etmesi',
      position_bias: 'Pozisyon yanlılığı',
      human_agreement: 'İnsan uyumu',
    },
    judgePosition: 'Pozisyon takası',
    judgePositionNotRun:
      'Pozisyon takası koşulmadı; yargıcın konum yanlılığı bilinmiyor. Determinizm bu yanlılığı GÖREMEZ.',
    judgeFirstPositionRate: 'İlk konum oranı',
    judgeFirstPositionHint: 'Tarafsız değer 0.50. Sapma doğrudan pozisyon yanlılığıdır.',
    judgeConflictRate: 'Çelişki oranı',
    judgePairs: 'Karşılaştırılan çift',
    judgeReferenceWinRate: 'Altın cevabın kazanma oranı',
    judgeReferenceWinHint: 'İki sırada da aynı karar verilen örneklerde.',
    judgeHumanAgreement: 'İnsan referansıyla uyum',
    judgeReferenceCreate: 'İnsan referans seti oluştur (50 örnek)',
    judgeReferenceCreated: 'Referans seti etiketleme projesi olarak açıldı.',
    judgeHumanNotMeasured:
      'İnsan referans kümesiyle karşılaştırılmadı; yargıcın geçerliliği yalnızca kendi iç tutarlılığına dayanıyor. Tutarlı bir yargıç yine de yanlış olabilir.',
    judgeKappa: 'Cohen kappa',
    judgeFloor: 'taban',
    judgeRawAgreement: 'Ham eşleşme',
    judgeRawAgreementHint: 'Şansa düşen eşleşmeyi içerir; tek başına yanıltır.',
    judgeInflation: 'Şişme',
    judgeInflationHint: 'Ham eşleşmenin kappa üzerindeki fazlası: şansa düşen kısım.',
    judgeKappaUnderpowered:
      "Yalnızca {{count}} örnek karşılaştırıldı; bu sayıda kappa'nın kendisi gürültüdür. En az {{minimum}} örnek önerilir.",
    title: 'Değerlendirmeler',
    subtitle: 'Her sonuç bir baseline’a karşı raporlanır',
    suites: 'Değerlendirme setleri',
    createSuite: 'Set oluştur',
    suiteName: 'Set adı',
    goldSet: 'Gold set',
    goldHint: 'Promote kapısında bu set kullanılır. Proje başına bir tane olabilir.',
    suiteSettings: {
      split: 'Ölçülen bölüm',
      splitHint: 'Bölüm yoksa ya da boşsa set kurulmaz; başka bölüme düşülmez.',
      maxSamples: 'Örnek sayısı',
      maxSamplesHint: 'Bölümün ilk N satırı ölçülür.',
      allRows: 'Tümü',
      positiveLabel: 'Pozitif sınıf',
      positiveLabelHint: 'ROC-AUC, PR-AUC ve sabit TPR’de FPR için.',
      automatic: 'Otomatik',
      subgroupField: 'Alt grup alanı',
      subgroupFieldHint: 'Satırdaki bu alanın her değeri için ayrı performans hesaplanır.',
      systemPrompt: 'Sistem istemi',
      judge: 'LLM-as-a-judge (yargıç)',
      judgeHint:
        'İkinci bir model her yanıtı rubriğe göre puanlar; puan kelime metriklerinin yanına konur. Değerlendirme GPU ister.',
      judgeModel: 'Yargıç modeli',
      rubric: 'Rubrik (1–6 ölçüt)',
      rubricKey: '{{n}}. ölçütün anahtarı',
      rubricDescription: '{{n}}. ölçütün açıklaması',
      rubricPlaceholder: 'Yanıt teknik olarak doğru mu?',
      rubricRemove: '{{n}}. ölçütü kaldır',
      rubricAdd: 'Ölçüt ekle',
      scaleMin: 'Ölçek alt sınırı',
      scaleMax: 'Ölçek üst sınırı',
      judgeModelMissing: 'Bir yargıç modeli seçin.',
      rubricMissing: 'En az bir ölçüt girin.',
      rubricIncomplete: 'Her ölçütün hem anahtarı hem açıklaması olmalı.',
      rubricDuplicate: 'Ölçüt anahtarları tekrarlanamaz.',
      scaleInvalid: 'Ölçek 1 ile 10 arasında olmalı ve alt sınır üst sınırdan küçük olmalı.',
    },
    suiteRuns_one: '{{count}} değerlendirme',
    suiteRuns_other: '{{count}} değerlendirme',
    setGold: 'Gold yap',
    unsetGold: 'Gold işaretini kaldır',
    deleteSuite: 'Seti sil',
    deleteGoldBlocked: 'Gold set silinemez; önce gold işaretini kaldırın.',
    deleteSuiteDescription_one:
      'Set ve bu setle koşulmuş {{count}} değerlendirme (sonuçları, tahmin dosyaları ve metrikleri) kalıcı silinir; model dosyalarında artık görünmezler. Setin veri seti silinmez.',
    deleteSuiteDescription_other:
      'Set ve bu setle koşulmuş {{count}} değerlendirme (sonuçları, tahmin dosyaları ve metrikleri) kalıcı silinir; model dosyalarında artık görünmezler. Setin veri seti silinmez.',
    suiteDeleted_one: 'Set silindi ({{count}} değerlendirme ile).',
    suiteDeleted_other: 'Set silindi ({{count}} değerlendirme ile).',
    run: 'Değerlendirme başlat',
    baseline: 'Baseline',
    baselines: {
      majority: 'Çoğunluk sınıfı',
      random: 'Rastgele',
      previous_version: 'Önceki versiyon',
      none: 'Yok',
    },
    noBaseline: 'Baseline yok',
    noBaselineWarning: 'Bu sonuç bir baseline’a karşı raporlanmadı.',
    measuredPrecision: {
      title: 'Ölçüm hassasiyeti',
      served: 'Taban, model sunulurken kullanılan hassasiyetle (bf16) yüklendi.',
      too_large:
        'bf16 taban bu kartta sığmadı (gereken ~{{required_mb}} / {{capacity_mb}}); ölçüm 4-bit NF4 tabanla yapıldı. Model bf16 ile sunuluyorsa sonucu farklı olabilir.',
      explicit: 'Taban, setin seçtiği hassasiyetle yüklendi: {{quantization}}.',
      no_bitsandbytes: 'Taban tam hassasiyetle yüklendi (bu makinede bitsandbytes yok).',
      trainedQlora:
        'Model QLoRA (4-bit taban) ile eğitildi; 4-bit tabanla ölçüm daha yüksek çıkabilir ama sunulan modeli yansıtmaz.',
      unknown: 'kayıtsız',
      baselineMismatch:
        'Önceki versiyon farklı bir hassasiyetle ölçülmüş ({{other}}; bu koşu: {{candidate}}), bu yüzden karşılaştırılmadı. Önceki versiyonu aynı setle yeniden değerlendirin.',
    },
    cancel: 'Değerlendirmeyi iptal et',
    cancelTitle: 'Değerlendirme iptal edilsin mi?',
    cancelDescription:
      'Kuyruktaki değerlendirme hemen kapanır. Çalışan değerlendirmenin konteyneri durdurulur; o ana kadar üretilen tahminler puanlanmaz ve silinir.',
    cancelConsequence:
      'Koşu “İptal edildi” olarak kalır, sonuç üretmez. Aynı ölçümü istediğinizde değerlendirmeyi yeniden başlatın.',
    cancelRequested: 'İptal isteği gönderildi; konteyner durduruluyor.',
    cancelledInQueue: 'Kuyruktaki değerlendirme iptal edildi.',
    cancelPending: 'İptal isteniyor…',
    results: 'Sonuçlar',
    confusionMatrix: 'Karışıklık matrisi',
    perClass: 'Sınıf bazında',
    precision: 'Kesinlik',
    recall: 'Duyarlılık',
    f1: 'F1',
    support: 'Örnek sayısı',
    prAuc: 'PR-AUC',
    rocAuc: 'ROC-AUC',
    fprAtTpr: 'Sabit TPR’de FPR',
    alarmVolume: 'Alarm hacmi (1000 örnek başına)',
    calibration: 'Kalibrasyon',
    brier: 'Brier skoru',
    ece: 'Beklenen kalibrasyon hatası',
    reliabilityDiagram: 'Güvenilirlik diyagramı',
    predicted: 'Tahmin edilen',
    observed: 'Gözlenen',
    allMetrics: 'Ölçülen tüm metrikler',
    allMetricsHint:
      'Sunucunun bu sonuç için ölçtüğü her sayı; güven aralığı ve nasıl hesaplandığıyla.',
    allMetricsJudgeHint: 'Yargıç puanı, geçerlilik hükmüyle birlikte Yargıç sekmesindedir.',
    metricColumn: 'Metrik',
    valueColumn: 'Değer',
    methodColumn: 'Aralık yöntemi',
    scoreHistogram:
      'Pozitif sınıf skoru aralıklarına düşen örnek sayısı; tablo her duyarlılık hedefine ulaşan eşiği verir.',
    intervalMethods: {
      bootstrap: 'bootstrap',
      wilson: 'Wilson',
      wilson_boundary: 'Wilson (değer ölçeğin ucunda)',
      wilson_bootstrap: 'Wilson + bootstrap',
      exp: '{{key}} aralığının exp’i',
    },
    thresholdTool: 'Duyarlılık öncelikli eşik seçimi',
    subgroups: 'Alt grup performansı',
    imbalanceWarning:
      'Sınıf dengesizliği yüksek; accuracy yanıltıcı olabilir, PR-AUC ve FPR göstergelerine bakın.',
    hideAccuracyNote:
      'Bu alanda accuracy vurgulanmaz; birincil gösterge PR-AUC ve sabit TPR’de FPR’dir.',
    errorAnalysis: 'Hata analizi',
    topErrors: 'En yanlış örnekler',
    trueLabel: 'Gerçek',
    predictedLabel: 'Tahmin',
    score: 'Skor',
    cellDrilldown: 'Hücreye ait örnekler',
    wer: 'WER',
    cer: 'CER',
    werRaw: 'WER (ham)',
    werNormalized: 'WER (normalize)',
    rtf: 'Gerçek zaman çarpanı (RTF)',
    perplexity: 'Perplexity',
    evalLoss: 'Değerlendirme loss',
    exactMatch: 'Tam eşleşme',
    exactMatchNormalized: 'Tam eşleşme (normalize)',
    rouge: 'ROUGE-L',
    rougeNormalized: 'ROUGE-L (normalize)',
    recallAt: 'recall@{{k}}',
    mrr: 'MRR',
    ndcg: 'nDCG@{{k}}',
    emptyTitle: 'Henüz değerlendirme yok',
    emptyBody: 'Bir değerlendirme seti oluşturup model versiyonunuzu puanlayın.',
    started: 'Değerlendirme kuyruğa alındı.',
    requiresRealRunner:
      'Değerlendirme gerçek bir compute sağlayıcı gerektirir. Mock (DEMO) modda çalıştırılamaz.',
    trend: 'Trend',
    trendTitle: 'Bu setin versiyonlar boyunca puanı',
    trendHint:
      'Tek bir sonuç bir eğri değildir. Gölgeli alan güven aralığıdır: iki nokta arasındaki hareket aralıklardan küçükse, grafikteki iniş çıkış gerçek bir değişim değildir.',
    trendEmpty:
      'Bu sette karşılaştırılacak yeterli tamamlanmış değerlendirme yok (en az iki gerekir).',
    trendNoise: 'Bu hareket ölçüm belirsizliğinin altında: gürültü.',
    trendExcludedMock:
      '{{count}} değerlendirme mock bir versiyondan türediği için eğriye alınmadı; o sayılar gerçekten eğitilmiş bir modeli ölçmüyor.',
    trendBest: 'En iyi',
    trendLatest: 'Son',
    diff: 'Örnek farkı',
    diffTitle: 'Hangi örnekler değişti',
    diffHint:
      'Toplam puanın düşmesi NEYİN bozulduğunu söylemez. Ortalama aynı kalırken yarısının düzelip yarısının bozulması da mümkündür.',
    diffAgainst: 'Karşılaştırılacak değerlendirme',
    diffPick: 'Bir değerlendirme seçin',
    diffNone: 'Aynı sette başka bir tamamlanmış değerlendirme yok.',
    diffRegressed: 'Kötüleşen',
    diffImproved: 'Düzelen',
    diffUnchanged: 'Değişmeyen',
    diffBothWrong: 'İkisinde de yanlış',
    diffBothCorrect: 'İkisinde de doğru',
    diffChurn: 'Yer değiştiren',
    diffChurnHint: 'Ortalama aynı kalsa bile bu sayı sıfırdan büyükse model DEĞİŞMİŞTİR.',
    diffCompared: 'Eşleşen örnek',
    diffUnmatched: 'Eşleşmeyen',
    diffMatchedByIndex:
      'Örnekler kimlikle değil SIRAYLA eşlendi; iki koşunun aynı sırayı izlediği varsayıldı.',
    diffBase: 'Taban tahmin',
    diffCandidate: 'Yeni tahmin',
    judge: 'Yargıç',
    judgeTitle: 'LLM-as-judge: puan ve yargıcın kendi geçerliliği',
    judgeHint:
      'Bir sayı üretmiş olması, o sayının bir şey ölçtüğü anlamına gelmez. Ortalamanın yanında yargıcın AYIRT EDİP ETMEDİĞİ ve cevaplarının kaç tanesinin OKUNABİLDİĞİ de raporlanır.',
    judgeOff: 'Bu değerlendirmede LLM-as-judge kullanılmadı.',
    judgeMean: 'Ortalama puan',
    judgeScored: 'Puanlanan örnek',
    judgeUnscored: 'Puanlanamayan',
    judgeStdDev: 'Standart sapma',
    judgeDistinct: 'Farklı puan sayısı',
    judgeParseFailure: 'Okunamayan oran',
    judgeParseFailureHint:
      'Yargıcın okunabilir bir sayı üretmediği cevapların oranı. Okunamayanlar ortalamaya SIFIR olarak girmez: sıfır "çok kötü" demektir, oysa bilinen şey "yargıç bir şey söylemedi"dir.',
    judgeTrustworthy: 'Güvenilir',
    judgeNotTrustworthy: 'Güvenilir değil',
    judgeTrustworthyHint:
      'Ayırt etme, okunabilirlik ve ölçüt bazında değişkenlik sinyallerinin hiçbiri tetiklenmediyse güvenilir sayılır.',
    judgePerCriterion: 'Ölçüt bazında ortalama',
    judgeDegenerateCriterion: 'ayırt etmiyor',
    judgeDegenerateCriterionHint:
      'Bu ölçüt tüm örneklere aynı puanı verdi; karşılaştırmada hiçbir şey söylemez.',
    judgeIdentity: 'Yargıcın kimliği',
    judgeIdentityHint:
      'Model, rubrik, ölçek veya istem değişirse puanlar öncekilerle KARŞILAŞTIRILAMAZ. Parmak izi bu dördünün özetidir.',
    judgeModel: 'Yargıç modeli',
    judgeFingerprint: 'Parmak izi',
    judgeRuntime: 'Çalıştığı yer',
    judgeRuntimeSession: 'Çıkarım oturumu: {{model}} ({{engine}})',
    judgeRuntimeLocal: 'Değerlendirme konteyneri (transformers, bf16)',
    judgeScale: 'Ölçek',
    judgeCriteria: 'Ölçütler',
    judgeIdentityMissing:
      'Yargıcın kimliği kayıtlı değil; bu değerlendirme kimlik geri okunmadan önce koşmuş olabilir. Puanları başka bir koşuyla karşılaştırırken aynı yargıcın kullanıldığından emin olun.',
    judgeDeterministic: 'Örnekleme kapalı (deterministik)',
    judgeDeterministicHint:
      'Sıcaklık yapılandırılamaz. Rastgelelik, aynı cevabın iki kez farklı puan alması demektir; rapor tekrar edilebilir olmazdı.',
    judgeReference: 'Referans sondası',
    judgeReferenceHint:
      'İnsan referans cevaplarına verilen ortalama puan. Yargıç referanslara düşük puan veriyorsa ölçeği kaymış demektir.',
    judgeInterval: '%95 güven aralığı',
    evalLossFull: 'Değerlendirme kaybı (tüm dizi)',
    perplexityFull: 'Perplexity (tüm dizi)',
    cerRaw: 'CER (ham)',
    cerNormalized: 'CER (normalize)',
    threshold: 'Eşik',
    classColumn: 'Sınıf',
    accuracy: 'Doğruluk (accuracy)',
    trendVersion: 'Versiyon',
    trendModel: 'Model',
    ci95: '%95 GA',
    lossDefinitions: {
      eval_loss:
        'Örnek başına, yalnızca referans yanıt tokenları üzerinde ortalama negatif log-olabilirlik (istem tokenları maskeli); örneklere göre ortalama. Eğitimdeki eval/loss ile aynı kapsam.',
      eval_loss_full_sequence:
        'İstem DAHİL tüm sohbet dizisi üzerinde ortalama kayıp (eski koşturucu). Eğitimdeki eval/loss ile KARŞILAŞTIRILAMAZ.',
    },
    binaryTask: {
      title: 'Pozitif sınıf',
      description: 'ROC-AUC, PR-AUC, sabit TPR’de FPR ve alarm hacmi bu sınıf için hesaplanır.',
      forClass: 'sınıf: {{labels}}',
      positive: 'Pozitif',
      negative: 'Negatif',
      notApplicable: 'Bu değerlendirmede ROC-AUC, PR-AUC ve sabit TPR’de FPR hesaplanmadı.',
      reductions: {
        binary: 'İki sınıflı set: diğer sınıf negatiftir.',
        one_vs_rest: 'Çok sınıflı set, bir sınıfa karşı diğer tümü olarak indirgendi.',
        grouped: 'Çok sınıflı set gruplandı: pozitif sınıflar birlikte, negatif sınıflara karşı.',
      },
      sources: {
        config: 'Set yapılandırmasında seçildi (positive_label).',
        config_negative_labels: 'Negatif sınıflar set yapılandırmasında seçildi (negative_labels).',
        label_semantics:
          'Etiket adlarından seçildi (benign/normal negatif, attack/anomaly pozitif sayılır). Yanlışsa sette positive_label belirtin.',
        model_positive_class:
          'Etiket adlarından hangi sınıfın pozitif olduğu anlaşılmadı; modelin pozitif sınıfı (iki sınıflı modelde son sınıf) kullanıldı. Yanlışsa sette positive_label belirtin.',
        minority_class:
          'Etiket adlarından hangi sınıfın pozitif olduğu anlaşılmadı; setteki azınlık sınıf kullanıldı. Yanlışsa sette positive_label belirtin.',
      },
    },
    degenerate: {
      title: 'Bazı güven aralıkları düzgün hesaplanamadı',
      collapsed:
        '{{metrics}} için aralık tek noktaya çöktü (her yeniden örneklem aynı değeri verdi). Bu, belirsizliğin sıfır olduğu anlamına GELMEZ; örnek sayısı az ya da örnekler özdeş. Kesinlik olarak okumayın.',
      repaired:
        '{{metrics}} için değer ölçeğin sınırında; bu yüzden örnek sayısına dayalı Wilson sınır aralığı gösteriliyor. Gerçek belirsizlik sıfır değildir.',
    },
    undefinedMetrics: {
      title: 'Tanımsız metrikler',
      body: 'Bu metrikler bu veriden hesaplanamıyor (örneğin boş referans ya da toplam ilgili belge sayısını taşımayan tahmin dosyası). 0 olarak değil, tanımsız olarak gösterilir: 0 kusursuz ya da en kötü sonuç gibi okunurdu.',
      value: 'Tanımsız',
      cardHint: 'Bu veri için hesaplanamıyor; 0 değil.',
    },
  },

  dataOps: {
    manage: 'Yönetim',
    manageHint:
      'Gizlilik sınıfı değişikliği denetime yazılır; arşivleme ve silme adın birebir yazılmasını ister.',
    newVersionTitle: 'Yeni veri seti versiyonu',
    newVersionBody:
      'Boş bir versiyon açılır. Dosyaları Dosyalar sekmesinden yükleyip doğrulayın; önceki versiyonlar değişmez. Bölme ayarları (oranlar, seed, tabakalama, gruplama) son hazır versiyondan alınır.',
    notes: 'Not',
    notesPlaceholder: 'Bu versiyonda ne değişiyor?',
    versionCreated: 'v{{no}} oluşturuldu. Dosyalarını Dosyalar sekmesinden yükleyin.',
    cardSave: 'Kartı kaydet',
    cardSaved: 'Kart kaydedildi.',
    cardReset: 'Otomatik karta dön',
    classificationSave: 'Gizlilik sınıfını kaydet',
    classificationSaved: 'Gizlilik sınıfı güncellendi.',
    archive: 'Arşivle',
    archiveTitle: 'Veri setini arşivle',
    archiveBody:
      'Veri seti listelerden kalkar ve salt-okunur olur. Dosyalar SİLİNMEZ ve ad kilitli kalır.',
    archived: 'Veri seti arşivlendi.',
    archivedBanner: 'Bu veri seti {{date}} tarihinde arşivlendi; salt-okunurdur.',
    deleteDataset: 'Kalıcı olarak sil',
    deleteDatasetTitle: 'Veri setini kalıcı olarak sil',
    deleteDatasetBody:
      'Tüm versiyonlar ve dosyalar nesne deposundan silinir; geri alınamaz. Bir eğitimde, değerlendirmede, etiketleme projesinde ya da RAG korpusunda kullanılan veri seti silinemez; onu arşivleyin.',
    datasetDeleted: 'Veri seti silindi. {{size}} yer açıldı (disk alanı gecikmeli dönebilir).',
    deleteVersion: 'Versiyonu sil',
    deleteVersionTitle: 'v{{no}} versiyonunu sil',
    deleteVersionBody:
      'Bu versiyonun dosyaları nesne deposundan silinir; geri alınamaz. Bir eğitimde, değerlendirmede, etiketleme projesinde ya da RAG korpusunda kullanılan versiyon silinemez.',
    versionDeleted: 'Versiyon silindi. {{size}} yer açıldı.',
    readyNeedsAdmin:
      'Doğrulanmış bir versiyonu yalnızca veri silme yetkisi olan rol (Bakımcı, Sahip, Yönetici) silebilir.',
    uploadTitle: 'v{{no}} versiyonuna dosya yükle',
    uploadHint:
      'JSONL ya da JSON (dizi) dosyaları. Manifest\'in atıf yaptığı görsel ve ses dosyaları için "asset" rolünü seçin.',
    role: 'Rol',
    roles: {
      raw: 'Veri (otomatik split)',
      train: 'Eğitim',
      validation: 'Doğrulama',
      test: 'Test',
      asset: 'Medya (asset)',
    },
    chooseFile: 'Dosya seçin',
    uploadedFile: '{{name}} yüklendi.',
    readOnlyVersion:
      'Bu versiyon doğrulanmış ve değiştirilemez. Dosyaları değiştirmek için yeni versiyon açın.',
    deleteFile: 'Dosyayı sil',
    deleteFileTitle: '{{name}} dosyasını sil',
    deleteFileBody: 'Dosya bu versiyondan ve nesne deposundan silinir.',
    fileDeleted: 'Dosya silindi.',
    exportDelete: 'Dışa aktarımı sil',
    exportDeleteBody:
      'Çıktılar nesne deposundan silinir ve kayıt kaldırılır; geri alınamaz. Çalışan dışa aktarım önce iptal edilmelidir.',
    exportDeleted: 'Dışa aktarım silindi. {{size}} yer açıldı.',
    hubRecordProtected:
      'Hugging Face yayınının kaydı saklanır: ağırlıklar platformdan zaten çıktı.',
    openExternal: 'Aç',
  },

  labeling: {
    guideline: 'Etiketleme yönergesi',
    goldenAccuracy: 'Altın örnek isabeti',
    goldenHint:
      'Doğru cevabı bilinen görevlerde isabet. Ölçülen şey dikkat değil, yönergenin anlaşılır olup olmadığıdır.',
    goldenMisses: 'Yanlış: {{indices}}',
    goldenMissesHint: 'Hepsi aynı örnekteyse sorun yönergededir; dağılmışsa dikkattedir.',
    title: 'Etiketleme',
    subtitle: 'Etiketli çıktı yeni ve değiştirilemez bir veri seti versiyonu üretir',
    create: 'Etiketleme projesi oluştur',
    created: 'Etiketleme projesi oluşturuldu.',
    projectName: 'Proje adı',
    kind: 'Görev tipi',
    kinds: {
      'text-classification': 'Metin sınıflandırma',
      'transcript-correction': 'Transcript düzeltme',
      'judge-score': 'Yargıç puanlama (insan referansı)',
    },
    statuses: { active: 'Etkin', completed: 'Tamamlandı', archived: 'Arşivlendi' },
    sourceVersion: 'Kaynak veri seti versiyonu',
    labelSchema: 'Etiket şeması',
    labels: 'Etiketler',
    labelsHint: 'Virgülle ayırın. Şema oluşturulduktan sonra değiştirilemez.',
    multiLabel: 'Çoklu etiket',
    language: 'Dil',
    progress: 'İlerleme',
    annotated: 'Etiketlenen',
    remaining: 'Kalan',
    skipped: 'Atlanan',
    uncertain: 'Belirsiz',
    annotate: 'Etiketle',
    skip: 'Atla',
    markUncertain: 'Belirsiz işaretle',
    shortcuts: 'Klavye kısayolları',
    shortcutHint:
      '1-9: etiket seç · Enter: kaydet · S: atla · U: belirsiz · Ctrl+Enter: metin kutusundayken kaydet',
    play: 'Oynat',
    audioUnavailable: 'Ses dosyası açılamadı.',
    pause: 'Duraklat',
    speed: 'Hız',
    badRecording: 'Kötü kayıt',
    transcript: 'Metin',
    originalTranscript: 'Orijinal metin',
    exportLabelStudio: 'Label Studio JSON indir',
    importLabelStudio: 'Label Studio JSON yükle',
    exportDataset: 'Yeni veri seti versiyonu üret',
    judgeAgreementCompute: 'Yargıç uyumunu hesapla',
    judgeCriterion: 'Ölçüt',
    judgeQuestion: 'Soru',
    judgeReference: 'Beklenen cevap (referans)',
    judgeAnswer: 'Değerlendirilecek cevap',
    judgeScore: 'Puan',
    judgeAgreementDone: 'Yargıç–insan uyumu hesaplandı (kappa {{kappa}}); değerlendirmeye yazıldı.',
    exported: 'Yeni versiyon üretildi.',
    imported: '{{count}} annotation içe aktarıldı.',
    importInvalid: 'Dosya Label Studio JSON’u (görev listesi) değil.',
    emptyTitle: 'Henüz etiketleme projesi yok',
    emptyBody: 'Hazır bir veri seti versiyonundan etiketleme projesi oluşturun.',
    allDone: 'Tüm görevler tamamlandı.',
  },

  gpuDevices: {
    label: 'GPU kartı',
    hint: 'Otomatik: iş, en çok boş belleği olan karta yerleşir. Bir kart seçilirse iş yalnızca o kartta koşar; kart doluysa sırasını bekler.',
    sessionHint:
      'Otomatik: oturum, en çok boş belleği olan karta yerleşir. Bellek payı seçilen kartın belleğine göre hesaplanır.',
    auto: 'Otomatik (en uygun kart)',
    autoShort: 'Otomatik',
    pinned: 'seçilen kart',
    card: 'GPU {{index}}',
    inUse: '{{used}} kullanımda',
    notPlaced: 'Henüz yerleşmedi (Otomatik)',
    waiting: 'kart bekleniyor',
  },

  infrastructure: {
    devices: {
      title: 'GPU kartları',
      description:
        'Her kart ayrı bütçeyle kullanılır; bir iş tek kartta koşar. Son ölçüm {{ago}} (nabız, 15 sn).',
      card: 'Kart',
      computeCapability: 'Hesaplama yeteneği',
    },
    title: 'Altyapı',
    subtitle: 'GPU, kuyruk, disk ve worker durumu',
    nodes: 'İşlem düğümleri',
    gpuModel: 'GPU modeli',
    unifiedMemoryUsed: 'Bellek (birleşik)',
    powerNotReported: 'güç ölçülmüyor',
    memory: 'Bellek',
    memoryTimeSeries: 'Bellek kullanımı (zaman serisi)',
    vram: 'VRAM',
    utilization: 'Kullanım',
    temperature: 'Sıcaklık',
    power: 'Güç',
    throttling: 'Throttling',
    throttlingActive: 'Frekans düşürme aktif',
    telemetryStale: 'Son ölçüm {{ago}} (şu an ölçüm yok)',
    cpu: 'CPU',
    ram: 'RAM',
    driver: 'Sürücü',
    cuda: 'CUDA',
    heartbeat: 'Son heartbeat',
    heartbeatStale: 'Heartbeat bayat',
    status: 'Durum',
    nodeStatuses: { online: 'Çevrimiçi', busy: 'Meşgul', offline: 'Çevrimdışı' },
    activeJob: 'Çalışan job',
    queue: 'Kuyruk',
    queueLength: 'Kuyruk uzunluğu',
    noQueue: 'Kuyruk boş.',
    disk: 'Disk',
    diskTotal: 'Toplam',
    diskUsed: 'Kullanılan',
    diskFree: 'Boş',
    diskThreshold: 'Eşik',
    releasePendingTitle: 'Silinen alan iade ediliyor',
    releasePending:
      'Son {{minutes}} dakikada {{size}} silindi. Nesne deposu bu alanı birkaç dakika içinde iade eder; o zamana kadar disk kullanımı yüksek görünebilir.',
    reclaimDelayHint:
      'Checkpoint alanı platformun defterinden, disk kullanımı dosya sisteminden okunur. Silme sonrası ikisi bir süre uyuşmayabilir: nesne deposu alanı gecikmeli iade eder.',
    diskOverThreshold: 'Disk eşiği aşıldı; yeni job kuyruğa alınmıyor.',
    checkpointSpace: 'Checkpoint alanı',
    artifactSpace: 'Artifact alanı',
    orphans: 'Bağlantısı kopan job’lar',
    orphanResume: 'Devam ettir',
    orphanCancel: 'İşi kapat',
    orphanCancelled: 'İş kapatıldı (iptal edildi).',
    noOrphans: 'Bağlantısı kopan job yok.',
    provider: 'Compute sağlayıcı',
    concurrency: 'GPU eşzamanlılığı',
    restrictedJob: 'Başka bir projenin işi',
    restrictedJobHint:
      'Kuyruk paylaşımlıdır; her işin sırası görünür, ama üyesi olmadığınız bir projenin işinin adı gizlenir.',
    activeJobs: 'Çalışan işler ({{count}})',
    ledger: {
      descriptionMulti:
        'Aynı anda koşan işler: her kartın kendi bütçesi var; iş tahmini kadar bellekle bir karta yerleşir, kart dolunca bekler.',
      budgetHintMulti:
        'Kartların toplamı {{total}}; işletim sistemi ve platform payı düşülmüş. Bir iş tek kartın bütçesine sığmalıdır.',
      cardFree: '{{free}} boş / {{budget}}',
      deviceMissing: 'İstenen kart (GPU {{index}}) artık görünmüyor; iş bekliyor.',
      title: 'Bellek defteri',
      description:
        'Aynı anda koşan işler: her iş tahmini kadar bellek ayırır, bütçe dolunca yenisi bekler.',
      budget: 'İş bütçesi',
      budgetHint: 'Toplam {{total}}; işletim sistemi ve platform payı düşülmüş.',
      jobs: 'Koşan işler',
      sessions: 'Açık oturumlar',
      free: 'Boş',
      held: 'Bellek ayırmış',
      waiting: 'Bellek bekliyor',
      none: 'Şu an bellek ayırmış iş yok.',
      waitingReason: '{{needed}} gerekiyor, bütçede {{free}} boş',
      blockedBy: 'Sığıyor ama önünde uzun bekleyen bir iş var: {{label}}',
      kinds: {
        training: 'Eğitim',
        evaluation: 'Değerlendirme',
        export: 'Dışa aktarım',
        rag: 'RAG',
      },
    },
  },

  hardware: {
    import: {
      title: "Hugging Face'ten model ekle",
      subtitle:
        'Repo incelenir ve katalog satırının önizlemesi gösterilir. Ağırlık indirilmez; yalnızca config.json okunur.',
      repoId: 'Repo kimliği',
      repoIdHint: 'Örnek: Qwen/Qwen2.5-1.5B-Instruct',
      inspect: 'İncele',
      addToCatalog: 'Kataloga ekle',
      refresh: 'Alanları tazele',
      alreadyExists: 'Katalogda var',
      gated: 'Kısıtlı',
      gatedHint:
        'Bu repo kısıtlı. Eğitimin modeli indirebilmesi için Ayarlar > Kimlik bilgileri bölümünde erişim yetkisi olan bir token bulunmalı.',
      missingFields:
        'config.json şu alanları vermiyor: {{fields}}. Bu modelde VRAM hesaplayıcısı çalışmaz.',
      notVerified:
        'Model bu makinede DOĞRULANMADI. Doğrulama yalnızca gerçek bir koşudan sonra verilir.',
      done: '{{name}} kataloga eklendi',
    },
    title: 'Donanım ve Kapasite',
    subtitle: 'Bu makinede hangi model eğitilebilir, hangisi çalıştırılabilir?',
    intro:
      'Tahminler bir kıyaslama tablosundan değil, sabit bir formülden gelir. Ölçülmüş değer varsa o kullanılır; yoksa analitik tahmin gösterilir ve böyle etiketlenir.',

    makeOrBuy: {
      title: 'Yap / satın al',
      subtitle: 'Bu donanım kendini amorti eder mi?',
      intro:
        'Tek bir koşunun elektriği sentlerle ölçülür ve karar verdirmez. Kararı veren, PEŞİN donanım bedelinin aylık hacme bölünmesidir: kendi makinende maliyetin büyük kısmı batık, bulutta ise marjinaldir.',
      tokensPerMonth: 'Aylık eğitim hacmi (token)',
      hardwarePrice: 'Donanımın peşin bedeli',
      amortization: 'Amortisman (ay)',
      electricity: 'Elektrik ({{currency}}/kWh)',
      powerWatts: 'Güç (W)',
      powerFromProfile: 'Boş bırakılırsa üretici TDP değeri kullanılır',
      powerRequiredCustom: 'Elle girilen makinenin üretici TDP değeri bilinmez; gücü (W) girin.',
      biasSameSpeed:
        'Kiralanan GPU’nun hızı ölçülmedi; aynı sürede koştuğu varsayıldı. Daha hızlı bir kart işi daha kısa sürede bitirir; hesap bu yüzden kendi donanımınızın lehine önyargılıdır. “Kiralanan GPU kaç kat hızlı?” alanına bir oran girin.',
      biasUserRatio:
        'Kiralanan GPU’nun hızı ölçülmedi; girdiğiniz oran ({{ratio}} kat) kullanıldı. Sonuç bu oranın doğruluğuna bağlıdır.',
      cloudOptions: {
        'rtx-4090-community': {
          name: 'RTX 4090 kiralama (topluluk bulutu)',
          note: 'Vast.ai / RunPod topluluk katmanı; spot benzeri, kesinti riski var.',
        },
        'a100-40gb': { name: 'A100 40 GB kiralama', note: 'RunPod güvenli bulut, tipik fiyat.' },
        'h100-80gb': { name: 'H100 80 GB kiralama', note: 'RunPod güvenli bulut, tipik fiyat.' },
        'together-lora-16b': {
          name: 'Together AI LoRA ince ayar (≤16B)',
          note: 'Yönetilen hizmet: kendi eğitim betiğinizi çalıştıramazsınız.',
        },
        'openai-4o-mini': {
          name: 'OpenAI gpt-4o-mini ince ayar',
          note: 'Yönetilen hizmet; model ağırlıklarını indiremezsiniz.',
        },
      },
      cloudSpeed: 'Kiralanan GPU kaç kat hızlı?',
      cloudSpeedHint:
        'Ölçülmedi. 1 bırakılırsa bulutun aynı sürede koştuğu varsayılır ve hesap kendi donanımın lehine önyargılı olur.',
      calculate: 'Hesapla',
      throughputScope: 'Hız, {{model}} modelinin bu karttaki tamamlanmış koşularından ölçülür.',
      throughputScopeAll:
        'Model seçilmedi: hız bu karttaki bütün koşuların medyanıdır; modeller arasında 20 kata varan fark olabilir.',
      pricesRequired: 'Donanım bedelini ve elektrik fiyatını girin; varsayılan fiyat uydurulmaz.',
      powerMissing:
        'Bu donanım için üreticinin bildirdiği güç değeri yok; Güç (W) alanına makinenin tükettiği gücü girin.',
      powerUser: '{{watts}} W (girdiğiniz değer)',
      powerProfile: '{{watts}} W (üreticinin bildirdiği TDP, {{profile}}; ölçüm değil)',
      throughputSource:
        'Hız platformun kendi {{count}} koşusundan ölçüldü: {{tokens}} token/sn. Güç: {{power}}',
      throughputMissing:
        'Bu platformda henüz ölçülmüş bir eğitim hızı yok. Önce bir eğitim koşun; hesap gerçek ölçüme dayanmadan yapılmaz.',
      ownTotal: 'Kendi makinen (aylık)',
      amortizationRow: 'Amortisman',
      electricityRow: 'Elektrik',
      perMillion: 'Milyon token başına',
      hoursNeeded: 'Gereken süre (saat/ay)',
      exceedsCapacity:
        'Bu hacim makinenin gerçekçi kapasitesini aşıyor. Sorun fiyat değil, DONANIM.',
      breakeven: 'Başabaş',
      breakevenTokens: 'ayda {{tokens}} token',
      breakevenNever: 'Bu seçenekte donanım kendini amorti etmez.',
      breakevenUnreachable: 'Başabaş noktası makinenin kapasitesinin üstünde.',
      ownCheaper: 'Kendi makinen ucuz',
      cloudCheaper: 'Bulut ucuz',
      priceAsOf: 'Fiyat tarihi: {{date}}',
      priceDisclaimer:
        'Referans fiyatlardır, teklif değildir; makineye, ülkeye ve tarihe göre değişir.',
      option: 'Seçenek',
      perMonth: '{{currency}} / ay',
    },
    configuredProfile:
      'Ölçülmedi: bu kurulum bu profile ayarlı (DEFAULT_HARDWARE_PROFILE) ve ön kontrol işleri bununla planlar.',
    profile: 'Donanım profili',
    profileHint: 'Hazır bir makine seçin veya kendi makinenizi tanımlayın.',
    fallback: 'Ölçülemedi - varsayım',
    customProfile: 'Kendi makinem',
    editDetected: 'Ölçülen değerleri düzenle',
    customName: 'Makine adı',
    backend: 'İşlem arka ucu',
    backends: {
      cuda: 'NVIDIA CUDA',
      mps: 'Apple Silicon (Metal)',
      rocm: 'AMD ROCm',
      cpu: 'Yalnızca CPU',
    },
    acceleratorMemory: 'Hızlandırıcı belleği',
    systemRam: 'Sistem RAM',
    cpuCores: 'CPU çekirdeği',
    unifiedMemory: 'Birleşik bellek',
    unifiedMemoryHint:
      'Apple Silicon’da GPU sistem belleğini paylaşır; modele yaklaşık %75’i ayrılabilir.',
    usableMemory: 'Kullanılabilir bellek',
    bandwidth: 'Bellek bant genişliği',
    bandwidthUnknown: 'Ölçülmemiş',
    bandwidthUnknownHint:
      'Ölçülmüş bant genişliği olmadan hız tahmini gösterilmez. Kendi makinenizi ölçmek için: make agent-once',
    computeCapability: 'Hesaplama yeteneği',
    vendor: 'Üretici',
    notes: 'Notlar',

    profileNames: {
      'fallback-8gb': 'Ölçülemeyen donanım (varsayım: 8 GB)',
      'dgx-spark-gb10-128gb': 'NVIDIA DGX Spark — GB10 (128 GB birleşik)',
      'cpu-16gb': 'Yalnızca CPU (16 GB RAM)',
      'cpu-32gb': 'Yalnızca CPU (32 GB RAM)',
    },
    measured: {
      title: 'Ölçülen donanım',
      source: 'Kaynak',
      sources: {
        'host-agent': 'Host ajanı',
        'host-mount': 'Host bağlama',
        container: 'Konteyner içinden',
        unknown: 'Ölçüm yok',
      },
      sourceDescriptions: {
        'host-agent': 'Host ajanı makinenin kendisini ölçtü (psutil + NVML).',
        'host-mount': 'Değerler host’un /proc ve /sys bağından okundu.',
        container:
          'Değerler API konteynerinin içinden okundu. Linux’ta bunlar çoğunlukla makinenin kendisidir; GPU bilgisi GPU worker’ının NVML ölçümüdür.',
        unknown: 'Ölçüm yok.',
      },
      trustworthy: 'Güvenilir ölçüm',
      untrustworthy: 'Güvenilir olmayan ölçüm',
      containerWarning:
        'Bu değerler konteyner içinden okundu. macOS ve Windows’ta bu, sizin makineniz değil Docker VM’idir; gerçek değerler için host ajanını başlatın: make agent. Linux sunucuda (DGX Spark dahil) değerler çoğunlukla makinenin kendisidir; doğrulanmış ölçüm için .env’e AKORT_HOST_METRICS=1 ekleyip platformu yeniden başlatın ya da host ajanını çalıştırın.',
      useDetected: 'Ölçülen makineyi kullan',
      detectedNone: 'Henüz güvenilir bir ölçüm yok.',
      cpuModel: 'CPU',
      loadAverage: 'Yük ortalaması',
      swap: 'Kullanılan swap',
      gpus: 'Hızlandırıcılar',
      disks: 'Diskler',
      agentVersion: 'Ajan sürümü',
      coresValue: '{{logical}} mantıksal / {{physical}} fiziksel',
      bandwidthValue: '{{value}} GB/s (CPU kopyalama ölçümü)',
      gpuUnifiedMemory: 'Birleşik bellek',
      gpuCount: 'Kart sayısı',
      computeCapability: 'Hesaplama yeteneği',
      gpuSourceWorker: 'GPU worker (NVML)',
      gpuSourceAgent: 'Host ajanı (NVML)',
    },

    model: {
      title: 'Model',
      fromCatalog: 'Katalogdan',
      manual: 'Elle gir',
      paramCount: 'Parametre',
      hiddenSize: 'Gizli boyut',
      numLayers: 'Katman',
      vocabSize: 'Sözlük boyutu',
      attentionHeads: 'Dikkat kafası',
      kvHeads: 'Anahtar/değer kafası (GQA)',
      kvHeadsHint:
        'Grouped-query attention KV cache’i orantılı olarak küçültür. Bilinmiyorsa multi-head varsayılır.',
      contextLength: 'Bağlam uzunluğu',
      shapeInvalid: 'Model şekli eksik',
      shapeInvalidHint:
        'Parametre sayısı 0’dan büyük, gizli boyut en az 64, katman en az 1 ve sözlük boyutu en az 100 olmalı.',
    },

    training: {
      title: 'Eğitim',
      feasible: 'Eğitilebilir',
      notFeasible: 'Eğitilemez',
      unsupportedOnDevice: 'Bu cihazda desteklenmiyor',
      estimate: 'Tahmini bellek',
      utilization: 'Doluluk',
      method: 'Yöntem',
      methods: { analytic: 'analitik tahmin', calibrated: 'ölçümle kalibre edilmiş' },
      breakdown: 'Dağılım',
      parts: {
        model_weights_mb: 'Ağırlıklar',
        lora_params_mb: 'LoRA parametreleri',
        gradients_mb: 'Gradyanlar',
        optimizer_state_mb: 'Optimizer durumu',
        activations_mb: 'Aktivasyonlar',
        overhead_mb: 'Ek yük',
      },
      recommended: 'Önerilen konfigürasyon',
      recommendedHint: 'Bu donanımda gerçekten sığan en iyi konfigürasyon.',
      recommendedNone: 'Bu donanımda bu modele uyan bir konfigürasyon yok.',
      useInNewRun: 'Yeni eğitimde kullan',
      tight: 'Sığıyor, ama boş yer bırakmıyor',
      apply: 'Yeni eğitimde kullan',
    },

    inference: {
      title: 'Çıkarım',
      feasible: 'Çalıştırılabilir',
      notFeasible: 'Çalıştırılamaz',
      weights: 'Ağırlıklar',
      kvCache: 'KV cache',
      overhead: 'Ek yük',
      total: 'Toplam',
      maxContext: 'Sığan en büyük bağlam',
      tokensPerSec: 'Tahmini hız',
      tokensPerSecUnit: 'token/sn',
      contextTokens: 'Bağlam (token)',
      concurrent: 'Eşzamanlı dizi',
      speedHint:
        'Çözümleme bellek bant genişliğine bağlıdır: kabaca bant genişliği bölü ağırlık boyutu.',
    },

    quantization: {
      title: 'Quantization',
      trainingCatalog: 'Eğitim için',
      exportCatalog: 'Dışa aktarım ve çıkarım için',
      catalogHint:
        'Bunlar iki ayrı şeydir. Model eğitim biçimiyle YÜKLENİR; export biçimi eğitimden SONRA üretilir. GGUF ile eğitim yapılamaz.',
      family: 'Aile',
      bits: 'Bit',
      bytesPerParam: 'Bayt / parametre',
      qualityLoss: 'Kalite kaybı',
      quality: 'Kalite',
      lossLevels: {
        yok: 'Yok',
        'cok dusuk': 'Çok düşük',
        dusuk: 'Düşük',
        'dusuk-orta': 'Düşük–orta',
      },
      qualityLevels: {
        kayipsiz: 'Kayıpsız',
        'cok-yuksek': 'Çok yüksek',
        yuksek: 'Yüksek',
        orta: 'Orta',
        dusuk: 'Düşük',
        'cok-dusuk': 'Çok düşük',
      },
      catalog: {
        training: {
          '4bit-nf4': {
            description:
              "Normal Float 4: normal dağılımlı ağırlıklar için bilgi-teorik olarak en uygun 4-bit tip. 8 GB VRAM'de birincil seçim.",
          },
          '4bit-fp4': {
            description:
              'Klasik 4-bit kayan nokta. NF4 varken nadiren tercih edilir; karşılaştırma ve uyumluluk için sunulur.',
          },
          '8bit': {
            description:
              'Aykırı değerleri ayıran 8-bit matris çarpımı. Kalitenin kritik olduğu ve belleğin yettiği durumlar için.',
          },
          'gptq-4bit': {
            name: 'GPTQ 4-bit (önceden quantize edilmiş)',
            description:
              'Taban model ZATEN GPTQ biçiminde olmalıdır (ör. `TheBloke/...-GPTQ`). Eğitim sırasında quantize edilmez; yalnızca LoRA takılır.',
          },
          'awq-4bit': {
            name: 'AWQ 4-bit (önceden quantize edilmiş)',
            description:
              "Aktivasyona duyarlı ağırlık quantization'ı. Taban model AWQ biçiminde olmalıdır.",
          },
          'hqq-4bit': {
            description:
              'Half-Quadratic Quantization: kalibrasyon seti olmadan anında quantize eder. PEFT ile LoRA desteği vardır.',
          },
          'torchao-int8': {
            description: "PyTorch'un kendi quantization yığını. Deneysel.",
          },
          'none-bf16': {
            name: 'Quantization yok — bfloat16',
            description:
              "Tam bf16 ağırlıklar. Apple Silicon'da LoRA için TEK yol budur (bitsandbytes CUDA'ya bağlıdır).",
          },
          'none-fp16': {
            name: 'Quantization yok — float16',
            description: 'Ampere öncesi kartlarda bf16 yerine kullanılır.',
          },
          'none-fp32': {
            name: 'Quantization yok — float32',
            description: 'Tam hassasiyet. Pratikte GPU eğitiminde kullanılmaz.',
          },
        },
        export: {
          F32: {
            description: 'Tam hassasiyet. Yalnızca ara biçim olarak.',
          },
          F16: {
            description: 'Yarım hassasiyet. Dönüşümün ara adımı ve referans.',
          },
          BF16: {
            description: "bfloat16; eğitim dtype'ını birebir korur.",
          },
          Q8_0: {
            description: 'Neredeyse kayıpsız. Kalite öncelikliyse.',
          },
          Q6_K: {
            description: "Q8'e çok yakın kalite, %25 daha küçük.",
          },
          Q5_K_M: {
            description: 'Kalite/boyut dengesi iyi olan üst seçenek.',
          },
          Q5_K_S: {
            description: "Q5_K_M'den biraz küçük.",
          },
          Q5_1: {
            description: 'Eski nesil 5-bit; K-quant tercih edilir.',
          },
          Q5_0: {
            description: 'Eski nesil 5-bit.',
          },
          Q4_K_M: {
            description: 'En yaygın seçim: kalite/boyut dengesi.',
          },
          Q4_K_S: {
            description: "Q4_K_M'den küçük, biraz daha düşük kalite.",
          },
          Q4_1: {
            description: 'Eski nesil 4-bit.',
          },
          Q4_0: {
            description: 'Eski nesil 4-bit; K-quant tercih edilir.',
          },
          Q3_K_L: {
            description: '3-bit large; belleğin kısıtlı olduğu durumlar için.',
          },
          Q3_K_M: {
            description: '3-bit medium.',
          },
          Q3_K_S: {
            description: '3-bit small; kalite kaybı belirgin.',
          },
          Q2_K: {
            description: '2-bit; yalnızca çok büyük modeller için anlamlı.',
          },
          IQ4_NL: {
            description: 'Önem ağırlıklı 4-bit, doğrusal olmayan.',
          },
          IQ4_XS: {
            description: "IQ4_NL'den küçük; iyi kalite/boyut.",
          },
          IQ3_M: {
            description: 'Önem ağırlıklı 3-bit medium.',
          },
          IQ3_S: {
            description: 'Önem ağırlıklı 3-bit small.',
          },
          IQ3_XS: {
            description: 'Önem ağırlıklı 3-bit extra small.',
          },
          IQ3_XXS: {
            description: 'Çok agresif 3-bit.',
          },
          IQ2_M: {
            description: 'Önem ağırlıklı 2-bit medium.',
          },
          IQ2_S: {
            description: 'Önem ağırlıklı 2-bit small.',
          },
          IQ2_XS: {
            description: 'Çok agresif 2-bit.',
          },
          IQ2_XXS: {
            description: 'Aşırı agresif 2-bit.',
          },
          IQ1_M: {
            description: '1-bit; yalnızca deneysel.',
          },
          IQ1_S: {
            description: '1-bit; yalnızca deneysel.',
          },
          TQ1_0: {
            description: 'Üçlü (ternary) quantization (deneysel).',
          },
          TQ2_0: {
            description: 'Üçlü (ternary) quantization (deneysel).',
          },
          'gptq-4bit-128g': {
            description:
              'Kalibrasyon verisiyle 4-bit quantization. vLLM ve TGI ile hızlı çıkarım. Kalibrasyon seti gerektirir.',
          },
          'gptq-8bit-128g': {
            description: '8-bit GPTQ; kalite kaybı ihmal edilebilir.',
          },
          'awq-4bit': {
            description:
              "Aktivasyona duyarlı quantization. vLLM'de GPTQ'ya benzer hız, bazı modellerde daha iyi kalite.",
          },
          'fp8-e4m3': {
            description:
              'Ada/Hopper donanımında yerel FP8. vLLM ile hızlı; tüketici Ada kartları destekler ama araç zinciri olgunlaşmadı.',
          },
          'torchao-int8': {
            description: 'PyTorch yerleşik quantization; safetensors ile taşınır.',
          },
          'torchao-int4': {
            description: 'PyTorch yerleşik 4-bit; deneysel.',
          },
          'mlx-4bit': {
            description:
              'Apple Silicon için MLX biçimi. Birleşik bellekte hızlı yerel çıkarım; yalnızca macOS.',
          },
          'mlx-8bit': {
            description: 'Apple Silicon için 8-bit MLX biçimi.',
          },
          'none-bf16': {
            name: 'Quantization yok — bfloat16',
            description: 'Birleştirilmiş safetensors; tam hassasiyet.',
          },
          'none-fp16': {
            name: 'Quantization yok — float16',
            description: 'Birleştirilmiş safetensors, fp16.',
          },
        },
      },
      speedNote: 'Hız',
      requiresPrequantized: 'Önceden quantize edilmiş taban model gerekir',
      recommendedFor8gb: '8 GB için önerilir',
      supported: 'Destekleniyor',
      unsupported: 'Bu donanımda desteklenmiyor',
      targets: 'Hedefler',
      switchedForDevice: '{{choice}} bu cihazda desteklenmiyor; hesap {{fallback}} ile yapılıyor.',
      catalogUnavailable:
        'Bu cihazın eğitim quantization listesi yüklenemedi; kapasite hesaplanamıyor.',
    },

    matrix: {
      title: 'Bu donanımda quantization',
      quantization: 'Quantization',
      estimate: 'Tahmin',
      status: 'Durum',
    },

    compatibility: {
      title: 'Model uyumluluğu',
      subtitle: 'Katalogdaki tüm modeller, seçilen donanıma karşı',
      model: 'Model',
      params: 'Parametre',
      trainable: 'Eğitilebilir',
      inferable: 'Çalıştırılabilir',
      bestQuantization: 'En iyi eğitim quantization’ı',
      maxContext: 'En büyük bağlam',
      speed: 'Hız',
      summary:
        '{{total}} modelin {{trainable}} tanesi eğitilebilir, {{inferable}} tanesi çalıştırılabilir.',
      empty: 'Model kataloğu boş.',
    },

    zones: { green: 'Güvenli', yellow: 'Sınırda', red: 'Kapasiteyi aşıyor' },
    blockers: 'Engeller',
    severities: { error: 'Engelliyor', warning: 'Uyarı', info: 'Not' },
    calculate: 'Hesapla',
    recalculate: 'Yeniden hesapla',
  },

  rag: {
    contextFromHeading: 'Belge başlığını her parçaya ekle',
    contextFromHeadingHint:
      'Bir parça tek başına alındığında hangi belgeden geldiği kaybolur. Bedava değil: aynı önek çok parçada tekrarlanınca gömmeler birbirine yakınsar ve anlamsal arama zayıflayabilir. Ölçün.',
    contextFields: 'Bağlam alanları',
    contextFieldsHint: 'Satırdaki alan adları, virgülle: title, section',
    contextShare: 'Bağlam payı',
    retrievalMode: 'Arama stratejisi',
    retrievalModeHint:
      'Anlamsal arama kod ve numara sorgularında kaybeder; anahtar kelime eş anlamlıları kaçırır. Hangisinin daha iyi olduğu korpusa bağlıdır - ölçün.',
    modes: {
      vector: 'Anlamsal',
      keyword: 'Anahtar kelime',
      hybrid: 'Hibrit (RRF)',
    },
    evaluationFailed: 'Değerlendirme başarısız',
    perQueryHint:
      'Getirilen parçalar sıra ve benzerlik puanıyla. Yeşil: ilgili, kırmızı: kaçırılan.',
    chunk: 'parça',
    title: 'Retrieval',
    subtitle: 'İnce ayarladığınız retriever gerçekten daha mı iyi getiriyor?',
    intro:
      'Platform iki retrieval bileşenini de eğitiyor — bi-encoder ve cross-encoder. Burası, eğittiğinizin bir iyileşme olup olmadığını öğrendiğiniz yer. İsterseniz getirilen parçalarla bir çıkarım oturumu yanıt üretir ve yanıt referansa karşı puanlanır (uçtan uca).',
    corpus: 'Korpus',
    corpora: 'Korpuslar',
    createCorpus: 'Korpus oluştur',
    deleteCorpus: 'Korpusu sil',
    indexModelHub: 'Hugging Face kimliği gir…',
    indexModelRef: 'Hugging Face model kimliği',
    indexModelRefHint: 'kuruluş/model biçiminde; dosya yolu ya da adres kabul edilmez.',
    deleteCorpusTitle: '{{name}} korpusu silinsin mi?',
    deleteCorpusBody:
      'Korpus; parçaları, indeksleri, gömmeleri, sorgu kümeleri ve değerlendirmeleriyle birlikte kalıcı olarak silinir. Geri alınamaz. Kaynak veri seti versiyonu silinmez.',
    corpusDeleted: '{{name}} korpusu silindi.',
    corpusName: 'Korpus adı',
    sourceVersion: 'Kaynak veri seti versiyonu',
    textField: 'Metin alanı',
    textFieldHint: 'Belge metnini hangi JSONL alanı taşıyor.',
    chunkSize: 'Parça boyutu',
    chunkSizeHint:
      'Parça başına karakter. Büyük parçalar daha fazla bağlam taşır ama gömmeyi seyreltir; küçükler daha keskindir ama yanıt sınırı aşarsa kaybolabilir.',
    chunkOverlap: 'Parça çakışması',
    chunkOverlapHint:
      'Komşu parçalar arasında tekrarlanan karakter sayısı; sınırda kalan bir yanıtın bölünüp kaybolmasını önler.',
    chunks: 'parça',
    previewChunks: 'Parça önizlemesi',
    previewChunksHint: 'Soldaki ayarların canlı sonucu. Hiçbir şey kaydedilmez.',
    avgChars: 'Ort. karakter',
    tokensPerChunk: 'Token / parça',
    sampledRows: 'Örnek satır',
    chars: 'karakter',
    previewWarnings: {
      text_field_not_found: 'Hiçbir satırda bu alan yok; korpus boş çıkardı. Doğru alanı seçin:',
      text_field_missing_in_some_rows: 'Bazı satırlarda bu alanda metin yok; atlanacaklar.',
      no_chunks: 'Bu ayarlarla hiç parça üretilmiyor.',
      context_not_applied:
        'Bağlam istendi ama hiçbir parçaya eklenemedi: alanlar boş veya başlık parça bütçesine sığmıyor.',
      context_dominates:
        'Bağlam parçanın üçte birinden fazlasını kaplıyor. Aynı önek tekrarlandıkça gömmeler yakınsar ve anlamsal arama zayıflar.',
      overlap_over_half:
        'Çakışma parça boyutunun yarısından fazla: indeks ve gömme maliyeti yaklaşık iki katına çıkar.',
      overlap_ineffective:
        '{{overlap}} karakterlik çakışma neredeyse hiç uygulanmıyor: belge içindeki sınırların yalnızca %{{percent}} kadarında gerçekten çakışma var. Çakışma tam cümle taşır ve cümleleriniz yapılandırılan değerden uzun; değeri artırın ya da parçaların çakışmayacağını kabul edin.',
      overlap_clamped_by_context:
        'Bağlam öneki parça bütçesini daraltıyor; çakışma {{overlap}} karakterden {{applied}} karaktere indirildi.',
    },
    indexes: 'İndeksler',
    createIndex: 'Bir modelle indeksle',
    indexLabel: 'Etiket',
    indexLabelHint: 'Bu indekse verdiğiniz ad, örneğin "taban model" veya "v3 ince ayarlı".',
    model: 'Gömme modeli',
    dimensions: 'Boyut',
    embedded: 'Gömülen',
    querySets: 'Sorgu kümeleri',
    createQuerySet: 'Sorgu kümesi oluştur',
    fromDataset: 'Veri setinden oluştur',
    fromDatasetHint:
      'İlgi etiketleri elle yazılmaz: her sorunun ilgili parçaları, sorunun kaynak metni kolonundaki metnin korpustaki parçalarıdır. Kaynak metin, korpusun kurulduğu metinle aynı olmalıdır (boşluk farkları önemsizdir).',
    fromDatasetSplit: 'Bölüm',
    fromDatasetSplitHint:
      'İnce ayarlı bir modeli ölçecekseniz test bölümünü seçin: eğitimde görülen sorular ezberden cevaplanır ve ölçüm şişer.',
    fromDatasetAllSplits: 'Tüm bölümler',
    queryField: 'Soru kolonu',
    sourceField: 'Kaynak metin kolonu',
    referenceField: 'Referans cevap kolonu (isteğe bağlı)',
    fromDatasetLimit: 'En fazla sorgu',
    fromDatasetCreated: '{{used}} sorguluk küme oluşturuldu',
    fromDatasetStats:
      '{{rows}} satır okundu · {{matched}} eşleşti · {{unmatched}} eşleşmedi · {{empty}} boş · {{used}} sorgu ({{documents}} belge)',
    querySetName: 'Sorgu kümesi adı',
    queries: 'sorgu',
    queriesJson: 'Sorgular (JSON)',
    queriesJsonHint:
      '{"query": "...", "relevant_chunk_ordinals": [12, 40], "reference_answer": "..."} listesi. Sıra numaraları bu korpusta bulunmalıdır; reference_answer isteğe bağlıdır (uçtan uca ölçümde yanıt buna karşı puanlanır).',
    queriesJsonInvalid:
      'Sorgular geçerli JSON değil; hiçbir şey gönderilmedi. Parantezleri, virgülleri ve tırnakları denetleyin.',
    answerSession: 'Yanıt üreten oturum',
    answerSessionHint:
      'Seçilirse getirilen ilk N parçayla oturum her sorguya yanıt üretir; referans yanıtı olan sorgular puanlanır (ROUGE-L, tam eşleşme).',
    noAnswerSession: 'Yanıt üretme (yalnızca getirme)',
    contextTopN: 'Bağlama giren parça',
    contextTopNHint:
      '0: bağlamsız (kapalı kitap) taban çizgisi. Soru getirilen parça olmadan sorulur; aynı sorgu ve puanlamayla RAG’in ne kazandırdığını gösterir.',
    answerMaxTokens: 'Yanıt (token)',
    systemPrompt: 'Sistem istemi',
    systemPromptHint: 'Boş bırakılırsa: yalnızca bağlamdan yanıtla; yanıt bağlamda yoksa söyle.',
    endToEnd: 'uçtan uca',
    answerColumn: 'Yanıt ROUGE-L (norm.)',
    answers: {
      support: 'Kaynak desteği (ort.)',
      supportShort: 'Kaynak desteği {{value}}',
      unsupportedNumbers: 'Kaynakta olmayan sayı içeren cevap',
      unsupportedNumbersList: 'Kaynakta olmayan sayılar: {{numbers}}',
      groundingHint:
        'Kaynak desteği: cevaptaki içerik kelimelerinin modele verilen parçalarda geçme oranı. Kaynakta olmayan sayı: cevapta geçip parçaların hiçbirinde geçmeyen sayı. İkisi de kelime düzeyinde bir denetimdir, anlam denetimi değildir; işaretli cevapları okuyun.',
      groundingHintClosedBook:
        'Kapalı kitapta model parça görmedi; cevap yine getirilen ilk {{count}} parçaya karşı denetlendi. Düşük destek ve kaynakta olmayan sayılar, cevabın korpusla tutarsız olduğunu gösterir.',
      title: 'Yanıt kalitesi',
      description:
        '{{scored}}/{{queries}} sorgu referansla puanlandı · {{model}} · bağlamda {{topN}} parça',
      descriptionClosedBook:
        '{{scored}}/{{queries}} sorgu referansla puanlandı · {{model}} · bağlamsız (kapalı kitap)',
      rougeL: 'ROUGE-L',
      rougeLNormalized: 'ROUGE-L (normalize)',
      exactMatchNormalized: 'Tam eşleşme (normalize)',
      normalizedShort: 'norm.',
      exactMatch: 'Tam eşleşme',
      latencyP50: 'Gecikme p50 (ms)',
      latencyP95: 'Gecikme p95 (ms)',
      failed: 'Yanıtsız sorgu',
      tokens: 'Ort. yanıt (token)',
    },
    modelAnswer: 'Model yanıtı',
    referenceAnswer: 'Referans yanıt',
    answerError: 'Yanıt üretilemedi',
    noReference: 'Referans yok; puanlanmadı.',
    evaluate: 'Değerlendir',
    evaluations: 'Değerlendirmeler',
    topK: 'İlk K',
    reranker: 'Yeniden sıralayıcı (isteğe bağlı)',
    rerankerHint:
      'Cross-encoder adayları yeniden sıralar. Ayrı ölçmek, ek maliyetin karşılığını verip vermediğini yanıtlar.',
    rerankTopN: 'Yeniden sıralanacak aday',
    noReranker: 'Yok (yalnızca getirme sırası)',
    rerankTopNHint:
      'İlk K’dan küçük olamaz. Hukuk korpusunda 30 aday ölçüldü: ilk 5’te 0,898 → 0,968.',
    reranked_one: 'yeniden sıralandı · {{count}} aday',
    reranked_other: 'yeniden sıralandı · {{count}} aday',
    compare: 'İki değerlendirmeyi karşılaştır',
    metric: 'Metrik',
    baseline: 'Taban',
    candidate: 'Aday',
    delta: 'Fark',
    relative: 'Göreli',
    runComparison: 'Karşılaştır',
    sameQuerySetRequired:
      'İki değerlendirme aynı sorgu kümesini kullanmalıdır; aksi halde sayılar karşılaştırılabilir değildir.',
    statuses: {
      pending: 'Bekliyor',
      running: 'Çalışıyor',
      ready: 'Hazır',
      failed: 'Başarısız',
      queued: 'Kuyrukta',
      completed: 'Tamamlandı',
      cancelled: 'İptal edildi',
    },
    devices: {
      cuda: 'GPU',
      cpu: 'CPU',
      mps: 'Apple GPU',
    },
    deviceHint: 'Gömme ve yeniden sıralamanın çalıştığı cihaz',
    cancel: 'İptal et',
    cancelPending: 'İptal isteniyor…',
    cancelIndexTitle: 'İndeksleme iptal edilsin mi?',
    cancelIndexDescription:
      'Çalışan gömme konteyneri durdurulur. Yeni vektörler yazılmaz; indeksin önceki vektörleri silinmez.',
    cancelEvaluationTitle: 'Değerlendirme iptal edilsin mi?',
    cancelEvaluationDescription:
      'Çalışan konteyner durdurulur ve sonuç yazılmaz. Aynı ölçümü sonra yeniden başlatabilirsiniz.',
    cancelConsequence: 'Kuyruktaki iş hemen iptal edilir; çalışan iş birkaç saniye içinde durur.',
    emptyTitle: 'Henüz korpus yok',
    emptyBody: 'Ölçümü başlatmak için doğrulanmış bir veri seti versiyonundan korpus oluşturun.',
    notServing:
      'Burası ölçüm ve geliştirmedir, servis değil: arama ucu yalnızca Akort API’si üzerinden ve yetkiyle çağrılır. Yanıt üretimi uçtan uca ölçümde ve belgelerle sohbette, seçilen çıkarım oturumuyla yapılır.',
    perQuery: 'Sorgu bazında',
    retrieved: 'Getirilen',
    expected: 'Beklenen',
    hit: 'İsabet',
    miss: 'Iskaladı',
    notMeasured: 'Ölçülmedi',
    measuredAtK: 'top_k={{k}} ile ölçüldü',
    comparedAtK: 'top_k 10’dan küçük; nDCG ve MRR @{{k}} üzerinden karşılaştırılıyor.',
    noPrefix: 'yok',
    embedding: {
      title: 'İndeks ayrıntısı: {{label}}',
      description:
        'Vektörlerin nasıl üretildiği. İki indeksin skorları ancak bunlar aynıysa karşılaştırılabilir.',
      pickHint: 'Vektörlerin nasıl üretildiğini görmek için bir indekse tıklayın.',
      notRecorded:
        'Bu indeks vektörlerin nasıl üretildiğini kaydetmiyor (bu ölçümden önce kurulmuş ya da henüz kurulmamış).',
      normalized: 'Normalize vektörler',
      prefixPolicy: 'Önek politikası',
      prefixPolicies: {
        e5: 'e5 önekleri ("passage: " / "query: ")',
        none: 'Önek yok',
      },
      passagePrefix: 'Parça öneki',
      queryPrefix: 'Sorgu öneki',
      maxSeqLength: 'Modelin azami dizi uzunluğu (token)',
      truncated: 'Kesilen parçalar',
      truncatedValue: '{{total}} parçanın {{truncated}} tanesi ({{percent}})',
      seenFraction: 'Modelin bir parçada gördüğü ortalama pay',
      truncatedWarning:
        'Bazı parçalar modelin okuyabileceğinden uzun: sonları gömmeye hiç girmiyor. Daha küçük parça ya da daha uzun bağlamlı bir model kullanın.',
    },
  },
  inference: {
    rag: {
      support: 'Kaynak desteği {{value}}',
      unsupportedNumbers:
        'Kaynakta olmayan sayılar: {{numbers}} — cevabı kaynaklarla karşılaştırın',
      title: 'Belgelerle sohbet',
      description:
        'Bir RAG indeksi seçilirse her mesajda indeksten ilgili parçalar getirilir ve isteme eklenir; cevabın altında kaynaklar görünür. İstem, RAG değerlendirmesindeki ile aynıdır.',
      corpus: 'Korpus',
      off: 'Kapalı (yalnız model)',
      index: 'İndeks',
      indexHint:
        'Sorgu, indeksi kuran modeli sunan bir gömme oturumunda gömülür; yoksa sohbet hazırlamayı önerir.',
      mode: 'Arama yolu',
      modes: {
        hybrid: 'Hibrit (vektör + kelime)',
        vector: 'Yalnız vektör',
        keyword: 'Yalnız kelime',
      },
      topK: 'Getirilen parça',
      topKHint: 'İsteme konan parça sayısı. Ölçülen en iyi değer 5.',
      rerank: 'Yeniden sırala',
      rerankHint:
        'Adaylar bir yeniden sıralama modeliyle (ör. bge-reranker-v2-m3) puanlanır; hazır bir yeniden sıralama oturumu gerekir. Ölçülen en iyi kurgu: hibrit arama + 30 adayın yeniden sıralanması.',
      rerankTopN: 'Yeniden sıralanacak aday',
      sources_one: '{{count}} kaynak',
      sources_other: '{{count}} kaynak',
      needEmbed:
        'Bu indeksin modelini ({{model}}) sunan hazır bir gömme oturumu yok. Hazırlandığında bu mesajı yeniden gönderin.',
      needRerank:
        'Hazır bir yeniden sıralama oturumu yok. Hazırlayın ya da yeniden sıralamayı kapatın.',
      prepareEmbed: 'Gömme oturumunu hazırla',
      prepareRerank: 'Yeniden sıralama oturumunu hazırla',
      embedName: 'Belgelerle sohbet · gömme',
      rerankName: 'Belgelerle sohbet · yeniden sıralama',
      preparing:
        'Oturum kuyruğa alındı. Oturumlar sayfasında hazır olduğunu gördüğünüzde mesajı yeniden gönderin.',
      cannotPrepare:
        'Bu indeksin modeli katalogda bulunamadı; gömme oturumunu Oturumlar sayfasından elle açın.',
    },
    pooling: {
      embedTitle: 'Gömme sınaması',
      embedDescription:
        'Bu oturum metin üretmez; metni vektöre çevirir. İki metnin vektörleri arasındaki kosinüs benzerliğini görün.',
      embedFirst: 'Birinci metin',
      embedSecond: 'İkinci metin',
      embedRun: 'Benzerliği hesapla',
      rerankTitle: 'Yeniden sıralama sınaması',
      rerankDescription:
        'Bu oturum metin üretmez; bir soruyla her belgenin ne kadar ilgili olduğunu puanlar.',
      rerankFirst: 'Soru',
      rerankSecond: 'Belgeler',
      rerankRun: 'Belgeleri puanla',
      similarity: 'Kosinüs benzerliği: {{value}}',
      dimensions: 'Vektör boyutu: {{count}}',
      usedBy:
        'Belgelerle sohbet bu oturumu kullanır: sorgunun gömmesi ya da adayların puanı buradan gelir.',
      oneLineEach: 'Her satır bir belge.',
    },
    probe: {
      title: 'Talimat izleme sınaması',
      description:
        'Sabit bir sınama seti oturuma gönderilir: dil ("Answer only in English."), biçim (madde, numaralı liste, JSON, büyük harf, önek) ve uzunluk talimatları; kimi sistem isteminde, kimi kullanıcı mesajında. Her cevap açık bir kuralla denetlenir.',
      howItWorks:
        'Sıcaklık 0 ile 12 istek sırayla gider; aynı model aynı sonucu verir. Dil, sık kullanılan kelimelerin sayımıyla ayırt edilir. Taban modeli ve ince ayarlı modeli aynı setle sınayıp karşılaştırın.',
      start: 'Sınamayı başlat',
      started: 'Sınama kuyruğa alındı',
      empty: 'Bu oturumda henüz sınama yok.',
      running: 'Sınama sürüyor: {{done}}/{{total}}',
      summary:
        '{{passed}}/{{total}} talimata uydu · sistem isteminde {{system}} · kullanıcı mesajında {{user}}',
      passed: 'Uydu',
      failed: 'Uymadı',
      noAnswer: 'Yanıt yok',
      compareTitle: 'Bu projedeki sınamalar',
      compareHint:
        'Aynı sınama seti farklı oturumlarda: taban ile ince ayarlı modeli yan yana görün.',
      columns: {
        probe: 'Sınama',
        answer: 'Cevap',
        verdict: 'Sonuç',
        model: 'Model',
        score: 'Toplam',
        when: 'Tarih',
      },
      categories: {
        language: 'Dil',
        format: 'Biçim',
        length: 'Uzunluk',
      },
      placements: {
        system: 'sistem istemi',
        user: 'kullanıcı mesajı',
      },
    },
    relaunch: 'Aynı ayarlarla yeniden hazırla',
    relaunched: 'Yeni oturum aynı ayarlarla kuyruğa alındı',
    queue: {
      position: 'Sırada {{position}}.',
      starting: 'Başlatma işi çalışıyor',
      behind: 'önünde çalışan: {{running}}',
      kinds: {
        training: 'eğitim',
        session_start: 'oturum başlatma',
        evaluation: 'değerlendirme',
        export: 'dışa aktarma',
        rag_index: 'RAG indeksleme',
        rag_evaluation: 'RAG değerlendirmesi',
        other: 'başka bir iş',
      },
    },
    capacity: {
      title: 'Bellek kapasitesi',
      description:
        'Bu motorda (transformers) her oturum ayrı bir süreç ve modelin tam bir kopyasıdır; pay ayırmaz. Yeni oturum, ölçülen boş belleğe sığmazsa açılmaz.',
      sessions: 'Açık oturum: {{count}} · tahmini bellek {{estimate}}',
      host: 'Ölçülen boş bellek {{available}} / {{total}} · sistem payı {{reserve}} · takas {{swap}} · ölçüm {{time}}',
      tight:
        'Boş bellek sistem payına çok yakın: yeni oturum açılamayabilir. Kullanmadığınız bir oturumu durdurun.',
      swapping:
        'Takas kullanımı yüksek ({{swap}}): belleğin bir kısmı diske taşınmış. Açık oturumların sayfaları da takastaysa üretim yavaşlar. Kullanmadığınız oturumları ve uygulamaları kapatın.',
      notMeasured:
        "Boş bellek ölçülmedi (host worker'ın nabzı yok ya da eski). Ölçüm olmadan bellek denetimi yapılmaz.",
    },
    title: 'Çıkarım',
    subtitle: 'Modeli bir oturumda açın: deneyin, ölçün, raporlayın.',
    notServing:
      "Geliştirme amaçlıdır: oturum sınırlı süre açık kalır, uç Akort API'sinin arkasındadır ve kurumlara servis edilmez.",
    unsupported: 'Bu kurulumda çıkarım oturumu açılamaz',
    unsupportedReason:
      "Demo (mock) sağlayıcısında gerçek bir model yüklenmez. NVIDIA'da local-docker (vLLM), Mac'te local-process (transformers) gerekir.",
    noProject: 'Oturumları görmek için bir proje seçin.',
    newSession: 'Yeni oturum',
    sessions: 'Oturumlar',
    empty: 'Henüz oturum yok',
    emptyHint:
      'Bir taban modeli ya da eğittiğiniz bir model versiyonunu açın; sohbet ekranında deneyin, kapasitesini ölçün, değerlendirme setlerini ona karşı koşun.',
    remaining: '{{minutes}} dk kaldı',
    expired: 'süre doldu',
    engines: {
      vllm: 'vLLM',
      'tensorrt-llm': 'TensorRT-LLM',
      llama_cpp: 'llama.cpp',
      transformers: 'transformers',
      pooling: 'sentence-transformers',
      none: 'motor yok',
    },
    engineReasons: {
      requested: 'elle seçildi',
      only_engine: 'bu kurulumdaki tek motor',
      adapter_weights: 'otomatik: taban + LoRA yalnızca vLLM ile sunulur',
      vllm_settings: 'otomatik: vLLM’e özgü bir ayar seçildi',
      measured:
        'otomatik, ölçüme göre: {{concurrency}} istekte vLLM {{vllm}}, TensorRT-LLM {{trt}} token/s',
      not_measured: 'otomatik: bu model iki motorda da ölçülmedi, vLLM',
      gguf_weights: 'GGUF ağırlığı yalnızca llama.cpp ile sunulur',
    },
    statuses: {
      queued: 'Kuyrukta',
      starting: 'Yükleniyor',
      ready: 'Hazır',
      stopping: 'Duruyor',
      stopped: 'Durduruldu',
      failed: 'Başarısız',
    },
    columns: {
      name: 'Oturum',
      model: 'Model',
      engine: 'Motor',
      status: 'Durum',
      memory: 'Bellek payı',
      remaining: 'Kalan süre',
      created: 'Oluşturuldu',
    },
    memory: {
      title: 'Bellek payı',
      unified:
        'Birleşik bellek: oturumların toplam payı tavanı aşamaz; işletim sistemi ve platform da aynı havuzu kullanır.',
      discrete: 'Ayrık GPU: payı GPU belleğine göre hesaplanır.',
      used: 'Açık oturumlara ayrılan pay {{used}} (tavan {{cap}}).',
      hint: 'Oturum açık oldukça sonraki işler bu kadar az bellekle başlar; bir iş için en az {{min}} kalmalı.',
    },
    form: {
      title: 'Çıkarım oturumu aç',
      description:
        'Model bir motor içinde yüklenir ve süre dolana kadar açık kalır. Motor ayarları beyaz listelidir; serbest bayrak yazılamaz.',
      name: 'Oturum adı',
      namePlaceholder: 'ör. qwen türkçe deneme',
      source: 'Kaynak',
      sources: {
        base_model: 'Taban model',
        model_version: 'Model versiyonu',
      },
      baseModel: 'Taban model',
      modelVersion: 'Model versiyonu',
      versionHint:
        "Versiyonun checkpoint'i taban modelin üzerine yüklenir (LoRA ya da tam ağırlık).",
      weights: 'Ağırlıklar',
      weightChoices: {
        auto: 'Otomatik',
        adapter: 'Taban + LoRA',
        merged: 'Birleştirilmiş',
      },
      weightsMergedReady:
        '{{target}} dışa aktarımı hazır ({{date}}). Otomatik onu sunar: LoRA çalışırken uygulanmaz, eşzamanlı isteklerde daha hızlıdır ve taban modelin indirilmesi gerekmez.',
      weightsNoMerged:
        'Bu versiyonun birleştirilmiş dışa aktarımı yok; oturum taban model + LoRA ile açılır. Eşzamanlı isteklerde daha hızlı sunum için versiyondan Birleştirilmiş safetensors ya da vLLM’e hazır dışa aktarımı alın.',
      weightsOpenVersion: 'Versiyona git',
      engine: 'Motor',
      engineChoices: {
        auto: 'Otomatik',
        vllm: 'vLLM',
        'tensorrt-llm': 'TensorRT-LLM',
      },
      engineHint:
        'Otomatik: bu model aynı ağırlıkla iki motorda da kapasite ölçümünden geçtiyse TensorRT-LLM ancak en az %5 daha hızlıysa seçilir; aksi halde ve ölçüm yoksa vLLM.',
      engineTrtNote:
        'TensorRT-LLM tam model sunar: LoRA versiyonunda birleştirilmiş dışa aktarım gerekir. Gelişmiş vLLM ayarlarının bu motorda karşılığı yoktur; gizlendiler.',
      noBaseModels: 'Katalogda oturumda sunulabilen (metin üreten) taban model yok.',
      noVersions: 'Bu projede metin üreten bir model versiyonu yok.',
      inferenceOnly: 'yalnızca vLLM',
      ggufNote:
        'Bu bir GGUF modeli ({{quantization}}, {{size}}): oturum llama.cpp ile açılır. Bellek payı dosya boyutu ve KV önbelleğinden hesaplanır; vLLM ayarları uygulanmaz. Eşzamanlı istek sayısı llama.cpp’nin yuva sayısıdır; her istek bağlam uzunluğunun tamamını kullanabilir.',
      ggufNoImage:
        'Bu GGUF modelini açacak llama.cpp motoru bu makinede yok. GPU düğümünde imajı derleyin: make build-inference-llamacpp.',
      ggufNoBinary:
        'Bu GGUF modelini açacak llama-server bu makinede bulunamadı. Mac’te brew install llama.cpp ile kurun ya da .env’de LLAMA_SERVER_BIN’i verin, sonra host worker’ı yeniden başlatın.',
      addLocalModel: 'Yerel bir modeli (GGUF ya da Hugging Face klasörü) kataloğa ekleyin',
      inferenceOnlyHint:
        'Bu model yalnızca vLLM ile sunulur (NVIDIA, local-docker). Bu kurulumun motoru transformers.',
      preset: 'Hazır ayar',
      presets: {
        default: 'Varsayılan',
        'spark-qwen36-nvfp4': 'DGX Spark · Qwen3.6-35B-A3B NVFP4',
      },
      presetSource: 'Kaynak: {{source}}',
      presetModel: 'Bu hazır ayar {{model}} için yazıldı; seçilen modelde bayraklar uymayabilir.',
      poolingNote:
        'Bu bir gömme / yeniden sıralama modeli: oturum metin üretmez, sentence-transformers ile vektör ya da puan döndürür (RAG indeksiyle aynı kütüphane). Bağlam, bellek payı ve paralellik ayarları uygulanmaz. Belgelerle sohbet bu oturumu kullanır.',
      transformersNote:
        'Bu kurulumda transformers motoru kullanılır (Mac): bellek payı, önek önbelleği ve paralellik ayarları uygulanmaz; istekler sırayla işlenir.',
      maxModelLen: 'Bağlam uzunluğu (token)',
      maxModelLenHint:
        'Modelin tek seferde görebildiği en fazla token: sistem istemi + konuşmanın tamamı + yanıt. Büyüdükçe KV cache daha çok bellek ister.',
      ttl: 'Ömür (dakika)',
      ttlHint: 'Süre dolunca oturum kendiliğinden durur ve belleği boşaltır (en fazla {{max}} dk).',
      memoryShare: 'Bellek payı',
      memoryShareHint:
        'Motorun ayırdığı GPU belleği oranı (ağırlıklar + KV cache). Bu oturumla birlikte işlere kalan pay: {{left}} (bir iş için en az {{min}}). Kaydırıcıya dokunmazsanız pay, model gerektiriyorsa kendiliğinden yükseltilir.',
      memoryOverbooked:
        'Bu kadar pay kalmadı: açık oturumlardan sonra en fazla {{room}} (tavan {{cap}}).',
      memoryOverbookedJobs:
        'Bu kadar pay kalmadı: açık oturumlar ve koşan işlerin ayırdığı belleğin ({{jobs}}) ardından en fazla {{room}}.',
      maxNumSeqs: 'Eşzamanlı dizi',
      maxNumSeqsHint:
        'Motorun aynı anda işlediği istek sayısı. Artırmak toplam verimi yükseltir; her dizi KV cache’ten pay alır.',
      kvCacheDtype: 'KV cache tipi',
      kvCacheDtypeHint:
        'fp8: token başına önbellek belleğini yarıya indirir; aynı bellekte daha uzun bağlam ya da daha çok istek sığar, doğruluk biraz düşebilir.',
      dtype: 'Veri tipi',
      dtypeHint:
        'Ağırlıkların hesaplandığı sayı tipi. Otomatik: modelin kayıtlı tipi. float16 yalnızca bfloat16 desteklemeyen eski GPU’lar içindir.',
      auto: 'Otomatik',
      advanced: 'Gelişmiş motor ayarları',
      advancedHint: 'Her alan bilinen bir vLLM bayrağına çevrilir; kapsayıcı da listeyi denetler.',
      trustRemoteCode: 'Model deposundaki kodu çalıştır (trust_remote_code)',
      trustRemoteCodeHint:
        'Yalnızca güvendiğiniz modellerde açın: depodaki Python kodu çalıştırılır.',
      prefixCaching: 'Önek önbelleği',
      prefixCachingHint:
        'Aynı başlangıcı (ör. uzun bir sistem istemi) paylaşan isteklerde o kısmın hesabı yeniden kullanılır; ilk token süresi kısalır.',
      chunkedPrefill: 'Parçalı prefill',
      chunkedPrefillHint:
        'Uzun istemler parça parça işlenir; tek bir uzun istem diğer isteklerin yanıt üretimini bekletmez.',
      languageModelOnly: 'Yalnızca dil modeli',
      languageModelOnlyHint:
        "Çok kipli modelde görüntü kodlayıcısını yüklemez; KV cache'e yer açar.",
      enforceEager: 'CUDA graph kullanma (eager)',
      enforceEagerHint:
        'Açılış hızlanır ve bellek azalır, üretim biraz yavaşlar. Bellek darken ya da hata ayıklarken açın.',
      attentionBackend: 'Dikkat çekirdeği',
      attentionBackendHint:
        'Dikkat hesabını yapan GPU çekirdeği. Otomatik: motor donanıma göre seçer; yalnızca bir çekirdek hata verirse değiştirin.',
      moeBackend: 'MoE çekirdeği',
      moeBackendHint:
        'Uzman karışımı (MoE) modellerde uzman katmanlarını çalıştıran çekirdek. Yoğun (dense) modellerde etkisi yoktur.',
      reasoningParser: 'Düşünce ayrıştırıcı',
      reasoningParserHint:
        'Akıl yürüten modellerin (Qwen3, DeepSeek-R1) düşünce metnini yanıttan ayırır; sohbette ayrı gösterilir.',
      toolCallParser: 'Araç çağrısı ayrıştırıcı',
      toolCallParserHint:
        'Modelin araç (fonksiyon) çağrılarını OpenAI biçimine çevirir; model ailesine uygun olanı seçin.',
      autoToolChoice: 'Otomatik araç seçimi',
      autoToolChoiceHint:
        'İstekte araç tanımlıysa model aracı kendi çağırabilir. Bir araç çağrısı ayrıştırıcı gerektirir.',
      prepare: 'Hazırla',
      preparedHint: 'Oturum arka planda hazırlanıyor; durumunu listede izleyebilirsiniz.',
      sameModel: 'Bu model zaten açık bir oturumda',
      sameModelHint:
        "Aynı modelin ikinci kopyası belleği iki kat harcar ve işi hızlandırmaz: vLLM'de tek oturum eşzamanlı isteklere zaten hizmet eder, Mac'te iki kopya aynı GPU'yu paylaşır. Mevcut oturumu kullanmak için tıklayın; farklı ayar (ör. bağlam uzunluğu) gerekiyorsa yine de yeni oturum açabilirsiniz.",
      submit: 'Hazırla ve aç',
      started: 'Oturum kuyruğa alındı',
      shareRaised: 'Bellek payı modelin ihtiyacına göre {{share}} yapıldı.',
    },
    detail: {
      relaunched: 'Yeni oturum aynı ayarlarla kuyruğa alındı',
      back: 'Oturumlar',
      evaluate: 'Değerlendir',
      report: 'Rapor (zip)',
      stop: 'Durdur',
      stopRequested: 'Durdurma istendi',
      delete: 'Sil',
      deleteTitle: 'Oturumu sil',
      deleteDescription:
        'Oturumun kaydı silinir. Ona karşı koşulan değerlendirmeler ve kapasite ölçümlerinin kayıtları kalır; ölçümler artık bu sayfada görünmez, API’den (/v1/inference/benchmarks) okunabilir.',
      deleted: 'Oturum silindi',
      queued: 'Oturum GPU kuyruğunda; önündeki iş bitince başlar.',
      starting: 'Model yükleniyor. Büyük modellerde bu birkaç dakika sürebilir.',
      notReady: 'Oturum hazır değil; sohbet hazır olunca açılır.',
      failed: 'Oturum başarısız',
      model: 'Model',
      engine: 'Motor',
      servedName: 'Model adı (API)',
      weights: 'Ağırlık',
      weightKinds: {
        merged: 'Birleştirilmiş dışa aktarım',
        lora: 'Taban + LoRA',
        full: "Tam model checkpoint'i",
      },
      memory: 'Bellek payı',
      memoryNone: 'ayrılmadı',
      loadSeconds: 'Yükleme süresi',
      seconds: '{{seconds}} sn',
      remaining: 'Kalan süre',
      readyAt: 'Hazır oldu',
      expiresAt: 'Bitiş',
      ttl: 'Ömür',
      minutes: '{{minutes}} dk',
      config: 'Motor ayarları',
      logs: 'Motor çıktısı',
      logsLive: 'Son satırlar; birkaç saniyede bir yenilenir.',
      noLogs: 'Henüz çıktı yok.',
      tabs: {
        check: 'Sınama',
        playground: 'Sohbet',
        probe: 'Talimat sınaması',
        benchmark: 'Kapasite ölçümü',
        access: 'API erişimi',
        engine: 'Motor',
      },
    },
    playground: {
      title: 'Sohbet',
      hint: 'Konuşma bu tarayıcı sekmesinde saklanır; sunucuya kaydedilmez ve özetlenmez. Her mesajda tamamı gönderilir; bağlam dolarsa motor hata verir.',
      settings: 'Üretim ayarları',
      settingsHint:
        'Kaydet düğmesi yoktur: her değişiklik bir sonraki mesajdan itibaren geçerlidir ve bu sekmede saklanır. Önceki cevaplar değişmez.',
      system: 'Sistem istemi',
      systemChanged:
        'Sistem istemi bu konuşmanın ortasında değişti. Yeni istem bir sonraki mesajla gider, ama önceki cevaplar geçmişte kalır ve her istekte yeniden gönderilir; model eski kalıbı sürdürebilir. Temiz bir karşılaştırma için Temizle ile yeni konuşma başlatın.',
      systemPlaceholder: 'ör. Yalnızca Türkçe yanıt ver.',
      systemHint:
        'Modelin her yanıtta uyduğu talimat (rol, dil, biçim). Her mesajda konuşmanın başına eklenir ve bağlamdan yer kaplar. Küçük modeller (≈3B ve altı) dil ve biçim talimatına güvenilir uymaz; talimatı mesajın içine de yazın. Sistem istemi olmadan eğitilmiş ince ayarlı modeller de onu yok sayabilir.',
      message: 'Mesaj',
      placeholder: 'Bir şey sorun…',
      sendHint: 'Göndermek için ⌘/Ctrl + Enter',
      send: 'Gönder',
      stop: 'Durdur',
      clear: 'Temizle',
      maxTokens: 'En fazla token',
      maxTokensHint:
        'Tek bir yanıtın en fazla uzunluğu. Konuşmanın tamamı + yanıt oturumun bağlamına ({{max}} token) sığmalı.',
      temperature: 'Sıcaklık',
      temperatureHint:
        '0: her adımda en olası token seçilir; yanıt tutarlı ve tekrarlanabilir. ~0,7: dengeli. 1 ve üstü: daha çeşitli ama uydurma riski artar.',
      topP: 'Top-p',
      topPHint:
        'Model yalnızca olasılıkları toplamı p’ye ulaşan en olası token’lar arasından seçer. 1: top-p kısıtı yok. Sıcaklık 0 iken etkisizdir; genelde ikisinden yalnızca biri ayarlanır.',
      help: {
        title: 'Bu ayarlar ne işe yarar?',
        token:
          'Token: modelin metni böldüğü parça. Bir kelime çoğunlukla 1-3 token’dır; Türkçe metin İngilizceden daha çok token tutar.',
        context:
          'Bağlam (context): modelin tek seferde görebildiği toplam token. Sistem istemi, konuşmanın tamamı ve üretilecek yanıt buna sığmalı. Bu oturumda {{max}} token; oturum açılırken belirlenir.',
        memory:
          'Model önceki mesajları kendisi hatırlamaz: her istekte konuşmanın tamamı yeniden gönderilir. Konuşma uzadıkça bağlam dolar ve yanıt yavaşlar. Konuşma özetlenmez; dolunca Temizle ile yeni bir konuşma başlatın.',
        sampling:
          'Model her adımda bir sonraki token için olasılıklar üretir. Sıcaklık bu dağılımı keskinleştirir (düşük) ya da düzleştirir (yüksek); top-p düşük olasılıklı kuyruğu keser. Bilgi ve kod için düşük, beyin fırtınası için yüksek değer seçin. Burada olmayan ayarlar modelin kendi üretim yapılandırmasından (generation_config.json) gelir: Qwen2.5’te top_k 20 ve tekrar cezası 1,1 her istekte uygulanır.',
        stats:
          'Yanıtın altındaki sayılar: ilk token süresi (TTFT: gönderimden ilk parçanın gelmesine kadar), üretilen token sayısı ve akış hızı (token/sn). Süreler tarayıcıda, platformun vekili üzerinden ölçülür; ağ gecikmesi dahildir.',
      },
      you: 'Siz',
      assistant: 'Model',
      reasoning: 'Düşünce',
      empty: 'Model hazır. Bir mesaj yazın.',
      cancelled: 'Yanıt durduruldu.',
      stats: 'ilk token {{ttft}} ms · {{tokens}} token · {{rate}} token/sn',
      context: 'bağlam {{used}} / {{max}} token',
      contextNearFull: 'Bağlam dolmak üzere: Temizle ile yeni bir konuşma başlatın.',
      overflowHint:
        'Konuşma bağlamı aştıysa Temizle ile yeni bir konuşma başlatın ya da en fazla token değerini düşürün. Mesajınız yazma kutusuna geri kondu.',
    },
    benchmark: {
      title: 'Kapasite ölçümü',
      description:
        'Eşzamanlılık arttıkça toplam verim nasıl değişir? MoE modellerde toplu işleme kazancı yoğun modeldekinden düşük olabilir; kapasite planı tahminle değil bu ölçümle yapılır (DGX Spark kılavuzu, Faz 5).',
      transformersNote:
        'transformers motoru istekleri sırayla işler; eşzamanlılık verimi artırmaz. Gerçek kapasite ölçümü vLLM ile yapılır.',
      levels: 'Eşzamanlılık seviyeleri',
      requests: 'Seviye başına istek',
      inputTokens: 'İstem (token, yaklaşık)',
      outputTokens: 'Yanıt (token)',
      sharedPrefix: 'Ortak önek',
      sharedPrefixHint:
        'Açıksa tüm istemler aynı başlar ve önek önbelleği ölçümü iyileştirir. Kapalı: her istek baştan farklı (en kötü durum).',
      tooLong: 'İstem + yanıt oturumun bağlam uzunluğunu ({{max}} token) aşıyor.',
      start: 'Ölçümü başlat',
      running: 'Ölçüm sürüyor…',
      started: 'Ölçüm kuyruğa alındı',
      history: 'Ölçümler',
      empty: 'Bu oturumda henüz ölçüm yok.',
      result: 'Sonuç',
      config: 'eşzamanlılık {{levels}} · {{requests}} istek · ~{{input}}→{{output}} token',
      measuredTokens: 'Ölçülen istem ortalaması: {{tokens}} token',
      chartTitle: 'Toplam çıktı verimi (token/sn), eşzamanlılığa göre',
      chartUnit: 'token/sn',
      errors: 'İlk hatalar',
      statuses: {
        queued: 'Kuyrukta',
        running: 'Ölçülüyor',
        completed: 'Tamamlandı',
        failed: 'Başarısız',
      },
      columns: {
        concurrency: 'Eşzamanlılık',
        succeeded: 'Başarılı',
        ttft: 'İlk token p50 / p95 (ms)',
        latency: 'Gecikme p50 / p95 (ms)',
        decode: 'Akış başına (token/sn)',
        total: 'Toplam (token/sn)',
        speedup: "1'e göre",
      },
    },
    access: {
      title: 'OpenAI uyumlu uç',
      description:
        "Uç Akort API'sinin arkasındadır; motorun portu dışarı açılmaz. Kimlik: API token'ı ({{scope}} kapsamı).",
      tokenHint:
        "API token'ını Ayarlar'dan oluşturun ve AKORT_API_TOKEN ortam değişkenine koyun. Token bu sayfada gösterilmez.",
      tokensLink: 'API tokenları',
      python: 'Python (openai)',
      pythonHttpx: 'Python (httpx)',
      poolingLimits:
        'Desteklenen uçlar: /embeddings (gömme oturumu), /rerank (yeniden sıralama oturumu), /models. model alanı oturumun modeline sabitlenir; istek başına en çok 256 metin, her biri 16.000 karakter.',
      copy: 'Kopyala',
      copied: 'Kopyalandı',
      copyFailed: 'Kopyalanamadı; metni elle seçin.',
      limits:
        'Desteklenen uçlar: /chat/completions, /completions, /models. model alanı oturumun modeline sabitlenir; max_tokens bağlam uzunluğunu aşamaz.',
    },
  },

  insights: {
    nav: {
      main: 'Ana menü',
      sections: {
        data: 'Veri',
        experiment: 'Deney',
        model: 'Model',
        admin: 'Yönetim',
      },
      compare: 'Karşılaştır',
      toggleAdmin: 'Yönetim bölümünü aç veya kapat',
      runningBadge_one: '{{count}} eğitim çalışıyor',
      runningBadge_other: '{{count}} eğitim çalışıyor',
      pendingBadge_one: '{{count}} onay bekliyor',
      pendingBadge_other: '{{count}} onay bekliyor',
      allProjects: 'Tüm projeler',
      project: 'Proje',
      expand: 'Menüyü genişlet',
      collapse: 'Menüyü daralt',
      openMenu: 'Menüyü aç',
    },
    modelsView: {
      label: 'Model görünümü',
      byModel: 'Model bazında',
      allVersions: 'Tüm versiyonlar',
    },
    metric: {
      primary: 'Birincil metrik',
      notMeasured: 'ölçülmedi',
      lowerIsBetter: 'düşük daha iyi',
      higherIsBetter: 'yüksek daha iyi',
    },
    roadmap: {
      title: 'İlk modelinize 5 adım',
      progress: '{{done}}/5 tamamlandı',
      hide: 'Gizle',
      show: 'İlk model yol haritasını göster',
      completeTitle: 'Bu projede beş adımın hepsi tamam',
      completeBody:
        'Yinelemeye devam edin: yeni bir eğitim başlatın ya da elinizdekileri karşılaştırın.',
      states: { done: 'Tamam', current: 'Sıradaki adım', locked: 'Bekliyor' },
      steps: {
        project: {
          title: 'Proje',
          done: 'Etkin proje: {{name}}',
          todo: 'Projeler veriyi, eğitimleri ve modelleri birbirinden ayırır.',
          cta: 'Proje oluştur',
          locked: 'Önce bir proje gerekli',
        },
        data: {
          title: 'Veri seti',
          done_one: '{{count}} hazır veri seti',
          done_other: '{{count}} hazır veri seti',
          todo: 'Bir dosya yükleyin. Eğitim yalnızca doğrulanmış (hazır) bir versiyonla başlar.',
          pendingValidation:
            'Veri seti var ama hiçbirinin hazır versiyonu yok. Doğrulamayı kontrol edin.',
          cta: 'Veri seti oluştur',
          ctaValidation: 'Veri setlerine bak',
          locked: 'Önce bir proje gerekli',
        },
        train: {
          title: 'Eğitim',
          done_one: '{{count}} tamamlanmış eğitim',
          done_other: '{{count}} tamamlanmış eğitim',
          todo: 'Hazır bir veri setiyle eğitim başlatın.',
          cta: 'Eğitim başlat',
          locked: 'Önce hazır bir veri seti gerekli',
        },
        evaluate: {
          title: 'Değerlendirme',
          done_one: '{{count}} tamamlanmış değerlendirme',
          done_other: '{{count}} tamamlanmış değerlendirme',
          todo: 'Modele güvenmeden önce ayrılmış bir sette ölçün.',
          cta: 'Değerlendirmelere git',
          locked: 'Önce tamamlanmış bir eğitim gerekli',
        },
        export: {
          title: 'Dışa aktarım',
          done_one: '{{count}} tamamlanmış dışa aktarım',
          done_other: '{{count}} tamamlanmış dışa aktarım',
          todo: 'Laboratuvar dışında kullanmak için bir model versiyonunu dışa aktarın (GGUF, Ollama, zip…).',
          noVersion:
            'Dışa aktarım bir model versiyonu ister. Eğitimi başlatırken üretilecek model adını yazın.',
          cta: 'Versiyon seç',
          ctaNoVersion: 'Eğitimlere git',
          locked: 'Önce bir değerlendirme gerekli',
        },
      },
    },
    dashboard: {
      subtitle: 'Bu projede şimdi sizi bekleyenler',
      running: 'Şimdi çalışan',
      runningEmpty: 'Çalışan iş yok.',
      queue: 'Kuyruk: {{count}}',
      attention: 'Dikkat gerektirenler',
      allClear: 'Her şey yolunda. Dikkat gerektiren bir şey yok.',
      failedRuns_one: 'Son {{days}} günde {{count}} eğitim başarısız oldu',
      failedRuns_other: 'Son {{days}} günde {{count}} eğitim başarısız oldu',
      showFailed: 'Başarısız eğitimleri göster',
      pendingApprovals_one: '{{count}} onay ikinci kişiyi bekliyor',
      pendingApprovals_other: '{{count}} onay ikinci kişiyi bekliyor',
      openApprovals: 'Onayları aç',
      orphaned_one: '{{count}} işin worker bağlantısı koptu',
      orphaned_other: '{{count}} işin worker bağlantısı koptu',
      openInfrastructure: 'Altyapıyı aç',
      diskOver: 'Disk eşiği aşıldı. Yeni işler reddedilir.',
      diskNear: 'Disk eşiğe {{points}} puan uzakta',
      diskDetail: '{{used}} dolu · eşik {{threshold}} · checkpoint {{checkpoints}}',
      checkpointHint:
        'Silinebilir en büyük checkpoint alanları (eğitimi açın, Checkpoint’ler sekmesi):',
      checkpointRow: '{{count}} checkpoint, {{size}}',
      recentRuns: 'Son eğitimler',
      bestResults: 'Şablon başına en iyi sonuç',
      bestResultsHint: 'Son 30 gün, her şablonun birincil metriğine göre',
      bestEmpty: 'Son 30 günde ölçülmüş bir sonuç yok.',
      inventory: 'Bu projede',
      machine: 'Makine',
      promoted: 'Yayında',
      gpuHours: 'GPU saati',
      unknownError: 'Hata mesajı kaydedilmemiş.',
    },
    runs: {
      status: 'Durum',
      template: 'Şablon',
      allStatuses: 'Tüm durumlar',
      allTemplates: 'Tüm şablonlar',
      selectRun: '{{name}} seç',
      selectionFull: 'Aynı anda en fazla 5 eğitim karşılaştırılabilir.',
      selected_one: '{{count}} eğitim seçili',
      selected_other: '{{count}} eğitim seçili',
      compareSelected_zero: 'Karşılaştırmak için en az 2 eğitim seçin',
      compareSelected_one: 'Karşılaştırmak için bir eğitim daha seçin',
      compareSelected_other: '{{count}} eğitimi karşılaştır',
      clearSelection: 'Temizle',
    },
    compare: {
      runCount_one: '{{count}} eğitim',
      runCount_other: '{{count}} eğitim',
      pickTitle: 'Karşılaştırılacak eğitimleri seçin',
      pickBody:
        '2 ile 5 arası tamamlanmış eğitim seçin. Parametreler, eğriler ve “fark gerçek mi?” yan yana gösterilir.',
      pickEmpty: 'Bu projede henüz tamamlanmış eğitim yok.',
      pickRecent: 'Son 20 tamamlanmış eğitim',
      onlyDifferences: 'Yalnızca farklar',
      identicalHidden_one: '{{count}} aynı parametre gizlendi',
      identicalHidden_other: '{{count}} aynı parametre gizlendi',
      noDifferences: 'Tüm parametreler aynı.',
      systemMetrics: 'Sistem metrikleri',
      systemMetricsHint: 'Süre, hız, FLOP, epoch: sayaç, kalite ölçüsü değil.',
      curves: 'Grafikler',
    },
    exports: {
      version: 'Model versiyonu',
      unknownVersion: 'Bilinmeyen versiyon',
      size: 'Boyut',
      download: 'İndir',
      downloadFile: '{{name}} indir',
      folderOutput: 'Klasör çıktısı, ayrıntıya bakın',
      failureDetails: 'Ayrıntı',
      usage: 'Nasıl kullanılır',
      usageHint: 'Dosyaları tek bir klasöre indirin, sonra çalıştırın:',
      copy: 'Komutu kopyala',
      copied: 'Komut kopyalandı',
    },
    shortcuts: {
      title: 'Klavye kısayolları',
      subtitle: 'Kısayollar metin alanları dışında her yerde çalışır.',
      search: 'Kısayol ara',
      empty: 'Eşleşen kısayol yok.',
      open: 'Klavye kısayolları',
      palette: 'Komut paletini aç',
      help: 'Bu listeyi göster',
      close: 'Diyaloğu kapat',
      goTo: '{{page}} sayfasına git',
      labelChoose: 'Etiket seç',
      labelSave: 'Kaydet ve sonraki göreve geç',
      labelMove: 'Önceki veya sonraki görev',
      groups: {
        general: 'Genel',
        navigation: 'Gezinme',
        labeling: 'Etiketleme çalışma alanı',
      },
    },
    rag: {
      previewEmptyTitle: 'Önizleme için veri seti versiyonu seçin',
      previewEmptyBody: 'Parçalar soldaki ayarlardan canlı hesaplanır; hiçbir şey kaydedilmez.',
    },
    hardware: {
      unsupported: 'Desteklenmiyor',
      unsupportedHint: 'Engel bellek değil; bu donanımda gerekli bir yetenek eksik.',
    },
    login: {
      language: 'Arayüz dili',
    },
    datasets: {
      rows_one: '{{count}} satır',
      rows_other: '{{count}} satır',
    },
  },
  audit: {
    objectType: 'Nesne türü',
    allActions: 'Tüm işlemler',
    allObjects: 'Tüm nesneler',
    noRecords: 'kayıt yok',
    actions: {
      auth: {
        login: 'Giriş',
        login_failed: 'Başarısız giriş',
        logout: 'Çıkış',
        token_refresh: 'Oturum yenileme',
        login_rate_limited: 'Giriş hız sınırı aşıldı',
        refresh_reused: 'Kullanılmış oturum belirteci yeniden denendi (bütün oturumlar kapatıldı)',
        mfa_failed: 'Hatalı iki adımlı doğrulama kodu',
        mfa_locked: 'İki adımlı doğrulama kilitlendi (çok fazla hatalı kod)',
        password_verify_failed:
          'Oturumda hatalı mevcut parola (parola değiştirme ya da iki adımlı doğrulama)',
      },
      inference_session: {
        start: 'Çıkarım oturumu başlatma',
        stop: 'Çıkarım oturumu durdurma',
        delete: 'Çıkarım oturumu silme',
      },
      instruction_probe: {
        create: 'Talimat izleme sınaması',
      },
      inference_benchmark: {
        create: 'Kapasite ölçümü başlatma',
      },
      user: {
        create: 'Kullanıcı oluşturma',
        update: 'Kullanıcı güncelleme',
        role_change: 'Rol değişikliği',
        delete: 'Kullanıcı silme',
        password_change: 'Parola değişikliği (oturumlar kapatıldı)',
        mfa_enable: 'İki adımlı doğrulama açıldı',
        mfa_disable: 'İki adımlı doğrulama kapatıldı',
        mfa_reset: 'İki adımlı doğrulama yönetici tarafından sıfırlandı',
        mfa_recovery_codes: 'Yeni kurtarma kodları oluşturuldu',
      },
      project: {
        create: 'Proje oluşturma',
        update: 'Proje güncelleme',
        delete: 'Proje silme',
        archive: 'Proje arşivlendi',
        unarchive: 'Proje arşivden geri alındı',
        governance_update: 'Yönetişim ayarı değişikliği',
        member_add: 'Proje üyesi ekleme',
        member_remove: 'Proje üyesi çıkarma',
        member_role_change: 'Proje rolü değişikliği',
        access_denied: 'Projeye erişim reddedildi',
      },
      dataset: {
        datasheet_update: 'Datasheet güncellendi',
        create: 'Veri seti oluşturma',
        upload: 'Veri seti yükleme',
        delete: 'Veri seti silme',
        classification_change: 'Gizlilik sınıfı değişikliği',
        download_url: 'Veri seti indirme bağlantısı',
        import: 'Uzak veri seti içeri aktarma',
        preview: 'Kısıtlı veri önizlemesi',
        restricted_access: 'Kısıtlı veriye erişim',
      },
      hyperparameter_sweep: {
        create: 'Hiperparametre taraması başlatma',
        update: 'Tarama sıralama metriği değişikliği',
        cancel: 'Tarama iptali',
        delete: 'Tarama silme',
      },
      training_job: {
        create: 'Eğitim başlatma',
        cancel: 'Eğitim iptali',
        resume: 'Eğitime devam',
        retry: 'Eğitimi yeniden deneme',
        delete: 'Eğitim silme',
      },
      checkpoint: {
        delete: 'Checkpoint silme',
      },
      storage: {
        purge_unregistered: 'Kayıt dışı checkpoint nesneleri temizlendi',
      },
      model_version: {
        declarations_update: 'Model beyanları güncellendi',
        dossier_export: 'Uyum dosyası indirildi',
        create: 'Model versiyonu oluşturma',
        promote: 'Model terfisi',
        promote_override: 'Zorlamalı terfi',
        archive: 'Model arşivleme',
        delete: 'Model silme',
        status_change: 'Durum değişikliği',
      },
      export: {
        create: 'Export başlatma',
        cancel: 'Export iptali',
        delete: 'Export silme',
      },
      artifact: {
        download_url: 'Artifact indirme bağlantısı',
      },
      evaluation: {
        create: 'Değerlendirme başlatma',
        cancel: 'Değerlendirme iptali',
      },
      evaluation_suite: {
        delete: 'Değerlendirme seti silme (koşuları ve sonuçlarıyla)',
      },
      label_project: {
        create: 'Etiketleme projesi oluşturma',
        export: 'Etiket dışa aktarma',
        import: 'Etiket içe aktarma',
      },
      credential: {
        set: 'Kimlik bilgisi kaydetme',
        clear: 'Kimlik bilgisi silme',
        test: 'Kimlik bilgisi sınama',
      },
      rag_corpus: {
        create: 'Korpus oluşturma',
        delete: 'Korpus silme',
      },
      rag_index: {
        create: 'Retrieval indeksi oluşturma',
        cancel: 'Retrieval indekslemesi iptali',
      },
      rag_query_set: {
        create: 'Sorgu kümesi oluşturma',
      },
      base_model: {
        import: 'Kataloga model ekleme',
        delete: 'Katalogdan yerel model kaldırma',
      },
      local_model_upload: {
        start: 'Yerel model yüklemesi',
      },
      rag_evaluation: {
        create: 'Retrieval değerlendirmesi',
        cancel: 'Retrieval değerlendirmesi iptali',
      },
      api_token: {
        create: 'API token oluşturma',
        revoke: 'API token iptali',
      },
      approval: {
        request: 'Onay isteği',
        approve: 'Onay verildi',
        reject: 'Onay reddedildi',
        cancel: 'Onay isteği iptali',
      },
      audit: {
        export: 'Denetim kaydı dışa aktarma',
        retention_purge: 'Saklama süresi temizliği',
      },
      webhook: {
        create: 'Webhook oluşturma',
        update: 'Webhook güncelleme',
        delete: 'Webhook silme',
      },
      role: {
        create: 'Özel rol oluşturma',
        update: 'Özel rol güncelleme',
        delete: 'Özel rol silme',
      },
      permission: {
        denied: 'Yetki reddedildi',
      },
    },
    actionGroups: {
      base_model: 'Taban modeller',
      local_model_upload: 'Yerel model yüklemeleri',
      auth: 'Kimlik',
      user: 'Kullanıcılar',
      project: 'Projeler',
      dataset: 'Veri setleri',
      training_job: 'Eğitim',
      hyperparameter_sweep: 'Tarama',
      checkpoint: 'Checkpointler',
      model_version: 'Modeller',
      export: 'Export',
      artifact: 'Artifactler',
      evaluation: 'Değerlendirme',
      label_project: 'Etiketleme',
      credential: 'Kimlik bilgileri',
      rag_corpus: 'Retrieval korpusu',
      rag_index: 'Retrieval indeksi',
      rag_evaluation: 'Retrieval değerlendirmesi',
      api_token: 'API tokenları',
      approval: 'Onaylar',
      audit: 'Denetim',
      webhook: 'Webhooklar',
      evaluation_suite: 'Test setleri',
      inference_session: 'Çıkarım oturumları',
      inference_benchmark: 'Çıkarım ölçümleri',
      instruction_probe: 'Talimat sınamaları',
      rag_query_set: 'Retrieval sorgu kümeleri',
      storage: 'Depolama',
      permission: 'Yetki retleri',
      role: 'Roller',
    },
    objectTypes: {
      dataset: 'Veri seti',
      dataset_version: 'Veri seti versiyonu',
      training_job: 'Eğitim işi',
      hyperparameter_sweep: 'Hiperparametre taraması',
      checkpoint: 'Checkpoint',
      model_version: 'Model versiyonu',
      export: 'Export',
      export_job: 'Export işi',
      model_version_file: 'Model dosyası',
      project: 'Proje',
      user: 'Kullanıcı',
      artifact: 'Artifact',
      evaluation: 'Değerlendirme',
      credential: 'Kimlik bilgisi',
      rag_corpus: 'Retrieval korpusu',
      rag_index: 'Retrieval indeksi',
      rag_evaluation: 'Retrieval değerlendirmesi',
      label_project: 'Etiketleme projesi',
      api_token: 'API token',
      approval_request: 'Onay isteği',
      audit_log: 'Denetim kaydı',
      webhook: 'Webhook',
    },
    title: 'Denetim Kayıtları',
    subtitle: 'Kayıtlar değiştirilemez',
    action: 'İşlem',
    actor: 'Kullanıcı',
    object: 'Nesne',
    result: 'Sonuç',
    results: { success: 'Başarılı', denied: 'Reddedildi', error: 'Hata' },
    ip: 'IP',
    userAgent: 'Tarayıcı',
    timestamp: 'Zaman',
    detail: 'Detay',
    since: 'Başlangıç',
    until: 'Bitiş',
    emptyTitle: 'Kayıt bulunamadı',
    emptyBody: 'Filtreleri genişletmeyi deneyin.',
  },

  permissions: {
    users: {
      read: 'Kullanıcıları görme',
      manage: 'Kullanıcıları yönetme (oluşturma, rol, silme, MFA sıfırlama)',
    },
    roles: {
      read: 'Rolleri ve yetki kataloğunu görme',
      manage: 'Özel rol oluşturma ve düzenleme',
    },
    audit: {
      read: 'Denetim kayıtlarını okuma',
      export: 'Denetim kayıtlarını dışa aktarma',
    },
    credentials: {
      manage: 'Token ve sırları yönetme',
    },
    webhooks: {
      manage: 'Webhook yönetimi',
    },
    catalog: {
      manage: 'Taban model kataloğunu yönetme',
    },
    infrastructure: {
      read: 'Altyapı, kuyruk ve donanımı görme',
      operate: 'Altyapı işletimi (sahipsiz depolama temizliği)',
    },
    projects: {
      create: 'Proje oluşturma',
      read_all: 'Bütün projeleri okuma',
    },
    governance: {
      manage: 'Kurum geneli yönetişim',
    },
    api_tokens: {
      use: "Kendi API token'larını oluşturma",
    },
    project: {
      read: 'Projeyi okuma',
      update: 'Proje bilgilerini güncelleme',
      archive: 'Arşivleme ve arşivden çıkarma',
      delete: 'Projeyi silme',
      members: 'Üyeleri ve proje rollerini yönetme',
      governance: 'İki kişi kuralı ve kota',
    },
    dataset: {
      write: 'Veri seti yükleme ve düzenleme',
      delete: 'Veri seti ve hazır versiyon silme',
      restricted: 'Kısıtlı veri içeriğini görme',
    },
    labeling: {
      annotate: 'Etiketleme görevi yapma',
      manage: 'Etiketleme projesi yönetme',
    },
    training: {
      run: 'Eğitim ve tarama başlatma, iptal etme',
      delete: 'Eğitim, tarama ve checkpoint silme',
    },
    evaluation: {
      run: 'Değerlendirme ve test seti',
      delete: 'Test seti silme',
    },
    model: {
      write: 'Model versiyonu ve beyanlar',
      promote: 'Aşama yükseltme (production)',
      approve: 'Onay isteklerini karara bağlama',
      delete: 'Model versiyonu arşivleme',
    },
    export: {
      run: 'Dışa aktarım başlatma',
      delete: 'Dışa aktarım silme',
      publish: "Hugging Face Hub'a yayın",
    },
    rag: {
      run: 'RAG indeksi ve değerlendirmesi',
    },
    inference: {
      run: 'Çıkarım oturumu açma ve kapatma',
      use: 'Oturumla sohbet ve ölçüm',
    },
  },

  permissionResources: {
    users: 'Kullanıcılar',
    roles: 'Roller',
    audit: 'Denetim',
    credentials: 'Kimlik bilgileri',
    webhooks: 'Webhooklar',
    catalog: 'Model kataloğu',
    infrastructure: 'Altyapı',
    projects: 'Projeler',
    governance: 'Yönetişim',
    api_tokens: "API token'ları",
    project: 'Proje',
    dataset: 'Veri setleri',
    labeling: 'Etiketleme',
    training: 'Eğitim',
    evaluation: 'Değerlendirme',
    model: 'Modeller',
    export: 'Dışa aktarım',
    rag: 'RAG',
    inference: 'Çıkarım',
  },

  rolesPanel: {
    title: 'Roller ve yetkiler',
    description:
      'Hazır roller değiştirilemez; kurumunuza özel küresel ya da proje rolü tanımlayabilirsiniz.',
    create: 'Yeni rol',
    role: 'Rol',
    descriptionColumn: 'Açıklama',
    permissions: 'Yetki',
    assigned: 'Atanan',
    builtin: 'Hazır rol (değiştirilemez)',
    readOnly: 'Salt okunur',
    readOnlyHint: 'Bu role sahip hesap, proje rolü ne olursa olsun yalnızca okur.',
    noPermissions: 'Bu rolün yetkisi yok.',
    edit: 'Düzenle: {{title}}',
    delete: 'Sil: {{title}}',
    deleteWarning: 'Rol yalnızca hiçbir kullanıcıya ya da üyeliğe verilmemişse silinir.',
    deleted: 'Rol silindi: {{title}}.',
    created: 'Rol oluşturuldu: {{title}}.',
    updated: 'Rol güncellendi: {{title}}.',
    name: 'Ad (kimlik)',
    nameHint: 'Küçük harf, rakam, - ve _; sonradan değiştirilemez.',
    scope: 'Kapsam',
    titleField: 'Başlık',
    projectPermissionsHint:
      'Proje rolü yalnızca proje yetkisi taşır; projeyi okuma her zaman dahildir.',
    globalPermissionsHint: 'Küresel rolün proje yetkileri bütün projelerde geçerlidir.',
    scopes: {
      global: 'Küresel roller',
      project: 'Proje rolleri',
    },
    scopeHints: {
      global:
        'Kullanıcıya verilir: kurum genelindeki işlemleri (kullanıcılar, denetim, altyapı) ve proje oluşturmayı belirler.',
      project:
        'Proje üyeliğine verilir: o projedeki veri, eğitim, model ve onay işlemlerini belirler.',
    },
    builtinDescriptions: {
      global: {
        admin: 'Bütün yetkiler, bütün projelerde.',
        security_auditor:
          'Denetim kayıtları, kullanıcılar ve roller; bütün projeleri salt okunur görür.',
        operator:
          "Altyapı, model kataloğu, sırlar ve webhook'lar; proje verisine üyeliğiyle erişir.",
        researcher: 'Proje oluşturur; üye olduğu projelerde proje rolü kadar yetkilidir.',
        viewer: 'Salt okunur hesap: üye olduğu projeleri okur, proje rolünden bağımsız yazamaz.',
      },
      project: {
        owner: 'Projede her şey: üyeler, arşiv, silme. İki kişi kuralı ve kota yöneticidedir.',
        maintainer: 'İçerik yönetimi: silme, aşama yükseltme, onay, yayın; üyeleri yönetemez.',
        contributor:
          'Veri, etiketleme, eğitim, değerlendirme, dışa aktarım ve oturum; silme ve onay yok.',
        approver: 'Projeyi okur ve onay isteklerini karara bağlar (dört göz).',
        viewer: 'Projeyi salt okunur görür.',
      },
    },
  },

  settings: {
    mfa: {
      title: 'İki adımlı doğrulama',
      description: 'Girişte parolaya ek olarak kimlik doğrulayıcı uygulamadaki kod istenir.',
      on: 'Açık',
      off: 'Kapalı',
      required: 'Rolünüz için zorunlu',
      since: '{{date}} tarihinden beri açık',
      remaining: 'Kalan kurtarma kodu: {{count}}.',
      remainingLow: 'Kurtarma kodlarınız azaldı; yenilerini oluşturun.',
      sso: 'SSO ile giriş yaptığınız için iki adımlı doğrulamayı kurumunuzun kimlik sağlayıcısı (ör. Google) yönetir.',
      enable: 'Aç',
      disable: 'Kapat',
      regenerate: 'Yeni kurtarma kodları',
      enableTitle: 'İki adımlı doğrulamayı aç',
      passwordStep: 'Devam etmek için parolanızı girin.',
      enabledToast: 'İki adımlı doğrulama açıldı; diğer cihazlardaki oturumlar kapatıldı.',
      disableTitle: 'İki adımlı doğrulamayı kapat',
      disableHint: 'Parolanız ve uygulamadaki kod (ya da bir kurtarma kodu) gerekir.',
      disabledToast: 'İki adımlı doğrulama kapatıldı.',
      regenerateTitle: 'Yeni kurtarma kodları',
      regenerateHint: 'Uygulamadaki kodu girin. Eski kurtarma kodlarınız geçersiz olur.',
      column: 'MFA',
      ssoBadge: 'SSO',
      adminReset: 'İki adımlı doğrulamayı sıfırla',
      adminResetTitle: 'İki adımlı doğrulamayı sıfırla',
      adminResetDescription:
        'Cihazını kaybeden kullanıcı için: iki adımlı doğrulaması kaldırılır ve bütün oturumları kapanır. Rolü için zorunluysa sonraki girişte yeniden kurar.',
      resetDone: 'İki adımlı doğrulama sıfırlandı; kullanıcının oturumları kapatıldı.',
    },
    title: 'Ayarlar',
    subtitle: 'Hesap, görünüm ve sistem bilgileri',
    account: 'Hesap',
    appearance: 'Görünüm',
    users: 'Kullanıcılar',
    createUser: 'Kullanıcı oluştur',
    displayName: 'Görünen ad',
    roles: 'Roller',
    roleNames: {
      admin: 'Yönetici',
      researcher: 'Araştırmacı',
      viewer: 'Gözlemci',
      security_auditor: 'Güvenlik denetçisi',
      operator: 'Platform operatörü',
    },
    projectRoleNames: {
      owner: 'Sahip',
      maintainer: 'Bakımcı',
      contributor: 'Katkıcı',
      approver: 'Onaylayıcı',
      viewer: 'İzleyici',
    },
    active: 'Aktif',
    lastLogin: 'Son giriş',
    system: 'Sistem',
    credentials: {
      title: 'Kimlik bilgileri',
      subtitle: 'Buraya girdiğiniz token’lar şifreli saklanır ve geri döndürülmez.',
      hfToken: 'Hugging Face indirme token’ı',
      hfTokenHint:
        'Yalnızca kapalı (gated) ya da özel depodan model indiren işlere verilir. huggingface.co/settings/tokens adresinden okuma yetkili (Read ya da yalnızca okuma izinli fine-grained) bir token oluşturun.',
      publishToken: 'Hugging Face yayın token’ı',
      publishTokenHint:
        'Yalnızca Hub’a yayın işine verilir; eğitim ve değerlendirme konteynerleri bu token’ı görmez. Yazma (Write) yetkili bir token gerekir.',
      scope: {
        read: 'Okuma yetkili',
        write: 'Yazma yetkili',
      },
      downloadIsWrite:
        'Bu indirme token’ı yazma yetkili. Kapalı model kullanan işlere verildiği için yalnızca okuma yetkili bir token önerilir; yayın için aşağıdaki yayın token’ını kullanın.',
      publishIsRead:
        'Bu token yalnızca okuma yetkili; Hub’a yayın yapamaz. Yazma yetkili bir token girin.',
      publishClearConfirm: 'Kayıtlı yayın token’ı silinecek. Hub’a yayın yapılamaz hale gelir.',
      publishClearConsequence:
        'Yeni bir token girene kadar Hub’a yayın işi kuyruğa alınmaz. Model indirme ve eğitim etkilenmez; silinen değer kurtarılamaz.',
      test: 'Sına',
      testHint:
        'Token sunucuda gerçek servise sorulur (Hugging Face ya da Kaggle). Hiçbir şey yazılmaz, yayınlanmaz ya da indirilmez; token ekrana gelmez.',
      testResult: {
        ok: 'Çalışıyor',
        okWithWarnings: 'Çalışıyor, uyarılar var',
        failed: 'Sorun var',
        unknown: 'Sınanamadı',
        checkedAt: 'Son sınama: {{time}}',
      },
      clearTitle: '{{label}} silinsin mi?',
      placeholder: 'hf_...',
      kaggleToken: 'Kaggle token’ı',
      kaggleTokenHint:
        'Herkese açık Kaggle veri setleri token’sız iner; özel veri setlerini içe aktarmak için gerekir. kaggle.com/settings > API bölümünden oluşturun (yeni token’lar KGAT_ ile başlar).',
      kagglePlaceholder: 'KGAT_...',
      kaggleClearConfirm:
        'Kayıtlı Kaggle token’ı silinecek. Özel Kaggle veri setleri içe aktarılamaz.',
      kaggleClearConsequence:
        'Herkese açık Kaggle veri setleri token’sız içe aktarılmaya devam eder. Silinen değer kurtarılamaz; yeniden kullanmak için token’ı tekrar girin.',
      notConfigured: 'Tanımlı değil',
      configured: 'Tanımlı',
      sources: {
        managed: 'Uygulamadan girildi',
        env: 'Ortam değişkeninden',
        none: 'Tanımlı değil',
      },
      envNotice:
        'Bu değer şu anda HF_TOKEN ortam değişkeninden geliyor. Buraya kaydedilen token önceliklidir.',
      storedHint: 'Kayıtlı token',
      rotatedAt: 'Son değişiklik',
      rotatedBy: 'Değiştiren',
      save: 'Token’ı kaydet',
      replace: 'Token’ı değiştir',
      clear: 'Token’ı sil',
      clearConfirm: 'Kayıtlı token silinecek. Kapalı modeller indirilemez hale gelir.',
      clearConsequence:
        'Kapalı (gated) modelli yeni işler ön-uçuşta reddedilir; kuyruktaki işler ağırlıkları indiremez. Çalışan işler ve açık modeller etkilenmez (token iş başlarken verilir). Silinen değer kurtarılamaz.',
      saved: 'Token kaydedildi.',
      cleared: 'Token silindi.',
      writeRequiresAdmin:
        'Kimlik bilgilerini yalnızca “Kimlik bilgilerini yönetme” yetkisi olan rol (Yönetici, Platform operatörü) değiştirebilir.',
      neverReturned:
        'Kaydedildikten sonra token API üzerinden bir daha OKUNAMAZ — yönetici tarafından bile. Yalnızca ihtiyacı olan işe geçirilir: indirme token’ı kapalı/özel model indiren işe, yayın token’ı yalnızca Hub’a yayın işine.',
    },
    language: 'Dil',
    density: 'Yoğunluk',
    densityHint: 'Tablo satır yüksekliği. Bazı tablolar kendi yoğunluğunu korur.',
    densityOptions: { comfortable: 'Rahat', compact: 'Sıkı' },
    languageHint: 'Tercihiniz yalnızca bu tarayıcıda saklanır.',
    apiDocs: 'API dokümantasyonu',
    apiDocsDisabled: 'Bu kurulumda kapalı (API_DOCS_ENABLED)',
    version: 'Sürüm',
    computeProvider: 'Compute sağlayıcı',
    userCreated: 'Kullanıcı oluşturuldu.',
    editUser: 'Kullanıcıyı düzenle',
    roleHint:
      'Küresel rol hesabın platform yetkilerini belirler: Gözlemci yalnızca okur, Araştırmacı proje oluşturur, Platform operatörü altyapı, katalog, kimlik bilgileri ve webhook’ları, Güvenlik denetçisi denetimi yönetir, Yönetici her şeyi yapar. Proje içinde ne yapılacağını proje rolü (Sahip, Bakımcı, Katkıcı, Onaylayıcı, İzleyici) belirler.',
    activeHint:
      'Pasif kullanıcı giriş yapamaz; açık oturumu ve API token’ları hemen reddedilir. Verileri ve geçmişi silinmez.',
    resetPassword: 'Yeni parola',
    resetPasswordHint:
      'Boş bırakırsanız parola değişmez. Girerseniz kullanıcının bütün oturumları kapanır; yeni parolayı ona güvenli bir yoldan iletin.',
    ssoPasswordNote: 'Kurumsal (SSO) hesap: parola kimlik sağlayıcıda yönetilir.',
    deleteUser: 'Kullanıcıyı sil',
    deleteUserWarning:
      'Bu hesap KALICI olarak silinir ve geri alınamaz. Denetim kayıtları e-posta adresiyle okunabilir kalır, ancak oluşturduğu veri setleri ve eğitimlerdeki sahiplik bilgisi boşalır. Hesabı geçmişiyle korumak istiyorsanız silmek yerine pasife alın.',
    userDeleted: 'Kullanıcı silindi.',
    userUpdated: 'Kullanıcı güncellendi.',
  },

  validation: {
    configInvalidTitle: 'Yapılandırma kuyruğa alınamaz: şu alanları düzeltin',
    configRule: {
      less_than_equal: 'en fazla {{le}} olmalı',
      less_than: '{{lt}} değerinden küçük olmalı',
      greater_than_equal: 'en az {{ge}} olmalı',
      greater_than: '{{gt}} değerinden büyük olmalı',
      int_parsing: 'tam sayı olmalı',
      int_from_float: 'tam sayı olmalı',
      float_parsing: 'sayı olmalı',
      bool_parsing: 'açık/kapalı olmalı',
      literal_error: 'izin verilen değerlerden biri olmalı: {{expected}}',
      string_too_short: 'en az {{min_length}} karakter olmalı',
      string_too_long: 'en fazla {{max_length}} karakter olabilir',
      too_short: 'en az {{min_length}} öğe olmalı',
      too_long: 'en fazla {{max_length}} öğe olabilir',
      missing: 'zorunlu',
      extra_forbidden: 'bu şablonda tanımlı değil',
      value_error: 'geçersiz değer',
      other: 'geçersiz değer ({{type}})',
    },
    required: 'Bu alan zorunludur.',
    minLength: 'En az {{count}} karakter olmalıdır.',
    maxLength: 'En fazla {{count}} karakter olabilir.',
    min: 'En az {{value}} olmalıdır.',
    max: 'En fazla {{value}} olabilir.',
    invalidEmail: 'Geçerli bir e-posta adresi girin.',
    invalidSlug: 'Yalnızca küçük harf, rakam ve tire kullanın.',
    nameMismatch: 'Yazdığınız ad eşleşmiyor.',
    splitSum: 'Split oranlarının toplamı 1.0 olmalıdır.',
  },

  errors: {
    permission_denied: 'Bu işlem için yetkiniz yok: {{permission}}.',
    network: 'Sunucuya ulaşılamadı.',
    inference_stream_incomplete:
      'Motorun yanıtı yarıda kesildi (motor kapanmış ya da bağlantı kopmuş olabilir). Oturumun durumunu kontrol edin.',
    unknown: 'Beklenmeyen bir hata oluştu.',
    not_found: 'Kayıt bulunamadı.',
    forbidden: 'Bu işlem için yetkiniz yok.',
    conflict: 'İşlem mevcut durumla çelişiyor.',
    validation_error: 'Gönderilen veri geçerli değil.',
    preflight_failed: 'Ön-uçuş kontrolü başarısız; eğitim kuyruğa alınmadı.',
    tokenization_preview_required: 'Önce tokenizasyon önizlemesini onaylayın.',
    disk_threshold_exceeded: 'Disk eşiği aşıldı; yeni job kuyruğa alınamıyor.',
    egress_model_not_cached:
      "Ağ çıkışı kapalı ve '{{model}}' paylaşılan Hugging Face önbelleğinde ({{hf_home}}) yok. Önce önbelleğe indirin ya da ağ çıkışına izin verin; iş kuyruğa alınmadı.",
    egress_model_cache_missing:
      "Ağ çıkışı kapalı ama paylaşılan model önbelleği tanımlı değil; '{{model}}' yüklenemez, iş kuyruğa alınmadı.",
    diskReleasePending:
      'Kısa süre önce {{size}} silindi; nesne deposu bu alanı birkaç dakika içinde iade eder. Biraz sonra tekrar deneyin.',
    vram_exceeded: 'Tahmini VRAM kapasiteyi aşıyor.',
    invalid_state_transition: 'Bu durum geçişi geçerli değil.',
    mock_version_not_allowed: 'DEMO versiyonlar için bu işlem yapılamaz.',
    promote_gate_override_required: 'Promote için gerekçe yazmalısınız.',
    confirmation_mismatch: 'Onay metni eşleşmiyor.',
    evaluation_requires_real_runner:
      'Değerlendirme gerçek bir compute sağlayıcı gerektirir (COMPUTE_PROVIDER=local-docker).',
    export_already_running: 'Aynı kaynak için aynı hedefte çalışan bir dışa aktarım zaten var.',
    invalid_gguf_quantization: 'Desteklenmeyen GGUF quantization seçildi.',
    demo_not_recorded: 'Bu, kayıtlı demoya dahil değil.',
    demo_read_only:
      "Bu bir demo: kayıtlı sonuçları gösterir ve burada hiçbir şey çalışmaz. Kendi donanımınızda çalıştırmak için Akort'u kurun.",
    gguf_compare_file_not_found:
      "'{{file}}', Hugging Face'teki {{repo_id}} deposunda bulunamadı. Depoyu ve dosyanın yolunu kontrol edin.",
    gguf_compare_invalid:
      'Karşılaştırılacak her dosyayı bir depo ve depodaki .gguf ile biten yoluyla verin; en fazla 4 dosya karşılaştırılabilir.',
    gguf_compare_needs_base_model:
      'Başka GGUF dosyaları yalnızca taban modelden üretilen bir GGUF serisiyle karşılaştırılabilir.',
    gguf_compare_needs_egress:
      'Başka GGUF dosyalarını karşılaştırmak için onları Hugging Face’ten indirmek gerekir; bu kurulumda işlerin ağ erişimi kapalı.',
    gguf_compare_needs_evaluation:
      'Başka GGUF dosyalarını karşılaştırmak için değerlendirme metni gerekir: aynı metinde, aynı referansa göre ölçülürler.',
    gguf_imatrix_required:
      '{{quantizations}} önem matrisi (imatrix) olmadan üretilemez; bir kalibrasyon veri seti seçin ya da bu türleri çıkarın.',
    gguf_text_source_invalid: 'Kalibrasyon ya da değerlendirme ayarı geçersiz.',
    gguf_text_source_not_found: 'Seçilen veri seti versiyonu bu projede bulunamadı.',
    gguf_text_source_not_ready: 'Seçilen veri seti versiyonu henüz hazır değil ({{status}}).',
    gguf_text_source_empty: 'Seçilen veri setinin “{{field}}” alanında metin yok.',
    invalid_gguf_outtype: 'GGUF ara dosya türü BF16 ya da F16 olmalı.',
    invalid_gguf_file_prefix:
      'Dosya adı öneki harf ya da rakamla başlamalı; yalnızca harf, rakam, nokta, tire ve alt çizgi içerebilir.',
    base_export_target_unsupported: 'Eğitilmemiş bir taban modelden yalnızca GGUF üretilir.',
    base_export_not_causal_lm:
      'Eğitimsiz GGUF dönüşümü yalnızca metin üreten dil modelleri içindir.',
    base_export_not_convertible:
      'Yalnızca Hugging Face (safetensors) ağırlıklı modeller GGUF’a çevrilir; bu model zaten GGUF.',
    file_not_in_export: 'Bu dosya bu dışa aktarıma ait değil.',
    hub_source_export_not_found: 'Bu modelin bu projede böyle bir GGUF dışa aktarımı yok.',
    hub_card_not_available:
      'Model kartı taslağı yalnızca tamamlanmış, taban modelden GGUF dışa aktarımı içindir.',
    hub_model_card_required:
      'Model kartı (README.md) gerekli: lisans ve kısıtlar ağırlıklarla birlikte gider.',
    invalid_gguf_series_option: 'Parçalar arasında dosya saklama açık ya da kapalı olmalı.',
    gguf_series_needs_base_model:
      'Dışa aktarımlar arasında dosya saklama yalnızca taban modelden üretilen GGUF serisi içindir.',
    gguf_series_release_needs_keep:
      'Son parça önceki parçalardan saklanan dosyaları siler; bu yüzden onun da dosya saklaması açık olmalı.',
    gguf_series_needs_shared_cache:
      'Parçalar arasında dosya saklamak için ortak model önbelleği (TRAINING_HF_CACHE_VOLUME) gerekir; bu kurulumda her işin kendi önbelleği var.',
    hub_series_unreadable:
      'Hub’daki depo okunamadı; bu yüzden kart, daha önce yayımlanan dosyaları listeleyemiyor. Depo adını ve bağlantıyı kontrol edip kartı yeniden taslaklayın.',
    notFoundHint: 'Adres hatalı olabilir ya da kayıt silinmiş veya başka bir projeye ait olabilir.',
    backTo: '{{page}} sayfasına dön',
    admin_required: 'Hazır (doğrulanmış) bir versiyonu yalnızca yönetici silebilir.',
    api_token_expired: 'Bu API token’ının süresi dolmuş.',
    api_token_not_allowed: 'Bu işlem API token’ı ile yapılamaz; oturum açarak yapın.',
    api_token_revoked: 'Bu API token’ı iptal edilmiş.',
    api_token_scope_missing:
      'Token’ın {{required}} kapsamı yok. Bu kapsamı içeren bir token kullanın.',
    approval_already_pending: 'Bu işlem için zaten bekleyen bir onay isteği var.',
    approval_not_pending: 'Bu istek artık beklemede değil; karar verilemez.',
    base_model_exists: 'Bu model katalogda zaten var.',
    bitsandbytes_unavailable:
      'bitsandbytes CUDA çekirdeklerine bağlıdır; bu makinenin hesaplama arka ucu CUDA değil. Değerlendirme setinin quantization ayarını none yapın.',
    cannot_delete_self: 'Kendi hesabınızı silemezsiniz.',
    checkpoint_base_model_mismatch:
      'Checkpoint başka bir taban modelden üretildi; adapter bu mimarinin üzerine yüklenemez. Checkpoint’in eğitildiği taban modeli seçin.',
    checkpoint_deleted: 'Checkpoint silinmiş; bu işlem artık yapılamaz.',
    checkpoint_not_found: 'Checkpoint bulunamadı.',
    checkpoint_best:
      'Bu, koşunun en iyi checkpoint’i; devam ettirme ve değerlendirme ona bağlı olduğu için silinemez.',
    checkpoint_in_use:
      'Bu checkpoint model versiyonlarının ağırlığı olarak kullanılıyor ({{model_versions}}); önce o versiyonları arşivleyin.',
    project_already_archived: 'Proje zaten arşivlenmiş.',
    project_not_archived: 'Proje arşivlenmemiş.',
    project_unarchive_forbidden:
      'Arşivlenmiş projeyi yalnızca yönetici ya da proje sahibi geri alabilir.',
    checkpoint_orphaned: 'Checkpoint’i üreten koşu bulunamadı.',
    checkpoint_other_project: 'Checkpoint başka bir projeye ait.',
    checkpoint_protected: 'Korumalı checkpoint silinemez.',
    checkpoint_run_mismatch: 'Checkpoint bu koşuya ait değil.',
    checkpoint_template_mismatch:
      'Checkpoint {{checkpoint_template}} şablonuyla üretildi, bu iş ise {{job_template}} şablonunu kullanıyor. Devam etme yalnızca aynı şablon içinde yapılır; başka bir modelin ağırlıklarından başlamak için önceki bir versiyondan başlatın.',
    chunk_already_received: 'Bu parça zaten yüklendi.',
    chunk_too_large: 'Parça boyutu en fazla 64 MiB olabilir.',
    chunk_too_small: 'Son parça dışındaki her parça en az 5 MiB olmalıdır.',
    chunks_missing: 'Tüm parçalar yüklenmeden yükleme tamamlanamaz.',
    compare_count_invalid: 'Karşılaştırma için 2 ile 5 arasında koşu seçin.',
    config_missing: 'Repoda config.json yok; mimari okunamadığı için VRAM hesabı yapılamaz.',
    config_not_found: 'Bu config veri setinde yok. Mevcut config’ler: {{available_configs}}.',
    corpus_exists: 'Bu adda bir korpus zaten var.',
    corpus_mismatch:
      'Sorgu kümesi ve indeks aynı korpusa ait olmalıdır; aksi halde parça sıraları farklı içerikleri gösterir.',
    dataset_archived:
      'Veri seti arşivlenmiş ve salt okunurdur. Dosya yüklenemez, doğrulanamaz ve yeni versiyon açılamaz.',
    dataset_name_taken:
      'Bu projede aynı adda bir veri seti zaten var (arşivlenmiş olabilir). Farklı bir ad seçin.',
    dataset_version_project_mismatch: 'Veri seti versiyonu bu projeye ait değil.',
    different_datasets: 'İki versiyon aynı veri setine ait olmalıdır.',
    early_stopping_without_validation:
      'Erken durdurma bir doğrulama bölümü gerektirir; bu veri seti versiyonunda validation bölümü boş. Split oranlarını düzeltin ya da erken durdurma sabrını 0 yapın.',
    email_taken: 'Bu e-posta zaten kayıtlı.',
    embedding_too_large: 'Gömme boyutu desteklenen en büyük boyuttan büyük.',
    empty_corpus: '{{text_field}} alanından hiç metin çıkarılamadı. Metni içeren alanı seçin.',
    empty_dataset: 'Veri setinde okunabilir satır yok.',
    empty_predictions: 'Tahmin dosyası boş.',
    empty_query: 'Kümedeki sorgulardan biri boş.',
    empty_query_set: 'Sorgu kümesi boş olamaz.',
    empty_token: 'Token boş olamaz.',
    evaluation_not_completed: 'Yalnızca tamamlanmış değerlendirmeler karşılaştırılabilir.',
    export_in_use:
      'Bu export’un çıktısı çalışan bir Hugging Face yayınının kaynağı; yayın bitmeden silinemez.',
    export_not_supported:
      'Yargıç referans projeleri veri seti versiyonu üretmez; sonuç değerlendirmeye insan uyumu olarak yazılır.',
    export_running: 'Çalışan bir export silinemez; önce iptal edin.',
    export_terminal: 'Export zaten sonlanmış; iptal edilemez.',
    evaluation_terminal: 'Değerlendirme zaten sonlanmış; iptal edilemez.',
    file_not_csv:
      'Seçilen dosya CSV/TSV değil; arşivden yalnızca CSV/TSV dosyaları içeri aktarılabilir.',
    file_not_in_version: 'Dosya bu versiyona ait değil.',
    file_too_large: 'Dosya, yükleme boyutu sınırını aşıyor.',
    format_mismatch:
      'Bu şablon {{dataset_format}} formatını kabul etmiyor. Kabul edilen formatlar: {{accepted}}.',
    format_not_importable: '{{dataset_format}} formatı uzak kaynaktan içeri aktarılamaz.',
    hf_not_found_or_gated:
      'Hugging Face veri seti bulunamadı ya da kısıtlı. Önce adı kontrol edin (biçim: sahip/veri-seti); kısıtlı bir depoysa Ayarlar > Kimlik bilgileri bölümünden erişim yetkisi olan bir Hugging Face token’ı girin.',
    gated_dataset:
      'Veri seti kısıtlı. Ayarlar > Kimlik bilgileri bölümünden erişim yetkisi olan bir Hugging Face token’ı girin.',
    gated_repo:
      '{{repo_id}} kısıtlı (gated) bir depo ve tanımlı bir Hugging Face token’ı yok. Ayarlar > Kimlik bilgileri bölümünden okuma yetkili bir token girin.',
    gated_repo_access_denied:
      '{{repo_id}} kısıtlı (gated) bir depo ve tanımlı token bu depoya erişemiyor. Depo sahibinden {{url}} adresinde erişim isteyin; onay verildikten sonra tekrar deneyin.',
    golden_example_out_of_range:
      'Bir altın örnek, kaynak versiyonda olmayan bir satırı gösteriyor.',
    index_exists: 'Bu etiketle bir indeks zaten var.',
    index_not_ready: 'İndeks hazır değil. Önce indekslemeyi tamamlayın.',
    init_from_base_model_mismatch:
      'Zincirleme aynı taban model üzerinde yapılır: adapter başka bir mimarinin üzerine yüklenemez. Yeni işin taban modelini kaynak versiyonunkiyle aynı seçin.',
    init_from_incompatible_source:
      'Kaynak versiyon {{source_template}} şablonuyla üretildi ve zincirlenebilir bir adapter taşımıyor.',
    init_from_mock_version:
      'Mock (DEMO) bir versiyondan eğitim başlatılamaz: o ağırlıklar gerçek bir eğitimden gelmiyor.',
    init_from_other_project: 'Model versiyonu başka bir projeye ait.',
    init_from_run_missing: 'Versiyonu üreten koşu bulunamadı.',
    init_from_unsupported_template:
      '{{template_key}} şablonu başka bir modelin ağırlıklarından başlatılamaz. Şu an yalnızca adapter üreten metin üretimi şablonları zincirlenebilir (SFT, tercih optimizasyonu, devam eğitimi).',
    invalid_api_token: 'Geçersiz API token’ı.',
    invalid_bucket: 'Geçersiz bucket.',
    invalid_chunk_index: 'Parça numarası geçerli aralığın dışında.',
    invalid_chunk_overlap: 'Parça çakışması parça boyutundan küçük olmalıdır.',
    invalid_credentials: 'E-posta veya parola hatalı.',
    invalid_dimensions: 'Gömme boyutu 1 ile 1536 arasında olmalıdır.',
    invalid_filename: 'Geçersiz dosya adı.',
    invalid_golden_example:
      'Her altın örnek bir kaynak satır numarası ve beklenen değer içermelidir.',
    invalid_job_id: 'Geçersiz iş kimliği.',
    invalid_label_schema:
      'Etiket şeması eksik ya da geçersiz. Etiketleri (en az iki), ölçeği ve zorunlu alanları kontrol edin.',
    invalid_model_ref:
      'Model referansı bir Hugging Face depo kimliği olmalıdır (örnek: intfloat/multilingual-e5-small). Dosya yolu veya URL kabul edilmez; yerel modelleri katalog üzerinden kullanın.',
    invalid_model_status_transition:
      'Versiyonun mevcut durumundan bu durum değişikliğine izin verilmiyor. Bir versiyon terfi edilmeden önce doğrulanmalıdır.',
    hub_repo_id_empty: 'Depo kimliği boş olamaz.',
    hub_repo_id_format:
      'Depo kimliği kullanıcı-adı/depo-adı biçimindedir (örnek: benim-hesabım/soc-asistanı).',
    hub_repo_id_slashes: 'Depo kimliğinde yalnızca bir "/" olabilir.',
    hub_repo_id_chars:
      'Depo kimliği yalnızca harf, rakam, "-", "_" ve "." içerebilir ve harf veya rakamla başlamalıdır.',
    hub_source_invalid: 'Geçersiz kaynak: {{source}}. Seçenekler: {{options}}.',
    hub_source_not_ready:
      '“{{source}}” bu versiyon için hazır değil. Önce ilgili export’u çalıştırın. Şu an hazır olanlar: {{available}}.',
    invalid_publish_config:
      'Hugging Face yayın ayarları geçersiz. Depo kimliğini kontrol edin ve seçilen kaynak için tamamlanmış bir export olduğundan emin olun.',
    invalid_questionnaire_answer: 'Bir cevap beklenen biçimde değil.',
    invalid_relevant: 'Her sorgunun ilgili parçaları bir liste olarak verilmelidir.',
    invalid_repo_id: 'Geçersiz repo kimliği. Beklenen biçim: kullanıcı/model-adı.',
    invalid_rerank_top_n: 'Yeniden sıralanacak aday sayısı, ölçülen k değerinden küçük olamaz.',
    invalid_sample_size: 'Örnek sayısı en az 1 olmalıdır.',
    invalid_score: 'Puan tam sayı olmalıdır.',
    inference_memory_insufficient:
      'Bu oturum belleğe sığmıyor: tahmini {{needed_mb}} gerekiyor, ölçülen boş bellek {{available_mb}} (yüklenmekte olan oturumlar {{pending_mb}}, sistem payı {{reserve_mb}}). Açık bir oturumu durdurun ya da daha küçük bir model seçin.',
    inference_fraction_too_small:
      "%{{requested_percent}} bellek payı '{{model}}' için yetmiyor: tahmini {{needed_mb}} gerekiyor (ağırlık {{weights_mb}}, KV cache {{kv_cache_mb}}, çalışma alanı {{runtime_mb}}). Payı en az %{{required_percent}} yapın.",
    inference_model_too_large:
      "'{{model}}' bu GPU'da oturumda sunulamaz: tahmini {{needed_mb}} gerekiyor (ağırlık {{weights_mb}}), oturumlara ayrılabilen en fazla {{cap_mb}} (%{{cap_percent}}). Daha küçük bir model seçin ya da modeli GGUF olarak dışa aktarıp başka bir araçla çalıştırın.",
    inference_session_active: 'Oturum hâlâ açık; yeniden hazırlamak için önce durdurun.',
    inference_source_missing: 'Oturumun modeli artık yok (silinmiş); yeni oturumu formdan açın.',
    inference_wrong_engine:
      'Bu oturumun motoru ({{engine}}) bu istek için uygun değil: sohbet için metin üreten bir model, gömme ya da yeniden sıralama için ilgili model gerekir.',
    inference_request_failed: 'Oturumun motoru isteği reddetti (HTTP {{status}}).',
    inference_unreachable: 'Oturumun motoruna ulaşılamadı; oturum kapanmış olabilir.',
    rag_embedding_session_required:
      'Bu indeksin modelini ({{index_model}}) sunan hazır bir gömme oturumu yok. Oturumlar sayfasından bu modelle bir oturum hazırlayın.',
    rag_embedding_session_mismatch:
      'Seçilen gömme oturumu başka bir model sunuyor; indeks {{index_model}} ile kuruldu. Başka modelin vektörü bu indekste anlamsızdır.',
    rag_embedding_session_not_ready: 'Seçilen oturum hazır bir gömme oturumu değil.',
    rag_rerank_session_required:
      'Hazır bir yeniden sıralama oturumu yok (ör. bge-reranker-v2-m3). Hazırlayın ya da yeniden sıralamayı kapatın.',
    rag_rerank_session_not_ready: 'Seçilen oturum hazır bir yeniden sıralama oturumu değil.',
    rag_index_not_ready: 'İndeks henüz hazır değil; aranabilmesi için indeksleme bitmeli.',
    rag_terminal: 'İş zaten sonlanmış; iptal edilemez.',
    hf_unreachable:
      'Hugging Face’e ulaşılamadı ({{error}}); bağlantıyı kontrol edip yeniden deneyin.',
    hf_rate_limited:
      'Hugging Face istekleri geçici olarak sınırladı (HTTP {{status}}); birkaç dakika sonra yeniden deneyin.',
    invalid_source_ref: 'Geçersiz kaynak kimliği. Beklenen biçim: sahip/veri-seti-adı.',
    keep_column_clashes: 'Bu kolonlar korunamaz, şema alanıyla çakışıyor: {{columns}}',
    keep_column_mapped:
      'Bu kolonlar zaten eşlendi; ayrıca korunmaları aynı metni iki kez yazardı: {{columns}}',
    no_matching_queries:
      'Hiçbir satırın kaynak metni korpustaki bir belgeyle eşleşmedi ({{unmatched}} / {{rows}} satır). Kaynak metin kolonunun, korpusun kurulduğu metni taşıdığını kontrol edin.',
    corpus_rows_mismatch:
      'Korpusun parçaları kaynak satırlarıyla eşleşmiyor ({{mismatched}}/{{checked}} belge). Korpusun kaynak versiyonu değişmiş olabilir; sorgu kümesi yanlış ilgi etiketleriyle kurulmaz.',
    corpus_source_missing: 'Korpusun kaynak versiyonu yok; ilgi kaynak metinle eşlenemez.',
    invalid_token: 'Geçersiz kimlik bilgisi. Yeniden giriş yapın.',
    invalid_token_format:
      'Token biçimi geçersiz. Token’ı boşluksuz ve eksiksiz yapıştırın; Hugging Face token’ları hf_ ile başlar.',
    invalid_token_type: 'Geçersiz token tipi.',
    job_still_active:
      'İş hâlâ aktif. Devam ettirmek için önce bitmesini bekleyin ya da iptal edin.',
    job_terminal: 'İş zaten sonlanmış; iptal edilemez.',
    judge_model_not_found: 'Yargıç modeli katalogda bulunamadı.',
    judge_model_required: 'LLM-as-judge açık ama yargıç modeli seçilmedi. Bir yargıç modeli seçin.',
    judge_not_used: 'Bu değerlendirmede yargıç kullanılmamış.',
    judge_probe_invalid: 'Yargıcın referans ve pozisyon sondası değerleri negatif olamaz.',
    judge_rubric_duplicate: 'Rubrikte tekrarlanan bir ölçüt var.',
    judge_rubric_empty: 'Yargıç rubriği en az bir ölçüt içermelidir.',
    judge_rubric_invalid: 'Her ölçütün bir anahtarı ve bir açıklaması olmalıdır.',
    judge_rubric_too_long: 'Rubrik en fazla 6 ölçüt içerebilir.',
    judge_scale_invalid: 'Ölçek, 1 ile 10 arasında bir alt ve bir üst değerden oluşmalıdır.',
    judge_task_unsupported:
      'LLM-as-judge yalnızca metin üretimi (llm-sft) görevinde kullanılır; bu görev tipinde doğru/yanlış zaten doğrudan ölçülüyor.',
    kaggle_competition_unsupported:
      'Kaggle yarışmaları (c/...) içeri aktarılamaz; yalnızca Kaggle veri setleri (sahip/veri-seti) desteklenir. Yarışma verisini Kaggle’dan indirip dosya olarak yükleyin.',
    kaggle_forbidden:
      'Kaggle bu veri setine erişimi reddetti: tanımlı token’ın erişimi yok ya da veri setinin kurallarını Kaggle’da kabul etmeniz gerekiyor.',
    kaggle_not_found:
      'Veri seti Kaggle’da bulunamadı. Kimliği kontrol edin (biçim: sahip/veri-seti).',
    kaggle_not_found_or_private:
      'Veri seti Kaggle’da bulunamadı ya da özel. Kimliği kontrol edin (biçim: sahip/veri-seti); özel bir veri setiyse Ayarlar > Kimlik bilgileri bölümünden bir Kaggle token’ı girin.',
    kaggle_unavailable:
      'Kaggle isteği yanıtlamadı (HTTP {{status}}); birkaç dakika sonra yeniden deneyin.',
    kaggle_unreachable:
      'Kaggle’a ulaşılamadı ({{error}}); bağlantıyı kontrol edip yeniden deneyin.',
    kind_format_mismatch:
      'Bu etiketleme görevi {{dataset_format}} formatındaki bir veri setinden oluşturulamaz. Etiketli çıktı aynı veri setine yeni versiyon olarak yazıldığı için kaynak format şu olmalı: {{allowed}}.',
    label_project_already_exported:
      'Bu etiketleme projesi zaten dışa aktarıldı. Üretilen versiyonu kullanın.',
    label_project_closed: 'Bu etiketleme projesi kapalı.',
    last_admin: 'Sistemde başka aktif yönetici yok; bu hesap yöneticilikten çıkarılamaz.',
    last_version: 'Veri setinin tek versiyonu silinemez; veri setinin tamamını silin.',
    llama_cpp_not_configured:
      '{{target}} hedefi llama.cpp gerektirir. Host üzerinde çalışırken şu ayarlar tanımlı olmalı: {{missing}}. Kurulum için brew install llama.cpp çalıştırın ve llama.cpp deposunu klonlayın.',
    login_rate_limited: 'Çok fazla giriş denemesi. Bir süre sonra tekrar deneyin.',
    reauth_rate_limited: 'Çok fazla hatalı parola denemesi. Bir süre sonra tekrar deneyin.',
    manifest_file: 'Split manifest’i platforma aittir; silinemez.',
    mapping_incomplete: 'İçe aktarmayı başlatmadan önce tüm zorunlu alanları eşleyin.',
    missing_chat_template:
      'Seçilen taban modelin sohbet şablonu yok. Sohbet şablonu kaynağını özel olarak seçip bir şablon girin.',
    missing_credentials: 'Kimlik bilgisi eksik. Giriş yapın.',
    missing_text: 'Düzeltilmiş metin zorunludur.',
    model_name_taken: 'Bu projede aynı adda bir model var.',
    model_ref_missing: 'Taban modelin Hugging Face kimliği veya yerel yolu yok.',
    model_reference_required:
      'Bir model seçin: katalogdan bir taban model, bir model versiyonu ya da bir Hugging Face model referansı.',
    model_shape_required: 'Bir taban model seçin ya da parametre sayısı girin.',
    model_version_template_mismatch:
      'Bu model versiyonu {{template_key}} şablonuyla eğitilmiş. Gömme için embedding-finetune, yeniden sıralama için cross-encoder-rerank şablonuyla eğitilmiş bir versiyon seçin.',
    model_version_weights_missing:
      'Bu model versiyonunun ağırlıkları yok: kaynak checkpoint kayıtlı değil ya da silinmiş.',
    model_template_mismatch:
      'Bu şablon metin üreten (causal LM) bir taban model ister; seçilen model başka görevler için kataloglanmış.',
    model_version_not_found: 'Model versiyonu bulunamadı.',
    model_version_project_mismatch: 'Model versiyonu bu projeye ait değil.',
    multimodal_unsupported:
      'Bu bir görsel-dil modeli. Platformun metin şablonları yalnızca metin veri setleriyle çalışır ve görüntü kulesini eğitemez; bu yüzden katalog dışında bırakıldı.',
    no_annotations: 'Dışa aktarılacak tamamlanmış annotation yok.',
    no_checkpoint: 'Devam edilebilecek bir checkpoint bulunamadı.',
    no_csv_in_archive:
      'Arşivde CSV dosyası yok; şu an yalnızca CSV/TSV içeren Kaggle veri setleri içeri aktarılabiliyor.',
    no_files: 'Önce en az bir dosya yükleyin.',
    no_judge_scores: 'Yargıç hiçbir örneği puanlamamış; karşılaştırılacak bir şey yok.',
    no_label: 'En az bir etiket seçin.',
    no_run: 'Bu iş için devam edilebilecek bir koşu yok.',
    no_source_checkpoint: 'Bu versiyonun kaynak checkpoint’i yok; export yapılamaz.',
    no_splits: 'Veri setinde okunabilir bir split yok.',
    non_attention_architecture:
      'Bu model klasik dikkat yerine durum-uzayı ya da lineer dikkat kullanıyor. VRAM hesaplayıcısı KV cache formülüne dayandığı için bu mimaride yanlış sonuç üretir; bu yüzden katalog dışında bırakıldı.',
    not_a_judge_reference: 'Bu proje bir yargıç referans kümesi değil.',
    not_applicable_requires_reason:
      'Bir maddeyi uygulanmaz olarak işaretlediyseniz nedenini yazın.',
    not_invalid:
      'Yalnızca geçersiz (invalid) durumdaki ya da doğrulamada takılı kalmış versiyonlar yeniden doğrulanabilir.',
    not_request_owner: 'Bu isteği yalnızca istek sahibi iptal edebilir.',
    oidc_disabled: 'Kurumsal giriş bu kurulumda yapılandırılmamış.',
    oidc_discovery_failed: 'Kimlik sağlayıcısının yapılandırması okunamadı.',
    oidc_domain_not_allowed: 'Bu alan adına kurumsal giriş izni verilmemiş.',
    oidc_email_missing: 'Kimlik sağlayıcısı e-posta bildirmedi.',
    oidc_email_unverified: 'E-posta adresiniz kimlik sağlayıcısında doğrulanmamış.',
    oidc_exchange_failed: 'Kimlik sağlayıcısı giriş kodunu kabul etmedi.',
    oidc_handoff_invalid: 'Giriş kodu geçersiz ya da kullanılmış. Yeniden giriş yapın.',
    oidc_issuer_mismatch: 'Kimlik sağlayıcısının issuer değeri yapılandırmayla uyuşmuyor.',
    oidc_local_account_exists:
      'Bu e-postayla yerel bir hesap var; kurumsal giriş ona otomatik bağlanmaz. Bir yönetici hesabı kurumsal girişe taşıyabilir.',
    oidc_nonce_mismatch: 'Kimlik token’ı bu giriş isteğine ait değil. Yeniden başlatın.',
    oidc_state_invalid: 'Giriş isteği geçersiz ya da süresi dolmuş. Tekrar deneyin.',
    oidc_token_invalid: 'Kimlik token’ı doğrulanamadı.',
    oidc_token_missing: 'Kimlik sağlayıcısı ID token döndürmedi.',
    ordinal_out_of_range: 'Bir sorgu, korpusta olmayan parçalara atıfta bulunuyor.',
    org_missing: 'Organizasyon bulunamadı. Önce seed betiğini çalıştırın.',
    power_not_known:
      'Seçilen donanım profili için üretici güç değeri yok. Güç tüketimini watt olarak girin.',
    preview_format_unsupported:
      '{{dataset_format}} formatı için tokenizasyon önizlemesi tanımlı değil. Desteklenen formatlar: {{supported}}.',
    preview_not_applicable: 'Bu şablon tokenizasyon önizlemesi kullanmaz.',
    project_slug_taken:
      '{{slug}} slug’ı bu organizasyonda zaten kullanılıyor. Farklı bir slug seçin.',
    promote_blocked: 'Terfi kapısı bu versiyonu durdurdu.',
    publication_record_protected:
      'Hugging Face Hub’a yapılmış bir yayının kaydı silinemez: ağırlıklar dışarı çıktı ve bu kayıt onun tek izidir. Depoyu Hub üzerinden silebilirsiniz.',
    query_set_exists: 'Bu adda bir sorgu kümesi zaten var.',
    query_set_mismatch:
      'İki değerlendirme aynı sorgu kümesini kullanmalıdır; aksi halde sayılar karşılaştırılabilir değildir.',
    questionnaire_answer_too_long: 'Bir cevap en fazla 4000 karakter olabilir.',
    quota_exceeded:
      'Proje kotası (bu ayki GPU-saat ya da depolama) aşıldı. Bir yöneticiden kotayı artırmasını isteyin ya da kullanılmayan veri seti versiyonlarını, export’ları veya checkpoint’leri silerek yer açın.',
    refresh_reused: 'Oturum geçersiz. Yeniden giriş yapın.',
    rejection_reason_required: 'Ret için gerekçe yazın.',
    reserved_filename:
      'Bu dosya adı ayrılmıştır: platform split manifest’ini bu adla yazar. Dosyayı başka bir adla yükleyin.',
    resume_already_active: 'Bu checkpoint’ten devam eden bir iş zaten kuyrukta ya da çalışıyor.',
    resume_and_init_from_conflict:
      'Aynı iş hem checkpoint’ten devam edip hem başka bir versiyonun ağırlıklarından başlayamaz; birini seçin.',
    resume_unsupported: 'Bu şablon checkpoint’ten devam etmeyi desteklemiyor.',
    run_config_not_supported:
      'Koşu başına yapılandırma desteklenmiyor; şu alanlar kullanılmazdı: {{fields}}. Ölçüm ayarlarını değerlendirme setinin metrik yapılandırmasında yapın (yeni bir set oluşturun).',
    run_project_mismatch: 'Koşu ve model aynı projede olmalıdır.',
    same_evaluation: 'Bir değerlendirme kendisiyle karşılaştırılamaz.',
    sample_not_found: 'Bu format için örnek dosya yok.',
    score_out_of_range: 'Puan izin verilen ölçeğin dışında.',
    self_approval_forbidden:
      'Kendi isteğinizi onaylayamaz ya da reddedemezsiniz. İki kişi kuralı başka birinin onayını ister; isteğe artık ihtiyacınız yoksa iptal edin.',
    single_label_required: 'Tek etiketli projede tam olarak bir etiket seçin.',
    source_evaluation_missing: 'Kaynak değerlendirme bulunamadı; silinmiş olabilir.',
    source_export_missing:
      'Seçilen kaynak için tamamlanmış bir export bulunamadı. Önce ilgili export’u çalıştırın.',
    source_version_not_ready: 'Kaynak versiyon hazır (doğrulanmış) değil.',
    split_not_found: 'Seçilen split veri setinde yok ya da boş. Mevcut split’lerden birini seçin.',
    metric_config_invalid: 'Set ayarı geçersiz: {{field}}.',
    suite_mismatch:
      'İki değerlendirme aynı değerlendirme setinde koşmamış; örnekler eşleştirilemez.',
    suite_name_taken: 'Bu projede aynı adda bir değerlendirme seti var.',
    job_active: 'Bekleyen ya da koşan eğitim silinemez; önce iptal edin.',
    job_in_sweep: 'Bu eğitim bir taramanın denemesi; taramayla birlikte yönetilir.',
    job_has_model_versions:
      'Bu eğitimden {{versions}} model versiyonu üretilmiş; önce versiyonları silin ya da eğitimi tutun.',
    job_has_evaluations:
      'Bu eğitimin checkpoint’leri {{evaluations}} değerlendirmede kullanılmış; önce değerlendirmeleri silin.',
    version_promoted: 'Yayında olan versiyon silinemez; önce arşivleyin.',
    version_has_exports:
      'Bu versiyondan {{exports}} dışa aktarım yapılmış; önce Dışa Aktarımlar sayfasından silin.',
    version_has_evaluations:
      'Bu versiyon {{evaluations}} kez değerlendirilmiş; sonuçlar, değerlendirme seti silinince gider.',
    version_has_derived_trainings:
      'Bu versiyonun ağırlıklarından {{trainings}} eğitim başlamış; nereden başladıkları kaybolur.',
    version_used_by_rag:
      '{{indexes}} RAG indeksi bu versiyonla gömme yapıyor; önce onları içeren korpusu silin.',
    version_approval_pending:
      'Bu versiyonun bekleyen bir onay isteği var; önce onaylayın, reddedin ya da iptal edin.',
    sweep_active:
      'Taramanın bekleyen ya da koşan {{active}} denemesi var; silmeden önce taramayı durdurun.',
    sweep_base_config_invalid: 'Sabit ayarlarda şablonda olmayan alanlar var: {{unknown}}.',
    sweep_duplicate_values:
      '“{{field}}” için aynı değer ({{value}}) birden fazla kez verildi; aynı deneme iki kez koşardı.',
    sweep_grid_too_large:
      'Tam ızgara sınırdan fazla deneme üretiyor. Arama uzayını daraltın ya da random stratejisini seçin.',
    sweep_metric_unknown:
      '“{{metric}}” bu şablonun raporladığı metrikler arasında değil. Seçenekler: {{available}}.',
    sweep_no_viable_trials: 'Taramanın hiçbir denemesi kuyruğa alınamadı; tarama oluşturulmadı.',
    sweep_not_active: 'Taramanın iptal edilecek bekleyen ya da koşan denemesi yok.',
    sweep_preview_bound_field:
      'Tokenizasyon önizlemesini belirleyen alanlar taranamaz: {{fields}}. Bu alanları sabit ayarlarda belirleyin; tek önizleme onayı bütün denemeleri kapsar.',
    sweep_range_invalid:
      '“{{field}}” aralığı geçersiz: min ve max sayı olmalı ve min, max’tan küçük olmalı; count 2 ile 10 arasında bir tam sayı olmalı; logaritmik aralıkta min sıfırdan büyük olmalı.',
    sweep_space_empty: 'Arama uzayı boş ya da bir alan için değer verilmemiş.',
    sweep_space_invalid:
      '“{{field}}” için arama uzayı bir değer listesi ya da min, max, count (isteğe bağlı scale: linear/log) içeren bir aralık olmalıdır.',
    sweep_space_too_wide: 'Bir alan için en fazla 10 değer denenebilir.',
    sweep_strategy_unknown: 'Bilinmeyen strateji. Strateji olarak grid ya da random seçin.',
    sweep_trials_invalid: 'Azami deneme sayısı 1 ile 50 arasında olmalıdır.',
    sweep_unknown_field: 'Şu alanlar şablonda yok ve taranamaz: {{unknown}}.',
    sweep_value_invalid:
      '“{{field}}” alanı için {{value}} değeri kabul edilmiyor: tipi ya da izin verilen aralığı tutmuyor.',
    target_not_supported_on_host:
      '{{target}} hedefi bu kurulumda host üzerinde (local-process) çalıştırılamaz.',
    target_project_mismatch:
      'Model versiyonu ya da checkpoint, değerlendirme setiyle aynı projede olmalıdır.',
    target_required: 'Bir model versiyonu veya checkpoint seçin.',
    session_revoked:
      'Oturumunuz sonlandırıldı (parola değişti ya da başka bir cihazdan kapatıldı); yeniden giriş yapın.',
    refresh_race: 'Oturum başka bir sekmede yenilendi.',
    target_requires_adapter:
      '{{target}} hedefi bir LoRA adapter’ı gerektirir; {{template_key}} şablonu tam model üretir. Model dosyalarını Dosyalar sekmesinden doğrudan indirebilirsiniz.',
    target_requires_causal_lm:
      '{{target}} hedefi bir causal LM (metin üretimi) modeli gerektirir; {{template_key}} şablonu farklı türde bir model üretir.',
    task_already_annotated:
      'Etiketlenmiş görev atlanamaz; etiketi değiştirmek için yeniden etiketleyin.',
    task_type_not_evaluable:
      '{{task_type}} görev tipi için değerlendirme koşulamaz. Değerlendirilebilen görev tipleri: {{evaluable}}.',
    template_config_invalid: '{{template}} şablonunun yapılandırması geçersiz.',
    template_not_trainable:
      'Bu şablon eğitim için kullanılamaz. Değerlendirmeler Değerlendirmeler sayfasından başlatılır.',
    throughput_not_measured:
      'Bu platformda henüz ölçülmüş bir eğitim hızı yok. Önce bir eğitim koşun; hesap gerçek ölçüme dayanmadan yapılmaz.',
    token_expired: 'Oturumunuzun süresi doldu. Yeniden giriş yapın.',
    token_lifetime_invalid: 'Token ömrü 1 ile 365 gün arasında olmalıdır.',
    token_scope_exceeds_role:
      'Salt okunur hesap (Gözlemci, Güvenlik denetçisi) yalnızca read kapsamlı token oluşturabilir.',
    token_scope_required: 'En az bir kapsam seçin.',
    tokenization_preview_invalid:
      'Tokenizasyon önizlemesi onayı bu iş için geçerli değil: ya önizleme hiç çalıştırılmadı ya da sonrasında veri seti, taban model veya sohbet şablonu/format ayarları değişti. Önizlemeyi yeniden çalıştırıp onaylayın.',
    tokenizer_load_failed:
      'Tokenizer yüklenemedi. Model kısıtlı bir depoda olabilir ya da Hugging Face token’ı tanımlı olmayabilir (Ayarlar > Kimlik bilgileri).',
    too_many_labels: 'En fazla 30 etiket desteklenir.',
    too_many_rows: 'Kaynak versiyonda çok fazla satır var; üst sınır 100.000.',
    too_many_tokens: 'En fazla 25 etkin token’ınız olabilir. Kullanmadığınız birini iptal edin.',
    too_many_views: 'Bu sayfada en fazla 30 görünüm kaydedilebilir.',
    transformers_too_old:
      'Bu mimari transformers {{required}} ile yazılmış; platform {{installed}} sürümünü kullanıyor ve bu mimariyi tanımıyor. Aynı aileden daha eski bir sürüm deneyin.',
    two_person_rule:
      'Bu projede bu işlem iki kişi onayı gerektirir. Onay isteği oluşturun; isteği sizden başka biri onaylamalıdır.',
    unknown_approval_action: 'Bilinmeyen onay işlemi.',
    credential_not_configured: 'Bu kimlik bilgisi tanımlı değil; sınanacak bir token yok.',
    unknown_credential: 'Bu, yönetilebilir bir kimlik bilgisi değil.',
    unknown_hardware_profile: 'Bilinmeyen donanım profili.',
    unknown_label: 'Seçilen etiketlerden biri şemada yok. İzin verilen etiketler: {{allowed}}.',
    unknown_questionnaire_field: 'Bilinmeyen alanlar: {{unknown}}.',
    unknown_role: 'Bilinmeyen rol. Geçerli roller: {{valid_roles}}.',
    unknown_task_type: '{{task_type}} bilinen bir görev tipi değil.',
    unknown_template: 'Bilinmeyen eğitim şablonu.',
    unknown_token_scope: 'Bilinmeyen kapsam. İzin verilen kapsamlar: {{allowed}}.',
    unknown_view_page: 'Kayıtlı görünümler için bilinmeyen sayfa.',
    unknown_webhook_event: 'Bilinmeyen olay. İzin verilen olaylar: {{allowed}}.',
    unsupported_architecture:
      'Bu mimari platformun şablonlarıyla eğitilemiyor; bu yüzden katalog dışında bırakıldı.',
    upload_aborted: 'Bu yükleme iptal edildi.',
    upload_completed: 'Bu yükleme zaten tamamlandı.',
    user_inactive: 'Kullanıcı bulunamadı veya pasif.',
    version_immutable: 'Bu versiyon değiştirilemez. Yeni bir versiyon oluşturun.',
    version_in_use:
      'Bu veri eğitim işleri, taramalar, değerlendirme setleri, etiketleme projeleri ya da RAG korpusları tarafından kullanılıyor. Model soy ağacı bozulmasın diye silinemez; bunun yerine veri setini arşivleyin.',
    version_not_ready:
      'Versiyon hazır değil. Burada yalnızca doğrulanmış (ready) versiyonlar kullanılabilir.',
    version_not_uploading: 'Versiyon bu durumdayken dosya eklenemez.',
    version_without_checkpoint:
      'Bu model versiyonuna bağlı bir checkpoint yok; değerlendirilecek ağırlık bulunmuyor. Koşu checkpoint yazmadan bitmiş ya da checkpoint silinmiş olabilir; koşuyu yeniden çalıştırın veya checkpoint’i geri alın.',
    view_params_too_large: 'Görünüm parametreleri çok büyük.',
    webhook_event_required: 'En az bir olay seçin.',
    webhook_secret_too_short: 'İmza sırrı en az 16 karakter olmalıdır.',
    webhook_target_blocked:
      'Bu hedef adrese gönderim güvenlik nedeniyle engelli (örneğin loopback ya da özel ağ adresleri).',
    webhook_url_invalid:
      'Webhook URL’i geçersiz. Sunucu adı içeren; kullanıcı adı, parola ve # parçası içermeyen bir http ya da https URL’i girin.',
    wrong_password: 'Mevcut parola hatalı.',
    suite_is_gold:
      'Gold set silinemez: terfi kapısı bu sete bakıyor. Önce gold işaretini kaldırın ya da başka bir seti gold yapın.',
    suite_runs_active:
      'Bu setle kuyrukta ya da çalışan {{active_runs}} değerlendirme var; bitmesini bekleyin ya da iptal edin.',
    mfa_code_invalid: 'Kod hatalı ya da süresi geçmiş.',
    mfa_locked:
      'Çok fazla hatalı kod girildi; iki adımlı doğrulama bir süre kilitli. Biraz sonra tekrar deneyin.',
    mfa_setup_expired: 'Kurulumun süresi doldu; yeniden başlatın.',
    mfa_already_enabled: 'İki adımlı doğrulama zaten açık.',
    mfa_not_enabled: 'İki adımlı doğrulama açık değil.',
    mfa_required_by_policy: 'Rolünüz için iki adımlı doğrulama zorunlu; kapatılamaz.',
    mfa_managed_by_idp:
      'SSO ile giriş yapan hesapların iki adımlı doğrulamasını kurumun kimlik sağlayıcısı yönetir.',
    mfa_reset_self: 'Kendi iki adımlı doğrulamanızı Ayarlar’dan kapatın (parola ve kod gerekir).',
    mfa_secret_unreadable:
      'İki adımlı doğrulama anahtarı okunamadı; yöneticinizden sıfırlama isteyin.',
    mfa_challenge_invalid: 'Doğrulama süresi doldu; yeniden giriş yapın.',
    mfa_setup_required: 'Rolünüz için iki adımlı doğrulama zorunlu; yeniden giriş yapıp kurun.',
    validationFields: 'Gönderilen veri geçerli değil: {{fields}}.',
    base_model_in_use:
      'Bu model hâlâ kullanımda: açık oturumlar onu sunuyor ya da bir eğitim, versiyon veya oturum kaydı onu kullandı. Önce oturumlarını durdurun; kullanılmış bir model devre dışı bırakılabilir ama dosyaları silinmez.',
    base_model_not_found: 'Taban model bulunamadı.',
    base_model_not_local:
      'Hugging Face katalog kayıtları buradan silinemez; yalnızca yerel modeller silinebilir.',
    base_license_unknown:
      'Taban modelin lisansı bilinmiyor. Türetilmiş ağırlıkları dağıtmadan önce lisansı doğrulayın.',
    dossier_incomplete: 'Uyum dosyası eksik; yayından önce eksik maddeleri tamamlayın.',
    gguf_not_embeddable:
      'GGUF modeliyle indeks oluşturulamaz; Hugging Face klasörü (safetensors) olan bir gömme modeli seçin.',
    gpu_device_not_applicable: '{{engine}} motoruyla açılan oturumlarda GPU kartı seçilemez.',
    gpu_device_unknown:
      'GPU {{requested}} bu makinede yok ya da makinenin kartları henüz bilinmiyor. Kart seçimini Otomatik bırakın.',
    hf_publish_token_missing:
      'Hugging Face yayın token’ı tanımlı değil. Ayarlar > Kimlik bilgileri > Yayın token’ı alanına yazma (write) yetkili bir token girin; indirme token’ı yayın için kullanılmaz.',
    hub_unreachable: 'Hugging Face’e ulaşılamadı; ağ bağlantısını kontrol edip yeniden deneyin.',
    inference_bad_choices: 'Yanıt sayısı (n) izin verilen aralığın dışında.',
    inference_bad_max_tokens: 'max_tokens 1 ile {{max}} arasında olmalı.',
    inference_benchmark_not_found: 'Ölçüm bulunamadı.',
    inference_benchmark_running: 'Bu oturumda süren bir ölçüm var; bitmesini bekleyin.',
    inference_benchmark_too_long:
      'İstem ile yanıtın toplamı oturumun en uzun boyunu ({{max_model_len}} token) aşıyor.',
    inference_engine_architecture:
      'Seçilen motor bu sürümde {{family}} mimarisini yükleyemiyor. Başka bir motor seçin ya da modeli GGUF’a dönüştürün (Dışa Aktarımlar, taban modelden GGUF), GGUF’u kataloğa yerel model olarak ekleyin ve llama.cpp ile açın.',
    inference_engine_mismatch:
      'Bu model yalnızca vLLM ile sunulur (NVIDIA, local-docker); bu kurulum vLLM kullanmıyor.',
    inference_engine_needs_full_model:
      'TensorRT-LLM tam model sunar; bu versiyon taban model ve LoRA adapter’ı ile açılıyor. Versiyonun birleştirilmiş dışa aktarımını alın ya da vLLM seçin.',
    inference_engine_needs_gguf:
      'llama.cpp yalnızca katalogdaki GGUF modellerini sunar; bu model {{available}} ile açılır. Motoru Otomatik bırakın.',
    inference_engine_needs_llamacpp:
      'GGUF modeli yalnızca llama.cpp ile sunulur; {{engine}} GGUF açamaz. Motoru Otomatik ya da llama.cpp seçin.',
    inference_engine_setting_unsupported:
      'Bu ayarların TensorRT-LLM’de karşılığı yok: {{fields}}. Varsayılana alın ya da vLLM seçin.',
    inference_engine_unavailable:
      '{{engine}} motoru bu kurulumda bu oturum için kullanılamıyor (buradaki motorlar: {{available}}). Bir motorun nasıl ekleneceğini kılavuzun Çıkarım bölümü anlatır.',
    inference_memory_cap:
      'Açık oturumlar birlikte bu GPU’da oturumlara ayrılan bellek payını aşar. Bir oturumu durdurun ya da bu oturumun bellek payını düşürün.',
    inference_memory_reserved:
      'Açık çıkarım oturumları belleğin büyük kısmını tutuyor; bu iş için yer kalmadı. Bir oturumu durdurun ya da oturumun bellek payını düşürün.',
    inference_model_not_servable:
      'Bu model oturumda sunulamaz: oturumlar, Hugging Face deposu ya da yerel yolu olan metin üreten (LLM) modelleri sunar.',
    inference_no_merged_export:
      'Bu versiyonun tamamlanmış birleştirilmiş dışa aktarımı yok. Önce Birleştirilmiş safetensors ya da vLLM’e hazır dışa aktarımını alın ya da oturumu adapter ile açın.',
    inference_no_weights:
      'Model versiyonunun kaynak checkpoint’i yok; sunulacak ağırlık bulunamadı.',
    inference_not_ready: 'Oturum hazır değil (durum: {{status}}).',
    inference_not_supported:
      'Demo (mock) sağlayıcısında çıkarım oturumu açılamaz: gerçek bir model yüklenmez. NVIDIA’da local-docker (vLLM), Mac’te local-process gerekir.',
    inference_session_not_found: 'Oturum bulunamadı.',
    inference_ttl_too_long: 'Oturum ömrü en fazla {{max}} dakika olabilir.',
    inference_unknown_preset: 'Bilinmeyen hazır ayar. Kullanılabilenler: {{known}}.',
    inference_weights_not_applicable:
      'Burada ağırlık seçimi yapılamaz: yalnızca metin üreten oturumlarda, LoRA versiyonları için geçerlidir.',
    instruction_probe_not_found: 'Talimat sınaması bulunamadı.',
    instruction_probe_running: 'Bu oturumda süren bir talimat sınaması var; bitmesini bekleyin.',
    invalid_body: 'İstek gövdesi geçerli bir JSON nesnesi olmalı.',
    invalid_context_top_n:
      'Bağlama giren parça sayısı, getirilen parça sayısından (top_k) fazla olamaz.',
    invalid_role_name:
      'Rol adı küçük harfle başlar; yalnızca harf, rakam, “-” ve “_” içerir (2–40 karakter).',
    judge_session_is_target:
      'Ölçülen oturum kendi yargıcı olamaz; yargıç için ayrı bir oturum seçin.',
    judge_session_model_mismatch:
      'Yargıç oturumu setin yargıç modelini ({{judge_model}}) sunmuyor; bu taban modelle açılmış bir oturum seçin.',
    judge_session_not_found: 'Yargıç oturumu bulunamadı.',
    judge_session_project_mismatch: 'Yargıç oturumu ile değerlendirme seti aynı projede olmalı.',
    judge_session_required:
      'Yargıç {{judge_model}} yalnızca bir çıkarım oturumunda çalışır: bu modelle hazır bir oturum açıp değerlendirmede yargıç oturumu olarak seçin.',
    judge_session_without_judge: 'Bu setin yargıcı kapalı; yargıç oturumu verilemez.',
    last_project_owner:
      'Projenin son sahibi çıkarılamaz ya da rolü düşürülemez; önce başka bir üyeyi sahip yapın.',
    local_model_files_not_owned:
      'Yalnızca tarayıcıdan yüklenen modelin dosyaları silinir; sunucudaki dizine ve Ollama deposuna dokunulmaz.',
    local_model_not_found: 'Yol bulunamadı.',
    local_model_path_invalid: 'Yol mutlak olmalı.',
    local_model_path_outside:
      'Yol tanımlı yerel model dizinlerinin ({{roots}}) dışında ya da dışarı çıkan bir sembolik bağ içeriyor.',
    local_model_unrecognized:
      'Bu yol Akort’un okuyabildiği bir model değil. Hugging Face klasörü (config.json ve .safetensors dosyaları) ya da bir .gguf dosyası seçin (parçalı GGUF’ta ilk parça).',
    local_models_disabled:
      'Yerel model dizini tanımlı değil: .env’de LOCAL_MODELS_DIR’i mutlak bir yola ayarlayın ve servisleri yeniden başlatın (docs/install.md).',
    local_upload_bad_layout:
      'Bu dosyalar tek bir model olarak yüklenemez. Hugging Face klasörü (config.json ve en az bir .safetensors dosyası) ya da tek bir .gguf dosyası seçin; her dosya bir kez.',
    local_upload_bad_name: 'Geçersiz dosya adı.',
    local_upload_bad_type:
      '“{{file}}” yüklenemez: yalnızca model dosyaları kabul edilir. Pickle ağırlıklar ve .py dosyaları güvenlik nedeniyle reddedilir.',
    local_upload_chunk_too_large: 'Yükleme parçası çok büyük.',
    local_upload_disk_full:
      'Bu yükleme için diskte yeterli yer yok; bir güvenlik payı boş kalmalı.',
    local_upload_exists: 'Hedef dizin zaten var.',
    local_upload_incomplete: 'Yükleme tamamlanmadı. Eksik: {{missing}}.',
    local_upload_not_found: 'Yükleme ya da içindeki bu dosya bulunamadı.',
    local_upload_offset_mismatch:
      'Parça dosyanın kaldığı yerden devam etmiyor (şu ana kadar {{received_bytes}} bayt alındı).',
    local_upload_size_mismatch: 'Parça dosyanın bildirilen boyutunu aşıyor.',
    local_upload_too_large: 'Yükleme çok büyük.',
    memory_budget_full:
      'Bunun için ~{{requested_mb}} MB gerekiyor, ama bellek bütçesi ({{budget_mb}} MB) dolu: çalışan işler {{held_mb}} MB, açık oturumlar {{sessions_mb}} MB tutuyor. Bir iş bitince yeniden deneyin.',
    no_publishable_source:
      'Bu versiyon tam model üreten bir şablondan geliyor; Hub’a yayın şu an LoRA adapter’ı ya da tamamlanmış bir birleştirme/GGUF export’u için desteklenir. Model dosyalarını Dosyalar sekmesinden ya da “Paketli arşiv (zip)” export’uyla indirebilirsiniz.',
    permission_scope_mismatch:
      'Proje rolü yalnızca proje yetkisi taşır; bunlar proje yetkisi değil: {{outside}}.',
    project_archived: 'Proje arşivlenmiş; arşivden çıkarılmadan değişiklik yapılamaz.',
    rag_index_not_found: 'İndeks bulunamadı.',
    read_only_global_only: 'Salt okunur yalnızca küresel rolde anlamlıdır.',
    role_builtin: 'Hazır roller değiştirilemez ve silinemez; özel bir rol oluşturun.',
    role_exists: 'Bu adda bir rol zaten var.',
    role_in_use:
      'Bu rol hâlâ verilmiş durumda ({{assigned}}); önce o kullanıcılardan ya da proje üyeliklerinden alın.',
    route_permission_missing: 'Bu ucun yetki tanımı yok; erişim kapalı.',
    session_target_task:
      'Oturum hedefi yalnızca üretim görevlerinde ölçülür; bu set “{{task_type}}”.',
    stream_query_token_disabled: 'Sorgu dizesinde token kabul edilmiyor; akış bileti kullanın.',
    stream_ticket_invalid: 'Akış bileti geçersiz, süresi dolmuş ya da kullanılmış.',
    stream_ticket_scope_mismatch: 'Bu akış bileti başka bir akış için alınmış.',
    target_ambiguous: 'Oturum hedefiyle birlikte model versiyonu ya da checkpoint verilemez.',
    unknown_permission: 'Bilinmeyen yetki: {{unknown}}.',
    unknown_project_role: 'Bilinmeyen proje rolü. Geçerli roller: {{valid_roles}}.',
    unknown_stream_path: 'Bilinmeyen akış yolu.',
    memory_budget_too_small:
      'Bunun için ~{{needed_mb}} MB bellek gerekiyor; iş bütçesi {{budget_mb}} MB (işletim sistemi ve platform payı düşülmüş). Daha küçük bir model ya da nicemleme seçin.',
  },
  /**
   * Sunucu aciklamalarinin arayuz dilindeki karsiligi (lib/serverText.ts).
   * Anahtarlar sunucunun kararli `code`'laridir; yer tutucular `detail` /
   * `params`'tan gelir. `_<variant>` ile biten anahtar i18next context'iyle secilir.
   */
  preflight: {
    gguf_not_trainable:
      '“{{model_name}}” bir GGUF modeli: nicemlenmiş ağırlık eğitilemez. Aynı modelin Hugging Face klasörünü (safetensors) kataloğa ekleyin; GGUF’u çıkarım oturumunda kullanın.',
    inference_sessions_reserve_memory:
      '{{sessions}} açık çıkarım oturumuna yaklaşık {{reserved_mb}} bellek payı ayrılmış; tahmin kalan {{capacity_mb}} ile karşılaştırıldı. Eğitime daha çok yer için oturumları durdurun.',
    instruction_forgetting_risk:
      '{{train_rows}} örnekle {{epochs}} epoch, talimat koruma karışımı olmadan: model dil ve biçim talimatlarına uymayı kaybedebilir. Korumak istediğiniz talimatları içeren, alanın dilinde bir veri setini %10–20 karıştırın ya da epoch sayısını azaltın; etkiyi talimat sınamasıyla ölçün.',
    instruction_mix_not_found: 'Talimat koruma veri seti bulunamadı.',
    instruction_mix_other_project: 'Talimat koruma veri seti bu projenin değil.',
    instruction_mix_same_dataset: 'Talimat koruma veri seti, eğitim veri setinin kendisi olamaz.',
    instruction_mix_not_ready: 'Talimat koruma veri seti {{status}} durumunda; doğrulanmış olmalı.',
    instruction_mix_format:
      'Talimat koruma veri seti {{dataset_format}} formatında; instruction, messages ya da sharegpt olmalı.',
    instruction_mix_small:
      'İstenen pay için {{requested}} genel örnek gerekiyor, veri setinde {{available}} var; hepsi karıştırılır, pay hedefin altında kalır.',
    training_backend_unsloth:
      'Eğitim Unsloth ile koşacak. VRAM ve host RAM Unsloth’un kendi formülüyle tahmin edilir; Unsloth koşularının ölçümleri tahmini kalibre eder.',
    training_backend_auto_hf:
      'Eğitim Hugging Face (Transformers + PEFT) ile koşacak; Unsloth bu işte aşağıdaki nedenlerle kullanılamıyor.',
    unsloth_provider:
      'Unsloth yalnızca konteyner sağlayıcısında (local-docker) koşar; bu kurulumda {{provider}} var.',
    unsloth_node_unknown:
      'İşi alacak düğüm henüz bildirilmedi; NVIDIA GPU ve Unsloth imajı doğrulanamadı. Worker’ın çalıştığından emin olun.',
    unsloth_requires_cuda:
      'Unsloth NVIDIA GPU (CUDA) gerektirir; bu düğümün hesaplama arka ucu {{backend}}.',
    unsloth_gpu_unsupported:
      'Unsloth hesaplama yeteneği 7.0 (Volta) ve sonrası GPU’ları destekler; bu GPU {{compute_capability}}.',
    unsloth_image_missing:
      'Unsloth imajı bu düğümde yok: {{image}}. Derlemek için `make {{make_target}}`.',
    unsloth_quantization_unsupported:
      'Unsloth yolu {{quantization}} quantization’ını desteklemez. 4bit-nf4 (QLoRA) ya da none (16-bit LoRA) seçin.',
    unsloth_model_unsupported:
      '{{family}} mimarisi Unsloth’un hızlandırdığı mimariler arasında değil; bu model Hugging Face arka ucuyla eğitilir.',
    unsloth_dropout_slow:
      'lora_dropout {{lora_dropout}}: Unsloth’un hızlı LoRA yolu yalnızca dropout 0 iken kullanılır; LoRA katmanları daha yavaş koşar.',
    egress_not_enforced:
      "Bu sağlayıcıda ({{provider}}) ağ kısıtlaması ağ düzeyinde uygulanamaz; yalnızca Hugging Face çevrimdışı kipine alındı. Model host'taki Hugging Face önbelleğinde yoksa indirme adımında düşer.",
    egress_model_cache_missing:
      "Ağ çıkışı kapalı ama paylaşılan model önbelleği tanımlı değil; '{{model}}' internetsiz yüklenemez. TRAINING_HF_CACHE_VOLUME'u ayarlayın ya da ağ çıkışına izin verin.",
    egress_model_not_cached:
      "Ağ çıkışı kapalı ve '{{model}}' paylaşılan Hugging Face önbelleğinde ({{hf_home}}) yok. Modeli önce önbelleğe indirin ya da bu iş için ağ çıkışına izin verin.",
    egress_model_cache_unknown:
      "Ağ çıkışı kapalı; '{{model}}' modelinin paylaşılan önbellekte olup olmadığı bu sunucudan doğrulanamadı ({{hf_home}} okunamıyor). Model yoksa iş yükleme adımında düşer.",
    template_not_trainable:
      '{{template_key}} bir eğitim şablonu değil; değerlendirmeler Değerlendirmeler sayfasından (POST /evaluations) başlatılır.',
    dataset_not_ready:
      'Veri seti versiyonu {{status}} durumunda. Önce doğrulamanın tamamlanması gerekir.',
    format_mismatch:
      '{{template_key}} şablonu {{dataset_format}} formatını kabul etmiyor. Kabul edilenler: {{accepted_formats}}.',
    dataset_format_config_mismatch:
      'Veri seti {{dataset_format}} formatında, yapılandırma ise {{configured_format}} diyor; eğitim satırları yanlış okunur.',
    modality_mismatch:
      'Veri setinin modalitesi {{dataset_modality}}, şablon ise {{template_modality}} bekliyor.',
    init_from_adapter_settings:
      'Önceki versiyonun adaptörü kendi ayarlarıyla yüklenir; şu alanlar kaynaktan alındı: {{summary}}.',
    preference_fields_removed:
      'TRL 1.x ile kalkan alanlar yok sayıldı: {{summary}}. DPO artık her zaman referansla koşar (referans: adaptörleri kapalı taban model); referanssız tercih eğitimi için ORPO’yu seçin. Ayrı istem bütçesi yok: istem ve yanıt max_seq_length’te sondan kesilir.',
    split_leakage:
      '{{pair_count}} train/eval yakın kopya çifti var; değerlendirme sonuçları iyimser çıkabilir.',
    multi_label_data:
      'Veri seti çok etiketli: {{multi_label_rows}} satırda etiket bir liste. Tek etiketli eğitim (problem_type = single_label) bu satırları okuyamaz; çok etiketliyi (multi_label) seçin.',
    dataset_required: 'Bu şablon için bir veri seti versiyonu seçmelisiniz.',
    base_model_required: 'Bu şablon için bir taban model seçmelisiniz.',
    model_modality_mismatch:
      '{{model_name}} bir {{model_modality}} modeli; {{template_key}} şablonu {{template_modality}} modeli bekliyor.',
    model_template_mismatch:
      '{{template_key}} metin üreten (causal LM) bir taban model ister; {{model_name}} şu görevler için kataloglanmış: {{model_tasks}}.',
    model_task_unverified:
      '{{model_name}} katalogda {{template_task}} görevi için işaretlenmemiş; mimari uygunsa çalışır ama doğrulanmadı.',
    quantization_unsupported:
      '{{model_name}} için {{quantization}} desteklenmiyor. Desteklenenler: {{supported}}.',
    hf_token_missing:
      '{{model_name}} kapalı bir Hugging Face deposunda ve Hugging Face token’ı tanımlı değil; Ayarlar > Kimlik bilgileri bölümünden girin.',
    gated_repo_access_denied:
      '{{model_name}} kapalı bir Hugging Face deposunda ve tanımlı token bu depoya erişemiyor. Depo sahibinden {{url}} adresinde erişim isteyin; onaylanınca tekrar deneyin.',
    bitsandbytes_unavailable:
      "bitsandbytes CUDA çekirdeklerine bağlıdır; bu makinede {{backend}} arka ucu var. quantization='none' ve optim='adamw_torch' seçin (quantization’sız LoRA; CUDA dışında model fp32 yüklenir).",
    bitsandbytes_unavailable_quantized_only:
      'bitsandbytes CUDA çekirdeklerine bağlıdır; bu makinede {{backend}} arka ucu var. Bu model yalnızca 4-bit/8-bit ile kataloglanmış; quantization’sız çalışan daha küçük bir model seçin.',
    quantization_auto: 'Quantization otomatik seçildi: {{quantization}}.',
    quantization_auto_fits:
      'Otomatik seçim: bf16 LoRA. Model bf16’ya sığıyor (tahmin {{estimate_mb}} / {{capacity_mb}}); sunulan modelle aynı hassasiyette eğitilir.',
    quantization_auto_too_large:
      'Otomatik seçim: QLoRA (4-bit NF4). bf16 LoRA bu kartta sığmıyor (tahmin {{estimate_mb}} / {{capacity_mb}}). Adaptör sunumda bf16 tabana takılır; değerlendirme sunulan hassasiyetle ölçer, 4-bit tabandakinden düşük çıkabilir.',
    quantization_auto_model_requires:
      'Otomatik seçim: {{quantization}}; “{{model_name}}” yalnızca quantize yüklenebilir.',
    quantization_auto_no_bitsandbytes:
      'Otomatik seçim: quantization’sız LoRA; bitsandbytes CUDA ister ve bu makinede CUDA yok (model fp32 yüklenir).',
    model_not_verified: 'Bu model hiçbir GPU’da doğrulanmadı; tahmin daha belirsiz.',
    model_verified_on_other_gpu:
      'Bu modelin doğrulaması {{verified_on}} için yapıldı; bu makinede {{current}} var. Tahmin daha belirsiz.',
    vram_exceeded:
      'Tahmini VRAM {{estimate_mb}}, kapasite {{capacity_mb}}. Bu yapılandırma kuyruğa alınamaz.',
    vram_tight:
      'Tahmini VRAM kapasitenin {{utilization_fraction}} kadarı. Sınırda; bellek yetmeme riski var ama devam edebilirsiniz.',
    soft_vram_limit_exceeded:
      'Tahmin ({{estimate_mb}}), belirlediğiniz max_vram_mb sınırının ({{soft_limit_mb}}) üzerinde.',
    host_ram_exceeded:
      'Unsloth bu ayarda ~{{estimate_mb}} host RAM kullanır (katman sınırları host’a taşınır); iş konteynerinin sınırı {{budget_mb}}. İş, host RAM’i yetmediği için durdurulur.',
    host_ram_tight:
      'Unsloth bu ayarda ~{{estimate_mb}} host RAM kullanır (katman sınırları host’a taşınır); şu an işe verilebilecek boş bellek {{budget_mb}}. Bellek boşalmazsa iş, host RAM’i yetmediği için durdurulur.',
    host_ram_tight_hf:
      'Eğitim ~{{estimate_mb}} host RAM kullanır; şu an işe verilebilecek boş bellek {{budget_mb}}. Diğer uygulamaları kapatıp bellek boşaltın; aksi halde iş host RAM’i yetmediği için durdurulur.',
    host_ram_exceeded_hf:
      'Eğitim ~{{estimate_mb}} host RAM kullanır; iş konteynerinin sınırı {{budget_mb}}. İş, host RAM’i yetmediği için durdurulur.',
    seq_exceeds_model_context:
      'max_seq_length {{max_seq_length}}; model en fazla {{context_length}} token bağlamla eğitildi. Daha uzun dizilerde konum kodlaması bozulabilir.',
    seq_exceeds_model_positions:
      'max_seq_length {{max_seq_length}}; bu kodlayıcı model en fazla {{context_length}} konum taşıyor. Daha uzun dizide eğitim indeks hatasıyla durur.',
    modality_disabled: '{{modality}} modalitesi bu sürümde kapalı.',
    init_from_invalid: 'Bu model versiyonu bu işin başlangıç noktası olarak kullanılamaz.',
    disk_threshold_exceeded:
      'Disk kullanımı {{used_percent}}, eşik {{threshold_percent}}. Yeni iş kuyruğa alınmıyor; eski checkpoint’leri temizleyin.',
    queue_not_empty:
      'Kuyruktaki iş sayısı: {{active}}. GPU eşzamanlılığı 1; bu iş sırasını bekleyecek.',
    queue_not_empty_parallel:
      'Kuyruktaki iş sayısı: {{active}}. GPU eşzamanlılığı {{gpu_concurrency}}; bu iş bellek bütçesine sığarsa onların yanında koşar, sığmazsa bir iş bitince başlar.',
    duration_exceeds_time_limit:
      'Tahmini süre ({{estimate_seconds}}) iş süresi sınırını ({{limit_seconds}}) aşıyor.',
    duration_exceeds_time_limit_auto:
      'Tahmini süre ({{estimate_seconds}}) iş süresi sınırını ({{limit_seconds}}) aşıyor. Eğitim sınırda durur ve son checkpoint’inden kendiliğinden devam eder ({{resumes_needed}} kez).',
    duration_exceeds_time_limit_auto_short:
      'Tahmini süre ({{estimate_seconds}}) iş süresi sınırını ({{limit_seconds}}) aşıyor. {{resumes_needed}} devam gerekir ama otomatik devam sınırı {{auto_resume_max}}: kalanı elle devam ettirin ya da max_steps’i azaltın.',
    duration_exceeds_time_limit_manual:
      'Tahmini süre ({{estimate_seconds}}) iş süresi sınırını ({{limit_seconds}}) aşıyor. Otomatik devam kapalı: eğitim sınırda durur, son checkpoint’ten elle devam ettirmeniz gerekir.',
    gpu_device_unknown:
      'Seçilen kart (GPU {{requested}}) bu makinede yok. Kartı “Otomatik” bırakın ya da listeden başka bir kart seçin.',
    memory_budget_too_small:
      'Tahmini bellek {{estimate_mb}}; makinenin iş bütçesi {{budget_mb}} (işletim sistemi ve platform payı düşülmüş). Daha küçük bir model, nicemleme ya da dizi uzunluğu seçin.',
    memory_wait:
      'Bu iş ~{{need_mb}} ayıracak; şu an bütçede {{free_mb}} boş (koşan işler {{held_mb}}, oturumlar {{sessions_mb}}). Kuyrukta bekler, yer açılınca kendiliğinden başlar.',
  },
  vramSuggestion: {
    unsloth_zero_dropout:
      'lora_dropout’u 0 yapın (Unsloth’un birleşik LoRA çekirdekleri açılır, aktivasyon belleği 2,5-3,6 kat düşer).',
    use_4bit: '4-bit NF4 quantization’a geçin.',
    enable_grad_checkpointing: 'gradient_checkpointing’i açın.',
    reduce_batch:
      'per_device_batch_size değerini {{value}} yapıp gradient_accumulation_steps’i aynı oranda artırın (efektif batch değişmez).',
    reduce_seq_len: 'max_seq_length değerini {{value}} yapın.',
    use_paged_optimizer: "optim='paged_adamw_8bit' kullanın.",
    reduce_lora_r: 'lora_r değerini {{value}} yapın.',
    smaller_model:
      'Bu yapılandırma bu GPU için fazla. Daha küçük bir taban model seçin (örneğin 1.5B sınıfından).',
  },
  vramCalibration: {
    no_estimate: 'Tahmin yok; iş bu alan eklenmeden önce oluşturulmuş olabilir.',
    peak_unmeasured: 'Tepe VRAM ölçülemedi; bu host GPU belleğini raporlamıyor olabilir.',
    within_tolerance: 'Tahmin, ölçülen tepe değerle uyumlu.',
    under:
      'Tahmin ÖLÇÜLENDEN DÜŞÜKTÜ: bu yapılandırma için gösterilen bölge gerçekte olandan iyimserdi. Aynı koşulda batch büyütmeden önce bu sapma dikkate alınmalı.',
    over: 'Tahmin ÖLÇÜLENDEN YÜKSEKTİ: donanım gereğinden fazla dolu gösterildi; aynı koşulda daha büyük batch denenebilir.',
  },
  judgeCheck: {
    no_readable_score: 'Yargıç hiçbir örnekte okunabilir bir puan üretmedi; ayırt etme ölçülemedi.',
    all_same_score:
      'Yargıç tüm örneklere aynı puanı verdi; bu puan ayırt etmiyor ve karşılaştırmada kullanılamaz.',
    degenerate_criteria:
      'Şu ölçüt(ler) tüm örneklere aynı puanı verdi ve hiçbir şey ölçmüyor: {{criteria}}.',
    distinct_scores: 'Puanlar {{distinct_scores}} farklı değer aldı.',
    parse_rate_unknown: 'Okunamayan cevap oranı hesaplanmadı.',
    parse_failures_high:
      'Örneklerin {{unreadable_fraction}} kadarı puanlanamadı: yargıç okunabilir bir sayı üretmedi. Ortalama yalnızca ayrıştırılabilen azınlığı temsil eder; daha yetkin bir yargıç modeli seçin.',
    parse_failures_low: 'Okunamayan cevap oranı: {{unreadable_fraction}}.',
    reference_not_run: 'Referans kontrolü koşulmadı (reference_probe kapalı olabilir).',
    reference_higher: 'Altın cevap, modelin cevabından {{gap}} puan yüksek puanlandı.',
    reference_not_higher:
      'Altın cevap, modelin cevabından yüksek puanlanmadı (fark {{gap_delta}}). İki okuması var: yargıç ayırt etmiyor olabilir ya da model gerçekten referans düzeyinde olabilir. Her iki durumda da bu puanlar modeli referanstan AYIRAMAZ; birkaç örneğe elle bakın.',
    position_not_run:
      'Pozisyon takası koşulmadı ya da hiçbir çiftte okunabilir bir tercih olmadı; yargıcın konum yanlılığı bilinmiyor.',
    position_failed:
      'Yargıç pozisyon yanlılığı ya da tutarsızlık gösteriyor (ilk konum oranı {{first_position_rate}}, tarafsız değer 0,50; çelişki oranı {{conflict_rate}}).',
    position_biased:
      'Yargıç cevapları sıralarına göre sistematik olarak tercih ediyor (ilk konum oranı {{first_position_rate}}, tarafsız değer 0,50). Puanları karşılaştırmada kullanmadan önce rubriği ya da yargıç modelini değiştirin.',
    position_biased_first:
      'Yargıç ilk sıradaki cevabı sistematik olarak tercih ediyor (ilk konum oranı {{first_position_rate}}, tarafsız değer 0,50). Puanları karşılaştırmada kullanmadan önce rubriği ya da yargıç modelini değiştirin.',
    position_biased_second:
      'Yargıç ikinci sıradaki cevabı sistematik olarak tercih ediyor (ilk konum oranı {{first_position_rate}}, tarafsız değer 0,50). Puanları karşılaştırmada kullanmadan önce rubriği ya da yargıç modelini değiştirin.',
    position_inconsistent:
      'Aynı çiftte iki sırada iki farklı karar verilmiş (çelişki oranı {{conflict_rate}}). Yargıç tutarlı bir tercih üretmiyor.',
    position_underpowered:
      'Yalnızca {{pair_count}} çift karşılaştırıldı; bu sayıda oranın kendisi gürültüdür. En az {{minimum_pairs}} çift önerilir.',
    position_caveat:
      'Yalnızca {{pair_count}} okunabilir çift var ({{unreadable_count}} çift okunamadı, en az {{minimum_pairs}} gerekir).',
    position_unreliable:
      'Yalnızca {{pair_count}} okunabilir çift var ({{unreadable_count}} çift okunamadı, en az {{minimum_pairs}} gerekir). Bu kadar az kanıtla yanlılık yok denemez; ölçülmemiş sayılır.',
    position_passed:
      'İlk konum oranı {{first_position_rate}} (tarafsız değer 0,50), çelişki oranı {{conflict_rate}}.',
    position_no_decision: 'Yargıç hiçbir çiftte okunabilir bir tercih belirtmedi.',
    human_not_compared:
      'İnsan referans kümesiyle karşılaştırılmadı; yargıcın geçerliliği yalnızca kendi iç tutarlılığına dayanıyor.',
    human_below_floor:
      'İnsan uyumu kappa={{kappa}} ({{interpretation}}), aranan taban {{floor}}. Ham eşleşme {{raw_agreement_fraction}} görünüyor ama bunun {{inflation_points}} puanı şansa düşüyor.',
    human_underpowered:
      'İnsan uyumu kappa={{kappa}}, ama yalnızca {{item_count}} madde üzerinde (en az {{minimum_items}} gerekir); bu sayıda kappa gürültüdür ve ölçülmüş sayılmaz.',
    human_passed: 'İnsan uyumu kappa={{kappa}} ({{interpretation}}).',
    kappa: {
      hesaplanamadi: 'hesaplanamadı',
      sanstan_kotu: 'şanstan kötü',
      yok_denecek_kadar_az: 'yok denecek kadar az',
      zayif: 'zayıf',
      orta: 'orta',
      iyi: 'iyi',
      cok_iyi: 'çok iyi',
    },
  },
  hardwareNote: {
    fallback_assumed:
      'Donanım ölçülemedi; bu profil bir VARSAYIMDIR ({{assumed_memory_gb}} GB). Gerçek değerler için `make agent` ile host ajanını çalıştırın ya da Donanım sayfasından profil seçin.',
    measured_profile: 'Bu profil makinenizden ÖLÇÜLEN değerlerden üretildi.',
    custom_profile: 'Bu profil elle girilen değerlerden üretildi; makinede ölçülmedi.',
    spec_from_catalog:
      'Bazı değerler üreticinin bildirdiği değerlerdir ({{profile_name}}); ölçülmedi. Bellek, çekirdek ve RAM bu makinede ölçüldü.',
    spec_from_catalog_bandwidth_tdp:
      'Bant genişliği ve TDP üreticinin bildirdiği değerlerdir ({{profile_name}}); ölçülmedi. Bellek, çekirdek ve RAM bu makinede ölçüldü.',
    spec_from_catalog_bandwidth:
      'Bant genişliği üreticinin bildirdiği değerdir ({{profile_name}}); ölçülmedi. Bellek, çekirdek ve RAM bu makinede ölçüldü.',
    spec_from_catalog_tdp:
      'TDP üreticinin bildirdiği değerdir ({{profile_name}}); ölçülmedi. Bellek, çekirdek ve RAM bu makinede ölçüldü.',
    bandwidth_unmeasured:
      'Bellek bant genişliği ölçülmemiş; token/s tahmini verilmez. `make agent-once` ile kendi makinenizde ölçebilirsiniz.',
    mps_no_bitsandbytes:
      'bitsandbytes CUDA’ya bağlıdır; Apple Silicon’da 4-bit/8-bit QLoRA kullanılamaz. Küçük modeller quantization’sız LoRA ile eğitilebilir; model fp32 yüklenir (parametre başına 4 bayt).',
    mps_no_docker_gpu: 'Docker macOS’ta GPU’ya erişemez; eğitim host process runner ile çalışır.',
    mps_shared_memory:
      'Bellek CPU ile paylaşılır; büyük modellerde sistem takas yapmaya başlar ve hız ciddi düşer.',
    rocm_unverified: 'ROCm desteği bu sürümde doğrulanmadı; kapasite hesabı bilgi amaçlıdır.',
    cpu_slow:
      'CPU eğitimi yalnızca çok küçük modeller ve doğrulama amaçlıdır; GPU’ya göre {{slowdown_min}}-{{slowdown_max}} kat yavaştır.',
    spark_unified_memory:
      'Birleşik bellek: {{total_gb}} GB CPU ve GPU arasında paylaşılır (işletim sisteminin gördüğü ~{{visible_gib}} GiB); kullanılabilir pay ölçülmemiş bir varsayımdır.',
    spark_arm64_images:
      'CPU aarch64 mimarisindedir. Varsayılan eğitim imajları linux/amd64’tür; bu makinede NGC tabanlı arm64 imajları gerekir: make build-training-spark.',
    spark_host_lockup:
      'Bellek taşması Python OOM hatası yerine host kilitlenmesi olarak gelebilir; TRAINING_CUDA_MEMORY_FRACTION ile süreç başına tavan konur (docs/hardware/dgx-spark.tr.md).',
    spark_bandwidth_reported:
      'Bant genişliği üreticinin bildirdiği değerdir, ölçülmemiştir. Kendi makinenizde ölçmek için: make agent-once',
  },
  capacityBlocker: {
    unknown_quantization: 'Bilinmeyen quantization: {{quantization}}.',
    unknown_quantization_assumed_bf16:
      'Bilinmeyen quantization ({{quantization}}); bf16 varsayıldı.',
    bitsandbytes_unavailable:
      'bitsandbytes CUDA’ya bağlıdır; Apple Silicon’da 4-bit/8-bit quantization ile eğitim yapılamaz. Quantization’sız LoRA kullanın (model fp32 yüklenir).',
    quantization_backend_mismatch:
      '{{quantization}}, {{backend}} arka ucunda desteklenmiyor. Desteklenen arka uçlar: {{supported_backends}}.',
    requires_prequantized_base:
      '{{quantization}} için taban model ZATEN bu formatta olmalıdır; eğitim sırasında quantize etme yapılmaz.',
    paged_optimizer_unavailable:
      'Sayfalanmış optimizer’lar yalnızca CUDA’da çalışır; `adamw_torch` kullanın.',
    cpu_full_finetune: 'CPU’da tam ince ayar pratikte tamamlanamaz.',
    mlx_requires_apple: 'MLX formatı yalnızca Apple Silicon üzerinde çalışır.',
    fp8_unsupported:
      'FP8 için Ada ({{required_capability}}) veya daha yeni bir GPU gerekir; bu GPU {{compute_capability}}.',
    bandwidth_unknown:
      'Bu donanım için bellek bant genişliği bilinmiyor; token/sn tahmini üretilmedi. Host ajanını çalıştırın (ölçüm açık gelir): make agent',
  },
  evidenceSpec: {
    accuracy: 'doğru tahmin / toplam örnek',
    f1_micro:
      '2TP / (2TP + FP + FN), sınıflar üzerinden (etiket dışı tahmin yoksa accuracy ile aynı)',
    f1_macro: 'sınıf başına F1’in düz ortalaması',
    f1_weighted: 'sınıf başına F1’in destek ağırlıklı ortalaması',
    pr_auc: 'precision-recall eğrisi altında kalan alan',
    roc_auc: 'ROC eğrisi altında kalan alan',
    brier_score: '(olasılık - sonuç)^2 toplamı / toplam örnek',
    expected_calibration_error: 'bin başına |güven - doğruluk| farkının ağırlıklı ortalaması',
    eval_loss: 'örnek başına yanıt-token kaybının ortalaması (istem tokenları maskeli)',
    perplexity: 'exp(eval_loss)',
    eval_loss_full_sequence: 'örnek başına tüm dizi (istem dahil) kaybının ortalaması',
    perplexity_full_sequence: 'exp(eval_loss_full_sequence)',
    exact_match: 'birebir eşleşen yanıt / toplam örnek',
    rouge_l: 'örnek başına ROUGE-L F1’in ortalaması',
    exact_match_normalized: 'normalize metinde birebir eşleşen yanıt / toplam örnek',
    rouge_l_normalized: 'normalize metinde örnek başına ROUGE-L F1’in ortalaması',
    judge_score: 'rubrik puanlarının ortalaması',
    wer_raw: 'düzenleme mesafesi / referans kelime sayısı',
    wer_normalized: 'düzenleme mesafesi / referans kelime sayısı (normalize metin)',
    cer_raw: 'düzenleme mesafesi / referans karakter sayısı',
    cer_normalized: 'düzenleme mesafesi / referans karakter sayısı (normalize metin)',
    rtf: 'toplam işleme süresi / toplam ses süresi',
    mrr: 'ilk ilgili sonucun sıra sayısının tersi, sorgular üzerinde ortalama',
    recall_at_k: 'ilk k içinde getirilen ilgili / toplam ilgili, sorgular üzerinde ortalama',
    hit_rate_at_k: 'ilk k içinde en az bir ilgili sonuç bulunan sorgu / toplam sorgu',
    ndcg_at_k: 'DCG@k / ideal DCG@k (ideal: toplam ilgili sayısından), sorgular üzerinde',
  },
  jobFailure: {
    outputLabel: 'Ham çıktı',
    outputHint: 'Konteyner ve betik çıktısı, kaydedildiği gibi (çevrilmez).',
    runtime: 'Konteyner çalışma zamanı hatasıyla sonlandı.',
    oom: 'GPU belleği yetmedi (OOM).',
    host_oom: 'Konteyner host RAM sınırını ({{limit_mb}}) aştı ve durduruldu (OOMKilled).',
    host_oom_unlimited: 'Host’un RAM’i yetmedi; çekirdek konteyneri durdurdu (OOMKilled).',
    cancelled: 'Kullanıcı tarafından iptal edildi.',
    cancel_forced:
      'İptal edildi ancak süreç {{grace_seconds}} içinde çıkmadığı için zorla sonlandırıldı; iptal anındaki checkpoint yazılmamış olabilir. Son yüklenen checkpoint geçerlidir.',
    cancel_signal:
      'İptal edildi ancak süreç temiz çıkmadı (sinyal {{signal}} ile sonlandı); iptal anındaki checkpoint yazılmamış olabilir. Son yüklenen checkpoint geçerlidir.',
    cancel_crashed:
      'İptal sırasında süreç hatayla çöktü (çıkış kodu {{exit_code}}); iptal checkpoint’i yazılmamış olabilir.',
    killed_by_signal: 'Süreç sinyal {{signal}} ile sonlandı.',
    process_not_found: 'Süreç bulunamadı.',
    training_failed: 'Eğitim başarısız oldu.',
    cancelled_in_queue: 'Kuyruktayken iptal edildi.',
    cancelled_after_orphan: 'Worker bağlantısı koptuktan sonra iptal edildi.',
    orphaned: 'Worker’ın kalp atışı kesildi. Son checkpoint’ten devam edebilirsiniz.',
    inference_launch_failed: 'Çıkarım motoru başlatılamadı.',
    inference_startup_timeout: 'Çıkarım motoru {{seconds}} sn içinde hazır olmadı; durduruldu.',
    inference_exited: 'Çıkarım motoru hazır olmadan kapandı. Ayrıntı için motorun çıktısına bakın.',
    inference_crashed: 'Çıkarım motoru çalışırken kapandı. Ayrıntı için motorun çıktısına bakın.',
    inference_failed: 'Çıkarım oturumu başarısız oldu.',
    inference_benchmark_not_ready: 'Ölçüm başlarken oturum hazır değildi.',
    inference_benchmark_no_success: 'Hiçbir istek başarılı olmadı.',
    inference_probe_not_ready: 'Oturum hazır değil; sınama başlatılamadı.',
    inference_probe_no_answer: 'Hiçbir sınama yanıt alamadı; motorun çıktısına bakın.',
    worker_stopped:
      'Worker durduruldu (yeniden başlatma ya da güncelleme); eğitim yarıda kesildi. Son checkpoint’ten devam edebilirsiniz.',
    unsupervised_stopped:
      'Eğitimi yürüten worker yoktu; sahipsiz kalan eğitim durduruldu. Son checkpoint’ten devam edebilirsiniz.',
    training_timeout:
      'Eğitim {{hours}} saatlik süre sınırını aştı ve durduruldu (TRAINING_JOB_TIMEOUT_HOURS). Son checkpoint’ten devam edebilirsiniz.',
    job_worker_stopped:
      'Worker durduruldu (yeniden başlatma ya da güncelleme); iş yarıda kesildi. Yeniden başlatın.',
    job_unsupervised: 'İşi yürüten worker yoktu; sahipsiz kalan iş durduruldu. Yeniden başlatın.',
    job_timeout: 'İş {{hours}} saatlik süre sınırını aştı ve durduruldu. Yeniden başlatın.',
    disk_full:
      'Disk doluluğu %{{percent}} ile koşu sırasındaki durdurma eşiğini (%{{threshold}}, DISK_RUNTIME_STOP_PERCENT) aştı; eğitim checkpoint yazılarak durduruldu. Yer açıp son checkpoint’ten devam edebilirsiniz.',
    runner_error:
      'Eğitimi yürüten worker beklenmedik bir hatayla durdu; eğitim durduruldu. Son checkpoint’ten devam edebilirsiniz.',
    job_runner_error:
      'İşi yürüten worker beklenmedik bir hatayla durdu; iş durduruldu. Yeniden başlatın.',
    queue_lost:
      'İş, kuyruk kaydını ikinci kez kaybetti ve hiçbir worker tarafından alınmadı. Redis ve GPU worker’ının durumunu kontrol edip işi yeniden başlatın.',
    training_launch_failed: 'Eğitim konteyneri başlatılamadı.',
    post_processing: 'Eğitim tamamlandı ancak son işlem adımları başarısız oldu.',
    data_error: 'Eğitim betiği bir veri hatası bildirdi.',
    non_finite_loss:
      'Kayıp ya da gradyan sonlu değil (NaN/inf); ağırlıklar bozulduğu için eğitim durduruldu.',
    validation: 'Eğitim yapılandırması doğrulanamadı.',
    infrastructure: 'İş bir altyapı hatası nedeniyle tamamlanamadı.',
    evaluation_failed: 'Değerlendirme başarısız oldu.',
    evaluation_cancelled: 'Değerlendirme kullanıcı tarafından iptal edildi.',
    rag_index_cancelled: 'İndeksleme kullanıcı tarafından iptal edildi.',
    rag_evaluation_cancelled: 'Retrieval değerlendirmesi kullanıcı tarafından iptal edildi.',
    export_runtime: 'Dışa aktarım çalışma zamanı hatasıyla sonlandı. Ayrıntı için log’a bakın.',
    export_oom: 'Dışa aktarım sırasında bellek yetmedi (OOM).',
    export_host_oom:
      'Dışa aktarım sırasında bellek yetmedi: {{limit_mb}} sınırını aştı. Makinede bellek boşaltın ya da sınırı yükseltin (TRAINING_JOB_MEMORY_HEADROOM_MB, TRAINING_JOB_MEMORY_LIMIT_MB).',
    export_cancelled: 'Dışa aktarım kullanıcı tarafından iptal edildi.',
    export_failed: 'Dışa aktarım başarısız oldu.',
    export_orphaned:
      'Dışa aktarımı yürüten worker yanıt vermedi ve iş hiç tamamlanmadı. Yeniden başlatabilirsiniz.',
    export_launch_failed: 'Dışa aktarım konteyneri başlatılamadı.',
    rag_indexing_exit: 'İndeksleme konteyneri {{exit_code}} koduyla sonlandı.',
    rag_indexing_exit_runtime:
      'İndeksleme konteyneri çalışma zamanı hatasıyla sonlandı (çıkış kodu {{exit_code}}).',
    rag_indexing_exit_oom:
      'İndeksleme konteynerinde bellek yetmedi (OOM, çıkış kodu {{exit_code}}).',
    rag_indexing_exit_cancelled: 'İndeksleme konteyneri iptal edildi (çıkış kodu {{exit_code}}).',
    rag_query_embedding_exit: 'Sorgu gömme konteyneri {{exit_code}} koduyla sonlandı.',
    rag_query_embedding_exit_runtime:
      'Sorgu gömme konteyneri çalışma zamanı hatasıyla sonlandı (çıkış kodu {{exit_code}}).',
    rag_query_embedding_exit_oom:
      'Sorgu gömme konteynerinde bellek yetmedi (OOM, çıkış kodu {{exit_code}}).',
    rag_query_embedding_exit_cancelled:
      'Sorgu gömme konteyneri iptal edildi (çıkış kodu {{exit_code}}).',
    rag_reranking_exit: 'Yeniden sıralama konteyneri {{exit_code}} koduyla sonlandı.',
    rag_reranking_exit_runtime:
      'Yeniden sıralama konteyneri çalışma zamanı hatasıyla sonlandı (çıkış kodu {{exit_code}}).',
    rag_reranking_exit_oom:
      'Yeniden sıralama konteynerinde bellek yetmedi (OOM, çıkış kodu {{exit_code}}).',
    rag_reranking_exit_cancelled:
      'Yeniden sıralama konteyneri iptal edildi (çıkış kodu {{exit_code}}).',
    rag_index_failed: 'İndeksleme başarısız oldu.',
    rag_evaluation_failed: 'Retrieval değerlendirmesi başarısız oldu.',
  },
  questionText: {
    annexBadge: 'Ek XI {{item}}',
    sections: {
      motivation: 'Motivasyon',
      composition: 'Bileşim',
      collection: 'Toplama süreci',
      preprocessing: 'Ön işleme ve etiketleme',
      uses: 'Kullanım',
      maintenance: 'Bakım',
      use: 'Kullanım',
      limitations: 'Sınırlar',
      accountability: 'Sorumluluk',
    },
    datasheet: {
      purpose: 'Veri seti hangi amaçla oluşturuldu?',
      creators: 'Kim oluşturdu, kimin adına?',
      instances: 'Her örnek neyi temsil ediyor (belge, olay, konuşma...)?',
      sampling: 'Tüm popülasyon mu, bir örneklem mi? Örneklem ise nasıl seçildi?',
      sensitive_content: 'Kişisel veri ya da hassas içerik (sağlık, kimlik, konum...) içeriyor mu?',
      known_gaps: 'Bilinen eksikler neler? Hangi gruplar, durumlar ya da diller temsil edilmiyor?',
      collection_process: 'Veri nasıl toplandı (kaynak, araç, kişi)?',
      consent: 'Veri sahiplerinden rıza ya da başka bir hukuki dayanak var mı?',
      collection_period: 'Hangi zaman aralığında toplandı?',
      cleaning: 'Hangi temizleme ve filtreleme adımları uygulandı?',
      labeling: 'Etiketler nasıl ve kim tarafından üretildi?',
      intended_uses: 'Hangi kullanımlar için uygun?',
      unsuitable_uses: 'Hangi kullanımlar için UYGUN DEĞİL?',
      maintainer: 'Bakımı kim yapıyor, hatalar nereye bildirilir?',
    },
    declarations: {
      intended_use:
        'Model hangi görevler için ve hangi tür sistemlere entegre edilmek üzere üretildi?',
      acceptable_use_policy:
        'Kabul edilebilir kullanım politikası: hangi kullanımlar YASAK ya da uygun değil?',
      known_limitations: 'Bilinen sınırlar ve başarısızlık kipleri (ölçülenlere ek olarak)?',
      contact: 'Model hakkında sorular ve olay bildirimleri nereye iletilir?',
    },
  },
  dossierText: {
    disclaimer:
      'Bu dosya AB Yapay Zekâ Yasası Ek XI’in yapısını izler ve her maddenin kanıtını gösterir. Hukuki bir uygunluk değerlendirmesi değildir.',
    title_1a: 'Görevler ve entegrasyon',
    requirement_1a:
      'Modelin yapması amaçlanan görevler ve entegre edilebileceği yapay zekâ sistemlerinin türü ve niteliği.',
    title_1b: 'Kabul edilebilir kullanım',
    requirement_1b: 'Uygulanan kabul edilebilir kullanım politikaları.',
    title_1c: 'Yayın ve dağıtım',
    requirement_1c: 'Yayın tarihi ve dağıtım yöntemleri.',
    title_1d: 'Mimari ve parametreler',
    requirement_1d: 'Mimari ve parametre sayısı.',
    title_1e: 'Modalite ve biçim',
    requirement_1e: 'Girdi ve çıktıların modalitesi ve biçimi.',
    title_1f: 'Lisans',
    requirement_1f: 'Lisans.',
    title_2a: 'Entegrasyon araçları',
    requirement_2a:
      'Modelin sistemlere entegrasyonu için gereken teknik araçlar (kullanım talimatı, altyapı, araçlar).',
    title_2b: 'Tasarım ve eğitim yöntemi',
    requirement_2b:
      'Tasarım özellikleri ve eğitim süreci: yöntemler, temel tasarım kararları, modelin neyi optimize ettiği.',
    title_2c: 'Veri: tür, köken, küratörlük',
    requirement_2c:
      'Eğitim, test ve doğrulama verisi: tür ve köken, küratörlük yöntemleri, veri noktası sayısı, kapsam; verinin nasıl elde edildiği ve seçildiği.',
    title_2c_bias: 'Veri uygunsuzluğu ve yanlılık tespiti',
    requirement_2c_bias:
      'Veri kaynaklarının uygunsuzluğunu ve tanımlanabilir yanlılıkları tespit etmek için alınan önlemler.',
    title_2d: 'Hesaplama kaynakları',
    requirement_2d:
      'Eğitimde kullanılan hesaplama kaynakları (örn. kayan nokta işlem sayısı), eğitim süresi ve ilgili ayrıntılar.',
    title_2e: 'Enerji tüketimi',
    requirement_2e:
      'Bilinen ya da tahmin edilen enerji tüketimi. Bilinmiyorsa kullanılan hesaplama kaynaklarına dayandırılabilir.',
    title_s2_1: 'Değerlendirme stratejisi',
    requirement_s2_1:
      'Değerlendirme stratejileri ve sonuçları: ölçütler, metrikler ve sınırların belirlenme yöntemi.',
    title_s2_2: 'Çekişmeli test',
    requirement_s2_2: 'İç ve/veya dış çekişmeli test (red teaming) için alınan önlemler.',
    title_s2_3: 'Sistem mimarisi',
    requirement_s2_3:
      'Yazılım bileşenlerinin birbirini nasıl beslediğini ve genel işleme nasıl entegre olduğunu açıklayan sistem mimarisi.',
    topic_govern_1_1: 'Yasal ve düzenleyici gereklilikler anlaşılır ve yönetilir',
    topic_govern_2_1: 'Roller, sorumluluklar ve iletişim hatları belgelenir',
    topic_map_1_1: 'Amaçlanan kullanım ve bağlam belgelenir',
    topic_map_4_1: 'Üçüncü taraf veri ve bileşenlerin hukuki ve teknik riskleri',
    topic_measure_2_5: 'Geçerlilik ve güvenilirlik gösterilir',
    topic_measure_2_11: 'Adillik ve yanlılık değerlendirilir',
    topic_measure_2_12: 'Eğitimin çevresel etkisi değerlendirilir ve belgelenir',
    topic_manage_4_1: 'Dağıtım sonrası izleme',
    note_manage_4_1:
      'Platform üretim servisi sunmaz (yalnızca geliştirme amaçlı, süreli çıkarım oturumları vardır); dağıtım sonrası izleme, modeli çalıştıran sistemin sorumluluğundadır.',
  },
  dossierSummary: {
    intended_use_missing: 'Amaçlanan kullanım beyan edilmedi.',
    policy_missing: 'Kabul edilebilir kullanım politikası beyan edilmedi.',
    release_exported:
      'Versiyon {{created_date}} tarihinde oluşturuldu; {{export_count}} dağıtım biçimi üretildi.',
    release_not_exported:
      'Versiyon {{created_date}} tarihinde oluşturuldu; henüz dışa aktarılmadı.',
    param_count_missing: 'Taban modelin parametre sayısı kayıtlı değil.',
    architecture: '{{family}} ailesi, {{param_count}} parametre.',
    architecture_adapter: '{{family}} ailesi, {{param_count}} parametre; LoRA adaptörü.',
    architecture_full: '{{family}} ailesi, {{param_count}} parametre; tam ağırlık.',
    training_data_missing: 'Eğitim verisi kaydı yok.',
    modality: 'Modalite: {{modality}}; görev: {{task_type}}; veri biçimi: {{data_format}}.',
    licenses: 'Taban model: {{base_license}}; veri seti: {{data_license}}.',
    no_training_job: 'Kaynak eğitim işi yok.',
    integration:
      'Kullanım örneği model kartında; yükleme için gereken kütüphane sürümleri eğitim konteynerinde ölçüldü.',
    design:
      'Şablon {{template_key}} v{{template_version}}; seed {{seed}}; çözümlenmiş yapılandırma kayıtlı.',
    data_documented:
      '{{row_count}} örnek, içerik hash’i ve split ölçüldü; köken ve küratörlük datasheet’te beyan edildi.',
    datasheet_incomplete: 'Datasheet’te yanıtsız zorunlu soru sayısı: {{missing_count}}.',
    leakage_not_scanned: 'Train/eval sızıntı taraması koşmamış.',
    leakage_scan: 'Sızıntı taraması ({{method}}, eşik {{threshold}}): {{pair_count}} çift.',
    minority_ratio: 'Azınlık sınıf oranı {{minority_ratio}}.',
    subgroup_evaluations: 'Alt grup analizi yapılan değerlendirme sayısı: {{evaluation_count}}.',
    no_subgroup_analysis: 'Alt grup analizi yapılmadı.',
    duration_missing: 'Eğitim süresi kayıtlı değil.',
    flops: '{{total_flops}} FLOP.',
    no_flops: 'FLOP sayacı raporlamadı.',
    duration: 'Süre {{duration_seconds}}.',
    accelerator: 'Hızlandırıcı: {{accelerator}}.',
    unknown_accelerator: 'Hızlandırıcı bilinmiyor.',
    energy_measured: '{{kwh}} kWh ölçüldü (kapsama {{coverage_fraction}}).',
    energy_with_carbon:
      '{{kwh}} kWh ölçüldü (kapsama {{coverage_fraction}}); ~{{carbon_grams}} g CO2e.',
    energy_reason: 'Enerji ölçülemedi.',
    energy_reason_power_not_reported:
      'Bu donanım güç ölçümü raporlamıyor (Apple MPS ve güç sayacı sunmayan bazı NVIDIA kartları); enerji ölçülemedi.',
    energy_reason_no_continuous_window: 'Güç örnekleri sürekli bir pencere oluşturmuyor.',
    energy_reason_partial_coverage: 'Güç telemetrisi koşunun yalnızca bir kısmını kapsıyor.',
    energy_reason_run_in_progress: 'Koşu sürüyor; o ana kadarki değer koşunun enerjisi değildir.',
    energy_reason_telemetry_exceeds_run:
      'Telemetri koşudan uzun ve koşunun penceresi bilinmiyor; enerjinin koşuya ait kısmı ayrılamıyor.',
    energy_derived:
      'Ek XI 2(e) gereği hesaplama kaynaklarına dayandırıldı (bkz. 2d); kWh değeri üretilmedi.',
    energy_missing: 'Enerji ölçülemedi ve dayandırılacak hesaplama kaydı yok.',
    evaluations_complete:
      'Tam kanıtlı değerlendirme sayısı: {{evaluation_count}}; her metrik n, güven aralığı, split hash ve set sürümüyle birlikte.',
    evidence_incomplete:
      'Kanıt satırı tam olan bir değerlendirme yok; değerlendirmeyi yeniden koşturun.',
    not_evaluated: 'Model değerlendirilmedi.',
    red_teaming_out_of_scope:
      'Çekişmeli test (red teaming) platformun kapsamında değil; kapsama alınması ayrı bir mimari karar (ADR) gerektirir. Bölüm 2 yalnızca sistemik riskli modeller için zorunludur.',
    system_architecture_out_of_scope:
      'Bu dosya bir MODELİ belgeler; modeli içeren sistemin mimarisi onu entegre eden tarafın kapsamındadır.',
  },
  promoteGate: {
    mock_version: 'Mock (DEMO) koşudan türeyen versiyonlar kayıt defterine terfi edilemez.',
    no_gold_suite: 'Projede gold set tanımlı değil; kapı uygulanmadı.',
    not_evaluated_on_gold:
      'Bu versiyon gold set üzerinde değerlendirilmemiş. Önce gold set değerlendirmesini çalıştırın.',
    first_promote: 'Terfi edilmiş bir versiyon yok; bu ilk terfi.',
    incumbent_not_evaluated: 'Mevcut versiyonun gold set sonucu yok; karşılaştırma yapılamadı.',
    precision_mismatch:
      'Aday ve mevcut versiyon farklı hassasiyetle ölçüldü (aday `{{candidate}}`, mevcut `{{incumbent}}`); karşılaştırma geçersiz. Mevcut versiyonu gold set üzerinde yeniden değerlendirin.',
    precision_mismatch_unrecorded:
      'Mevcut versiyonun ölçüm hassasiyeti kayıtlı değil (bu kayıt başlamadan önce, CUDA’da genellikle 4-bit tabanla ölçülürdü); aday `{{candidate}}` ile ölçüldü. Mevcut versiyonu gold set üzerinde yeniden değerlendirin.',
    metric_not_comparable: '“{{metric}}” metriği karşılaştırılamadı; kapı uygulanmadı.',
    better:
      'Gold set “{{metric}}” metriğinde mevcut versiyondan iyi ({{candidate}} / {{incumbent}}).',
    noise_caveat:
      'Ancak fark ölçüm belirsizliğinden küçük: bu gold set’te bu büyüklükte bir fark gürültüden ayrılamaz.',
    no_difference:
      'Gold set “{{metric}}” metriğinde fark YOK ({{candidate}}). Daha iyi olduğu gösterilmediği için terfi edilmedi.',
    below_detectable:
      'Gold set “{{metric}}” metriğinde fark ölçüm belirsizliğinin ALTINDA ({{candidate}} / {{incumbent}}). Bu gold set’te ({{sample_count}} örnek) bu büyüklükte bir fark gürültüden ayrılamaz; terfi edilmedi.',
    worse:
      'Gold set “{{metric}}” metriğinde mevcut terfi edilmiş versiyondan KÖTÜ ({{candidate}} / {{incumbent}}). Terfi engellendi.',
    dossier_incomplete: 'Uyum dosyası eksik ({{missing_items}}); eksik kanıtla terfi edilemez.',
    dossier_incomplete_also:
      'Ayrıca uyum dosyası eksik ({{missing_items}}); eksik kanıtla terfi edilemez.',
  },
  trainingBackend: {
    hf: 'Hugging Face (Transformers + PEFT)',
    unsloth: 'Unsloth',
  },
  configValue: {
    instruction_guard: {
      off: 'kapalı',
      measure: 'yalnızca ölç',
      stop: 'ölç ve düşerse durdur',
    },
    quantization: {
      auto: 'otomatik (sığarsa bf16 LoRA, sığmazsa 4-bit QLoRA)',
      none: 'yok (quantize edilmez)',
      '8bit': '8-bit',
      '4bit-nf4': '4-bit NF4',
    },
    training_backend: {
      auto: 'otomatik (mümkünse NVIDIA’da Unsloth)',
      hf: 'Hugging Face (Transformers + PEFT)',
      unsloth: 'Unsloth (yalnızca NVIDIA)',
    },
    class_weighting: {
      none: 'yok',
      balanced: 'dengeli',
    },
    augmentation: {
      none: 'yok',
      light: 'hafif',
      medium: 'orta',
      strong: 'güçlü',
    },
  },
  hubBlocker: {
    hf_publish_token_missing:
      'Hugging Face yayın token’ı tanımlı değil. Ayarlar > Kimlik bilgileri > Yayın token’ı alanına yazma (write) yetkili bir token girin; indirme token’ı yayın için kullanılmaz.',
    mock_version_not_allowed:
      'DEMO (mock) versiyonlar yayınlanamaz. Ağırlıklar gerçek bir eğitimden gelmiyor.',
    no_source_checkpoint: 'Bu versiyonun kaynak checkpoint’i yok; yüklenecek ağırlık yok.',
    base_license_unknown:
      'Taban modelin lisansı bilinmiyor. Türetilmiş ağırlıkları dağıtmadan önce lisansı doğrulayın.',
    dossier_incomplete:
      'Uyum dosyası eksik: {{missing_items}}. Yayınlamadan önce eksik maddeleri tamamlayın.',
    version_not_validated:
      'Versiyon durumu “{{status}}”. Doğrulanmamış bir modeli herkese açık yayınlamak beklenmedik sonuçlar doğurabilir.',
    no_publishable_source:
      'Bu versiyon tam model üreten bir şablondan geliyor; Hub’a yayın şu an LoRA adapter’ı ya da tamamlanmış bir birleştirme/GGUF export’u için desteklenir. Model dosyalarını Dosyalar sekmesinden ya da “Paketli arşiv (zip)” export’uyla indirebilirsiniz.',
  },
  credentialCheck: {
    hf_authenticated: 'Hugging Face hesabı: {{account}} · token adı: {{token_name}}',
    hf_invalid: 'Token geçersiz ya da iptal edilmiş: Hugging Face kimliği doğrulamadı.',
    hf_unreachable: 'Hugging Face’e ulaşılamadı; token şu an sınanamadı.',
    hf_download_read_only: 'Yalnızca okuma yetkili: indirme için doğru seçim.',
    hf_download_can_write:
      'Yazma yetkili: indirme token’ı için gereğinden geniş. Okuma yetkili bir token önerilir.',
    hf_gated_granted: '{{repo}}: erişim var',
    hf_gated_denied:
      '{{repo}}: erişim yok. Depo sayfasından erişim isteyin; onaylanınca bu token yeterli.',
    hf_gated_unknown: '{{repo}}: erişim sınanamadı',
    hf_no_gated_models: 'Katalogda kapalı (gated) model yok; sınanacak depo yok.',
    hf_publish_can_write: 'Yazma yetkili: Hub’a yayın yapabilir.',
    hf_publish_read_only:
      'Yalnızca okuma yetkili: Hub’a yayın yapamaz. Yazma yetkili bir token girin.',
    hf_publish_namespaces: 'Yayın yapılabilecek alanlar: {{namespaces}}',
    hf_publish_no_namespace: 'Bu token hiçbir alanda depoya yazamıyor; yayın yapılamaz.',
    hf_extra_permissions:
      'Gereğinden geniş izinler: {{permissions}}. Yalnızca gereken izinlerle yeni bir fine-grained token önerilir.',
    hf_classic_write:
      'Klasik “Write” token hesabın tamamına yazabilir. Yalnızca gereken izinleri olan bir fine-grained token önerilir.',
    kaggle_authenticated: 'Kaggle kimliği doğrulandı.',
    kaggle_invalid: 'Kaggle token’ı geçersiz ya da iptal edilmiş.',
    kaggle_unreachable: 'Kaggle’a ulaşılamadı; token şu an sınanamadı.',
  },
  tokenScope: {
    read: 'Okuma: projeler, veri setleri, koşular, değerlendirmeler, modeller.',
    datasets_write: 'Veri seti yükleme, doğrulama, datasheet ve etiketleme.',
    training_write:
      'Eğitim, tarama, değerlendirme ve RAG işlerini başlatma ve iptal etme; çıkarım oturumu açma ve oturumla sohbet.',
    models_write: 'Model versiyonu durumu, beyanlar ve dışa aktarım.',
  },
  runPreviewText: {
    egress_open:
      'Ağ erişimi açık (ALLOW_TRAINING_EGRESS=true): model Hugging Face’ten indirilebilir.',
    egress_isolated:
      'Ağ çıkışı kapalı: iş internete çıkışı olmayan `{{network}}` ağında koşar; yalnızca MinIO, MLflow ve API’ye ulaşır. Model paylaşılan HF önbelleğinden okunur.',
    egress_not_enforced:
      'Bu sağlayıcıda ağ kısıtlaması ağ düzeyinde uygulanamaz; yalnızca Hugging Face çevrimdışı kipine alındı.',
    job_token: 'Yalnızca bu koşu için üretilen kısa ömürlü token.',
    s3_scoped: 'İş başına geçici ve yalnızca bu işin önekine yetkili kimlik (MinIO STS).',
    s3_root: 'MinIO root kimliği (S3_CREDENTIAL_MODE=root).',
    hf_offline: 'Ağ çıkışı kapalı; model yalnızca önbellekten okunur.',
    hf_token_configured:
      'Kapalı/özel model: indirme token’ı (Ayarlar > Kimlik bilgileri) bu işe verilir.',
    hf_token_not_needed: 'VERİLMEZ: model herkese açık; iş token’sız indirir.',
    hf_token_missing: 'TANIMLI DEĞİL — kapalı (gated) modeller indirilemez.',
    config_json_path: 'Bu JSON, konteynerin içinde `/workspace/config.json` olarak yer alır.',
    placeholder_ids:
      '`run_id` ve `mlflow_run_id` kuyruğa alınırken üretilir; burada yer tutucudur.',
    dataset_copy:
      'Veri seti dosyaları `/workspace/data` altına kopyalanır; split manifest’i platformda BİR KEZ hesaplanır, konteyner yalnızca uygular.',
    secrets_hidden: 'Sır değerleri gösterilmez; yalnızca hangi değişkenin geçirildiği belirtilir.',
    exit_0: 'başarı',
    exit_1: 'genel hata',
    exit_2: 'bellek yetersiz (OOM)',
    exit_3: 'iptal (SIGTERM sonrası temiz çıkış)',
  },
  localModels: {
    title: 'Yerel modeller',
    subtitle:
      'Sunucudaki model dizininden, Ollama deposundan ya da bilgisayarınızdan bir modeli kataloğa ekleyin. Hugging Face klasörü eğitimde, oturumda ve değerlendirmede; GGUF çıkarım oturumunda (llama.cpp) kullanılır.',
    button: 'Yerel model',
    tabs: {
      server: 'Sunucudaki modeller',
      upload: 'Bilgisayardan yükle',
      added: 'Eklenenler',
    },
    disabledTitle: 'Yerel model dizini tanımlı değil',
    disabled:
      'Sunucunun .env dosyasında LOCAL_MODELS_DIR’i (ve isterseniz OLLAMA_MODELS_DIR’i) mutlak bir yola ayarlayın, sonra servisleri yeniden başlatın. Dizin API’ye, worker’lara ve iş konteynerlerine aynı yolla bağlanır.',
    roots: 'Taranan dizinler:',
    empty:
      'Dizinlerde model bulunamadı. Bir Hugging Face klasörü (config.json + .safetensors) ya da .gguf dosyası koyun ya da bilgisayardan yükleyin.',
    truncated: 'Liste ilk 500 modelle sınırlı.',
    files: '{{count}} dosya',
    imported: 'katalogda',
    inspect: 'İncele',
    size: 'Boyut',
    displayName: 'Katalogdaki adı',
    addToCatalog: 'Kataloğa ekle',
    done: '{{name}} kataloğa eklendi.',
    ggufOnlyInference:
      'GGUF nicemlenmiş bir çıkarım biçimidir: oturumda llama.cpp ile sunulur, değerlendirme ve RAG yanıtları o oturum üzerinden alınır. Eğitim için aynı modelin Hugging Face klasörü gerekir.',
    warnings: {
      param_count_estimated:
        'Parametre sayısı safetensors başlığından okunamadı; dosya boyutundan tahmin edildi. Bellek tahmini buna göre yaklaşık olur.',
      no_chat_template:
        'Bu GGUF sohbet şablonu taşımıyor: llama.cpp varsayılan şablonu kullanır. Modeli kendi şablonuyla dışa aktarın ya da tamamlama ucunu kullanın.',
    },
    sources: {
      hf: 'Hugging Face',
      local: 'Sunucu dizini',
      ollama: 'Ollama',
      upload: 'Yükleme',
    },
    upload: {
      hint: 'Tek bir .gguf dosyası ya da bir Hugging Face klasörü (config.json, .safetensors ve tokenizer dosyaları) seçin. Dosyalar parça parça yüklenir; bağlantı koparsa kaldığı yerden sürer.',
      pickGguf: 'GGUF dosyası seç',
      pickFolder: 'Klasör seç',
      selected: '{{format}} · {{count}} dosya · {{size}}',
      skipped: 'Yüklenmeyecek {{count}} dosya: {{files}}',
      badSelection:
        'Seçimde yüklenecek bir model yok: tek bir .gguf dosyası ya da config.json içeren bir klasör seçin.',
      name: 'Model adı',
      start: 'Yükle',
      progress: '{{sent}} / {{total}}',
      uploaded: 'Yükleme tamamlandı; model inceleniyor.',
      cancelled: 'Yükleme iptal edildi; yarım dosyalar silindi.',
      disabled:
        'Yükleme için yazılabilir bir yerel model dizini gerekir: .env’de LOCAL_MODELS_DIR’i ayarlayın.',
    },
    added: {
      empty: 'Henüz yerel model eklenmedi.',
      remove: 'Kaldır',
      removeNamed: '{{name}} modelini kaldır',
      removeHint:
        'Kullanılmıyorsa kayıt silinir; bir eğitimde, versiyonda ya da oturum kaydında kullanıldıysa devre dışı kalır.',
      deleteFiles: 'Yüklenen dosyaları da sil',
      confirm: 'Kaldır',
      removed: '{{name}} katalogdan kaldırıldı.',
      disabled: '{{name}} kullanıldığı için silinmedi, devre dışı bırakıldı.',
    },
  },
  runWarnings: {
    openResumeJob: 'Devam işini aç',
    titles: {
      eta_exceeds_time_limit: 'Eğitim süre sınırını aşacak',
      auto_resumed: 'Otomatik devam',
      auto_resume_skipped: 'Otomatik devam edilmedi',
    },
    eta_exceeds_time_limit:
      'Bu hızla eğitim yaklaşık {{projected_seconds}} sürecek; iş süresi sınırı {{limit_seconds}}. Eğitim yaklaşık {{stop_step}}. adımda durur.',
    eta_exceeds_time_limit_auto:
      'Bu hızla eğitim yaklaşık {{projected_seconds}} sürecek; iş süresi sınırı {{limit_seconds}}. Yaklaşık {{stop_step}}. adımda durur ve son checkpoint’inden kendiliğinden devam eder (en fazla {{auto_resume_max}} kez).',
    eta_exceeds_time_limit_manual:
      'Bu hızla eğitim yaklaşık {{projected_seconds}} sürecek; iş süresi sınırı {{limit_seconds}}. Yaklaşık {{stop_step}}. adımda durur; otomatik devam kapalı, son checkpoint’ten elle devam ettirmeniz gerekir.',
    auto_resumed:
      'İş süresi sınırı doldu. Eğitim {{resume_step}}. adımdaki checkpoint’ten kendiliğinden devam ediyor (otomatik devam {{attempt}}/{{max_attempts}}).',
    auto_resume_skipped: 'İş süresi sınırı doldu; eğitim kendiliğinden devam ettirilmedi.',
    auto_resume_skipped_disabled:
      'İş süresi sınırı doldu; otomatik devam kapalı (TRAINING_AUTO_RESUME_MAX=0). Son checkpoint’ten elle devam ettirebilirsiniz.',
    auto_resume_skipped_unsupported:
      'İş süresi sınırı doldu; bu şablon checkpoint’ten devamı desteklemiyor.',
    auto_resume_skipped_limit_reached:
      'İş süresi sınırı doldu; arka arkaya {{max_attempts}} otomatik devam yapıldı ve sınıra ulaşıldı. Sürdürmek için elle devam ettirin.',
    auto_resume_skipped_no_progress:
      'İş süresi sınırı doldu ama eğitim son devamdan ({{resumed_from_step}}. adım) bu yana yeni checkpoint yazmadı; takılmış olabilir, kendiliğinden devam ettirilmedi.',
    auto_resume_skipped_not_resumable:
      'İş süresi sınırı doldu; {{checkpoint_step}}. adımdaki checkpoint eğitim durumunu (trainer_state.json) taşımıyor, kaldığı yerden devam edemez.',
    auto_resume_skipped_resume_already_active:
      'İş süresi sınırı doldu; bu checkpoint’ten devam eden bir iş zaten var.',
  },
  displayPolicy: {
    cybersecurity:
      'Sınıf dengesizliği nedeniyle accuracy vurgulanmaz; PR-AUC ve sabit TPR’de FPR birincil göstergelerdir.',
    health: 'Kalibrasyon ve duyarlılık öncelikli eşik seçimi gösterilir.',
  },
}
