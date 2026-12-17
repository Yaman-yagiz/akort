"""Uygulama konfigurasyonu.

Tum ayarlar ortam degiskenlerinden okunur. Sir niteligindeki alanlar
(`SecretStr`) hicbir response'ta veya log satirinda yer almaz; `core.logging`
icindeki redaksiyon filtresi bunlari ayrica maskeler.
"""

from __future__ import annotations

import re
from datetime import timedelta
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ComputeProviderKind = Literal["local-docker", "local-process", "mock"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Genel -------------------------------------------------------------
    app_name: str = "Akort"
    api_v1_prefix: str = "/api/v1"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    cors_origins: str = "http://localhost:5173,http://localhost:8080"

    # --- PostgreSQL --------------------------------------------------------
    postgres_user: str = "mtp"
    postgres_password: SecretStr = SecretStr("mtp")
    postgres_db: str = "mtp"
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    # Testlerde dogrudan bir DSN vermek icin kullanilir.
    database_url_override: str | None = None
    db_pool_size: int = 10
    db_max_overflow: int = 20

    # --- Redis -------------------------------------------------------------
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0
    # Redis parolasi (`requirepass`). Kuyruk, oturum hiz siniri ve canli olay
    # akisi buradadir; parolasiz Redis'e ayni agdaki her konteyner yazabilirdi.
    # init_env.sh uretir; prod'da bos birakilamaz.
    redis_password: SecretStr = SecretStr("")

    # --- MinIO / S3 --------------------------------------------------------
    s3_endpoint: str = "http://minio:9000"
    s3_public_endpoint: str = "http://localhost:9000"
    s3_region: str = "us-east-1"
    minio_root_user: str = "mtp-minio"
    minio_root_password: SecretStr = SecretStr("mtp-minio")
    s3_bucket_datasets: str = "datasets"
    s3_bucket_artifacts: str = "artifacts"
    s3_bucket_exports: str = "exports"
    s3_bucket_cache: str = "cache"
    # Duragan veri sifrelemesi (services/object_encryption.py). compose,
    # MINIO_KMS_SECRET_KEY verilince "sse-s3" yazar; API acilista kovalara
    # varsayilan sifrelemeyi kurar. Bos: sifreleme yok.
    s3_encryption: Literal["", "sse-s3"] = ""
    presigned_url_ttl_seconds: int = 3600
    # `restricted` siniflandirmali dataset'ler icin kisaltilmis sure (13.1).
    presigned_url_ttl_restricted_seconds: int = 300
    # Is konteynerlerinin S3 kimligi (services/scoped_credentials.py).
    # `scoped` (varsayilan): her egitim/degerlendirme/export/RAG isi yalnizca
    # KENDI oneklerine yetkili gecici bir kimlik alir (MinIO STS AssumeRole +
    # oturum politikasi). STS basarisizsa is BASLATILMAZ; root'a dusulmez.
    # `root`: eski davranis, konteyner MinIO root kimligini alir. Bilincli bir
    # geri donus secenegidir ve worker bir kez uyari loglar.
    s3_credential_mode: Literal["scoped", "root"] = "scoped"
    # Gecici kimligin omru (saat). Kimlik dolunca konteyner S3'e yazamaz; en
    # uzun egitimin suresinden kisa olmamali. MinIO en fazla 365 gun kabul eder.
    scoped_credentials_ttl_hours: int = Field(default=72, ge=1, le=8760)
    # Egitim uzun surebilir (Spark'ta 70B QLoRA gunler surer) ve calisan bir
    # kimlik yenilenmez: egitim isleri icin ayri, daha uzun omur.
    scoped_credentials_training_ttl_hours: int = Field(default=168, ge=1, le=8760)

    # --- MLflow ------------------------------------------------------------
    # Istege bagli ayna (ADR-0019). Bos = kapali: platform MLflow'a yazmaz,
    # hazirlik denetimi ona bakmaz. Platformun kendi servisi icin
    # `http://mlflow:5000` (compose.sh `mlflow` profilini kendisi acar).
    mlflow_tracking_uri: str = ""

    @property
    def mlflow_enabled(self) -> bool:
        return bool(self.mlflow_tracking_uri.strip())

    @property
    def api_docs_active(self) -> bool:
        """API belge sayfalari ve OpenAPI semasi sunuluyor mu (`API_DOCS_ENABLED`)."""
        if self.api_docs_enabled is not None:
            return self.api_docs_enabled
        return self.environment != "prod"

    # --- Guvenlik ----------------------------------------------------------
    secret_key: SecretStr = SecretStr("dev-only-insecure-secret-key-change-me")
    # Saklanan sirlarin (HF token'lari, webhook sirlari, MFA) ANA anahtari.
    # Bos = SECRET_KEY (eski kurulumlar). Ayri tutulunca SECRET_KEY'i
    # (oturum imzasi) dondurmek saklanan sirlari okunamaz yapmaz.
    encryption_key: SecretStr = SecretStr("")
    # Dondurme: onceki anahtarlar DOGRULAMADA ve COZMEDE bir sure kabul edilir
    # (yeni imza ve sifreleme yalnizca guncel anahtarla). Sirlar
    # `python -m app.cli rotate-secrets` ile guncel anahtara tasinir.
    secret_key_previous: SecretStr = SecretStr("")
    encryption_key_previous: SecretStr = SecretStr("")
    # Imza alt anahtarlarindan (HKDF) once ham SECRET_KEY ile imzalanmis
    # belirtecler kabul edilir mi. Gecis icin acik: en uzun belirtec omru
    # (yenileme belirteci, is belirteci) gecince kapatilabilir.
    accept_legacy_token_signatures: bool = True
    # --- Kurumsal SSO (OIDC) --------------------------------------------
    # Bos issuer = SSO KAPALI. Yerel parola girisi her durumda calisir
    # (acil durum erisimi). Ayrinti: docs/ADR/0013-oidc-sso.md
    oidc_issuer: str = ""
    oidc_client_id: str = ""
    oidc_client_secret: SecretStr = SecretStr("")
    # IdP'nin kullaniciyi geri gonderdigi BACKEND adresi.
    oidc_redirect_uri: str = "http://localhost:8000/api/v1/auth/oidc/callback"
    # Giris bitince tarayicinin donecegi arayuz adresi.
    oidc_frontend_url: str = "http://localhost:8080/login"
    oidc_scopes: str = "openid email profile"
    oidc_provider_name: str = "Kurumsal SSO"
    # Yeni SSO kullanicisinin rolu; IdP'den rol gelmezse bu kalir.
    oidc_default_role: str = "viewer"
    # IdP grup/rol claim'i ve platform rollerine eslemesi (JSON).
    oidc_role_claim: str = ""
    oidc_role_map: str = "{}"
    # Bos = tum alan adlari. Virgulle ayrilmis: "sirket.com,sirket.com.tr"
    oidc_allowed_domains: str = ""
    # Ayni e-postali YEREL bir hesap varsa SSO ona baglanir mi. Varsayilan
    # HAYIR: IdP'de e-postasini degistirebilen biri yerel yonetici
    # hesabini ele gecirebilirdi.
    oidc_link_existing_accounts: bool = False
    # IdP ile platform arasinda TLS dogrulanmayan ic ag (yalnizca test).
    oidc_insecure_http: bool = False

    # --- Gozlemlenebilirlik ---------------------------------------------
    # Bos = OpenTelemetry iz gonderimi KAPALI. Ornek: http://jaeger:4318
    otel_exporter_otlp_endpoint: str = ""
    otel_service_name: str = "akort-api"

    # --- Denetim kaydi saklama ------------------------------------------
    # Bu gunden eski denetim kayitlari gunluk temizlikte silinir; silme
    # islemi de denetim kaydina yazilir. 0 = sonsuza kadar sakla.
    # Varsayilan 0: silme geri alinamaz ve bir yukseltme mevcut kurulumun
    # kanitini kendiliginden silmemeli. Acmadan once disa aktarin.
    audit_retention_days: int = 0

    # --- Webhook ---------------------------------------------------------
    # Ozel ag adreslerine gonderime izin. Loopback ve bulut metadata
    # adresleri HER ZAMAN engellidir.
    webhook_allow_private_targets: bool = False
    jwt_algorithm: str = "HS256"
    access_token_ttl_minutes: int = 30
    refresh_token_ttl_days: int = 14
    # Is konteynerinin olay belirtecinin EN KISA omru. Gercek omur en az isin
    # zaman asimi kadardir (`job_token_ttl`): calisan konteyner belirtecini
    # yenileyemez; 12 saatlik belirtecle 20 saatlik bir egitim 12. saatte olay
    # gonderemez olur, kalp atisi kesilir ve is `orphaned` sayilirdi.
    job_token_ttl_minutes: int = 720
    # GPU kuyrugundaki bir isin (egitim, degerlendirme; Spark'ta her konteyner
    # isi) en uzun suresi. Asilinca konteyner durdurulur, is `failed` olur.
    training_job_timeout_hours: int = Field(default=24, ge=1, le=24 * 30)
    # Sure siniri dolan egitim son checkpoint'inden KENDILIGINDEN devam eder
    # (services/auto_resume.py); arka arkaya en fazla bu kadar, elle devam
    # sayaci sifirlar. Yeni checkpoint yazmayan is devam ettirilmez. 0 kapatir.
    training_auto_resume_max: int = Field(default=3, ge=0, le=20)

    # --- Giris hiz siniri (kayan pencere, Redis) --------------------------
    # (istemci adresi, e-posta) basina DENEME sayisi; basarili giris sayaci
    # sifirlar. Asilinca 429 + Retry-After. Istemci adresi nginx'in ezdigi
    # X-Real-IP'den okunur (bkz. `api.deps.rate_limit_ip`).
    login_rate_limit_window_seconds: int = 300
    login_rate_limit_per_ip_email: int = 10
    # Ayni adresten TUM e-postalar icin basarisiz deneme (kimlik bilgisi
    # doldurma). 0 = kapali.
    login_rate_limit_per_ip: int = 100
    # Ayni e-postaya TUM adreslerden basarisiz deneme: adresini degistiren
    # (ya da X-Real-IP yazan) saldirgana karsi. Hesabi kilitleme riski
    # nedeniyle genis tutulur. 0 = kapali.
    login_rate_limit_per_email: int = 50

    # --- Iki adimli dogrulama (TOTP) --------------------------------------
    # MFA'nin ZORUNLU oldugu roller, virgulle: "admin", "admin,researcher";
    # "*" herkes. Bos: istege bagli (kullanici Ayarlar'dan acar). Zorunlu
    # olup kurmamis kullanici parolayla girince oturum ACILMADAN kuruluma
    # yonlendirilir. SSO kullanicilari kapsam disidir: MFA'yi kimlik
    # saglayici (or. Google 2 Adimli Dogrulama) yurutur.
    mfa_required_roles: str = ""
    # Kimlik dogrulayici uygulamada gorunen ad.
    mfa_issuer: str = "Akort"
    # Ardisik hatali ikinci adim denemesi sayisi ve kilit suresi.
    mfa_max_failed_attempts: int = Field(default=5, ge=3, le=20)
    mfa_lockout_minutes: int = Field(default=15, ge=1, le=24 * 60)
    # Parola dogru girildikten sonra kodun girilmesi icin sure.
    mfa_challenge_ttl_minutes: int = Field(default=5, ge=1, le=30)

    # --- Canli akis (SSE) -------------------------------------------------
    # EventSource baslik gonderemez. Uzun omurlu JWT URL'ye (ve nginx erisim
    # kaydina) yazilmasin diye kisa omurlu, TEK KULLANIMLIK bilet kullanilir:
    # POST /api/v1/stream-tickets.
    stream_ticket_ttl_seconds: int = 60
    # Gecis donemi: eski istemcilerin `?token=<JWT>` sorgusu kabul edilir
    # (degeri loglanmaz). Tum istemciler bilete gecince kapatin.
    sse_allow_query_token: bool = True

    # --- Prometheus /metrics ----------------------------------------------
    # Varsayilan (ikisi de bos): /metrics kimliksiz aciktir (onceki davranis).
    # `METRICS_TOKEN` verilirse `Authorization: Bearer <token>` zorunludur
    # (prometheus.yml: `authorization: {credentials: <token>}`).
    # `METRICS_ALLOWED_NETWORKS` (virgulle CIDR, ornek
    # "127.0.0.1/32,172.16.0.0/12") verilirse yalnizca bu aglardan (TCP esi)
    # erisilir. Ikisi birlikte verilirse ikisi de saglanmalidir.
    metrics_token: SecretStr | None = None
    metrics_allowed_networks: str = ""

    # --- API belgeleri (/api/docs, /api/redoc, /api/openapi.json) -------------
    # Bos: prod disinda acik, prod'da (ENVIRONMENT=prod) kapali. Belgeler API'nin
    # tam haritasini kimliksiz verir ve nginx onlari ag icine acar; ofis
    # sunucusunda kapali baslar. `true`/`false` iki yonde de zorlar.
    api_docs_enabled: bool | None = None
    # Alertmanager'in alarm gonderdigi ic uc (`POST /internal/alerts`) icin
    # paylasilan token. Bos = alici kapali (uc 404 doner).
    alert_webhook_token: SecretStr | None = None

    # --- Compute -----------------------------------------------------------
    compute_provider: ComputeProviderKind = "mock"
    # Bos birakilirsa donanim OLCULUR (host ajani / konteyner olcumu).
    # Belirli bir kart varsayilan DEGILDIR: platform tek hizlandirici
    # uzerinde calisir ama hangi kart oldugunu makine soyler.
    gpu_name: str = ""
    gpu_vram_total_mb: int = 8188
    # Ag cikisi acik islerin Docker agi (compose `egress`): yalnizca MinIO,
    # MLflow ve API bagli; Postgres ve Redis bagli degilse is baslar.
    training_network: str = "akort_egress"
    # Ag cikisi kapali islerin (`ALLOW_TRAINING_EGRESS=false`) Docker agi.
    # `internal: true` olmali (compose `isolated`); yalnizca MinIO, MLflow ve
    # API baglidir. Ag internal degilse ya da yoksa is BASLATILMAZ.
    training_isolated_network: str = "akort_isolated"
    host_workspace_root: str = "./volumes/workspaces"
    # --- local-docker: Docker-out-of-Docker yol eslemesi -------------------
    # Worker konteynerde calisirken is dizinini kendi `host_workspace_root`
    # yoluna (bir named volume) yazar; egitim konteynerini baslatan Docker
    # daemon'i ise HOST dosya sistemini gorur. Bind yolu host'ta yoktur ve
    # daemon sessizce BOS, root sahipli bir dizin baglar (BUG-DEPLOY-2).
    # Doluysa: egitim konteynerine bu named volume'un KOSU ALT DIZINI baglanir
    # (Docker Engine >= 26). Bos: `host_workspace_root` host'ta AYNI yoldadir
    # (host worker ya da infra/docker-compose.datadir.yml) ve dogrudan baglanir.
    training_workspace_volume: str = ""
    # Kosular arasinda paylasilan Hugging Face onbellegi (BUG-DEPLOY-3). Bir
    # named volume adi YA DA mutlak bir host yolu. Bos: her kosu modeli kendi
    # is dizinine (`/workspace/cache/hf`) yeniden indirir.
    training_hf_cache_volume: str = ""
    # --- Bellek guvenligi (ozellikle birlesik bellek: NVIDIA DGX Spark) ------
    # GPU isinin surec basina CUDA bellek payi
    # (torch.cuda.set_per_process_memory_fraction). 0 = kapali. Birlesik
    # bellekte cgroup (`docker --memory`) CUDA tahsisini SINIRLAMAZ; asim bu
    # tavan olmadan Python OOM'u degil host kilitlenmesi olarak gelebilir.
    training_cuda_memory_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    # vllm-ready dogrulamasinin `gpu_memory_utilization` UST siniri. Birlesik
    # bellekte konteyner degeri o anki bos bellege gore ayrica dusurur
    # (training/export/vllm_export.py).
    vllm_gpu_memory_utilization: float = Field(default=0.85, gt=0.0, le=0.95)
    # Birlesik bellekte isletim sistemi ve kontrol duzlemi icin ayrilan pay
    # (MB). vLLM orani `(MemAvailable - bu pay) / MemTotal`'i asamaz.
    training_host_memory_reserve_mb: int = Field(default=8192, ge=0)
    # Launch ONCESI kapi: host'un bos bellegi (MemAvailable) bu degerin
    # altindaysa konteyner baslatilmaz. 0 = kapali. Birlesik bellekte egitim,
    # GGUF donusumu ve RAG gommeleri AYNI havuzu kullanir.
    training_min_mem_available_mb: int = Field(default=0, ge=0)
    # Kapi kapaliyken ne kadar beklenir (sn). 0 = beklemeden reddet.
    training_memory_wait_seconds: int = Field(default=0, ge=0)
    # GPU istemeyen is konteynerlerinin (GGUF donusumu, RAG gommeleri) host
    # RAM siniri (MB, cgroup). CPU bellegini gercekten sinirlar: asimda
    # konteyner OOMKilled olur ve is `oom` ile kapanir. 0 = sinir yok.
    training_cpu_job_memory_limit_mb: int = Field(default=0, ge=0)
    # Is konteynerinin host RAM siniri (MB, cgroup): egitim, degerlendirme,
    # disa aktarim, RAG ve cikarim oturumu. -1 = otomatik: konteyner baslarken
    # host'un bos bellegi (MemAvailable) eksi `training_job_memory_headroom_mb`
    # (en az 2 GB). 0 = sinir yok. Asimda cekirdek host'u degil konteyneri
    # durdurur (OOMKilled) ve is "host RAM'i yetmedi" ile kapanir; sinirsiz
    # kalan bir is kucuk RAM'li makinede butun host'u bellek baskisina sokar
    # (Arch, 15 GB, 2026-10-07: 8 GB'a cikan bir RAG isi MinIO'yu 35 sn
    # durdurdu). Birlesik bellekte GPU islerine uygulanmaz: CUDA tahsisi
    # cgroup'a sayilmaz, orada CUDA tavani gecerlidir. GPU istemeyen isin
    # kendi siniri (`training_cpu_job_memory_limit_mb`) verilmisse o once gelir.
    training_job_memory_limit_mb: int = Field(default=-1, ge=-1)
    # Otomatik sinirin bos bellekten dustugu pay (MB): kontrol duzlemi,
    # masaustu ve sonradan baslayan islerin buyumesi icin.
    training_job_memory_headroom_mb: int = Field(default=1536, ge=0)
    # Is konteynerinde glibc'nin `MALLOC_MMAP_THRESHOLD_`'u (bayt). Bundan buyuk
    # tahsisler mmap ile yapilir ve serbest birakilinca hemen geri verilir.
    # glibc'nin dinamik esigi buyuk tamponlari yiginda tutar: 4-bit modeli bf16
    # checkpoint'ten yuklerken acilan tamponlar serbest kalsa da konteynerin
    # belleginde kaliyordu (Arch, Qwen3-1.7B, Unsloth: anonim bellek 3,6 GB;
    # esikle 1,2 GB, egitim adiminda 1,7 GB). Otomatik sinirli kucuk RAM'li
    # makinede bu fark isin `host_oom` ile durmasidir. 0 = degiskeni gecirme.
    training_job_malloc_mmap_threshold: int = Field(default=131072, ge=0)

    # --- Is konteynerinin sikilastirilmasi (P7) ----------------------------
    # Is konteyneri kullanicinin sectigi modeli ve veriyi isler; Hub'dan gelen
    # bir model (`trust_remote_code`, pickle agirlik) konteynerde kod
    # calistirabilir. Eskiden `ipc_mode=host`, tam Linux yetkileri, yazilabilir
    # kok ve sinirsiz surec sayisiyla kosuyordu.
    # Paylasilan bellek: IPC host'unki degil, ozel; /dev/shm bu kadar
    # (PyTorch DataLoader iscileri, vLLM).
    job_shm_size: str = "8g"
    # Kok dosya sistemi salt okunur. Yazilabilir yerler: is dizini, HF
    # onbellegi, /tmp ve $HOME (tmpfs, `job_tmpfs_size` siniri). Bir sablon
    # kokte bir yere yazmaya calisip "Read-only file system" ile duserse false
    # yapin ve bildirin.
    job_read_only_rootfs: bool = True
    job_tmpfs_size: str = "4g"
    # Is konteynerinin Docker log siniri (json-file dondurme). Egitim ciktisi
    # kosucu tarafindan akista okunup arsivlenir; Docker'in kendi kopyasi
    # yalnizca yeniden baglanma icindir ve sinirsiz buyumemelidir.
    job_log_max_size: str = "50m"
    job_log_max_file: int = Field(default=4, ge=1, le=100)
    # Konteynerdeki surec + is parcacigi tavani (surec bombasi host'u, Spark'ta
    # kontrol duzlemiyle birlikte, dusuremesin). PyTorch/vLLM birkac yuz kullanir.
    job_pids_limit: int = Field(default=8192, ge=256)
    # Egitim konfigurasyonundaki `max_vram_mb` alaninin UST siniri. Eskiden
    # sabit 80 000'di; 128 GB birlesik bellekli makinede GPU_VRAM_TOTAL_MB
    # bunu asinca sema varsayilani kendi sinirini asiyor ve her egitim
    # gonderimi 422 aliyordu (BUG-DEPLOY-7).
    training_max_vram_mb_limit: int = Field(default=1_048_576, ge=1024)
    # CPU kuyrugunun eszamanli is sayisi. Birlesik bellekte (Spark) GGUF
    # donusumu ve RAG gommeleri egitimle ayni havuzu paylasir; 1 onerilir.
    cpu_worker_max_jobs: int = Field(default=4, ge=1, le=32)
    # CPU kuyrugundaki bir isin en uzun suresi (saat): disa aktarim, RAG
    # indeksleme/degerlendirmesi, veri dogrulama. Eskiden sabit 6 saatti;
    # bge-reranker-v2-m3 ile 19.470 ciftin CPU'da yeniden siralanmasi bu
    # siniri asti (2026-10-09).
    cpu_job_timeout_hours: int = Field(default=6, ge=1, le=168)
    # RAG gommesi ve yeniden siralama nerede kosar: `auto` GPU seridi bostaysa
    # (egitim, degerlendirme, GPU disa aktarimi ya da acik cikarim oturumu yok)
    # GPU kuyruguna, doluysa CPU kuyruguna; `cpu` her zaman CPU; `gpu` CUDA
    # dugumu varsa her zaman GPU kuyrugu (egitimin arkasinda bekler). Birlesik
    # bellekte (Spark) tek serit zaten GPU kuyrugudur ve konteyner GPU alir.
    rag_device: Literal["auto", "cpu", "gpu"] = "auto"
    # Birlesik bellekte (DGX Spark) KONTEYNER baslatan her is tek seritte
    # sirayla kosar: egitim, degerlendirme ve vLLM zaten GPU kuyrugundaydi;
    # GGUF/birlestirme/Hub disa aktarimi ve RAG gommeleri de oraya gider.
    # Eskiden CPU kuyrugundaki bir GGUF donusumu (48 GB) egitimle (0.75 x
    # bellek) ayni anda baslayabiliyordu; ikisinin toplami makineyi asiyordu.
    # Her isin kendi tavani tek basina sigar; ikisi birden sigmaz. Bedeli:
    # disa aktarim, kosan egitimin bitmesini bekler. Veri dogrulama gibi
    # konteynersiz isler CPU kuyrugunda kalir.
    unified_memory_single_lane: bool = False
    # GPU iscisinin ayni anda kosturdugu is sayisi (egitim, degerlendirme, disa aktarim,
    # RAG, oturum baslatma). 1: eski davranis, isler sirayla. 1'den buyukse isler
    # bellegi defterden ister (services/admission): butceye sigan is baslar, sigmayan
    # bekler; her isin CUDA tavani kendi ayirmasina gore konur.
    gpu_worker_max_jobs: int = Field(default=1, ge=1, le=16)
    # Birlesik bellekte platform hizmetlerinin (PostgreSQL, MinIO, API, isciler) bosta
    # kullandigi bellek; is butcesinden dusulur (Spark'ta olculen ~5-8 GB).
    admission_platform_base_mb: int = Field(default=8192, ge=0)
    # Yargic bir cikarim oturumunda calisirken degerlendirme konteynerinin ayni anda
    # gonderdigi puanlama istegi (oturumun max_num_seqs'iyle birlikte dusunun).
    evaluation_judge_session_concurrency: int = Field(default=8, ge=1, le=64)
    platform_api_url: str = "http://api:8000"
    worker_heartbeat_seconds: int = 15
    # Bu suredir heartbeat gelmeyen node'un job'lari `orphaned` sayilir.
    heartbeat_stale_seconds: int = 90
    job_container_stop_grace_seconds: int = 120

    # --- Gercek donanim olcumu (Bolum 15.2) --------------------------------
    # Host ajani: konteynerin goremedigi gercek CPU/RAM/disk/GPU degerleri.
    host_agent_url: str | None = None
    host_agent_token: SecretStr | None = None
    # Linux'ta read-only baglanan host yollari (macOS/Windows'ta islevsiz).
    host_proc_path: str = ""
    host_root_path: str = ""
    # Kapasite hesabinin varsayilan donanim profili.
    # Bos = otomatik: once olcum, olcum yoksa acikca isaretlenen yedek
    # profil (bkz. services/hardware.resolve_active_profile).
    default_hardware_profile: str = ""

    # --- Disk / retention --------------------------------------------------
    disk_usage_threshold_percent: int = 85
    # Kosu SIRASINDAKI disk siniri: egitim surerken doluluk bu yuzdeyi asarsa
    # egitim checkpoint yazilarak durdurulur (`disk_full`), son checkpoint'ten
    # devam edilir. 0 = kapali. On kontrol esigi (%85) yalnizca baslangicta
    # bakiyordu; uzun bir egitim diski kosu sirasinda doldurabiliyordu.
    disk_runtime_stop_percent: int = Field(default=95, ge=0, le=100)
    disk_runtime_check_seconds: int = Field(default=60, ge=5, le=3600)
    default_keep_best_n: int = 1
    default_keep_last_n: int = 2
    checkpoint_root_path: str = "/data"

    # --- Hugging Face ------------------------------------------------------
    hf_token: SecretStr | None = None

    # `local-process` saglayicisinin egitim betiklerini calistirdigi Python.
    # Bos birakilirsa worker'in kendi yorumlayicisi kullanilir; ancak egitim
    # bagimliliklari (torch, transformers) genelde AYRI bir sanal ortamda
    # durur ve API ortamini sismandirmak istenmez.
    training_python: str = ""
    # GGUF export'u llama.cpp'ye baglidir. Konteyner yolunda bu `/opt/llama.cpp`
    # altinda imajla birlikte gelir; `local-process` yolunda host'ta nerede
    # oldugu makineye gore degisir ve BILDIRILMESI gerekir. Ikisi de bos
    # birakilirsa GGUF hedefi kuyruga alinmadan, nedeniyle reddedilir.
    llama_cpp_dir: str = ""
    llama_quantize: str = ""
    hf_home: str = "/workspace/cache/hf"
    allow_training_egress: bool = True
    # Hugging Face Hub yayininda ayni anda acilan yukleme baglantisi (Xet).
    # 0 = hf_xet kendisi ayarlar. Canli 2026-12-17 (BILGE 9B, ~6 MB/s ofis
    # WiFi'i): kendi ayarinda 56 baglantiya cikti, paketler zaman asimina
    # ugrayip yeniden gonderildi ve etkin hiz 0,2 MB/s'ye dustu; 4 baglantiyla
    # ayni hat ~5 MB/s verdi. Hizli hatta (gigabit, veri merkezi) yukseltilebilir.
    hub_upload_concurrency: int = Field(default=4, ge=0, le=64)

    # --- Gelistirme amacli cikarim (oturum) ---------------------------------
    # Egitilen modeli denemek, olcmek ve kapasitesini olcmek icin gecici bir
    # OpenAI uyumlu sunucu (in-app guide, "Inference"). Kurumlara
    # servis DEGILDIR: arayuz ve API belirteciyle, ekip icinde.
    #
    # NVIDIA'da vLLM motorunun imaji (export-vllm-check ile ayni derleme).
    inference_vllm_image: str = "akort/inference-vllm:1"
    # Istege bagli ikinci motor: TensorRT-LLM (NVIDIA NGC imaji uzerine,
    # `make build-inference-trtllm`). Imaj dugumde yoksa secenek gorunmez.
    inference_trtllm_image: str = "akort/inference-trtllm:1"
    # TensorRT-LLM'in calisirken derledigi cekirdeklerin (FlashInfer, Triton)
    # kalici birimi: ilk oturum derler, sonrakiler hazir bulur. Bos = kapali
    # (her oturum yeniden derler).
    inference_engine_cache_volume: str = "akort_engine-cache"
    # Oturumun varsayilan ve en uzun omru (dakika). Sure dolunca durdurulur.
    inference_default_ttl_minutes: int = Field(default=120, ge=5, le=24 * 60 * 7)
    inference_max_ttl_minutes: int = Field(default=24 * 60, ge=5, le=24 * 60 * 7)
    # Model yuklenip saglik ucu cevap verene kadar beklenen en uzun sure (sn).
    # 35B'lik bir modelin ilk indirmesi ve derlemesi dakikalar surer.
    inference_startup_timeout_seconds: int = Field(default=1800, ge=60, le=4 * 3600)
    # Host'ta kosan motora (Mac, local-process) Docker'daki API'nin ulastigi ad.
    inference_host_alias: str = "host.docker.internal"
    # Bir oturum bellegin bir payini KALICI tutar; sonraki islerin CUDA tavani o
    # pay kadar duser. Kalan pay bu orandan azsa is baslatilmaz.
    inference_min_job_fraction: float = Field(default=0.15, ge=0.05, le=0.9)

    # --- Yerel modeller (GitHub #4) ------------------------------------------
    # Kataloga Hugging Face disindan model: sunucudaki HF klasorleri ve GGUF
    # dosyalari (services/local_models). MUTLAK host yolu; API, worker'lar ve
    # is konteynerleri dizini host'taki AYNI yolla gorur (compose.sh bu ayar
    # doluysa infra/docker-compose.localmodels.yml'i ekler). Tarayicidan
    # yuklenen modeller bunun `uploads/` alt dizinine yazilir. Bos = kapali.
    local_models_dir: str = ""
    # Ollama'nin model deposu (or. ~/.ollama/models): GGUF blob'lari, salt okunur.
    ollama_models_dir: str = ""
    # GGUF oturum motoru (llama.cpp `llama-server`). NVIDIA'da imaj
    # (`make build-inference-llamacpp`); Mac'te (local-process) host'taki ikili:
    # bos ise PATH'te `llama-server` aranir (Homebrew: brew install llama.cpp).
    inference_llamacpp_image: str = "akort/inference-llamacpp:1"
    llama_server_bin: str = ""

    # --- Enerji / karbon ---------------------------------------------------
    # Olculen enerjinin karbon karsiligi icin sebeke bolgesi. Degerler
    # `app/services/resources.py` icindeki yillik ortalama tablodan gelir;
    # tanimsiz bir bolge verilirse karbon raporlanmaz (uydurulmaz).
    carbon_intensity_region: str = "TR"

    # --- Seed --------------------------------------------------------------
    seed_admin_email: str = "admin@example.com"
    # Ofis makinelerinin (Arch, Spark, Mac) ortak yonetici parolasi; kullanici
    # karari (2026-10-25). Temiz kurulumda scripts/init_env.sh yine rastgele uretir.
    seed_admin_password: SecretStr = SecretStr("akort123!.")
    # Bilinen parolali demo hesaplar (researcher@ / viewer@example.com). Eskiden
    # her acilista kosulsuz olusturuluyordu; ag icine acik bir sunucuda
    # herkes arastirmaci yetkisiyle girebiliyordu. Yalnizca yerel gelistirme.
    seed_demo_users: bool = False

    @field_validator("job_shm_size", "job_tmpfs_size")
    @classmethod
    def _docker_size(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not re.fullmatch(r"\d+[kmg]?", cleaned):
            raise ValueError("Boyut '512m', '4g' bicimine uymali.")
        return cleaned

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @field_validator("local_models_dir", "ollama_models_dir")
    @classmethod
    def _absolute_dir(cls, value: str) -> str:
        # Dizin konteynerlere host'taki ayni yolla baglanir: goreli yol iki
        # tarafta farkli yere cozulurdu.
        cleaned = value.strip()
        if not cleaned:
            return ""
        if not cleaned.startswith("/"):
            raise ValueError("Mutlak bir yol olmali (or. /srv/akort/models) ya da bos.")
        cleaned = cleaned.rstrip("/")
        if not cleaned:
            raise ValueError("Kok dizin (/) model dizini olamaz.")
        return cleaned

    @field_validator(
        "training_cuda_memory_fraction",
        "vllm_gpu_memory_utilization",
        "inference_default_ttl_minutes",
        "inference_max_ttl_minutes",
        "inference_startup_timeout_seconds",
        "inference_min_job_fraction",
        "training_host_memory_reserve_mb",
        "training_min_mem_available_mb",
        "training_memory_wait_seconds",
        "training_cpu_job_memory_limit_mb",
        "training_job_memory_limit_mb",
        "training_job_memory_headroom_mb",
        "training_job_malloc_mmap_threshold",
        "training_max_vram_mb_limit",
        "cpu_worker_max_jobs",
        "gpu_worker_max_jobs",
        "admission_platform_base_mb",
        "cpu_job_timeout_hours",
        "rag_device",
        "scoped_credentials_ttl_hours",
        "scoped_credentials_training_ttl_hours",
        "s3_credential_mode",
        "training_job_timeout_hours",
        "training_auto_resume_max",
        "hub_upload_concurrency",
        # Compose `${METRICS_TOKEN:-}` bos gecirir: bos token "token yok"tur.
        "metrics_token",
        "api_docs_enabled",
        "alert_webhook_token",
        mode="before",
    )
    @classmethod
    def _blank_means_default(cls, value: Any, info: ValidationInfo) -> Any:
        # `.env`'de `ANAHTAR=` bos birakilmis olabilir (compose `${X:-}` ya da
        # `make worker-host` dosyayi kaynak alir). Bos deger "ayar yok"
        # demektir; baslangici bir dogrulama hatasiyla durdurmamali.
        if isinstance(value, str) and not value.strip() and info.field_name:
            return cls.model_fields[info.field_name].default
        return value

    @model_validator(mode="after")
    def _refuse_default_secrets_in_prod(self) -> Settings:
        # Ofis sunucusu (ENVIRONMENT=prod) ag icine aciktir. Depodaki ornek
        # degerlerle ya da kisa bir anahtarla ACILMAZ; hangi ayarin neden
        # reddedildigi soylenir. scripts/init_env.sh ilk kurulumda hepsini
        # rastgele uretir.
        if self.environment != "prod":
            return self
        problems: list[str] = []
        secret = self.secret_key.get_secret_value()
        if secret in KNOWN_DEFAULT_SECRETS or len(secret) < 32:
            problems.append("SECRET_KEY (en az 32 karakter, rastgele: openssl rand -hex 32)")
        encryption = self.encryption_key.get_secret_value()
        if encryption and (encryption in KNOWN_DEFAULT_SECRETS or len(encryption) < 32):
            problems.append("ENCRYPTION_KEY (en az 32 karakter, rastgele: openssl rand -hex 32)")
        if encryption and encryption == secret:
            problems.append("ENCRYPTION_KEY (SECRET_KEY'den farkli olmali)")
        if self.seed_admin_password.get_secret_value() in KNOWN_DEFAULT_SECRETS:
            problems.append("SEED_ADMIN_PASSWORD")
        if self.postgres_password.get_secret_value() in KNOWN_DEFAULT_SECRETS:
            problems.append("POSTGRES_PASSWORD")
        if self.minio_root_password.get_secret_value() in KNOWN_DEFAULT_SECRETS:
            problems.append("MINIO_ROOT_PASSWORD")
        if len(self.redis_password.get_secret_value()) < 16:
            problems.append("REDIS_PASSWORD (en az 16 karakter; scripts/init_env.sh uretir)")
        if self.seed_demo_users:
            problems.append("SEED_DEMO_USERS (bilinen parolali demo hesaplar)")
        if "*" in self.cors_origin_list:
            problems.append("CORS_ORIGINS ('*' olamaz)")
        if problems:
            raise ValueError(
                "ENVIRONMENT=prod iken varsayilan ya da guvensiz ayarla acilmaz: "
                + ", ".join(problems)
                + ". Degerleri .env'de degistirin (ilk kurulum: scripts/init_env.sh)."
            )
        return self

    @property
    def job_token_ttl(self) -> timedelta:
        """Is belirtecinin omru: en az isin zaman asimi + 1 saat pay."""
        return timedelta(
            minutes=max(self.job_token_ttl_minutes, self.training_job_timeout_hours * 60 + 60)
        )

    @model_validator(mode="after")
    def _check_job_lifetimes(self) -> Settings:
        # Calisan bir egitimin S3 kimligi yenilenmez: zaman asimindan once
        # dolarsa egitim sonunda checkpoint'ini yukleyemez.
        if self.scoped_credentials_training_ttl_hours < self.training_job_timeout_hours:
            raise ValueError(
                "SCOPED_CREDENTIALS_TRAINING_TTL_HOURS "
                f"({self.scoped_credentials_training_ttl_hours}) "
                f"TRAINING_JOB_TIMEOUT_HOURS ({self.training_job_timeout_hours}) "
                "degerinden kisa olamaz: egitim bitmeden S3 kimligi dolar."
            )
        return self

    @model_validator(mode="after")
    def _check_capacity_limits(self) -> Settings:
        # Egitim semasinda `max_vram_mb` varsayilani GPU_VRAM_TOTAL_MB'dir.
        # Varsayilan kendi ust sinirini asarsa her gonderim 422 alir; bunu is
        # basinda degil baslangicta, nedeniyle soylemek gerekir.
        if self.gpu_vram_total_mb > self.training_max_vram_mb_limit:
            raise ValueError(
                f"GPU_VRAM_TOTAL_MB ({self.gpu_vram_total_mb}) "
                f"TRAINING_MAX_VRAM_MB_LIMIT ({self.training_max_vram_mb_limit}) "
                "degerini asamaz."
            )
        return self

    @property
    def database_url(self) -> str:
        if self.database_url_override:
            return self.database_url_override
        pwd = self.postgres_password.get_secret_value()
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def mfa_required_role_set(self) -> frozenset[str]:
        return frozenset(r.strip() for r in self.mfa_required_roles.split(",") if r.strip())


# Depodaki ornek dosyalarda ve kod varsayilanlarinda gecen sir degerleri.
# Uretim kipinde bunlardan biriyle acilis reddedilir. Yonetici parolasinin eski
# varsayilani (admin12345) burada kalir; ofis makinelerinin ortak parolasi
# (seed_admin_password varsayilani) bilerek listede degildir: Spark onunla acilir.
KNOWN_DEFAULT_SECRETS = frozenset(
    {
        "",
        "dev-only-insecure-secret-key-change-me",
        "change-me-please-generate-a-32-byte-hex-secret",
        "admin12345",
        "researcher12345",
        "viewer12345",
        "mtp",
        "mtp-minio",
        "change-me-postgres",
        "change-me-minio",
    }
)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
