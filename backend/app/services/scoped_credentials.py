"""Is basina kisitli S3 kimligi (MinIO STS AssumeRole + oturum politikasi).

Eskiden egitim, degerlendirme, export ve RAG konteynerleri (ve host'taki
local-process surecleri) MinIO'ya ROOT kimligiyle erisiyordu: tek bir is tum
projelerin veri setlerini, agirliklarini ve export'larini okuyup silebilirdi.

Simdi worker her is icin root kimligiyle MinIO STS `AssumeRole` cagirir ve
istege bir OTURUM POLITIKASI ekler. MinIO gecici kimligin yetkisini root'un
yetkisi ile oturum politikasinin KESISIMI yapar: is yalnizca politikadaki
oneklere erisir. Canli MinIO'da (RELEASE.2024-12-18 ve compose'un pgsty
2026-08-04 imaji) denendi: izinli oneke yazma/okuma/listeleme calisir; baska
kosuya yazma, kovanin tamamini listeleme, baska kova, nesne ve kova silme
AccessDenied. MinIO sinirlari: politika en fazla 2048 karakter, sure en fazla
365 gun.

Her is turunun GERCEKTE eristigi yerler (koddan cikarildi; politika testleri
bu listeyi kilitler, bkz. tests/test_scoped_credentials.py):

egitim (workers/runner.py, training/<sablon>/train.py, training/common/*):
  yazar      artifacts/runs/<run>/            checkpoint, ornek uretim, log, final
  okur       artifacts/<devam checkpoint'i>/  resume_from_checkpoint
  okur       artifacts/<baslangic checkpoint'i>/  init_from_model_version
  okur+yazar cache/audio-features/<icerik hash>/  ses ozellik onbellegi
             (yalnizca FeatureCache kullanan sablonlar)
  Veri seti dosyalari worker tarafindan is dizinine KOPYALANIR; konteyner
  `datasets` kovasina hic erismez.

degerlendirme (workers/evaluation_runner.py, training/evaluation/evaluate.py):
  yazar      artifacts/evaluations/<degerlendirme>/  predictions, judge, log
  okur       artifacts/<checkpoint>/                 olculen agirliklar

export (workers/export_runner.py, training/export/*):
  yazar      exports/exports/<versiyon>/<hedef>/<is>/  ciktilar
  okur       artifacts/<checkpoint>/                   kaynak agirliklar
  okur       exports/<kaynak export>/                  HF Hub (merged/gguf kaynagi)

RAG (workers/rag_runner.py, training/rag_index/embed.py):
  yazar      artifacts/rag/<is>/  log rotasyonu
  Model versiyonu agirliklarini worker indirir; konteyner okumaz.

MLflow: konteyner yalnizca metrik ve parametre yazar (REST; MLflow sunucusu
kendi kimligini kullanir). Deneylerin artifact konumu `s3://artifacts/mlflow/`
oldugu icin istemci bir artifact yuklese S3'e DOGRUDAN yazardi -
`--serve-artifacts` yalnizca `mlflow-artifacts:/` kokunu proxy'ler. Egitim
betikleri artifact yuklemez ve `report_to=[]` kullanir; politika MLflow
onegini bu yuzden ICERMEZ.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from app.compute.base import S3Credentials
from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

# MinIO AssumeRole (yerel kullanici) rol ARN'ini yetki icin kullanmaz; deger
# kayitlarda isin nereden geldigini gosterir.
ROLE_ARN = "arn:minio:iam:::role/akort-run"
# MinIO'nun (ve AWS'nin) oturum politikasi siniri.
MAX_POLICY_CHARS = 2048
MIN_DURATION_SECONDS = 900
MAX_DURATION_SECONDS = 365 * 24 * 3600

# Gecici kimlik yalnizca GERCEK bir surec baslatan saglayicilar icindir.
# `mock` kayitli olaylari worker'in kendi kimligiyle oynatir.
CREDENTIALED_PROVIDERS = frozenset({"local-docker", "local-process"})

# `FeatureCache` (training/common/audio.py) kullanan sablonlar ve onbellek koku.
AUDIO_CACHE_TEMPLATES = frozenset({"asr-whisper-lora", "audio-classification"})
AUDIO_CACHE_ROOT = "audio-features"

READ_ACTIONS = ["s3:GetObject"]
# Cok parcali yukleme (s3transfer) PutObject'e sayilir; yarida kalan yuklemeyi
# iptal etmek ve parcalari listelemek ayri eylemlerdir. Silme YOKTUR.
WRITE_ACTIONS = ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"]

JobKind = Literal["training", "evaluation", "export", "rag-index", "inference"]
Access = Literal["read", "write", "readwrite"]

_BUCKET_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
# Politika dilinde `*` ve `?` joker, `${...}` degiskendir: onekte bulunmalari
# yetkiyi sessizce GENISLETIR.
_UNSAFE_PREFIX_CHARS = re.compile(r"[*?$\\\x00-\x1f\x7f]")
_SESSION_NAME_CHARS = re.compile(r"[^\w+=,.@-]")


class ScopedCredentialsError(RuntimeError):
    """Ise kisitli S3 kimligi verilemedi. Is BASLATILMAZ (guvenli taraf)."""


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    """Okunacak bir checkpoint: nesne oneki ve AIT OLDUGU kosu."""

    prefix: str
    run_id: uuid.UUID | str


@dataclass(frozen=True, slots=True)
class Grant:
    """Bir kovadaki tek bir onege verilen yetki."""

    bucket: str
    prefix: str
    access: Access
    # Onek bu kokun altinda OLMALI. Checkpoint onekleri konteynerin
    # bildirdigi olaylardan gelir (services/events.py); kendi kosusunun
    # disini gosteren bir onek, baska bir projenin agirliklarina okuma
    # yetkisi vermek olurdu (karistirilmis vekil).
    within: str | None = None


@dataclass(frozen=True, slots=True)
class S3Scope:
    kind: JobKind
    job_id: str
    grants: tuple[Grant, ...]


# --- Is turune gore kapsam -------------------------------------------------


def _checkpoint_grant(ref: CheckpointRef) -> Grant:
    return Grant(settings.s3_bucket_artifacts, ref.prefix, "read", within=f"runs/{ref.run_id}/")


def training_scope(
    run_id: uuid.UUID | str,
    *,
    template_key: str,
    resume: CheckpointRef | None = None,
    init_from: CheckpointRef | None = None,
    dataset_content_hash: str | None = None,
) -> S3Scope:
    """Egitim konteyneri: kendi kosusuna yazar, devam/baslangic agirligini okur."""
    grants = [Grant(settings.s3_bucket_artifacts, f"runs/{run_id}", "write")]
    for ref in (resume, init_from):
        if ref is not None:
            grants.append(_checkpoint_grant(ref))
    # Icerik hash'i yoksa betik `audio-features/unknown/` kullanir: bu, hash'i
    # olmayan TUM veri setlerinin ortak onegidir. Yetki verilmez; onbellek
    # hatalari betikte yutulur ve ozellikler yerelde hesaplanir.
    if template_key in AUDIO_CACHE_TEMPLATES and dataset_content_hash:
        grants.append(
            Grant(
                settings.s3_bucket_cache,
                f"{AUDIO_CACHE_ROOT}/{dataset_content_hash}",
                "readwrite",
            )
        )
    return S3Scope("training", str(run_id), tuple(grants))


def evaluation_scope(eval_run_id: uuid.UUID | str, *, checkpoint: CheckpointRef | None) -> S3Scope:
    """Degerlendirme konteyneri: tahminlerini yazar, olculen agirligi okur."""
    grants = [Grant(settings.s3_bucket_artifacts, f"evaluations/{eval_run_id}", "write")]
    if checkpoint is not None:
        grants.append(_checkpoint_grant(checkpoint))
    return S3Scope("evaluation", str(eval_run_id), tuple(grants))


def export_scope(
    export_id: uuid.UUID | str,
    *,
    output_prefix: str,
    checkpoint: CheckpointRef | None,
    source_prefix: str | None = None,
) -> S3Scope:
    """Export konteyneri: kendi cikti onegine yazar, kaynak agirliklari okur."""
    grants = [Grant(settings.s3_bucket_exports, output_prefix, "write")]
    if checkpoint is not None:
        grants.append(_checkpoint_grant(checkpoint))
    if source_prefix:
        # HF Hub yayini (merged/gguf): daha once tamamlanmis bir export'un
        # ciktisi. Onek backend'de veritabanindan kurulur.
        grants.append(Grant(settings.s3_bucket_exports, source_prefix, "read", within="exports/"))
    return S3Scope("export", str(export_id), tuple(grants))


def inference_scope(
    session_id: uuid.UUID | str,
    *,
    checkpoint: CheckpointRef | None,
    merged_prefix: str | None = None,
) -> S3Scope:
    """Cikarim oturumu: sunulan agirligi okur; kendi onegine yalnizca log yazar.

    Agirlik ya versiyonun checkpoint'idir ya da birlestirilmis disa aktarimin
    dizini (`merged_prefix`, disa aktarim kovasinda). Onek backend'de
    veritabanindan kurulur.
    """
    grants = [Grant(settings.s3_bucket_artifacts, f"inference/{session_id}", "write")]
    if checkpoint is not None:
        grants.append(_checkpoint_grant(checkpoint))
    if merged_prefix:
        grants.append(Grant(settings.s3_bucket_exports, merged_prefix, "read", within="exports/"))
    return S3Scope("inference", str(session_id), tuple(grants))


def rag_scope(job_id: uuid.UUID | str) -> S3Scope:
    """RAG gomme/yeniden siralama konteyneri: yalnizca log rotasyonu."""
    return S3Scope(
        "rag-index", str(job_id), (Grant(settings.s3_bucket_artifacts, f"rag/{job_id}", "write"),)
    )


# --- Politika ----------------------------------------------------------------


def _checked_prefix(grant: Grant) -> str:
    """Onegi `a/b/` bicimine getirir; yetkiyi genisletebilecek onegi reddeder."""
    if not _BUCKET_PATTERN.match(grant.bucket or ""):
        raise ScopedCredentialsError(f"Gecersiz kova adi: {grant.bucket!r}")
    raw = str(grant.prefix or "")
    if _UNSAFE_PREFIX_CHARS.search(raw):
        raise ScopedCredentialsError(
            f"Guvenli olmayan S3 oneki reddedildi ({grant.bucket}/{raw!r}): joker ya da "
            "politika degiskeni iceriyor."
        )
    parts = raw.strip("/").split("/")
    if not raw.strip("/") or any(part in {"", ".", ".."} for part in parts):
        raise ScopedCredentialsError(
            f"Guvenli olmayan S3 oneki reddedildi ({grant.bucket}/{raw!r}): bos ya da "
            "goreli yol parcasi iceriyor."
        )
    prefix = "/".join(parts) + "/"
    if grant.within is not None and not prefix.startswith(grant.within):
        raise ScopedCredentialsError(
            f"S3 oneki beklenen kokun disinda ({grant.bucket}/{prefix}, beklenen "
            f"{grant.within}); baska bir kosunun verisine yetki verilmez."
        )
    return prefix


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def build_policy(scope: S3Scope) -> dict[str, Any]:
    """Kapsamin oturum politikasi. Bos politika URETILMEZ.

    Oturum politikasi verilmeyen (ya da bos) gecici kimlik ust kimligin
    TUM yetkisini miras alir; root'tan alinan kimlik icin bu root demektir.
    """
    reads: list[str] = []
    writes: list[str] = []
    listable: dict[str, list[str]] = {}
    for grant in scope.grants:
        prefix = _checked_prefix(grant)
        arn = f"arn:aws:s3:::{grant.bucket}/{prefix}*"
        if grant.access in ("read", "readwrite"):
            reads.append(arn)
            # `onek/*` joker'i bos dizeyi de kapsar: `onek/` listelenebilir.
            # Sondaki `/` olmadan listeleme REDDEDILIR; aksi halde `step-1`
            # istegi `step-10`'un anahtarlarini da dondururdu.
            listable.setdefault(grant.bucket, []).append(f"{prefix}*")
        if grant.access in ("write", "readwrite"):
            writes.append(arn)
    if not writes and not reads:
        raise ScopedCredentialsError(f"{scope.kind} isi icin S3 kapsami bos; kimlik verilmez.")

    statements: list[dict[str, Any]] = []
    if reads:
        statements.append({"Effect": "Allow", "Action": READ_ACTIONS, "Resource": _unique(reads)})
    if writes:
        statements.append({"Effect": "Allow", "Action": WRITE_ACTIONS, "Resource": _unique(writes)})
    for bucket in sorted(listable):
        statements.append(
            {
                "Effect": "Allow",
                "Action": ["s3:ListBucket"],
                "Resource": [f"arn:aws:s3:::{bucket}"],
                "Condition": {"StringLike": {"s3:prefix": _unique(listable[bucket])}},
            }
        )
    return {"Version": "2012-10-17", "Statement": statements}


def policy_json(scope: S3Scope) -> str:
    text = json.dumps(build_policy(scope), separators=(",", ":"))
    if len(text) > MAX_POLICY_CHARS:
        raise ScopedCredentialsError(
            f"{scope.kind} isinin S3 oturum politikasi {len(text)} karakter; MinIO en fazla "
            f"{MAX_POLICY_CHARS} kabul eder."
        )
    return text


def duration_seconds(kind: str | None = None) -> int:
    """Kimligin omru. Egitim isleri icin ayri ve daha uzun ayar kullanilir:
    calisan bir kimlik yenilenmez, dolarsa uzun bir egitim son checkpoint'ini
    yukleyemezdi."""
    hours = (
        settings.scoped_credentials_training_ttl_hours
        if kind == "training"
        else settings.scoped_credentials_ttl_hours
    )
    requested = int(hours) * 3600
    return max(MIN_DURATION_SECONDS, min(requested, MAX_DURATION_SECONDS))


def session_name(scope: S3Scope) -> str:
    return _SESSION_NAME_CHARS.sub("-", f"akort-{scope.kind}-{scope.job_id}")[:64]


# --- Kip ve kimlik -------------------------------------------------------------

_root_warned = False


def warn_root_mode() -> None:
    """`S3_CREDENTIAL_MODE=root` acik bir secimdir; surec basina BIR KEZ yazilir."""
    global _root_warned
    if _root_warned:
        return
    _root_warned = True
    log.warning(
        "scoped_credentials.root_mode",
        detail=(
            "S3_CREDENTIAL_MODE=root: is konteynerleri MinIO ROOT kimligini aliyor; tek bir "
            "is tum projelerin verisini okuyup silebilir. Onerilen: scoped."
        ),
    )


def wanted(provider_kind: str | None) -> bool:
    """Bu saglayicinin isine gecici kimlik alinacak mi."""
    if provider_kind not in CREDENTIALED_PROVIDERS:
        return False
    if settings.s3_credential_mode == "root":
        warn_root_mode()
        return False
    return True


def process_environment(credentials: S3Credentials | None) -> dict[str, str]:
    """Saglayicinin is surecine verecegi AWS degiskenleri.

    `scoped` kipte gecici kimlik ZORUNLUDUR: kimliksiz bir spec (or. elle
    kurulmus bir RunSpec) root kimligine sessizce DUSMEZ, reddedilir.
    """
    if credentials is not None:
        return credentials.environment()
    if settings.s3_credential_mode == "root":
        warn_root_mode()
        return {
            "AWS_ACCESS_KEY_ID": settings.minio_root_user,
            "AWS_SECRET_ACCESS_KEY": settings.minio_root_password.get_secret_value(),
        }
    raise ScopedCredentialsError(
        "Ise gecici S3 kimligi verilmedi (S3_CREDENTIAL_MODE=scoped). Guvenlik geregi is "
        "MinIO root kimligiyle BASLATILMADI."
    )


def _failure_reason(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        code = error.get("Code") or type(exc).__name__
        message = error.get("Message") or ""
        return f"{code}: {message}".strip().rstrip(":")
    return f"{type(exc).__name__}: {exc}"


async def _assume_role(policy: str, *, name: str, seconds: int) -> dict[str, Any]:
    import aioboto3
    from botocore.config import Config

    session = aioboto3.Session(
        aws_access_key_id=settings.minio_root_user,
        aws_secret_access_key=settings.minio_root_password.get_secret_value(),
        region_name=settings.s3_region,
    )
    config = Config(
        connect_timeout=5, read_timeout=20, retries={"max_attempts": 3, "mode": "standard"}
    )
    async with session.client("sts", endpoint_url=settings.s3_endpoint, config=config) as sts:
        response: dict[str, Any] = await sts.assume_role(
            RoleArn=ROLE_ARN,
            RoleSessionName=name,
            Policy=policy,
            DurationSeconds=seconds,
        )
        return response


async def issue(scope: S3Scope) -> S3Credentials:
    """Kapsama kisitli gecici kimlik. Alinamazsa `ScopedCredentialsError`.

    Hata mesaji kullaniciya gosterilir: nedeni ve cozumu soyler, sir icermez.
    """
    policy = policy_json(scope)
    seconds = duration_seconds(scope.kind)
    try:
        response = await _assume_role(policy, name=session_name(scope), seconds=seconds)
    except Exception as exc:
        raise ScopedCredentialsError(
            f"Is icin kisitli S3 kimligi alinamadi (MinIO STS AssumeRole, "
            f"{settings.s3_endpoint}): {_failure_reason(exc)[:300]}. Guvenlik geregi is "
            "MinIO root kimligiyle BASLATILMADI. MinIO'nun erisilebilir oldugunu ve STS'yi "
            "destekledigini denetleyin; eski davranis bilincli olarak isteniyorsa "
            "S3_CREDENTIAL_MODE=root."
        ) from exc
    raw = response.get("Credentials") or {}
    expiration = raw.get("Expiration")
    try:
        credentials = S3Credentials(
            access_key_id=str(raw["AccessKeyId"]),
            secret_access_key=str(raw["SecretAccessKey"]),
            session_token=str(raw["SessionToken"]),
            expires_at=expiration if isinstance(expiration, datetime) else None,
        )
    except KeyError as exc:
        raise ScopedCredentialsError(
            f"MinIO STS yaniti eksik ({exc.args[0]}); is baslatilmadi."
        ) from exc
    log.info(
        "scoped_credentials.issued",
        kind=scope.kind,
        job_id=scope.job_id,
        prefixes=[f"{g.bucket}/{_checked_prefix(g)}:{g.access}" for g in scope.grants],
        duration_seconds=seconds,
        policy_chars=len(policy),
    )
    return credentials
