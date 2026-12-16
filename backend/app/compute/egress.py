"""`allow_egress=false`: is surecinin internete cikisi (BUG-DEPLOY-17).

Eskiden `allow_egress` yalnizca bir konteyner ETIKETIYDI; ag duzeyinde hicbir
sey uygulanmiyordu. Simdi:

- local-docker: is `internal: true` bir Docker aginda kosar
  (`TRAINING_ISOLATED_NETWORK`, compose'ta `isolated`). O agda yalnizca isin
  ihtiyac duydugu servisler vardir (MinIO, MLflow, olay bildirimi icin API);
  varsayilan ag gecidi olmadigi icin internete cikis yoktur. Ag yoksa ya da
  internal degilse is BASLATILMAZ (guvenli taraf).
- local-process (macOS host worker): ag duzeyinde yalitim YAPILAMAZ. Surec
  Hugging Face cevrimdisi kipine alinir ve on-ucus bunu acikca soyler.

Iki saglayicida da model indirme kapalidir: model paylasilan HF onbelleginde
olmalidir. On-ucus bunu is kuyruga girmeden soyler (`preflight_findings`).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

# Hugging Face kutuphaneleri bu degiskenlerle ag istegi YAPMAZ; model ve veri
# yalnizca yerel onbellekten okunur. Onbellekte olmayan model acik bir
# "offline mode" hatasiyla duser (baglanti zaman asimi beklenmez).
OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

PROCESS_NOT_ENFORCED_MESSAGE = (
    "Bu saglayicida ag kisitlamasi ag duzeyinde uygulanamaz; yalnizca Hugging Face "
    "cevrimdisi kipine alindi."
)


class IsolatedNetworkError(RuntimeError):
    """Ag cikisi kapali is icin guvenli bir ag yok; is baslatilmaz."""


def offline_environment(allow_egress: bool) -> dict[str, str]:
    return {} if allow_egress else dict(OFFLINE_ENV)


def require_isolated_network(client: Any, name: str) -> None:
    """Ag var ve `internal: true` mi. Degilse is BASLATILMAZ.

    Ag worker tarafindan YARATILMAZ: MinIO/MLflow/API'ye bagli olmayan bir ag
    internete cikisi keser ama isi de platformdan koparir; hata "S3'e
    baglanilamadi" diye cok sonra ve yaniltici bicimde gelirdi.
    """
    import docker.errors

    try:
        network = client.networks.get(name)
    except docker.errors.NotFound as exc:
        raise IsolatedNetworkError(
            f"Ag cikisi kapali is icin yalitilmis ag yok: {name} "
            "(TRAINING_ISOLATED_NETWORK). Compose olusturur (infra/docker-compose.yml, "
            "`isolated`, internal: true): yigini guncel compose dosyasiyla yeniden "
            "baslatin (make up / make up-gpu)."
        ) from exc
    attrs = getattr(network, "attrs", None) or {}
    if attrs.get("Internal") is not True:
        raise IsolatedNetworkError(
            f"{name} agi internal DEGIL; ag cikisi engellenemez ve is baslatilmadi. "
            "Agi `internal: true` ile yeniden olusturun (docker network rm + make up)."
        )


# Ag cikisi ACIK isin agina bagli OLMAMASI gereken servisler (compose servis
# adlari). Veritabani ve kuyruk: is konteynerindeki kod (trust_remote_code,
# pickle agirlik) buraya ulasirsa kuyruga is yazabilir ya da veriyi okuyabilir.
FORBIDDEN_ON_EGRESS = ("postgres", "redis")


def require_egress_network(client: Any, name: str) -> None:
    """Ag cikisi acik isin agi var mi ve veritabani/kuyruk ona bagli degil mi.

    Eskiden bu isler worker'in kendi agina (`akort_internal`) baglaniyordu;
    Postgres ve sifresiz Redis oradaydi. Ag yanlis ayarlanirsa (eski
    TRAINING_NETWORK) is BASLATILMAZ.
    """
    import docker.errors

    try:
        client.networks.get(name)
    except docker.errors.NotFound as exc:
        raise IsolatedNetworkError(
            f"Ag cikisi acik is icin ag yok: {name} (TRAINING_NETWORK). Compose olusturur "
            "(infra/docker-compose.yml, `egress`): yigini guncel compose dosyasiyla yeniden "
            "baslatin (make up)."
        ) from exc
    for service in FORBIDDEN_ON_EGRESS:
        attached = client.containers.list(
            filters={"network": name, "label": f"com.docker.compose.service={service}"}
        )
        if attached:
            raise IsolatedNetworkError(
                f"{name} aginda {service} var; is konteyneri veritabanina ya da kuyruga "
                "ulasabilirdi ve baslatilmadi. TRAINING_NETWORK'u compose'daki `egress` agina "
                "(akort_egress) ayarlayin."
            )


# --- On-ucus -------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class EgressFinding:
    code: str
    severity: Literal["error", "warning"]
    message: str
    field: str | None = None
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)


def hf_cache_model_dir(hf_home: str | Path, repo_id: str) -> Path:
    """HF hub onbelleginde bir modelin dizini (`hub/models--org--ad`)."""
    return Path(hf_home) / "hub" / f"models--{repo_id.replace('/', '--')}"


def model_cached(hf_home: str | Path, repo_id: str) -> bool | None:
    """Model paylasilan onbellekte mi. None: bu surec onbellegi GOREMIYOR.

    Onbellek koku (HF_HOME) bu surecte yoksa hicbir hukum verilmez; varsa ve
    icinde modelin en az bir dolu anlik goruntusu yoksa model YOKTUR.
    """
    root = Path(hf_home)
    try:
        if not root.is_dir():
            return None
        snapshots = hf_cache_model_dir(root, repo_id) / "snapshots"
        if not snapshots.is_dir():
            return False
        return any(entry.is_dir() and any(entry.iterdir()) for entry in snapshots.iterdir())
    except OSError:
        return None


def preflight_findings(
    *,
    provider: str,
    allow_egress: bool,
    hf_home: str,
    shared_cache: str,
    model_ref: str | None,
    local_path: str | None = None,
) -> list[EgressFinding]:
    """Ag cikisi kapaliyken is kosabilir mi; kosamayacaksa ERKENDEN soyle.

    Bloklayici dosya sistemi cagrisi yapar; async kodda is parcacigina alinir.
    """
    if allow_egress:
        return []
    if provider == "local-process":
        return [
            EgressFinding(
                code="egress_not_enforced",
                severity="warning",
                message=(
                    f"{PROCESS_NOT_ENFORCED_MESSAGE} Model host'taki HF onbelleginde "
                    "(HOST_WORKSPACE_ROOT/hf-cache) yoksa indirme adiminda duser."
                ),
                detail={"provider": provider, "offline_env": sorted(OFFLINE_ENV)},
            )
        ]
    if provider != "local-docker" or not model_ref or local_path:
        # Yerel yoldaki model indirilmez; model istemeyen sablon (tablo)
        # icin onbellek sorusu yoktur.
        return []
    if not shared_cache.strip():
        return [
            EgressFinding(
                code="egress_model_cache_missing",
                severity="error",
                message=(
                    "Ag cikisi kapali (ALLOW_TRAINING_EGRESS=false) ve paylasilan HF "
                    "onbellegi tanimli degil (TRAINING_HF_CACHE_VOLUME); model indirilemez."
                ),
                field="base_model_id",
                detail={"model": model_ref},
            )
        ]
    cached = model_cached(hf_home, model_ref)
    if cached is False:
        return [
            EgressFinding(
                code="egress_model_not_cached",
                severity="error",
                message=(
                    f"Ag cikisi kapali ve '{model_ref}' modeli paylasilan HF onbelleginde "
                    "yok; is model indirme adiminda duser. Modeli onbellege alin ya da "
                    "ALLOW_TRAINING_EGRESS=true yapin."
                ),
                field="base_model_id",
                detail={"model": model_ref, "hf_home": hf_home},
            )
        ]
    if cached is None:
        return [
            EgressFinding(
                code="egress_model_cache_unknown",
                severity="warning",
                message=(
                    f"Ag cikisi kapali; '{model_ref}' modelinin paylasilan HF onbelleginde "
                    f"olup olmadigi bu sunucudan dogrulanamadi (HF_HOME={hf_home} okunamiyor). "
                    "Model onbellekte degilse is indirme adiminda duser."
                ),
                field="base_model_id",
                detail={"model": model_ref, "hf_home": hf_home},
            )
        ]
    return []
