"""Platform belirli bir GPU'ya bagli OLMAMALI.

Eskiden RTX 4060 ayricalikliydi: `is_reference=True` ile profil listesinde
hedef sayiliyor, `DEFAULT_HARDWARE_PROFILE` ve `GPU_NAME` varsayilanlari
o karti gosteriyor, katalogdaki dogrulama kayitlari o karta sabitleniyordu.

Baska bir makinede calisan kullanici, kendi kartinin degil bir baskasinin
kapasitesini goruyordu - ve "bu GPU'da dogrulandi" rozetini kendi
guvencesi saniyordu. Olculmemis bir guven satmak, uydurma metrikle ayni
siniftadir.

Donanim artik OLCULUR. Olcum yoksa yedek profil kullanilir ve bunun bir
VARSAYIM oldugu yanitta gorunur.
"""

from __future__ import annotations

import ast
from pathlib import Path

from app.core.config import Settings
from app.services.hardware import PROFILES, fallback_profile

REPO = Path(__file__).resolve().parents[2]

# Belirli bir kart adinin GECMESI mesru olan yerler ve nedeni.
# Bunlar bir bagimlilik degil, KOKEN veya ORNEK kaydidir.
ALLOWED_MENTIONS = {
    "backend/app/seed/models_catalog.py": (
        "Katalogdaki olcumlerin hangi donanimda yapildiginin kaydi. "
        "Hedef degil, tarih: okuma aninda makineyle karsilastirilir."
    ),
}


def test_no_profile_is_the_platform_target() -> None:
    """Yalnizca YEDEK profil isaretli; hicbir urun ayricalikli degil."""
    marked = [p for p in PROFILES if p.is_fallback]
    assert len(marked) == 1
    assert marked[0] is fallback_profile()
    assert not marked[0].vendor, "yedek belirli bir ureticinin urunu olmamali"


def test_the_fallback_declares_itself_an_assumption() -> None:
    """Varsayim, olcummus gibi sunulamaz."""
    profile = fallback_profile()
    payload = profile.to_dict()
    assert payload["is_fallback"] is True
    assert "varsayim" in " ".join(note.text for note in profile.notes).lower()


def test_settings_do_not_hardcode_a_card() -> None:
    """Varsayilanlar bos: bos = olc, sabitleme."""
    defaults = Settings.model_fields
    assert defaults["gpu_name"].default == ""
    assert defaults["default_hardware_profile"].default == ""


def test_the_active_profile_is_resolved_at_runtime() -> None:
    """Cozumleme sirasi kodda yazili olmali: secim -> olcum -> yedek."""
    import inspect

    from app.services import hardware

    source = inspect.getsource(hardware.resolve_active_profile)
    assert "configured" in source
    assert "detected_profile" in source
    assert '"fallback"' in source
    # Sira onemli: acik secim olcumden, olcum yedekten once gelmeli.
    assert source.index("configured") < source.index("detected_profile")
    assert source.index("detected_profile") < source.index('"fallback"')


def test_verification_is_computed_against_the_live_machine() -> None:
    """ "Bu GPU'da dogrulandi" kayitta SAKLANMAZ, hesaplanir.

    Saklanmis bir bayrak, makine degistiginde sessizce yanlis olur.
    """
    import inspect

    from app.api.v1 import base_models

    source = inspect.getsource(base_models)
    assert "active_accelerator_name()" in source
    assert "BaseModelCatalog.verified_gpu_model == active_gpu" in source


def _docstrings(tree: ast.AST) -> set[int]:
    """Docstring dugumlerinin kimlikleri.

    Yorum ve aciklama metninde bir kart adinin GECMESI serbesttir -
    orada tarihi anlatiyoruz. Yasak olan, kartin DAVRANISA girmesidir.
    """
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                found.add(id(body[0].value))
    return found


def test_no_specific_card_drives_behaviour() -> None:
    """Belirli bir kart adi KOD icinde dize olarak gecmemeli.

    Yorumlar ve docstring'ler haric: orada gecmisi anlatmak mesrudur.
    Yasak olan, kartin bir karar, varsayilan veya kullaniciya gosterilen
    metin icinde yasamasidir.

    Muafiyet listesi gerekce tasir; bos birakilamaz.
    """
    offenders: list[str] = []
    for path in (REPO / "backend" / "app").rglob("*.py"):
        relative = path.relative_to(REPO).as_posix()
        if relative in ALLOWED_MENTIONS:
            continue
        source = path.read_text(encoding="utf-8")
        if "4060" not in source:
            continue
        tree = ast.parse(source)
        docs = _docstrings(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "4060" in node.value
                and id(node) not in docs
                # Profil katalogu bir SECENEK listesidir: kartin orada
                # bulunmasi bagimlilik degil, desteklenen donanimdir.
                and relative != "backend/app/services/hardware.py"
            ):
                offenders.append(f"{relative}:{node.lineno}")
    assert not offenders, f"kartin davranisa girdigi yer: {offenders}"


def test_the_catalogue_entry_is_only_an_option() -> None:
    """Katalogdaki 4060 kaydi ayricalik tasimamali."""
    from app.services.hardware import get_profile

    profile = get_profile("rtx-4060-8gb")
    assert profile is not None
    assert profile.is_fallback is False


def test_every_exemption_has_a_reason() -> None:
    for name, reason in ALLOWED_MENTIONS.items():
        assert len(reason) > 40, f"{name} icin gerekce yetersiz"
        assert (REPO / name).exists(), f"artik olmayan dosya muaf tutulmus: {name}"


def test_the_training_image_does_not_target_one_card() -> None:
    """Imaj mimari ailesine baglidir, tek bir urune degil."""
    dockerfile = (REPO / "training" / "Dockerfile.base").read_text(encoding="utf-8")
    assert "4060" not in dockerfile
    assert "sm_80" in dockerfile or "CUDA" in dockerfile


def test_the_profile_catalogue_still_offers_real_cards() -> None:
    """Bagimliligi kaldirmak, secenekleri kaldirmak DEGILDIR."""
    keys = {p.key for p in PROFILES}
    assert {"rtx-4060-8gb", "rtx-4090-24gb"} <= keys
    backends = {str(p.backend) for p in PROFILES}
    assert {"cuda", "mps", "cpu"} <= backends


def test_the_fallback_is_listed_like_any_other_profile() -> None:
    """Kullanici neyin varsayildigini listede gorebilmeli."""
    tree = ast.parse((REPO / "backend/app/schemas/hardware.py").read_text(encoding="utf-8"))
    fields = {
        node.target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert "is_fallback" in fields
    assert "is_reference" not in fields
