"""Her sablonun paketli bir cikti yolu olmali (B13).

Uctan uca testte olculdu: alti export hedefinin besi ya bir LoRA
adapter'i ya da bir causal LM gerektiriyordu. Bir BERT siniflandiricisi,
ViT, Whisper veya tabular model icin geriye yalnizca Hugging Face Hub'a
YAYIN kaliyordu - yani ic agdaki bir modeli paketli olarak almanin yolu
"once internete yukle"ydi. On iki sablonun sekizi etkileniyordu.

Agirliklar hapis degildi: Dosyalar sekmesinden tek tek indirilebiliyordu
(bir kosuda 12 dosya). Eksik olan, teslim edilebilir TEK bir paketti.
"""

from __future__ import annotations

import pytest
from app.models.enums import ExportTarget
from app.services.exports import (
    ADAPTER_DEPENDENT_TARGETS,
    CAUSAL_LM_TARGETS,
    EXPORT_IMAGES,
    queue_for_target,
)
from app.templates import all_templates

# Aga cikan hedefler. "Modelimi nasil alirim" sorusunun yaniti
# "once internete yukle" olamaz.
NETWORK_TARGETS = frozenset({ExportTarget.HF_HUB})


def _offline_targets_for(spec) -> list[ExportTarget]:
    """Bu sablonun ciktisi icin yerelde uretilebilen hedefler."""
    usable = []
    for target in ExportTarget:
        if target in NETWORK_TARGETS:
            continue
        if target in ADAPTER_DEPENDENT_TARGETS and not spec.produces_adapter:
            continue
        if target in CAUSAL_LM_TARGETS and not spec.produces_causal_lm:
            continue
        usable.append(target)
    return usable


@pytest.mark.parametrize("spec", list(all_templates()), ids=lambda s: s.key)
def test_every_template_has_an_offline_packaged_output(spec) -> None:
    if spec.key == "evaluation-only":
        pytest.skip("Degerlendirme sablonu model uretmez.")
    usable = _offline_targets_for(spec)
    assert usable, (
        f"{spec.key}: aga cikmadan paketli cikti alinamiyor. "
        "Kullanicinin tek secenegi Hub'a yayin olmamali."
    )


def test_the_bundle_target_works_for_everything() -> None:
    """Paketli arsiv hicbir sey GEREKTIRMEZ: girdisi bir checkpoint dizini."""
    target = ExportTarget.BUNDLE_ZIP
    assert target not in ADAPTER_DEPENDENT_TARGETS
    assert target not in CAUSAL_LM_TARGETS
    assert target not in NETWORK_TARGETS
    assert queue_for_target(target) == "cpu", "Paketleme GPU istemez"


def test_every_target_has_an_image() -> None:
    """Imajsiz bir hedef kuyruga alinip konteyner asamasinda duserdi."""
    missing = [str(t) for t in ExportTarget if t not in EXPORT_IMAGES]
    assert not missing, f"imaji tanimlanmamis hedef: {missing}"


def test_every_target_has_a_handler_in_the_container() -> None:
    """Sema ile konteynerin hedef listesi ayrisirsa 'bilinmeyen hedef' dener."""
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "training" / "export" / "export.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    handlers: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "HANDLERS":
            handlers = {
                ast.literal_eval(key): ast.literal_eval(value)
                for key, value in zip(node.value.keys, node.value.values, strict=False)
            }
    assert handlers, "HANDLERS bulunamadi"
    missing = [str(t) for t in ExportTarget if str(t) not in handlers]
    assert not missing, f"konteynerde isleyicisi olmayan hedef: {missing}"


async def test_every_target_is_listed_for_the_user() -> None:
    """Uygulanmis ama menude olmayan hedef, olmayan hedefle aynidir.

    NOT: burada `asyncio.run()` KULLANILMAZ. Oturum kapsamli olay
    dongusunu kapatir ve kendisinden SONRA kosan her async testi
    dusurur - ilk yazdigim hali tam olarak boyleydi ve 38 test dustu.
    Hepsi bu dosyadan sonra gelen dosyalardaydi; hatanin kendisi degil,
    siralamasi goruluyordu.
    """
    from app.api.v1.exports import list_targets

    listed = {row["target"] for row in await list_targets(None)}
    missing = [str(t) for t in ExportTarget if str(t) not in listed]
    assert not missing, f"kullaniciya sunulmayan hedef: {missing}"


def test_the_bundle_refuses_an_empty_checkpoint_loudly() -> None:
    """Bos bir paket uretip 'basarili' demek, hata vermekten kotudur."""
    import inspect
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
    source = (
        Path(__file__).resolve().parents[2] / "training" / "export" / "bundle_export.py"
    ).read_text(encoding="utf-8")
    assert "if copied == 0:" in source
    assert "raise RuntimeError" in source
    assert inspect is not None


def test_training_state_files_are_left_out_of_the_bundle() -> None:
    """`optimizer.pt` tek basina agirliklardan buyuk olabilir."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "training" / "export" / "bundle_export.py"
    ).read_text(encoding="utf-8")
    assert "is_deliverable(path.name)" in source


# --- Saglayici eslemesi ------------------------------------------------------

# `local-process` (Apple Silicon host) yolunda KOSAMAYAN hedefler ve nedeni.
HOST_UNSUPPORTED = {
    ExportTarget.VLLM_READY: "vLLM yuklenebilirlik dogrulamasi CUDA ister.",
}


def test_every_target_is_mapped_or_refused_by_name_on_the_host() -> None:
    """Yeni hedef eklemek DORT yere dokunur; biri unutulursa is kuyruga
    alinir ve konteyner asamasinda duser.

    Canli yasandi: `bundle-zip` enum'a, imaj listesine, konteyner
    isleyicisine ve menuye eklendi - `local_process` eslemesi
    unutuldu. Sonuc: "'export-bundle-zip' sablonu local-process ile
    calistirilamaz". Red mesaji dogruydu ama kullanici hedefi menude
    GORUYORDU.
    """
    from app.compute.local_process import _TEMPLATE_DIRECTORIES as TEMPLATE_DIRECTORIES

    missing = []
    for target in ExportTarget:
        if target in HOST_UNSUPPORTED:
            continue
        if f"export-{target}" not in TEMPLATE_DIRECTORIES:
            missing.append(str(target))
    assert not missing, f"local-process eslemesi olmayan hedef: {missing}"


def test_host_exclusions_carry_a_reason() -> None:
    for target, reason in HOST_UNSUPPORTED.items():
        assert len(reason) > 20, f"{target} icin gerekce yetersiz"
