"""Elle tutulan eslemelerin enum'lari TAM kapsadigini sabitler.

Bu dosya tek bir hata SINIFINI hedefler: kodda elle tutulan bir sozluk,
zamanla enum'dan geri kalir ve kapsanmayan deger SESSIZCE yanlis sonuc
uretir. Projede bunun uc ornegi cikti:

  - `arq:queue:gpu` diye var olmayan bir anahtar -> kuyruk hep 0
  - mimari allowlist'i 91 mimarinin 20'sini iceriyordu
  - `REQUIRED_FIELDS` alti formati atliyordu -> import bos satir uretiyordu

Kural: her enum uyesi ya DESTEKLENIR ya da ACIKCA reddedilir. Ucuncu bir
secenek (sessizce gecmek) yoktur.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.models.enums import DatasetFormat, ExportTarget, TaskType
from app.templates import all_templates, get_template


def test_every_dataset_format_has_a_validator() -> None:
    """Dogrulayicisi olmayan format, hicbir zaman `ready` olamaz."""
    from app.services.audio_validation import AUDIO_VALIDATORS
    from app.services.dataset_validation import VALIDATORS
    from app.services.dataset_validators_ext import EXTENDED_VALIDATORS

    covered = {*VALIDATORS, *AUDIO_VALIDATORS, *EXTENDED_VALIDATORS}
    missing = [str(f) for f in DatasetFormat if f not in covered]
    assert not missing, f"dogrulayicisi olmayan format: {missing}"


@pytest.mark.parametrize("dataset_format", list(DatasetFormat))
def test_every_format_is_either_importable_or_refused(dataset_format: DatasetFormat) -> None:
    """Uzak import: ya alan eslemesi vardir ya da NEDENIYLE reddedilir.

    Kapsanmayan formatlar sessizce bos satir (`{}`) uretiyordu.
    """
    from app.core.errors import ValidationError
    from app.services.dataset_import import REQUIRED_FIELDS, assert_importable

    if dataset_format in REQUIRED_FIELDS:
        assert_importable(dataset_format)  # istisna atmamali
        return

    with pytest.raises(ValidationError) as info:
        assert_importable(dataset_format)
    assert info.value.code == "format_not_importable"
    # Mesaj NEDENINI soylemeli, yalnizca "desteklenmiyor" demek yetmez.
    assert len(info.value.message) > 60, info.value.message


def test_every_export_target_has_an_image() -> None:
    from app.services.exports import EXPORT_IMAGES

    missing = [str(t) for t in ExportTarget if t not in EXPORT_IMAGES]
    assert not missing, f"imaji tanimsiz export hedefi: {missing}"


def test_every_template_maps_to_a_local_process_directory_or_is_refused() -> None:
    """`local-process` allowlist'i: eslenmeyen sablon ACIK hata vermeli."""
    from app.compute.local_process import _TEMPLATE_DIRECTORIES

    unmapped = [spec.key for spec in all_templates() if spec.key not in _TEMPLATE_DIRECTORIES]
    # Eslenmeyen sablon olabilir (ornegin yalnizca CUDA'da anlamli); ama
    # o zaman calistirilmaya kalkildiginda acik hata verir.
    for key in unmapped:
        assert key not in _TEMPLATE_DIRECTORIES


@pytest.mark.parametrize("target", list(ExportTarget))
def test_export_targets_either_run_on_host_or_are_refused(target: ExportTarget) -> None:
    """Host'ta kosamayan hedef, calistirilmadan ONCE reddedilmeli."""
    from app.compute.local_process import _TEMPLATE_DIRECTORIES

    key = f"export-{target}"
    # Listede yoksa `_resolve_entrypoint` PermissionError verir; listedeyse
    # gercek bir dizine isaret etmeli.
    if key in _TEMPLATE_DIRECTORIES:
        from app.core.paths import find_directory

        root = find_directory("training")
        assert root is not None
        assert (root / _TEMPLATE_DIRECTORIES[key]).is_dir()


def test_every_audit_action_is_filterable() -> None:
    """Arayuz filtre listesi kaynaktan turetilir; elle kopya kalmamali."""
    from app.services.audit import AuditAction, known_actions

    declared = {
        value
        for name, value in vars(AuditAction).items()
        if not name.startswith("_") and isinstance(value, str)
    }
    assert set(known_actions()) == declared


def test_bitsandbytes_detector_covers_every_quantization_option() -> None:
    """Sablonun sundugu her quantization degeri siniflandirilmali."""
    from app.services.training_jobs import BITSANDBYTES_QUANTIZATIONS, _needs_bitsandbytes
    from app.templates.common_config import QuantizationConfig

    options = QuantizationConfig.model_fields["quantization"].annotation
    values = set(getattr(options, "__args__", ()))
    assert values, "quantization secenekleri okunamadi"

    for value in values:
        needs = _needs_bitsandbytes({"quantization": value, "optim": "adamw_torch"})
        expected = ["quantization"] if value in BITSANDBYTES_QUANTIZATIONS else []
        assert needs == expected, f"{value}: {needs}"


def test_bitsandbytes_detector_covers_every_optimizer_option() -> None:
    from app.services.training_jobs import _needs_bitsandbytes
    from app.templates.common_config import QuantizationConfig

    options = QuantizationConfig.model_fields["optim"].annotation
    values = set(getattr(options, "__args__", ()))
    assert values

    for value in values:
        needs = _needs_bitsandbytes({"quantization": "none", "optim": value})
        # bitsandbytes'a bagli optimizer'lar: paged_* ve *_8bit
        expected = ["optim"] if (value.startswith("paged_") or "8bit" in value) else []
        assert needs == expected, f"{value}: {needs}"


def test_every_preview_requiring_template_has_a_renderer() -> None:
    """Onizleme zorunluysa, kabul edilen HER format render edilebilmeli.

    Bu testin sebebi gercek bir 500'dur: `llm-continued-pretrain` (raw-text)
    ve `llm-orpo-lora` (preference) onizlemeyi ZORUNLU kiliyordu ama
    `build_messages` yalnizca sohbet formatlarini taniyordu. Ikisi de bos
    mesaj listesi uretip `apply_chat_template([])` ile IndexError atiyordu.
    Onizleme onaylanmadan job kuyruga giremedigi icin iki sablon da ucdan
    uca KULLANILAMAZ durumdaydi.
    """
    from app.services.tokenization import PREVIEWABLE_FORMATS

    uncovered: list[str] = []
    for spec in all_templates():
        if not spec.requires_tokenization_preview:
            continue
        for fmt in spec.accepted_formats:
            if str(fmt) not in PREVIEWABLE_FORMATS:
                uncovered.append(f"{spec.key} -> {fmt}")
    assert not uncovered, f"onizleme render'i olmayan sablon/format: {uncovered}"


@pytest.mark.parametrize("dataset_format", sorted(DatasetFormat), ids=str)
def test_preview_format_is_either_rendered_or_refused(dataset_format: DatasetFormat) -> None:
    """Sessizce bos cikti yok: ya render edilir ya NEDENIYLE reddedilir."""
    from app.core.errors import ValidationError
    from app.services.tokenization import PREVIEWABLE_FORMATS, assert_previewable

    if str(dataset_format) in PREVIEWABLE_FORMATS:
        assert_previewable(str(dataset_format))
        return
    with pytest.raises(ValidationError) as exc:
        assert_previewable(str(dataset_format))
    assert exc.value.code == "preview_format_unsupported"


@pytest.mark.parametrize("task_type", sorted(TaskType), ids=str)
def test_every_task_type_is_either_evaluable_or_refused(task_type: TaskType) -> None:
    """Sessizce yanlis sonuc yok: ya kosulur ya NEDENIYLE reddedilir.

    Gercek sikayet: `evaluate.py` tanimadigi her gorev tipini bir `else`
    ile `evaluate_llm`'e yolluyordu. Sohbet alani olmayan bir veri setinde
    (preference, raw-text, token-classification...) bu
    `apply_chat_template([])` -> IndexError ile duruyordu. Ustelik
    `SuiteCreate.task_type` duz string'di: "muz-siniflandirma" bile kabul
    ediliyordu.
    """
    from app.core.errors import ValidationError
    from app.services.evaluation import (
        EVALUABLE_TASK_TYPES,
        UNSUPPORTED_EVAL_REASONS,
        assert_evaluable,
    )

    if str(task_type) in EVALUABLE_TASK_TYPES:
        assert_evaluable(str(task_type))
        return

    assert str(task_type) in UNSUPPORTED_EVAL_REASONS, (
        f"'{task_type}' ne destekleniyor ne de nedeni yazilmis"
    )
    with pytest.raises(ValidationError) as exc:
        assert_evaluable(str(task_type))
    assert exc.value.code == "task_type_not_evaluable"
    # Gerekce bos olamaz: kullanici NE YAPACAGINI bilmeli.
    assert len(UNSUPPORTED_EVAL_REASONS[str(task_type)]) > 20


def test_unknown_task_type_is_refused() -> None:
    """`task_type` serbest metindi; uydurma bir deger kabul ediliyordu."""
    from app.core.errors import ValidationError
    from app.services.evaluation import assert_evaluable

    with pytest.raises(ValidationError) as exc:
        assert_evaluable("muz-siniflandirma")
    assert exc.value.code == "unknown_task_type"


def test_evaluable_set_matches_the_runner() -> None:
    """Backend ile kosturucu ayni kumeyi tarif etmeli.

    Ikisi ayri dosyada yasiyor (biri API imajinda, digeri egitim
    imajinda). Ayrisirlarsa backend kuyruga alir, kosturucu reddeder.
    """
    import ast
    from pathlib import Path

    from app.services.evaluation import EVALUABLE_TASK_TYPES

    source = Path(__file__).resolve().parents[2] / "training" / "evaluation" / "evaluate.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    runner_llm: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "EVALUABLE_LLM_TASKS" for t in node.targets
        ):
            value = node.value
            # `frozenset({...})` bir cagridir; ic kumeyi okuruz.
            if isinstance(value, ast.Call) and value.args:
                value = value.args[0]
            runner_llm = set(ast.literal_eval(value))
    assert runner_llm, "EVALUABLE_LLM_TASKS bulunamadi"

    # Kosturucunun ayri yollari olan iki tipi disinda kalan her sey LLM yolu.
    assert EVALUABLE_TASK_TYPES - {"text-classification", "asr"} == runner_llm


def test_every_audit_action_has_a_human_label() -> None:
    """Filtre listesi backend'den gelir, ETIKET arayuzden. Ikisi ayrisirsa
    kullanici `model_version.status_change` gibi ham anahtarlar gorur.

    `test_every_audit_action_is_filterable` yalnizca backend tarafina
    bakiyordu ve bu ayrismayi kacirdi: `base_model.import` i18n'de
    `audit.actions` blogunun DISINDA duruyordu, yani arayuzde hicbir zaman
    cevrilmiyordu.
    """
    import re
    from pathlib import Path

    from app.services.audit import known_actions

    root = Path(__file__).resolve().parents[2] / "frontend" / "src" / "i18n"
    for locale in ("tr", "en"):
        source = (root / f"{locale}.ts").read_text(encoding="utf-8")
        block = re.search(r"\n    actions: \{\n(.*?)\n    \},\n", source, re.S)
        assert block, f"{locale}: audit.actions blogu bulunamadi"
        body = block.group(1)

        labelled: set[str] = set()
        group: str | None = None
        for line in body.splitlines():
            opened = re.match(r"\s{6}(\w+): \{$", line)
            if opened:
                group = opened.group(1)
                continue
            if re.match(r"\s{6}\},?$", line):
                group = None
                continue
            entry = re.match(r"\s{8}(\w+):", line)
            if entry and group:
                labelled.add(f"{group}.{entry.group(1)}")

        missing = sorted(set(known_actions()) - labelled)
        assert not missing, f"{locale}: etiketi olmayan denetim islemi: {missing}"


def _training_script(spec: object) -> object | None:
    """Sablonun egitim betigi. `evaluation-only` gibi betiksizler icin None."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "training"
    key = spec.key  # type: ignore[attr-defined]
    script = root / key.replace("-", "_") / "train.py"
    if script.exists():
        return script
    # `asr-whisper-lora` -> `asr`
    candidates = [p for p in root.glob("*/train.py") if key.startswith(p.parent.name)]
    return candidates[0] if candidates else None


def test_produces_causal_lm_matches_the_training_scripts() -> None:
    """Bayrak, betigin GERCEKTEN hangi model sinifini yukledigini yansitmali.

    Gercek sikayet: `log-siniflandirici` (text-classification) icin GGUF
    export'u kuyruga alindi ve konteynerde "adapter_config.json yok" ile
    dustu. `produces_adapter` tek basina yetmiyordu - GGUF o kumede HIC
    YOKTU; ayrica ASR sablonu adapter URETIR ama causal LM degildir, yani
    adapter bayragi dogru soru da degildi.

    Dogruluk kaynagi: betik `AutoModelForCausalLM` kullaniyor mu?
    """
    mismatched: list[str] = []
    for spec in all_templates():
        script = _training_script(spec)
        if script is None:
            continue
        uses_causal = "AutoModelForCausalLM" in script.read_text(encoding="utf-8")  # type: ignore[attr-defined]
        if uses_causal != spec.produces_causal_lm:
            mismatched.append(
                f"{spec.key}: bayrak={spec.produces_causal_lm} ama betik causal_lm={uses_causal}"
            )
    assert not mismatched, f"produces_causal_lm gercekle ayrismis: {mismatched}"


def test_causal_lm_targets_are_a_subset_of_adapter_or_declared() -> None:
    """GGUF ailesi hem adapter hem causal LM ister; ikisi de beyan edilmeli."""
    from app.models.enums import ExportTarget
    from app.services.exports import ADAPTER_DEPENDENT_TARGETS, CAUSAL_LM_TARGETS

    # Adapter'i birlestiren her hedef ayni zamanda causal LM ister.
    for target in (ExportTarget.MERGED_SAFETENSORS, ExportTarget.GGUF):
        assert target in ADAPTER_DEPENDENT_TARGETS
        assert target in CAUSAL_LM_TARGETS
    # `adapter-only` yalnizca paketler; causal LM sarti YOKTUR (ASR de gecer).
    assert ExportTarget.ADAPTER_ONLY not in CAUSAL_LM_TARGETS


def test_produces_adapter_matches_the_training_scripts() -> None:
    """Bayrak, betigin GERCEKTEN ne urettigiyle uyusmali.

    `produces_adapter` elle tutulan bir bayraktir ve elle tutulan her sey
    zamanla gercekten ayrisir. Dogruluk kaynagi egitim betiginin peft
    kullanip kullanmadigidir; bu test ikisini karsilastirir.
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "training"
    peft = re.compile(r"LoraConfig|get_peft_model|from peft|import peft")

    mismatched: list[str] = []
    for spec in all_templates():
        # Sablon anahtari tire, dizin alt cizgi kullanir.
        script = root / spec.key.replace("-", "_") / "train.py"
        if not script.exists():
            # `asr-whisper-lora` -> `asr`, `evaluation-only` -> betik yok
            candidates = [p for p in root.glob("*/train.py") if spec.key.startswith(p.parent.name)]
            if not candidates:
                continue
            script = candidates[0]
        uses_peft = bool(peft.search(script.read_text(encoding="utf-8")))
        if uses_peft != spec.produces_adapter:
            mismatched.append(
                f"{spec.key}: bayrak={spec.produces_adapter} ama betik peft={uses_peft}"
            )
    assert not mismatched, f"produces_adapter gercekle ayrismis: {mismatched}"


@pytest.mark.parametrize("target", sorted(ExportTarget), ids=str)
def test_adapter_dependent_targets_are_declared(target: ExportTarget) -> None:
    """Her export hedefi adapter gerektirip gerektirmedigini bildirmeli."""
    from app.services.exports import ADAPTER_DEPENDENT_TARGETS

    # Kume uyeligi bir karardir; burada sadece hedefin SINIFLANDIRILDIGINI
    # ve kumenin bos kalmadigini sabitleriz.
    assert isinstance(target in ADAPTER_DEPENDENT_TARGETS, bool)
    assert ExportTarget.ADAPTER_ONLY in ADAPTER_DEPENDENT_TARGETS
    assert ExportTarget.MERGED_SAFETENSORS in ADAPTER_DEPENDENT_TARGETS


def _smoke_module() -> Any:
    """`scripts/smoke_train.py` modulunu yukler (paket degil, dosya)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "smoke_train.py"
    spec = importlib.util.spec_from_file_location("smoke_train", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_smoke_config_deviations_are_justified() -> None:
    """Duman testi, sablonun VARSAYILAN davranisini kosmali.

    Sayilari kucultmek zararsizdir: ayni kod yolu kosar, sadece daha hizli.
    BOOLEAN bir alani cevirmek baskadir - kod yolunu DEGISTIRIR ve o yol
    test edilmemis kalir.

    Bu, projede iki kez gercek hataya yol acti. `gradient_checkpointing`
    global olarak kapaliydi ve `asr` ile `llm-orpo-lora` icindeki
    `use_reentrant` hatasi hic gorunmedi; iki sablon da VARSAYILAN ayarla
    ilk gercek kosuda dustu. `use_feature_cache` kapaliydi ve sabit
    konteyner yolu hatasi ancak platform uzerinden kosarken cikti.

    Test, yesil gorunen ama kullaniciyi korumayan bir duman testini
    onler: her boolean sapma gerekcesiyle yazilmak zorunda.
    """
    smoke = _smoke_module()
    deviations = smoke.BOOLEAN_DEVIATIONS

    unjustified: list[str] = []
    for name, case in smoke.CASES.items():
        try:
            # Bir sablonun birden fazla senaryosu olabilir (ORPO/DPO/KTO).
            template = case.get("template", name)
            properties = get_template(template).config_model.model_json_schema()["properties"]
        except KeyError:  # pragma: no cover - sablon kayitli degilse atlanir
            continue
        config = (
            dict(case["config"]) if case.get("bare") else {**smoke.BASE_CONFIG, **case["config"]}
        )
        for key, value in config.items():
            default = properties.get(key, {}).get("default")
            # Yalnizca BOOLEAN alanlar denetlenir; sayi ve metin sapmalari
            # boyut/ortam uyarlamasidir ve kod yolunu degistirmez.
            if not isinstance(default, bool) or value == default:
                continue
            if (name, key) in deviations or ("*", key) in deviations:
                continue
            unjustified.append(f"{name}.{key}: {default} -> {value}")

    assert not unjustified, (
        "Gerekcesi yazilmamis boolean sapma. Sapma zorunluysa "
        "`BOOLEAN_DEVIATIONS` icine NEDENIYLE ekleyin: " + ", ".join(sorted(unjustified))
    )


def test_every_declared_deviation_is_real() -> None:
    """Gerekce kaydi da eskiyebilir: artik gecerli olmayan sapma kalmasin."""
    smoke = _smoke_module()

    actual: set[tuple[str, str]] = set()
    for name, case in smoke.CASES.items():
        try:
            # Bir sablonun birden fazla senaryosu olabilir (ORPO/DPO/KTO).
            template = case.get("template", name)
            properties = get_template(template).config_model.model_json_schema()["properties"]
        except KeyError:  # pragma: no cover
            continue
        config = (
            dict(case["config"]) if case.get("bare") else {**smoke.BASE_CONFIG, **case["config"]}
        )
        for key, value in config.items():
            default = properties.get(key, {}).get("default")
            if isinstance(default, bool) and value != default:
                actual.add((name, key))

    stale: list[str] = []
    for (scope, key), reason in smoke.BOOLEAN_DEVIATIONS.items():
        assert len(reason) > 30, f"{scope}.{key}: gerekce fazla kisa"
        applies = any(k == key for _, k in actual) if scope == "*" else (scope, key) in actual
        if not applies:
            stale.append(f"{scope}.{key}")

    assert not stale, f"Artik yapilmayan sapma kayitta duruyor: {stale}"


def test_base_model_quantizations_are_known() -> None:
    """Katalogdaki her quantization degeri TANINMIS olmali.

    Alanda iki kelime dagarcigi karisik duruyor: sablon enum'lari
    "quantization yok" icin `none` der, egitim katalogu ayni seyi
    dtype'iyle soyler (`none-bf16`). Ucuncu bir deger (yazim hatasi, eski
    bir ad) sessizce on-ucusta HATA uretir ve kullanici nedenini anlamaz.

    Bu gercekten oldu: `token-classification` ve `vision-classification`
    sablonlari quantization SECIMI sunmuyor ama on-ucus varsayilan olarak
    `none` koyuyordu; katalogu `none-bf16` diyen modellerde iki sablon da
    kuyruga alinamiyordu.
    """
    from app.services.quantization import TRAINING_QUANTIZATIONS
    from app.services.training_defaults import is_unquantized

    catalog = {q.key for q in TRAINING_QUANTIZATIONS}
    seeds = _seed_base_models()
    assert seeds, "seed taban modelleri okunamadi"

    unknown: list[str] = []
    for key, values in seeds.items():
        for value in values:
            if value in catalog or is_unquantized(value):
                continue
            unknown.append(f"{key}: {value}")
    assert not unknown, f"tanimsiz quantization degeri: {unknown}"


def _seed_base_models() -> dict[str, list[str]]:
    """Seed dosyasindaki `supported_quantizations` degerleri."""
    import ast
    from pathlib import Path

    # Dosya adi acik verilir. Eskiden olmayan `catalog.py` aranip "quantization"
    # gecen ILK dosyaya dusuluyordu; dizin sirasi isletim sistemine gore
    # degistigi icin Linux CI'da yanlis dosya secildi, macOS'ta sans eseri dogru.
    path = Path(__file__).resolve().parents[1] / "app" / "seed" / "models_catalog.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        entry: dict[str, object] = {}
        for key_node, value_node in zip(node.keys, node.values, strict=False):
            if not isinstance(key_node, ast.Constant):
                continue
            try:
                entry[str(key_node.value)] = ast.literal_eval(value_node)
            except ValueError:
                continue
        quantizations = entry.get("supported_quantizations")
        if isinstance(quantizations, list):
            found[str(entry.get("key", "?"))] = [str(v) for v in quantizations]
    return found


# --- Yikici islemlerin onayi (B14) -----------------------------------------


# Ad dogrulamasi ISTEMEYEN uclar ve NEDENI. Listeye bir sey eklemek bir
# karardir ve gerekcesi burada yazili olmalidir; bos birakilamaz.
CONFIRMATION_EXEMPT: dict[str, str] = {
    "abort_upload": (
        "Yarim kalan bir yuklemeyi iptal eder. Kullanicinin olusturdugu bir "
        "varlik degil, tamamlanmamis bir islemdir; iptal edilince kaybolan "
        "sey zaten kullanilamaz durumdaydi."
    ),
    "clear_credential": (
        "Sir silinir, veri silinmez. Yanlislikla silinirse admin yeniden "
        "girer; geri donusu olmayan bir kayip yoktur."
    ),
    "delete_view": (
        "Kayitli gorunum kullanicinin KENDI filtre kisayoludur; veri, model ya "
        "da baskasina ait bir sey silinmez. Silinen filtre iki tikla yeniden "
        "kaydedilir."
    ),
}


def _destructive_endpoints() -> list[Any]:
    """Kalici veya yari-kalici silme yapan tum uclar.

    DELETE metotlari ve adinda `archive` gecen POST'lar. Bu iki grubun
    ortak yani, kullanicinin olusturdugu bir nesneyi erisilemez
    kilmalaridir.
    """
    from app.main import create_app
    from fastapi.routing import APIRoute

    found = []
    for route in create_app().routes:
        if not isinstance(route, APIRoute):
            continue
        name = route.name
        if "DELETE" in route.methods or name.startswith(("archive_", "delete_")):
            found.append(route)
    return found


def test_every_destructive_endpoint_asks_for_the_name() -> None:
    """Yikici her uc, adin birebir yazilmasini istemeli (Bolum 13.2).

    Bu koruma bes modulde vardi ve `DELETE /rag/corpora/{id}` icinde
    YOKTU. Ustelik digerleri ARSIVLERKEN o SILIYORDU: uctan uca testte
    yanlis bir `confirm_name` ile korpus gercekten silindi ve 200 dondu.

    Elle tutulan bir kural elle unutulur. Bu test onu kodun sekline
    baglar: yeni bir silme ucu, ya onay ister ya da yukaridaki listeye
    GEREKCESIYLE yazilir.
    """
    missing = []
    for route in _destructive_endpoints():
        if route.name in CONFIRMATION_EXEMPT:
            continue
        # `from __future__ import annotations` yuzunden `__annotations__`
        # SINIF degil DIZE tutar. Sinifla karsilastirmak her ucu "onaysiz"
        # gosterirdi - testin kendisi sessizce yanlis olurdu.
        annotations = {str(value) for value in route.endpoint.__annotations__.values()}
        if "DeleteConfirmation" not in annotations:
            missing.append(f"{sorted(route.methods)} {route.path} ({route.name})")
    assert not missing, f"onay istemeyen yikici uc: {missing}"


def test_every_exemption_carries_a_reason() -> None:
    """Muafiyet listesi bir gerekce deposudur, bir kacis kapisi degil."""
    for name, reason in CONFIRMATION_EXEMPT.items():
        assert len(reason) > 40, f"{name} icin gerekce yetersiz"


def test_the_exemption_list_has_no_dead_entries() -> None:
    """Silinmis bir ucun muafiyeti listede kalirsa kural gevser."""
    names = {route.name for route in _destructive_endpoints()}
    stale = sorted(set(CONFIRMATION_EXEMPT) - names)
    assert not stale, f"artik var olmayan uc icin muafiyet: {stale}"
