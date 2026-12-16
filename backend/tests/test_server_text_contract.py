"""Sunucu aciklamalarinin arayuz sozlesmesi: her kodun iki dilde metni var.

Sunucunun on-ucus sorunlari, yargic gecerlilik kontrolleri, donanim
profili notlari ve kapasite engelleri ASCII Turkce cumlelerdi; Ingilizce
arayuzde Turkce, Turkce arayuzde aksansiz gorunuyorlardi. Artik her
cumle kararli bir `code` ve cumleyi kurmaya yeten sayilari tasir; arayuz
metni `frontend/src/lib/serverText.ts` ile `<ad alani>.<kod>` anahtarindan
kurar.

Ikinci tur ayni sozlesmeyi su gruplara genisletir: is hata ozetleri
(`failure_text`; ozet koddan, konteyner ciktisi AYRI), datasheet ve model
beyani sorulari (soru anahtarindan), uyum dosyasi maddeleri ve ozetleri,
terfi kapisi gerekcesi, Hub yayin engelleri, API token kapsamlari ve
degerlendirme gosterim notu.

Bu dosya iki sapmayi yakalar:

  - sunucuya yeni bir kod eklenir ama ceviri eklenmez -> arayuz sessizce
    ASCII Turkce yedege duser (hata degil, ama bu dosyanin onledigi sey);
  - ceviri bir yer tutucu bekler ama sunucu o alani gondermez -> arayuz
    yarim cumle yerine yine yedege duser ve sayi hic gorunmez.

Kodlar ve alan adlari KAYNAKTAN (AST) ya da calisma zamani nesnelerinden
cikarilir; elle tutulan bir liste yoktur.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
I18N = ROOT / "frontend" / "src" / "i18n"
SERVICES = ROOT / "backend" / "app" / "services"
LOCALES = ("tr", "en")
PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")
# Arayuzun kendisinin doldurdugu yer tutucular: sunucudan gelmez.
CLIENT_FILLED = {"interpretation"}


# --------------------------------------------------------------------------
# i18n dosyasi: ad alani -> {anahtar: metin}
# --------------------------------------------------------------------------


def _unquote(raw: str) -> str:
    raw = raw.strip().rstrip(",")
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"`":
        return raw[1:-1]
    return raw


def _namespace(locale: str, name: str) -> dict[str, str]:
    """Kok duzeydeki `name: { ... }` blogunu duzlestirir (prettier bicimi)."""
    source = (I18N / f"{locale}.ts").read_text(encoding="utf-8")
    block = re.search(rf"\n  {name}: \{{\n(.*?)\n  \}},\n", source, re.S)
    assert block, f"{locale}.ts: kok duzeyde `{name}` ad alani yok"
    entries: dict[str, str] = {}
    lines = block.group(1).splitlines()
    prefix: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if re.match(r"^\s*(//|/\*|\*)", line):
            continue
        opened = re.match(r"^(\s+)(\w+): \{$", line)
        if opened:
            prefix.append(opened.group(2))
            continue
        if re.match(r"^\s+\},?$", line):
            prefix.pop()
            continue
        entry = re.match(r"^\s+(\w+):\s*(.*)$", line)
        if not entry:
            continue
        value = entry.group(2)
        if not value:
            value = lines[index]
            index += 1
        entries[".".join([*prefix, entry.group(1)])] = _unquote(value)
    return entries


def _placeholders(text: str) -> set[str]:
    return set(PLACEHOLDER.findall(text))


# --------------------------------------------------------------------------
# Kaynaktan kod ve alan cikarma
# --------------------------------------------------------------------------


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _function(tree: ast.AST, name: str) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name:
            return node
    raise AssertionError(f"`{name}` fonksiyonu bulunamadi")


def _constants(node: ast.AST | None) -> list[str]:
    """Bir ifadedeki sabit dizeler (`error.code or "x"` -> ["x"])."""
    if node is None:
        return []
    return [
        n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]


def _dict_keys(node: ast.AST | None) -> set[str] | None:
    """Sabit anahtarli sozluk literalinin anahtarlari; literal degilse None."""
    if not isinstance(node, ast.Dict):
        return None
    return {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}


def _calls(tree: ast.AST, callee: str) -> Iterator[ast.Call]:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name == callee:
            yield node


def _keyword(call: ast.Call, name: str) -> ast.AST | None:
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _raised_codes(tree: ast.AST) -> set[str]:
    """`raise XError(..., code="...")` kodlari."""
    codes: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            codes.update(_constants(_keyword(node.exc, "code")))
    return codes


def _assignments(scope: ast.AST) -> dict[str, ast.AST]:
    """Kapsamdaki `ad = <ifade>` atamalari (ayni ada son atama gecerli)."""
    found: dict[str, ast.AST] = {}
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                found[target.id] = node.value
    return found


def _param_keys(node: ast.AST | None, scope: ast.AST) -> set[str] | None:
    """Parametre sozlugunun anahtarlari; bir ada bagliysa atamasi izlenir."""
    if node is None:
        return set()
    if isinstance(node, ast.Name):
        node = _assignments(scope).get(node.id)
    return _dict_keys(node)


def _coded_items(tree: ast.AST) -> Iterator[tuple[str, set[str] | None]]:
    """`{"code": "...", "params": {...}}` bicimindeki sozluk literalleri."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        values = {
            key.value: value
            for key, value in zip(node.keys, node.values, strict=False)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        if "code" not in values:
            continue
        codes = _constants(values["code"])
        if len(codes) != 1:
            continue
        yield codes[0], _param_keys(values.get("params"), tree)


# --------------------------------------------------------------------------
# Sunucunun uretebildigi kodlar
# --------------------------------------------------------------------------


# On-ucus sorunu (`PreflightIssue`) ureten TUM moduller. Yeni bir modul
# sorun uretmeye baslarsa asagidaki kapsam testi onu buraya eklemeyi zorlar.
PREFLIGHT_SOURCES = (
    SERVICES / "training_jobs.py",
    SERVICES.parent / "compute" / "egress.py",
    # Egitim arka ucu (Hugging Face / Unsloth) karari (`Finding`).
    SERVICES / "training_backend.py",
    # Talimat koruma karisimi (instruction_mix_* kodlari).
    SERVICES / "instruction_mix.py",
)


def preflight_issues() -> dict[str, set[str] | None]:
    """On-ucus kodu -> `detail` literalinin anahtarlari (literal degilse None)."""
    issues: dict[str, set[str] | None] = {}
    for source in PREFLIGHT_SOURCES:
        tree = _tree(source)
        # Ag cikisi bulgulari (`EgressFinding`) on-ucusta ayni sorun olarak gosterilir.
        for callee in ("PreflightIssue", "EgressFinding", "Finding"):
            for call in _calls(tree, callee):
                keys = _dict_keys(_keyword(call, "detail"))
                if _keyword(call, "detail") is None:
                    keys = set()
                for code in _constants(_keyword(call, "code")):
                    issues[code] = keys
    return issues


def test_every_module_that_builds_preflight_issues_is_scanned() -> None:
    """`PreflightIssue(` kuran her modul kapsamda: yeni kodlar cevirisiz kalmasin."""
    app_root = SERVICES.parent
    builders = {
        path
        for path in app_root.rglob("*.py")
        if any(
            marker in path.read_text(encoding="utf-8")
            for marker in ("PreflightIssue(", "EgressFinding(")
        )
        and path.name != "training.py"  # sema tanimi (schemas/training.py)
    }
    assert builders <= set(PREFLIGHT_SOURCES), sorted(str(p) for p in builders)


def preflight_error_codes() -> set[str]:
    """On-ucusun yakalayip sorun olarak gosterdigi API hatalarinin kodlari.

    Kota (`_quota_issue`) ve "onceki versiyondan basla"
    (`resolve_init_from_version`, icinden `assert_weights_present`) hata
    firlatir; on-ucus onlari ayni kodla sorun olarak dondurur. Bu kodlarin
    metni `errors.*` ad alanindadir.
    """
    evaluation_tree = _tree(SERVICES / "evaluation.py")
    codes = _raised_codes(
        _function(_tree(SERVICES / "training_jobs.py"), "resolve_init_from_version")
    )
    codes |= _raised_codes(_function(evaluation_tree, "assert_weights_present"))
    codes |= _raised_codes(_function(evaluation_tree, "assert_has_weights"))
    codes |= _raised_codes(_function(_tree(SERVICES / "quotas.py"), "assert_within"))
    return codes


def judge_notes() -> dict[str, set[str] | None]:
    """Yargic kontrol/uyari kodu -> parametre anahtarlari."""
    evaluation_tree = _tree(SERVICES / "evaluation.py")
    validity = _function(evaluation_tree, "apply_judge_validity")
    notes: dict[str, set[str] | None] = {}
    for call in _calls(validity, "add"):
        # add(name, status, detail, code, params=None, parts=None)
        assert len(call.args) >= 4, f"kodsuz yargic kontrolu: satir {call.lineno}"
        code = _constants(call.args[3])
        assert len(code) == 1, f"yargic kontrol kodu sabit olmali: satir {call.lineno}"
        params = call.args[4] if len(call.args) > 4 else None
        notes[code[0]] = _param_keys(params, validity)
    for code, keys in _coded_items(validity):
        notes.setdefault(code, keys)
    judge_tree = _tree(SERVICES / "judge.py")
    for code, keys in _coded_items(judge_tree):
        notes[code] = keys
    for node in ast.walk(judge_tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if isinstance(key, ast.Constant) and key.value == "reason_code":
                    notes.update({code: set() for code in _constants(value)})
    return notes


def capacity_blockers() -> dict[str, set[str] | None]:
    tree = _tree(SERVICES / "capacity.py")
    blockers: dict[str, set[str] | None] = {}
    for call in _calls(tree, "Blocker"):
        detail = _keyword(call, "detail")
        keys = set() if detail is None else _dict_keys(detail)
        for code in _constants(_keyword(call, "code")):
            # Ayni kod iki yerde farkli alanlarla uretilebilir: kesisim
            # her iki yerde de gelen alanlardir.
            previous = blockers.get(code)
            blockers[code] = keys if previous is None or keys is None else previous & keys
    return blockers


def vram_suggestions() -> set[str]:
    tree = _function(_tree(SERVICES / "vram.py"), "build_suggestions")
    return {code for code, _keys in _coded_items(tree)}


def hardware_notes() -> dict[str, set[str]]:
    from app.services import hardware

    profiles = [
        *hardware.PROFILES,
        hardware.custom_profile(
            name="x",
            backend=hardware.ComputeBackend.CUDA,
            accelerator_memory_mb=8192,
            system_ram_mb=8192,
            cpu_cores=4,
        ),
        hardware.measured_profile(
            {"name": "NVIDIA GeForce RTX 4060", "backend": "cuda", "accelerator_memory_mb": 8188}
        ),
    ]
    notes: dict[str, set[str]] = {}
    for profile in profiles:
        if profile is None:
            continue
        for note in (*profile.notes, *profile.capabilities.notes):
            notes[note.code] = set(note.detail)
    for capabilities in hardware.CAPABILITIES.values():
        for note in capabilities.notes:
            notes[note.code] = set(note.detail)
    return notes


# --------------------------------------------------------------------------
# Testler
# --------------------------------------------------------------------------


def _assert_translated(
    namespace: str,
    produced: dict[str, set[str] | None],
    *,
    fallback_namespace: str | None = None,
) -> None:
    for locale in LOCALES:
        texts = _namespace(locale, namespace)
        fallback = _namespace(locale, fallback_namespace) if fallback_namespace else {}
        missing = sorted(code for code in produced if code not in texts and code not in fallback)
        assert not missing, f"{locale}: `{namespace}` cevirisi olmayan sunucu kodu: {missing}"

        # Cevirinin yer tutucusu sunucunun gonderdigi alanlardan dolmali;
        # dolmazsa arayuz sayiyi hic gostermeden yedek metne duser.
        unfilled: dict[str, list[str]] = {}
        for code, keys in produced.items():
            if keys is None or code not in texts:
                continue
            needed = _placeholders(texts[code]) - keys - CLIENT_FILLED
            for key, text in texts.items():
                if key.startswith(f"{code}_"):
                    needed |= _placeholders(text) - keys - CLIENT_FILLED
            if needed:
                unfilled[code] = sorted(needed)
        assert not unfilled, f"{locale}: `{namespace}` sunucunun gondermedigi alanlar: {unfilled}"


def test_the_parser_reads_the_translation_files() -> None:
    """Ayristirici bozulursa asagidaki testler bos kumeyle gecerdi."""
    for locale in LOCALES:
        preflight = _namespace(locale, "preflight")
        assert "{{used_percent}}" in preflight["disk_threshold_exceeded"]
        assert _namespace(locale, "judgeCheck")["kappa.iyi"]
        assert len(_namespace(locale, "errors")) > 100


def test_the_extractors_find_the_codes() -> None:
    """Cikaricilar bozulursa sozlesme bos kumeyle gecerdi."""
    assert {"vram_exceeded", "disk_threshold_exceeded", "queue_not_empty"} <= set(
        preflight_issues()
    )
    assert preflight_issues()["disk_threshold_exceeded"] == {"used_percent", "threshold_percent"}
    assert {"quota_exceeded", "init_from_mock_version", "checkpoint_deleted"} <= (
        preflight_error_codes()
    )
    assert {"parse_failures_high", "position_underpowered", "position_no_decision"} <= set(
        judge_notes()
    )
    assert "fp8_unsupported" in capacity_blockers()
    assert "reduce_seq_len" in vram_suggestions()
    assert {"fallback_assumed", "measured_profile", "cpu_slow"} <= set(hardware_notes())


def test_every_preflight_code_has_text_in_both_languages() -> None:
    produced: dict[str, set[str] | None] = dict(preflight_issues())
    # API hatasindan gelen sorunlarin alanlari hatanin kendi `detail`idir.
    produced.update(dict.fromkeys(preflight_error_codes()))
    _assert_translated("preflight", produced, fallback_namespace="errors")


def test_every_judge_note_has_text_in_both_languages() -> None:
    _assert_translated("judgeCheck", judge_notes())


def test_every_kappa_label_has_text_in_both_languages() -> None:
    """Kappa'nin sozel karsiligi ASCII Turkce gelir; arayuz etiketi cevirir."""
    from app.services import agreement

    labels = {agreement.interpret(value) for value in (None, -0.5, 0.1, 0.3, 0.5, 0.7, 0.95)}
    # Arayuzdeki kural (`serverText.kappaLabel`): bosluklar alt cizgiye.
    keys = {label: "kappa." + re.sub(r"\s+", "_", label.strip()) for label in labels}
    for locale in LOCALES:
        texts = _namespace(locale, "judgeCheck")
        missing = sorted(label for label, key in keys.items() if key not in texts)
        assert not missing, f"{locale}: cevirisi olmayan kappa etiketi: {missing}"


def test_every_capacity_blocker_has_text_in_both_languages() -> None:
    _assert_translated("capacityBlocker", capacity_blockers())


def test_every_vram_suggestion_has_text_in_both_languages() -> None:
    _assert_translated("vramSuggestion", {code: {"value"} for code in vram_suggestions()})


def test_every_hardware_note_has_text_in_both_languages() -> None:
    produced: dict[str, set[str] | None] = dict(hardware_notes())
    _assert_translated("hardwareNote", produced)


def test_vram_calibration_sentences_match_the_interface_derivation() -> None:
    """Kalibrasyon raporunun `reason`/`note` cumleleri kodsuzdur.

    Arayuz (`serverText.calibrationReason/Note`) cumleyi SECEN yapisal
    alanlardan (`estimated_mb`, `within_tolerance`, `direction`) kodu
    cikarir: iki neden (`no_estimate`, `peak_unmeasured`) ve uc not
    (`within_tolerance`, `under`, `over`). Sunucuya yeni bir dal eklenirse
    arayuzdeki turetme ve ceviri de guncellenmeli; bu test onu hatirlatir.
    """

    def results(node: ast.AST) -> list[str]:
        """Ifadenin DEGER olarak dondurebilecegi sabit cumleler."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, ast.IfExp):
            return results(node.body) + results(node.orelse)
        return []

    report = _function(_tree(SERVICES / "vram.py"), "calibration_report")
    sentences: dict[str, set[str]] = {"reason": set(), "note": set()}
    for node in ast.walk(report):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.slice, ast.Constant)
            and target.slice.value in sentences
        ):
            sentences[target.slice.value].update(results(node.value))
    assert len(sentences["reason"]) == 2, sentences["reason"]
    assert len(sentences["note"]) == 3, sentences["note"]
    for locale in LOCALES:
        texts = _namespace(locale, "vramCalibration")
        assert set(texts) == {"no_estimate", "peak_unmeasured", "within_tolerance", "under", "over"}


def test_profile_notes_and_note_items_stay_aligned() -> None:
    """`notes` (eski bicim) ile `note_items` ayni notlari ayni sirayla tasir."""
    from app.services import hardware

    for profile in hardware.PROFILES:
        payload: dict[str, Any] = profile.to_dict()
        assert payload["notes"] == [item["message"] for item in payload["note_items"]]
        assert all(item["code"] for item in payload["note_items"])


@pytest.mark.parametrize("locale", LOCALES)
def test_every_metric_definition_has_text(locale: str) -> None:
    from app.services import evidence

    codes = {evidence.spec_code(key) for key in evidence.METRIC_SPECS}
    codes |= {evidence.spec_code(f"{prefix}5") for prefix, _spec in evidence.PREFIX_SPECS}
    texts = _namespace(locale, "evidenceSpec")
    missing = sorted(code for code in codes if code not in texts)
    assert not missing, f"{locale}: cevirisi olmayan metrik tanimi: {missing}"


def test_the_frontend_rule_for_legacy_evidence_matches_the_server() -> None:
    """Kodu tasimayan eski kanit bloklari icin arayuz kodu anahtardan cikarir.

    Kural `serverText.evidenceSpecCode`'da tekrarlanir (`recall@5` ->
    `recall_at_k`); sunucudaki `spec_code` ile ayni sonucu vermeli.
    """
    from app.services import evidence

    source = (ROOT / "frontend" / "src" / "lib" / "serverText.ts").read_text(encoding="utf-8")
    assert "/^([a-z_]+)@/" in source and "_at_k" in source
    for prefix, _spec in evidence.PREFIX_SPECS:
        key = f"{prefix}10"
        legacy = re.match(r"^([a-z_]+)@", key)
        assert legacy is not None
        assert evidence.spec_code(key) == f"{legacy.group(1)}_at_k"


# --------------------------------------------------------------------------
# Is hata ozetleri (`failure_text`): egitim, degerlendirme, disa aktarim,
# retrieval. Kod okuma aninda yazicilarin cumlelerinden cikarilir; bir
# yazici yeni bir SABIT cumle yazarsa burada tanimli olmali, yoksa cumle
# "ham cikti" sanilir ve ozet isin genel koduna duser.
# --------------------------------------------------------------------------

APP = SERVICES.parent

# `error_message` yazan moduller. Yeni bir yazici eklenirse kapsam testi
# onu buraya eklemeyi zorlar.
FAILURE_WRITERS = (
    APP / "workers" / "runner.py",
    APP / "workers" / "evaluation_runner.py",
    APP / "workers" / "export_runner.py",
    APP / "workers" / "rag_runner.py",
    SERVICES / "orphan.py",
    SERVICES / "evaluation.py",
    SERVICES / "rag.py",
    SERVICES / "training_jobs.py",
    SERVICES / "events.py",
    APP / "workers" / "supervision.py",
    APP / "workers" / "inference_runner.py",
    APP / "workers" / "inference_benchmark.py",
    APP / "workers" / "instruction_probe.py",
)
# Yeni cumle YAZMAYAN, yalnizca kayitli mesajdan host yolunu silen yanit
# katmani (`scrub_host_paths`).
MESSAGE_SCRUBBERS = (APP / "api" / "v1" / "exports.py",)
# Saglayicilar: `RunOutcome(error_message=...)`.
PROVIDERS = tuple(sorted((APP / "compute").glob("*.py")))
# Mesaji kuran yardimcilar: dondurdukleri sabitler de yazilan cumledir.
MESSAGE_BUILDERS = {"failure_message", "export_failure_message", "_failure_detail"}


def _render(node: ast.AST) -> list[str]:
    """Yazilan metnin ornek hali; yer tutucular "7" olur.

    Baska bir mesajla BASLAYAN f-string (`f"{onceki} ..."`) yeni bir cumle
    degil, var olanlarin birlesimidir; atlanir (birlesimler davranis
    testlerinde, `test_failure_text.py`).
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        if node.values and isinstance(node.values[0], ast.FormattedValue):
            return []
        return [
            "".join(
                str(part.value) if isinstance(part, ast.Constant) else "7" for part in node.values
            )
        ]
    if isinstance(node, ast.BoolOp):
        return [text for value in node.values for text in _render(value)]
    if isinstance(node, ast.IfExp):
        return _render(node.body) + _render(node.orelse)
    if isinstance(node, ast.Subscript) and not isinstance(node.value, ast.Name):
        return _render(node.value)  # f"..."[:4000]
    return []


def _message_arg(
    call: ast.Call, definition: ast.FunctionDef | ast.AsyncFunctionDef
) -> ast.AST | None:
    names = [arg.arg for arg in definition.args.args]
    index = names.index("message")
    return _keyword(call, "message") or (call.args[index] if len(call.args) > index else None)


def _written_values(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    definitions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> list[ast.AST]:
    values: list[ast.AST] = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Attribute) and target.attr == "error_message"
            for target in node.targets
        ):
            values.append(node.value)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            keyword = _keyword(node, "error_message")
            if name == "RunOutcome" and keyword is not None:
                values.append(keyword)
            elif name in {"_fail", "_finalize_failure"} and name in definitions:
                argument = _message_arg(node, definitions[name])
                if argument is not None:
                    values.append(argument)
        elif (
            isinstance(node, ast.Return)
            and function.name in MESSAGE_BUILDERS
            and node.value is not None
        ):
            values.append(node.value)
    return values


def failure_writer_sentences() -> list[tuple[str, str]]:
    """Yazicilarin `error_message`e yazdigi sabit cumleler: (yer, ornek metin)."""
    found: list[tuple[str, str]] = []
    for path in (*FAILURE_WRITERS, *PROVIDERS):
        tree = _tree(path)
        functions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        ]
        definitions = {function.name: function for function in functions}
        for function in functions:
            scope = _assignments(function)
            for value in _written_values(function, definitions):
                # `x = f"..."; job.error_message = x[:4000]`: ad izlenir.
                inner = value.value if isinstance(value, ast.Subscript) else value
                if isinstance(inner, ast.Name) and inner.id in scope:
                    value = scope[inner.id]
                for text in _render(value):
                    found.append((f"{path.name}:{getattr(value, 'lineno', '?')}", text))
    return found


def test_every_module_that_writes_error_messages_is_scanned() -> None:
    writers = {
        path
        for path in APP.rglob("*.py")
        if re.search(r"\.error_message = ", path.read_text(encoding="utf-8"))
    }
    unknown = writers - set(FAILURE_WRITERS) - set(MESSAGE_SCRUBBERS)
    assert not unknown, sorted(str(path) for path in unknown)


def test_the_writer_scan_finds_the_sentences() -> None:
    """Tarayici bozulursa asagidaki test bos listeyle gecerdi."""
    texts = {text for _where, text in failure_writer_sentences()}
    assert {
        "Kuyruktayken iptal edildi.",
        "Degerlendirme basarisiz oldu.",
        "Egitim basarisiz oldu.",
        "Disa aktarim basarisiz oldu.",
        "Process bulunamadi.",
        "Egitim sureci sinyal 7 ile sonlandi.",
    } <= texts
    assert any(text.startswith("Egitim konteyneri baslatilamadi: ") for text in texts)
    assert any(text.startswith("Egitim tamamlandi ancak son-islem") for text in texts)
    assert any(text.startswith("Worker heartbeat") for text in texts)


def test_every_fixed_failure_sentence_is_recognized() -> None:
    from app.services import failure_text

    unrecognized = sorted(
        (where, text)
        for where, text in failure_writer_sentences()
        if failure_text.recognize(text) is None
    )
    assert not unrecognized, f"failure_text'te tanimli olmayan hata cumlesi: {unrecognized}"


def test_provider_and_export_sentences_are_recognized_live() -> None:
    """Saglayici sozlesmesi, iptal ayrintisi ve export cumleleri (canli nesneler)."""
    from types import SimpleNamespace

    from app.compute import local_docker, local_process
    from app.compute.base import EXIT_CODE_TO_ERROR
    from app.services import failure_text
    from app.workers import export_runner

    messages = [message for _code, message in EXIT_CODE_TO_ERROR.values()]
    messages += list(export_runner.EXPORT_ERROR_MESSAGES.values())
    for cancelled, forced, exit_code in (
        (False, False, -9),
        (True, True, -9),
        (True, False, -15),
        (True, False, 1),
    ):
        run = SimpleNamespace(
            process=SimpleNamespace(pid=1),
            cancelled=cancelled,
            force_killed=forced,
            grace_seconds=30,
        )
        outcome = local_process.outcome_for_exit(run, exit_code)  # type: ignore[arg-type]
        assert outcome.error_message
        messages.append(outcome.error_message)
    for exit_code in (137, 143, 1):
        cancelled = local_docker.cancelled_outcome(exit_code, grace_seconds=120, detail={})
        assert cancelled is not None and cancelled.error_message
        messages.append(cancelled.error_message)
    unrecognized = [text for text in messages if failure_text.recognize(text) is None]
    assert not unrecognized, unrecognized


def test_rag_stages_and_exit_reasons_match_the_runner() -> None:
    from app.services import failure_text
    from app.workers import rag_runner

    reasons = {value: key for key, value in rag_runner._EXIT_REASONS.items()}
    assert reasons == failure_text.RAG_EXIT_REASONS
    purposes: set[str] = set()
    for call in _calls(_tree(APP / "workers" / "rag_runner.py"), "_run_rag_container"):
        purpose = _keyword(call, "purpose")
        if isinstance(purpose, ast.Constant):
            purposes.add(purpose.value)
    assert purposes, "rag_runner'da `purpose=` bulunamadi"
    assert purposes <= set(failure_text.RAG_STAGES), purposes - set(failure_text.RAG_STAGES)


def test_every_failure_summary_has_text_in_both_languages() -> None:
    from app.services import failure_text

    _assert_translated("jobFailure", dict(failure_text.produced_codes()))
    for locale in LOCALES:
        texts = _namespace(locale, "jobFailure")
        missing = sorted(
            f"rag_{stage}_exit_{reason}"
            for stage in failure_text.RAG_STAGES.values()
            for reason in failure_text.RAG_EXIT_REASONS.values()
            if f"rag_{stage}_exit_{reason}" not in texts
        )
        assert not missing, f"{locale}: {missing}"


# --------------------------------------------------------------------------
# Beyan formlari (datasheet, model beyanlari), uyum dosyasi, terfi kapisi
# --------------------------------------------------------------------------


def test_every_question_and_section_has_text_in_both_languages() -> None:
    """Soru metni soru ANAHTARINDAN kurulur (`questionText.<form>.<anahtar>`)."""
    from app.services import datasheet, dossier

    forms = {"datasheet": datasheet.QUESTIONS, "declarations": dossier.DECLARATION_QUESTIONS}
    groups = {"datasheet": "datasheetQuestions", "declarations": "declarationQuestions"}
    for locale in LOCALES:
        texts = _namespace(locale, "questionText")
        gaps = _namespace(locale, "models")
        missing: list[str] = []
        for form, questions in forms.items():
            for question in questions:
                for key in (f"{form}.{question.key}", f"sections.{question.section.key}"):
                    if key not in texts:
                        missing.append(key)
                # Terfi kapisi ve uyum dosyasinin eksik listesi sorunun kisa adini yazar.
                if f"gateGaps.{groups[form]}.{question.key}" not in gaps:
                    missing.append(f"models.gateGaps.{groups[form]}.{question.key}")
        assert not missing, f"{locale}: cevirisi olmayan soru/bolum: {missing}"


def _dossier_key(value: str) -> str:
    """Arayuzdeki kural (`serverText.dossierKey`): `2c-bias` -> `2c_bias`."""
    return re.sub(r"[^A-Za-z0-9]+", "_", value).lower()


def test_every_annex_item_and_nist_row_has_text_in_both_languages() -> None:
    from app.services import dossier

    source = (ROOT / "frontend" / "src" / "lib" / "serverText.ts").read_text(encoding="utf-8")
    assert "/[^A-Za-z0-9]+/g, '_'" in source and "toLowerCase()" in source
    for locale in LOCALES:
        texts = _namespace(locale, "dossierText")
        needed = {"disclaimer"}
        for item in dossier.ITEMS:
            needed |= {f"title_{_dossier_key(item.id)}", f"requirement_{_dossier_key(item.id)}"}
        for entry in dossier.NIST_MAP:
            needed.add(f"topic_{_dossier_key(entry['subcategory'])}")
            if entry.get("out_of_scope"):
                needed.add(f"note_{_dossier_key(entry['subcategory'])}")
        assert not sorted(needed - set(texts)), f"{locale}: {sorted(needed - set(texts))}"


def _part_keys(call: ast.Call, scope: ast.AST) -> set[str] | None:
    """`_part("kod", a=..., **degerler)` cagrisinin parametre adlari (`variant` haric)."""
    keys: set[str] = set()
    for keyword in call.keywords:
        if keyword.arg is None:
            spread = _param_keys(keyword.value, scope)
            if spread is None:
                return None
            keys |= spread
        elif keyword.arg != "variant":
            keys.add(keyword.arg)
    return keys


def _coded_calls(scope: ast.AST, callee: str) -> dict[str, set[str] | None]:
    """`callee("kod", ...)` cagrilari -> parametre adlari (ayni kod: kesisim)."""
    produced: dict[str, set[str] | None] = {}
    for call in _calls(scope, callee):
        codes = _constants(call.args[0]) if call.args else []
        assert len(codes) == 1, f"`{callee}` kodu sabit olmali: satir {call.lineno}"
        keys = _part_keys(call, scope)
        previous = produced.get(codes[0], keys)
        produced[codes[0]] = keys if previous is None or keys is None else previous & keys
    return produced


def dossier_summary_parts() -> dict[str, set[str] | None]:
    return _coded_calls(_function(_tree(SERVICES / "dossier.py"), "build"), "_part")


def promote_gate_reasons() -> dict[str, set[str] | None]:
    tree = _tree(SERVICES / "registry.py")
    reasons: dict[str, set[str] | None] = {}
    for name in ("evaluate_promote_gate", "_evaluate_gold_gate"):
        reasons.update(_coded_calls(_function(tree, name), "_reason"))
    return reasons


def test_the_dossier_and_gate_extractors_find_the_codes() -> None:
    parts = dossier_summary_parts()
    assert {"licenses", "red_teaming_out_of_scope", "energy_reason", "architecture"} <= set(parts)
    assert parts["licenses"] == {"base_license", "data_license"}
    reasons = promote_gate_reasons()
    assert reasons["better"] == {"metric", "candidate", "incumbent"}
    assert reasons["dossier_incomplete"] == {"missing_items"}


def test_every_dossier_item_carries_coded_summary_parts() -> None:
    """Her `_item(...)` `parts=` verir; beyan (insanin metni) bilincli olarak None."""
    build = _function(_tree(SERVICES / "dossier.py"), "build")
    without = [call.lineno for call in _calls(build, "_item") if _keyword(call, "parts") is None]
    assert not without, f"kodlu ozeti olmayan madde: satir {without}"


def test_every_dossier_summary_has_text_in_both_languages() -> None:
    from app.services import dossier

    _assert_translated("dossierSummary", dossier_summary_parts())
    for locale in LOCALES:
        texts = _namespace(locale, "dossierSummary")
        variants = {f"energy_reason_{reason}" for reason in dossier.ENERGY_REASONS}
        variants |= {"architecture_adapter", "architecture_full"}
        assert not sorted(variants - set(texts)), f"{locale}: {sorted(variants - set(texts))}"


def test_every_gate_result_carries_reason_parts() -> None:
    """`reason` yazan her yer `reason_parts` da yazar (yeni dal cevirisiz kalmasin)."""
    tree = _tree(SERVICES / "registry.py")
    missing: list[int] = []
    for call in _calls(tree, "PromoteGateResult"):
        if _keyword(call, "reason") is not None and _keyword(call, "reason_parts") is None:
            missing.append(call.lineno)
    for node in ast.walk(_function(tree, "evaluate_promote_gate")):
        keys = _dict_keys(node)
        if keys and "reason" in keys and "reason_parts" not in keys:
            missing.append(getattr(node, "lineno", 0))
    assert not missing, f"reason_parts olmayan kapi sonucu: satir {missing}"


def test_every_gate_reason_has_text_in_both_languages() -> None:
    _assert_translated("promoteGate", promote_gate_reasons())
    for locale in LOCALES:
        assert "dossier_incomplete_also" in _namespace(locale, "promoteGate")


# --------------------------------------------------------------------------
# Hub yayin engelleri, API token kapsamlari, degerlendirme gosterim notu
# --------------------------------------------------------------------------


def hub_blockers() -> dict[str, set[str] | None]:
    blockers: dict[str, set[str] | None] = {}
    for call in _calls(_tree(SERVICES / "hub_publish.py"), "PublishBlocker"):
        detail = _keyword(call, "detail")
        keys = set() if detail is None else _dict_keys(detail)
        for code in _constants(_keyword(call, "code")):
            previous = blockers.get(code)
            blockers[code] = keys if previous is None or keys is None else previous & keys
    return blockers


def test_every_hub_blocker_has_text_in_both_languages() -> None:
    blockers = hub_blockers()
    assert {"dossier_incomplete", "version_not_validated", "hf_publish_token_missing"} <= set(
        blockers
    )
    assert blockers["version_not_validated"] == {"status"}
    _assert_translated("hubBlocker", blockers)


def test_every_token_scope_has_text_in_both_languages() -> None:
    """Kapsam anahtari (`datasets:write`) arayuzde `datasets_write` olarak aranir."""
    from app.services import api_tokens

    source = (ROOT / "frontend" / "src" / "lib" / "serverText.ts").read_text(encoding="utf-8")
    assert "scope.key.replace(/[^A-Za-z0-9]+/g, '_')" in source
    keys = {re.sub(r"[^A-Za-z0-9]+", "_", scope) for scope in api_tokens.SCOPES}
    for locale in LOCALES:
        missing = sorted(keys - set(_namespace(locale, "tokenScope")))
        assert not missing, f"{locale}: cevirisi olmayan token kapsami: {missing}"


def test_every_display_policy_note_has_a_code_and_text() -> None:
    """Gosterim notu saklanir; kodu olmayan eski sonucta arayuz kodu birincil
    metrikten cikarir (`serverText.displayPolicyNote`). Iki kural ayni kalmali."""
    source = (ROOT / "frontend" / "src" / "lib" / "serverText.ts").read_text(encoding="utf-8")
    policies: dict[str, str] = {}
    for node in ast.walk(_tree(SERVICES / "evaluation.py")):
        keys = _dict_keys(node)
        if not keys or not {"note", "primary_metric"} <= keys:
            continue
        assert isinstance(node, ast.Dict)
        values = {
            key.value: value
            for key, value in zip(node.keys, node.values, strict=False)
            if isinstance(key, ast.Constant)
        }
        assert "code" in values, f"kodsuz gosterim notu: satir {node.lineno}"
        code = _constants(values["code"])
        metric = _constants(values["primary_metric"])
        assert len(code) == len(metric) == 1
        policies[code[0]] = metric[0]
    assert policies == {"cybersecurity": "pr_auc", "health": "recall"}, policies
    for code, metric in policies.items():
        assert f"{metric}: '{code}'" in source, f"eski sonuc kurali eksik: {metric} -> {code}"
    _assert_translated("displayPolicy", {code: set() for code in policies})


def test_every_run_preview_text_has_text_in_both_languages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Egitim onizlemesi: ag kurali, ortam degiskeni notlari, notlar ve cikis
    kodlari. Kodlar her ayar birlesiminde calisma zamaninda toplanir."""
    from app.core.config import settings
    from app.services import run_preview

    produced: dict[str, set[str] | None] = {}
    for allow in (True, False):
        for provider in ("local-docker", "local-process"):
            for mode in ("scoped", "root"):
                monkeypatch.setattr(settings, "allow_training_egress", allow)
                monkeypatch.setattr(settings, "compute_provider", provider)
                monkeypatch.setattr(settings, "s3_credential_mode", mode)
                network = run_preview.network_summary()
                produced[network["code"]] = set(network["detail"])
                for configured in (True, False):
                    for entry in run_preview.container_environment(hf_token_configured=configured):
                        if "note" in entry:
                            assert entry.get("note_code"), f"kodsuz not: {entry['name']}"
                            produced[entry["note_code"]] = set()
    produced.update({code: set() for code, _ in run_preview.PREVIEW_NOTES})
    produced.update({f"exit_{code}": set() for code in run_preview.EXIT_CODES})
    assert {"egress_open", "egress_isolated", "egress_not_enforced", "hf_offline"} <= set(produced)
    _assert_translated("runPreviewText", produced)


def test_every_hub_publish_config_error_has_text_in_both_languages() -> None:
    """Yayin ayari hatalari (`PublishConfigError`) API hatasi olarak `errors.<kod>`."""
    produced: dict[str, set[str] | None] = {}
    for call in _calls(_tree(SERVICES / "hub_publish.py"), "PublishConfigError"):
        detail = _keyword(call, "detail")
        keys = set() if detail is None else _dict_keys(detail)
        for code in _constants(_keyword(call, "code")):
            produced[code] = keys
    assert {
        "hub_repo_id_empty",
        "hub_repo_id_format",
        "hub_repo_id_slashes",
        "hub_repo_id_chars",
        "hub_source_invalid",
        "hub_source_not_ready",
    } == set(produced)
    _assert_translated("errors", produced)


def test_every_credential_check_has_text_in_both_languages() -> None:
    """Sina sonucunun metni arayuzde kurulur; her kod iki dilde, yer tutucular ayrintidan."""
    from app.services.credential_checks import CHECKS

    assert {"hf_authenticated", "hf_gated_denied", "kaggle_invalid"} <= set(CHECKS)
    _assert_translated("credentialCheck", {code: set(keys) for code, keys in CHECKS.items()})
