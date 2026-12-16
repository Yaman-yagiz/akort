"""Retrieval indeksleme konteyneri (ADR-0012).

Neden ayri bir konteyner: API ve worker'lar ayni 1.4 GB'lik image'i
paylasir. `sentence-transformers` + `torch` eklemek onu ~4 GB'a cikarirdi
ve her dagitimda odenirdi. Gomme uretimi de egitim gibi agir bir hesap
isidir; platformun geri kalaniyla ayni yoldan gider.

Iki kipi vardir:

  `embed`  : /workspace/data/chunks.jsonl -> output/embeddings.jsonl
             ({"ordinal": int, "text": str}) -> ({"ordinal": int, "vector": [...]})
  `rerank` : /workspace/data/pairs.jsonl  -> output/scores.jsonl
             ({"id": int, "query": str, "document": str}) -> ({"id": int, "score": float})

Her iki kipte de /workspace/output/meta.json yazilir.

`embed` kipinde iki olcum bilgisi meta.json'a yazilir; ikisi de indeks
kaydina islenir ki sonraki okuyucu vektorlerin NASIL uretildigini bilsin:

  - Onek politikasi: e5 ailesi belgeler icin "passage: ", sorgular icin
    "query: " oneki ister (modelin egitildigi bicim). Onceki surum hicbir
    onek eklemiyordu ve e5 modellerini oldugundan kotu olcuyordu
    (e5-base recall@10 0.888 -> onekle 0.912; BUG-rag-7). Konfigurasyon
    `text_role` (passage | query) ve `prefix_policy` (auto | none | e5).
  - Kesme: modelin `max_seq_length`'ini asan metinler SESSIZCE kesilir.
    MiniLM (128 token) 4000 karakterlik parcalarin %79'unu kesiyordu ve
    bunu hicbir yer soylemiyordu. Kesilen metin sayisi modelin kendi
    tokenizer'iyla sayilir.

Cikis kodlari egitim konteyneriyle ayni sozlesmeye uyar:
0 basari, 1 genel hata, 2 bellek yetersiz, 3 iptal.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import (
    DATA_DIR,
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_OOM,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    WORKSPACE,
    Reporter,
    ReporterConfig,
    is_oom_error,
    load_config,
    set_seed,
)

BATCH = 64

# --- Onek politikasi ---------------------------------------------------------

TEXT_ROLES = ("passage", "query")

# Model ailesine gore metne eklenen onek. Yalnizca bicimi KESIN bilinen
# aileler listelenir; digerleri oneksiz kalir (onceki davranis).
PREFIX_POLICIES: dict[str, dict[str, str]] = {
    "none": {"passage": "", "query": ""},
    # intfloat/e5-*, intfloat/multilingual-e5-*: model kartinda zorunlu.
    "e5": {"passage": "passage: ", "query": "query: "},
}

_E5_NAME = re.compile(r"(?:^|[-_.])e5(?:$|[-_.])")


def resolve_prefix_policy(model_ref: str) -> str:
    """Model referansindan onek politikasini cikarir.

    Depo adinin (veya yerel yolun son parcasinin) "e5" parcasi tasimasi
    e5 ailesi demektir: "intfloat/multilingual-e5-small", "intfloat/e5-base-v2".
    "-instruct" surumleri ayri bir bicim ister (sorgu "Instruct: ...\\nQuery: ",
    belge oneksiz); o bicim gorev tanimi gerektirdigi icin burada uydurulmaz
    ve oneksiz kalir.
    """
    name = model_ref.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()
    if "instruct" in name:
        return "none"
    if _E5_NAME.search(name):
        return "e5"
    return "none"


def prefix_for(policy: str, role: str) -> str:
    """Politika ve metin rolu icin eklenecek onek; bilinmeyen deger hatadir."""
    if policy not in PREFIX_POLICIES:
        raise ValueError(f"Bilinmeyen onek politikasi: {policy!r}")
    if role not in TEXT_ROLES:
        raise ValueError(f"Bilinmeyen metin rolu: {role!r}")
    return PREFIX_POLICIES[policy][role]


# --- Kesme olcumu ------------------------------------------------------------


def count_tokens(tokenizer: Callable[..., Any], texts: Sequence[str]) -> list[int]:
    """Her metnin modelin KENDI tokenizer'iyla, kesmeden, token sayisi.

    Ozel token'lar (CLS/SEP) dahildir; `max_seq_length` de onlari sayar.
    """
    encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False, verbose=False)
    return [len(ids) for ids in encoded["input_ids"]]


def truncation_stats(token_counts: Sequence[int], max_seq_length: int | None) -> dict[str, Any]:
    """Kac metin modelin azami dizi uzunlugunu asiyor ve ne kadari goruluyor.

    `seen_fraction_mean`: metin basina modelin gordugu token orani
    (`min(1, max_seq_length / token_sayisi)`) ortalamasi.
    """
    counts = [int(n) for n in token_counts]
    if not max_seq_length or not counts:
        return {
            "max_seq_length": int(max_seq_length) if max_seq_length else None,
            "text_count": len(counts),
            "truncated_count": None,
            "truncated_ratio": None,
            "token_count_max": max(counts) if counts else None,
            "seen_fraction_mean": None,
        }
    limit = int(max_seq_length)
    truncated = sum(1 for n in counts if n > limit)
    return {
        "max_seq_length": limit,
        "text_count": len(counts),
        "truncated_count": truncated,
        "truncated_ratio": round(truncated / len(counts), 4),
        "token_count_max": max(counts),
        "seen_fraction_mean": round(
            sum(min(1.0, limit / n) if n else 1.0 for n in counts) / len(counts), 4
        ),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assert_hub_reference(model_ref: str, source: str) -> None:
    """Hub kaynakli referans YEREL bir yola cozulmemeli (derinlemesine savunma).

    `SentenceTransformer`/`CrossEncoder` verilen dizeyi once yerel yol olarak
    dener: `org/name` bicimindeki bir dize (ornegin `volumes/workspaces`)
    calisma dizininde varsa dizin olarak yuklenir. API bicimi denetler ama
    dosya sistemini goremez; son karar yuklemeyi yapan surecte verilir.
    Katalogdaki yerel yol (`source="catalog"`, yonetici tanimlar) muaftir.
    """
    if source == "catalog":
        return
    expanded = os.path.expanduser(model_ref)
    if os.path.isabs(expanded) or os.path.exists(expanded):
        raise ValueError(
            f"Model referansi yerel bir yola cozuluyor ({model_ref!r}); hub kaynakli "
            "referanslar yalnizca Hugging Face deposundan yuklenir."
        )


def resolve_model_reference(model_ref: str, source: str, *, workspace: Path = WORKSPACE) -> str:
    """Yuklenecek model referansini dondurur; kaynagina gore denetler.

    `model-version`: platformun urettigi ince ayarli model. Worker agirliklari
    calisma alaninin icine indirir ve GORELI dizin adini verir; yalnizca
    calisma alani icindeki mevcut bir dizin kabul edilir (mutlak yol, `..`
    ile disari cikma reddedilir). Diger kaynaklar icin `assert_hub_reference`.
    """
    if source == "model-version":
        root = workspace.resolve()
        candidate = (workspace / model_ref).resolve()
        if os.path.isabs(model_ref) or not candidate.is_relative_to(root):
            raise ValueError(
                f"Model versiyonu referansi calisma alaninin disini gosteriyor ({model_ref!r})."
            )
        if not candidate.is_dir():
            raise ValueError(f"Model versiyonu agirliklari bulunamadi ({model_ref!r}).")
        return str(candidate)
    assert_hub_reference(model_ref, source)
    return model_ref


def device_name(model: Any) -> str:
    """Modelin calistigi cihaz (`cuda:0` -> `cuda`); meta.json'a yazilir."""
    return str(getattr(model, "device", "cpu")).split(":", 1)[0]


def main() -> int:
    spec = load_config()
    config = spec.get("config") or {}
    reporter = Reporter(ReporterConfig(artifact_prefix=spec.get("artifact_prefix", "")))
    reporter.stage("loading_model")

    try:
        set_seed(int(config.get("seed", 42)))

        requested_ref = str(spec["model_ref"])
        mode = str(spec.get("mode", "embed"))
        try:
            model_ref = resolve_model_reference(
                requested_ref, str(config.get("model_source", "hub"))
            )
        except ValueError as exc:
            reporter.error("config_error", {"message": str(exc)})
            return EXIT_ERROR
        if mode not in {"embed", "rerank"}:
            reporter.error("config_error", {"message": f"Bilinmeyen kip: {mode}"})
            return EXIT_ERROR

        normalize = bool(config.get("normalize", True))
        batch_size = int(config.get("batch_size", BATCH))
        token = os.environ.get("HF_TOKEN") or None
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        reporter.stage("training")  # sozlesmede "calisiyor" anlamina gelen asama

        if mode == "rerank":
            pairs = _read_jsonl(DATA_DIR / "pairs.jsonl")
            if not pairs:
                reporter.error("data_error", {"message": "Cift dosyasi bos."})
                return EXIT_ERROR
            reporter.log(f"{len(pairs)} cift yeniden siralaniyor, model: {model_ref}")

            from sentence_transformers import CrossEncoder

            # `CrossEncoder.__init__` `token` diye bir parametre KABUL
            # ETMEZ (sentence-transformers 3.x). Kardes sinif
            # `SentenceTransformer` eder - bu fark gozden kacmis ve
            # reranker yolu hic calismamisti (TypeError).
            # Kimlik dogrulama alt modellere `automodel_args` ve
            # `tokenizer_args` uzerinden gecirilir.
            auth = {"token": token} if token else {}
            cross = CrossEncoder(model_ref, automodel_args=auth, tokenizer_args=auth)
            device = device_name(cross)
            reporter.log(f"cihaz: {device}")
            written = 0
            with (OUTPUT_DIR / "scores.jsonl").open("w", encoding="utf-8") as handle:
                for start in range(0, len(pairs), batch_size):
                    if reporter.should_stop():
                        return EXIT_CANCELLED
                    window = pairs[start : start + batch_size]
                    scores = cross.predict(
                        [(str(p["query"]), str(p["document"])) for p in window],
                        show_progress_bar=False,
                    )
                    for item, score in zip(window, scores, strict=True):
                        handle.write(
                            json.dumps({"id": int(item["id"]), "score": float(score)}) + "\n"
                        )
                    written += len(window)
                    reporter.progress(step=written, epoch=0.0, total_steps=len(pairs))

            (OUTPUT_DIR / "meta.json").write_text(
                json.dumps(
                    {
                        "model_ref": requested_ref,
                        "mode": "rerank",
                        "count": written,
                        "device": device,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            reporter.stage("done")
            reporter.log(f"{written} skor yazildi.")
            return EXIT_SUCCESS

        chunks = _read_jsonl(DATA_DIR / "chunks.jsonl")
        if not chunks:
            reporter.error("data_error", {"message": "Parca dosyasi bos."})
            return EXIT_ERROR
        reporter.log(f"{len(chunks)} parca, model: {model_ref}")

        text_role = str(config.get("text_role", "passage"))
        requested_policy = str(config.get("prefix_policy", "auto"))
        # Ince ayarli versiyonda dizin adi model ailesini soylemez; politika
        # taban modelin adindan cikarilir (worker `prefix_model_ref` verir).
        policy_source = str(config.get("prefix_model_ref") or model_ref)
        policy = (
            resolve_prefix_policy(policy_source) if requested_policy == "auto" else requested_policy
        )
        text_prefix = prefix_for(policy, text_role)
        reporter.log(f"onek politikasi: {policy} ({text_role}: {text_prefix!r})")
        texts = [f"{text_prefix}{item['text']}" for item in chunks]

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_ref, token=token)
        dimensions = int(model.get_sentence_embedding_dimension())
        device = device_name(model)
        reporter.log(f"gomme boyutu: {dimensions}, cihaz: {device}")

        # Kesme, gommeden ONCE ve gommeye giden metnin (onek dahil) kendisi
        # uzerinde sayilir. Sayilamazsa (tokenizer'i olmayan model) None
        # yazilir: "kesme yok" demek uydurma olurdu.
        max_seq_length = getattr(model, "max_seq_length", None)
        try:
            counts = count_tokens(model.tokenizer, texts)
            truncation = truncation_stats(counts, max_seq_length)
        except Exception as exc:
            reporter.log(f"token sayilamadi: {type(exc).__name__}: {exc}", level="WARNING")
            truncation = truncation_stats([], max_seq_length)
        if truncation["truncated_count"]:
            reporter.log(
                f"{truncation['truncated_count']}/{truncation['text_count']} metin modelin "
                f"azami uzunlugunu ({truncation['max_seq_length']} token) asiyor ve KESILIYOR; "
                f"metnin ortalama %{round(100 * truncation['seen_fraction_mean'])}'i goruluyor.",
                level="WARNING",
            )
        else:
            reporter.log(f"kesme: {truncation}")

        written = 0
        with (OUTPUT_DIR / "embeddings.jsonl").open("w", encoding="utf-8") as handle:
            for start in range(0, len(chunks), batch_size):
                if reporter.should_stop():
                    reporter.log("iptal istendi; kismi cikti korunuyor.")
                    return EXIT_CANCELLED

                window = chunks[start : start + batch_size]
                vectors = model.encode(
                    texts[start : start + batch_size],
                    batch_size=batch_size,
                    normalize_embeddings=normalize,
                    show_progress_bar=False,
                )
                for item, vector in zip(window, vectors, strict=True):
                    handle.write(
                        json.dumps(
                            {
                                "ordinal": int(item["ordinal"]),
                                "vector": [round(float(v), 7) for v in vector],
                            }
                        )
                        + "\n"
                    )
                written += len(window)
                reporter.progress(
                    step=written,
                    epoch=written / max(1, len(chunks)),
                    total_steps=len(chunks),
                )

        (OUTPUT_DIR / "meta.json").write_text(
            json.dumps(
                {
                    # Istenen referans: model versiyonunda calisma alani yolu
                    # (host yolu) yanita ve kayda sizmaz.
                    "model_ref": requested_ref,
                    "mode": "embed",
                    "dimensions": dimensions,
                    "count": written,
                    "normalized": normalize,
                    "text_role": text_role,
                    "prefix_policy": policy,
                    "prefixes": PREFIX_POLICIES[policy],
                    "truncation": truncation,
                    "device": device,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        reporter.stage("done")
        reporter.log(f"{written} vektor yazildi ({dimensions} boyut).")
        return EXIT_SUCCESS

    except Exception as exc:
        if is_oom_error(exc):
            reporter.error("oom", {"message": str(exc)[:1000]})
            return EXIT_OOM
        import traceback

        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
