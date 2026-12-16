"""Retrieval degerlendirmesi (RAG, ADR-0012): canli uctan uca testler.

Kapsam:
  1. Korpus: parcalama boyutu/cakisma, basliktan baglam, baglam alanlari; parcalar
     API'den okunup ELLE dogrulanir (kayip metin, cakisma, Turkce karakter, sinirlar).
  2. Indeks: MiniLM, e5-small (katalog), e5-base, bge-m3, turkish-embedding-v3;
     normalize bayragi, e5 onekleri, boyut/pgvector kolonu, embedded_count.
  3. Arama: vector / keyword / hybrid (RRF), top_k, reranker (3 cross-encoder).
  4. Metrikler: platformun recall/precision/MRR/nDCG/hit-rate degerleri ayni
     sorgu sonuclarindan BAGIMSIZ olarak yeniden hesaplanir ve birebir karsilastirilir.
  5. Silme (ad dogrulamasi), yeniden indeksleme, iki model karsilastirmasi.
  6. Negatif: bos korpus, gecersiz model, boyut asimi, cok buyuk parca, viewer.
  7. Performans: indeksleme suresi, SQL gecikmesi (p50/p95), pgvector indeks tipi.

Calistirma:
    cd backend && .venv/bin/python -m pytest tests_live/test_live_rag.py -q

Ortam:
    RAG_QA_REPORT         olcumlerin yazilacagi JSON (varsayilan: gecici dizin)
    RAG_QA_HEAVY=0        buyuk modelleri (bge-m3, bge-reranker-v2-m3,
                          turkish-embedding-v3) ve 5k parcalik korpusu atlar
    AKORT_PG_CONTAINER  Postgres konteyneri (varsayilan <COMPOSE_PROJECT_NAME>-postgres-1); yalnizca
                          OKUMA sorgulari calistirilir
    TRAINING_PYTHON       yerel gomme hesabi icin (varsayilan training/.venv)

Veri: databricks-dolly-15k-tr (yerel HF onbellegi) + elle yazilmis Turkce belgeler.
Test sonunda olusturulan korpuslar (parca/indeks/gomme/degerlendirme cascade)
silinir, veri setleri arsivlenir.
"""

# Test, docker/psql ve egitim yorumlayicisini ALT SURECLE cagirir; SQL metinleri
# yalnizca testin kendi urettigi kimlik ve vektorlerden olusur (salt okuma).
# ruff: noqa: S603, S607, S608

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests_live.conftest import (
    Api,
    compose_container,
    docker_image_exists,
    job_hf_cache_mount,
    wait_job,
    wait_until,
)

ROOT = Path(__file__).resolve().parents[2]
TRAINING_PY = Path(os.environ.get("TRAINING_PYTHON", str(ROOT / "training/.venv/bin/python")))
EMBED_IMAGE = "akort/rag-index:1"
# Worker'in (local-process) kullandigi HF onbellegi. ~/.cache/huggingface DEGIL.
WORKER_HF_HOME = Path(os.environ.get("RAG_QA_HF_HOME", str(ROOT / "volumes/workspaces/hf-cache")))
PG_CONTAINER = os.environ.get("AKORT_PG_CONTAINER") or compose_container("postgres")
DOLLY_DIR = (
    Path.home() / ".cache/huggingface/hub/datasets--atasoglu--databricks-dolly-15k-tr/snapshots"
)
DOLLY_REPO = "atasoglu/databricks-dolly-15k-tr"
DOLLY_FILE = "databricks-dolly-15k-tr.jsonl"
# Sabit surum: olculen metrikler her makinede ayni metinle hesaplansin.
DOLLY_REVISION = "7d87d7bb78e6e8227342081501ad42972d14c588"
HEAVY = os.environ.get("RAG_QA_HEAVY", "1") != "0"
REPORT_PATH = Path(
    os.environ.get("RAG_QA_REPORT", str(Path(tempfile.gettempdir()) / "rag_qa_measurements.json"))
)

MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
E5_SMALL = "intfloat/multilingual-e5-small"
E5_BASE = "intfloat/multilingual-e5-base"
BGE_M3 = "BAAI/bge-m3"
TR_EMB = "fkuyumcu/turkish-embedding-v3"
RERANKERS = {
    "ms-marco": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "mmarco": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "bge-reranker": "BAAI/bge-reranker-v2-m3",
}
MAX_DIM = 1536
RRF_K = 60

# Olcumler: bulgular raporu bu dosyadan yazilir.
MEASURE: dict[str, Any] = {}


def record(key: str, value: Any) -> None:
    MEASURE[key] = value
    with contextlib.suppress(OSError):
        REPORT_PATH.write_text(json.dumps(MEASURE, ensure_ascii=False, indent=1), "utf-8")


# --- Veri --------------------------------------------------------------------

_WORDS = [
    "veri",
    "sistem",
    "bölge",
    "çalışma",
    "öğrenci",
    "şehir",
    "ağaç",
    "güneş",
    "ırmak",
    "köprü",
    "yazılım",
    "üretim",
    "gözlem",
    "değer",
    "kayıt",
]


def sentence(length: int, start: str) -> str:
    """Yaklasik `length` karakterlik, noktayla biten tek bir cumle."""
    words = [start]
    index = 0
    while len(" ".join(words)) < length - 1:
        words.append(_WORDS[index % len(_WORDS)])
        index += 1
    return " ".join(words)[: length - 1].rstrip() + "."


SHORT_SENTENCES = [
    "Çay, Rize ve Trabzon çevresinde yetişir.",
    "Bölgede yağış yıl boyunca bol düşer.",
    "Çay bahçeleri dik yamaçlarda kurulur.",
    "İlk hasat mayıs ayında başlar.",
    "Taze yapraklar elle toplanır.",
    "Fabrikalarda yapraklar soldurulur.",
    "Ardından kıvırma işlemi uygulanır.",
    "Oksidasyon çayın rengini koyulaştırır.",
    "Kurutma son aşamadır.",
    "Türkiye önde gelen çay üreticilerindendir.",
    "Kişi başı tüketimde de ilk sıralardadır.",
    "Çaykur bir devlet işletmesidir.",
]

LONG_SENTENCES = [
    "Işığın boşluktaki hızı saniyede yaklaşık üç yüz bin kilometredir ve bu değer "
    "fizikte evrensel bir sabit olarak kabul edilir.",
    "Einstein'ın özel görelilik kuramı, hiçbir maddesel cismin bu hıza "
    "ulaşamayacağını öngörür ve zaman genleşmesini açıklar.",
    "Işık yılı, ışığın bir yılda katettiği mesafeyi ifade eden bir uzunluk birimidir "
    "ve gökbilimde yaygın olarak kullanılır.",
    "Ölçümler on yedinci yüzyıldan beri giderek daha hassas yöntemlerle tekrarlanmakta "
    "ve sonuçlar birbirini doğrulamaktadır.",
]

ABBREV_TEXT = (
    "Yönetmelik Değişikliği\n\n"
    "Yönetmeliğin 3. maddesi kira artışlarını düzenler. "
    "Bu hüküm 2024. yılında yürürlüğe girmiştir. "
    "Mahkeme 12. dairede görüşmeleri sürdürdü. "
    "Sonuç olarak 5. fıkra iptal edildi."
)

BLOB = " ".join(f"öğe{i} çalışma günlüğü kaydı" for i in range(40))[:700].strip()

TURKISH_TEXT = (
    "Şırnak, Iğdır ve Çanakkale\n\n"
    "IĞDIR ovası verimlidir. Iğdır'ın iklimi karasaldır. Şırnak'ın dağları yüksektir. "
    "ÇANAKKALE BOĞAZI tarihîdir. Öğrenciler “Çanakkale Geçilmez” sözünü bilir. "
    "Günümüzde köprü — 1915 Çanakkale Köprüsü — ulaşımı hızlandırdı. "
    "İ ile ı farklı harflerdir: İstanbul ve ılık gibi. "
    "âşık, kâr ve hâlâ şapkalı yazılır."
)

# chunk_size=200, overlap=64 ile: s1+s2 (161) doldurur, s2 (30) cakisma olarak
# tasinir ve s3 (180) ile birlesince 211 karakterlik parca olusur (> 200).
OVERFLOW_SENTENCES = [
    sentence(130, "Birinci"),
    sentence(30, "Kısa"),
    sentence(180, "Üçüncü"),
    sentence(40, "Son"),
]

SYNTH_CHUNK_SIZE = 200
SYNTH_OVERLAP = 64


def synthetic_rows() -> list[dict[str, Any]]:
    return [
        {
            "title": "Çay Tarımı",
            "section": "Tarım",
            "ozet": "Karadeniz çayı hakkında kısa bilgi notu.",
            "text": "Karadeniz Bölgesi'nde Çay Tarımı\n\n" + " ".join(SHORT_SENTENCES),
        },
        {
            "title": "Işık Hızı",
            "section": "Fizik",
            "text": "Işık Hızı ve Görelilik\n\n" + " ".join(LONG_SENTENCES),
        },
        {
            "title": "Yönetmelik",
            "section": "Hukuk",
            "ozet": "Kira yönetmeliği değişikliği özeti burada.",
            "text": ABBREV_TEXT,
        },
        {"title": "Günlük", "section": "Kayıt", "text": BLOB},
        {"title": "Şehirler", "section": "Coğrafya", "text": TURKISH_TEXT},
        {
            "title": "Ankara",
            "section": "Coğrafya",
            "text": "Ankara Türkiye'nin başkentidir ve 1923'ten beri bu görevi sürdürür.",
        },
        {"title": "Taşma", "section": "Test", "text": " ".join(OVERFLOW_SENTENCES)},
        {
            "title": "Çok uzun başlık " + "ğüşıöç " * 20,
            "section": "Uzun",
            "text": "Uzun Başlıklı Belge\n\n" + " ".join(SHORT_SENTENCES[:6]),
        },
    ]


def load_dolly(n_docs: int) -> list[dict[str, Any]]:
    """dolly-15k-tr'den tekil baglam metinleri (Turkce Vikipedi paragraflari).

    Dosyada her 1000 satirda bir iki JSON nesnesi ayni satirda; `raw_decode`
    ile akis halinde okunur.
    """
    files = sorted(DOLLY_DIR.glob(f"*/{DOLLY_FILE}"))
    if not files:
        # Temiz kurulumda (Arch, Spark) onbellek bostur: herkese acik veri seti
        # bir kez Hub'in standart onbellegine iner (~/.cache/huggingface/hub).
        try:
            from huggingface_hub import hf_hub_download

            files = [
                Path(
                    hf_hub_download(
                        DOLLY_REPO, DOLLY_FILE, repo_type="dataset", revision=DOLLY_REVISION
                    )
                )
            ]
        except Exception as exc:  # cevrimdisi/erisim: test atlanir
            pytest.skip(f"dolly-15k-tr yerel onbellekte yok ve indirilemedi: {exc}")
    text = files[0].read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    position, rows = 0, []
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position >= len(text):
            break
        obj, position = decoder.raw_decode(text, position)
        rows.append(obj)
    seen: set[str] = set()
    docs: list[dict[str, Any]] = []
    for row in rows:
        context = (row.get("context") or "").strip()
        if not 300 <= len(context) <= 2500 or context in seen:
            continue
        if row.get("category") not in {"closed_qa", "information_extraction", "summarization"}:
            continue
        seen.add(context)
        docs.append(
            {
                "text": context,
                "question": str(row["instruction"]).strip(),
                "category": row["category"],
            }
        )
        if len(docs) >= n_docs:
            break
    return docs


def query_rows(docs: list[dict[str, Any]], limit: int) -> list[int]:
    return [
        index
        for index, doc in enumerate(docs)
        if doc["category"] == "closed_qa"
        and doc["question"].endswith("?")
        and 15 <= len(doc["question"]) <= 200
    ][:limit]


def keyword_query(question: str) -> str:
    """Sorudaki ozel adlar (buyuk harfle baslayan kelimeler, kesme isaretinden once)."""
    words = re.findall(r"[\w'’.-]+", question)
    picked = []
    for position, word in enumerate(words):
        base = re.split(r"['’]", word)[0].strip(".-")
        if len(base) < 3 or not base[:1].isupper():
            continue
        following = words[position + 1] if position + 1 < len(words) else ""
        if position == 0 and not following[:1].isupper():
            continue  # cumle basi, ozel ad olmayabilir
        picked.append(base)
    return " ".join(picked[:3])


# --- Yardimcilar -------------------------------------------------------------


def norm_ws(value: str) -> str:
    return " ".join(value.split())


def body_of(chunk: dict[str, Any]) -> str:
    """Parca metninden baglam onekini ayirir (onek + '\\n' + govde)."""
    context = chunk.get("context")
    text = chunk["text"]
    if context and text.startswith(context + "\n"):
        return text[len(context) + 1 :]
    return text


def psql(sql: str, *, timeout: float = 600) -> str:
    """Postgres'e SALT OKUNUR sorgu (docker exec)."""
    if shutil.which("docker") is None:
        pytest.skip("docker yok; veritabani dogrulamasi atlandi")
    proc = subprocess.run(
        [
            "docker",
            "exec",
            "-i",
            PG_CONTAINER,
            "psql",
            "-U",
            "mtp",
            "-d",
            "mtp",
            "-At",
            "-F",
            "\t",
            "-v",
            "ON_ERROR_STOP=1",
        ],
        input=sql,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(f"psql hatasi: {proc.stderr[:800]}")
    return proc.stdout


def db_vectors(
    index_id: str, ordinals: list[int] | None = None, dims: int | None = None
) -> dict[int, list[float]]:
    where = f"e.index_id = '{index_id}'"
    if ordinals is not None:
        where += " AND c.ordinal IN (" + ",".join(str(int(o)) for o in ordinals) + ")"
    column = f"subvector(e.embedding, 1, {int(dims)})" if dims else "e.embedding"
    out = psql(
        f"SELECT c.ordinal, {column}::text FROM rag_embeddings e "
        f"JOIN rag_chunks c ON c.id = e.chunk_id WHERE {where} ORDER BY c.ordinal;"
    )
    vectors: dict[int, list[float]] = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        ordinal, raw = line.split("\t", 1)
        vectors[int(ordinal)] = json.loads(raw)
    return vectors


LOCAL_EMBED = r"""
import json, sys
from sentence_transformers import SentenceTransformer
req = json.load(sys.stdin)
model = SentenceTransformer(req["model"], device=req.get("device", "cpu"))
out = {"max_seq_length": model.max_seq_length,
       "dim": model.get_sentence_embedding_dimension(),
       "device_default": None}
for key, texts in req.get("sets", {}).items():
    vecs = model.encode(texts, normalize_embeddings=req.get("normalize", True),
                        batch_size=32, show_progress_bar=False, convert_to_numpy=True)
    out[key] = [[round(float(x), 7) for x in row] for row in vecs]
if req.get("count_tokens"):
    tok = model.tokenizer
    out["token_counts"] = [len(tok(t)["input_ids"]) for t in req["count_tokens"]]
json.dump(out, sys.stdout)
"""


def local_embed(
    model: str,
    sets: dict[str, list[str]] | None = None,
    *,
    normalize: bool = True,
    count_tokens: list[str] | None = None,
    hf_home: Path = WORKER_HF_HOME,
) -> dict[str, Any]:
    """Ayni modeli (worker'in onbellegindeki dosyalarla) yerelde, CEVRIMDISI calistirir.

    Mac'te host egitim ortami; NVIDIA kurulumunda (Arch, Spark) rag-index imaji,
    agsiz, CPU'da, is konteynerlerinin HF onbellegi salt okunur bagli.
    """
    offline = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if TRAINING_PY.exists():
        command = [str(TRAINING_PY), "-c", LOCAL_EMBED]
        env: dict[str, str] | None = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", tempfile.gettempdir()),
            "HF_HOME": str(hf_home),
            **offline,
        }
    elif docker_image_exists(EMBED_IMAGE):
        command = ["docker", "run", "--rm", "-i", "--network", "none"]
        command += ["-v", f"{job_hf_cache_mount()}:/cache/hf:ro"]
        for key, value in {**offline, "HF_HOME": "/cache/hf"}.items():
            command += ["-e", f"{key}={value}"]
        command += ["--entrypoint", "python", EMBED_IMAGE, "-c", LOCAL_EMBED]
        env = None
    else:
        pytest.skip(f"egitim yorumlayicisi yok: {TRAINING_PY} (ve {EMBED_IMAGE} imaji yok)")
    request = {
        "model": model,
        "sets": sets or {},
        "normalize": normalize,
        "count_tokens": count_tokens or [],
    }
    proc = subprocess.run(
        command,
        input=json.dumps(request),
        capture_output=True,
        text=True,
        env=env,
        timeout=3600,
    )
    if proc.returncode != 0:
        pytest.skip(f"yerel gomme calismadi ({model}): {proc.stderr[-600:]}")
    return json.loads(proc.stdout)


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


def independent_metrics(per_query: list[dict[str, Any]], ks: list[int]) -> dict[str, float]:
    """recall/precision/MRR/nDCG/hit-rate @k: platformdan BAGIMSIZ yazilmis tanim.

    Ikili kazanc; ideal DCG = min(k, |ilgili|) adet 1. Ilgili parcasi olmayan
    sorgular ortalamaya girmez (platformun belgelenmis kurali).
    """
    usable = [q for q in per_query if q["relevant"]]
    out: dict[str, float] = {"evaluated_queries": float(len(usable))}
    for k in ks:
        sums = {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0, "hit_rate": 0.0}
        for query in usable:
            relevant = set(query["relevant"])
            flags = [1 if doc in relevant else 0 for doc in query["retrieved"][:k]]
            sums["recall"] += sum(flags) / len(relevant)
            sums["precision"] += sum(flags) / k
            sums["hit_rate"] += 1.0 if any(flags) else 0.0
            first = next((rank for rank, flag in enumerate(flags, 1) if flag), None)
            sums["mrr"] += 1.0 / first if first else 0.0
            dcg = sum(flag / math.log2(rank + 1) for rank, flag in enumerate(flags, 1))
            ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
            sums["ndcg"] += dcg / ideal
        for name, total in sums.items():
            out[f"{name}@{k}"] = total / len(usable)
    return out


def assert_metrics_match(results: dict[str, float], per_query: list[dict[str, Any]]) -> None:
    ks = sorted({int(key.split("@")[1]) for key in results if "@" in key})
    mine = independent_metrics(per_query, ks)
    assert set(results) == set(mine), f"anahtar farki: {set(results) ^ set(mine)}"
    for key, value in results.items():
        assert abs(value - round(mine[key], 6)) <= 1.5e-6, (key, value, mine[key])


def exact_topk(
    query_vectors: list[list[float]], chunk_vectors: dict[int, list[float]], k: int
) -> list[list[tuple[int, float]]]:
    ordinals = sorted(chunk_vectors)
    matrix = np.asarray([chunk_vectors[o] for o in ordinals], dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    out = []
    for vector in query_vectors:
        q = np.asarray(vector, dtype=np.float64)
        q /= np.linalg.norm(q)
        sims = matrix @ q
        order = np.argsort(-sims, kind="stable")[:k]
        out.append([(ordinals[i], float(sims[i])) for i in order])
    return out


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    rank = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[rank]


def rrf(rankings: list[list[int]], top_k: int, k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, ordinal in enumerate(ranking, start=1):
            scores[ordinal] = scores.get(ordinal, 0.0) + 1.0 / (k + position)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(o, round(s, 6)) for o, s in ordered[:top_k]]


# --- Baglam (paylasilan durum) -------------------------------------------------


class Rag:
    """Modul boyunca paylasilan kaynaklar ve temizlik kaydi."""

    def __init__(self, api: Api, admin: Api, project: dict[str, Any]) -> None:
        self.api = api
        self.admin = admin
        self.project = project
        self.corpora: dict[str, dict[str, Any]] = {}
        self.datasets: dict[str, dict[str, Any]] = {}
        self.versions: dict[str, str] = {}
        self.indexes: dict[str, dict[str, Any]] = {}
        self.query_sets: dict[str, dict[str, Any]] = {}
        self.evaluations: dict[str, dict[str, Any]] = {}
        self.chunk_cache: dict[str, list[dict[str, Any]]] = {}
        self.dolly_docs: list[dict[str, Any]] = []
        self.suffix = uuid.uuid4().hex[:6]

    # Veri seti ------------------------------------------------------------
    def dataset_version(
        self, key: str, rows: list[dict[str, Any]], project_id: str | None = None
    ) -> str:
        if key in self.versions:
            return self.versions[key]
        api = self.api
        name = f"qa-rag-{key}-{self.suffix}"
        dataset = api.ok(
            api.post(
                "/v1/datasets",
                json={
                    "project_id": project_id or self.project["id"],
                    "name": name,
                    "modality": "text",
                    "task_type": "llm-pretrain",
                    "dataset_format": "raw-text",
                },
            ),
            201,
        )
        self.datasets[key] = dataset
        version_id = dataset["latest_version"]["id"]
        content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows).encode("utf-8")
        api.ok(
            api.post(
                f"/v1/dataset-versions/{version_id}/files",
                files={"file": (f"{key}.jsonl", content, "application/x-ndjson")},
                data={"role": "raw"},
            ),
            201,
        )
        api.ok(api.post(f"/v1/dataset-versions/{version_id}/validate", json={}))

        def probe() -> dict[str, Any] | None:
            version = api.ok(api.get(f"/v1/dataset-versions/{version_id}"))
            if version["status"] == "invalid":
                raise AssertionError(f"veri seti gecersiz: {version['validation_errors_json']}")
            return version if version["status"] == "ready" else None

        wait_until(probe, timeout=600, interval=2, what=f"veri seti {key}")
        self.versions[key] = version_id
        return version_id

    # Korpus ---------------------------------------------------------------
    def corpus(self, key: str, version_key: str, rows: list[dict[str, Any]], **settings: Any):
        if key in self.corpora:
            return self.corpora[key]
        version_id = self.dataset_version(version_key, rows)
        payload = {
            "project_id": self.project["id"],
            "name": f"qa-{key}-{self.suffix}",
            "dataset_version_id": version_id,
            **settings,
        }
        started = time.perf_counter()
        corpus = self.api.ok(self.api.post("/v1/rag/corpora", json=payload), 201)
        record(f"corpus.{key}.create_seconds", round(time.perf_counter() - started, 3))
        record(f"corpus.{key}.chunk_count", corpus["chunk_count"])
        self.corpora[key] = corpus
        return corpus

    def chunks(self, corpus_id: str) -> list[dict[str, Any]]:
        if corpus_id in self.chunk_cache:
            return self.chunk_cache[corpus_id]
        out: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self.api.ok(
                self.api.get(
                    f"/v1/rag/corpora/{corpus_id}/chunks",
                    params={"limit": 200, "offset": offset},
                )
            )
            out.extend(page)
            if len(page) < 200:
                break
            offset += 200
        self.chunk_cache[corpus_id] = out
        return out

    # Indeks ---------------------------------------------------------------
    def create_index(self, corpus_key: str, label: str, **payload: Any) -> dict[str, Any]:
        corpus = self.corpora[corpus_key]
        index = self.api.ok(
            self.api.post(
                f"/v1/rag/corpora/{corpus['id']}/indexes", json={"label": label, **payload}
            ),
            201,
        )
        index["_corpus_key"] = corpus_key
        index["_posted_at"] = time.perf_counter()
        self.indexes[label] = index
        return index

    def wait_index(self, label: str, timeout: float = 1800) -> dict[str, Any]:
        index = self.indexes[label]
        corpus_id = index["corpus_id"]

        def probe() -> dict[str, Any] | None:
            for row in self.api.ok(self.api.get(f"/v1/rag/corpora/{corpus_id}/indexes")):
                if row["id"] == index["id"] and row["status"] in {"ready", "failed"}:
                    return row
            return None

        final = wait_until(probe, timeout=timeout, interval=3, what=f"indeks {label}")
        final["_wall_seconds"] = round(time.perf_counter() - index["_posted_at"], 1)
        final["_corpus_key"] = index["_corpus_key"]
        if final.get("started_at") and final.get("finished_at"):
            from datetime import datetime

            started = datetime.fromisoformat(final["started_at"].replace("Z", "+00:00"))
            finished = datetime.fromisoformat(final["finished_at"].replace("Z", "+00:00"))
            final["_worker_seconds"] = round((finished - started).total_seconds(), 1)
        self.indexes[label] = {**index, **final}
        record(
            f"index.{label}",
            {
                "model_ref": final["model_ref"],
                "status": final["status"],
                "dimensions": final["dimensions"],
                "embedded_count": final["embedded_count"],
                "wall_seconds": final["_wall_seconds"],
                "worker_seconds": final.get("_worker_seconds"),
                "error": (final.get("error_message") or "")[:600],
            },
        )
        return self.indexes[label]

    def ready_index(self, corpus_key: str, label: str, timeout: float = 1800, **payload: Any):
        if label not in self.indexes:
            self.create_index(corpus_key, label, **payload)
        index = self.indexes[label]
        if index["status"] not in {"ready", "failed"}:
            index = self.wait_index(label, timeout=timeout)
        if index["status"] != "ready":
            pytest.fail(f"indeks {label} hazir degil: {index.get('error_message')}")
        return index

    # Sorgu kumesi / degerlendirme ----------------------------------------
    def query_set(self, key: str, corpus_key: str, queries: list[dict[str, Any]]):
        if key in self.query_sets:
            return self.query_sets[key]
        corpus = self.corpora[corpus_key]
        created = self.api.ok(
            self.api.post(
                f"/v1/rag/corpora/{corpus['id']}/query-sets",
                json={"name": f"qa-{key}", "queries": queries},
            ),
            201,
        )
        created["_queries"] = queries
        self.query_sets[key] = created
        return created

    def evaluate(self, key: str, *, timeout: float = 1800, **payload: Any) -> dict[str, Any]:
        if key in self.evaluations:
            return self.evaluations[key]
        started = time.perf_counter()
        created = self.api.ok(self.api.post("/v1/rag/evaluations", json=payload), 201)

        def probe() -> dict[str, Any] | None:
            detail = self.api.ok(self.api.get(f"/v1/rag/evaluations/{created['id']}"))
            return detail if detail["status"] in {"completed", "failed"} else None

        detail = wait_until(probe, timeout=timeout, interval=3, what=f"degerlendirme {key}")
        detail["_wall_seconds"] = round(time.perf_counter() - started, 1)
        self.evaluations[key] = detail
        record(
            f"eval.{key}",
            {
                "status": detail["status"],
                "mode": detail["retrieval_mode"],
                "top_k": detail["top_k"],
                "reranker": detail.get("reranker_model_ref"),
                "wall_seconds": detail["_wall_seconds"],
                "metrics": detail["results_json"],
                "error": (detail.get("error_message") or "")[:600],
            },
        )
        return detail

    # Temizlik -------------------------------------------------------------
    def cleanup(self) -> None:
        index_ids = [i["id"] for i in self.indexes.values()]
        for corpus in list(self.corpora.values()):
            response = self.api.delete(
                f"/v1/rag/corpora/{corpus['id']}",
                json={"confirm_name": corpus["name"], "reason": "canli test temizligi"},
            )
            assert response.status_code in (200, 404), response.text
        for key, dataset in self.datasets.items():
            self.admin.post(
                f"/v1/datasets/{dataset['id']}/archive",
                json={"confirm_name": dataset["name"], "reason": f"canli test temizligi {key}"},
            )
        if index_ids and shutil.which("docker"):
            ids = ",".join(f"'{i}'" for i in index_ids)
            left = psql(f"SELECT count(*) FROM rag_embeddings WHERE index_id IN ({ids});")
            record("cleanup.embeddings_left", int(left.strip() or 0))


@pytest.fixture(scope="module")
def rag(researcher: Api, admin: Api, qa_project: Callable[..., dict[str, Any]]) -> Iterator[Rag]:
    context = Rag(researcher, admin, qa_project("rag"))
    record("project", {"id": context.project["id"], "name": context.project["name"]})
    yield context
    context.cleanup()


@pytest.fixture(scope="module")
def synth(rag: Rag) -> dict[str, Any]:
    return rag.corpus(
        "synth",
        "synth",
        synthetic_rows(),
        text_field="text",
        chunk_size=SYNTH_CHUNK_SIZE,
        chunk_overlap=SYNTH_OVERLAP,
    )


@pytest.fixture(scope="module")
def dolly(rag: Rag) -> dict[str, Any]:
    if not rag.dolly_docs:
        rag.dolly_docs = load_dolly(400)
    return rag.corpus(
        "dolly", "dolly", rag.dolly_docs, text_field="text", chunk_size=512, chunk_overlap=64
    )


@pytest.fixture(scope="module")
def dolly_queries(rag: Rag, dolly: dict[str, Any]) -> dict[str, Any]:
    """50 Turkce soru; ilgili parcalar = sorunun kaynak belgesinden gelen TUM parcalar."""
    chunks = rag.chunks(dolly["id"])
    by_row: dict[int, list[int]] = {}
    for chunk in chunks:
        by_row.setdefault(chunk["source_row"], []).append(chunk["ordinal"])
    queries = [
        {
            "query": rag.dolly_docs[row]["question"],
            "relevant_chunk_ordinals": by_row[row],
            "note": f"kaynak satir {row}",
        }
        for row in query_rows(rag.dolly_docs, 50)
    ]
    assert len(queries) == 50
    # Ilgilisi olmayan iki sorgu: ortalamaya GIRMEMELI.
    queries.append({"query": "Bu korpusta karsiligi olmayan bir soru mu?"})
    queries.append({"query": "Mars'ta kac tane cay fabrikasi var?", "relevant_chunk_ordinals": []})
    return rag.query_set("dolly50", "dolly", queries)


@pytest.fixture(scope="module")
def dolly_kw_queries(rag: Rag, dolly: dict[str, Any], dolly_queries: dict) -> dict[str, Any]:
    """Ayni 50 sorunun anahtar kelime bicimi: yalnizca ozel adlar ('Virgin Australia')."""
    queries = []
    for source in dolly_queries["_queries"][:50]:
        text = keyword_query(source["query"])
        if text:
            queries.append(
                {"query": text, "relevant_chunk_ordinals": source["relevant_chunk_ordinals"]}
            )
    assert len(queries) >= 25
    return rag.query_set("dolly-kw", "dolly", queries)


# =============================================================================
# 1. Korpus ve parcalama
# =============================================================================


def test_preview_matches_created_corpus(rag: Rag, synth: dict[str, Any]) -> None:
    """Onizleme (hicbir sey kaydetmez) ile gercek korpus ayni parcalari uretir."""
    preview = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={
                "project_id": rag.project["id"],
                "dataset_version_id": rag.versions["synth"],
                "text_field": "text",
                "chunk_size": SYNTH_CHUNK_SIZE,
                "chunk_overlap": SYNTH_OVERLAP,
                "sample_rows": 2000,
                "preview_chunks": 50,
            },
        )
    )
    chunks = rag.chunks(synth["id"])
    assert preview["is_estimate"] is False
    assert preview["estimated_total_chunks"] == synth["chunk_count"] == len(chunks)
    assert preview["total_rows"] == len(synthetic_rows())
    for shown, stored in zip(preview["chunks"], chunks, strict=False):
        assert (shown["ordinal"], shown["text"], shown["source_row"]) == (
            stored["ordinal"],
            stored["text"],
            stored["source_row"],
        )
    lengths = [len(c["text"]) for c in chunks]
    assert preview["chunk_chars_min"] == min(lengths)
    assert preview["chunk_chars_max"] == max(lengths)
    assert abs(preview["chunk_chars_mean"] - sum(lengths) / len(lengths)) < 0.06
    record("synth.preview_warnings", preview["warnings"])
    record("synth.overlap_effective_ratio", preview["overlap_effective_ratio"])


def test_chunks_cover_source_text_without_loss(rag: Rag, synth: dict[str, Any]) -> None:
    """Her satirin metni parcalarla BOSLUKSUZ ortulur; sira/kaynak/token tahmini dogru."""
    rows = synthetic_rows()
    chunks = rag.chunks(synth["id"])
    assert [c["ordinal"] for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk["token_estimate"] == max(1, len(chunk["text"]) // 4)
        assert "�" not in chunk["text"]
        assert unicodedata.is_normalized("NFC", chunk["text"])

    gaps: dict[int, list[str]] = {}
    for row_index, row in enumerate(rows):
        source = norm_ws(row["text"])
        own = [c for c in chunks if c["source_row"] == row_index]
        assert own, f"satir {row_index} icin parca yok"
        covered = [False] * len(source)
        cursor = 0
        for chunk in own:
            body = norm_ws(body_of(chunk))
            # Once kaldigi yerin yakininda aranir (cakisma geri gidebilir).
            start = source.find(body, max(0, cursor - SYNTH_CHUNK_SIZE))
            assert start >= 0, f"satir {row_index}: parca kaynakta yok: {body[:80]!r}"
            for position in range(start, start + len(body)):
                covered[position] = True
            cursor = start + len(body)
        missing = "".join(ch if not flag else "|" for ch, flag in zip(source, covered, strict=True))
        lost = [piece for piece in missing.split("|") if piece.strip()]
        if lost:
            gaps[row_index] = lost
    assert not gaps, f"kaybolan metin: {gaps}"


def test_turkish_characters_preserved(rag: Rag, synth: dict[str, Any]) -> None:
    joined = "\n".join(c["text"] for c in rag.chunks(synth["id"]))
    for needle in [
        "Iğdır'ın iklimi karasaldır.",
        "“Çanakkale Geçilmez”",
        "köprü — 1915 Çanakkale Köprüsü —",
        "İ ile ı farklı harflerdir",
        "âşık, kâr ve hâlâ",
        "IĞDIR ovası",
        "Işığın boşluktaki hızı",
    ]:
        assert needle in joined, needle
    source_chars = set("".join(r["text"] for r in synthetic_rows()))
    assert set(joined) - source_chars <= {"\n"}


def test_sentence_overlap_carries_whole_sentences(rag: Rag, synth: dict[str, Any]) -> None:
    """Kisa cumleli belgede her sinirda >=1 TAM cumle tasinir; uzun cumlelide hic."""
    chunks = rag.chunks(synth["id"])
    short = [c["text"] for c in chunks if c["source_row"] == 0]
    assert len(short) >= 2
    for previous, following in pairwise(short):
        carried = [s for s in SHORT_SENTENCES if s in previous and following.startswith(s)]
        assert carried, f"cakisma uygulanmamis: {previous[-70:]!r} | {following[:70]!r}"
        # Tasinan kisim yapilandirilan cakismayi asmaz.
        shared = next(
            n
            for n in range(min(len(previous), len(following)), 0, -1)
            if previous.endswith(following[:n])
        )
        assert shared <= SYNTH_OVERLAP
        # Parca kelime ortasinda baslamaz.
        assert following[0].isupper()

    long_chunks = [c["text"] for c in chunks if c["source_row"] == 1]
    assert len(long_chunks) >= 2
    for previous, following in pairwise(long_chunks):
        assert not any(previous.endswith(s) and following.startswith(s) for s in LONG_SENTENCES)


def test_ordinal_numbers_do_not_split_sentences(rag: Rag, synth: dict[str, Any]) -> None:
    """'3. maddesi', '2024. yilinda' cumle sonu sayilmaz (parca siniri olmaz)."""
    preview = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={
                "project_id": rag.project["id"],
                "dataset_version_id": rag.versions["synth"],
                "chunk_size": 64,
                "chunk_overlap": 0,
                "sample_rows": 3,
                "preview_chunks": 50,
            },
        )
    )
    texts = [c["text"] for c in preview["chunks"] if c["source_row"] == 2]
    for sentence_text in [
        "Yönetmeliğin 3. maddesi kira artışlarını düzenler.",
        "Bu hüküm 2024. yılında yürürlüğe girmiştir.",
        "Mahkeme 12. dairede görüşmeleri sürdürdü.",
    ]:
        assert any(sentence_text in text for text in texts), (sentence_text, texts)


def test_single_letter_abbreviation_is_not_sentence_end(rag: Rag) -> None:
    rows = [
        {
            "text": "Karar kısa sürede açıklandı. Gerekçeli kararın tamamı dairenin kıdemli "
            "üyesi Prof. A. Öztürk tarafından kaleme alındı."
        }
    ]
    version = rag.dataset_version("abbrev", rows)
    preview = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={
                "project_id": rag.project["id"],
                "dataset_version_id": version,
                "chunk_size": 100,
                "chunk_overlap": 0,
            },
        )
    )
    texts = [c["text"] for c in preview["chunks"]]
    record("abbrev.preview_chunks", texts)
    # Dogru davranis: ikinci cumle (~92 karakter) tek parcada, ad bolunmeden.
    assert any("Prof. A. Öztürk tarafından" in t for t in texts), texts


def test_char_split_for_unpunctuated_text(rag: Rag, synth: dict[str, Any]) -> None:
    """Cumle siniri olmayan blok karakterle bolunur; komsu pencereler `overlap` kadar ortusur."""
    blob_chunks = [c["text"] for c in rag.chunks(synth["id"]) if c["source_row"] == 3]
    assert len(blob_chunks) >= 5
    step = SYNTH_CHUNK_SIZE - SYNTH_OVERLAP
    for position, text in enumerate(blob_chunks):
        assert text == BLOB[position * step : position * step + SYNTH_CHUNK_SIZE]
    for previous, following in pairwise(blob_chunks):
        if len(previous) == SYNTH_CHUNK_SIZE:
            assert previous[-SYNTH_OVERLAP:] == following[:SYNTH_OVERLAP]


def test_char_split_has_no_redundant_tail(rag: Rag, synth: dict[str, Any]) -> None:
    blob_chunks = [c["text"] for c in rag.chunks(synth["id"]) if c["source_row"] == 3]
    redundant = [
        following for previous, following in pairwise(blob_chunks) if following in previous
    ]
    record("synth.blob_chunk_lengths", [len(c) for c in blob_chunks])
    assert not redundant, redundant


def test_chunk_size_is_never_exceeded(rag: Rag, synth: dict[str, Any]) -> None:
    lengths = {c["ordinal"]: len(c["text"]) for c in rag.chunks(synth["id"])}
    too_long = {o: n for o, n in lengths.items() if n > SYNTH_CHUNK_SIZE}
    record("synth.chunks_over_size", too_long)
    assert not too_long, f"chunk_size={SYNTH_CHUNK_SIZE} asildi: {too_long}"


def test_context_from_heading(rag: Rag, synth: dict[str, Any]) -> None:
    """Belgenin ilk satiri her parcaya onek olur; ilk parcada tekrar edilmez."""
    corpus = rag.corpus(
        "synth-heading",
        "synth",
        synthetic_rows(),
        text_field="text",
        chunk_size=SYNTH_CHUNK_SIZE,
        chunk_overlap=SYNTH_OVERLAP,
        context_from_heading=True,
    )
    assert corpus["context_from_heading"] is True
    chunks = rag.chunks(corpus["id"])
    headings = {
        0: "Karadeniz Bölgesi'nde Çay Tarımı",
        1: "Işık Hızı ve Görelilik",
        2: "Yönetmelik Değişikliği",
        4: "Şırnak, Iğdır ve Çanakkale",
    }
    for row, heading in headings.items():
        own = [c for c in chunks if c["source_row"] == row]
        assert own[0]["context"] == heading
        assert own[0]["text"].startswith(heading)
        assert not own[0]["text"].startswith(heading + "\n" + heading)
        for chunk in own[1:]:
            assert chunk["context"] == heading
            assert chunk["text"].startswith(heading + "\n"), chunk["text"][:80]
    # Tek satirlik uzun blok (>200 karakter) baslik sayilmaz.
    assert all(c["context"] is None for c in chunks if c["source_row"] == 3)
    record(
        "synth_heading.chunk_count_vs_plain",
        {"heading": corpus["chunk_count"], "plain": synth["chunk_count"]},
    )


def test_context_fields(rag: Rag, synth: dict[str, Any]) -> None:
    corpus = rag.corpus(
        "synth-fields",
        "synth",
        synthetic_rows(),
        text_field="text",
        chunk_size=SYNTH_CHUNK_SIZE,
        chunk_overlap=SYNTH_OVERLAP,
        context_fields=["title", "section"],
    )
    assert corpus["context_fields"] == ["title", "section"]
    rows = synthetic_rows()
    chunks = rag.chunks(corpus["id"])
    for chunk in chunks:
        row = rows[chunk["source_row"]]
        expected = f"{row['title']} · {row['section']}"
        if len(expected) <= SYNTH_CHUNK_SIZE * 0.4:
            assert chunk["context"] == expected
            assert chunk["text"].startswith(expected + "\n")
        else:
            # Baglam butcesi (%40) asilirsa baglam hic eklenmez.
            assert chunk["context"] is None
    # Onek parca butcesinden yer: govde + onek <= chunk_size (tasma hatasi haric).
    over = [
        (c["ordinal"], len(c["text"]))
        for c in chunks
        if len(c["text"]) > SYNTH_CHUNK_SIZE and c["source_row"] != 6
    ]
    assert not over, over


def test_overlap_ratio_measures_real_overlap(rag: Rag, synth: dict[str, Any]) -> None:
    corpus = rag.corpus(
        "synth-fields",
        "synth",
        synthetic_rows(),
        text_field="text",
        chunk_size=SYNTH_CHUNK_SIZE,
        chunk_overlap=SYNTH_OVERLAP,
        context_fields=["title", "section"],
    )
    chunks = rag.chunks(corpus["id"])
    boundaries = shared = 0
    for previous, following in pairwise(chunks):
        if previous["source_row"] != following["source_row"]:
            continue
        boundaries += 1
        a, b = body_of(previous), body_of(following)
        shared += int(any(a.endswith(b[:n]) for n in range(12, min(len(a), len(b)))))
    real = shared / boundaries
    preview = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={
                "project_id": rag.project["id"],
                "dataset_version_id": rag.versions["synth"],
                "chunk_size": SYNTH_CHUNK_SIZE,
                "chunk_overlap": SYNTH_OVERLAP,
                "context_fields": ["title", "section"],
                "sample_rows": 2000,
            },
        )
    )
    record(
        "overlap_ratio.context_fields",
        {
            "preview_ratio": preview["overlap_effective_ratio"],
            "real_within_doc_ratio": round(real, 4),
            "warnings": preview["warnings"],
        },
    )
    assert "overlap_ineffective" not in preview["warnings"]
    assert abs(preview["overlap_effective_ratio"] - real) < 0.05


def test_preview_warnings_and_missing_field(rag: Rag, synth: dict[str, Any]) -> None:
    base = {"project_id": rag.project["id"], "dataset_version_id": rag.versions["synth"]}
    missing = rag.api.ok(rag.api.post("/v1/rag/chunk-preview", json={**base, "text_field": "ozet"}))
    assert missing["rows_missing_text_field"] == len(synthetic_rows()) - 2
    assert "text_field_missing_in_some_rows" in missing["warnings"]
    absent = rag.api.ok(
        rag.api.post("/v1/rag/chunk-preview", json={**base, "text_field": "yok_boyle_alan"})
    )
    assert "text_field_not_found" in absent["warnings"]
    assert {"text", "title", "section"} <= set(absent["available_fields"])
    high = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview", json={**base, "chunk_size": 200, "chunk_overlap": 150}
        )
    )
    assert "overlap_over_half" in high["warnings"]
    long_only = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={**base, "chunk_size": 200, "chunk_overlap": 20, "sample_rows": 2},
        )
    )
    record("synth.preview_long_sentence_overlap", long_only["overlap_effective_ratio"])


def test_context_with_high_overlap_does_not_explode(rag: Rag) -> None:
    text = "kelime" * 400  # 2400 karakter, cumle siniri yok
    version = rag.dataset_version("explode", [{"title": "T" * 60, "text": text}])
    preview = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={
                "project_id": rag.project["id"],
                "dataset_version_id": version,
                "chunk_size": 160,
                "chunk_overlap": 100,
                "context_fields": ["title"],
                "preview_chunks": 3,
            },
        )
    )
    record("explode.chunks_from_2400_chars", preview["chunks_from_sample"])
    # Makul ust sinir: her parca en az 10 karakter ilerlemeli.
    assert preview["chunks_from_sample"] <= len(text) // 10, preview["chunks_from_sample"]


# =============================================================================
# 2. Korpus negatif
# =============================================================================


def test_corpus_validation_errors(rag: Rag, synth: dict[str, Any]) -> None:
    api = rag.api
    base = {
        "project_id": rag.project["id"],
        "dataset_version_id": rag.versions["synth"],
        "name": f"qa-neg-{rag.suffix}",
    }

    def code_of(response: Any) -> str:
        return response.json().get("code", "")

    response = api.post("/v1/rag/corpora", json={**base, "chunk_size": 100, "chunk_overlap": 100})
    assert response.status_code == 422 and code_of(response) == "invalid_chunk_overlap"
    for bad in ({"chunk_size": 63}, {"chunk_size": 4001}, {"chunk_overlap": 1001}):
        assert api.post("/v1/rag/corpora", json={**base, **bad}).status_code == 422, bad
    response = api.post("/v1/rag/corpora", json={**base, "text_field": "yok_boyle_alan"})
    assert response.status_code == 422 and code_of(response) == "empty_corpus"
    # Bilinmeyen alan reddedilir (extra=forbid).
    assert api.post("/v1/rag/corpora", json={**base, "chunk_sizee": 100}).status_code == 422
    # Ayni ad ikinci kez: 409.
    response = api.post("/v1/rag/corpora", json={**base, "name": synth["name"]})
    assert response.status_code == 409 and code_of(response) == "corpus_exists"
    # Dogrulanmamis versiyon.
    dataset = api.ok(
        api.post(
            "/v1/datasets",
            json={
                "project_id": rag.project["id"],
                "name": f"qa-rag-unvalidated-{rag.suffix}",
                "modality": "text",
                "task_type": "llm-pretrain",
                "dataset_format": "raw-text",
            },
        ),
        201,
    )
    rag.datasets["unvalidated"] = dataset
    response = api.post(
        "/v1/rag/corpora",
        json={**base, "dataset_version_id": dataset["latest_version"]["id"]},
    )
    assert response.status_code == 422 and code_of(response) == "version_not_ready"
    # Olmayan versiyon.
    response = api.post("/v1/rag/corpora", json={**base, "dataset_version_id": str(uuid.uuid4())})
    assert response.status_code == 404


def test_whitespace_only_field_gives_empty_corpus(rag: Rag) -> None:
    rows = [
        {"text": "Bu satirin metni yeterince uzun ve gecerlidir, ama bos alan var.", "bos": "   "}
    ] * 3
    version = rag.dataset_version("blank", rows)
    response = rag.api.post(
        "/v1/rag/corpora",
        json={
            "project_id": rag.project["id"],
            "name": f"qa-blank-{rag.suffix}",
            "dataset_version_id": version,
            "text_field": "bos",
        },
    )
    assert response.status_code == 422
    assert response.json()["code"] == "empty_corpus"


def test_default_overlap_on_real_text(rag: Rag, dolly: dict[str, Any]) -> None:
    """Varsayilan 512/64 ayari gercek Turkce metinde cakismayi ne kadar uyguluyor?"""
    preview = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={
                "project_id": rag.project["id"],
                "dataset_version_id": rag.versions["dolly"],
                "chunk_size": 512,
                "chunk_overlap": 64,
                "sample_rows": 400,
            },
        )
    )
    chunks = rag.chunks(dolly["id"])
    boundaries = shared = 0
    for previous, following in pairwise(chunks):
        if previous["source_row"] != following["source_row"]:
            continue
        boundaries += 1
        shared += int(
            any(
                previous["text"].endswith(following["text"][:n])
                for n in range(12, min(len(previous["text"]), len(following["text"])))
            )
        )
    record(
        "dolly.default_overlap",
        {
            "preview_ratio": preview["overlap_effective_ratio"],
            "measured_ratio_within_docs": round(shared / max(1, boundaries), 3),
            "boundaries": boundaries,
            "warnings": preview["warnings"],
        },
    )
    # Onizleme olcumu ile gercek parcalar tutarli olmali.
    assert preview["is_estimate"] is False
    assert preview["estimated_total_chunks"] == dolly["chunk_count"]


# =============================================================================
# 3. Indeksler
# =============================================================================


def test_index_minilm_ready_and_vectors_stored(rag: Rag, dolly: dict[str, Any]) -> None:
    posted = rag.create_index("dolly", "minilm", model_ref=MINILM, normalized=True)
    # Olusturma aninda boyut bir YER TUTUCUDUR (gercegi worker yazar).
    assert posted["status"] == "pending" and posted["dimensions"] == 384
    index = rag.wait_index("minilm", timeout=1200)
    assert index["status"] == "ready", index.get("error_message")
    assert index["dimensions"] == 384
    assert index["embedded_count"] == dolly["chunk_count"]
    assert index["container_log"] and "384" in index["container_log"]
    record(
        "index.minilm.throughput_chunks_per_s",
        round(dolly["chunk_count"] / max(index["_worker_seconds"], 0.1), 1),
    )

    sample = list(range(0, dolly["chunk_count"], max(1, dolly["chunk_count"] // 25)))[:25]
    vectors = db_vectors(index["id"], sample)
    assert len(vectors) == len(sample)
    for vector in vectors.values():
        assert len(vector) == MAX_DIM  # pgvector kolonu sabit 1536
        assert all(v == 0.0 for v in vector[384:])  # sifir dolgu
        assert abs(math.sqrt(sum(v * v for v in vector)) - 1.0) < 1e-3
    # Platformun gommesi = parca metninin (baglam dahil) ayni modelle gommesi.
    chunks = {c["ordinal"]: c["text"] for c in rag.chunks(dolly["id"])}
    local = local_embed(MINILM, {"chunks": [chunks[o] for o in sample]})
    sims = [cosine(vectors[o][:384], v) for o, v in zip(sample, local["chunks"], strict=True)]
    record("index.minilm.platform_vs_local_cos_min", round(min(sims), 6))
    assert min(sims) > 0.999


def test_very_large_chunks_and_model_truncation(rag: Rag, dolly: dict[str, Any]) -> None:
    """chunk_size=4000: korpus kurulur; ama MiniLM (128 token) parcanin cogunu GORMEZ."""
    corpus = rag.corpus(
        "dolly-4000",
        "dolly",
        rag.dolly_docs,
        text_field="text",
        chunk_size=4000,
        chunk_overlap=0,
    )
    big = rag.chunks(corpus["id"])
    assert max(len(c["text"]) for c in big) <= 4000
    assert corpus["chunk_count"] == len(rag.dolly_docs)  # her belge <= 2500 karakter
    default = rag.chunks(dolly["id"])
    sample_default = [c["text"] for c in default[:200]]
    sample_big = [c["text"] for c in big[:200]]
    stats: dict[str, Any] = {}
    # Yerel hesap cevrimdisidir ve platformun indirdigi dosyalari okur. Temiz
    # kurulumda model henuz inmemis olur ve test atlanir: MiniLM'i ustteki
    # indeks testi indirir (bu test o yuzden ondan sonra gelir), e5-small'i bu satir.
    e5_small_index(rag)
    for model in (MINILM, E5_SMALL):
        info = local_embed(model, count_tokens=sample_default + sample_big)
        limit = info["max_seq_length"]
        counts = info["token_counts"]
        default_counts, big_counts = counts[: len(sample_default)], counts[len(sample_default) :]
        stats[model] = {
            "max_seq_length": limit,
            "chunk512_truncated_ratio": round(
                sum(n > limit for n in default_counts) / len(default_counts), 3
            ),
            "chunk512_tokens_p50": statistics.median(default_counts),
            "chunk4000_truncated_ratio": round(
                sum(n > limit for n in big_counts) / len(big_counts), 3
            ),
            "chunk4000_seen_fraction_mean": round(
                statistics.mean(min(1.0, limit / n) for n in big_counts), 3
            ),
        }
    record("truncation", stats)
    # Platform bunu hicbir yerde soylemiyor (onizleme uyarisi, indeks alani yok).
    preview = rag.api.ok(
        rag.api.post(
            "/v1/rag/chunk-preview",
            json={
                "project_id": rag.project["id"],
                "dataset_version_id": rag.versions["dolly"],
                "chunk_size": 4000,
                "chunk_overlap": 0,
            },
        )
    )
    record("dolly4000.preview_warnings", preview["warnings"])
    assert stats[MINILM]["chunk4000_truncated_ratio"] > 0.5


def test_index_count_matches_db(rag: Rag, dolly: dict[str, Any]) -> None:
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    rows = psql(
        "SELECT count(*), count(DISTINCT e.chunk_id) FROM rag_embeddings e "
        f"WHERE e.index_id = '{index['id']}';"
    ).split("\t")
    assert int(rows[0]) == int(rows[1]) == dolly["chunk_count"]


def test_pgvector_column_and_hnsw_index() -> None:
    column = psql(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'rag_embeddings'::regclass AND attname = 'embedding';"
    ).strip()
    assert column == "vector(1536)"
    indexes = psql("SELECT indexname, indexdef FROM pg_indexes WHERE tablename='rag_embeddings';")
    record("pg.rag_embeddings_indexes", indexes.strip().splitlines())
    assert "USING hnsw (embedding vector_cosine_ops)" in indexes
    gin = psql("SELECT indexdef FROM pg_indexes WHERE indexname='ix_rag_chunks_text_search';")
    assert "gin" in gin.lower()
    # GUC'lar eklenti kutuphanesi oturumda yuklenince tanimlanir.
    settings = psql("SELECT '[1]'::vector; SHOW hnsw.ef_search; SHOW hnsw.iterative_scan;").split()
    record("pg.hnsw_settings", {"ef_search": settings[-2], "iterative_scan": settings[-1]})
    record("pg.vector_version", psql("SELECT extversion FROM pg_extension WHERE extname='vector';"))


def test_normalize_flag(rag: Rag, dolly: dict[str, Any]) -> None:
    """normalized=False vektorler birim uzunlukta degil; kosinus siralamasi degismez."""
    index = rag.ready_index(
        "dolly", "minilm-nonorm", timeout=1200, model_ref=MINILM, normalized=False
    )
    assert index["normalized"] is False
    vectors = db_vectors(index["id"], list(range(0, 60, 3)))
    norms = [math.sqrt(sum(v * v for v in vec)) for vec in vectors.values()]
    record("index.minilm_nonorm.norms", [round(n, 3) for n in norms[:10]])
    assert any(abs(n - 1.0) > 0.05 for n in norms)
    reference = db_vectors(rag.indexes["minilm"]["id"], list(vectors))
    for ordinal, vector in vectors.items():
        assert cosine(vector[:384], reference[ordinal][:384]) > 0.9999


def e5_small_index(rag: Rag) -> dict[str, Any]:
    """Katalogdaki e5-small ile dolly indeksi: model platformun onbellegine bu isle iner."""
    catalog = rag.api.ok(rag.api.get("/v1/base-models", params={"limit": 200}))
    items = catalog["items"] if isinstance(catalog, dict) else catalog
    entry = next((m for m in items if m.get("hf_id") == E5_SMALL), None)
    if entry is None:
        pytest.skip("katalogda e5-small yok")
    return rag.ready_index("dolly", "e5-small", timeout=1800, base_model_id=entry["id"])


def test_index_e5_small_from_catalog(rag: Rag, dolly: dict[str, Any]) -> None:
    index = e5_small_index(rag)
    assert index["model_ref"] == E5_SMALL
    assert index["dimensions"] == 384
    assert index["embedded_count"] == dolly["chunk_count"]


def test_index_e5_base(rag: Rag, dolly: dict[str, Any]) -> None:
    index = rag.ready_index("dolly", "e5-base", timeout=2400, model_ref=E5_BASE)
    assert index["dimensions"] == 768
    assert index["embedded_count"] == dolly["chunk_count"]


def test_e5_passage_prefix_applied(rag: Rag, dolly: dict[str, Any]) -> None:
    label = "e5-base" if "e5-base" in rag.indexes else "e5-small"
    if label not in rag.indexes:
        pytest.skip("e5 indeksi yok")
    index = rag.indexes[label]
    model = index["model_ref"]
    sample = [0, 5, 10, 15, 20]
    vectors = db_vectors(index["id"], sample)
    chunks = {c["ordinal"]: c["text"] for c in rag.chunks(dolly["id"])}
    texts = [chunks[o] for o in sample]
    local = local_embed(model, {"plain": texts, "prefixed": [f"passage: {t}" for t in texts]})
    dim = len(local["plain"][0])
    plain = [cosine(vectors[o][:dim], v) for o, v in zip(sample, local["plain"], strict=True)]
    prefixed = [cosine(vectors[o][:dim], v) for o, v in zip(sample, local["prefixed"], strict=True)]
    record(f"e5_prefix.{label}", {"cos_plain": plain, "cos_prefixed": prefixed})
    assert min(prefixed) > 0.999, "platform vektoru 'passage: ' onekli gomme ile eslesmiyor"


def test_index_bge_m3(rag: Rag, dolly: dict[str, Any]) -> None:
    if not HEAVY:
        pytest.skip("RAG_QA_HEAVY=0")
    index = rag.ready_index("dolly", "bge-m3", timeout=3600, model_ref=BGE_M3)
    assert index["dimensions"] == 1024
    assert index["embedded_count"] == dolly["chunk_count"]
    vectors = db_vectors(index["id"], [0, 1, 2])
    for vector in vectors.values():
        assert any(v != 0.0 for v in vector[1000:1024])
        assert all(v == 0.0 for v in vector[1024:])


def test_reindex_same_model_is_deterministic(rag: Rag, dolly: dict[str, Any]) -> None:
    """Yeniden indeksleme: ayni etiket 409 (yeniden kurma ucu yok); yeni etiketle ayni vektorler."""
    first = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    response = rag.api.post(
        f"/v1/rag/corpora/{dolly['id']}/indexes", json={"label": "minilm", "model_ref": MINILM}
    )
    assert response.status_code == 409 and response.json()["code"] == "index_exists"
    second = rag.ready_index("dolly", "minilm-reindex", timeout=1200, model_ref=MINILM)
    sample = [0, 7, 99, 300]
    a, b = db_vectors(first["id"], sample), db_vectors(second["id"], sample)
    for ordinal in sample:
        assert cosine(a[ordinal][:384], b[ordinal][:384]) > 0.9999
    record("reindex.minilm_worker_seconds", [first["_worker_seconds"], second["_worker_seconds"]])


def test_index_invalid_model_fails_with_clear_error(rag: Rag, synth: dict[str, Any]) -> None:
    rag.create_index("synth", "invalid-model", model_ref="qa-yok/boyle-bir-model-yok-rag-7781")
    index = rag.wait_index("invalid-model", timeout=900)
    assert index["status"] == "failed"
    message = (index.get("error_message") or "") + (index.get("container_log") or "")
    assert index["container_log"], "konteyner ciktisi saklanmamis"
    assert "boyle-bir-model-yok" in message
    assert index["embedded_count"] == 0
    record("invalid_model.message", index["error_message"][:800])


def test_index_error_message_contains_root_cause(rag: Rag, synth: dict[str, Any]) -> None:
    if "invalid-model" not in rag.indexes:
        pytest.skip("gecersiz model indeksi yok")
    index = rag.indexes["invalid-model"]
    if index.get("status") != "failed":
        index = rag.wait_index("invalid-model", timeout=900)
    # Platformun kok neden cikaricisi (noktali adlar dahil): sentence-transformers
    # 5 eksik depoyu `huggingface_hub.errors.RepositoryNotFoundError` olarak
    # birakir; 3.x'te transformers onu `OSError`'a sariyordu.
    from app.workers.rag_runner import root_cause

    log = index["container_log"] or ""
    cause = root_cause(log)
    assert cause, ("konteyner ciktisinda istisna satiri yok", log[-1500:])
    record("invalid_model.root_cause", cause[:300])
    assert cause[:120] in index["error_message"]


def test_index_turkish_embedding_v3(rag: Rag, synth: dict[str, Any]) -> None:
    """turkish-embedding-v3 (Gemma3 gomme katmani, 2560 boyut): yuklenebiliyor mu?

    Boyut 1536'yi astigi icin hazir olsa bile kolona sigmazdi; sonuc kaydedilir.
    """
    if not HEAVY:
        pytest.skip("RAG_QA_HEAVY=0")
    rag.create_index("synth", "tr-emb-v3", model_ref=TR_EMB)
    index = rag.wait_index("tr-emb-v3", timeout=3600)
    record(
        "tr_emb_v3",
        {
            "status": index["status"],
            "error": (index.get("error_message") or "")[:1500],
            "log_tail": (index.get("container_log") or "")[-1500:],
            "worker_seconds": index.get("_worker_seconds"),
        },
    )
    if index["status"] == "ready":
        assert index["dimensions"] <= MAX_DIM
        assert index["embedded_count"] == synth["chunk_count"]
    else:
        assert index["error_message"]
        assert index["embedded_count"] == 0


def test_host_path_model_ref_is_rejected(rag: Rag, synth: dict[str, Any]) -> None:
    """Model referansi olarak HOST dosya yolu artik kabul edilmez (BUG-rag-16).

    Eskiden bu test 1600 boyutlu yerel bir modeli host yoluyla yukleyip
    pgvector kolon siniri (1536) hatasini olcuyordu; yani host yolunun
    yuklenebildigini de gosteriyordu. Boyut siniri artik birim testlerde
    (tests/test_rag*.py) dogrulanir; burada guvenlik kurali olculur.
    """
    corpus = rag.corpora["synth"]
    for ref in ("/srv/modeller/wide-1600", "~/modeller/x", "../volumes/workspaces/x"):
        response = rag.api.post(
            f"/v1/rag/corpora/{corpus['id']}/indexes",
            json={"label": f"yol-{abs(hash(ref)) % 1000}", "model_ref": ref},
        )
        assert response.status_code == 422, (ref, response.text)
        assert response.json()["code"] == "invalid_model_ref"


# =============================================================================
# 4. Sorgu kumesi ve degerlendirme
# =============================================================================


def test_query_set_validation(rag: Rag, dolly: dict[str, Any], dolly_queries: dict) -> None:
    api = rag.api
    url = f"/v1/rag/corpora/{dolly['id']}/query-sets"
    assert dolly_queries["query_count"] == 52
    response = api.post(
        url,
        json={"name": "qa-bad", "queries": [{"query": "x", "relevant_chunk_ordinals": [10**6]}]},
    )
    assert response.status_code == 422 and response.json()["code"] == "ordinal_out_of_range"
    response = api.post(
        url,
        json={"name": "qa-bad", "queries": [{"query": "x", "relevant_chunk_ordinals": [-1]}]},
    )
    assert response.status_code == 422
    assert api.post(url, json={"name": "qa-bad", "queries": []}).status_code == 422
    response = api.post(url, json={"name": "qa-bad", "queries": [{"query": "   "}]})
    assert response.status_code == 422
    too_many = {"query": "x", "relevant_chunk_ordinals": list(range(201))}
    assert api.post(url, json={"name": "qa-bad", "queries": [too_many]}).status_code == 422
    response = api.post(url, json={"name": dolly_queries["name"], "queries": [{"query": "x"}]})
    assert response.status_code == 409


def _check_per_query(detail: dict[str, Any], queries: list[dict[str, Any]], full: bool) -> None:
    per_query = detail["per_query_json"]
    assert len(per_query) == len(queries)
    for entry, source in zip(per_query, queries, strict=True):
        assert entry["query"] == source["query"].strip()
        assert entry["relevant"] == sorted(set(source.get("relevant_chunk_ordinals") or []))
        assert len(entry["retrieved"]) == len(set(entry["retrieved"]))
        assert len(entry["scores"]) == len(entry["retrieved"])
        assert entry["scores"] == sorted(entry["scores"], reverse=True)
        assert entry["hit"] == bool(set(entry["retrieved"]) & set(entry["relevant"]))
        if full:
            assert len(entry["retrieved"]) == detail["top_k"]


def test_eval_vector_metrics_match_independent_computation(rag: Rag, dolly_queries: dict) -> None:
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    detail = rag.evaluate(
        "minilm-vector",
        index_id=index["id"],
        query_set_id=dolly_queries["id"],
        top_k=10,
        retrieval_mode="vector",
    )
    assert detail["status"] == "completed", detail.get("error_message")
    results = detail["results_json"]
    assert results["evaluated_queries"] == 50.0  # ilgilisi olmayan 2 sorgu atlanir
    assert {"recall@1", "recall@3", "recall@5", "recall@10", "ndcg@10", "mrr@10"} <= set(results)
    # Uzunluk (== top_k) kontrolu BUG-rag-10 testinde; burada yalnizca metrik dogrulugu.
    _check_per_query(detail, dolly_queries["_queries"], full=False)
    assert_metrics_match(results, detail["per_query_json"])
    # Makullik: cok dilli MiniLM, Turkce Vikipedi sorularinda kaynagi cogunlukla bulur.
    assert results["hit_rate@10"] >= 0.6, results
    assert results["recall@10"] >= results["recall@5"] >= results["recall@1"]


def test_eval_keyword_and_hybrid(rag: Rag, dolly_queries: dict) -> None:
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    common = {"index_id": index["id"], "query_set_id": dolly_queries["id"]}
    vector20 = rag.evaluate("minilm-vector-20", top_k=20, retrieval_mode="vector", **common)
    keyword20 = rag.evaluate("minilm-keyword-20", top_k=20, retrieval_mode="keyword", **common)
    hybrid = rag.evaluate("minilm-hybrid", top_k=10, retrieval_mode="hybrid", **common)
    for detail in (vector20, keyword20, hybrid):
        assert detail["status"] == "completed", detail.get("error_message")
        _check_per_query(detail, dolly_queries["_queries"], full=False)
        assert_metrics_match(detail["results_json"], detail["per_query_json"])
    # Hibrit = iki listenin (her biri 2*top_k) RRF birlesimi; bagimsiz yeniden hesap.
    mismatches = 0
    for v, k, h in zip(
        vector20["per_query_json"],
        keyword20["per_query_json"],
        hybrid["per_query_json"],
        strict=True,
    ):
        fused = rrf([v["retrieved"], k["retrieved"]], top_k=10)
        if [o for o, _ in fused] != h["retrieved"]:
            mismatches += 1
        else:
            assert [s for _, s in fused] == h["scores"]
    record("hybrid.rrf_order_mismatches", mismatches)
    # ts_rank_cd esitliklerinde LIMIT siniri belirsizdir (ORDER BY'da ikincil anahtar yok).
    assert mismatches <= 5
    empty = sum(1 for q in keyword20["per_query_json"] if not q["retrieved"])
    record("keyword.empty_result_queries", {"empty": empty, "total": 52})
    record(
        "keyword.runs_embedding_container",
        "sorgu gomme" in (keyword20.get("container_log") or ""),
    )


def test_eval_keyword_style_queries(rag: Rag, dolly_kw_queries: dict) -> None:
    """Ozel ad sorgularinda anahtar kelime ve hibrit gercekten sonuc uretir."""
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    common = {"index_id": index["id"], "query_set_id": dolly_kw_queries["id"], "top_k": 10}
    table = {}
    for mode in ("keyword", "vector", "hybrid"):
        detail = rag.evaluate(f"kw-{mode}", retrieval_mode=mode, **common)
        assert detail["status"] == "completed", detail.get("error_message")
        _check_per_query(detail, dolly_kw_queries["_queries"], full=False)
        assert_metrics_match(detail["results_json"], detail["per_query_json"])
        table[mode] = {
            k: detail["results_json"][k] for k in ("recall@1", "recall@10", "mrr@10", "ndcg@10")
        }
        table[mode]["empty_queries"] = sum(
            1 for q in detail["per_query_json"] if not q["retrieved"]
        )
    record("keyword_style.metrics", {"queries": dolly_kw_queries["query_count"], **table})
    assert table["keyword"]["empty_queries"] < dolly_kw_queries["query_count"]


def _sql_text_array(items: tuple[str, ...]) -> str:
    quoted = ",".join("'" + item.replace("'", "''") + "'" for item in items)
    return f"ARRAY[{quoted}]::text[]" if items else "ARRAY[]::text[]"


def test_keyword_scores_match_postgres_ts_rank(rag: Rag, dolly: dict) -> None:
    """Anahtar kelime puanlari = Postgres ts_rank_cd; esitlik bagi haric sira ayni.

    Sorgu, API'nin kurali ile terimlere ayrilir (Turkce katlama, soru
    kelimeleri atilir, onek eslemesi; BUG-rag-5). Puan ise burada Postgres'te
    katlanmis belge uzerinde YENIDEN hesaplanir: API'nin dondurdugu sayilar
    ve sira bununla birebir ayni olmali.
    """
    from app.services.rag import parse_keyword_query

    detail = rag.evaluations.get("kw-keyword") or rag.evaluations.get("minilm-keyword-20")
    if detail is None:
        pytest.skip("keyword degerlendirmesi yok")
    entries = [e for e in detail["per_query_json"] if e["retrieved"]]
    if not entries:
        pytest.skip("hic anahtar kelime sonucu yok")
    document = "to_tsvector('simple', rag_search_fold(text))"
    statements = []
    for entry in entries:
        parsed = parse_keyword_query(entry["query"])
        tsquery = (
            "(SELECT string_agg(part, ' | ') FROM ("
            "SELECT quote_literal(term) || ':*' AS part "
            f"FROM unnest({_sql_text_array(parsed.prefixes)}) AS term UNION ALL "
            "SELECT '(' || CAST(plainto_tsquery('simple', word) AS text) || ')' "
            f"FROM unnest({_sql_text_array(parsed.exact_words)}) AS word "
            "WHERE numnode(plainto_tsquery('simple', word)) > 0) AS parts)"
        )
        statements.append(
            "SELECT ordinal, round(ts_rank_cd("
            f"{document}, CAST({tsquery} AS tsquery))::numeric, 6) "
            f"FROM rag_chunks WHERE corpus_id = '{dolly['id']}' "
            f"AND {document} @@ CAST({tsquery} AS tsquery) "
            "ORDER BY 2 DESC, ordinal LIMIT 500;\n\\echo @@@\n"
        )
    blocks = psql("".join(statements)).split("@@@")
    for entry, block in zip(entries, blocks, strict=False):
        expected = {
            int(o): float(v)
            for o, v in (line.split("\t") for line in block.strip().splitlines() if line)
        }
        for ordinal, score in zip(entry["retrieved"], entry["scores"], strict=True):
            assert abs(expected[ordinal] - score) < 1e-6, (entry["query"], ordinal)
        top = sorted(expected.values(), reverse=True)[: len(entry["scores"])]
        assert [round(v, 6) for v in top] == entry["scores"]
    record("keyword.checked_queries", len(entries))


def test_keyword_turkish_case_folding(rag: Rag, synth: dict[str, Any]) -> None:
    index = rag.ready_index("synth", "synth-minilm", timeout=900, model_ref=MINILM)
    chunks = rag.chunks(synth["id"])
    target = [c["ordinal"] for c in chunks if "Işığın boşluktaki hızı" in c["text"]]
    queries = [
        {"query": "boşluktaki hızı", "relevant_chunk_ordinals": target},  # kontrol
        {"query": "ışığın boşluktaki hızı", "relevant_chunk_ordinals": target},
        {
            "query": "IĞDIR'IN İKLİMİ",
            "relevant_chunk_ordinals": [
                c["ordinal"] for c in chunks if "Iğdır'ın iklimi" in c["text"]
            ],
        },
    ]
    query_set = rag.query_set("synth-case", "synth", queries)
    detail = rag.evaluate(
        "synth-keyword-case",
        index_id=index["id"],
        query_set_id=query_set["id"],
        top_k=5,
        retrieval_mode="keyword",
    )
    assert detail["status"] == "completed", detail.get("error_message")
    hits = [q["hit"] for q in detail["per_query_json"]]
    record("keyword.turkish_case_hits", hits)
    assert hits[0], "kontrol sorgusu bile bulunamadi"
    assert all(hits), hits


def test_metrics_not_reported_beyond_top_k(rag: Rag, dolly_queries: dict) -> None:
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    detail = rag.evaluate(
        "minilm-vector-k2",
        index_id=index["id"],
        query_set_id=dolly_queries["id"],
        top_k=2,
        retrieval_mode="vector",
    )
    assert detail["status"] == "completed"
    assert_metrics_match(detail["results_json"], detail["per_query_json"])
    beyond = sorted(k for k in detail["results_json"] if "@" in k and int(k.split("@")[1]) > 2)
    record("metrics.beyond_top_k_keys", beyond)
    assert not beyond, beyond


def test_eval_top_k_100(rag: Rag, dolly_queries: dict) -> None:
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    detail = rag.evaluate(
        "minilm-vector-100",
        index_id=index["id"],
        query_set_id=dolly_queries["id"],
        top_k=100,
        retrieval_mode="vector",
    )
    assert detail["status"] == "completed"
    _check_per_query(detail, dolly_queries["_queries"], full=False)  # eksiksizlik: BUG-rag-10 testi
    assert_metrics_match(detail["results_json"], detail["per_query_json"])
    assert detail["results_json"]["recall@100"] >= detail["results_json"]["recall@5"]
    # top_k=100 iken @10 metrigi YOK: arayuzun sabit METRIC_ORDER'i (recall@10,
    # ndcg@10, mrr@10) bu degerlendirmede bos kalir.
    record("metrics.keys_top_k_100", sorted(detail["results_json"]))


def _plan_uses_hnsw(index_id: str, vector: list[float], top_k: int) -> bool:
    padded = vector + [0.0] * (MAX_DIM - len(vector))
    literal = "[" + ",".join(f"{v:.7f}" for v in padded) + "]"
    plan = psql(
        "EXPLAIN (FORMAT JSON) SELECT c.ordinal, e.embedding <=> "
        f"'{literal}'::vector AS d FROM rag_chunks c JOIN rag_embeddings e "
        f"ON e.chunk_id = c.id WHERE e.index_id = '{index_id}' ORDER BY d LIMIT {top_k};"
    )
    return "ix_rag_embeddings_vector" in plan


def test_eval_other_models(rag: Rag, dolly_queries: dict) -> None:
    """Ayni korpus + ayni sorgular: modeller arasi metrik (kalibrasyon kaydi)."""
    labels = ["minilm-nonorm", "e5-small", "e5-base"] + (["bge-m3"] if HEAVY else [])
    table = {}
    for label in labels:
        index = rag.indexes.get(label)
        if index is None or index.get("status") != "ready":
            continue
        detail = rag.evaluate(
            f"{label}-vector",
            index_id=index["id"],
            query_set_id=dolly_queries["id"],
            top_k=10,
            retrieval_mode="vector",
        )
        assert detail["status"] == "completed", detail.get("error_message")
        assert_metrics_match(detail["results_json"], detail["per_query_json"])
        table[label] = {k: detail["results_json"][k] for k in ("recall@10", "mrr@10", "ndcg@10")}
    base = rag.evaluations["minilm-vector"]["results_json"]
    table["minilm"] = {k: base[k] for k in ("recall@10", "mrr@10", "ndcg@10")}
    record("models.vector_metrics", table)
    if "minilm-nonorm" in table:
        # Kosinus normalize edilmis/edilmemis vektorde aynidir: siralama degismemeli.
        normal = rag.evaluations["minilm-vector"]["per_query_json"]
        nonorm = rag.evaluations["minilm-nonorm-vector"]["per_query_json"]
        same = sum(a["retrieved"] == b["retrieved"] for a, b in zip(normal, nonorm, strict=True))
        # Vektor duzeyinde esitlik test_normalize_flag'de dogrulandi; buradaki fark
        # BUG-rag-10'un (HNSW + filtre) belirtisidir, ayrica kaydedilir.
        record("normalize.same_rankings", {"same": same, "queries": len(normal)})


def test_e5_prefix_impact_measured(rag: Rag, dolly: dict, dolly_queries: dict) -> None:
    """e5'i onekli kullanmanin etkisi: yerelde dogru onekle ayni metrikler."""
    label = "e5-base" if rag.indexes.get("e5-base", {}).get("status") == "ready" else "e5-small"
    evaluation = rag.evaluations.get(f"{label}-vector")
    if evaluation is None:
        pytest.skip("e5 degerlendirmesi yok")
    model = rag.indexes[label]["model_ref"]
    chunks = rag.chunks(dolly["id"])
    queries = [q["query"] for q in dolly_queries["_queries"]]
    local = local_embed(
        model,
        {
            "passages": [f"passage: {c['text']}" for c in chunks],
            "queries": [f"query: {q}" for q in queries],
        },
    )
    vectors = {c["ordinal"]: v for c, v in zip(chunks, local["passages"], strict=True)}
    exact = exact_topk(local["queries"], vectors, 10)
    per_query = [
        {
            "relevant": sorted(set(q.get("relevant_chunk_ordinals") or [])),
            "retrieved": [o for o, _ in hits],
        }
        for q, hits in zip(dolly_queries["_queries"], exact, strict=True)
    ]
    prefixed = independent_metrics(per_query, [1, 3, 5, 10])
    platform = evaluation["results_json"]
    comparison = {
        key: {"platform_no_prefix": platform[key], "local_with_prefix": round(prefixed[key], 6)}
        for key in ("recall@1", "recall@10", "mrr@10", "ndcg@10", "hit_rate@10")
    }
    record(f"e5_prefix_impact.{label}", comparison)


def test_rerankers(rag: Rag, dolly_queries: dict) -> None:
    """3 cross-encoder: aday kumesi degismez, sira ve skorlar reranker'dan gelir."""
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    vector20 = rag.evaluations.get("minilm-vector-20") or rag.evaluate(
        "minilm-vector-20",
        index_id=index["id"],
        query_set_id=dolly_queries["id"],
        top_k=20,
        retrieval_mode="vector",
    )
    names = ["ms-marco", "mmarco"] + (["bge-reranker"] if HEAVY else [])
    table = {}
    for name in names:
        detail = rag.evaluate(
            f"minilm-rerank-{name}",
            index_id=index["id"],
            query_set_id=dolly_queries["id"],
            top_k=10,
            retrieval_mode="vector",
            rerank_top_n=20,
            reranker_model_ref=RERANKERS[name],
            timeout=3600,
        )
        assert detail["status"] == "completed", detail.get("error_message")
        assert detail["reranker_model_ref"] == RERANKERS[name]
        assert "yeniden siralama" in (detail.get("container_log") or "")
        _check_per_query(
            detail, dolly_queries["_queries"], full=False
        )  # eksiksizlik: BUG-rag-10 testi
        assert_metrics_match(detail["results_json"], detail["per_query_json"])
        reordered = 0
        for reranked, base in zip(
            detail["per_query_json"], vector20["per_query_json"], strict=True
        ):
            # Yeniden siralanan 10, vektor aramasinin ilk 20'sinin alt kumesidir.
            assert set(reranked["retrieved"]) <= set(base["retrieved"])
            reordered += int(reranked["retrieved"] != base["retrieved"][:10])
        assert reordered > 0, "reranker siralamayi hic degistirmedi"
        table[name] = {
            **{k: detail["results_json"][k] for k in ("recall@1", "mrr@10", "ndcg@10")},
            "wall_seconds": detail["_wall_seconds"],
            "reordered_queries": reordered,
        }
    base = rag.evaluations["minilm-vector"]["results_json"]
    table["none"] = {k: base[k] for k in ("recall@1", "mrr@10", "ndcg@10")}
    record("rerankers", table)


def test_reranker_invalid_model_fails(rag: Rag, dolly_queries: dict) -> None:
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    detail = rag.evaluate(
        "minilm-rerank-invalid",
        index_id=index["id"],
        query_set_id=dolly_queries["id"],
        top_k=5,
        rerank_top_n=5,
        reranker_model_ref="qa-yok/boyle-bir-reranker-yok",
    )
    assert detail["status"] == "failed"
    assert detail["error_message"]
    assert detail["results_json"] == {}


def test_evaluation_validation_errors(rag: Rag, dolly: dict, dolly_queries: dict) -> None:
    api = rag.api
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    base = {"index_id": index["id"], "query_set_id": dolly_queries["id"]}
    response = api.post(
        "/v1/rag/evaluations",
        json={**base, "top_k": 10, "rerank_top_n": 5, "reranker_model_ref": RERANKERS["mmarco"]},
    )
    assert response.status_code == 422 and response.json()["code"] == "invalid_rerank_top_n"
    for bad in ({"top_k": 0}, {"top_k": 101}, {"retrieval_mode": "bm25"}, {"rerank_top_n": 201}):
        assert api.post("/v1/rag/evaluations", json={**base, **bad}).status_code == 422, bad
    assert (
        api.post("/v1/rag/evaluations", json={**base, "index_id": str(uuid.uuid4())}).status_code
        == 404
    )
    # Baska korpusun sorgu kumesi.
    synth_set = rag.query_sets.get("synth-case")
    if synth_set is not None:
        response = api.post("/v1/rag/evaluations", json={**base, "query_set_id": synth_set["id"]})
        assert response.status_code == 422 and response.json()["code"] == "corpus_mismatch"
    # Hazir olmayan indeks (kucuk korpusta, hemen ardindan).
    pending = rag.create_index("synth", "pending-probe", model_ref=MINILM)
    response = api.post("/v1/rag/evaluations", json={**base, "index_id": pending["id"]})
    assert response.status_code == 409 and response.json()["code"] == "index_not_ready"
    rag.wait_index("pending-probe", timeout=1200)


def test_compare_two_models(rag: Rag, dolly_queries: dict) -> None:
    baseline = rag.evaluations["minilm-vector"]
    candidate_key = next(
        (k for k in ("bge-m3-vector", "e5-base-vector", "e5-small-vector") if k in rag.evaluations),
        None,
    )
    if candidate_key is None:
        pytest.skip("aday degerlendirme yok")
    candidate = rag.evaluations[candidate_key]
    body = rag.api.ok(
        rag.api.post(
            "/v1/rag/evaluations/compare",
            json={
                "baseline_evaluation_id": baseline["id"],
                "candidate_evaluation_id": candidate["id"],
            },
        )
    )
    comparison = body["comparison"]
    assert "evaluated_queries" not in comparison
    assert set(comparison) == set(baseline["results_json"]) - {"evaluated_queries"}
    for key, row in comparison.items():
        b, c = baseline["results_json"][key], candidate["results_json"][key]
        assert row["baseline"] == round(b, 6) and row["candidate"] == round(c, 6)
        assert abs(row["delta"] - round(c - b, 6)) <= 1e-6
        expected_rel = round((c - b) / b, 6) if b else 0.0
        assert abs(row["relative"] - expected_rel) <= 1e-6
    record(
        "compare.minilm_vs_" + candidate_key,
        {k: comparison[k] for k in ("recall@10", "mrr@10", "ndcg@10")},
    )
    # Farkli sorgu kumeleri reddedilir.
    other = next((e for k, e in rag.evaluations.items() if k == "synth-keyword-case"), None)
    if other is not None and other["status"] == "completed":
        response = rag.api.post(
            "/v1/rag/evaluations/compare",
            json={"baseline_evaluation_id": baseline["id"], "candidate_evaluation_id": other["id"]},
        )
        assert response.status_code == 422 and response.json()["code"] == "query_set_mismatch"
    failed = rag.evaluations.get("minilm-rerank-invalid")
    if failed is not None:
        response = rag.api.post(
            "/v1/rag/evaluations/compare",
            json={
                "baseline_evaluation_id": baseline["id"],
                "candidate_evaluation_id": failed["id"],
            },
        )
        assert response.status_code == 422
        assert response.json()["code"] == "evaluation_not_completed"


# =============================================================================
# 5. Model versiyonu yolu ve yetki
# =============================================================================


def _foreign_model_version(task_type: str) -> str | None:
    rows = psql(
        "SELECT mv.id FROM model_versions mv JOIN fine_tuned_models fm "
        "ON fm.id = mv.fine_tuned_model_id "
        f"WHERE fm.task_type = '{task_type}' AND NOT mv.is_mock "
        "ORDER BY mv.created_at DESC LIMIT 1;"
    ).strip()
    return rows or None


def test_foreign_model_version_rejected(rag: Rag, synth: dict[str, Any]) -> None:
    version_id = _foreign_model_version("embedding")
    if version_id is None:
        pytest.skip("gomme model versiyonu yok")
    response = rag.api.post(
        f"/v1/rag/corpora/{synth['id']}/indexes",
        json={"label": "foreign-version", "model_version_id": version_id},
    )
    if response.status_code == 201:
        index = response.json()
        index["_corpus_key"] = "synth"
        index["_posted_at"] = time.perf_counter()
        rag.indexes["foreign-version"] = index
    record("foreign_model_version.status_code", response.status_code)
    # Erisilemeyen projenin versiyonu 403/404; kullanicinin erisebildigi AMA
    # baska bir projenin versiyonu 422 `model_version_project_mismatch`
    # (assert_same_project). Hangisinin olusacagi yabanci versiyonun hangi
    # QA projesinden geldigine baglidir; ikisi de dogru redtir.
    assert response.status_code in (403, 404, 422), response.text[:300]
    if response.status_code == 422:
        assert response.json()["code"] == "model_version_project_mismatch", response.text[:300]


def test_index_from_fine_tuned_model_version_builds(rag: Rag, synth: dict[str, Any]) -> None:
    """BUG-rag-8 (duzeltildi): kendi egittiginiz gomme modeliyle indeks kurulur.

    Uctan uca: projede kucuk bir gomme ince ayari (MiniLM, birkac adim, gercek
    egitim) -> kosudan model versiyonu -> o versiyonla indeks. Eskiden indeks
    `model-version:<uuid>` referansini cozemiyor ve her seferinde dusuyordu.
    """
    api = rag.api
    listing = api.ok(api.get("/v1/base-models", params={"search": "MiniLM", "limit": 50}))
    rows = listing["items"] if isinstance(listing, dict) else listing
    base = next(
        (r for r in rows if r["hf_id"] in {MINILM, "sentence-transformers/all-MiniLM-L6-v2"}),
        None,
    )
    if base is None:
        pytest.skip("katalogda MiniLM taban modeli yok")

    triplets = [
        json.loads(line)
        for line in (ROOT / "scripts/demo_data/cyber_embedding_triplets.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[:60]
    ]
    dataset = api.ok(
        api.post(
            "/v1/datasets",
            json={
                "project_id": rag.project["id"],
                "name": f"qa-rag-triplet-{rag.suffix}",
                "modality": "text",
                "task_type": "embedding",
                "dataset_format": "embedding-triplet",
            },
        ),
        201,
    )
    version_id = dataset["latest_version"]["id"]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in triplets).encode()
    api.ok(
        api.post(
            f"/v1/dataset-versions/{version_id}/files",
            files={"file": ("triplets.jsonl", content, "application/x-ndjson")},
            data={"role": "raw"},
        ),
        201,
    )
    api.ok(api.post(f"/v1/dataset-versions/{version_id}/validate", json={}))

    def ready() -> dict[str, Any] | None:
        version = api.ok(api.get(f"/v1/dataset-versions/{version_id}"))
        if version["status"] == "invalid":
            raise AssertionError(version["validation_errors_json"][:3])
        return version if version["status"] == "ready" else None

    wait_until(ready, timeout=600, interval=2, what="triplet veri seti")

    job = api.ok(
        api.post(
            "/v1/training/jobs",
            json={
                "project_id": rag.project["id"],
                "name": f"qa-rag-gomme-{rag.suffix}",
                "template_key": "embedding-finetune",
                "config": {"max_steps": 4, "per_device_batch_size": 8},
                "dataset_version_id": version_id,
                "base_model_id": base["id"],
            },
        ),
        201,
    )
    final = wait_job(api, job["id"], timeout=1800)
    assert final["status"] == "completed", (final["status"], final.get("error_message"))
    model_version = api.ok(
        api.post(
            "/v1/model-versions",
            json={"model_name": f"qa-rag-gomme-{rag.suffix}", "source_run_id": final["run"]["id"]},
        ),
        201,
    )

    index = rag.ready_index(
        "synth", "fine-tuned-version", timeout=900, model_version_id=model_version["id"]
    )
    record(
        "model_version_index",
        {
            "model_ref": index["model_ref"],
            "status": index["status"],
            "embedding_info": index.get("embedding_info"),
            "error": (index.get("error_message") or "")[:600],
        },
    )
    assert index["model_ref"] == f"model-version:{model_version['id']}"
    assert index["status"] == "ready", index.get("error_message")
    assert index["embedded_count"] == len(rag.chunks(synth["id"]))
    # Host yolu yanita ve kayda sizmaz (worker calisma alanina indirir).
    assert "/workspace" not in json.dumps(index.get("embedding_info") or {})


def test_chunk_preview_cannot_read_foreign_dataset(
    rag: Rag, viewer: Api, qa_project: Callable[..., dict[str, Any]]
) -> None:
    """Viewer yalnizca A projesinin uyesi; B projesindeki veri setinin metnini okuyamamali."""
    secret_project = qa_project("rag-gizli")
    marker_text = "GIZLI-ANAHTAR-7731 bu cumle yalnizca B projesinde bulunur ve disari sizmamali."
    version = rag.dataset_version(
        "gizli", [{"text": marker_text}] * 2, project_id=secret_project["id"]
    )
    added = rag.api.post(f"/v1/projects/{rag.project['id']}/members", json={"email": viewer.email})
    assert added.status_code in (200, 201, 409), added.text
    # Kontrol: viewer B'nin versiyonunu dogrudan okuyamaz.
    assert viewer.get(f"/v1/dataset-versions/{version}").status_code in (403, 404)
    response = viewer.post(
        "/v1/rag/chunk-preview",
        json={"project_id": rag.project["id"], "dataset_version_id": version},
    )
    record(
        "idor.chunk_preview",
        {"status": response.status_code, "leaked": "GIZLI-ANAHTAR-7731" in response.text},
    )
    assert response.status_code in (403, 404), response.text[:300]
    assert "GIZLI-ANAHTAR-7731" not in response.text


def test_viewer_cannot_write(rag: Rag, viewer: Api, synth: dict[str, Any]) -> None:
    api = rag.api
    added = api.post(f"/v1/projects/{rag.project['id']}/members", json={"email": viewer.email})
    assert added.status_code in (200, 201, 409), added.text
    listed = viewer.get("/v1/rag/corpora", params={"project_id": rag.project["id"]})
    assert listed.status_code == 200 and listed.json()["total"] >= 1
    assert viewer.get(f"/v1/rag/corpora/{synth['id']}/chunks").status_code == 200
    attempts = {
        "corpus": viewer.post(
            "/v1/rag/corpora",
            json={
                "project_id": rag.project["id"],
                "name": "viewer-korpus",
                "dataset_version_id": rag.versions["synth"],
            },
        ),
        "index": viewer.post(
            f"/v1/rag/corpora/{synth['id']}/indexes",
            json={"label": "viewer", "model_ref": MINILM},
        ),
        "query_set": viewer.post(
            f"/v1/rag/corpora/{synth['id']}/query-sets",
            json={"name": "viewer", "queries": [{"query": "x"}]},
        ),
        "evaluation": viewer.post(
            "/v1/rag/evaluations",
            json={"index_id": str(uuid.uuid4()), "query_set_id": str(uuid.uuid4())},
        ),
        "delete": viewer.delete(
            f"/v1/rag/corpora/{synth['id']}", json={"confirm_name": synth["name"]}
        ),
    }
    codes = {name: response.status_code for name, response in attempts.items()}
    record("viewer.write_codes", codes)
    assert all(code == 403 for code in codes.values()), codes
    assert rag.api.get(f"/v1/rag/corpora/{synth['id']}").status_code == 200


# =============================================================================
# 6. Silme
# =============================================================================


def test_delete_requires_exact_name_and_cascades(rag: Rag) -> None:
    corpus = rag.corpus(
        "to-delete",
        "synth",
        synthetic_rows(),
        text_field="text",
        chunk_size=300,
        chunk_overlap=0,
    )
    index = rag.ready_index("to-delete", "delete-minilm", timeout=900, model_ref=MINILM)
    query_set = rag.query_set(
        "delete-set", "to-delete", [{"query": "çay hasadı", "relevant_chunk_ordinals": [0]}]
    )
    evaluation = rag.evaluate(
        "delete-eval", index_id=index["id"], query_set_id=query_set["id"], top_k=3
    )
    assert evaluation["status"] == "completed"
    url = f"/v1/rag/corpora/{corpus['id']}"
    response = rag.api.delete(url, json={"confirm_name": corpus["name"] + "x"})
    assert response.status_code == 422
    assert response.json()["code"] == "confirmation_mismatch"
    assert rag.api.delete(url, json={"confirm_name": corpus["name"].upper()}).status_code == 422
    assert rag.api.get(url).status_code == 200
    response = rag.api.delete(url, json={"confirm_name": corpus["name"], "reason": "test"})
    assert response.status_code == 200, response.text
    rag.corpora.pop("to-delete")
    assert rag.api.get(url).status_code == 404
    assert rag.api.get(f"{url}/chunks").status_code == 404
    assert rag.api.get(f"{url}/indexes").status_code == 404
    assert rag.api.get(f"/v1/rag/evaluations/{evaluation['id']}").status_code == 404
    left = (
        psql(
            f"SELECT (SELECT count(*) FROM rag_embeddings WHERE index_id = '{index['id']}'), "
            f"(SELECT count(*) FROM rag_chunks WHERE corpus_id = '{corpus['id']}');"
        )
        .strip()
        .split("\t")
    )
    assert left == ["0", "0"]
    # Ikinci silme: 404.
    assert rag.api.delete(url, json={"confirm_name": corpus["name"]}).status_code == 404


# =============================================================================
# 7. Performans
# =============================================================================


def _sql_latency(index_id: str, vectors: list[list[float]], top_k: int) -> dict[str, Any]:
    statements = []
    for vector in vectors:
        padded = vector + [0.0] * (MAX_DIM - len(vector))
        literal = "[" + ",".join(f"{v:.7f}" for v in padded) + "]"
        statements.append(
            "EXPLAIN (ANALYZE, FORMAT JSON) SELECT c.ordinal, e.embedding <=> "
            f"'{literal}'::vector AS d FROM rag_chunks c JOIN rag_embeddings e "
            f"ON e.chunk_id = c.id WHERE e.index_id = '{index_id}' ORDER BY d LIMIT {top_k};\n"
            "\\echo @@@\n"
        )
    output = psql("".join(statements), timeout=1200)
    totals, uses_hnsw, rows = [], 0, []
    for block in output.split("@@@"):
        block = block.strip()
        if not block:
            continue
        plan = json.loads(block)[0]
        totals.append(plan["Planning Time"] + plan["Execution Time"])
        text = json.dumps(plan)
        uses_hnsw += int("ix_rag_embeddings_vector" in text)
        rows.append(plan["Plan"].get("Actual Rows"))
    return {
        "p50_ms": round(percentile(totals, 50), 2),
        "p95_ms": round(percentile(totals, 95), 2),
        "max_ms": round(max(totals), 2),
        "queries": len(totals),
        "hnsw_plans": uses_hnsw,
        "min_rows": min(rows),
    }


def test_query_latency_small_corpus(rag: Rag, dolly_queries: dict) -> None:
    index = rag.ready_index("dolly", "minilm", model_ref=MINILM)
    queries = [q["query"] for q in dolly_queries["_queries"][:50]]
    local = local_embed(MINILM, {"queries": queries})
    stats = _sql_latency(index["id"], local["queries"], 10)
    record("latency.sql_top10.dolly_minilm", stats)
    # min_rows < 10 ve hnsw_plans > 0 ise BUG-rag-10 SQL duzeyinde de goruluyor.
    assert stats["queries"] == 50
    assert stats["p95_ms"] < 250


def test_perf_large_corpus(rag: Rag) -> None:
    """~5k parca: korpus kurma, indeksleme, SQL gecikmesi, top_k=100 eksiksizlik."""
    if not HEAVY:
        pytest.skip("RAG_QA_HEAVY=0")
    docs = load_dolly(1500)
    corpus = rag.corpus("perf", "perf", docs, text_field="text", chunk_size=300, chunk_overlap=0)
    assert corpus["chunk_count"] >= 4000
    index = rag.ready_index("perf", "perf-minilm", timeout=3600, model_ref=MINILM)
    assert index["embedded_count"] == corpus["chunk_count"]
    record(
        "perf.index",
        {
            "chunks": corpus["chunk_count"],
            "worker_seconds": index["_worker_seconds"],
            "chunks_per_second": round(corpus["chunk_count"] / index["_worker_seconds"], 1),
        },
    )
    chunks = rag.chunks(corpus["id"])
    by_row: dict[int, list[int]] = {}
    for chunk in chunks:
        by_row.setdefault(chunk["source_row"], []).append(chunk["ordinal"])
    rows = query_rows(docs, 50)
    queries = [
        {"query": docs[row]["question"], "relevant_chunk_ordinals": by_row[row]} for row in rows
    ]
    local = local_embed(MINILM, {"queries": [q["query"] for q in queries]})
    record("latency.sql_top10.perf_minilm", _sql_latency(index["id"], local["queries"], 10))
    stats100 = _sql_latency(index["id"], local["queries"], 100)
    record("latency.sql_top100.perf_minilm", stats100)

    query_set = rag.query_set("perf50", "perf", queries)
    before = psql(
        "SELECT idx_scan FROM pg_stat_user_indexes WHERE indexrelname IN "
        "('ix_rag_chunks_text_search', 'ix_rag_embeddings_vector') ORDER BY indexrelname;"
    ).split()
    vector = rag.evaluate(
        "perf-vector-100",
        index_id=index["id"],
        query_set_id=query_set["id"],
        top_k=100,
        retrieval_mode="vector",
    )
    keyword = rag.evaluate(
        "perf-keyword-10",
        index_id=index["id"],
        query_set_id=query_set["id"],
        top_k=10,
        retrieval_mode="keyword",
    )
    after = psql(
        "SELECT idx_scan FROM pg_stat_user_indexes WHERE indexrelname IN "
        "('ix_rag_chunks_text_search', 'ix_rag_embeddings_vector') ORDER BY indexrelname;"
    ).split()
    record(
        "perf.index_scans_delta",
        {
            "gin_text_search": int(after[0]) - int(before[0]),
            "hnsw_vector": int(after[1]) - int(before[1]),
        },
    )
    record(
        "perf.eval_wall_seconds",
        {"vector100": vector["_wall_seconds"], "keyword10": keyword["_wall_seconds"]},
    )
    assert vector["status"] == keyword["status"] == "completed"
    assert_metrics_match(vector["results_json"], vector["per_query_json"])
    # Eksik sonuc (< top_k) BUG-rag-10'un belirtisidir; o testte dogrulanir, burada kaydedilir.
    short = [len(q["retrieved"]) for q in vector["per_query_json"] if len(q["retrieved"]) < 100]
    record("perf.vector100_short_results", short)


def test_vector_search_is_exact(rag: Rag) -> None:
    """Platformun top-10'u = DB vektorleri uzerinde TAM kosinus top-10.

    Kosul: tablonun buyuk kismini tutan bir indeks + guncel istatistik. Autovacuum
    ANALYZE'i beklenir; planlayici LIMIT 10 icin HNSW'yi secer. Secmezse test atlanir.
    """
    if "perf-minilm" not in rag.indexes or "perf50" not in rag.query_sets:
        pytest.skip("performans indeksi yok (RAG_QA_HEAVY=0?)")
    index = rag.indexes["perf-minilm"]
    query_set = rag.query_sets["perf50"]
    built = index["finished_at"]

    def analyzed() -> bool:
        out = psql(
            "SELECT greatest(coalesce(last_autoanalyze, 'epoch'), "
            "coalesce(last_analyze, 'epoch')) > "
            f"'{built}'::timestamptz FROM pg_stat_user_tables "
            "WHERE relname = 'rag_embeddings';"
        ).strip()
        return out == "t"

    with contextlib.suppress(AssertionError):
        wait_until(analyzed, timeout=300, interval=10, what="rag_embeddings ANALYZE")
    queries = [q["query"] for q in query_set["_queries"]]
    local = local_embed(MINILM, {"queries": queries})
    uses_hnsw = _plan_uses_hnsw(index["id"], local["queries"][0], 10)
    uses_hnsw_100 = _plan_uses_hnsw(index["id"], local["queries"][0], 100)
    common = {"index_id": index["id"], "query_set_id": query_set["id"], "retrieval_mode": "vector"}
    detail = rag.evaluate("perf-vector-10-analyzed", top_k=10, **common)
    detail100 = rag.evaluate("perf-vector-100-analyzed", top_k=100, **common)
    assert detail["status"] == detail100["status"] == "completed", detail.get("error_message")
    short100 = [len(e["retrieved"]) for e in detail100["per_query_json"]]
    exact = exact_topk(local["queries"], db_vectors(index["id"], dims=384), 10)
    agreements, first_equal = [], 0
    for entry, expected in zip(detail["per_query_json"], exact, strict=True):
        mine = [o for o, _ in expected]
        agreements.append(len(set(mine) & set(entry["retrieved"])) / 10)
        first_equal += int(mine[:1] == entry["retrieved"][:1])
    exact_metrics = independent_metrics(
        [
            {"relevant": q["relevant"], "retrieved": [o for o, _ in hits]}
            for q, hits in zip(detail["per_query_json"], exact, strict=True)
        ],
        [1, 3, 5, 10],
    )
    short = [len(e["retrieved"]) for e in detail["per_query_json"] if len(e["retrieved"]) < 10]
    summary = {
        "index_rows": index["embedded_count"],
        "table_rows": int(psql("SELECT count(*) FROM rag_embeddings;").strip()),
        "plan_uses_hnsw": uses_hnsw,
        "plan_uses_hnsw_limit100": uses_hnsw_100,
        "top100_result_lengths": {
            "min": min(short100),
            "max": max(short100),
            "below_100": sum(1 for n in short100 if n < 100),
        },
        "mean_overlap@10": round(statistics.mean(agreements), 4),
        "min_overlap@10": min(agreements),
        "top1_equal": first_equal,
        "queries": len(exact),
        "queries_with_fewer_than_10": len(short),
        "platform_recall@10": detail["results_json"].get("recall@10"),
        "exact_recall@10": round(exact_metrics["recall@10"], 6),
        "platform_ndcg@10": detail["results_json"].get("ndcg@10"),
        "exact_ndcg@10": round(exact_metrics["ndcg@10"], 6),
        "sql_top10": _sql_latency(index["id"], local["queries"], 10),
    }
    record("search.exactness_perf", summary)
    exact_like = statistics.mean(agreements) >= 0.999 and not short and min(short100) == 100
    if exact_like and not (uses_hnsw or uses_hnsw_100):
        pytest.skip(f"planlayici tam tarama secti; hata kosulu olusmadi: {summary}")
    assert exact_like, summary
