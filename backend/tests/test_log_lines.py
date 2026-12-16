"""Konteyner/surec ciktisindan log satiri kurma (ilerleme cubugu, parcali akis)."""

from __future__ import annotations

from app.compute.base import LineAssembler, terminal_line


def test_terminal_line_keeps_only_the_last_progress_update() -> None:
    raw = "  4%|4  | 9/225 [00:05<02:10]\r 50%|#####| 112/225\r100%|##########| 225/225"
    assert terminal_line(raw) == "100%|##########| 225/225"
    assert terminal_line("adim 2\r") == "adim 2"
    assert terminal_line("{'loss': 0.5}") == "{'loss': 0.5}"


def test_terminal_line_drops_cursor_and_colour_escapes() -> None:
    assert terminal_line("\x1b[A{'eval_loss': 0.0163}") == "{'eval_loss': 0.0163}"
    assert terminal_line("\x1b[31mERROR\x1b[0m CUDA") == "ERROR CUDA"


def test_assembler_joins_a_line_split_across_chunks() -> None:
    assembler = LineAssembler()
    assert assembler.feed(b"Model yuk") == []
    assert assembler.feed(b"leniyor\n{'loss': 1.2}\n{'eval") == [
        "Model yukleniyor",
        "{'loss': 1.2}",
    ]
    assert assembler.close() == ["{'eval"]


def test_assembler_turns_progress_updates_into_one_line() -> None:
    assembler = LineAssembler()
    for step in range(1, 226):
        assert assembler.feed(f"\r{step * 100 // 225}%| {step}/225".encode()) == []
    assert assembler.feed(b"\n") == ["100%| 225/225"]


def test_assembler_keeps_multibyte_characters_split_across_chunks() -> None:
    encoded = "Egitim arka ucu: Hugging Face — ağırlıklar yüklendi\n".encode()
    cut = encoded.index("ğ".encode()) + 1
    assembler = LineAssembler()
    assert assembler.feed(encoded[:cut]) == []
    assert assembler.feed(encoded[cut:]) == ["Egitim arka ucu: Hugging Face — ağırlıklar yüklendi"]


def test_assembler_bounds_a_line_that_never_ends() -> None:
    assembler = LineAssembler(limit=10)
    assert assembler.feed(b"x" * 25) == ["x" * 25]
    assert assembler.feed(b"yy\n") == ["yy"]


def test_assembler_handles_crlf_line_endings() -> None:
    assembler = LineAssembler()
    assert assembler.feed(b"satir 1\r\nsatir 2\r\n") == ["satir 1", "satir 2"]


def test_hub_retry_warnings_are_not_errors() -> None:
    """Canli (hukuk SFT, 2026-10-03): checkpoint kaydinda HF'ye giden HEAD istegi
    bir kez koptu, 1 sn sonra yeniden denendi; satir ERROR olarak gorundu."""
    from app.workers.runner import _log_level

    retry = (
        "'(ProtocolError('Connection aborted.', RemoteDisconnected('Remote end closed "
        "connection without response')), '(Request ID: a869968e)')' thrown while requesting "
        "HEAD https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/config.json"
    )
    assert _log_level(retry) == "WARNING"
    assert _log_level("Retrying in 1s [Retry 1/5].") == "WARNING"
    assert _log_level("HTTP Error 503 thrown while requesting GET https://huggingface.co/x") == (
        "WARNING"
    )
    # Denemeler tukenince gelen asil hata ve diger hatalar ERROR kalir.
    assert _log_level("Traceback (most recent call last):") == "ERROR"
    assert _log_level("requests.exceptions.ConnectionError: Max retries exceeded") == "ERROR"
    assert _log_level("torch.OutOfMemoryError: CUDA out of memory") == "ERROR"
    assert _log_level("{'loss': 1.2}") == "INFO"
