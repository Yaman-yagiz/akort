"""Generates the demo audio datasets: REAL speech, from text.

- `security_alert_audio.jsonl`: spoken alerts in English (voice `en-us`), labelled by
  severity (`critical`, `warning`, `info`, `resolved`).
- `security_asr_manifest.jsonl`: SOC reporting sentences in TURKISH (voice `tr`). This
  is on purpose: it is the demo's one non-English dataset and shows that the platform
  handles other languages (the manifest's `language` field is `tr`, which is also the
  ASR template's default language).

Why speech and not a synthetic tone: in the `asr-manifest` format the `text` field
claims WHAT the audio says. Writing "SIEM alert confirmed" next to a sine wave
would be made-up data. For images a synthetic PNG is fine, because the label is
the colour itself; for audio the label is the content of the speech.

Synthesis uses espeak-ng. espeak-ng is GPL-3.0 software, but the audio it produces is
not covered by that license, so the WAV files can ship in this repository under its
Apache-2.0 license. (Earlier versions used the macOS `say` voice "Yelda"; Apple
licenses its system voices for personal, non-commercial use only, so those files
could not be redistributed and were replaced.)

The WAV files are committed, so Linux and CI never need to regenerate them.

Usage (needs espeak-ng and ffmpeg):
    brew install espeak-ng ffmpeg           # or: apt-get install espeak-ng ffmpeg
    python scripts/generate_demo_audio.py                  # both datasets
    python scripts/generate_demo_audio.py --only alerts    # or: --only asr
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

DEMO = Path(__file__).resolve().parent / "demo_data"
AUDIO_DIR = DEMO / "audio"
SAMPLE_RATE = 16_000
# The ASR sample is Turkish; the alert classification set is English.
ASR_VOICE = "tr"
ASR_LANGUAGE = "tr"
SPEAKER_ID = "espeak-ng-tr"
ALERT_VOICE = "en-us"

# Speaking rate (words per minute). The same sentence at another rate has another
# length and acoustics: some variety within a class from a single voice.
RATES = (150, 175, 200)

# --- ASR: SOC reporting sentences (Turkish sample) --------------------------
ASR_SENTENCES = [
    "Guvenlik operasyon merkezine yeni bir uyari dustu.",
    "Kaynak adres kara listede goruluyor.",
    "Oturum acma denemesi bes kez basarisiz oldu.",
    "Sunucuda yetkisiz bir surec baslatildi.",
    "Guvenlik duvari kurali gece yarisi degistirildi.",
    "Veri tabanina alisilmadik bir sorgu geldi.",
    "Yedekleme isi zamaninda tamamlandi.",
    "Zararli yazilim imzasi guncellendi.",
    "Ag trafiginde ani bir artis var.",
    "Kullanici hesabi gecici olarak kilitlendi.",
    "Sertifika suresi iki gun icinde doluyor.",
    "Uzak masaustu baglantisi reddedildi.",
    "Yama yonetimi raporu hazirlandi.",
    "Sifreleme anahtari basariyla dondurulda.",
    "Olay mudahale ekibi bilgilendirildi.",
]

# --- Classification: alert severity -----------------------------------------
# Each class has MORE THAN ONE sentence; otherwise all examples of a class
# would be the same file and the model would learn nothing but memorization.
ALERT_CLASSES: dict[str, list[str]] = {
    "critical": [
        "Critical alert, immediate response required.",
        "System compromised, emergency plan activated.",
        "Unauthorized access confirmed, cut the connection.",
        "Ransomware detected, isolate the server.",
    ],
    "warning": [
        "Attention, suspicious activity observed.",
        "Threshold exceeded, please check.",
        "This behavior is unusual and should be reviewed.",
        "Multiple failed login attempts detected.",
    ],
    "info": [
        "Daily report generated.",
        "Scheduled maintenance window has started.",
        "New rule set deployed.",
        "System status is normal.",
    ],
    "resolved": [
        "Incident closed, system back to normal.",
        "Issue fixed, service is running again.",
        "Response complete, threat removed.",
        "Verification finished, alarm cleared.",
    ],
}


def _require_tools() -> None:
    missing = [tool for tool in ("espeak-ng", "ffmpeg") if shutil.which(tool) is None]
    if missing:
        raise SystemExit(
            f"Missing: {', '.join(missing)}. Install them (brew install espeak-ng ffmpeg, "
            "or apt-get install espeak-ng ffmpeg). The WAV files are already committed; "
            "you only need this script to regenerate them."
        )


def _synthesize(text: str, rate: int, target: Path, *, voice: str) -> float:
    """Writes the text as 16 kHz mono WAV and returns its length in seconds."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.wav"
        subprocess.run(
            ["espeak-ng", "-v", voice, "-s", str(rate), "-w", str(raw), text],
            check=True,
            capture_output=True,
        )
        # The training pipeline expects 16 kHz; one sample rate across the dataset
        # also keeps the validator quiet.
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                "-fflags",
                "+bitexact",
                "-map_metadata",
                "-1",
                str(target),
            ],
            check=True,
            capture_output=True,
        )
    with wave.open(str(target)) as handle:
        return round(handle.getnframes() / handle.getframerate(), 3)


def build_asr() -> list[dict[str, object]]:
    # `audio_path` is a FLAT file name: the platform copies media files flat
    # under /workspace/data (see `seed/demo.py`). A path with a subdirectory
    # would not be found by the training script.
    rows: list[dict[str, object]] = []
    for index, sentence in enumerate(ASR_SENTENCES):
        for rate in RATES:
            name = f"asr_{index:03d}_{rate}.wav"
            duration = _synthesize(sentence, rate, AUDIO_DIR / name, voice=ASR_VOICE)
            rows.append(
                {
                    "audio_path": name,
                    "text": sentence,
                    "duration": duration,
                    "sample_rate": SAMPLE_RATE,
                    "language": ASR_LANGUAGE,
                    # A single synthetic voice; say so instead of hiding it.
                    "speaker_id": SPEAKER_ID,
                }
            )
    return rows


def build_classification() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, sentences in ALERT_CLASSES.items():
        for index, sentence in enumerate(sentences):
            for rate in RATES:
                name = f"alert_{label}_{index:02d}_{rate}.wav"
                duration = _synthesize(sentence, rate, AUDIO_DIR / name, voice=ALERT_VOICE)
                rows.append(
                    {
                        "audio_path": name,
                        "label": label,
                        "duration": duration,
                    }
                )
    return rows


def _write(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    total = sum(float(r["duration"]) for r in rows)  # type: ignore[arg-type]
    print(f"{path.name}: {len(rows)} rows, {total:.1f} seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generates the demo audio datasets.")
    parser.add_argument(
        "--only",
        choices=("asr", "alerts"),
        help="regenerate one dataset and leave the other's files untouched",
    )
    args = parser.parse_args()
    _require_tools()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "asr"):
        _write(build_asr(), DEMO / "security_asr_manifest.jsonl")
    if args.only in (None, "alerts"):
        # Files of labels that no longer exist (the alert labels used to be Turkish)
        # would otherwise stay in the folder and be uploaded with the dataset.
        for stale in AUDIO_DIR.glob("alert_*.wav"):
            stale.unlink()
        _write(build_classification(), DEMO / "security_alert_audio.jsonl")
    size = sum(f.stat().st_size for f in AUDIO_DIR.glob("*.wav"))
    print(f"audio/: {len(list(AUDIO_DIR.glob('*.wav')))} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
