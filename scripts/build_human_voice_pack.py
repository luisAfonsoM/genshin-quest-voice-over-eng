"""Download and build a curated open-license real-human voice pack for Chatterbox-Turbo.

Streams a tiny handful of clean, expressive studio English clips from two public
open-license Hugging Face datasets (no huge dataset downloads or extra libraries):
- **Expresso** (``ylacombe/expresso``, CC-BY-NC 4.0) — professional expressive voice actors
- **LibriTTS-R** (``parler-tts/libritts_r_filtered``, CC-BY 4.0) — 24 kHz restored studio narrators

Each voice is stitched cleanly from 2-3 utterances of the same real speaker to reach
~8-10 seconds (Chatterbox-Turbo requires >5s of clean speech), resampled to 24 kHz
mono 16-bit PCM, and peak-normalized to -1 dB.

Usage:
    uv run python scripts/build_human_voice_pack.py
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

TARGET_SR = 24000
MIN_DURATION_S = 7.5
MAX_DURATION_S = 11.5
GAP_MS = 180
USER_AGENT = "genshin-quest-voice-over/voice-pack-builder"

# Curated theatrical voice actors from Meta Expresso (ylacombe/expresso)
# (output_name, speaker_id, style, row_offset_in_read_train)
EXPRESSO_VOICES: tuple[tuple[str, str, str, int], ...] = (
    ("female_young_bright_ex03", "ex03", "happy", 7200),
    ("female_adult_warm_ex04", "ex04", "default", 9200),
    ("female_adult_noble_ex04", "ex04", "enunciated", 10000),
    ("male_young_bright_ex01", "ex01", "happy", 1600),
    ("male_adult_calm_ex01", "ex01", "default", 400),
    ("male_adult_soldier_ex02", "ex02", "enunciated", 4000),
    ("male_adult_gruff_ex02", "ex02", "default", 3600),
)

# Curated expressive, close-mic 24 kHz restored narrators from LibriTTS-R (test.clean)
# (output_name, speaker_id, approx_offset_in_test_clean)
LIBRITTS_VOICES: tuple[tuple[str, str, int], ...] = (
    ("female_young_lively_5683", "5683", 1230),
    ("female_young_warm_237", "237", 1500),
    ("female_adult_calm_3729", "3729", 1865),
    ("female_adult_scholar_4970", "4970", 3900),
    ("female_adult_soldier_8463", "8463", 4200),
    ("female_elder_warm_4446", "4446", 0),
    ("male_young_warm_672", "672", 3085),
    ("male_adult_scholar_2300", "2300", 3300),
    ("male_adult_noble_7021", "7021", 3600),
    ("male_adult_warm_260", "260", 2400),
    ("male_elder_calm_1188", "1188", 335),
    ("male_elder_gruff_908", "908", 4260),
)

# Dedicated child clips to preserve when archiving older synthetic adult clips
KEEP_CHILD_CLIPS = frozenset(
    {
        "female_child_ana.wav",
        "female_child_maisie_uk.wav",
        "male_child_puck.wav",
    }
)


def _http_get_bytes(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 4:
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else 15.0 * (attempt + 1)
                print(f"    (rate-limited 429; waiting {wait:.0f}s...)", flush=True)
                time.sleep(min(wait, 65.0))
                continue
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def _http_get_json(url: str, timeout: float = 25.0) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))
    return data


def _anti_aliased_resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample mono float32 audio with a low-pass FIR filter to avoid metallic/underwater aliasing."""
    if orig_sr == target_sr or len(samples) <= 1:
        return samples
    # Apply a Blackman-windowed sinc low-pass filter before downsampling
    if target_sr < orig_sr:
        cutoff = 0.45 * (target_sr / float(orig_sr))
        taps = 63
        n = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
        kernel = np.sinc(2.0 * cutoff * n) * np.blackman(taps)
        kernel /= np.sum(kernel)
        samples = np.convolve(samples.astype(np.float64), kernel, mode="same").astype(np.float32)
    new_len = max(1, round(len(samples) * target_sr / orig_sr))
    old_idx = np.linspace(0.0, len(samples) - 1, num=len(samples), dtype=np.float64)
    new_idx = np.linspace(0.0, len(samples) - 1, num=new_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, samples).astype(np.float32)


def _decode_wav_mono_24k(raw: bytes) -> np.ndarray:
    """Decode WAV/audio bytes to float32 mono samples cleanly resampled to 24 kHz."""
    try:
        import miniaudio  # pyrefly: ignore=missing-import

        decoded = miniaudio.decode(
            raw,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=TARGET_SR,
        )
        samples = np.frombuffer(decoded.samples, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 3:
            # 24-bit signed little-endian studio PCM (used by Expresso 48 kHz studio recordings)
            raw_u8 = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            packed = (
                raw_u8[:, 0].astype(np.int32)
                | (raw_u8[:, 1].astype(np.int32) << 8)
                | (raw_u8[:, 2].astype(np.int32) << 16)
            )
            packed = np.where(packed >= 0x800000, packed - 0x1000000, packed)
            samples = packed.astype(np.float32) / 8388608.0
        elif sampwidth == 4:
            samples = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth}") from None

        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)

        samples = _anti_aliased_resample(samples, sr, TARGET_SR)

    # Trim leading/trailing near-silence so stitched utterances flow naturally
    abs_s = np.abs(samples)
    active = np.flatnonzero(abs_s > 0.01)
    if len(active) > 0:
        pad = int(TARGET_SR * 0.04)
        start = max(0, int(active[0]) - pad)
        end = min(len(samples), int(active[-1]) + pad)
        samples = samples[start:end]

    return samples.astype(np.float32)


def _write_wav_24k(path: Path, samples: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak > 1e-6:
        # Peak-normalize to -1 dB (~0.89)
        samples = samples * (0.89 / peak)
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm16.tobytes())
    return len(pcm16) / float(TARGET_SR)


def _stitch_from_rows(rows: list[dict[str, Any]], *, min_len_chars: int = 35) -> np.ndarray:
    """Download and stitch 2-4 clean utterances into a 7.5-11.5s reference clip."""
    pieces: list[np.ndarray] = []
    gap = np.zeros(int(TARGET_SR * GAP_MS / 1000), dtype=np.float32)
    total_samples = 0

    for item in rows:
        row = item.get("row", {})
        text = str(row.get("text") or row.get("text_normalized") or "")
        # Prefer natural prose sentences (skip tiny fragments or whisper/laughter markers)
        if len(text.strip()) < min_len_chars:
            continue
        audio_list = row.get("audio")
        if not isinstance(audio_list, list) or not audio_list:
            continue
        src = audio_list[0].get("src")
        if not isinstance(src, str) or not src.startswith("http"):
            continue
        try:
            clip = _decode_wav_mono_24k(_http_get_bytes(src))
        except Exception:
            continue
        dur = len(clip) / float(TARGET_SR)
        if dur < 1.8 or dur > 9.5:
            continue
        if pieces and (total_samples + len(gap) + len(clip)) / float(TARGET_SR) > MAX_DURATION_S:
            if total_samples / float(TARGET_SR) >= MIN_DURATION_S:
                break
            continue
        if pieces:
            pieces.append(gap)
            total_samples += len(gap)
        pieces.append(clip)
        total_samples += len(clip)
        if total_samples / float(TARGET_SR) >= MIN_DURATION_S:
            break

    if not pieces or total_samples / float(TARGET_SR) < 5.5:
        raise RuntimeError(f"Could not assemble >=5.5s clip (got {total_samples / float(TARGET_SR):.2f}s)")
    return np.concatenate(pieces)


def _build_expresso_voice(out_path: Path, speaker_id: str, style: str, offset: int) -> float:
    url = f"https://datasets-server.huggingface.co/rows?dataset=ylacombe/expresso&config=read&split=train&offset={offset}&length=40"
    rows = [
        item
        for item in _http_get_json(url).get("rows", [])
        if item.get("row", {}).get("speaker_id") == speaker_id and item.get("row", {}).get("style") == style
    ]
    samples = _stitch_from_rows(rows, min_len_chars=28)
    return _write_wav_24k(out_path, samples)


def _build_libritts_voice(out_path: Path, speaker_id: str, approx_offset: int) -> float:
    # Fetch a 60-row window around approx_offset from test.clean (24 kHz restored studio audio)
    audio_url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=parler-tts/libritts_r_filtered&config=clean&split=test.clean"
        f"&offset={approx_offset}&length=60"
    )
    audio_rows = _http_get_json(audio_url).get("rows", [])
    speaker_rows = [item for item in audio_rows if str(item.get("row", {}).get("speaker_id")) == speaker_id]
    samples = _stitch_from_rows(speaker_rows, min_len_chars=35)
    return _write_wav_24k(out_path, samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build open-license real human NPC voice pack for Chatterbox-Turbo.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / ".genshin-quest-voice-over" / "voices" / "chatterbox",
    )
    parser.add_argument(
        "--archive-synthetic",
        action="store_true",
        help="Move existing non-human adult clips into _synthetic_backup/ while keeping child clips.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download clips even if they already exist.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "characters").mkdir(parents=True, exist_ok=True)

    planned_names = {f"{name}.wav" for name, _, _, _ in EXPRESSO_VOICES} | {
        f"{name}.wav" for name, _, _ in LIBRITTS_VOICES
    }

    if args.archive_synthetic:
        backup_dir = out_dir / "_synthetic_backup"
        moved = 0
        for wav in sorted(out_dir.glob("*.wav")):
            if wav.name in planned_names or wav.name in KEEP_CHILD_CLIPS or wav.name.startswith("_"):
                continue
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(wav), str(backup_dir / wav.name))
            moved += 1
        if moved:
            print(f"Archived {moved} older synthetic clip(s) to {backup_dir}", flush=True)

    built = 0
    for name, spk, style, offset in EXPRESSO_VOICES:
        dest = out_dir / f"{name}.wav"
        if dest.is_file() and not args.force:
            print(f"  [skip] {dest.name} (already exists)", flush=True)
            continue
        try:
            dur = _build_expresso_voice(dest, spk, style, offset)
            print(f"  [ok]   {dest.name} ({dur:.2f}s, Expresso {spk}/{style})", flush=True)
            built += 1
            time.sleep(1.5)
        except Exception as exc:
            print(f"  [warn] {dest.name} failed: {exc}", flush=True)

    for name, spk, offset in LIBRITTS_VOICES:
        dest = out_dir / f"{name}.wav"
        if dest.is_file() and not args.force:
            print(f"  [skip] {dest.name} (already exists)", flush=True)
            continue
        try:
            dur = _build_libritts_voice(dest, spk, offset)
            print(f"  [ok]   {dest.name} ({dur:.2f}s, LibriTTS-R spk={spk})", flush=True)
            built += 1
            time.sleep(1.5)
        except Exception as exc:
            print(f"  [warn] {dest.name} failed: {exc}", flush=True)

    active = sorted(p.name for p in out_dir.glob("*.wav") if not p.name.startswith("_"))
    print(f"\nDone! Built {built} new real-human voice clip(s). Total active NPC voices: {len(active)}", flush=True)


if __name__ == "__main__":
    main()
