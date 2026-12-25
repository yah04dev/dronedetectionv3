import argparse
import ctypes
import importlib
import json
import math
import os
import platform
import random
import shutil
import socket
import subprocess
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import filtfilt, iirnotch, spectrogram, welch
from torch.utils.data import DataLoader

from model import CLIP_SAMPLES, SAMPLE_RATE, DroneCNN

# =============================================================================
# CONFIGURATION (Matches Paper Sec. III-D & IV; writes to fresh output folder)
# =============================================================================
UDP_PORT = 5005
MODEL_PATH = "drone_cnn_v3_clean.pt"
META_PATH = Path("drone_cnn_v3_clean_meta.json")
TEST_V3_DIR = Path("test_v3_clean")
OUT_ROOT = Path("paper_eval_results_session")   # fresh folder: no old checkpoints, scores or mixes reused
OLD_RAW_DIR = Path("paper_eval_results_clean") / "raw_wavs"
RAW_WAV_DIR = OUT_ROOT / "raw_wavs"
STITCH_DIR = OUT_ROOT / "stitched_playback"
GRAPHS_DIR = OUT_ROOT / "graphs"
STATE_JSON = OUT_ROOT / "eval_state.json"
PDF_PATH = OUT_ROOT / "Paper_Tables_III_IV_Full_Report.pdf"
SUMMARY_TXT = OUT_ROOT / "report_summary.txt"

THR_OPT = 0.62        # Overwritten from drone_cnn_v3_clean_meta.json
THR_ALERT = 0.54      # Overwritten from drone_cnn_v3_clean_meta.json
RMS_GATE_DBFS = -48.0
NOTCH_HZ = 256.0
NOTCH_Q = 30.0
HOP_SEC = 0.25        # 250 ms hop (4 evaluations/sec)
HOP_SAMPLES = int(SAMPLE_RATE * HOP_SEC)
XFADE_SAMPLES = int(0.030 * SAMPLE_RATE)   # 30 ms crossfade (no silence gaps)
EDGE_TRIM_SEC = 0.50  # Trim 0.5 s at start/end of playback recordings
SEED = 42

QUIET_DURATION_SEC = 60.0
N_SPEECH = 40
N_MUSIC = 40
N_OTHER = 50
N_DRONE = 60
N_DRONE_SPEECH = 40

buf_lock = threading.Lock()
ring_buf = np.zeros(CLIP_SAMPLES, dtype=np.float32)
record_chunks = []
is_recording = False
last_pkt_time = 0.0
sender_ip = "Unknown"
stop_udp = False

NOTCH_B, NOTCH_A = iirnotch(NOTCH_HZ, NOTCH_Q, fs=SAMPLE_RATE)


def load_thresholds_from_meta():
    global THR_OPT, THR_ALERT
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        THR_OPT = float(meta.get("optimal_f1_threshold", THR_OPT))
        THR_ALERT = float(meta.get("low_far_alert_threshold", THR_ALERT))
        print(f"[META] Loaded thresholds from {META_PATH.name}: Opt F1={THR_OPT:.2f}, Low-FAR Alert={THR_ALERT:.2f}")
    else:
        raise FileNotFoundError(f"Missing {META_PATH}: run train_v3_clean_split.py first.")


def reuse_negative_recordings(allow_reuse: bool = True):
    """T-01 (quiet), T-02 (speech), and T-04 (other) stay valid after removing no_drone_ads_mix.
    T-03 (music/ads_mix) and T-05..T-08 (drones) are NOT copied and will be recorded fresh."""
    RAW_WAV_DIR.mkdir(parents=True, exist_ok=True)
    if not allow_reuse:
        return
    for sid in ("T-01", "T-02", "T-04"):
        src, dst = OLD_RAW_DIR / f"{sid}.wav", RAW_WAV_DIR / f"{sid}.wav"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[REUSE] Copied {src} -> {dst}")


def load_train_module():
    return importlib.import_module("train_v3_clean_split")


# =============================================================================
# 1. SYSTEM & SIGNAL PROCESSING HELPERS
# =============================================================================
def set_windows_keep_awake(enable: bool):
    if platform.system() != "Windows":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ES_DISPLAY_REQUIRED = 0x00000002
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def rms_dbfs(wav: np.ndarray) -> float:
    x = wav - float(np.mean(wav))
    return float(20.0 * np.log10(math.sqrt(float(np.mean(x * x))) + 1e-9))


def peak_and_clip_stats(wav: np.ndarray) -> tuple[float, float]:
    x = np.abs(wav - float(np.mean(wav)))
    peak_db = float(20.0 * np.log10(float(np.max(x)) + 1e-9))
    clip_pct = float(np.mean(np.abs(wav) >= 0.98) * 100.0)
    return peak_db, clip_pct


def apply_notch_256(wav: np.ndarray) -> np.ndarray:
    return filtfilt(NOTCH_B, NOTCH_A, wav).astype(np.float32)


def ima_adpcm_roundtrip(wav: np.ndarray) -> np.ndarray:
    """4-bit IMA-ADPCM encode + decode round-trip (4:1 compression, 256 -> 64 kbps)."""
    STEP_TABLE = np.array([
        7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
        50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
        253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
        1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327,
        3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487,
        12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
    ], dtype=np.int32)
    INDEX_TABLE = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8]

    pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int32)
    out = np.empty_like(pcm)
    predictor = 0
    index = 0
    for i in range(len(pcm)):
        step = int(STEP_TABLE[index])
        diff = int(pcm[i]) - predictor
        sign = 8 if diff < 0 else 0
        if diff < 0:
            diff = -diff
        delta = 0
        vpdiff = step >> 3
        if diff >= step:
            delta |= 4
            diff -= step
            vpdiff += step
        step >>= 1
        if diff >= step:
            delta |= 2
            diff -= step
            vpdiff += step
        step >>= 1
        if diff >= step:
            delta |= 1
            vpdiff += step
        predictor = predictor - vpdiff if sign else predictor + vpdiff
        predictor = max(-32768, min(32767, predictor))
        index = max(0, min(88, index + INDEX_TABLE[delta | sign]))
        out[i] = predictor
    return out.astype(np.float32) / 32768.0


def read_wav_16k(path: Path) -> np.ndarray:
    wav, _ = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if len(wav) < CLIP_SAMPLES:
        out = np.zeros(CLIP_SAMPLES, dtype=np.float32)
        out[: len(wav)] = wav
        wav = out
    else:
        wav = wav[:CLIP_SAMPLES]
    return (wav - float(np.mean(wav))).astype(np.float32)


def stitch_continuous_wav(wav_paths: list[Path], out_path: Path) -> Path:
    """Concatenates 1.0 s clips with 30 ms raised-cosine crossfades (zero silence gaps)."""
    STITCH_DIR.mkdir(parents=True, exist_ok=True)
    clips = [read_wav_16k(p) for p in wav_paths]
    if not clips:
        raise ValueError(f"Empty playlist for {out_path.name}")

    xf = XFADE_SAMPLES
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, xf)))).astype(np.float32)
    fade_out = 1.0 - fade_in

    total_len = len(clips) * CLIP_SAMPLES - (len(clips) - 1) * xf
    out = np.zeros(total_len, dtype=np.float32)
    pos = 0
    for idx, c in enumerate(clips):
        seg = c.copy()
        if idx > 0:
            seg[:xf] *= fade_in
            out[pos : pos + xf] *= fade_out
            out[pos : pos + xf] += seg[:xf]
            out[pos + xf : pos + CLIP_SAMPLES] = seg[xf:]
        else:
            out[:CLIP_SAMPLES] = seg
        pos += CLIP_SAMPLES - xf

    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out = out / peak * 0.95
    sf.write(str(out_path), np.clip(out, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    return out_path


def play_wav_blocking(wav_path: Path):
    system = platform.system()
    if system == "Windows":
        import winsound
        winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
    elif system == "Darwin":
        subprocess.run(["afplay", str(wav_path)], check=False)
    else:
        for player in ("aplay", "paplay"):
            if shutil.which(player):
                subprocess.run([player, str(wav_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                return
        raise RuntimeError("No WAV player found.")


# =============================================================================
# 2. UDP LISTENER FOR M5STICKC PLUS 2
# =============================================================================
def udp_listener():
    global ring_buf, last_pkt_time, sender_ip, is_recording, record_chunks
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 131072)
    sock.settimeout(0.5)
    try:
        sock.bind(("0.0.0.0", UDP_PORT))
    except OSError as e:
        print(f"\n[ERROR] Cannot bind UDP port {UDP_PORT}: {e}")
        print("[FIX] Close server.py first so UDP 5005 is free.")
        os._exit(1)

    while not stop_udp:
        try:
            data, addr = sock.recvfrom(4096)
        except socket.timeout:
            continue
        if len(data) < 2:
            continue
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        n = len(samples)
        with buf_lock:
            if n >= CLIP_SAMPLES:
                ring_buf[:] = samples[-CLIP_SAMPLES:]
            else:
                ring_buf = np.roll(ring_buf, -n)
                ring_buf[-n:] = samples
            if is_recording:
                record_chunks.append(samples.copy())
            last_pkt_time = time.time()
            sender_ip = addr[0]
    sock.close()


def wait_for_esp32():
    print(f"[UDP] Waiting for M5StickC Plus 2 stream on UDP port {UDP_PORT}...")
    while (time.time() - last_pkt_time) > 1.5:
        time.sleep(0.25)
    print(f"[UDP] Connected to ESP32 at {sender_ip}!")


# =============================================================================
# 3. DEPLOYMENT PIPELINE EVALUATOR (EXACT PAPER SEC. III-D)
# =============================================================================
@torch.no_grad()
def evaluate_ota_wav(
    wav: np.ndarray,
    model: nn.Module,
    device: torch.device,
    use_gate: bool = True,
    use_notch: bool = True,
    use_median: bool = True,
    use_adpcm: bool = False,
    trim_edges: bool = True,
    thr_alert: float | None = None,
    thr_opt: float | None = None,
) -> dict:
    t_alert = THR_ALERT if thr_alert is None else float(thr_alert)
    t_opt = THR_OPT if thr_opt is None else float(thr_opt)

    if trim_edges and len(wav) > int((2 * EDGE_TRIM_SEC + 2.0) * SAMPLE_RATE):
        edge = int(EDGE_TRIM_SEC * SAMPLE_RATE)
        wav = wav[edge:-edge]

    if use_adpcm:
        wav = ima_adpcm_roundtrip(wav)

    n_samples = len(wav)
    if n_samples < CLIP_SAMPLES:
        wav = np.pad(wav, (0, CLIP_SAMPLES - n_samples))
        n_samples = len(wav)

    peak_db, clip_pct = peak_and_clip_stats(wav)
    starts = list(range(0, n_samples - CLIP_SAMPLES + 1, HOP_SAMPLES))
    raw_probs = []
    rms_list = []
    gated_flags = []
    batch_wavs = []
    batch_indices = []

    for idx, s in enumerate(starts):
        seg = wav[s : s + CLIP_SAMPLES].copy()
        seg = seg - float(np.mean(seg))
        r_db = rms_dbfs(seg)
        rms_list.append(r_db)

        if use_gate and r_db < RMS_GATE_DBFS:
            gated_flags.append(True)
            raw_probs.append(0.0)
        else:
            gated_flags.append(False)
            raw_probs.append(None)
            if use_notch:
                seg = apply_notch_256(seg)
            batch_wavs.append(seg)
            batch_indices.append(idx)

    model.eval()
    for i in range(0, len(batch_wavs), 64):
        chunk = np.stack(batch_wavs[i : i + 64])
        t = torch.from_numpy(chunk).to(device)
        p = torch.sigmoid(model(t, apply_spec_aug=False)).cpu().numpy()
        for bi, pv in zip(batch_indices[i : i + 64], p):
            raw_probs[bi] = float(pv)

    probs = np.array(raw_probs, dtype=np.float32)

    if use_median and len(probs) >= 3:
        smooth = np.empty_like(probs)
        for i in range(len(probs)):
            lo = max(0, i - 2)
            smooth[i] = float(np.median(probs[lo : i + 1]))
        final_probs = smooth
    else:
        final_probs = probs

    n_win = len(final_probs)
    n_gated = int(sum(gated_flags))
    alerts_54 = int(np.sum(final_probs >= t_alert))
    alerts_62 = int(np.sum(final_probs >= t_opt))
    ci54_lo, ci54_hi = wilson_ci(alerts_54, n_win)
    ci62_lo, ci62_hi = wilson_ci(alerts_62, n_win)

    return {
        "n": n_win,
        "rms_mean": float(np.mean(rms_list)),
        "rms_median": float(np.median(rms_list)),
        "peak_dbfs": round(peak_db, 1),
        "clipped_pct": round(clip_pct, 3),
        "gated_count": n_gated,
        "gated_pct": (n_gated / max(1, n_win)) * 100.0,
        "alerts_054": alerts_54,
        "rate_054": (alerts_54 / max(1, n_win)) * 100.0,
        "ci_054": [round(ci54_lo, 2), round(ci54_hi, 2)],
        "alerts_062": alerts_62,
        "rate_062": (alerts_62 / max(1, n_win)) * 100.0,
        "ci_062": [round(ci62_lo, 2), round(ci62_hi, 2)],
    }


def score_existing_ota_wavs(model: nn.Module, device: torch.device, state: dict):
    """Scores already-recorded T-01..T-08 WAVs in RAW_WAV_DIR without re-recording."""
    scenarios = [
        ("T-01", "Quiet room (0 m)"),
        ("T-02", "Speech playback (0 m)"),
        ("T-03", "Music playback (0 m)"),
        ("T-04", "Other categories (0 m)"),
        ("T-05", "Drone, near (0 m)"),
        ("T-06", "Drone, mid (3 m)"),
        ("T-07", "Drone, far (8 m)"),
        ("T-08", "Drone + 2-voice speech (0 m)"),
    ]
    t4 = state.setdefault("table4", {})
    scored = 0
    for sid, title in scenarios:
        fp = RAW_WAV_DIR / f"{sid}.wav"
        if not fp.exists():
            continue
        wav, _ = sf.read(str(fp), dtype="float32")
        trim = (sid != "T-01")
        res_full = evaluate_ota_wav(wav, model, device, use_gate=True, use_notch=True, use_median=True, trim_edges=trim)
        res_ngm = evaluate_ota_wav(wav, model, device, use_gate=False, use_notch=False, use_median=True, trim_edges=trim)
        res_raw = evaluate_ota_wav(wav, model, device, use_gate=False, use_notch=False, use_median=False, trim_edges=trim)
        t4[sid] = {"title": title, "full": res_full, "no_gate_notch_med": res_ngm, "raw_no_fe": res_raw}
        scored += 1
    if scored:
        STATE_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[OTA] Scored {scored} existing raw WAVs from {RAW_WAV_DIR}/")


# =============================================================================
# 4. CONTINUOUS PLAYLIST BUILDER FROM test_v3_clean/
# =============================================================================
def collect_test_v3_tracks() -> dict[str, Path]:
    if not TEST_V3_DIR.exists():
        raise FileNotFoundError(f"Missing ./{TEST_V3_DIR}/ folder! Run train_v3_clean_split.py first.")

    rng = random.Random(SEED)
    drone_files = sorted((TEST_V3_DIR / "drone").glob("*.wav"))
    nodrone_files = sorted((TEST_V3_DIR / "no_drone").glob("*.wav"))

    def pick_matching(files, keywords, count):
        matched = [f for f in files if any(k in f.name.lower() for k in keywords)]
        rng.shuffle(matched)
        return matched[:count]

    d_by_src = defaultdict(list)
    for f in drone_files:
        if "itu" in f.name.lower():
            d_by_src["itu"].append(f)
        elif "youtube" in f.name.lower():
            d_by_src["youtube"].append(f)
        else:
            d_by_src["kaggle"].append(f)
    for k in d_by_src:
        rng.shuffle(d_by_src[k])

    drones_sel = []
    keys = sorted(d_by_src.keys())
    while len(drones_sel) < N_DRONE and any(d_by_src[k] for k in keys):
        for k in keys:
            if d_by_src[k] and len(drones_sel) < N_DRONE:
                drones_sel.append(d_by_src[k].pop())

    speech_sel = pick_matching(nodrone_files, ["speech"], N_SPEECH)
    music_sel = pick_matching(nodrone_files, ["music"], N_MUSIC)

    other_sel = []
    for kws, cnt in [
        (["engines_vehicles"], 12),
        (["esc50"], 12),
        (["birds"], 8),
        (["itu_bg"], 10),
        (["kaggle_unknown"], 8),
    ]:
        other_sel.extend(pick_matching(nodrone_files, kws, cnt))
    rng.shuffle(other_sel)
    other_sel = other_sel[:N_OTHER]

    mix_dir = OUT_ROOT / "t08_mix_clips"
    mix_dir.mkdir(parents=True, exist_ok=True)
    all_speech = [f for f in nodrone_files if "speech" in f.name.lower()]
    rng.shuffle(all_speech)
    t08_files = []
    for i in range(min(N_DRONE_SPEECH, len(drones_sel))):
        out_fp = mix_dir / f"t08_drone_2voices_{i+1:03d}.wav"
        if not out_fp.exists():
            d_wav = read_wav_16k(drones_sel[i % len(drones_sel)])
            v1 = read_wav_16k(all_speech[(2 * i) % len(all_speech)])
            v2 = read_wav_16k(all_speech[(2 * i + 1) % len(all_speech)])
            two_voices = 0.5 * v1 + 0.5 * v2
            d_rms = float(np.sqrt(np.mean(d_wav ** 2)) + 1e-6)
            v_rms = float(np.sqrt(np.mean(two_voices ** 2)) + 1e-6)
            snr_db = rng.uniform(0.0, 6.0)
            scale = d_rms / (v_rms * (10.0 ** (snr_db / 20.0)))
            mix = d_wav + two_voices * scale
            peak = float(np.max(np.abs(mix)))
            if peak > 0.95:
                mix = mix / peak * 0.92
            sf.write(str(out_fp), mix.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        t08_files.append(out_fp)

    print("[STITCH] Building continuous gap-free playback tracks (30 ms crossfades)...")
    tracks = {
        "T-02": stitch_continuous_wav(speech_sel, STITCH_DIR / "T-02_speech.wav"),
        "T-03": stitch_continuous_wav(music_sel, STITCH_DIR / "T-03_music.wav"),
        "T-04": stitch_continuous_wav(other_sel, STITCH_DIR / "T-04_other.wav"),
        "T-05": stitch_continuous_wav(drones_sel, STITCH_DIR / "T-05_drone.wav"),
        "T-08": stitch_continuous_wav(t08_files, STITCH_DIR / "T-08_drone_2voices.wav"),
    }
    tracks["T-06"] = tracks["T-05"]
    tracks["T-07"] = tracks["T-05"]
    return tracks


def record_scenario(scenario_id: str, title: str, continuous_wav: Path | None, duration_sec: float | None = None) -> Path:
    global is_recording, record_chunks
    RAW_WAV_DIR.mkdir(parents=True, exist_ok=True)
    out_wav = RAW_WAV_DIR / f"{scenario_id}.wav"

    if out_wav.exists() and out_wav.stat().st_size > 16000:
        print(f"  [RESUME] {scenario_id} ({title}) already recorded -> {out_wav.name}")
        return out_wav

    print(f"\n>>> STARTING {scenario_id}: {title}")
    if (time.time() - last_pkt_time) > 2.5:
        wait_for_esp32()
    time.sleep(0.5)

    with buf_lock:
        record_chunks = []
        is_recording = True

    t0 = time.time()
    try:
        if continuous_wav is None:
            dur = duration_sec or QUIET_DURATION_SEC
            print(f"    Recording live M5StickC audio for {dur:.0f}s... Stay quiet!")
            while (time.time() - t0) < dur:
                print(f"\r    Elapsed: {time.time() - t0:4.1f}s / {dur:.0f}s  ", end="", flush=True)
                time.sleep(0.5)
            print()
        else:
            info = sf.info(str(continuous_wav))
            print(f"    Playing continuous track {continuous_wav.name} ({info.duration:.1f}s, zero gaps)...")
            play_wav_blocking(continuous_wav)
            time.sleep(0.3)
    finally:
        with buf_lock:
            is_recording = False
            recorded = np.concatenate(record_chunks) if record_chunks else np.zeros(CLIP_SAMPLES, dtype=np.float32)

    sf.write(str(out_wav), np.clip(recorded, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    peak_db, clip_pct = peak_and_clip_stats(recorded)
    warn = "  [WARNING: MIC CLIPPING! Lower speaker volume slightly]" if clip_pct > 0.5 else ""
    print(f"  [SAVED] {out_wav.name} ({len(recorded)/SAMPLE_RATE:.1f}s | RMS={rms_dbfs(recorded):.1f} dBFS | Peak={peak_db:.1f} dBFS | Clip={clip_pct:.2f}%){warn}")
    return out_wav


# =============================================================================
# 5. TABLE III ABLATION MODELS & STRICT MERGED-DATASET HARNESS
# =============================================================================
class DroneCNNAblation(nn.Module):
    def __init__(self, use_delta: bool = True, use_temp_stats: bool = True):
        super().__init__()
        self.use_delta = use_delta
        self.use_temp_stats = use_temp_stats
        in_ch = 2 if use_delta else 1

        import torchaudio
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=96, f_min=80.0, f_max=7500.0
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(0.20),
            nn.Conv2d(128, 160, 3, padding=1, bias=False), nn.BatchNorm2d(160), nn.ReLU(inplace=True),
        )
        head_in = 160 * 3 if use_temp_stats else 160
        self.classifier = nn.Sequential(
            nn.Dropout(0.35), nn.Linear(head_in, 96), nn.ReLU(inplace=True), nn.Dropout(0.25), nn.Linear(96, 1)
        )

    def extract_features(self, x):
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        spec = self.to_db(self.mel(x.float()).clamp(min=1e-10))
        spec_norm = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / spec.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        if not self.use_delta:
            return spec_norm.unsqueeze(1)
        padded = nn.functional.pad(spec_norm, (1, 1), mode="replicate")
        delta = 0.5 * (padded[:, :, 2:] - padded[:, :, :-2])
        delta_norm = delta / delta.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        return torch.stack([spec_norm, delta_norm], dim=1)

    def forward(self, x, apply_spec_aug: bool = True):
        inp = self.extract_features(x)
        if self.training and apply_spec_aug:
            inp = DroneCNN._spec_augment(inp, freq_mask_max=10, time_mask_max=8, num_masks=2)
        feat = self.features(inp)
        if self.use_temp_stats:
            fs = 0.5 * feat.mean(dim=2) + 0.5 * feat.amax(dim=2)
            pooled = torch.cat([fs.mean(dim=-1), fs.std(dim=-1, unbiased=False), fs.amax(dim=-1)], dim=1)
        else:
            pooled = feat.mean(dim=(-2, -1))
        return self.classifier(pooled).squeeze(-1)


class BaselineCNN405k(nn.Module):
    def __init__(self):
        super().__init__()
        import torchaudio
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=96, f_min=80.0, f_max=7500.0
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def forward(self, x, apply_spec_aug: bool = False):
        if x.ndim == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        spec = self.to_db(self.mel(x.float()).clamp(min=1e-10))
        spec_norm = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / spec.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        feat = self.features(spec_norm.unsqueeze(1))
        return self.classifier(feat.mean(dim=(-2, -1))).squeeze(-1)


def compute_ota_far_for_model(
    model, device,
    use_gate=True, use_notch=True, use_median=True, use_adpcm=False,
    thr_alert: float | None = None, thr_opt: float | None = None,
) -> dict:
    tot_n, tot_a54, tot_a62 = 0, 0, 0
    per_scenario = {}
    for sid in ("T-01", "T-02", "T-03", "T-04"):
        fp = RAW_WAV_DIR / f"{sid}.wav"
        if not fp.exists():
            continue
        wav, _ = sf.read(str(fp), dtype="float32")
        res = evaluate_ota_wav(
            wav, model, device,
            use_gate=use_gate, use_notch=use_notch, use_median=use_median,
            use_adpcm=use_adpcm, trim_edges=(sid != "T-01"),
            thr_alert=thr_alert, thr_opt=thr_opt,
        )
        tot_n += res["n"]
        tot_a54 += res["alerts_054"]
        tot_a62 += res["alerts_062"]
        per_scenario[sid] = [res["alerts_054"], res["alerts_062"], res["n"]]
    return {
        "per_scenario": per_scenario,
        "n": tot_n,
        "ota_far_054": round((tot_a54 / max(1, tot_n)) * 100.0, 2) if tot_n else None,
        "ota_far_062": round((tot_a62 / max(1, tot_n)) * 100.0, 2) if tot_n else None,
    }


def compute_ota_recall_for_model(
    model, device,
    thr_alert: float | None = None, thr_opt: float | None = None,
) -> dict:
    """Drone playback detection rate (%), full front end: {scenario: [@alert, @opt]}."""
    out = {}
    for sid in ("T-05", "T-06", "T-07", "T-08"):
        fp = RAW_WAV_DIR / f"{sid}.wav"
        if fp.exists():
            wav, _ = sf.read(str(fp), dtype="float32")
            res = evaluate_ota_wav(wav, model, device, thr_alert=thr_alert, thr_opt=thr_opt)
            out[sid] = [round(res["rate_054"], 1), round(res["rate_062"], 1)]
    return out



def _binary_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute transparent binary metrics without changing/calibrating the threshold."""
    y = np.asarray(y_true).reshape(-1).astype(np.int64)
    p = np.asarray(y_prob).reshape(-1).astype(np.float64)
    if y.size == 0 or y.size != p.size:
        raise ValueError("Metric subset is empty or labels/scores have different lengths.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels encoded as 0/1.")

    pred = p >= float(threshold)
    positive = y == 1
    negative = ~positive
    tp = int(np.sum(pred & positive))
    fn = int(np.sum((~pred) & positive))
    fp = int(np.sum(pred & negative))
    tn = int(np.sum((~pred) & negative))
    n = int(y.size)
    n_pos = int(np.sum(positive))
    n_neg = int(np.sum(negative))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, n_pos)
    far = fp / max(1, n_neg)
    accuracy = (tp + tn) / n
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    rec_ci = wilson_ci(tp, n_pos)
    far_ci = wilson_ci(fp, n_neg)

    return {
        "threshold": float(threshold),
        "n": n,
        "n_drone": n_pos,
        "n_negative": n_neg,
        "accuracy_pct": round(accuracy * 100.0, 2),
        "precision_pct": round(precision * 100.0, 2),
        "recall_pct": round(recall * 100.0, 2),
        "recall_wilson_95_pct": [round(rec_ci[0], 2), round(rec_ci[1], 2)],
        "far_pct": round(far * 100.0, 2),
        "far_wilson_95_pct": [round(far_ci[0], 2), round(far_ci[1], 2)],
        "f1": round(f1, 4),
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
    }


def run_non_itu_audit(device: torch.device) -> dict:
    """Re-evaluate existing checkpoint on full and non-ITU sensitivity subsets.

    No model training, OTA recording, threshold calibration, or ablation training is
    performed. The thresholds are read from the existing metadata JSON and held fixed.
    """
    tv3 = load_train_module()
    ds_dir = Path("datasets_v3")
    if not ds_dir.is_dir():
        raise FileNotFoundError(
            f"[FATAL] './datasets_v3/' not found in {Path.cwd()}! "
            "Run this command from the outer DroneCNN_v3_Final_Merged_Pack folder."
        )

    sub_wavs = {p.name: len(list(p.glob("*.wav"))) for p in sorted(ds_dir.iterdir()) if p.is_dir()}
    total_local = sum(sub_wavs.values())
    if len(sub_wavs) < 8 or total_local < 5000:
        raise RuntimeError(f"datasets_v3/ looks incomplete ({len(sub_wavs)} folders, {total_local} WAVs): {sub_wavs}")

    tv3.set_seed(SEED)
    itu_tv, itu_test = tv3.load_itu_aris_lab()
    loc_tv, loc_test, _ = tv3.load_merged_datasets()
    all_tv = itu_tv + loc_tv
    all_test = itu_test + loc_test
    train_items, val_items = tv3.split_train_val(all_tv, all_test, SEED)

    tr_groups = {it["group"] for it in train_items}
    va_groups = {it["group"] for it in val_items}
    te_groups = {it["group"] for it in all_test}
    assert not (tr_groups & va_groups), "Train/validation group overlap"
    assert not ((tr_groups | va_groups) & te_groups), "Train/validation/test group overlap"

    model = DroneCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    test_loader = DataLoader(tv3.DroneAudioDataset(all_test, [], train=False), batch_size=64, shuffle=False)
    _, y_all, p_all = tv3.evaluate_clean(model, test_loader, device)
    y_all = np.asarray(y_all).reshape(-1).astype(np.int64)
    p_all = np.asarray(p_all).reshape(-1).astype(np.float64)
    if len(y_all) != len(all_test) or len(p_all) != len(all_test):
        raise RuntimeError("Prediction count does not match the reconstructed test split.")

    # Guard against accidentally evaluating a different split/checkpoint than the paper.
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        m_meta = meta.get("test_metrics_alert", {})
        if m_meta:
            m_check = tv3.compute_metrics(y_all, p_all, thr=THR_ALERT)
            auc_diff = abs(float(m_check["auc"]) - float(m_meta.get("auc", m_check["auc"])))
            rec_diff = abs(float(m_check["rec"]) - float(m_meta.get("rec", m_check["rec"])))
            far_diff = abs(float(m_check["far"]) - float(m_meta.get("far", m_check["far"])))
            print(f"[BASELINE CHECK] metadata/test AUC difference={auc_diff:.4f}; recall difference={rec_diff:.4f}; FAR difference={far_diff:.4f}")
            if auc_diff > 0.005 or rec_diff > 0.01 or far_diff > 0.01:
                raise RuntimeError("Checkpoint/test split does not match metadata. Stop and verify the dataset and checkpoint.")

    sources = [str(it.get("source", "")) for it in all_test]
    labels = np.asarray([int(it["label"]) for it in all_test], dtype=np.int64)
    unique_sources = sorted(set(sources))
    source_counts = {source: sources.count(source) for source in unique_sources}

    # The non-ITU comparison excludes ITU drone/background clips. The second,
    # more conservative sensitivity set also excludes the ESP32-hum clips that
    # were split per 1-s clip rather than by parent recording.
    is_non_itu = np.asarray([src not in {"itu_drone", "itu_bg"} for src in sources], dtype=bool)
    is_non_itu_no_esp32 = np.asarray([
        src not in {"itu_drone", "itu_bg", "no_drone_esp32_hum"} for src in sources
    ], dtype=bool)

    def make_subset(mask: np.ndarray) -> dict:
        ys, ps = labels[mask], p_all[mask]
        if len(ys) == 0:
            raise RuntimeError("A requested evaluation subset is empty.")
        # ROC-AUC is threshold-independent; compute_metrics provides the same
        # implementation used by the rest of this project.
        auc = float(tv3.compute_metrics(ys, ps, thr=THR_ALERT)["auc"])
        return {
            "n": int(len(ys)),
            "n_drone": int(np.sum(ys == 1)),
            "n_negative": int(np.sum(ys == 0)),
            "roc_auc": round(auc, 4),
            "alert_mode": _binary_metrics_at_threshold(ys, ps, THR_ALERT),
            "optimal_f1_mode": _binary_metrics_at_threshold(ys, ps, THR_OPT),
        }

    report = {
        "description": "Evaluation-only re-scoring of the existing DroneCNN v3 checkpoint; no retraining or OTA recording.",
        "thresholds_from_metadata": {"alert": THR_ALERT, "optimal_f1": THR_OPT},
        "full_test": make_subset(np.ones(len(all_test), dtype=bool)),
        "non_itu_including_esp32_hum": make_subset(is_non_itu),
        "non_itu_excluding_per_clip_esp32_hum": make_subset(is_non_itu_no_esp32),
        "test_source_counts": source_counts,
        "excluded_from_filtered_non_itu": {
            "itu_drone": source_counts.get("itu_drone", 0),
            "itu_bg": source_counts.get("itu_bg", 0),
            "no_drone_esp32_hum": source_counts.get("no_drone_esp32_hum", 0),
        },
        "interpretation_note": (
            "The filtered non-ITU subset excludes the per-clip-split ESP32-hum test clips. "
            "It should not be described as perfectly duplicate-free across all corpora: "
            "the manuscript still notes incomplete Freesound-ID cross-matching for ESC-50/UrbanSound8K."
        ),
    }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    json_path = OUT_ROOT / "non_itu_audit_report.json"
    txt_path = OUT_ROOT / "non_itu_audit_report.txt"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    out_lines = [
        "NON-ITU EVALUATION AUDIT (EXISTING CHECKPOINT; NO RETRAINING)",
        f"Thresholds from metadata: alert={THR_ALERT:.2f}; optimal-F1={THR_OPT:.2f}",
        "",
    ]
    for key, title in [
        ("full_test", "FULL TEST SET"),
        ("non_itu_including_esp32_hum", "NON-ITU (INCLUDING PER-CLIP ESP32-HUM)"),
        ("non_itu_excluding_per_clip_esp32_hum", "NON-ITU (EXCLUDING PER-CLIP ESP32-HUM)"),
    ]:
        d = report[key]
        out_lines.extend([
            title,
            f"n={d['n']} | drone={d['n_drone']} | negative={d['n_negative']} | ROC-AUC={d['roc_auc']:.4f}",
        ])
        for mode_key, mode_title in [("alert_mode", "Alert"), ("optimal_f1_mode", "Optimal-F1")]:
            m = d[mode_key]
            out_lines.append(
                f"  {mode_title} @ {m['threshold']:.2f}: Acc={m['accuracy_pct']:.2f}% | "
                f"Prec={m['precision_pct']:.2f}% | Rec={m['recall_pct']:.2f}% "
                f"(95% CI {m['recall_wilson_95_pct']}) | FAR={m['far_pct']:.2f}% "
                f"(95% CI {m['far_wilson_95_pct']}) | F1={m['f1']:.4f} | "
                f"TP/FN/TN/FP={m['tp']}/{m['fn']}/{m['tn']}/{m['fp']}"
            )
        out_lines.append("")
    out_lines.append("Source counts: " + json.dumps(source_counts, sort_keys=True))
    out_lines.append(report["interpretation_note"])
    txt_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    print("\n".join(out_lines))
    print(f"\n[OK] JSON audit -> {json_path}")
    print(f"[OK] Text audit -> {txt_path}")
    return report


def run_table3_ablations(device: torch.device, state: dict, skip_train: bool = False, epochs: int = 30):
    tv3 = load_train_module()

    ds_dir = Path("datasets_v3")
    if not ds_dir.is_dir():
        raise FileNotFoundError(
            f"[FATAL] './datasets_v3/' not found in {Path.cwd()}! "
            "Run this script from the OUTER DroneCNN_v3_Final_Merged_Pack folder."
        )
    sub_wavs = {p.name: len(list(p.glob("*.wav"))) for p in sorted(ds_dir.iterdir()) if p.is_dir()}
    total_local = sum(sub_wavs.values())
    if len(sub_wavs) < 8 or total_local < 5000:
        raise RuntimeError(
            f"[FATAL] datasets_v3/ looks incomplete ({len(sub_wavs)} folders, {total_local} WAVs): {sub_wavs}"
        )
    print(f"[VERIFIED] datasets_v3/ ready: {len(sub_wavs)} categories, {total_local:,} WAV files.")

    tv3.set_seed(SEED)
    itu_tv, itu_test = tv3.load_itu_aris_lab()
    loc_tv, loc_test, _ = tv3.load_merged_datasets()
    assert len(loc_tv) > 4000 and len(loc_test) > 1000, f"Unexpected merged split sizes: tv={len(loc_tv)}, test={len(loc_test)}"

    all_tv = itu_tv + loc_tv
    all_test = itu_test + loc_test

    train_items, val_items = tv3.split_train_val(all_tv, all_test, SEED)

    print(f"[VERIFIED SPLIT] Train={len(train_items)} | Val={len(val_items)} | Unseen Test={len(all_test)}")
    # Build augmentation pool strictly from TRAIN items only (zero val/test leakage).
    noise_pool = [it["wav"] for it in train_items
                  if it["label"] == 0 and it["source"] in tv3.BG_MIX_SOURCES]
    print(f"[VERIFIED] Train-only hard-negative pool: {len(noise_pool)} clips")
    tr_groups = {it["group"] for it in train_items}
    va_groups = {it["group"] for it in val_items}
    te_groups = {it["group"] for it in all_test}
    assert not (tr_groups & va_groups), "Train/validation group overlap"
    assert not ((tr_groups | va_groups) & te_groups), "Train/validation/test group overlap"
    te_loader = DataLoader(tv3.DroneAudioDataset(all_test, [], train=False), batch_size=64, shuffle=False)
    va_loader = DataLoader(tv3.DroneAudioDataset(val_items, [], train=False), batch_size=64, shuffle=False)

    full_model = DroneCNN().to(device)
    full_model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    full_model.eval()

    _, yt, yp = tv3.evaluate_clean(full_model, te_loader, device)
    m_full = tv3.compute_metrics(yt, yp, thr=THR_ALERT)

    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        m_meta = meta.get("test_metrics_alert", {})
        if m_meta:
            auc_diff = abs(m_full["auc"] - float(m_meta.get("auc", m_full["auc"])))
            rec_diff = abs(m_full["rec"] - float(m_meta.get("rec", m_full["rec"])))
            far_diff = abs(m_full["far"] - float(m_meta.get("far", m_full["far"])))
            print(f"[BASELINE CHECK] Meta AUC={m_meta.get('auc'):.4f} vs Split AUC={m_full['auc']:.4f} (diff={auc_diff:.4f})")
            if auc_diff > 0.005 or rec_diff > 0.01 or far_diff > 0.01:
                raise RuntimeError(
                    "Split mismatch between drone_cnn_v3_clean_meta.json and current test split! "
                    "Ensure you trained with the same train_v3_clean_split.py and datasets_v3/."
                )

    t1_bonus = {}
    for src in ("drone_kaggle", "drone_youtube", "itu_drone"):
        mask = [i for i, it in enumerate(all_test) if it["source"] == src]
        if mask:
            n = len(mask)
            k54 = int(np.sum(yp[mask] >= THR_ALERT))
            k62 = int(np.sum(yp[mask] >= THR_OPT))
            lo54, hi54 = wilson_ci(k54, n)
            lo62, hi62 = wilson_ci(k62, n)
            t1_bonus[src] = {
                "n": n,
                "recall_054": round(k54 / n * 100.0, 1),
                "ci_054": [round(lo54, 1), round(hi54, 1)],
                "recall_062": round(k62 / n * 100.0, 1),
                "ci_062": [round(lo62, 1), round(hi62, 1)],
            }
    state["table1_drone_recall"] = t1_bonus
    state["offline_test_n"] = len(all_test)
    state["thresholds"] = {"opt": THR_OPT, "alert": THR_ALERT}

    ota_full = compute_ota_far_for_model(full_model, device, use_gate=True, use_notch=True, use_median=True)
    ota_nogate_med = compute_ota_far_for_model(full_model, device, use_gate=False, use_notch=False, use_median=True)
    ota_raw = compute_ota_far_for_model(full_model, device, use_gate=False, use_notch=False, use_median=False)

    print("[ABLATION] Evaluating IMA-ADPCM 4:1 round-trip compression on full unseen test set...")
    adpcm_items = [{"wav": ima_adpcm_roundtrip(it["wav"]), "label": it["label"]} for it in all_test]
    adpcm_loader = DataLoader(tv3.DroneAudioDataset(adpcm_items, [], train=False), batch_size=64, shuffle=False)
    _, yt_a, yp_a = tv3.evaluate_clean(full_model, adpcm_loader, device)
    m_adpcm = tv3.compute_metrics(yt_a, yp_a, thr=THR_ALERT)
    ota_adpcm = compute_ota_far_for_model(full_model, device, use_gate=True, use_notch=True, use_median=True, use_adpcm=True)

    t3 = state.setdefault("table3", {})
    t3["DroneCNN v3 (full)"] = {
        "auc": round(m_full["auc"], 4), "rec": round(m_full["rec"] * 100, 1),
        "far": round(m_full["far"] * 100, 2), "ota_far_054": ota_full["ota_far_054"], "ota_far_062": ota_full["ota_far_062"],
        "thr_alert": THR_ALERT, "thr_opt": THR_OPT,
        "ota_recall": compute_ota_recall_for_model(full_model, device), "per_scenario": ota_full["per_scenario"],
    }
    for name, gate, notch in (("notch only, no gate (median on)", False, True),
                              ("gate only, no notch (median on)", True, False)):
        r = compute_ota_far_for_model(full_model, device, use_gate=gate, use_notch=notch, use_median=True)
        t3[name] = {"auc": None, "rec": None, "far": None, "ota_far_054": r["ota_far_054"],
                    "ota_far_062": r["ota_far_062"], "per_scenario": r["per_scenario"]}
    t3["w/o RMS gate + notch (median on)"] = {
        "auc": None, "rec": None, "far": None,
        "ota_far_054": ota_nogate_med["ota_far_054"], "ota_far_062": ota_nogate_med["ota_far_062"],
    }
    t3["w/o gate + notch + median (raw)"] = {
        "auc": None, "rec": None, "far": None,
        "ota_far_054": ota_raw["ota_far_054"], "ota_far_062": ota_raw["ota_far_062"],
    }
    t3["ADPCM round-trip input"] = {
        "auc": round(m_adpcm["auc"], 4), "rec": round(m_adpcm["rec"] * 100, 1),
        "far": round(m_adpcm["far"] * 100, 2), "ota_far_054": ota_adpcm["ota_far_054"], "ota_far_062": ota_adpcm["ota_far_062"],
    }
    STATE_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")

    if skip_train:
        return

    ckpt_dir = OUT_ROOT / "ablation_ckpts_merged"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # (name, ckpt_filename, model_builder, mode)
    # mode: "full" | "no_hum" | "itu_only"
    variants = [
        ("w/o delta channel", "ab_no_delta.pt", lambda: DroneCNNAblation(use_delta=False, use_temp_stats=True), "full"),
        ("GAP, no temporal stats", "ab_gap.pt", lambda: DroneCNNAblation(use_delta=True, use_temp_stats=False), "full"),
        ("w/o synthetic hum (real ESP32 retained)",
         "ab_no_synthetic_hum_real_esp32_retained_v2.pt",
         lambda: DroneCNN(), "no_hum"),
        ("Baseline CNN, original data", "ab_base_itu_only.pt", lambda: BaselineCNN405k(), "itu_only"),
        ("Baseline CNN, merged data", "ab_base_merged.pt", lambda: BaselineCNN405k(), "full"),
    ]

    class NoHumDataset(tv3.DroneAudioDataset):
        """Same train augmentation as DroneAudioDataset, except synthetic 253-259 Hz hum.

        Real ESP32-hum recordings remain in the training items and noise pool.
        """
        def _augment(self, wav, label):
            x = wav.copy()
            if random.random() < 0.75:
                x = np.roll(x, random.randint(0, CLIP_SAMPLES - 1))
            if label == 1 and random.random() < 0.30:
                x = self._speed_rpm_shift(x, random.uniform(0.92, 1.08))
            if random.random() < 0.25:
                b, a = random.choice(self.bp_bank)
                x = filtfilt(b, a, x).astype(np.float32)
            if label == 1 and self.noise_pool and random.random() < 0.50:
                bg = random.choice(self.noise_pool)
                scale = (float(np.sqrt(np.mean(x ** 2)) + 1e-6)) / (
                    (float(np.sqrt(np.mean(bg ** 2)) + 1e-6)) * (10.0 ** (random.uniform(0.0, 16.0) / 20.0))
                )
                x = x + bg * scale
            if label == 0 and self.noise_pool and random.random() < 0.20:
                bg = random.choice(self.noise_pool)
                scale = (float(np.sqrt(np.mean(x ** 2)) + 1e-6)) / (
                    (float(np.sqrt(np.mean(bg ** 2)) + 1e-6)) * (10.0 ** (random.uniform(-6.0, 6.0) / 20.0))
                )
                x = x + bg * scale
            if random.random() < 0.50:
                x = x + np.random.normal(0.0, random.uniform(0.0005, 0.008), size=CLIP_SAMPLES).astype(np.float32)
            x = x * (10.0 ** (random.uniform(-14.0, 6.0) / 20.0))
            pk = float(np.max(np.abs(x)))
            return (x / pk * 0.95 if pk > 0.99 else x).astype(np.float32)

    itu_val_items = [it for it in val_items if it["source"] in ("itu_drone", "itu_bg")]
    has_both_itu_val = len({it["label"] for it in itu_val_items}) == 2
    itu_va_loader = DataLoader(tv3.DroneAudioDataset(itu_val_items, [], train=False), batch_size=64, shuffle=False) if has_both_itu_val else va_loader

    for vname, ckpt_name, builder, mode in variants:
        ckpt_path = ckpt_dir / ckpt_name
        model = builder().to(device)
        val_loader_v = itu_va_loader if mode == "itu_only" else va_loader

        if ckpt_path.exists():
            print(f"[ABLATION] Loading verified checkpoint {ckpt_path.name}...")
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        else:
            print(f"\n[ABLATION] Training '{vname}' (mode={mode}, {epochs} epochs max, matched schedule)...")
            tv3.set_seed(SEED)
            if mode == "itu_only":
                tr_items_v = [it for it in train_items if it["source"] in ("itu_drone", "itu_bg")]
                sampler = tv3.make_source_balanced_sampler(tr_items_v)
                tr_ds_v = tv3.DroneAudioDataset(tr_items_v, [], train=False)
            elif mode == "no_hum":
                # Keep all real training recordings, including the ESP32-hum
                # negatives. Remove ONLY the synthetic 253-259 Hz sinusoid:
                # NoHumDataset._augment() below mirrors the regular augmentation
                # pipeline but deliberately omits that synthetic-hum block.
                tr_items_v = train_items

                assert any(
                    it["source"] == "no_drone_esp32_hum"
                    for it in tr_items_v
                ), "Real ESP32-hum training clips are missing from this ablation."

                npool_v = [
                    it["wav"] for it in tr_items_v
                    if it["label"] == 0
                    and it["source"] in tv3.BG_MIX_SOURCES
                ]
                sampler = tv3.make_source_balanced_sampler(tr_items_v)
                tr_ds_v = NoHumDataset(tr_items_v, npool_v, train=True)
            else:
                tr_items_v = train_items
                sampler = tv3.make_source_balanced_sampler(tr_items_v)
                tr_ds_v = tv3.DroneAudioDataset(tr_items_v, noise_pool, train=True)

            tr_loader = DataLoader(tr_ds_v, batch_size=64, sampler=sampler, num_workers=0, pin_memory=(device.type == "cuda"))

            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            crit = nn.BCEWithLogitsLoss()
            best_sc, no_imp = -1.0, 0
            for ep in range(1, epochs + 1):
                model.train()
                for xb, yb in tr_loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(xb, apply_spec_aug=True), yb * 0.94 + 0.03)
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                _, yv, pv = tv3.evaluate_clean(model, val_loader_v, device)
                vm = tv3.compute_metrics(yv, pv, thr=0.50)
                sc = 0.70 * vm["f1"] + 0.30 * vm["auc"]
                if sc > best_sc:
                    best_sc, no_imp = sc, 0
                    torch.save(model.state_dict(), ckpt_path)
                else:
                    no_imp += 1
                print(f"  Ep {ep:02d}/{epochs} | Val F1={vm['f1']:.4f} | AUC={vm['auc']:.4f} | FAR={vm['far']*100:.2f}%")
                if no_imp >= 8 and ep >= 18:
                    break
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

        # Calibrate each variant's own thresholds strictly on Validation for fair comparison
        _, yv_cal, pv_cal = tv3.evaluate_clean(model, val_loader_v, device)
        v_opt_thr, v_alert_thr, _ = tv3.calibrate_thresholds(yv_cal, pv_cal)
        print(f"  [CAL] '{vname}' -> Opt Thr={v_opt_thr:.2f} | Alert Thr={v_alert_thr:.2f}")

        _, yt_v, yp_v = tv3.evaluate_clean(model, te_loader, device)
        mv = tv3.compute_metrics(yt_v, yp_v, thr=v_alert_thr)
        ota_v = compute_ota_far_for_model(
            model, device, use_gate=True, use_notch=True, use_median=True,
            thr_alert=v_alert_thr, thr_opt=v_opt_thr,
        )
        t3[vname] = {
            "auc": round(mv["auc"], 4), "rec": round(mv["rec"] * 100, 1),
            "far": round(mv["far"] * 100, 2), "ota_far_054": ota_v["ota_far_054"], "ota_far_062": ota_v["ota_far_062"],
            "thr_alert": v_alert_thr, "thr_opt": v_opt_thr,
            "ota_recall": compute_ota_recall_for_model(model, device, thr_alert=v_alert_thr, thr_opt=v_opt_thr),
            "per_scenario": ota_v["per_scenario"],
        }
        STATE_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")


# =============================================================================
# 6. PDF REPORT + GRAPHS + SUMMARY.TXT
# =============================================================================
def style_table(tbl, font_size=8.0):
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444444")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 0 else "white")
            cell.set_text_props(color="#0F172A")


def generate_pdf_report(state: dict):
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9})

    t4 = state.get("table4", {})
    t3 = state.get("table3", {})
    t1_b = state.get("table1_drone_recall", {})
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    t01_fp = RAW_WAV_DIR / "T-01.wav"
    if t01_fp.exists():
        w01, _ = sf.read(str(t01_fp), dtype="float32")
        seg = w01[: min(len(w01), SAMPLE_RATE * 5)]
        seg = seg - np.mean(seg)
        seg_notch = apply_notch_256(seg)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
        f_sp, t_sp, Sxx = spectrogram(seg, fs=SAMPLE_RATE, nperseg=1024, noverlap=768)
        mask_f = f_sp <= 1000
        ax1.pcolormesh(t_sp, f_sp[mask_f], 10 * np.log10(Sxx[mask_f] + 1e-12), shading="gouraud", cmap="inferno")
        ax1.axhline(256, color="cyan", ls="--", lw=1.0, label="256 Hz Self-Noise")
        ax1.set_title("T-01 Quiet Room Spectrogram (M5StickC Plus 2)")
        ax1.set_xlabel("Time (s)"); ax1.set_ylabel("Frequency (Hz)"); ax1.legend(loc="upper right", fontsize=8)

        f_w, p_raw = welch(seg, fs=SAMPLE_RATE, nperseg=4096)
        _, p_not = welch(seg_notch, fs=SAMPLE_RATE, nperseg=4096)
        m_w = (f_w >= 40) & (f_w <= 1000)
        ax2.plot(f_w[m_w], 10 * np.log10(p_raw[m_w] + 1e-15), color="#B91C1C", lw=1.4, label="Raw M5StickC (256 Hz Peak)")
        ax2.plot(f_w[m_w], 10 * np.log10(p_not[m_w] + 1e-15), color="#1D4ED8", lw=1.2, ls="--", label="After 256 Hz Notch (Q=30)")
        ax2.axvline(256, color="#64748B", ls=":", lw=1.0)
        ax2.set_title("Power Spectral Density (Before vs After Notch)")
        ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("PSD (dB/Hz)"); ax2.grid(True, alpha=0.3); ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(GRAPHS_DIR / "fig1_self_noise_256hz.png")
        plt.close(fig)

    dist_ids = [("T-05", "Drone 0m"), ("T-06", "Drone 3m"), ("T-07", "Drone 8m"), ("T-08", "Drone+2V 0m")]
    present = [(sid, lbl) for sid, lbl in dist_ids if sid in t4]
    if present:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=200)
        xs = np.arange(len(present))
        r54 = [t4[s]["full"]["rate_054"] for s, _ in present]
        r62 = [t4[s]["full"]["rate_062"] for s, _ in present]
        rms_v = [t4[s]["full"]["rms_mean"] for s, _ in present]
        gat_v = [t4[s]["full"]["gated_pct"] for s, _ in present]

        w = 0.34
        b1 = ax1.bar(xs - w / 2, r54, w, color="#15803D", label=f"Detection Rate @ Thr={THR_ALERT:.2f}")
        b2 = ax1.bar(xs + w / 2, r62, w, color="#0369A1", label=f"Detection Rate @ Thr={THR_OPT:.2f}")
        for bars in (b1, b2):
            for b in bars:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8)
        ax1.set_xticks(xs); ax1.set_xticklabels([l for _, l in present])
        ax1.set_ylim(0, 112); ax1.set_ylabel("Detection Rate (%)")
        ax1.set_title("Continuous OTA Drone Recall vs Distance & 2-Voice Mix")
        ax1.grid(True, axis="y", alpha=0.3); ax1.legend(fontsize=8)

        ax2.plot(xs, rms_v, marker="o", lw=2, color="#1E293B", label="Mean Received RMS (dBFS)")
        ax2.axhline(RMS_GATE_DBFS, color="#DC2626", ls="--", lw=1.2, label="RMS Gate (-48 dBFS)")
        ax2.set_xticks(xs); ax2.set_xticklabels([l for _, l in present])
        ax2.set_ylabel("Received Level (dBFS)"); ax2.set_title("Received Level & Gate Suppression (%)")
        ax2.grid(True, axis="y", alpha=0.3); ax2.legend(loc="lower left", fontsize=8)
        ax2b = ax2.twinx()
        ax2b.bar(xs, gat_v, width=0.35, alpha=0.25, color="#DC2626")
        ax2b.set_ylabel("Gated Windows (%)", color="#B91C1C"); ax2b.set_ylim(0, 105)
        fig.tight_layout()
        fig.savefig(GRAPHS_DIR / "fig_distance_decay.png")
        plt.close(fig)

    neg_ids = [("T-01", "Quiet 0m"), ("T-02", "Speech 0m"), ("T-03", "Music 0m"), ("T-04", "Other Neg 0m")]
    neg_p = [(sid, lbl) for sid, lbl in neg_ids if sid in t4]
    if neg_p:
        fig, ax = plt.subplots(figsize=(9.8, 4.3), dpi=200)
        xs = np.arange(len(neg_p)); w = 0.26
        f_raw = [t4[s]["raw_no_fe"]["rate_054"] for s, _ in neg_p]
        f_ngm = [t4[s]["no_gate_notch_med"]["rate_054"] for s, _ in neg_p]
        f_full = [t4[s]["full"]["rate_054"] for s, _ in neg_p]
        b1 = ax.bar(xs - w, f_raw, w, color="#DC2626", alpha=0.85, label="Raw (w/o Gate, Notch, Median)")
        b2 = ax.bar(xs, f_ngm, w, color="#D97706", alpha=0.88, label="w/o Gate + Notch (Median On)")
        b3 = ax.bar(xs + w, f_full, w, color="#0F766E", alpha=0.92, label="Full Front End (Gate + Notch + Median)")
        for bars in (b1, b2, b3):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", fontsize=7.5)
        ax.set_xticks(xs); ax.set_xticklabels([l for _, l in neg_p])
        ax.set_ylabel(f"Over-the-Air False Alarm Rate (%) @ Thr={THR_ALERT:.2f}")
        ax.set_title("Front-End Component Impact on OTA False Alarm Rate (Aligned with Table III)")
        ax.set_ylim(0, max(12.0, max(f_raw + f_ngm + f_full) + 5.0))
        ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(GRAPHS_DIR / "fig_ota_far_comparison.png")
        plt.close(fig)

    order_t4 = [
        ("T-01", "Quiet room", "0 m"),
        ("T-02", "Speech playback", "0 m"),
        ("T-03", "Music playback", "0 m"),
        ("T-04", "Other neg (Eng/ESC/Bird/BG)", "0 m"),
        ("T-05", "Drone, near", "0 m"),
        ("T-06", "Drone, mid", "3 m"),
        ("T-07", "Drone, far", "8 m"),
        ("T-08", "Drone + 2-voice speech", "0 m"),
    ]
    order_t3 = [
        "DroneCNN v3 (full)",
        "w/o delta channel",
        "GAP, no temporal stats",
        "w/o synthetic hum (real ESP32 retained)",
        "w/o RMS gate + notch (median on)",
        "w/o gate + notch + median (raw)",
        "notch only, no gate (median on)",
        "gate only, no notch (median on)",
        "ADPCM round-trip input",
        "Baseline CNN, original data",
        "Baseline CNN, merged data",
    ]

    with PdfPages(str(PDF_PATH)) as pdf:
        fig = plt.figure(figsize=(11.0, 8.0), dpi=200)
        fig.text(0.04, 0.94, "FIXED EVALUATION REPORT — TABLE IV (CONTINUOUS OTA M5STICKC PLUS 2)", fontsize=12.5, fontweight="bold")
        fig.text(0.04, 0.905, f"Generated: {ts_str} | Continuous 30ms-crossfaded tracks | 1s buf, 250ms hop, -48 dBFS gate, 256 Hz notch (Q=30), 3-win median", fontsize=8.2, color="#475569")

        for y_lbl, y_box, title_sub, rkey, akey, ckey in [
            (0.86, 0.49, f"Table IV-A: Fixed Alert Threshold = {THR_ALERT:.2f}", "rate_054", "alerts_054", "ci_054"),
            (0.44, 0.07, f"Table IV-B: Fixed Opt-F1 Threshold = {THR_OPT:.2f}", "rate_062", "alerts_062", "ci_062"),
        ]:
            fig.text(0.04, y_lbl, title_sub, fontsize=10, fontweight="bold")
            rows = []
            for sid, name, dist in order_t4:
                if sid in t4:
                    d = t4[sid]["full"]
                    rows.append([
                        sid, name, dist, str(d["n"]), f"{d['rms_mean']:.1f}", f"{d['peak_dbfs']:.1f}",
                        f"{d['gated_pct']:.1f}%", str(d[akey]), f"{d[rkey]:.2f}%", f"[{d[ckey][0]:.1f}, {d[ckey][1]:.1f}]"
                    ])
                else:
                    rows.append([sid, name, dist, "-", "-", "-", "-", "-", "-", "-"])
            ax = fig.add_axes([0.03, y_box, 0.94, 0.35]); ax.axis("off")
            tb = ax.table(
                cellText=rows,
                colLabels=["ID", "Scenario", "Dist.", "n", "RMS (dBFS)", "Peak (dBFS)", "Gated", "Alerts", "Rate (%)", "95% CI"],
                loc="center", cellLoc="center", bbox=[0, 0, 1, 1],
            )
            style_table(tb, font_size=7.8)
        pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(11.0, 8.0), dpi=200)
        n_test_str = state.get("offline_test_n", "?")
        fig.text(0.04, 0.94, f"TABLE III — MERGED-CORPUS ABLATIONS (Unseen Test n={n_test_str}, Per-Model Val-Calibrated Alert Thr) & OTA FAR", fontsize=11, fontweight="bold")
        rows_t3 = []
        for v in order_t3:
            d = t3.get(v, {})
            auc_s = f"{d['auc']:.4f}" if d.get("auc") is not None else "—"
            rf_s = f"{d['rec']:.1f} / {d['far']:.2f}" if d.get("rec") is not None else "—"
            thr_s = f"{d['thr_alert']:.2f}" if d.get("thr_alert") is not None else f"{THR_ALERT:.2f}"
            o54_s = f"{d['ota_far_054']:.2f}%" if d.get("ota_far_054") is not None else "[Not run]"
            o62_s = f"{d['ota_far_062']:.2f}%" if d.get("ota_far_062") is not None else "—"
            rows_t3.append([v, thr_s, auc_s, rf_s, o54_s, o62_s])

        ax_t3 = fig.add_axes([0.04, 0.44, 0.92, 0.46]); ax_t3.axis("off")
        tb3 = ax_t3.table(
            cellText=rows_t3,
            colLabels=["Variant", "Alert Thr", "Offline AUC", "Offline Rec./FAR (%)", "OTA FAR @ Alert", "OTA FAR @ Opt"],
            loc="center", cellLoc="center", bbox=[0, 0, 1, 1],
        )
        style_table(tb3, font_size=8.0)

        if t1_b:
            fig.text(0.04, 0.38, "Table I Supplement — Per-Source Drone Recall (All 3 Drone Sources)", fontsize=10.5, fontweight="bold")
            r_b = [
                [
                    k, str(v["n"]),
                    f"{v['recall_054']:.1f}% ({v['ci_054'][0]:.1f}-{v['ci_054'][1]:.1f})",
                    f"{v['recall_062']:.1f}% ({v['ci_062'][0]:.1f}-{v['ci_062'][1]:.1f})",
                ]
                for k, v in t1_b.items()
            ]
            ax_b = fig.add_axes([0.04, 0.12, 0.78, 0.23]); ax_b.axis("off")
            tbb = ax_b.table(
                cellText=r_b,
                colLabels=["Drone Category", "Test n", f"Recall @ {THR_ALERT:.2f} (95% CI)", f"Recall @ {THR_OPT:.2f} (95% CI)"],
                loc="center", cellLoc="center", bbox=[0, 0, 1, 1],
            )
            style_table(tbb, font_size=8.3)
        pdf.savefig(fig); plt.close(fig)

        for gname, gtitle in [
            ("fig1_self_noise_256hz.png", "Figure 1 — Quiet-Room Hardware Self-Noise Audit (256 Hz Peak)"),
            ("fig_distance_decay.png", "Continuous OTA Distance Decay (0 m, 3 m, 8 m) & Drone + 2-Voice Mix"),
            ("fig_ota_far_comparison.png", "OTA False Alarm Rate: Aligned Front-End Ablation"),
        ]:
            gp = GRAPHS_DIR / gname
            if gp.exists():
                fig = plt.figure(figsize=(11.0, 6.2), dpi=200)
                fig.text(0.04, 0.94, gtitle, fontsize=12, fontweight="bold")
                ax = fig.add_axes([0.04, 0.06, 0.92, 0.84])
                ax.imshow(plt.imread(str(gp)))
                ax.axis("off")
                pdf.savefig(fig); plt.close(fig)

    lines = [
        "======================================================================",
        "  FIXED PAPER TABLES III & IV — COMPLETE REPORT SUMMARY",
        "======================================================================",
        f"Generated: {ts_str} | Offline Unseen Test n={state.get('offline_test_n', '?')} | Full-Model Alert Thr={THR_ALERT:.2f} | Opt Thr={THR_OPT:.2f}",
        "",
        "--- TABLE IV (CONTINUOUS OTA, M5STICKC PLUS 2) ---",
    ]
    for sid, name, dist in order_t4:
        if sid in t4:
            d = t4[sid]["full"]
            lines.append(
                f"{sid} | {name:28s} | {dist:3s} | n={d['n']:3d} | RMS={d['rms_mean']:5.1f} | Peak={d['peak_dbfs']:5.1f} | "
                f"Clip={d['clipped_pct']:4.2f}% | Gated={d['gated_pct']:5.1f}% | "
                f"Thr{THR_ALERT:.2f}: {d['alerts_054']}/{d['n']} ({d['rate_054']:.2f}%, CI {d['ci_054']}) | "
                f"Thr{THR_OPT:.2f}: {d['alerts_062']}/{d['n']} ({d['rate_062']:.2f}%, CI {d['ci_062']})"
            )
    lines += ["", "--- TABLE III (MERGED ABLATIONS, PER-MODEL VAL-CALIBRATED THR + OTA FAR) ---"]
    for v in order_t3:
        d = t3.get(v, {})
        lines.append(
            f"{v:32s} | Thr={d.get('thr_alert', THR_ALERT)} | AUC={d.get('auc')} | "
            f"Rec/FAR={d.get('rec')}/{d.get('far')} | OTA_alert={d.get('ota_far_054')} | OTA_opt={d.get('ota_far_062')}"
        )
    if t1_b:
        lines += ["", "--- TABLE I SUPPLEMENT (ALL 3 DRONE CATEGORIES) ---"]
        for k, v in t1_b.items():
            lines.append(f"{k:16s} | n={v['n']:3d} | Rec@{THR_ALERT:.2f}={v['recall_054']}% {v['ci_054']} | Rec@{THR_OPT:.2f}={v['recall_062']}% {v['ci_062']}")
    lines += ["", "--- DRONE PLAYBACK DETECTION % [@alert, @opt] ---"]
    lines += [f"{v:32s} | {t3[v]['ota_recall']}" for v in order_t3 if t3.get(v, {}).get("ota_recall")]
    lines += ["", "--- NEGATIVES PER SCENARIO [positives @alert, @opt, windows] ---"]
    lines += [f"{v:32s} | {t3[v]['per_scenario']}" for v in order_t3 if t3.get(v, {}).get("per_scenario")]
    SUMMARY_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[OK] PDF Report -> {PDF_PATH}")
    print(f"[OK] Summary    -> {SUMMARY_TXT}")


# =============================================================================
# 7. MAIN
# =============================================================================
def main():
    global stop_udp
    parser = argparse.ArgumentParser(description="Fixed Paper Evaluation for Tables III & IV")
    parser.add_argument("--mode", choices=["all", "ota", "ablations", "report", "non-itu-audit"], default="all")
    parser.add_argument("--skip-train-ablations", action="store_true")
    parser.add_argument("--ablation-epochs", type=int, default=30)
    parser.add_argument("--rerecord-all", action="store_true", help="do not reuse T-01/T-02/T-04 from paper_eval_results_clean")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.mode != "non-itu-audit":
        reuse_negative_recordings(allow_reuse=not args.rerecord_all)
    load_thresholds_from_meta()
    state = json.loads(STATE_JSON.read_text(encoding="utf-8")) if STATE_JSON.exists() else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Device: {device.type.upper()} | Output: {OUT_ROOT.resolve()}")

    set_windows_keep_awake(True)
    try:
        if args.mode == "non-itu-audit":
            run_non_itu_audit(device)
            return

        if args.mode in ("all", "ota"):
            model = DroneCNN().to(device)
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
            model.eval()
            tracks = collect_test_v3_tracks()

            threading.Thread(target=udp_listener, daemon=True).start()
            wait_for_esp32()
            t4 = state.setdefault("table4", {})

            def run_and_score(sid, title, track_fp, dur=None):
                fp = record_scenario(sid, title, track_fp, duration_sec=dur)
                wav, _ = sf.read(str(fp), dtype="float32")
                trim = (sid != "T-01")
                res_full = evaluate_ota_wav(wav, model, device, use_gate=True, use_notch=True, use_median=True, trim_edges=trim)
                res_ngm = evaluate_ota_wav(wav, model, device, use_gate=False, use_notch=False, use_median=True, trim_edges=trim)
                res_raw = evaluate_ota_wav(wav, model, device, use_gate=False, use_notch=False, use_median=False, trim_edges=trim)
                t4[sid] = {"title": title, "full": res_full, "no_gate_notch_med": res_ngm, "raw_no_fe": res_raw}
                STATE_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")
                print(
                    f"  [RESULT {sid}] n={res_full['n']} | RMS={res_full['rms_mean']:.1f} dBFS | "
                    f"Gated={res_full['gated_pct']:.1f}% | Thr{THR_ALERT:.2f}={res_full['rate_054']:.2f}% | Thr{THR_OPT:.2f}={res_full['rate_062']:.2f}%"
                )

            print("\n=== STEP 1/3: PLACE M5STICKC PLUS 2 AT ~0.3-0.5 m (NO CLIPPING) ===")
            input("Press ENTER when sensor is ready and room is quiet...")
            run_and_score("T-01", "Quiet room (0 m)", None, dur=QUIET_DURATION_SEC)
            run_and_score("T-02", "Speech playback (0 m)", tracks["T-02"])
            run_and_score("T-03", "Music playback (0 m)", tracks["T-03"])
            run_and_score("T-04", "Other categories (0 m)", tracks["T-04"])
            run_and_score("T-05", "Drone, near (0 m)", tracks["T-05"])
            run_and_score("T-08", "Drone + 2-voice speech (0 m)", tracks["T-08"])

            print("\n=== STEP 2/3: MOVE M5STICKC PLUS 2 TO 3.0 m ===")
            input("Move sensor to 3 m, then press ENTER...")
            run_and_score("T-06", "Drone, mid (3 m)", tracks["T-06"])

            print("\n=== STEP 3/3: MOVE M5STICKC PLUS 2 TO 8.0 m ===")
            input("Move sensor to 8 m, then press ENTER...")
            run_and_score("T-07", "Drone, far (8 m)", tracks["T-07"])
            stop_udp = True

        if args.mode in ("all", "ablations"):
            if not state.get("table4") and RAW_WAV_DIR.exists():
                m_ota = DroneCNN().to(device)
                m_ota.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
                m_ota.eval()
                score_existing_ota_wavs(m_ota, device, state)
            run_table3_ablations(device, state, skip_train=args.skip_train_ablations, epochs=args.ablation_epochs)

        generate_pdf_report(state)
    finally:
        stop_udp = True
        set_windows_keep_awake(False)


if __name__ == "__main__":
    main()
