import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import time
from collections import defaultdict
from math import gcd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from scipy.signal import butter, filtfilt, resample_poly
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model import DroneCNN

SAMPLE_RATE = 16000
CLIP_SAMPLES = SAMPLE_RATE


def log(msg: str):
    print(msg, flush=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fix_clip_length(wav: np.ndarray, target_len: int = CLIP_SAMPLES) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if len(wav) > target_len:
        start = (len(wav) - target_len) // 2
        wav = wav[start : start + target_len]
    elif len(wav) < target_len:
        out = np.zeros(target_len, dtype=np.float32)
        out[: len(wav)] = wav
        wav = out
    return (wav - float(np.mean(wav))).astype(np.float32)


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE and sr > 0:
        g = gcd(SAMPLE_RATE, int(sr))
        wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return wav


def infer_recording_group(source_name: str, stem: str) -> str:
    """
    Leak-free recording-level group key:
    - Keeps consecutive 1s slices from the same flight/recording in ONE split.
    - Guarantees every category has enough groups for a fair unseen test audit.
    """
    parts = stem.split("_")
    if source_name in ("no_drone_esp32_hum", "no_drone_ads_mix"):
        return stem
    if source_name == "drone_youtube":
        num_str = parts[-1].lstrip("c")
        blk = int(num_str) // 10 if num_str.isdigit() else 0
        return f"{'_'.join(parts[:-1])}_blk{blk}"
    if source_name == "drone_kaggle":
        core = stem[3:] if stem.startswith("kd_") else stem
        core = re.sub(r"_\d+$", "", core)              # strip slice idx
        base = re.sub(r"[_\-\s]*\d+[_\-]*$", "", core)  # strip chunk counter
        if len(base) >= 4:
            return f"kd_{base}"
        nums = re.findall(r"\d+", core)
        if nums:
            return f"kd_blk_{int(nums[-1]) // 12}"
        return f"kd_{core}"
    if source_name == "no_drone_kaggle_unknown":
        return stem
    if len(parts) >= 2 and parts[-1].isdigit() and len(parts[-1]) <= 2:
        return "_".join(parts[:-1])
    return stem


# =============================================================================
# LOADERS (OFFICIAL DISJOINT ITU + LEAK-FREE GROUPED DATASETS_V3)
# =============================================================================
def _load_itu_group_map(root: Path) -> dict[str, str]:
    """
    Loads interval/group mapping from ITU ARIS Lab groups.json so 50%-overlapping
    1 s clips from the same source recording interval stay together across
    Train/Validation splits.
    """
    candidates = [
        root / "splits" / "groups.json",
        root / "groups.json",
        root / "metadata" / "groups.json",
    ]
    for gp in candidates:
        if not gp.exists():
            continue
        raw = json.loads(gp.read_text(encoding="utf-8"))
        mapping = {str(seg["file"]): str(seg["group"]) for seg in raw["segments"]}
        if mapping:
            log(f"  [OK] Loaded ITU interval groups from {gp.relative_to(root)} ({len(set(mapping.values()))} intervals)")
            return mapping
    log("  [WARN] ITU groups.json not found in snapshot; falling back to filename stem prefix.")
    return {}


def load_itu_aris_lab():
    log("[1/3] Loading ITU ARIS Lab Acoustic Drone Dataset (official interval-disjoint split + groups.json)...")
    root = Path(snapshot_download("imm61/itu-aris-lab-acoustic-drone-dataset", repo_type="dataset"))
    split_file = root / "splits" / "split_interval_disjoint.json"
    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    assignment = split_data.get("assignment", split_data)
    itu_groups = _load_itu_group_map(root)

    tv_items, test_items = [], []
    matched_groups = 0
    for rel_path, split_name in assignment.items():
        fp = root / rel_path
        if not fp.exists():
            fp = root / "audio" / rel_path
        if not fp.exists():
            continue
        is_drone = 1 if ("drone" in rel_path.lower() and "background" not in rel_path.lower()) else 0
        try:
            wav, sr = sf.read(str(fp), dtype="float32")
            clip = fix_clip_length(resample_to_16k(wav, sr))
        except Exception:
            continue
        gid = (
            itu_groups.get(rel_path)
            or itu_groups.get(f"audio/{rel_path}")
            or itu_groups.get(fp.name)
            or itu_groups.get(fp.stem)
        )
        if gid is None:
            raise RuntimeError(f"No ITU interval ID for {rel_path}; check groups.json")
        matched_groups += 1
        group_key = f"itu_interval::{gid}"
        item = {
            "wav": clip,
            "label": is_drone,
            "source": "itu_drone" if is_drone else "itu_bg",
            "group": group_key,
            "id": fp.stem,
        }
        if str(split_name).lower() == "test":
            test_items.append(item)
        else:
            tv_items.append(item)

    log(
        f"  [OK] ITU ARIS Lab: {len(tv_items)} train/val + {len(test_items)} unseen test "
        f"(interval-mapped={matched_groups}/{len(tv_items) + len(test_items)})"
    )
    return tv_items, test_items


BG_MIX_SOURCES = {
    "no_drone_speech",
    "no_drone_music",
    "no_drone_engines_vehicles",
    "no_drone_esc50",
    "no_drone_esp32_hum",
    "no_drone_kaggle_unknown",
    "no_drone_birds",
    "room_noise",
}

YOUTUBE_TEST_VIDEO = "yt_dji_4models"   # one whole video held out, fixed before any new result
TEST_PERCENT = 18

# Kaggle drone audio has only a few recording sessions, so each session stays in ONE split.
# Fixed before retraining: do not change these after seeing results.
KAGGLE_TEST_SESSION = "drone::Membo_2-membo"
KAGGLE_VAL_SESSION = "drone::Membo_1-membo"


def parent_key(source: str, stem: str) -> str:
    """Same parent recording -> same key, whichever datasets_v3 folder the clip is in."""
    if source in ("drone_kaggle", "drone_alemadi"):
        core = re.sub(r"_g\d+_\d+$", "", stem).rstrip("_")
        core = re.sub(r"_\d+$", "", core)               # chunk index
        return "drone::" + re.sub(r"_\d+-", "-", core)  # segment number -> whole session
    if source == "drone_youtube":
        return "yt::" + re.sub(r"_c\d+$", "", stem)
    esc = re.search(r"(?<!\d)\d-(\d+)-[A-Z]-\d+", stem)
    if esc:  # ESC-50 source-recording ID (esc50, birds, kaggle_unknown, alemadi)
        return "esc::" + esc.group(1)
    if source in ("no_drone_kaggle_unknown", "no_drone_alemadi"):
        core = re.sub(r"_g\d+_\d+$", "", stem)
        return "noise::" + re.sub(r"[\d_]+$", "", core)
    return f"{source}::{infer_recording_group(source, stem)}"


def is_test_key(key: str) -> bool:
    if key.startswith("yt::"):
        return key == "yt::" + YOUTUBE_TEST_VIDEO
    if key.startswith("drone::"):
        return key == KAGGLE_TEST_SESSION
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % 100 < TEST_PERCENT


def split_train_val(all_tv: list[dict], all_test: list[dict], seed: int = 42, val_fraction: float = 0.15):
    """Group-disjoint Train/Validation split (also used by run_ablation_clean.py)."""
    keys = {it["group"] for it in all_tv if not it["group"].startswith("drone::")}
    for it in all_tv + all_test:
        if it["group"].startswith("drone::"):  # old per-segment key, used only to repeat the draw
            seg = "drone::" + re.sub(r"_\d+$", "", re.sub(r"_g\d+_\d+$", "", it["id"]).rstrip("_"))
            if int(hashlib.sha1(seg.encode("utf-8")).hexdigest()[:8], 16) % 100 >= TEST_PERCENT:
                keys.add(seg)
    gkeys = sorted(keys)
    random.Random(seed).shuffle(gkeys)
    val_g = {k for k in gkeys[: max(1, int(val_fraction * len(gkeys)))] if not k.startswith("drone::")}
    val_g.add(KAGGLE_VAL_SESSION)  # all other non-test Kaggle sessions go to Train

    grp_map = defaultdict(list)
    for it in all_tv:
        grp_map[it["group"]].append(it)
    train_items, val_items = [], []
    for gk, items in grp_map.items():
        (val_items if gk in val_g else train_items).extend(items)
    return train_items, val_items


def skip_reason(source: str, wf: Path) -> str | None:
    # Pre-mixed broadcast/ad clips combine raw speech/music/engine files across splits -> drop static copies
    # and synthesize mixes strictly from TRAIN clips on the fly inside DroneAudioDataset._augment().
    if source == "no_drone_ads_mix":
        return "pre-mixed copy (replaced by train-only on-the-fly mixing)"
    if source.startswith("drone_") and wf.stem.lower().startswith("mixed"):
        return "noise-mixed copy"
    if source.endswith("_alemadi"):
        twin_dir = "drone_kaggle" if source == "drone_alemadi" else "no_drone_kaggle_unknown"
        twin = wf.parent.parent / twin_dir / (re.sub(r"_g\d+_\d+$", "", wf.stem) + ".wav")
        if twin.exists():
            return "duplicate of a Kaggle file"
    return None


def audit_near_duplicates(trainval: list[dict], test: list[dict], block: int = 1000, show_top: int = 10):
    """Independent of file names: compares the audio itself (same alignment, any gain)."""
    def unit(items):
        m = np.stack([x["wav"] for x in items]).astype(np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(n, 1e-9)

    te = unit(test)
    best = np.zeros(len(test), dtype=np.float32)
    best_tv_idx = np.zeros(len(test), dtype=np.int64)
    for i in range(0, len(trainval), block):
        sims = np.abs(te @ unit(trainval[i : i + block]).T)
        blk_idx = sims.argmax(axis=1)
        blk_val = sims[np.arange(len(test)), blk_idx]
        upd = blk_val > best
        best[upd] = blk_val[upd]
        best_tv_idx[upd] = i + blk_idx[upd]

    log("\n[AUDIT] Test clips whose audio resembles a train/val clip")
    log(f"  {'source':28s} {'test':>5s} {'corr>0.99':>10s} {'corr>0.70':>10s}")
    for src in sorted({x["source"] for x in test}):
        c = best[[x["source"] == src for x in test]]
        log(f"  {src:28s} {len(c):5d} {int((c > 0.99).sum()):10d} {int((c > 0.70).sum()):10d}")
    log(f"  {'TOTAL':28s} {len(best):5d} {int((best > 0.99).sum()):10d} {int((best > 0.70).sum()):10d}")

    hits = np.where(best > 0.70)[0]
    if len(hits) > 0 and show_top > 0:
        hits = hits[np.argsort(-best[hits])[:show_top]]
        log(f"  [TOP {len(hits)} MATCHES > 0.70]")
        for hi in hits:
            te_it = test[int(hi)]
            tv_it = trainval[int(best_tv_idx[hi])]
            log(
                f"    corr={best[hi]:.4f} | TEST {te_it['source']}/{te_it['id']} "
                f"<-> TV {tv_it['source']}/{tv_it['id']}"
            )


def load_merged_datasets():
    log("[2/3] Loading datasets_v3/ (Kaggle + YouTube DJI + Speech + Music + Engines + Birds + ESC-50 + 256Hz Hum)...")
    tv_items, test_items, noise_pool = [], [], []

    # NOTE (leak fix): the augmentation noise pool is NOT filled here any more.
    # It is built in main() from TRAIN items only, after the train/val split.
    data_root = Path("datasets_v3")
    if data_root.exists():
        for sub in sorted(data_root.iterdir()):
            if not sub.is_dir():
                continue
            name = sub.name
            label = 1 if name.startswith("drone_") else 0
            loaded_tv, loaded_te, skipped = 0, 0, defaultdict(int)
            for wf in sorted(sub.glob("*.wav")):
                reason = skip_reason(name, wf)
                if reason:
                    skipped[reason] += 1
                    continue
                try:
                    wav, sr = sf.read(str(wf), dtype="float32")
                    clip = fix_clip_length(resample_to_16k(wav, sr))
                except Exception:
                    continue
                key = parent_key(name, wf.stem)
                item = {"wav": clip, "label": label, "source": name, "group": key, "id": wf.stem}
                if is_test_key(key):
                    test_items.append(item)
                    loaded_te += 1
                else:
                    tv_items.append(item)
                    loaded_tv += 1
            log(f"  [OK] {name:26s} (lbl={label}): {loaded_tv:5d} train/val + {loaded_te:4d} test | skipped {dict(skipped)}")

    # Optional real ESP32 room_noise/ folder
    for rn_dir in [Path("room_noise"), Path("..") / "room_noise", Path("..") / "DroneCNN_v2_v3_Pack" / "room_noise"]:
        if rn_dir.is_dir():
            rn_cnt = 0
            for wf in sorted(rn_dir.glob("*.wav")):
                try:
                    wav, sr = sf.read(str(wf), dtype="float32")
                    wav = resample_to_16k(wav, sr)
                    n_full = max(1, len(wav) // CLIP_SAMPLES)
                    for i in range(min(n_full, 120)):
                        c = fix_clip_length(wav[i * CLIP_SAMPLES : (i + 1) * CLIP_SAMPLES])
                        tv_items.append({"wav": c, "label": 0, "source": "room_noise", "group": f"rm::{wf.stem}", "id": f"{wf.stem}_{i}"})
                        rn_cnt += 1
                except Exception:
                    continue
            if rn_cnt > 0:
                log(f"  [OK] Loaded {rn_cnt} real ESP32/room noise clips from {rn_dir}")
                break

    return tv_items, test_items, noise_pool


# =============================================================================
# FAST PHYSICS-INFORMED AUDIO AUGMENTATION (PRECOMPUTED FILTER BANKS!)
# =============================================================================
def build_bp_bank():
    nyq = SAMPLE_RATE / 2.0
    bank = []
    for lo in (120, 180, 250, 320):
        for hi in (3200, 4500, 5800, 6800):
            bank.append(butter(2, [lo / nyq, hi / nyq], btype="band"))
    return bank


class DroneAudioDataset(Dataset):
    def __init__(self, items: list[dict], noise_pool: list[np.ndarray], train: bool = True):
        self.items = items
        self.noise_pool = noise_pool
        self.train = train
        self.t = np.arange(CLIP_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        self.bp_bank = build_bp_bank() if train else []
        self.idx_base = np.arange(CLIP_SAMPLES, dtype=np.float32)

    def __len__(self):
        return len(self.items)

    def _speed_rpm_shift(self, x: np.ndarray, factor: float) -> np.ndarray:
        """Fast +/-8% RPM pitch/speed shift via linear interpolation (improves cross-DJI generalization)."""
        new_len = int(CLIP_SAMPLES / factor)
        pos = np.linspace(0, CLIP_SAMPLES - 1, new_len, dtype=np.float32)
        shifted = np.interp(pos, self.idx_base, x).astype(np.float32)
        if len(shifted) >= CLIP_SAMPLES:
            return shifted[:CLIP_SAMPLES]
        reps = int(np.ceil(CLIP_SAMPLES / len(shifted)))
        return np.tile(shifted, reps)[:CLIP_SAMPLES]

    def _augment(self, wav: np.ndarray, label: int) -> np.ndarray:
        x = wav.copy()

        # 1. Circular time shift
        if random.random() < 0.75:
            x = np.roll(x, random.randint(0, CLIP_SAMPLES - 1))

        # 2. Subtle +/-8% RPM pitch shift on drones (generalizes across DJI Mini/Air/Mavic/FPV/Avata)
        if label == 1 and random.random() < 0.30:
            x = self._speed_rpm_shift(x, random.uniform(0.92, 1.08))

        # 3. General band-pass augmentation (no phone-speaker cutoff simulation)
        if random.random() < 0.25:
            b, a = random.choice(self.bp_bank)
            x = filtfilt(b, a, x).astype(np.float32)

        # 4a. Mix real train-only background hard negatives behind drones
        if label == 1 and self.noise_pool and random.random() < 0.50:
            bg = random.choice(self.noise_pool)
            x_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-6)
            b_rms = float(np.sqrt(np.mean(bg ** 2)) + 1e-6)
            snr_db = random.uniform(0.0, 16.0)
            scale = x_rms / (b_rms * (10.0 ** (snr_db / 20.0)))
            x = x + bg * scale

        # 4b. Train-only on-the-fly negative-on-negative mix (replaces static no_drone_ads_mix leak)
        if label == 0 and self.noise_pool and random.random() < 0.20:
            bg = random.choice(self.noise_pool)
            x_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-6)
            b_rms = float(np.sqrt(np.mean(bg ** 2)) + 1e-6)
            snr_db = random.uniform(-6.0, 6.0)
            scale = x_rms / (b_rms * (10.0 ** (snr_db / 20.0)))
            x = x + bg * scale

        # 5. ESP32 256 Hz I2S/Wi-Fi self-noise invariance on BOTH classes
        if random.random() < 0.35:
            x_rms = float(np.sqrt(np.mean(x ** 2)) + 1e-6)
            f_hum = random.uniform(253.0, 259.0)
            hum_amp = x_rms * random.uniform(0.03, 0.25)
            x = x + hum_amp * np.sin(2.0 * np.pi * f_hum * self.t + random.uniform(0, 2 * np.pi))

        # 6. Mild mic floor noise + random gain
        if random.random() < 0.50:
            x = x + np.random.normal(0.0, random.uniform(0.0005, 0.008), size=CLIP_SAMPLES).astype(np.float32)

        gain = 10.0 ** (random.uniform(-14.0, 6.0) / 20.0)
        x = x * gain
        peak = float(np.max(np.abs(x)))
        if peak > 0.99:
            x = x / peak * 0.95
        return x.astype(np.float32)

    def __getitem__(self, idx):
        item = self.items[idx]
        wav = item["wav"]
        lbl = float(item["label"])
        if self.train:
            wav = self._augment(wav, item["label"])
        return torch.from_numpy(wav), torch.tensor(lbl, dtype=torch.float32)


def make_source_balanced_sampler(train_items: list[dict]) -> WeightedRandomSampler:
    """
    Source-aware balanced sampling:
      - Exact 50% Class 1 (Drone) / 50% Class 0 (No-Drone) per epoch.
      - Within each class, uses inverse-power source weights so smaller critical
        sources (YouTube DJI, Birds, 256Hz Hum, Room Noise) aren't drowned out.
    """
    src_counts = defaultdict(int)
    for it in train_items:
        src_counts[it["source"]] += 1

    raw_w = []
    class_totals = {0: 0.0, 1: 0.0}
    for it in train_items:
        w = 1.0 / (src_counts[it["source"]] ** 0.70)
        raw_w.append(w)
        class_totals[it["label"]] += w

    final_w = [w / (2.0 * class_totals[it["label"]]) for it, w in zip(train_items, raw_w)]
    return WeightedRandomSampler(final_w, num_samples=len(train_items), replacement=True)


# =============================================================================
# EVALUATION, CALIBRATION & OVERFITTING DIAGNOSTIC
# =============================================================================
@torch.no_grad()
def evaluate_clean(model, loader, device):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    ys, probs = [], []
    loss_sum, n_items = 0.0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb, apply_spec_aug=False)
        loss = criterion(logits, yb)
        loss_sum += float(loss.item()) * len(yb)
        n_items += len(yb)
        p = torch.sigmoid(logits).cpu().numpy()
        p = np.clip(np.nan_to_num(p, nan=0.5), 1e-6, 1.0 - 1e-6)
        ys.append(yb.cpu().numpy())
        probs.append(p)
    yt = np.concatenate(ys).astype(int)
    yp = np.concatenate(probs).astype(float)
    return loss_sum / max(1, n_items), yt, yp


def compute_metrics(yt, yp, thr=0.50):
    pred = (yp >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    far = fp / max(1, fp + tn)
    tpr = tp / max(1, tp + fn)
    return {
        "acc": float(accuracy_score(yt, pred)),
        "prec": float(precision_score(yt, pred, zero_division=0)),
        "rec": float(tpr),
        "far": float(far),
        "f1": float(f1_score(yt, pred, zero_division=0)),
        "auc": float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def calibrate_thresholds(yv, pv):
    """Calibrates BOTH Optimal-F1 and Low-FAR (FAR <= 2.0%) thresholds on Validation ONLY."""
    best_f1_thr, best_f1 = 0.50, -1.0
    low_far_thr, best_rec_low_far = 0.75, -1.0

    for thr in np.linspace(0.15, 0.92, 78):
        m = compute_metrics(yv, pv, thr=float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_f1_thr = float(thr)
        if m["far"] <= 0.020 and m["rec"] > best_rec_low_far:
            best_rec_low_far = m["rec"]
            low_far_thr = float(thr)

    if best_rec_low_far < 0:
        low_far_thr = min(0.85, best_f1_thr + 0.12)

    return round(best_f1_thr, 2), round(low_far_thr, 2), float(best_f1)


# =============================================================================
# 6-PAGE PUBLICATION-GRADE PDF REPORT
# =============================================================================
def build_pdf_report(
    out_dir: Path,
    history: list[dict],
    overfit_diag: dict,
    test_items: list[dict],
    yt, yp,
    opt_thr: float,
    alert_thr: float,
    eda_audit: dict,
):
    graphs_dir = out_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    m_opt = compute_metrics(yt, yp, opt_thr)
    m_alert = compute_metrics(yt, yp, alert_thr)

    with open(out_dir / "training_history_v3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader()
        w.writerows(history)

    with open(out_dir / "test_predictions_v3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "true_label", "prob_clean"])
        for it, p1 in zip(test_items, yp):
            w.writerow([it["id"], it["source"], it["label"], f"{p1:.6f}"])

    pdf_path = out_dir / "DroneCNN_v3_Final_Report.pdf"
    with PdfPages(str(pdf_path)) as pdf:
        # PAGE 1: Executive Summary & Merged Dataset EDA Audit
        fig = plt.figure(figsize=(11, 7.2))
        fig.suptitle("DroneCNN v3 Final Merged Report — Executive Summary & Dataset Audit", fontsize=14, fontweight="bold", y=0.97)

        ax_txt = fig.add_axes([0.05, 0.56, 0.90, 0.35])
        ax_txt.axis("off")
        k_eda = eda_audit.get("kaggle_binary_drone", {})
        summary_lines = [
            "Architecture : DroneCNN v3 (2-Ch Log-Mel 96x63 + Delta + Temporal Mean/Std/Max + SpecAugment + SpatialDropout2D)",
            f"Unseen Test (Optimal F1 Thr={opt_thr:.2f}) : Acc={m_opt['acc']*100:.2f}% | F1={m_opt['f1']:.4f} | Recall={m_opt['rec']*100:.2f}% | FAR={m_opt['far']*100:.2f}% | ROC-AUC={m_opt['auc']:.4f}",
            f"Unseen Test (Low-FAR Alert Thr={alert_thr:.2f}) : Acc={m_alert['acc']*100:.2f}% | F1={m_alert['f1']:.4f} | Recall={m_alert['rec']*100:.2f}% | FAR={m_alert['far']*100:.2f}%",
            f"Overfitting Audit (Clean Train->Val): Loss Gap={overfit_diag['loss_gap']:+.4f} | F1 Gap={overfit_diag['f1_gap']:+.4f} | AUC Gap={overfit_diag['auc_gap']:+.4f} -> {overfit_diag['status']}",
            f"Kaggle Dataset Cleaning Audit      : Raw Drone={k_eda.get('raw_drone_files',0)}, Raw Unknown={k_eda.get('raw_unknown_files',0)} | Filtered Silent/Corrupt={k_eda.get('skipped_silent_or_corrupt',0)}, Duplicates={k_eda.get('skipped_duplicates',0)}",
        ]
        ax_txt.text(0.01, 0.95, "\n".join(summary_lines), va="top", family="monospace", fontsize=8.8,
                    bbox=dict(boxstyle="round,pad=0.6", facecolor="#F4F6F9", edgecolor="#B0BEC5"))

        ax_bar = fig.add_axes([0.24, 0.08, 0.71, 0.44])
        final_counts = eda_audit.get("final_counts", {})
        if final_counts:
            s_keys = sorted(final_counts.keys())
            vals = [final_counts[k] for k in s_keys]
            cols = ["#2E7D32" if k.startswith("drone_") else "#37474F" for k in s_keys]
            y_pos = np.arange(len(s_keys))
            bars = ax_bar.barh(y_pos, vals, color=cols, alpha=0.88)
            ax_bar.set_yticks(y_pos); ax_bar.set_yticklabels(s_keys, fontsize=8.5)
            ax_bar.set_xlabel("Clean 1.0s Clips in datasets_v3/ (Green = Drone, Slate = Hard Negative) + ITU ARIS Lab")
            ax_bar.grid(True, axis="x", alpha=0.3)
            for b, v in zip(bars, vals):
                ax_bar.text(b.get_width() + 25, b.get_y() + b.get_height()/2, str(v), va="center", fontsize=8, fontweight="bold")
        fig.savefig(graphs_dir / "01_executive_eda_summary.png", dpi=150)
        pdf.savefig(fig); plt.close(fig)

        # PAGE 2: Training Dynamics
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        ep = [h["epoch"] for h in history]
        axes[0].plot(ep, [h["train_loss"] for h in history], marker="o", ms=4, label="Train Loss (Aug)")
        axes[0].plot(ep, [h["val_loss"] for h in history], marker="s", ms=4, label="Val Loss (Clean)")
        axes[0].set_title("Loss Convergence (Pure FP32 + SpecAugment)")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE Loss"); axes[0].grid(True, alpha=0.3); axes[0].legend()

        axes[1].plot(ep, [h["val_acc"] * 100 for h in history], marker="o", ms=4, label="Val Acc (%)")
        axes[1].plot(ep, [h["val_f1"] * 100 for h in history], marker="s", ms=4, label="Val F1 (%)")
        axes[1].plot(ep, [h["val_auc"] * 100 for h in history], marker="d", ms=4, label="Val AUC (%)")
        axes[1].plot(ep, [h["val_far"] * 100 for h in history], marker="^", ms=4, label="Val FAR (%)")
        axes[1].set_title("Validation Accuracy, F1, AUC & False Alarm Rate")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score (%)"); axes[1].grid(True, alpha=0.3); axes[1].legend()
        fig.tight_layout()
        fig.savefig(graphs_dir / "02_training_curves.png", dpi=150)
        pdf.savefig(fig); plt.close(fig)

        # PAGE 3: Clean Overfitting Audit + Threshold Sensitivity Sweep
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        labels_ov = ["Accuracy", "F1-Score", "ROC-AUC"]
        tr_vals = [overfit_diag["train"]["acc"]*100, overfit_diag["train"]["f1"]*100, overfit_diag["train"]["auc"]*100]
        va_vals = [overfit_diag["val"]["acc"]*100, overfit_diag["val"]["f1"]*100, overfit_diag["val"]["auc"]*100]
        te_vals = [overfit_diag["test"]["acc"]*100, overfit_diag["test"]["f1"]*100, overfit_diag["test"]["auc"]*100]
        x = np.arange(len(labels_ov)); w = 0.25
        axes[0].bar(x - w, tr_vals, w, label="Train (Clean)", color="#1565C0")
        axes[0].bar(x,     va_vals, w, label="Val (Clean)",   color="#2E7D32")
        axes[0].bar(x + w, te_vals, w, label="Test (Unseen)", color="#EF6C00")
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels_ov)
        axes[0].set_ylim(max(50, min(tr_vals + va_vals + te_vals) - 6), 101.5)
        axes[0].set_ylabel("Score (%)")
        axes[0].set_title(f"Clean Overfitting Check ({overfit_diag['status']})\nLoss: Tr={overfit_diag['train_loss']:.4f} | Va={overfit_diag['val_loss']:.4f} | Te={overfit_diag['test_loss']:.4f}", fontsize=9.5)
        axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend()

        thrs = np.linspace(0.10, 0.95, 86)
        f1s, tprs, fars = [], [], []
        for t in thrs:
            mt = compute_metrics(yt, yp, float(t))
            f1s.append(mt["f1"] * 100); tprs.append(mt["rec"] * 100); fars.append(mt["far"] * 100)
        axes[1].plot(thrs, f1s, lw=2, label="F1-Score (%)")
        axes[1].plot(thrs, tprs, lw=2, label="Drone Recall / TPR (%)")
        axes[1].plot(thrs, fars, lw=2, label="False Alarm Rate / FAR (%)")
        axes[1].axvline(opt_thr, color="black", ls="--", lw=1.2, label=f"Opt F1 Thr={opt_thr:.2f}")
        axes[1].axvline(alert_thr, color="#C62828", ls=":", lw=1.5, label=f"Low-FAR Alert Thr={alert_thr:.2f}")
        axes[1].set_title("Operational Threshold Trade-Off (Unseen Test)")
        axes[1].set_xlabel("Decision Threshold"); axes[1].set_ylabel("Percentage (%)")
        axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(graphs_dir / "03_overfit_and_threshold_sweep.png", dpi=150)
        pdf.savefig(fig); plt.close(fig)

        # PAGE 4: ROC & Precision-Recall (Full-Band)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        fpr, tpr, _ = roc_curve(yt, yp)
        axes[0].plot(fpr, tpr, lw=2, label=f"Full-Band Test (AUC={m_opt['auc']:.4f})")
        axes[0].plot([0, 1], [0, 1], "k:", alpha=0.5)
        axes[0].set_title("ROC Curve — Full-Band Test")
        axes[0].set_xlabel("False Alarm Rate (FPR)")
        axes[0].set_ylabel("Detection Rate (TPR)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        pr, rc, _ = precision_recall_curve(yt, yp)
        axes[1].plot(rc, pr, lw=2, label=f"Full-Band (PR-AUC={m_opt['pr_auc']:.4f})")
        axes[1].set_title("Precision-Recall Curve — Full-Band Test")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(graphs_dir / "04_roc_pr_full_band.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 5: Confusion Matrices (Full-Band Only)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
        panels = [
            (yp, opt_thr, f"Full-Band (Optimal F1 Thr={opt_thr:.2f})\nAcc={m_opt['acc']*100:.2f}% | FAR={m_opt['far']*100:.2f}%"),
            (yp, alert_thr, f"Full-Band (Low-FAR Thr={alert_thr:.2f})\nRec={m_alert['rec']*100:.1f}% | FAR={m_alert['far']*100:.2f}%"),
        ]
        for ax, (probs, thr_v, title) in zip(axes, panels):
            cm = confusion_matrix(yt, (probs >= thr_v).astype(int), labels=[0, 1])
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred: No-Drone", "Pred: Drone"], fontsize=8.5)
            ax.set_yticklabels(["True: No-Drone", "True: Drone"], fontsize=8.5)
            ax.set_title(title, fontsize=9.2)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{cm[r, c]}", ha="center", va="center", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(graphs_dir / "05_confusion_matrices_full_band.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 6: Complete Per-Category Unseen Test Audit
        src_groups = defaultdict(list)
        for it, p in zip(test_items, yp):
            src_groups[it["source"]].append((it["label"], p))

        names, scores, colors, labels_txt = [], [], [], []
        for sname in sorted(src_groups.keys()):
            pairs = src_groups[sname]
            lbl = pairs[0][0]
            probs_s = np.array([p for _, p in pairs])
            if lbl == 1:
                val = float(np.mean(probs_s >= opt_thr) * 100.0)
                names.append(f"{sname}\n(n={len(pairs)}, Recall)")
                scores.append(val)
                colors.append("#2E7D32")
                labels_txt.append(f"{val:.1f}% Det")
            else:
                far_s = float(np.mean(probs_s >= opt_thr) * 100.0)
                far_al = float(np.mean(probs_s >= alert_thr) * 100.0)
                names.append(f"{sname}\n(n={len(pairs)}, FAR)")
                scores.append(far_s)
                colors.append("#C62828")
                labels_txt.append(f"{far_s:.1f}% (Alert: {far_al:.1f}%)")

        fig, ax = plt.subplots(figsize=(11.5, 6.2))
        y_pos = np.arange(len(names))
        bars = ax.barh(y_pos, scores, color=colors, alpha=0.88)
        ax.set_yticks(y_pos); ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlim(0, 118)
        ax.set_xlabel("Percentage (%) — Green: Drone Detection Rate (Higher Better) | Red: False Alarm Rate (Lower Better)")
        ax.set_title(f"Complete Per-Category Unseen Test Audit (Opt Thr={opt_thr:.2f} | Alert Thr={alert_thr:.2f})")
        ax.grid(True, axis="x", alpha=0.3)
        for bar, txt in zip(bars, labels_txt):
            ax.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(graphs_dir / "06_per_category_audit.png", dpi=150)
        pdf.savefig(fig); plt.close(fig)

    return m_opt, m_alert, pdf_path


def export_stratified_test_folder(test_items: list[dict], out_dir: Path, max_per_class: int = 500):
    """Exports a balanced, source-stratified unseen test folder for ESP32 Mode 3 & OTA playback."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    d_dir = out_dir / "drone"
    n_dir = out_dir / "no_drone"
    d_dir.mkdir(parents=True, exist_ok=True)
    n_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    for lbl, folder, prefix in [(1, d_dir, "drone"), (0, n_dir, "no_drone")]:
        by_src = defaultdict(list)
        for it in test_items:
            if it["label"] == lbl:
                by_src[it["source"]].append(it)
        for k in by_src:
            rng.shuffle(by_src[k])

        selected = []
        keys = sorted(by_src.keys())
        while len(selected) < max_per_class and keys:
            next_keys = []
            for k in keys:
                if by_src[k] and len(selected) < max_per_class:
                    selected.append(by_src[k].pop())
                if by_src[k]:
                    next_keys.append(k)
            keys = next_keys

        for i, it in enumerate(selected, start=1):
            sf.write(str(folder / f"{prefix}_{i:04d}_{it['source']}.wav"), np.clip(it["wav"], -1, 1), SAMPLE_RATE, subtype="PCM_16")

    log(f"[OK] Exported stratified unseen test folder -> {out_dir}/ ({len(list(d_dir.glob('*.wav')))} drone + {len(list(n_dir.glob('*.wav')))} no_drone)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--check-only", action="store_true", help="build and audit the split, then stop")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    log("========================================================================")
    log(f"  DRONECNN v3 FINAL MERGED TRAINING (FP32) | Device: {device.type.upper()} ({dev_name})")
    log("========================================================================")

    itu_tv, itu_test = load_itu_aris_lab()
    loc_tv, loc_test, _ = load_merged_datasets()

    all_tv = itu_tv + loc_tv
    all_test = itu_test + loc_test

    # Strictly group-disjoint Train / Validation split
    sessions = sorted({x["group"] for x in all_tv + all_test if x["source"] == "drone_kaggle"})
    log(f"  Kaggle sessions found: {sessions}")
    assert {KAGGLE_TEST_SESSION, KAGGLE_VAL_SESSION} <= set(sessions), "Kaggle session names do not match"
    train_items, val_items = split_train_val(all_tv, all_test)

    # Assert zero group leakage across Train / Val / Test
    tr_g = {x["group"] for x in train_items}
    va_g = {x["group"] for x in val_items}
    te_g = {x["group"] for x in all_test}
    assert len(tr_g & va_g) == 0, "Train/Val group leakage detected!"
    assert len((tr_g | va_g) & te_g) == 0, "TrainVal/Test group leakage detected!"

    log("\n[3/3] VERIFIED ZERO-LEAKAGE SPLIT:")
    log(f"  Train : {len(train_items):5d} (drone={sum(x['label']==1 for x in train_items)}, no_drone={sum(x['label']==0 for x in train_items)})")
    log(f"  Val   : {len(val_items):5d} (drone={sum(x['label']==1 for x in val_items)}, no_drone={sum(x['label']==0 for x in val_items)})")
    log(f"  Test  : {len(all_test):5d} (drone={sum(x['label']==1 for x in all_test)}, no_drone={sum(x['label']==0 for x in all_test)})")

    # LEAK FIX: hard-negative pool for augmentation comes from TRAIN groups only.
    noise_pool = [x["wav"] for x in train_items
                  if x["label"] == 0 and x["source"] in BG_MIX_SOURCES]
    np_g = {x["group"] for x in train_items if x["label"] == 0 and x["source"] in BG_MIX_SOURCES}
    assert len(np_g & va_g) == 0, "NoisePool/Val group leakage detected!"
    assert len(np_g & te_g) == 0, "NoisePool/Test group leakage detected!"
    log(f"  Noise pool (train-only hard negatives): {len(noise_pool)} clips")

    # Record exact split membership for reproducibility and GitHub archival
    results_dir = Path("training_results_v3_clean")
    results_dir.mkdir(exist_ok=True)
    def _counts(items):
        c = defaultdict(int)
        for x in items:
            c[x["source"]] += 1
        return dict(sorted(c.items()))
    split_manifest = {
        "seed": 42,
        "grouping_note": (
            "ITU: official interval-disjoint split, groups.json IDs. Other folders: parent-recording key "
            "shared across folders; noise-mixed drone copies, pre-mixed no_drone_ads_mix copies, and "
            "Al-Emadi/Kaggle duplicates removed. Kaggle drone audio is split by whole recording session."
        ),
        "summary": {
            "train_total": len(train_items),
            "val_total": len(val_items),
            "test_total": len(all_test),
            "train_by_source": _counts(train_items),
            "val_by_source": _counts(val_items),
            "test_by_source": _counts(all_test),
        },
        "train": [{"id": x["id"], "source": x["source"], "label": x["label"], "group": x["group"]} for x in train_items],
        "validation": [{"id": x["id"], "source": x["source"], "label": x["label"], "group": x["group"]} for x in val_items],
        "test": [{"id": x["id"], "source": x["source"], "label": x["label"], "group": x["group"]} for x in all_test],
    }
    manifest_text = json.dumps(split_manifest, indent=2)
    (results_dir / "split_manifest_v3_clean.json").write_text(manifest_text, encoding="utf-8")
    Path("split_manifest_v3_clean.json").write_text(manifest_text, encoding="utf-8")

    audit_near_duplicates(train_items + val_items, all_test)
    if args.check_only:
        log("\n[CHECK ONLY] Split written and audited. No training was run.")
        return

    sampler = make_source_balanced_sampler(train_items)
    tr_ds = DroneAudioDataset(train_items, noise_pool, train=True)
    tr_clean_ds = DroneAudioDataset(train_items, [], train=False)
    va_ds = DroneAudioDataset(val_items, [], train=False)
    te_ds = DroneAudioDataset(all_test, [], train=False)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=(device.type == "cuda"))
    tr_clean_loader = DataLoader(tr_clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = DroneCNN(sample_rate=SAMPLE_RATE, n_mels=96).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  Model : DroneCNN v3 ({n_params:,} params, {n_params*4/1e6:.2f} MB FP32)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    best_score = -1.0
    best_epoch = 1
    no_improve = 0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, n_batches = 0.0, 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            yb_smooth = yb * 0.94 + 0.03

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, apply_spec_aug=True)
            loss = criterion(logits, yb_smooth)
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, n_batches)

        val_loss, yv, pv = evaluate_clean(model, va_loader, device)
        vm = compute_metrics(yv, pv, thr=0.50)

        sel_score = 0.70 * vm["f1"] + 0.30 * vm["auc"]
        tag = ""
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), "drone_cnn_v3_clean.pt")
            tag = " <-- BEST"
        else:
            no_improve += 1

        history.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_loss": val_loss,
            "val_acc": vm["acc"],
            "val_f1": vm["f1"],
            "val_auc": vm["auc"],
            "val_far": vm["far"],
        })
        log(
            f"Epoch {epoch:02d}/{args.epochs} | TrLoss={avg_loss:.4f} | VaLoss={val_loss:.4f} | "
            f"Val Acc={vm['acc']*100:5.2f}% | F1={vm['f1']:.4f} | FAR={vm['far']*100:5.2f}% | AUC={vm['auc']:.4f}{tag}"
        )

        if no_improve >= args.patience and epoch >= 18:
            log(f"[EARLY STOP] No validation improvement for {args.patience} epochs. Restoring best Epoch {best_epoch}.")
            break

    elapsed = time.time() - t0
    log(f"\n[OK] Training finished in {elapsed/60:.1f} min. Restoring best weights (Epoch {best_epoch})...")
    model.load_state_dict(torch.load("drone_cnn_v3_clean.pt", map_location=device, weights_only=True))

    # Calibrate thresholds strictly on Validation set
    val_loss_c, yv, pv = evaluate_clean(model, va_loader, device)
    opt_thr, alert_thr, val_opt_f1 = calibrate_thresholds(yv, pv)
    mv_opt = compute_metrics(yv, pv, opt_thr)
    mv_alert = compute_metrics(yv, pv, alert_thr)
    log(
        f"[OK] Calibrated on Validation -> Optimal F1 Thr={opt_thr:.2f} "
        f"(Val F1={val_opt_f1:.4f}, Rec={mv_opt['rec']*100:.1f}%, FAR={mv_opt['far']*100:.2f}%) | "
        f"Low-FAR Alert Thr={alert_thr:.2f} (Rec={mv_alert['rec']*100:.1f}%, FAR={mv_alert['far']*100:.2f}%)"
    )

    # Apples-to-apples Clean Overfitting Audit
    tr_loss_c, ytr_c, ptr_c = evaluate_clean(model, tr_clean_loader, device)
    te_loss_c, yt, yp = evaluate_clean(model, te_loader, device)

    m_tr_c = compute_metrics(ytr_c, ptr_c, opt_thr)
    m_va_c = compute_metrics(yv, pv, opt_thr)
    m_te_c = compute_metrics(yt, yp, opt_thr)

    loss_gap = val_loss_c - tr_loss_c
    f1_gap = m_tr_c["f1"] - m_va_c["f1"]
    auc_gap = m_tr_c["auc"] - m_va_c["auc"]
    if f1_gap > 0.08 or loss_gap > 0.15:
        status = "OVERFITTING"
    elif f1_gap > 0.04 or loss_gap > 0.08:
        status = "MILD OVERFITTING"
    else:
        status = "GOOD GENERALIZATION"

    overfit_diag = {
        "best_epoch": best_epoch,
        "train_loss": tr_loss_c, "val_loss": val_loss_c, "test_loss": te_loss_c,
        "train": m_tr_c, "val": m_va_c, "test": m_te_c,
        "loss_gap": loss_gap, "f1_gap": f1_gap, "auc_gap": auc_gap, "status": status,
    }

    log("\n================ CLEAN OVERFITTING DIAGNOSTIC ================")
    log("Metric    | Train (Clean) | Validation    | Test (Unseen)")
    log(f"Loss      | {tr_loss_c:<13.4f} | {val_loss_c:<13.4f} | {te_loss_c:<13.4f}")
    log(f"Accuracy  | {m_tr_c['acc']*100:<12.2f}% | {m_va_c['acc']*100:<12.2f}% | {m_te_c['acc']*100:<12.2f}%")
    log(f"F1-Score  | {m_tr_c['f1']:<13.4f} | {m_va_c['f1']:<13.4f} | {m_te_c['f1']:<13.4f}")
    log(f"ROC-AUC   | {m_tr_c['auc']:<13.4f} | {m_va_c['auc']:<13.4f} | {m_te_c['auc']:<13.4f}")
    log(f"VERDICT   : {status} (Loss Gap={loss_gap:+.4f}, F1 Gap={f1_gap:+.4f})")
    log("==============================================================")

    eda_path = Path("datasets_v3") / "eda_audit.json"
    eda_audit = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}

    out_dir = Path("training_results_v3_clean")
    out_dir.mkdir(exist_ok=True)
    m_opt, m_alert, pdf_path = build_pdf_report(
        out_dir, history, overfit_diag, all_test, yt, yp, opt_thr, alert_thr, eda_audit
    )

    meta = {
        "model_version": "DroneCNN_v3_Final_Merged",
        "sample_rate": SAMPLE_RATE,
        "n_mels": 96,
        "n_fft": 1024,
        "hop_length": 256,
        "optimal_f1_threshold": opt_thr,
        "low_far_alert_threshold": alert_thr,
        "recommended_rms_gate_dbfs": -48.0,
        "recommended_notch_hz": 256.0,
        "best_epoch": best_epoch,
        "overfit_status": status,
        "test_metrics_opt": m_opt,
        "test_metrics_alert": m_alert,
    }
    Path("drone_cnn_v3_clean_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    export_stratified_test_folder(all_test, Path("test_v3_clean"), max_per_class=500)

    log("\n========================================================================")
    log(f"  UNSEEN TEST (Opt Thr={opt_thr:.2f})   : Acc={m_opt['acc']*100:.2f}% | F1={m_opt['f1']:.4f} | Rec={m_opt['rec']*100:.2f}% | FAR={m_opt['far']*100:.2f}% | AUC={m_opt['auc']:.4f}")
    log(f"  LOW-FAR ALERT (Thr={alert_thr:.2f})   : Acc={m_alert['acc']*100:.2f}% | F1={m_alert['f1']:.4f} | Rec={m_alert['rec']*100:.2f}% | FAR={m_alert['far']*100:.2f}%")
    log(f"  PDF Report -> {pdf_path}")
    log("========================================================================")


if __name__ == "__main__":
    main()
