import asyncio
import collections
from contextlib import asynccontextmanager
import csv
import os
import random
import socket
import threading
import time
from datetime import datetime

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
import uvicorn

from model import DroneCNN, SAMPLE_RATE, CLIP_SAMPLES

UDP_IP = "0.0.0.0"
UDP_PORT = 5005
MODEL_PATH = "drone_cnn.pt"
PDF_PATH = "evaluation_report.pdf"
HW_PDF_PATH = "esp32_hardware_test_report.pdf"
ALERTS_DIR = "alerts"
TEST_DIR = "test"

# Persistent log files saved on disk (survive server restarts)
TEXT_LOG_PATH = "detections.log"
CSV_LOG_PATH = "detections_log.csv"
CSV_HEADERS = [
    "timestamp",
    "date",
    "time",
    "sensor_ip",
    "confidence_pct",
    "raw_confidence_pct",
    "threshold_pct",
    "peak_hz",
    "rms_db",
    "clip_file",
]

ALERT_THRESHOLD = 0.75     # Adjustable live from the web UI
SILENCE_RMS_GATE = 0.002   # Ignore near-total mic silence
ALERT_COOLDOWN_SEC = 5.0   # Minimum seconds between logged alerts

os.makedirs(ALERTS_DIR, exist_ok=True)

buffer_lock = threading.Lock()
log_lock = threading.Lock()
ring_buffer = np.zeros(CLIP_SAMPLES, dtype=np.float32)
last_pkt_time = 0.0
last_sender_ip = "Waiting..."
pkt_counter = 0

clients: set[WebSocket] = set()
event_log = collections.deque(maxlen=100)


def init_log_files():
    """Ensure log files exist and reload recent history into the dashboard."""
    with log_lock:
        if not os.path.exists(TEXT_LOG_PATH):
            with open(TEXT_LOG_PATH, "w", encoding="utf-8") as f:
                f.write("# Acoustic C-UAS Drone Detection Log\n")
                f.write(f"# Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("# --------------------------------------------------------------------------\n")

        if not os.path.exists(CSV_LOG_PATH):
            with open(CSV_LOG_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_HEADERS)
        else:
            try:
                with open(CSV_LOG_PATH, "r", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                for row in reversed(rows[-100:]):
                    event_log.append({
                        "timestamp": row.get("timestamp", ""),
                        "time": row.get("time", ""),
                        "sensor_ip": row.get("sensor_ip", ""),
                        "confidence": float(row.get("confidence_pct", 0.0)),
                        "peak_hz": int(float(row.get("peak_hz", 0))),
                        "rms_db": float(row.get("rms_db", -80.0)),
                        "file": row.get("clip_file", ""),
                    })
                if rows:
                    print(f"[LOG] Loaded {len(rows)} past detections from {CSV_LOG_PATH}")
            except Exception as e:
                print(f"[LOG] Warning loading existing CSV log: {e}")


def record_detection_log(
    now_dt: datetime,
    sensor_ip: str,
    smooth_prob: float,
    raw_prob: float,
    threshold: float,
    peak_hz: int,
    rms_db: float,
    wav_name: str,
) -> dict:
    """Append a confirmed drone detection to detections.log and detections_log.csv."""
    ts_full = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    date_str = now_dt.strftime("%Y-%m-%d")
    time_str = now_dt.strftime("%H:%M:%S")
    conf_pct = round(smooth_prob * 100.0, 1)
    raw_pct = round(raw_prob * 100.0, 1)
    thr_pct = round(threshold * 100.0, 1)
    rms_val = round(rms_db, 1)

    log_line = (
        f"[{ts_full}] DRONE DETECTED | Node: {sensor_ip} | "
        f"Confidence: {conf_pct:.1f}% (raw: {raw_pct:.1f}%) | "
        f"Threshold: {thr_pct:.1f}% | Peak: {peak_hz} Hz | "
        f"Level: {rms_val:.1f} dB | Clip: {ALERTS_DIR}/{wav_name}\n"
    )

    with log_lock:
        with open(TEXT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(log_line)
            f.flush()

        write_header = not os.path.exists(CSV_LOG_PATH) or os.path.getsize(CSV_LOG_PATH) == 0
        with open(CSV_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(CSV_HEADERS)
            writer.writerow([
                ts_full,
                date_str,
                time_str,
                sensor_ip,
                conf_pct,
                raw_pct,
                thr_pct,
                peak_hz,
                rms_val,
                wav_name,
            ])
            f.flush()

    return {
        "timestamp": ts_full,
        "time": time_str,
        "sensor_ip": sensor_ip,
        "confidence": conf_pct,
        "peak_hz": peak_hz,
        "rms_db": rms_val,
        "file": wav_name,
    }


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def count_test_files() -> tuple[int, int]:
    d_dir = os.path.join(TEST_DIR, "drone")
    n_dir = os.path.join(TEST_DIR, "no_drone")
    d_cnt = len([f for f in os.listdir(d_dir) if f.endswith(".wav")]) if os.path.isdir(d_dir) else 0
    n_cnt = len([f for f in os.listdir(n_dir) if f.endswith(".wav")]) if os.path.isdir(n_dir) else 0
    return d_cnt, n_cnt


def udp_receiver_thread():
    global ring_buffer, last_pkt_time, last_sender_ip, pkt_counter
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
    sock.bind((UDP_IP, UDP_PORT))
    print(f"[UDP] Listening for ESP32 / M5StickC Plus 2 audio on {get_local_ip()}:{UDP_PORT}...")

    while True:
        data, addr = sock.recvfrom(4096)
        if len(data) < 2:
            continue
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        n = len(samples)
        with buffer_lock:
            if n >= CLIP_SAMPLES:
                ring_buffer[:] = samples[-CLIP_SAMPLES:]
            else:
                ring_buffer = np.roll(ring_buffer, -n)
                ring_buffer[-n:] = samples
            last_pkt_time = time.time()
            last_sender_ip = addr[0]
            pkt_counter += 1


async def broadcast(message: dict):
    dead = []
    for ws in list(clients):
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


async def inference_loop():
    global pkt_counter
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] {MODEL_PATH} not found! Run 'python train.py' first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DroneCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    print(f"[AI] Loaded {MODEL_PATH} on {device}")
    print(f"[LOG] Logging confirmed detections to {TEXT_LOG_PATH} and {CSV_LOG_PATH}")

    prob_history = collections.deque(maxlen=3)
    last_alert_time = 0.0
    last_pkt_check = time.time()
    pkt_rate = 0.0
    pc_ip = get_local_ip()
    test_d, test_n = count_test_files()

    while True:
        await asyncio.sleep(0.25)

        now = time.time()
        with buffer_lock:
            wav = ring_buffer.copy()
            online = (now - last_pkt_time) < 2.0
            sender_ip = last_sender_ip
            if now - last_pkt_check >= 1.0:
                pkt_rate = pkt_counter / (now - last_pkt_check)
                pkt_counter = 0
                last_pkt_check = now

        if not online:
            payload = {
                "online": False,
                "pc_ip": pc_ip,
                "sender_ip": sender_ip,
                "pkt_rate": 0.0,
                "prob": 0.0,
                "raw_prob": 0.0,
                "threshold": round(ALERT_THRESHOLD * 100, 1),
                "alert": False,
                "rms_db": -80.0,
                "peak_hz": 0,
                "spectrum": [0.0] * 48,
                "has_pdf": os.path.exists(PDF_PATH),
                "has_hw_pdf": os.path.exists(HW_PDF_PATH),
                "test_counts": {"drone": test_d, "no_drone": test_n},
                "events": list(event_log),
            }
            await broadcast(payload)
            continue

        wav = wav - np.mean(wav)
        rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-9)
        rms_db = float(20.0 * np.log10(rms))

        fft_mag = np.abs(np.fft.rfft(wav * np.hanning(len(wav))))
        freqs = np.fft.rfftfreq(len(wav), 1.0 / SAMPLE_RATE)
        mask = (freqs >= 50) & (freqs <= 4000)
        sub_freqs, sub_mag = freqs[mask], fft_mag[mask]
        peak_hz = int(sub_freqs[np.argmax(sub_mag)]) if len(sub_mag) else 0

        bins = np.array_split(sub_mag, 48)
        spec_bars = [float(np.log1p(b.mean())) for b in bins]
        max_bar = max(spec_bars) if max(spec_bars) > 1e-6 else 1.0
        spec_bars = [round(v / max_bar, 3) for v in spec_bars]

        if rms < SILENCE_RMS_GATE:
            raw_prob = 0.0
        else:
            with torch.no_grad():
                t = torch.from_numpy(wav).unsqueeze(0).to(device)
                raw_prob = float(torch.sigmoid(model(t)).item())

        prob_history.append(raw_prob)
        smooth_prob = float(sum(prob_history) / len(prob_history))
        is_alert = smooth_prob >= ALERT_THRESHOLD

        if is_alert and (now - last_alert_time) >= ALERT_COOLDOWN_SEC:
            last_alert_time = now
            now_dt = datetime.now()
            ts_file = now_dt.strftime("%Y%m%d_%H%M%S")
            wav_name = f"drone_{ts_file}.wav"
            sf.write(os.path.join(ALERTS_DIR, wav_name), wav, SAMPLE_RATE)

            entry = record_detection_log(
                now_dt=now_dt,
                sensor_ip=sender_ip,
                smooth_prob=smooth_prob,
                raw_prob=raw_prob,
                threshold=ALERT_THRESHOLD,
                peak_hz=peak_hz,
                rms_db=rms_db,
                wav_name=wav_name,
            )
            event_log.appendleft(entry)
            print(
                f"[ALERT] {entry['timestamp']} | Node {sender_ip} | "
                f"{entry['confidence']}% | {peak_hz} Hz | logged to {TEXT_LOG_PATH} & {CSV_LOG_PATH}"
            )

        payload = {
            "online": True,
            "pc_ip": pc_ip,
            "sender_ip": sender_ip,
            "pkt_rate": round(pkt_rate, 1),
            "prob": round(smooth_prob * 100, 1),
            "raw_prob": round(raw_prob * 100, 1),
            "threshold": round(ALERT_THRESHOLD * 100, 1),
            "alert": is_alert,
            "rms_db": round(rms_db, 1),
            "peak_hz": peak_hz,
            "spectrum": spec_bars,
            "has_pdf": os.path.exists(PDF_PATH),
            "has_hw_pdf": os.path.exists(HW_PDF_PATH),
            "test_counts": {"drone": test_d, "no_drone": test_n},
            "events": list(event_log),
        }
        await broadcast(payload)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_log_files()
    threading.Thread(target=udp_receiver_thread, daemon=True).start()
    task = asyncio.create_task(inference_loop())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


class ThresholdBody(BaseModel):
    threshold: float


@app.get("/")
async def index():
    return FileResponse("index.html")


@app.get("/report")
async def get_report():
    if not os.path.exists(PDF_PATH):
        raise HTTPException(status_code=404, detail="evaluation_report.pdf not generated yet. Run train.py.")
    return FileResponse(PDF_PATH, media_type="application/pdf", filename=PDF_PATH)


@app.get("/hw-report")
async def get_hw_report():
    if not os.path.exists(HW_PDF_PATH):
        raise HTTPException(status_code=404, detail="Run 3_TEST_WITH_ESP32.bat first.")
    return FileResponse(HW_PDF_PATH, media_type="application/pdf", filename=HW_PDF_PATH)


@app.get("/logs/text")
async def get_text_log():
    if not os.path.exists(TEXT_LOG_PATH):
        return PlainTextResponse("# No detections logged yet.\n")
    return FileResponse(TEXT_LOG_PATH, media_type="text/plain", filename=TEXT_LOG_PATH)


@app.get("/logs/csv")
async def get_csv_log():
    if not os.path.exists(CSV_LOG_PATH):
        raise HTTPException(status_code=404, detail="Log CSV not initialized yet.")
    return FileResponse(CSV_LOG_PATH, media_type="text/csv", filename=CSV_LOG_PATH)


@app.get("/api/test-sample/{category}")
async def random_test_sample(category: str):
    if category not in ("drone", "no_drone"):
        raise HTTPException(status_code=400, detail="Category must be 'drone' or 'no_drone'")
    folder = os.path.join(TEST_DIR, category)
    if not os.path.isdir(folder):
        raise HTTPException(status_code=404, detail="test/ folder not ready. Run train.py first.")
    wavs = [f for f in os.listdir(folder) if f.endswith(".wav")]
    if not wavs:
        raise HTTPException(status_code=404, detail="No WAV files found.")
    chosen = random.choice(wavs)
    return {"category": category, "file": chosen, "url": f"/test-audio/{category}/{chosen}"}


@app.get("/test-audio/{category}/{filename}")
async def serve_test_audio(category: str, filename: str):
    if category not in ("drone", "no_drone"):
        raise HTTPException(status_code=400, detail="Invalid category")
    safe_name = os.path.basename(filename)
    path = os.path.join(TEST_DIR, category, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Test file not found")
    return FileResponse(path, media_type="audio/wav", filename=safe_name)


@app.get("/alerts/{filename}")
async def get_alert_audio(filename: str):
    safe_name = os.path.basename(filename)
    path = os.path.join(ALERTS_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(path, media_type="audio/wav", filename=safe_name)


@app.post("/api/threshold")
async def set_threshold(body: ThresholdBody):
    global ALERT_THRESHOLD
    ALERT_THRESHOLD = max(0.10, min(0.95, float(body.threshold)))
    return {"threshold": round(ALERT_THRESHOLD * 100, 1)}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        clients.discard(ws)


if __name__ == "__main__":
    print(f"[WEB] Dashboard available at http://localhost:8000 (PC LAN IP: {get_local_ip()})")
    uvicorn.run(app, host="0.0.0.0", port=8000)