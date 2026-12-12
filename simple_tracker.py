import argparse
import csv
import json
import math
import os
import platform
import statistics
import time

import cv2
import numpy as np

try:
    import serial
except ImportError:
    serial = None
from ultralytics import YOLO

OBJECTS = {
    ord("1"): ("Tennis ball", [32, 49], 0.12),
    ord("2"): ("Football", [32], 0.15),
    ord("3"): ("Green box", [], 0.15),
}

DEFAULT_MASKS = {
    "Tennis ball": dict(mode="auto", h_lo=5, h_hi=35, s_lo=60, s_hi=255, v_lo=100, v_hi=255,
                        min_area=300, min_circ=60, black_v=80, need_black=0, shape="round"),
    "Football": dict(mode="auto", h_lo=0, h_hi=179, s_lo=0, s_hi=30, v_lo=225, v_hi=255,
                     min_area=500, min_circ=70, black_v=80, need_black=1, shape="round"),
    "Green box": dict(mode="mask", h_lo=78, h_hi=100, s_lo=60, s_hi=255, v_lo=70, v_hi=255,
                      min_area=1500, min_circ=0, black_v=80, need_black=0, shape="rect"),
}

SLIDERS = [("H low", "h_lo", 179), ("H high", "h_hi", 179), ("S low", "s_lo", 255), ("S high", "s_hi", 255),
           ("V low", "v_lo", 255), ("V high", "v_hi", 255), ("Min area", "min_area", 5000),
           ("Black V max", "black_v", 255)]
EXPOSURE_SLIDER = "Exposure 0=auto"

PAN_SIGN = -1
TILT_SIGN = -1

SETTINGS_FILE = "mask_settings.json"
PANEL = "Mask"

TRACK_RADIUS = 0.15
TRACK_MEMORY = 15
YOLO_GATE = 0.3

LOG_FIELDS = ["t", "object", "detector", "detected", "raw_x", "raw_y", "filt_x", "filt_y", "err_x", "err_y",
              "err_px", "pan", "tilt", "sent", "fps", "yolo_ms", "ack_ms", "filter_on"]


class Rig:
    def __init__(self, port, baud=115200, max_rate_hz=30, ack_timeout=0.25, keepalive_s=0.5):
        self.ser = serial.Serial(port, baud, timeout=0, write_timeout=0.1)
        time.sleep(2.0)
        self.ser.reset_input_buffer()
        self.min_interval = 1.0 / max_rate_hz
        self.ack_timeout = ack_timeout
        self.keepalive_s = keepalive_s
        self.waiting = False
        self.sent_time = 0.0
        self.last_cmd = None
        self.rx = ""
        self.sent = 0
        self.acks = 0
        self.timeouts = 0
        self.ack_ms = 0.0
        self.error = ""

    def check_ok(self):
        try:
            n = self.ser.in_waiting
            if n:
                self.rx += self.ser.read(n).decode(errors="ignore")
        except Exception as e:
            self.error = str(e)
            return
        if self.waiting and "OK" in self.rx:
            self.rx = self.rx[self.rx.find("OK") + 2:]
            self.waiting = False
            self.acks += 1
            self.ack_ms = (time.monotonic() - self.sent_time) * 1000
        elif self.waiting and time.monotonic() - self.sent_time > self.ack_timeout:
            self.waiting = False
            self.timeouts += 1
        if len(self.rx) > 200:
            self.rx = self.rx[-10:]

    def send(self, pan, tilt, force=False):
        self.check_ok()
        now = time.monotonic()
        if not force:
            if self.waiting or now - self.sent_time < self.min_interval:
                return False
        pan = max(-1.0, min(1.0, pan))
        tilt = max(-1.0, min(1.0, tilt))
        keepalive = now - self.sent_time > self.keepalive_s
        if not force and not keepalive and self.last_cmd is not None:
            if abs(pan - self.last_cmd[0]) < 0.003 and abs(tilt - self.last_cmd[1]) < 0.003:
                return False
        try:
            self.ser.write(f"{pan:.3f} {tilt:.3f}\n".encode())
        except Exception as e:
            self.error = str(e)
            return False
        self.waiting = True
        self.sent_time = now
        self.last_cmd = (pan, tilt)
        self.sent += 1
        return True

    def close(self):
        try:
            self.ser.write(b"0.000 0.000\n")
            time.sleep(0.05)
            self.ser.close()
        except Exception:
            pass


class Kalman:
    def __init__(self, process_noise=2000.0, measurement_noise=16.0, lead_ms=80, max_missed=8):
        self.q = process_noise
        self.r = measurement_noise
        self.lead_ms = lead_ms
        self.max_missed = max_missed
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        self.R = np.eye(2) * measurement_noise
        self.reset()

    def reset(self):
        self.x = np.zeros(4)
        self.P = np.eye(4) * 1000.0
        self.ready = False
        self.missed = 0

    def predict(self, dt):
        if not self.ready:
            return
        dt = min(max(dt, 0.001), 0.2)
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        q = self.q
        Q = np.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2],
                      [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]]) * q
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, point):
        z = np.array(point, dtype=float)
        if not self.ready:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([self.r, self.r, 1e4, 1e4])
            self.ready = True
            self.missed = 0
            return
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.missed = 0

    def miss(self):
        if not self.ready:
            return False
        self.missed += 1
        if self.missed > self.max_missed:
            self.reset()
            return False
        return True

    def aim(self):
        if not self.ready:
            return None
        t = self.lead_ms / 1000.0
        return (self.x[0] + self.x[2] * t, self.x[1] + self.x[3] * t)


class Controller:
    def __init__(self, gain=0.04, deadband=0.06, pan_sign=PAN_SIGN, tilt_sign=TILT_SIGN):
        self.gain = gain
        self.deadband = deadband
        self.pan_sign = pan_sign
        self.tilt_sign = tilt_sign
        self.pan = 0.0
        self.tilt = 0.0

    def update(self, ex, ey):
        step_x = self.pan_sign * self.gain * ex if abs(ex) > self.deadband else 0.0
        step_y = self.tilt_sign * self.gain * ey if abs(ey) > self.deadband else 0.0
        self.pan = max(-1.0, min(1.0, self.pan + step_x))
        self.tilt = max(-1.0, min(1.0, self.tilt + step_y))
        return self.pan, self.tilt

    def centre(self):
        self.pan = 0.0
        self.tilt = 0.0


class Logger:
    def __init__(self, folder="logs"):
        os.makedirs(folder, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(folder, f"run_{stamp}.csv")
        self.summary_path = os.path.join(folder, f"run_{stamp}_summary.txt")
        self.file = open(self.path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=LOG_FIELDS)
        self.writer.writeheader()
        self.t0 = time.monotonic()
        self.rows = []

    def log(self, row):
        row["t"] = round(time.monotonic() - self.t0, 3)
        self.writer.writerow(row)
        self.rows.append(row)

    def summary(self):
        rows = [r for r in self.rows if r["t"] > 1.0]
        if not rows:
            return "No data"
        lines = []
        groups = {}
        for r in rows:
            groups.setdefault((r["object"], "ON" if r["filter_on"] else "OFF"), []).append(r)
        for (name, flt), obj in sorted(groups.items()):
            det = [r for r in obj if r["detected"]]
            fps = [r["fps"] for r in obj if r["fps"] > 0]
            lines.append(f"{name}  (filter {flt})")
            lines.append(f"  frames {len(obj)}   detected {100 * len(det) / len(obj):.1f} %")
            if det:
                errs = [r["err_px"] for r in det]
                norm = [math.hypot(r["err_x"], r["err_y"]) for r in det]
                lines.append(f"  centring error  mean {statistics.mean(errs):.1f} px   "
                             f"median {statistics.median(errs):.1f} px   "
                             f"RMS {math.sqrt(statistics.mean([e * e for e in errs])):.1f} px")
                lines.append(f"  within 10% {100 * sum(n < 0.10 for n in norm) / len(norm):.1f} %   "
                             f"within 20% {100 * sum(n < 0.20 for n in norm) / len(norm):.1f} %")
            if fps:
                lines.append(f"  FPS mean {statistics.mean(fps):.1f}   min {min(fps):.1f}   "
                             f"YOLO mean {statistics.mean(r['yolo_ms'] for r in obj):.1f} ms")
        return "\n".join(lines)

    def close(self):
        self.file.close()
        text = self.summary()
        with open(self.summary_path, "w") as f:
            f.write(text + "\n")
        return text


def find_ball(model, frame, classes, conf, imgsz, last_point):
    result = model.predict(frame, imgsz=imgsz, conf=conf, classes=classes, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    if len(boxes) == 0:
        return None
    limit = YOLO_GATE * frame.shape[1]
    best, best_score = None, -1e9
    for (x1, y1, x2, y2), c in zip(boxes, confs):
        score = float(c)
        if last_point is not None:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            dist = math.hypot(cx - last_point[0], cy - last_point[1])
            if dist > limit:
                continue
            score -= 0.002 * dist
        if score > best_score:
            best, best_score = (float(x1), float(y1), float(x2), float(y2), float(c)), score
    return best


def load_settings():
    masks = {k: dict(v) for k, v in DEFAULT_MASKS.items()}
    control = {}
    if os.path.exists(SETTINGS_FILE):
        with open(SETTINGS_FILE) as f:
            data = json.load(f)
        control = data.pop("control", {})
        if "Ping-pong ball" in data:
            data.setdefault("Tennis ball", data.pop("Ping-pong ball"))
        for name, values in data.items():
            masks.setdefault(name, {}).update(values)
    return masks, control


def save_settings(masks, ctrl, kf, exposure=0):
    data = dict(masks)
    data["control"] = dict(gain=round(ctrl.gain, 4), lead_ms=kf.lead_ms, exposure=exposure)
    with open(SETTINGS_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {SETTINGS_FILE}  (gain {ctrl.gain:.3f}, exposure {exposure})")


def make_panel(settings, exposure):
    cv2.namedWindow(PANEL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PANEL, 420, 640)
    for label, key, top in SLIDERS:
        cv2.createTrackbar(label, PANEL, int(settings[key]), top, lambda v: None)
    cv2.createTrackbar(EXPOSURE_SLIDER, PANEL, int(exposure), 10, lambda v: None)


def read_exposure():
    try:
        return cv2.getTrackbarPos(EXPOSURE_SLIDER, PANEL)
    except cv2.error:
        return 0


def set_exposure(cap, value):
    if value <= 0:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, -float(value))


def calibrate_from_click(frame, x, y, p):
    h, w = frame.shape[:2]
    patch = frame[max(0, y - 6):min(h, y + 7), max(0, x - 6):min(w, x + 7)]
    hsv = cv2.cvtColor(cv2.GaussianBlur(patch, (3, 3), 0), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    if p.get("shape") == "rect":
        p["h_lo"] = max(0, int(np.percentile(hsv[:, 0], 5)) - 10)
        p["h_hi"] = min(179, int(np.percentile(hsv[:, 0], 95)) + 10)
        p["s_lo"] = max(10, int(np.percentile(hsv[:, 1], 5)) - 25)
        p["s_hi"] = min(255, int(np.percentile(hsv[:, 1], 95)) + 60)
        p["v_lo"] = max(20, int(np.percentile(hsv[:, 2], 5)) - 40)
        p["v_hi"] = min(255, int(np.percentile(hsv[:, 2], 95)) + 70)
    elif p["need_black"]:
        p["h_lo"], p["h_hi"] = 0, 179
        white_s = int(np.median(hsv[:, 1]))
        white_v = int(np.median(hsv[:, 2]))
        p["s_lo"], p["s_hi"] = 0, min(255, white_s + 30)
        p["v_lo"], p["v_hi"] = max(0, white_v - 35), 255
        p["black_v"] = max(40, white_v - 110)
    else:
        p["h_lo"] = max(0, int(np.percentile(hsv[:, 0], 5)) - 8)
        p["h_hi"] = min(179, int(np.percentile(hsv[:, 0], 95)) + 8)
        p["s_lo"], p["s_hi"] = max(30, int(np.percentile(hsv[:, 1], 5)) - 40), 255
        p["v_lo"], p["v_hi"] = max(30, int(np.percentile(hsv[:, 2], 5)) - 50), 255
    return (f"H {p['h_lo']}-{p['h_hi']}  S {p['s_lo']}-{p['s_hi']}  V {p['v_lo']}-{p['v_hi']}  "
            f"black V {p['black_v']}")


def set_panel(settings):
    for label, key, top in SLIDERS:
        cv2.setTrackbarPos(label, PANEL, int(settings[key]))


def read_panel(settings):
    for label, key, top in SLIDERS:
        try:
            settings[key] = cv2.getTrackbarPos(label, PANEL)
        except cv2.error:
            return


def make_mask(frame, p):
    blur = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lo = (p["h_lo"], p["s_lo"], p["v_lo"])
    hi = (p["h_hi"], p["s_hi"], p["v_hi"])
    mask = cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return mask, hsv


def find_in_mask(mask, dark, p, last_point, max_area):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in contours:
        hull = cv2.convexHull(c)
        area = cv2.contourArea(hull)
        if area < max(1, p["min_area"]) or area > max_area:
            continue
        if p.get("shape") == "rect":
            (x, y), (rw, rh), angle = cv2.minAreaRect(hull)
            if rw < 1 or rh < 1:
                continue
            fill = cv2.contourArea(c) / (rw * rh)
            ratio = max(rw, rh) / min(rw, rh)
            if fill < 0.7 or ratio > 2.5:
                continue
            quality = fill
        else:
            perimeter = cv2.arcLength(hull, True)
            circ = 4 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
            if circ < p["min_circ"] / 100:
                continue
            (x, y), r = cv2.minEnclosingCircle(hull)
            fill = area / (math.pi * r * r)
            if fill < 0.45:
                continue
            bx_, by_, bw_, bh_ = cv2.boundingRect(hull)
            if not 0.7 <= bw_ / max(1, bh_) <= 1.4:
                continue
            if p["need_black"]:
                inner = np.zeros_like(dark)
                cv2.drawContours(inner, [hull], -1, 255, -1)
                inner = cv2.erode(inner, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
                n = cv2.countNonZero(inner)
                dark_ratio = cv2.countNonZero(cv2.bitwise_and(dark, inner)) / n if n else 0.0
                if dark_ratio < 0.04 or dark_ratio > 0.5:
                    continue
            quality = circ * fill
        score = area * quality
        if last_point is not None:
            score /= 1.0 + 0.05 * math.hypot(x - last_point[0], y - last_point[1])
        if score > best_score:
            bx, by, bw, bh = cv2.boundingRect(hull)
            best, best_score = (float(bx), float(by), float(bx + bw), float(by + bh), quality), score
    return best, best_score


def find_ball_mask(frame, p, last_point):
    max_area = 0.3 * frame.shape[0] * frame.shape[1]
    steps = [(0, 0), (-30, 15), (-60, 30)] if p["need_black"] else [(0, 0)]
    shown = None
    for dv, ds in steps:
        q = dict(p, v_lo=max(0, p["v_lo"] + dv), s_hi=min(255, p["s_hi"] + ds))
        mask, hsv = make_mask(frame, q)
        if shown is None:
            shown = mask
        dark = (hsv[:, :, 2] <= p["black_v"]).astype(np.uint8) * 255
        box, _ = find_in_mask(mask, dark, q, last_point, max_area)
        if box is not None:
            return box, mask
    return None, shown


def near(box, point, limit):
    if box is None or point is None:
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return math.hypot(cx - point[0], cy - point[1]) < limit


def detect(model, frame, settings, classes, conf, imgsz, last_point):
    mode = settings["mode"]
    if mode == "mask":
        box, mask = find_ball_mask(frame, settings, last_point)
        return box, mask, "mask"
    box = find_ball(model, frame, classes, conf, imgsz, last_point)
    if mode == "yolo":
        mask, _ = make_mask(frame, settings)
        return box, mask, "yolo"
    mask_box, mask = find_ball_mask(frame, settings, last_point)
    if box is not None:
        return box, mask, "yolo"
    if near(mask_box, last_point, TRACK_RADIUS * frame.shape[1]):
        return mask_box, mask, "mask"
    return None, mask, "none"


def show_all(model, frame, imgsz):
    r = model.predict(frame, imgsz=imgsz, conf=0.05, verbose=False)[0]
    for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                      r.boxes.cls.cpu().numpy()):
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 1)
        cv2.putText(frame, f"{model.names[int(k)]} {c:.2f}", (int(x1), int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)


def put(frame, text, y, colour=(0, 255, 255)):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)


def draw(frame, box, smooth, name, mode, ctrl, kf, filter_on, conf, ex, ey, fps, yolo_ms, rig_on, rig):
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(frame, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 30, 2)
    db_x, db_y = int(ctrl.deadband * w / 2), int(ctrl.deadband * h / 2)
    cv2.rectangle(frame, (cx - db_x, cy - db_y), (cx + db_x, cy + db_y), (150, 150, 150), 1)
    state = "PREDICT" if smooth is not None else "LOST"
    if box is not None:
        x1, y1, x2, y2, c = box
        bx, by = int((x1 + x2) / 2), int((y1 + y2) / 2)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.circle(frame, (bx, by), 4, (0, 0, 255), -1)
        cv2.putText(frame, f"{c:.2f}", (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        state = "TRACK"
    if smooth is not None:
        sx, sy = int(smooth[0]), int(smooth[1])
        cv2.circle(frame, (sx, sy), 8, (255, 200, 0), 2)
        cv2.line(frame, (cx, cy), (sx, sy), (255, 200, 0), 1)
    rig_text = "no port"
    if rig is not None:
        rig_text = (f"{'ON' if rig_on else 'PAUSED'}  sent {rig.sent}  ok {rig.acks}  "
                    f"timeouts {rig.timeouts}  ack {rig.ack_ms:.1f} ms")
        if rig.error:
            rig_text += "  ERROR"
    filt_text = f"Kalman ON  lead {kf.lead_ms} ms" if filter_on else "OFF (raw position)"
    colour = {"TRACK": (0, 255, 0), "PREDICT": (255, 200, 0)}.get(state, (0, 165, 255))
    put(frame, f"{name} ({mode.upper()})   state: {state}", 20, colour)
    put(frame, f"cmd pan {ctrl.pan:+.3f}  tilt {ctrl.tilt:+.3f}", 40)
    put(frame, f"filter {filt_text}", 60)
    put(frame, f"FPS {fps:.1f}  detect {yolo_ms:.1f} ms", 80)
    put(frame, f"rig: {rig_text}", 100)
    put(frame, "1 tennis 2 football 3 green box  m auto/yolo/mask  s save  SPACE pause  c centre", h - 30, (200, 255, 200))
    put(frame, "x/y flip  f Kalman  +/- gain  [/] lead  ,/. conf  a all  q quit", h - 10, (200, 255, 200))


def open_camera(index):
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    order = [index] if index is not None else [1, 2, 3, 0]
    for i in order:
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened() and cap.read()[0]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"Camera {i} opened" + ("  (built-in camera - is the USB camera plugged in?)" if i == 0 and index is None else ""))
            return cap
        cap.release()
    return None


def find_arduino_port():
    if serial is None:
        return None
    from serial.tools import list_ports
    known = {0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4}
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid in known:
            return p.device
    for p in ports:
        text = f"{p.description} {p.hwid}".lower()
        if "bluetooth" in text or "bthenum" in text:
            continue
        if "arduino" in text or "ch340" in text or "usb serial" in text or "usb" in text:
            return p.device
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--port", default="auto")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--gain", type=float, default=None)
    ap.add_argument("--deadband", type=float, default=0.06)
    ap.add_argument("--lead-ms", type=int, default=None)
    ap.add_argument("--pan-sign", type=int, default=None)
    ap.add_argument("--tilt-sign", type=int, default=None)
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.video) if args.video else open_camera(args.camera)
    if cap is None or not cap.isOpened():
        raise SystemExit("No camera found. Check the USB camera is plugged in, or use --camera 0")

    rig = None
    port = find_arduino_port() if args.port == "auto" else (None if args.port == "none" else args.port)
    if port:
        try:
            rig = Rig(port)
            print(f"Rig connected on {port}")
            rig.send(0, 0, force=True)
        except Exception as e:
            print(f"Could not open {port}: {e}  - running without the rig")
            rig = None
    elif args.port != "none":
        print("No Arduino found - running camera only")

    masks, saved = load_settings()

    def pick(value, key, default):
        return value if value is not None else saved.get(key, default)

    ctrl = Controller(pick(args.gain, "gain", 0.04), args.deadband,
                      args.pan_sign if args.pan_sign is not None else PAN_SIGN,
                      args.tilt_sign if args.tilt_sign is not None else TILT_SIGN)
    exposure = int(saved.get("exposure", 0))
    if not args.video:
        set_exposure(cap, exposure)
    kf = Kalman(lead_ms=int(pick(args.lead_ms, "lead_ms", 80)))
    print(f"Directions: PAN_SIGN {ctrl.pan_sign}  TILT_SIGN {ctrl.tilt_sign}  gain {ctrl.gain:.3f}")
    filter_on = True
    logger = None if args.no_log else Logger()
    if logger:
        print(f"Logging to {logger.path}")
    name, classes, conf = OBJECTS[ord("1")]
    make_panel(masks[name], exposure)
    rig_on = rig is not None
    debug_all = False
    last_point = None
    lost_frames = 0
    fps = 0.0
    t_prev = time.monotonic()
    t_frame = time.monotonic()

    clicks = []
    cv2.namedWindow("Ball tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Ball tracker", 800, 600)
    cv2.moveWindow("Ball tracker", 0, 0)
    cv2.moveWindow(PANEL, 810, 0)
    cv2.setMouseCallback("Ball tracker", lambda ev, x, y, fl, _: clicks.append((x, y))
                         if ev == cv2.EVENT_LBUTTONDOWN else None)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            now_frame = time.monotonic()
            dt = now_frame - t_frame
            t_frame = now_frame

            settings = masks[name]
            if clicks:
                cx_, cy_ = clicks.pop()
                clicks.clear()
                print(f"{name} mask set from click: {calibrate_from_click(frame, int(cx_), int(cy_), settings)}"
                      f"  - press s to save")
                set_panel(settings)
                last_point = (float(cx_), float(cy_))
                lost_frames = 0
                kf.reset()
            read_panel(settings)
            new_exposure = read_exposure()
            if new_exposure != exposure and not args.video:
                exposure = new_exposure
                set_exposure(cap, exposure)
            t0 = time.perf_counter()
            box, mask, used = detect(model, frame, settings, classes, conf, args.imgsz, last_point)
            mode = f"{settings['mode']}:{used}" if box is not None else settings["mode"]
            yolo_ms = (time.perf_counter() - t0) * 1000

            ex = ey = 0.0
            smooth = None
            if box is not None:
                bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                last_point = (bx, by)
                lost_frames = 0
            else:
                lost_frames += 1
                if lost_frames > TRACK_MEMORY:
                    last_point = None
            if filter_on:
                kf.predict(dt)
                if box is not None:
                    kf.update((bx, by))
                elif kf.miss() and last_point is not None:
                    last_point = (float(kf.x[0]), float(kf.x[1]))
                smooth = kf.aim()
            elif box is not None:
                smooth = (bx, by)
            if smooth is not None:
                smooth = (min(max(smooth[0], 0), w - 1), min(max(smooth[1], 0), h - 1))
                ex = (smooth[0] - w / 2) / (w / 2)
                ey = (smooth[1] - h / 2) / (h / 2)
                ctrl.update(ex, ey)

            sent = False
            if rig is not None:
                if rig_on:
                    sent = rig.send(ctrl.pan, ctrl.tilt)
                else:
                    rig.check_ok()

            now = time.monotonic()
            inst = 1.0 / max(1e-6, now - t_prev)
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
            t_prev = now

            if logger is not None:
                row = dict(object=name, detector=mode, detected=int(box is not None), pan=round(ctrl.pan, 3),
                           tilt=round(ctrl.tilt, 3), sent=int(sent), fps=round(fps, 1),
                           yolo_ms=round(yolo_ms, 1), ack_ms=round(rig.ack_ms, 1) if rig else 0.0,
                           filter_on=int(filter_on), raw_x="", raw_y="", filt_x="", filt_y="",
                           err_x="", err_y="", err_px="")
                if smooth is not None:
                    row.update(filt_x=round(smooth[0], 1), filt_y=round(smooth[1], 1))
                if box is not None:
                    row.update(raw_x=round(bx, 1), raw_y=round(by, 1),
                               err_x=round((bx - w / 2) / (w / 2), 4),
                               err_y=round((by - h / 2) / (h / 2), 4),
                               err_px=round(math.hypot(bx - w / 2, by - h / 2), 1))
                logger.log(row)

            if debug_all:
                show_all(model, frame, args.imgsz)
            draw(frame, box, smooth, name, mode, ctrl, kf, filter_on, conf, ex, ey, fps, yolo_ms, rig_on, rig)
            mask_view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            if box is not None:
                cv2.rectangle(mask_view, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 3)
            scale = 400 / mask_view.shape[1]
            mask_view = cv2.resize(mask_view, (400, int(mask_view.shape[0] * scale)))
            put(mask_view, f"{name}: click it in camera window", 20, (0, 255, 0))
            put(mask_view, "s = save settings", 40, (0, 255, 0))
            cv2.imshow("Ball tracker", frame)
            cv2.imshow(PANEL, mask_view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in OBJECTS:
                name, classes, conf = OBJECTS[key]
                set_panel(masks[name])
                last_point = None
                kf.reset()
            elif key == ord("m") and classes:
                order = ["auto", "yolo", "mask"]
                masks[name]["mode"] = order[(order.index(masks[name]["mode"]) + 1) % 3]
                print(f"{name}: detection {masks[name]['mode']}")
                last_point = None
                kf.reset()
            elif key == ord("s"):
                save_settings(masks, ctrl, kf, exposure)
            elif key == ord(" "):
                rig_on = not rig_on
            elif key == ord("c"):
                ctrl.centre()
                if rig is not None:
                    rig.send(0, 0, force=True)
            elif key == ord("f"):
                filter_on = not filter_on
                kf.reset()
            elif key == ord("x"):
                ctrl.pan_sign = -ctrl.pan_sign
                print(f"Pan reversed for this run. If it now follows the ball, set PAN_SIGN = {ctrl.pan_sign} "
                      f"at the top of simple_tracker.py")
            elif key == ord("y"):
                ctrl.tilt_sign = -ctrl.tilt_sign
                print(f"Tilt reversed for this run. If it now follows the ball, set TILT_SIGN = {ctrl.tilt_sign} "
                      f"at the top of simple_tracker.py")
            elif key in (ord("+"), ord("=")):
                ctrl.gain = min(0.2, ctrl.gain * 1.25)
            elif key == ord("-"):
                ctrl.gain = max(0.005, ctrl.gain / 1.25)
            elif key == ord("["):
                kf.lead_ms = max(0, kf.lead_ms - 20)
            elif key == ord("]"):
                kf.lead_ms = min(300, kf.lead_ms + 20)
            elif key == ord(","):
                conf = max(0.03, conf - 0.02)
            elif key == ord("."):
                conf = min(0.9, conf + 0.02)
            elif key == ord("a"):
                debug_all = not debug_all
    finally:
        cap.release()
        if rig is not None:
            rig.close()
        cv2.destroyAllWindows()
        print(f"Settings: gain {ctrl.gain:.3f}  lead {kf.lead_ms} ms  "
              f"PAN_SIGN {ctrl.pan_sign}  TILT_SIGN {ctrl.tilt_sign}")
        if rig is not None:
            print(f"Serial: sent {rig.sent}  ok {rig.acks}  timeouts {rig.timeouts}")
        if logger is not None:
            print(logger.close())
            print(f"Log: {logger.path}\nSummary: {logger.summary_path}")


if __name__ == "__main__":
    main()
