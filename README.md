# Pan-Tilt Ball Tracker — PDE4446 Sensing and Control

**Student:** Mohammed Irfas M (M01143570) · Middlesex University Dubai

A Python program that detects an object in a USB camera feed and drives a pan-tilt
servo rig (Arduino running the **PanTiltSerial** firmware) to keep the object centred
in the frame.

| Key | Object | How it is detected |
|---|---|---|
| `1` | **Object A**: tennis ball (orange) | YOLO, with an HSV colour mask to bridge missed frames |
| `2` | **Object B**: black-and-white stress-ball football | YOLO, with an HSV mask (white ball with black patches) to bridge missed frames |
| `3` | **Object C**: mint-green webcam box (non-spherical) | HSV colour mask with a rotation-independent rectangle check |

> Demo video: https://youtu.be/EgOCgrLQ_-c

---

## 1. How to run

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python simple_tracker.py
```

The program finds the camera and the Arduino by itself:
* **Camera**: tries USB cameras 1, 2 and 3 first, then the built-in camera 0.
* **Arduino**: finds the board by its USB ID and ignores Bluetooth COM ports.
* **No rig connected**: it runs camera-only.
* **YOLO model**: `yolo11n.pt` downloads automatically the first time it is needed.

Optional arguments: `--camera 1`, `--port COM11`, `--port none`, `--video clip.mp4`
(replay a recording), `--lead-ms 80`, `--no-log`.

### Keys (click the *Ball tracker* window first)

| Key | Action |
|---|---|
| `1` / `2` / `3` | Track the tennis ball / the football / the green box |
| **mouse click** | Click the object to set its mask automatically (football: click a white panel) |
| `m` | Detection mode: auto → YOLO only → mask only |
| `s` | Save masks, exposure, gain and Kalman lead time to `mask_settings.json` |
| `SPACE` | Pause / resume the rig |
| `c` | Re-centre the rig |
| `f` | Kalman filter on / off (to demonstrate its effect) |
| `x` / `y` | Reverse pan / tilt direction for this run |
| `+` / `-` | Controller gain up / down |
| `[` / `]` | Kalman lead time −20 / +20 ms |
| `,` / `.` | YOLO confidence threshold down / up |
| `a` | Show every object YOLO sees (debugging) |
| `q` | Quit and print the performance summary |

### Windows

* **Ball tracker**: the camera view. It shows:
  * the detection box and the object centre (red dot)
  * the Kalman aim point (blue circle) and a line to the frame centre
  * the state: **TRACK** (detected), **PREDICT** (Kalman bridging a missed frame) or **LOST**
  * the deadband box
  * the pan/tilt commands, filter status and FPS
  * the serial status: commands sent, `OK`s received, timeouts and acknowledgement time.
* **Mask**: the black-and-white HSV mask with sliders for H, S, V, minimum area,
  black level and camera exposure, so the detection can be adjusted to the lighting.

---

## 2. Design

### 2.1 Data flow

```mermaid
flowchart LR
    CAM[USB camera] --> DET{Detection}
    DET -->|first| YOLO[YOLO11n]
    DET -->|only near last position| MASK[HSV mask + shape checks]
    MASK --> CEN[Ball centre]
    YOLO --> CEN
    CEN --> FIL[Kalman filter: smooth, predict, lead]
    FIL --> ERR[Error from frame centre, -1..1]
    ERR --> CTRL[P controller + deadband]
    CTRL --> SER[Serial: clamp, rate limit, wait for OK, keepalive]
    SER -->|"pan tilt\n"| ARD[Arduino PanTiltSerial]
    ARD -->|OK| SER
    CEN --> UI[Overlay + CSV log]
```

### 2.2 Detection

**YOLO.** A pre-trained YOLO11n model looks for the COCO class *sports ball*
(and *orange* for the orange tennis ball) at 512 px input. It needs no colour tuning,
ignores hands and clothes, and runs in real time on a laptop CPU.

**HSV colour mask.** Added because the football's black-and-white pattern is
harder for YOLO and the lab lighting changes. The steps are:
1. **Threshold:** keep pixels inside the H, S and V ranges set by the sliders.
   For the football this is low saturation and high brightness, i.e. white.
2. **Clean up:** remove noise and fill the gaps left by the black patches.
3. **Shape checks:** keep only round blobs (circularity ≥ 0.7, filling at least
   45 % of their enclosing circle, a roughly square bounding box with width/height
   between 0.7 and 1.4, smaller than 30 % of the frame). The square-box test rejects
   tall or wide black-and-white patterns such as posters and patterned clothing.
4. **Black-patch check (football only):** 4–50 % of the pixels inside the blob
   must be dark. This separates the football from white walls, paper and the floor.
5. **Lighting retry:** if nothing is found, the mask is tried again with two
   dimmer thresholds, so a slightly darker scene still works.
6. **Click to calibrate:** clicking the ball sets the thresholds from the
   clicked pixels. The exposure slider reduces wash-out under bright lights.

**Combining the two (auto mode).** Early tests showed that the mask on its own
sometimes locked onto background objects with the same colours, such as a
black-and-white poster or a patterned shirt. Auto mode therefore works like this:
1. **YOLO first.** If YOLO finds the object, that detection is used. While an object
   is being tracked, YOLO detections more than 30 % of the frame width away from its
   last position are ignored, so a ball-like object in the background cannot steal
   the track.
2. **Mask continues a track.** If YOLO misses a frame, a mask detection is accepted
   only if it lies within 15 % of the frame width of the last known position.
   The mask can continue a track but never start one in the background.
3. **Short memory.** The last position is remembered for 15 frames (about 0.5 s),
   so a brief miss does not end the track.
4. **Click to start.** Clicking the object calibrates the mask from its colour and
   sets the starting position, so the mask can take over even when YOLO is unsure.

When several candidates appear, the one nearest the previous position is chosen.

### 2.3 Object C: the green box

**Why this object.** Object C is the mint-green cardboard box of the Logitech C270
webcam. It is not spherical, so its image changes as it is turned:
* face-on it is a rectangle; rotated in the image plane the rectangle tilts;
* turned in depth, two faces are visible at once, with different brightness;
* edge-on it becomes a thin strip and the visible area drops sharply;
* the printed picture and text leave dark holes inside its outline.

**Why a colour mask.** COCO has no class for a box, and the mint green is rare in the
lab. Measured in HSV, the box is hue ≈ 88–92 with saturation ≈ 90–150, well separated
from skin (hue ≈ 8), beige clothing (hue ≈ 30, saturation ≈ 18) and the grey floor
(saturation ≈ 36). The mask runs in a few milliseconds.

**Handling the changing shape.** The round-ball checks are replaced by
rotation-independent rectangle checks:
* **Fill:** the blob must fill at least 70 % of its minimum-area *rotated* rectangle;
* **Proportions:** its long side must be at most 2.5 × its short side.

Because the rotated rectangle turns with the box, both tests hold at any in-plane
angle. The mask is closed (holes filled), so the printed picture and the darker shaded
side do not split the box into pieces. The tracked point is the blob centre.

**Earlier attempts.** A leather wallet and a computer mouse were tried first. The
wallet's dark blue-grey matched shadows and clothing, and the mouse's grey-pink top
matched walls and desks, so both gave unreliable masks. The green box gave a clean,
single blob.

**Test.** In a photo of the box rotated by 0°, 30°, 60°, 90° and 135°, each at
normal, 35 % brighter and 40 % darker lighting, it was detected in all 15 cases.

**Limits.** Edge-on, the box can fall below the minimum area or fail the proportions
check and is briefly lost; the camera then holds still until it turns back.
Other mint or teal objects in view would also be picked up.

### 2.4 Kalman filter

The detected centre is passed through a constant-velocity Kalman filter before it
reaches the controller.

* **State** `[x, y, vx, vy]` (pixels and pixels per second); **measurement** `[x, y]`.
* **Prediction** uses the real time between frames (`dt`), so it stays correct when
  the frame rate changes. Process noise follows the white-noise-acceleration model
  (`q = 2000`); measurement noise is `r = 16 px²` (about 4 px standard deviation).

It does three jobs:
1. **Smoothing.** It removes frame-to-frame jitter of the box centre, so the servos
   do not shake.
2. **Bridging missed frames.** If detection fails, the filter keeps predicting for up
   to 8 frames (state **PREDICT**), so the camera keeps moving smoothly instead of
   stopping. After that the track is dropped (**LOST**) and the camera holds still.
3. **Latency compensation.** Camera exposure, detection, serial transfer and servo
   movement add a delay. The controller therefore aims at the position predicted
   80 ms ahead (`x + vx·t`), adjustable live with `[` and `]`.

**Test** (simulated moving target with 4 px detection noise at 20 FPS, and a
5-frame dropout every 50 frames):

| Measure | Raw detection | Kalman |
|---|---|---|
| Jitter (RMS 2nd difference) | 14.4 px | 5.9 px |
| Error vs. position 80 ms later | 12.8 px | 6.9 px |
| Error during dropouts | no position | 13.7 px |

Press `f` to compare tracking with and without the filter on the real rig.

### 2.5 Control

The firmware takes **absolute positions** in −1…+1, so the controller adds a small
step towards the ball every frame (proportional control):

```
ex, ey = (ball − frame centre) / (half frame size)        # −1 … +1
pan  += PAN_SIGN  · gain · ex      (only if |ex| > deadband)
tilt += TILT_SIGN · gain · ey      (only if |ey| > deadband)
```

* **Gain:** 0.04 per frame by default.
* **Deadband:** 6 % of the half-frame, so the camera stops hunting around the centre.
* **Limits:** both commands are clamped to ±1.
* **Ball lost:** the command is held, so the camera stays still.
* **Direction:** `PAN_SIGN` and `TILT_SIGN` at the top of the file are set for this
  rig, where both servos are mounted reversed (−1).

### 2.6 Serial communication

* **Protocol:** 115200 baud. Each command is a line `"<pan> <tilt>\n"` with 3 decimals.
* **Range:** values are clamped to [−1, 1] before sending.
* **Flow control:** a new command is sent only after the board's `OK`, with a
  250 ms timeout so a lost `OK` cannot block the program. Timeouts are counted.
* **Rate limit:** at most 30 commands per second, and changes smaller than 0.003
  are not sent.
* **Keepalive:** the current position is re-sent every 0.5 s. The firmware detaches
  the servos after about 1 s without a move, and without this the camera tilted
  down under its own weight.
* **Start-up and exit:** the code waits 2 s after opening the port, because the
  Arduino resets, and clears the start-up message. The rig is centred on exit.

---

## 3. Performance

Every run is logged to `logs/run_<time>.csv`. Each row holds:
* time and object
* whether the ball was detected
* raw and filtered position, centring error
* the commands, and whether one was sent
* FPS, detection time and `OK` time.

A summary is printed when the program quits. For a results table and plots:

```bash
python simple_stats.py logs/run_*.csv
```

**Definitions**
* **Centring error:** pixel distance from the detected ball centre to the frame
  centre (640 × 480 frame).
* **Within 10 %:** share of detected frames where √(ex² + ey²) < 0.10.
* **FPS:** frames processed per second.

### Results

Run `logs/run_20261210_171844.csv`: final code, each object moved slowly by hand in
front of the rig, with the Kalman filter on and then off (`f`). Controller gain 0.016,
Kalman lead 80 ms, 640 × 480 frames.

| Object | Kalman | Frames | Detection % | Mean err (px) | Median err (px) | RMS err (px) | Within 10 % | Mean FPS | Detect ms |
|---|---|---|---|---|---|---|---|---|---|
| Tennis ball | on | 707 | 30.1 | 102.6 | 105.2 | 115.6 | 9.4 | 17.6 | 58.0 |
| Tennis ball | off | 698 | 52.7 | 158.6 | 155.2 | 174.6 | 4.1 | 20.7 | 37.9 |
| Football | on | 1001 | 45.0 | 127.5 | 119.2 | 141.7 | 2.9 | 19.2 | 42.4 |
| Football | off | 447 | 49.7 | 131.8 | 144.2 | 141.5 | 0.9 | 20.5 | 43.6 |
| Green box | on | 578 | 67.1 | 125.4 | 127.2 | 135.1 | 3.4 | 25.6 | 3.9 |
| Green box | off | 1124 | 43.7 | 121.8 | 127.8 | 132.9 | 2.2 | 25.2 | 6.5 |

**What the numbers show**

* **Effect of the Kalman filter.** It helped most on the tennis ball: mean centring
  error fell from 158.6 px to 102.6 px (−35 %), and the share of frames within 10 %
  of the centre more than doubled (4.1 % → 9.4 %). For the football and the green box
  the errors were similar with and without it, but the within-10 % share was still
  higher with the filter on (0.9 → 2.9 % and 2.2 → 3.4 %).
* **Frame rate.** The balls run at about 18–21 FPS because YOLO takes about 40–60 ms
  per frame on the laptop CPU. The green box uses only the colour mask (about 4–7 ms)
  and runs at about 25 FPS.
* **Detection rate.** The green box was found most reliably (up to 67 %) because its
  mint colour stands out in the lab. The football was hardest: its white panels blend
  with the white cabinets and walls, and it is small in the image.
* **Why the centring error is still large (≈ 100–160 px).** The controller gain was
  lowered to 0.016 to stop the camera overshooting and shaking when tracking the large
  green box. A lower gain gives smoother motion, but the camera follows more slowly
  and lags behind a moving object, so the object is rarely exactly in the centre.
  Raising the gain to about 0.03 makes tracking faster but brings back some overshoot.
  A separate gain for each object would let each one use its best value.

---

## 4. Files

| File | Purpose |
|---|---|
| `simple_tracker.py` | The tracker program |
| `simple_stats.py` | Turns log files into a results table and plots |
| `mask_settings.json` | Saved masks for all three objects, exposure, gain and Kalman lead time (created with `s`) |
| `requirements.txt` | Python packages |
| `yolo11n.pt` | YOLO model weights (downloaded automatically if missing) |
| `logs/` | Run logs used in the results above |

## 5. Libraries

| Library | Used for |
|---|---|
| OpenCV | Camera capture, HSV mask, contours, windows and sliders |
| Ultralytics (YOLO11n) | Pre-trained ball detection |
| NumPy | Mask and image arrays |
| pySerial | Serial link to the Arduino |
| Matplotlib | Plots in `simple_stats.py` (offline only) |

## 6. Known limitations

* **Green box:** other teal or mint objects in view would join its mask. Hold it
  by the edges so the hand does not split its outline.
* **White backgrounds:** a white wall or a washed-out image makes the football hard
  to separate. Lower the exposure, click the ball again and use a darker background.
* **Fast movement:** the camera lags the ball, because of motion blur and the
  ~20 ms YOLO time per frame.
* **Servo detach:** the firmware detaches the servos after 1 s idle; the keepalive
  re-sends the position, which can cause a small twitch.

## 7. AI use declaration

I used Claude, an AI assistant, during this project:

- **Code:** helped write and debug parts of the Python code, fix errors (missing modules, the wrong camera opening, servos moving in the wrong direction) and improve detection of the football and the green box.
- **README:** helped structure this README and format the measured results from my log files into tables.
- **GitHub:** helped set up the repository and commits.

My own work: I built and tested the pan-tilt rig, tuned the HSV mask values for each object, ran the tests and recorded the measurements, and recorded and edited the demo video.
