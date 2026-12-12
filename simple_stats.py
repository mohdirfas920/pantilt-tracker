"""Summarise logs written by simple_tracker.py for the README.

    python simple_stats.py                  # newest log in logs/
    python simple_stats.py logs/run_*.csv   # several runs in one table

For each run (and each object / filter setting inside it) it prints a Markdown
table you can paste into the README, and saves a plot of the centring error
and commands next to the log file.

Definitions:
  detection %   frames with the ball detected / all frames
  error (px)    distance from the detected ball centre to the frame centre
  within 10 %   detected frames where sqrt(err_x^2 + err_y^2) < 0.10
                (err_x, err_y are relative to half the frame width / height)
  FPS           frames processed per second (camera + YOLO + control + drawing)
  cmd/s         serial commands actually sent per second
"""

import csv
import glob
import math
import os
import statistics as st
import sys

SKIP_S = 1.0  # ignore the first second (camera and rig settling)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def summarise(rows):
    n = len(rows)
    det = [r for r in rows if r["detected"] == "1"]
    err_px = [num(r["err_px"]) for r in det]
    err_n = [math.hypot(num(r["err_x"]), num(r["err_y"])) for r in det]
    fps = [num(r["fps"]) for r in rows if num(r["fps"])]
    yolo = [num(r["yolo_ms"]) for r in rows]
    dur = num(rows[-1]["t"]) - num(rows[0]["t"]) if n > 1 else 0
    sent = sum(r["sent"] == "1" for r in rows)
    pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(len(xs) * p))] if xs else float("nan")
    return {
        "frames": n,
        "time (s)": dur,
        "detection %": 100 * len(det) / n if n else float("nan"),
        "mean err (px)": st.mean(err_px) if err_px else float("nan"),
        "median err (px)": st.median(err_px) if err_px else float("nan"),
        "RMS err (px)": math.sqrt(st.mean([e * e for e in err_px])) if err_px else float("nan"),
        "95% err (px)": pct(err_px, 0.95),
        "within 10 %": 100 * sum(e < 0.10 for e in err_n) / len(err_n) if err_n else float("nan"),
        "mean FPS": st.mean(fps) if fps else float("nan"),
        "min FPS": min(fps) if fps else float("nan"),
        "YOLO ms": st.mean(yolo) if yolo else float("nan"),
        "cmd/s": sent / dur if dur > 0 else float("nan"),
    }


def plot(path, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    t = [num(r["t"]) for r in rows]
    ex = [num(r["err_x"]) if r["detected"] == "1" else float("nan") for r in rows]
    ey = [num(r["err_y"]) if r["detected"] == "1" else float("nan") for r in rows]
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(t, ex, label="error x", lw=1)
    ax[0].plot(t, ey, label="error y", lw=1)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylim(-1, 1)
    ax[0].set_ylabel("centring error (-1..1)")
    ax[0].legend(loc="upper right")
    ax[0].set_title(os.path.basename(path))
    ax[1].plot(t, [num(r["pan"]) for r in rows], label="pan command", lw=1)
    ax[1].plot(t, [num(r["tilt"]) for r in rows], label="tilt command", lw=1)
    ax[1].set_ylabel("command")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(loc="upper right")
    fig.tight_layout()
    out = path.replace(".csv", ".png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main():
    paths = sorted(f for a in sys.argv[1:] for f in (glob.glob(a) or [a])) or sorted(glob.glob("logs/run_*.csv"))[-1:]
    if not paths:
        sys.exit("No logs found in logs/ - run simple_tracker.py first")
    table = []
    for p in paths:
        with open(p, newline="") as f:
            rows = [r for r in csv.DictReader(f) if num(r["t"]) is not None and num(r["t"]) >= SKIP_S]
        if not rows:
            continue
        print(f"plot: {plot(p, rows)}")
        groups = {}
        for r in rows:
            groups.setdefault((r["object"], "on" if r["filter_on"] == "1" else "off"), []).append(r)
        for (obj, filt), g in groups.items():
            table.append({"run": os.path.basename(p)[4:19], "object": obj, "filter": filt, **summarise(g)})
    keys = list(table[0].keys())
    print("\n| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for s in table:
        print("| " + " | ".join(f"{s[k]:.1f}" if isinstance(s[k], float) else str(s[k]) for k in keys) + " |")


if __name__ == "__main__":
    main()
