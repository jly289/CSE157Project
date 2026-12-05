#!/usr/bin/env python3
"""
capture_analyze.py - PROGRAM 1: record two ankle boards, filter, graph, compare two walks.

  python capture_analyze.py record  --left COM5 --right COM6 --name normal --bpm 100
  python capture_analyze.py record  --left COM5 --right COM6 --name limp   --bpm 100
  python capture_analyze.py analyze normal limp --bpm 100                 (reads data/normal_L.csv ...)
  python capture_analyze.py analyze normal limp --bpm 100 --data demo     (synthetic rehearsal data)

Filters (all zero-phase, so they do not shift the heel strikes in time):
  1. Butterworth high-pass 0.25 Hz  (order 2, run forwards+backwards = 4)  removes gravity / drift
  2. Butterworth low-pass  20 Hz    (order 4, forwards+backwards = 8)      removes vibration / noise
  3. Moving average, 5 samples (~48 ms)                                    smooths the last spikes
Then: heel strikes -> step times -> cadence, variability, left/right difference, on-the-beat share.

Output in results/: 4 figures, <name>.json per run (used by showcase.py), summary.csv.
"""
import argparse
import csv
import json
import os
import sys
import threading
import time

import numpy as np
from scipy import signal

# ---- settings you may change ------------------------------------------------------------
HP_HZ, HP_ORDER = 0.25, 2
LP_HZ, LP_ORDER = 20.0, 4
MA_S = 0.05                  # moving-average length in seconds
MIN_STRIDE_S = 0.6           # one heel strike per leg per stride, so >= 0.6 s apart
MIN_PROM_G = 0.10            # smallest bump counted as a heel strike
BEAT_TOL = 0.15              # a step is "on the beat" if its length is within 15 % of the beat period
LIMITS = dict(cadence_err_pct=5, on_beat_pct=80, step_cv_pct=5, lr_diff_pct=10, impact_diff_pct=25, min_steps=10)
# (placeholders - tune them on your own recordings; this is a student prototype, not a medical device)
# -------------------------------------------------------------------------------------------

BLUE, ORANGE, VIOLET, GRAY = "#257de0", "#f47230", "#6a4ce2", "#555555"


# ============================== 1. capture ==================================================
def record_one(port, path, countdown, go, on_start, baud=115200):
    import serial
    ser = serial.Serial(port, baud, timeout=2)
    try:
        time.sleep(2)
        ser.reset_input_buffer()
        for k in range(countdown, 0, -1):
            print(f"Starting in {k} ...", end="\r", flush=True)
            time.sleep(1)
        go.wait(timeout=60)                    # both boards get 'r' at the same moment
        ser.write(b"r")
        rows, meta, rec, t_end = [], {}, False, time.time() + 120
        while time.time() < t_end:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line == "START":
                on_start()
            elif line == "BEGIN":
                rec = True
            elif line == "END":
                break
            elif rec and line.startswith("#") and "=" in line:
                k, v = line[1:].split("=", 1)
                meta[k.strip()] = v.strip()
            elif rec and (line.startswith("sample,") or line[:1].isdigit()):
                rows.append(line)
        else:
            raise TimeoutError("no data received - check the port and the firmware")
    finally:
        ser.close()
    with open(path, "w") as f:
        for k, v in meta.items():
            f.write(f"# {k}={v}\n")
        f.write("\n".join(rows) + "\n")


def cmd_record(a):
    os.makedirs(a.data, exist_ok=True)
    paths = {s: os.path.join(a.data, f"{a.name}_{s}.csv") for s in "LR"}
    go, errs, started, stop = threading.Barrier(2), [], [], threading.Event()

    def metronome():                                  # one terminal bell per step
        t0, k = time.time(), 0
        while not stop.is_set() and k * 60 / a.bpm < 22:
            print("\a beat", k + 1, end="\r", flush=True)
            k += 1
            stop.wait(max(0.0, t0 + k * 60 / a.bpm - time.time()))

    def on_start():
        started.append(1)
        if len(started) == 2:
            print("\nRECORDING: stomp both feet together on beat 2, stand still to beat 4, then walk on the beat.")
            threading.Thread(target=metronome, daemon=True).start()

    def work(i, side, port):
        try:
            record_one(port, paths[side], a.countdown if i == 0 else 0, go, on_start)
        except Exception as e:                        # noqa: BLE001
            errs.append(e)
            go.abort()

    th = [threading.Thread(target=work, args=(i, s, p)) for i, (s, p) in enumerate((("L", a.left), ("R", a.right)))]
    [t.start() for t in th]
    [t.join() for t in th]
    stop.set()
    real = [e for e in errs if not isinstance(e, threading.BrokenBarrierError)]
    if errs:
        sys.exit(f"recording failed: {(real or errs)[0]}")
    print("\nSaved", paths["L"], "and", paths["R"])


# ============================== 2. signal processing =========================================
def load(path):
    meta, synthetic, rows = {}, False, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                synthetic |= "SYNTHETIC" in line
                if "=" in line:
                    k, v = line[1:].split("=", 1)
                    meta[k.strip()] = v.strip()
            elif line[:1].isdigit():                  # data rows: sample,t_us,ax,ay,az
                rows.append([float(v) for v in line.split(",")[:5]])
    d = np.array(rows)
    acc = d[:, 2:5]
    fs = float(meta.get("sample_rate_hz", 104))
    fs = 1e6 / np.median(np.diff(d[:, 1]))            # measured rate beats the nominal one
    return acc, fs, float(meta.get("accel_range_g", 0)), synthetic


def filter_stages(x, fs):
    """x = acceleration magnitude minus its median. Returns the signal after each filter stage."""
    hp = signal.sosfiltfilt(signal.butter(HP_ORDER, HP_HZ, "highpass", fs=fs, output="sos"), x)
    lp = signal.sosfiltfilt(signal.butter(LP_ORDER, LP_HZ, "lowpass", fs=fs, output="sos"), hp)
    w = max(1, int(round(MA_S * fs)))
    ma = np.convolve(lp, np.ones(w) / w, mode="same")
    return {"raw": x, "hp": hp, "lp": lp, "final": ma}


def heel_strikes(x, fs):
    pk, _ = signal.find_peaks(x, distance=int(MIN_STRIDE_S * fs), prominence=MIN_PROM_G)
    if len(pk) > 3:
        pk = pk[x[pk] >= 0.3 * np.median(x[pk])]     # drop tiny noise peaks
    return pk


def refine(x, pk):
    """Peak time in fractional samples (parabola through 3 points); 1 sample = ~10 ms at 104 Hz."""
    pk = np.asarray(pk, dtype=int)
    out = pk.astype(float)
    ok = (pk > 0) & (pk < len(x) - 1)
    y0, y1, y2 = x[pk[ok] - 1], x[pk[ok]], x[pk[ok] + 1]
    den = y0 - 2 * y1 + y2
    out[ok] += np.clip(np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / den, 0.0), -0.5, 0.5)
    return out


def analyse_leg(path):
    acc, fs, rng, synth = load(path)
    mag = np.linalg.norm(acc, axis=1)
    st = filter_stages(mag - np.median(mag), fs)
    pk_raw, pk = heel_strikes(st["raw"], fs), heel_strikes(st["final"], fs)
    return dict(fs=fs, st=st, pk_raw=pk_raw, pk=pk, t=refine(st["final"], pk) / fs, synthetic=synth,
                clipped=bool(rng and np.any(np.abs(acc) >= 0.99 * rng)), n=len(acc))


def analyse_run(name, data, bpm, stomp=True):
    legs = {s: analyse_leg(os.path.join(data, f"{name}_{s}.csv")) for s in "LR"}
    L, R = legs["L"], legs["R"]
    tl, tr, sync = L["t"].copy(), R["t"].copy(), None
    keep_l, keep_r = np.arange(len(tl)), np.arange(len(tr))
    if stomp:
        # a two-foot stomp is ONE event seen by both boards: the time between the two first peaks
        # is the clock offset of the boards. Then the stomp peak is dropped from both lists.
        if len(tl) > 3 and len(tr) > 3 and tl[1] - tl[0] > 0.9 and tr[1] - tr[0] > 0.9 and abs(tr[0] - tl[0]) < 0.25:
            sync = float(tr[0] - tl[0])
            tr = tr - sync
            keep_l, keep_r = keep_l[1:], keep_r[1:]
            tl, tr = tl[1:], tr[1:]
        else:
            print(f"  note: no two-foot stomp found at the start of '{name}' - left/right step difference is less certain")
    imp_l, imp_r = L["st"]["final"][L["pk"][keep_l]], R["st"]["final"][R["pk"][keep_r]]

    ev = sorted([(t, 0, i) for i, t in enumerate(tl)] + [(t, 1, i) for i, t in enumerate(tr)])
    times = np.array([e[0] for e in ev])
    sides = np.array([e[1] for e in ev])
    idx = [e[2] for e in ev]
    m = dict(steps=len(ev), impact_L=float(imp_l.mean()) if len(imp_l) else None,
             impact_R=float(imp_r.mean()) if len(imp_r) else None)
    P = 60.0 / bpm
    on_beat = np.zeros(len(ev), dtype=bool)
    step_t = np.diff(times) if len(ev) > 1 else np.array([])
    if len(step_t):
        on_beat[1:] = np.abs(step_t - P) <= BEAT_TOL * P        # a step is judged by the interval that ends in it
    alt = sides[1:] != sides[:-1] if len(ev) > 1 else np.array([], bool)
    a = step_t[alt & (sides[:-1] == 0)] if len(step_t) else step_t       # L->R steps
    b = step_t[alt & (sides[:-1] == 1)] if len(step_t) else step_t       # R->L steps
    if len(a) >= 3 and len(b) >= 3:
        both = np.concatenate([a, b])
        m["cadence"] = 60 / both.mean()
        m["cadence_err_pct"] = 100 * abs(m["cadence"] - bpm) / bpm
        m["step_cv_pct"] = 100 * np.mean([a.std(ddof=1) / a.mean(), b.std(ddof=1) / b.mean()])
        m["lr_diff_pct"] = 100 * abs(a.mean() - b.mean()) / both.mean()
        m["step_LR_s"], m["step_RL_s"] = float(a.mean()), float(b.mean())
        m["on_beat_pct"] = 100 * on_beat[1:].mean()
    if m["impact_L"] and m["impact_R"]:
        m["impact_diff_pct"] = 100 * abs(m["impact_L"] - m["impact_R"]) / ((m["impact_L"] + m["impact_R"]) / 2)
    flags = []
    if "cadence" not in m or m["steps"] < LIMITS["min_steps"]:
        flags.append("too_few_steps")
    else:
        for key in ("cadence_err_pct", "step_cv_pct", "lr_diff_pct", "impact_diff_pct"):
            if m.get(key, 0) > LIMITS[key]:
                flags.append(key)
        if m["on_beat_pct"] < LIMITS["on_beat_pct"]:
            flags.append("on_beat_pct")
    verdict = "STEADY" if not flags else ("CHECK" if len(flags) == 1 else "IRREGULAR")
    for s, tt, keep in (("L", tl, keep_l), ("R", tr, keep_r)):    # on-beat flag per strike, for showcase.py
        legs[s]["strikes"] = tt
    ob = {0: [False] * len(tl), 1: [False] * len(tr)}
    for k, (side, i) in enumerate(zip(sides, idx)):
        ob[int(side)][i] = bool(on_beat[k])
    return dict(name=name, bpm=bpm, legs=legs, m=m, flags=flags, verdict=verdict, sync_s=sync, times=times, sides=sides,
                step_t=step_t, on_beat=on_beat, ob=ob, synthetic=L["synthetic"] or R["synthetic"],
                impact_strikes=(imp_l, imp_r), keep=(keep_l, keep_r), stomp_used=sync is not None)


# ============================== 3. graphs ====================================================
def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.titlesize": 10, "axes.titleweight": "bold"})
    return plt


def mark_synth(fig, runs):
    if any(r["synthetic"] for r in runs):
        fig.text(0.995, 0.005, "SYNTHETIC demo data - not a real walk", ha="right", va="bottom", fontsize=8, color=GRAY)


def label_of(r):
    return f"{r['name']} - {r['verdict']}"


def fig_filters(plt, runs, out):
    rows = [("raw", "Before: raw (gravity removed)"), ("hp", "+ Butterworth high-pass 0.25 Hz"),
            ("lp", "+ Butterworth low-pass 20 Hz"), ("final", "+ moving average 5 samples = AFTER")]
    fig, ax = plt.subplots(4, len(runs), figsize=(6.2 * len(runs), 8.2), sharex=True, squeeze=False)
    for c, r in enumerate(runs):
        leg = r["legs"]["L"]
        t = np.arange(leg["n"]) / leg["fs"]
        for k, (key, title) in enumerate(rows):
            x = leg["st"][key]
            ax[k][c].plot(t, x, color=BLUE if key == "final" else GRAY, lw=0.9 if key == "final" else 0.7)
            if key == "raw":
                pk = leg["pk_raw"]
                ax[k][c].plot(t[pk], x[pk], "o", mfc="none", mec=BLUE, ms=5)
            if key == "final":
                pk = leg["pk"]
                ax[k][c].plot(t[pk], x[pk], "o", color=BLUE, ms=5)
            ax[k][c].set_ylabel("g")
            extra = {"raw": f"   [{len(leg['pk_raw'])} peaks found, hollow rings]",
                     "final": f"   [{len(leg['pk'])} peaks found, dots]"}.get(key, "")
            ax[k][c].set_title((f"{r['name']}, left ankle - " if k == 0 else "") + title + extra, loc="left")
        ax[3][c].set_xlabel("time (s)")
    for k in range(4):                                  # same vertical scale in a row so runs can be compared
        lo = min(a.get_ylim()[0] for a in ax[k])
        hi = max(a.get_ylim()[1] for a in ax[k])
        for a in ax[k]:
            a.set_ylim(lo, hi)
    fig.suptitle("Figure 1 - Filtering step by step (same detector on raw and filtered signal)", fontweight="bold")
    mark_synth(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(os.path.join(out, "fig1_filters.png"))
    plt.close(fig)


def fig_fft(plt, runs, out):
    fig, ax = plt.subplots(1, len(runs), figsize=(6.2 * len(runs), 3.8), sharey=True, squeeze=False)
    for c, r in enumerate(runs):
        leg = r["legs"]["L"]
        for key, col, lab in (("raw", GRAY, "before (raw)"), ("final", BLUE, "after (filtered)")):
            f, p = signal.welch(leg["st"][key] - leg["st"][key].mean(), fs=leg["fs"], nperseg=min(leg["n"], 256), nfft=1024)
            ax[0][c].semilogy(f[f <= 30], p[f <= 30], color=col, lw=1.2, label=lab)
        ax[0][c].axvspan(0, HP_HZ, color=GRAY, alpha=0.15)
        ax[0][c].axvspan(LP_HZ, 30, color=GRAY, alpha=0.15)
        t = leg["strikes"]
        if len(t) > 3:
            f0 = 1 / np.mean(np.diff(t))
            for h in (1, 2, 3):
                ax[0][c].axvline(h * f0, color=ORANGE, ls="--", lw=0.9, label=f"stride frequency {f0:.2f} Hz + harmonics" if h == 1 else None)
        ax[0][c].set_title(f"{r['name']}, left ankle", loc="left")
        ax[0][c].set_xlabel("frequency (Hz)   (grey = removed by the two Butterworth filters)")
        ax[0][c].legend(loc="upper right", frameon=False)
    ax[0][0].set_ylabel("power spectral density (g²/Hz)")
    fig.suptitle("Figure 2 - FFT (Welch) before and after filtering; dashed = stride frequency and harmonics", fontweight="bold")
    mark_synth(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(os.path.join(out, "fig2_fft.png"))
    plt.close(fig)


def fig_beat(plt, runs, out):
    fig, ax = plt.subplots(2, len(runs), figsize=(6.4 * len(runs), 6.6), squeeze=False, sharex="col",
                           gridspec_kw={"height_ratios": [1.3, 1]})
    for c, r in enumerate(runs):
        P = 60 / r["bpm"]
        t0 = r["times"][0] if len(r["times"]) else 0
        top, bot = ax[0][c], ax[1][c]
        for s, col, mk, off in (("L", BLUE, "o", 0.0), ("R", ORANGE, "s", 0.0)):
            leg = r["legs"][s]
            t = np.arange(leg["n"]) / leg["fs"] - (r["sync_s"] or 0.0) * (s == "R")
            top.plot(t, leg["st"]["final"], color=col, lw=0.9, label=f"{s} ankle")
        # beat grid, drawn from the first step
        g = t0
        while g < (r["times"][-1] + P if len(r["times"]) else 0):
            top.axvline(g, color=VIOLET, lw=0.6, ls=":", alpha=0.8)
            g += P
        for tt, sd in zip(r["times"], r["sides"]):
            leg = r["legs"]["LR"[sd]]
            i = int(round((tt + (r["sync_s"] or 0.0) * sd) * leg["fs"]))
            i = min(max(i, 0), leg["n"] - 1)
            top.plot(tt, leg["st"]["final"][i], "os"[sd], color=(BLUE, ORANGE)[sd], ms=5)
        top.set_title(f"{label_of(r)}", loc="left")
        top.set_ylabel("filtered acceleration (g)")
        from matplotlib.lines import Line2D
        h, _ = top.get_legend_handles_labels()
        h.append(Line2D([0], [0], color=VIOLET, lw=0.9, ls=":"))
        top.legend(h, ["L ankle", "R ankle", f"metronome beat every {P:.2f} s"], loc="lower right",
                   bbox_to_anchor=(1, 1.0), frameon=False, ncol=3, fontsize=8)
        # step lengths vs beat
        ts = r["times"][1:]
        d = r["step_t"]
        ok = r["on_beat"][1:]
        bot.axhspan(P * (1 - BEAT_TOL), P * (1 + BEAT_TOL), color=VIOLET, alpha=0.12)
        bot.axhline(P, color=VIOLET, lw=1)
        for tt, dd, o, sd in zip(ts, d, ok, r["sides"][:-1]):
            col = (BLUE, ORANGE)[sd]
            bot.plot(tt, dd, "os"[sd], color=col, mfc=col if o else "white", ms=6, mew=1.3)
        bot.text(0.01, 0.95, "filled = on the beat, hollow = off the beat\n(marker = which foot the step starts from)",
                 transform=bot.transAxes, fontsize=8, va="top")
        bot.set_ylim(0.3, max(1.0, P * 1.6))
        bot.set_ylabel("step time (s)")
        bot.set_xlabel("time (s)")
        bot.set_title(f"{r['m'].get('on_beat_pct', float('nan')):.0f}% of steps on the beat (band = ±{int(BEAT_TOL * 100)}% of beat period)",
                      loc="left")
    fig.suptitle("Figure 3 - Both legs and the metronome beat", fontweight="bold")
    mark_synth(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(os.path.join(out, "fig3_beat.png"))
    plt.close(fig)


METRICS = [("cadence_err_pct", "Cadence error\nvs beat (%)"), ("on_beat_pct", "Steps on\nbeat (%)"),
           ("step_cv_pct", "Step-time\nvariability (%)"), ("lr_diff_pct", "Left/right step\ndifference (%)"),
           ("impact_diff_pct", "Left/right impact\ndifference (%)")]


def fig_summary(plt, runs, out):
    fig, ax = plt.subplots(1, len(METRICS), figsize=(3.0 * len(METRICS), 3.9))
    w = 0.8 / len(runs)
    for k, (key, title) in enumerate(METRICS):
        a = ax[k]
        for j, r in enumerate(runs):
            v = r["m"].get(key, 0.0)
            bar = a.bar(j, v, 0.7, color=("#444444", "#ffffff")[j % 2], edgecolor="#444444", hatch=("", "///")[j % 2], lw=1.2)
            a.text(j, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9, bbox=dict(fc="white", ec="none", pad=0.8))
        lim = LIMITS[key]
        a.axhline(lim, color=ORANGE, lw=1.4, ls="--")
        a.set_title(title + ("\n(min " if key == "on_beat_pct" else "\n(limit ") + f"{lim}%)", fontsize=9)
        a.set_xticks(range(len(runs)))
        a.set_xticklabels([r["name"] for r in runs])
        a.set_ylim(0, max(max(r["m"].get(key, 0) for r in runs), lim) * 1.25 + 1)
        a.grid(axis="x", visible=False)
    fig.suptitle("Figure 4 - Summary (dashed orange = placeholder limit)   " +
                 "   ".join(f"{r['name']}: {r['verdict']}" for r in runs), fontweight="bold", fontsize=10)
    mark_synth(fig, runs)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(os.path.join(out, "fig4_summary.png"))
    plt.close(fig)


# ============================== 4. command: analyze ==========================================
def cmd_analyze(a):
    if len(a.names) < 1:
        sys.exit("give at least one run name, e.g.  analyze normal limp")
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for n in a.names:
        for s in "LR":
            p = os.path.join(a.data, f"{n}_{s}.csv")
            if not os.path.exists(p):
                sys.exit(f"missing {p}  (record it first, or use --data demo)")
        runs.append(analyse_run(n, a.data, a.bpm, stomp=not a.no_stomp))
        r = runs[-1]
        if any(r["legs"][s]["clipped"] for s in "LR"):
            print(f"  WARNING: '{n}' hit the sensor's range limit - set ACCEL_RANGE_G 16 in the firmware")
    plt = setup_plot()
    fig_filters(plt, runs, a.out)
    fig_fft(plt, runs, a.out)
    fig_beat(plt, runs, a.out)
    fig_summary(plt, runs, a.out)
    cols = ["steps", "cadence", "cadence_err_pct", "on_beat_pct", "step_cv_pct", "lr_diff_pct", "impact_L", "impact_R", "impact_diff_pct"]
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "verdict", "flags", "beat_bpm"] + cols)
        for r in runs:
            w.writerow([r["name"], r["verdict"], " ".join(r["flags"]), a.bpm] + [("%.3f" % r["m"][c]) if c in r["m"] else "" for c in cols])
    for r in runs:                                    # input for showcase.py
        L, R = r["legs"]["L"], r["legs"]["R"]
        with open(os.path.join(a.out, f"{r['name']}.json"), "w") as f:
            json.dump(dict(name=r["name"], bpm=a.bpm, synthetic=r["synthetic"], verdict=r["verdict"], flags=r["flags"],
                           strikes_L=[round(float(x), 4) for x in L["strikes"]], strikes_R=[round(float(x), 4) for x in R["strikes"]],
                           on_beat_L=r["ob"][0], on_beat_R=r["ob"][1],
                           impact_L=r["m"].get("impact_L"), impact_R=r["m"].get("impact_R"),
                           metrics={k: (round(float(v), 3) if v is not None else None) for k, v in r["m"].items()}), f)
    print()
    hdr = f"{'run':10s}{'verdict':11s}{'steps':>6s}{'cadence':>9s}{'on beat%':>10s}{'step CV%':>10s}{'L/R diff%':>10s}{'impact diff%':>13s}"
    print(hdr + "\n" + "-" * len(hdr))
    for r in runs:
        m = r["m"]
        g = lambda k: f"{m[k]:.1f}" if k in m else "-"        # noqa: E731
        print(f"{r['name']:10s}{r['verdict']:11s}{m['steps']:6d}{g('cadence'):>9s}{g('on_beat_pct'):>10s}{g('step_cv_pct'):>10s}"
              f"{g('lr_diff_pct'):>10s}{g('impact_diff_pct'):>13s}   {' '.join(r['flags'])}")
    if any(r["synthetic"] for r in runs):
        print("\n(SYNTHETIC data - rehearsal only.)")
    print(f"\nFigures, summary.csv and one .json per run are in {a.out}/. Next: python showcase.py {' '.join(a.names[:2])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record both ankle boards")
    r.add_argument("--left", required=True, help="serial port of the LEFT ankle board, e.g. COM5 or /dev/ttyACM0")
    r.add_argument("--right", required=True, help="serial port of the RIGHT ankle board")
    r.add_argument("--name", required=True, help="e.g. normal or limp -> data/<name>_L.csv and _R.csv")
    r.add_argument("--bpm", type=float, default=100, help="metronome steps per minute (terminal bell)")
    r.add_argument("--countdown", type=int, default=5)
    r.add_argument("--data", default="data")
    r.set_defaults(fn=cmd_record)
    z = sub.add_parser("analyze", help="filter, graph and compare one or two runs")
    z.add_argument("names", nargs="+", help="run names, e.g. normal limp")
    z.add_argument("--bpm", type=float, default=100, help="the metronome speed used while recording")
    z.add_argument("--data", default="data", help="folder with <name>_L.csv / <name>_R.csv  (use demo for the synthetic data)")
    z.add_argument("--out", default="results")
    z.add_argument("--no-stomp", action="store_true", help="the recording has no two-foot stomp at the start")
    z.set_defaults(fn=cmd_analyze)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
