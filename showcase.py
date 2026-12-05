#!/usr/bin/env python3
"""
showcase.py - PROGRAM 2: two walks side by side as two black lines (legs).

It only needs the .json files that capture_analyze.py wrote to results/ (heel-strike times per leg).

  python showcase.py normal limp                       window opens, both walks play
  python showcase.py normal limp --save walks.gif      write a GIF  (.mp4 works too, needs ffmpeg)
  python showcase.py normal limp --a-start 3 --b-start 5 --seconds 8     pick which 8 s of each walk to show
  python showcase.py normal limp --plain               nothing but the two black lines

Each black line is one leg. The timing of every step comes from the measured heel strikes of that leg.
The swing size is a made-up generic gait scaled by how hard that leg hit the ground (weaker impact ->
shorter swing). The joint angles are NOT measured - this is an illustration, not a motion capture.
Small dot at the top = metronome beat. Ring on the ground at each heel strike: filled = on the beat,
hollow = off the beat.
"""
import argparse
import json
import os
import sys

import numpy as np

SWING_RAD = 0.45          # half swing angle of a full-strength leg (about 26 degrees)
STANCE = 0.6              # share of a stride the foot is on the ground
HIP_H = 1.0               # hip height (drawing units)
W = 2.4                   # half-width of one panel (drawing units)


def load_run(results, name):
    p = os.path.join(results, f"{name}.json")
    if not os.path.exists(p):
        sys.exit(f"missing {p} - run  python capture_analyze.py analyze {name} ...  first")
    return json.load(open(p))


class Leg:
    """Leg angle / length at time t from that leg's own heel-strike times."""

    def __init__(self, strikes, on_beat, amp):
        self.t, self.ob, self.amp = np.asarray(strikes, float), np.asarray(on_beat, bool), amp

    def pose(self, t):
        """returns (x, y) of the foot relative to the hip (y negative = below)."""
        k = np.searchsorted(self.t, t, side="right") - 1
        if k < 0 or k >= len(self.t) - 1:
            ang, lift = 0.0, 0.0                              # not walking yet / any more: stand
            return 0.0, -HIP_H
        D = self.t[k + 1] - self.t[k]
        u = (t - self.t[k]) / D
        A = self.amp
        if u < STANCE:                                         # foot on the ground, moving backwards under the body
            ang, lift = A * (1 - 2 * u / STANCE), 0.0
        else:                                                  # swing: leg comes forward, foot lifts a little
            v = (u - STANCE) / (1 - STANCE)
            s = 0.5 - 0.5 * np.cos(np.pi * v)                  # smooth start and stop
            ang, lift = -A + 2 * A * s, 0.22 * np.sin(np.pi * v)
        length = HIP_H / np.cos(ang) - lift                   # on the ground the foot stays on the floor
        return length * np.sin(ang), -(length * np.cos(ang))

    def strike_near(self, t, window=0.12):
        i = np.argmin(np.abs(self.t - t)) if len(self.t) else None
        if i is not None and 0 <= t - self.t[i] <= window:
            return i
        return None


def first_strike(run):
    allt = run["strikes_L"] + run["strikes_R"]
    return min(allt) if allt else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="first walk, e.g. normal")
    ap.add_argument("b", help="second walk, e.g. limp")
    ap.add_argument("--results", default="results")
    ap.add_argument("--a-start", type=float, help="where in walk A to start (s). Default: just before its first step")
    ap.add_argument("--b-start", type=float, help="where in walk B to start (s). Default: just before its first step")
    ap.add_argument("--seconds", type=float, default=8.0, help="length of the clip")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--save", help="write a .gif or .mp4 instead of opening a window")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--plain", action="store_true", help="only the two black lines (no beat dot, no strike rings)")
    a = ap.parse_args()

    import matplotlib
    if a.save or a.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    runs = [load_run(a.results, a.a), load_run(a.results, a.b)]
    starts = [a.a_start if a.a_start is not None else first_strike(runs[0]) - 0.6,
              a.b_start if a.b_start is not None else first_strike(runs[1]) - 0.6]
    ref = np.mean([runs[0]["impact_L"], runs[0]["impact_R"]])       # strength of a leg is relative to walk A's average

    panels = []
    for r in runs:
        legs = []
        for s in "LR":
            amp = SWING_RAD * float(np.clip(r[f"impact_{s}"] / ref, 0.5, 1.0))
            legs.append(Leg(r[f"strikes_{s}"], r[f"on_beat_{s}"], amp))
        bpm = r["bpm"]
        stride = np.mean([np.mean(np.diff(l.t)) for l in legs if len(l.t) > 2] or [1.2])
        speed = 2 * HIP_H * np.tan(legs[0].amp) / (STANCE * stride)       # ground scrolls like a treadmill
        panels.append((r, legs, bpm, speed))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    fig.patch.set_facecolor("white")
    artists = []
    for ax, (r, legs, bpm, speed) in zip(axes, panels):
        ax.set_xlim(-W, W)
        ax.set_ylim(-HIP_H - 0.28, 0.85)
        ax.set_aspect("equal")
        ax.axis("off")
        title = f"{r['name']}" + ("" if a.plain else f"  ({r['verdict'].lower()})")
        ax.set_title(title, fontsize=14, fontweight="bold", color="black")
        ground, = ax.plot([-W, W], [-HIP_H, -HIP_H], color="black", lw=2)
        ticks = ax.plot([], [], color="black", lw=1.5, ls="none", marker="|", ms=8)[0]
        legl = [ax.plot([], [], color="black", lw=6, solid_capstyle="round")[0] for _ in range(2)]
        beat = ax.plot([], [], "o", color="black", ms=14)[0]
        rings = [ax.plot([], [], "o", color="black", ms=12, mew=2)[0] for _ in range(2)]
        if a.plain:
            beat.set_visible(False)
        artists.append((legl, ticks, beat, rings))
    if any(x["synthetic"] for x in runs):
        fig.text(0.5, 0.02, "SYNTHETIC demo data", ha="center", fontsize=9, color="#555555")

    ring_until = [[(-9, False), (-9, False)] for _ in panels]      # time of the last strike drawn per leg: (until, on_beat)
    n_frames = int(a.seconds * a.fps)

    def draw(frame):
        t = frame / a.fps
        for p, ((r, legs, bpm, speed), (legl, ticks, beat, rings)) in enumerate(zip(panels, artists)):
            T = starts[p] + t
            for k, (leg, line) in enumerate(zip(legs, legl)):
                fx, fy = leg.pose(T)
                line.set_data([0, fx], [0, fy])
                i = leg.strike_near(T)
                if i is not None:
                    ring_until[p][k] = (T, bool(leg.ob[i]), fx)
            # scrolling ground marks
            x0 = (-speed * T) % 0.6
            xs = np.arange(-W - 1, W + 1, 0.6) + x0
            xs = xs[(xs > -W) & (xs < W)]
            ticks.set_data(xs, np.full_like(xs, -HIP_H - 0.16))
            if not a.plain:
                P = 60.0 / bpm
                first = first_strike(r)
                phase = ((T - first) / P) % 1.0
                on = T >= first - 0.2 and (phase < 0.12 or phase > 0.995)
                beat.set_data([0], [0.62])
                beat.set_markerfacecolor("black" if on else "white")
                beat.set_markeredgecolor("black")
                for k, ring in enumerate(rings):
                    rec = ring_until[p][k]
                    if len(rec) == 3 and T - rec[0] < 0.35:
                        ring.set_data([rec[2]], [-HIP_H])
                        ring.set_markerfacecolor("black" if rec[1] else "white")
                        ring.set_markeredgecolor("black")
                    else:
                        ring.set_data([], [])
        return []

    anim = FuncAnimation(fig, draw, frames=n_frames, interval=1000 / a.fps, blit=False, repeat=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.subplots_adjust(wspace=0.18)
    if a.save:
        if a.save.lower().endswith(".gif"):
            from matplotlib.animation import PillowWriter
            anim.save(a.save, writer=PillowWriter(fps=a.fps), dpi=80)
        else:
            from matplotlib.animation import FFMpegWriter
            anim.save(a.save, writer=FFMpegWriter(fps=a.fps, bitrate=1800), dpi=100)
        print("saved", a.save)
    elif not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
