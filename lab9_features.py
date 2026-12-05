#Implemented for Lab9 feature set

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
from scipy import signal

WIN_S, HOP_S = 4.0, 1.0            
HP_HZ, LP_HZ, MA_S = 0.25, 20.0, 0.05  
WALKING_RMS_G = 0.05               

FEATURES = [
    ("stride_freq_hz", "stride frequency (Hz, from autocorrelation)"),
    ("peak_share", "power share at the strongest low frequency"),
    ("share_mid", "power share 3-8 Hz"),
    ("share_high", "power share 8-20 Hz"),
    ("spec_entropy", "spectral entropy (0 = one pure tone, 1 = noise)"),
    ("rms_g", "signal strength, RMS (g)"),
    ("peak_g", "biggest impact in the window (g)"),
    ("crest", "peak / RMS (spikiness)"),
    ("ac_stride", "stride regularity (autocorrelation)"),
]
NAMES = [f[0] for f in FEATURES]
BLUE, ORANGE, VIOLET, GRAY = "#257de0", "#f47230", "#6a4ce2", "#555555"
COLORS, MARKERS = [BLUE, ORANGE, VIOLET, GRAY], ["o", "s", "^", "D"]


def read_csv(path, fs_default=104.0):
    """acceleration (n,3), sample rate, is-synthetic.  Header optional; ax,ay,az found by name if present."""
    meta, synthetic, header, rows = {}, False, None, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                synthetic |= "SYNTHETIC" in s
                if "=" in s:
                    k, v = s[1:].split("=", 1)
                    meta[k.strip()] = v.strip()
                continue
            parts = [p.strip() for p in s.split(",")]
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                if header is None and not rows:
                    header = [p.lower() for p in parts]
    if not rows:
        raise ValueError("no numbers found")
    width = max(set(map(len, rows)), key=list(map(len, rows)).count)          
    d = np.array([r for r in rows if len(r) == width])
    tcol = None
    if header and all(k in header for k in ("ax", "ay", "az")):
        acc = np.column_stack([d[:, header.index(k)] for k in ("ax", "ay", "az")])
        tcol = header.index("t_us") if "t_us" in header else None
    elif width >= 5:
        acc, tcol = d[:, 2:5], 1
    elif width == 3:
        acc = d
    else:
        raise ValueError("expected columns ax,ay,az")
    fs = float(meta.get("sample_rate_hz", fs_default))
    if tcol is not None and len(d) > 2 and np.median(np.diff(d[:, tcol])) > 0:
        fs = 1e6 / np.median(np.diff(d[:, tcol]))                             
    return acc, fs, synthetic


def class_of(path):
    m = re.match(r"[A-Za-z]+", os.path.basename(path))
    return m.group(0).lower() if m else "unknown"


def walk_of(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"_[LRlr]$", "", stem)


def signals(acc, fs):
    """raw = magnitude minus its median;  filt = Butterworth high-pass -> Butterworth low-pass -> moving average."""
    mag = np.linalg.norm(acc, axis=1)
    raw = mag - np.median(mag)
    hp = signal.sosfiltfilt(signal.butter(2, HP_HZ, "highpass", fs=fs, output="sos"), raw)
    lp = signal.sosfiltfilt(signal.butter(4, min(LP_HZ, 0.45 * fs), "lowpass", fs=fs, output="sos"), hp)
    w = max(1, int(round(MA_S * fs)))
    return raw, np.convolve(lp, np.ones(w) / w, mode="same")


def spectrum(x, fs, grid=np.arange(0, 30.01, 0.1)):
    n = 2048
    a = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n=n))
    return np.interp(grid, np.fft.rfftfreq(n, 1 / fs), a)


def features(x, fs):
    """The 9 features of one window (one ankle)."""
    x = x - x.mean()
    n = 2048
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=n)) ** 2
    band = (f >= HP_HZ) & (f <= LP_HZ)
    total = p[band].sum() + 1e-12
    walk = (f >= 0.4) & (f <= 3.0)
    f0 = f[walk][np.argmax(p[walk])]
    pn = p[band] / total
    rms = float(np.sqrt(np.mean(x ** 2)))
    r = np.correlate(x, x, "full")[len(x) - 1:]
    r = r / (r[0] + 1e-12)
    lag = (np.arange(len(r)) / fs)
    sel = (lag >= 0.7) & (lag <= 1.8)
    stride_lag = lag[sel][np.argmax(r[sel])]              
    return [
        1.0 / stride_lag,
        p[band & (np.abs(f - f0) <= 0.15)].sum() / total,
        p[(f >= 3) & (f < 8)].sum() / total,
        p[(f >= 8) & (f <= LP_HZ)].sum() / total,
        float(-(pn * np.log2(pn + 1e-12)).sum() / np.log2(len(pn))),
        rms,
        float(np.max(np.abs(x))),
        float(np.max(np.abs(x)) / (rms + 1e-12)),
        float(r[sel].max()),
    ]


def dataset_from_files(files, filtered=True, fs_default=104.0):
    """One row per walking window of every file."""
    ds = dict(X=[], y=[], group=[], file=[], start=[], raw_spec=[], filt_spec=[], synthetic=False, skipped=[])
    for path in files:
        try:
            acc, fs, synth = read_csv(path, fs_default)
        except Exception as e:                                
            ds["skipped"].append(f"{os.path.basename(path)} ({e})")
            continue
        ds["synthetic"] |= synth
        raw, filt = signals(acc, fs)
        sig = filt if filtered else raw
        n, hop = int(WIN_S * fs), int(HOP_S * fs)
        for s in range(0, len(filt) - n + 1, hop):
            if np.sqrt(np.mean(filt[s:s + n] ** 2)) < WALKING_RMS_G:
                continue                                      
            ds["X"].append(features(sig[s:s + n], fs))
            ds["y"].append(class_of(path))
            ds["group"].append(walk_of(path))
            ds["file"].append(os.path.basename(path))
            ds["start"].append(s / fs)
            ds["raw_spec"].append(spectrum(raw[s:s + n], fs))
            ds["filt_spec"].append(spectrum(filt[s:s + n], fs))
    for k in ("X", "start", "raw_spec", "filt_spec"):
        ds[k] = np.array(ds[k])
    for k in ("y", "group", "file"):
        ds[k] = np.array(ds[k])
    return ds


def build_dataset(folder, filtered=True, fs_default=104.0):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        sys.exit(f"no .csv files in '{folder}'  (record some, copy old ones in, or use --data demo)")
    return dataset_from_files(files, filtered, fs_default)


def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "font.size": 9,
                         "axes.titlesize": 10, "axes.titleweight": "bold"})
    return plt


def mark_synth(fig, ds):
    if ds["synthetic"]:
        fig.text(0.995, 0.005, "includes SYNTHETIC demo data", ha="right", va="bottom", fontsize=8, color=GRAY)


def fig_fft(plt, ds, classes, out):
    grid = np.arange(0, 30.01, 0.1)
    fig, ax = plt.subplots(1, len(classes), figsize=(5.8 * len(classes), 3.9), sharey=True, squeeze=False)
    for c, cls in enumerate(classes):
        m = ds["y"] == cls
        a = ax[0][c]
        a.semilogy(grid, ds["raw_spec"][m].mean(axis=0), color=GRAY, lw=1.2, label="before (raw)")
        a.semilogy(grid, ds["filt_spec"][m].mean(axis=0), color=BLUE, lw=1.4, label="after (filtered)")
        a.axvspan(0, HP_HZ, color=GRAY, alpha=0.15)
        a.axvspan(LP_HZ, 30, color=GRAY, alpha=0.15)
        f0 = np.median(ds["X"][m][:, 0]) if len(ds["X"]) else None
        if f0:
            a.axvline(f0, color=ORANGE, ls="--", lw=1, label=f"median stride frequency {f0:.2f} Hz")
        a.set_title(f"{cls}  ({m.sum()} windows, average FFT)", loc="left")
        a.set_xlabel("frequency (Hz)   (grey = removed by the filters)")
        a.legend(frameon=False, loc="upper right", fontsize=8)
    ax[0][0].set_ylabel("FFT amplitude")
    fig.suptitle("Lab 9, Figure 1 - FFT of the target signals, before and after filtering", fontweight="bold")
    mark_synth(fig, ds)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(os.path.join(out, "fig1_fft.png"))
    plt.close(fig)


def fig_features(plt, ds, classes, F, order, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    labels = [FEATURES[i][1] for i in order][::-1]
    vals = F[order][::-1]
    bars = ax[0].barh(range(len(order)), vals, color="#444444")
    for b, v in zip(bars, vals):
        ax[0].text(v, b.get_y() + b.get_height() / 2, f" {v:.0f}", va="center", fontsize=8)
    ax[0].set_yticks(range(len(order)))
    ax[0].set_yticklabels(labels, fontsize=8)
    ax[0].set_xlabel("ANOVA F-score (higher = separates the classes better)")
    ax[0].set_title("Which features separate the classes?", loc="left")
    ax[0].grid(axis="y", visible=False)
    i, j = order[0], order[1]
    for k, cls in enumerate(classes):
        m = ds["y"] == cls
        ax[1].scatter(ds["X"][m][:, i], ds["X"][m][:, j], s=22, marker=MARKERS[k % 4], color=COLORS[k % 4],
                      alpha=0.75, label=cls, linewidths=0)
    ax[1].set_xlabel(FEATURES[i][1])
    ax[1].set_ylabel(FEATURES[j][1])
    ax[1].set_title("The two best features, one dot per window", loc="left")
    ax[1].legend(frameon=False)
    fig.suptitle("Lab 9, Figure 2 - Feature effectiveness", fontweight="bold")
    mark_synth(fig, ds)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(os.path.join(out, "fig2_features.png"))
    plt.close(fig)


def fig_tsne(plt, Z, ds, classes, sil, out):
    fig, a = plt.subplots(figsize=(6.4, 5.2))
    for k, cls in enumerate(classes):
        m = ds["y"] == cls
        a.scatter(Z[m, 0], Z[m, 1], s=28, marker=MARKERS[k % 4], color=COLORS[k % 4], alpha=0.8, label=f"{cls} ({m.sum()})",
                  linewidths=0)
    a.set_xlabel("t-SNE 1")
    a.set_ylabel("t-SNE 2")
    a.legend(frameon=False)
    a.set_title(f"Lab 9, Figure 3 - t-SNE of the 9 features (silhouette {sil:.2f}; 1 = perfectly separated, 0 = mixed)",
                fontsize=9, loc="left")
    mark_synth(fig, ds)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(out, "fig3_tsne.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder with the CSV recordings (default: data)")
    ap.add_argument("--out", default="lab9_output")
    ap.add_argument("--fs", type=float, default=104.0, help="sample rate for files that do not say (default 104)")
    a = ap.parse_args()

    from sklearn.feature_selection import f_classif
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    ds = build_dataset(a.data, True, a.fs)
    for s in ds["skipped"]:
        print("  skipped:", s)
    classes = sorted(str(c) for c in set(ds["y"]))
    if len(ds["X"]) == 0:
        sys.exit("no walking windows found - are the files long enough (>4 s) and is the signal moving?")
    if len(classes) < 2:
        sys.exit(f"found only one class ({classes[0]}); name files like normal1_L.csv and limp1_L.csv so there are at least 2")
    os.makedirs(a.out, exist_ok=True)
    print(f"\n{len(ds['X'])} walking windows ({WIN_S:g} s long, {HOP_S:g} s step) from {len(set(ds['file']))} files")
    for c in classes:
        m = ds["y"] == c
        print(f"  class '{c}': {len(set(ds['file'][m]))} files, {len(set(ds['group'][m]))} walks, {m.sum()} windows")

    X = StandardScaler().fit_transform(ds["X"])
    F, _ = f_classif(X, ds["y"])
    F = np.nan_to_num(F)
    order = np.argsort(F)[::-1]

    plt = setup_plot()
    fig_fft(plt, ds, classes, a.out)
    fig_features(plt, ds, classes, F, order, a.out)
    perp = float(min(30, max(5, (len(X) - 1) / 4)))
    Z = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(X)
    sil = float(silhouette_score(X, ds["y"]))
    fig_tsne(plt, Z, ds, classes, sil, a.out)

    with open(os.path.join(a.out, "features.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "walk", "class", "start_s"] + NAMES)
        for k in range(len(ds["X"])):
            w.writerow([ds["file"][k], ds["group"][k], ds["y"][k], f"{ds['start'][k]:.1f}"] + [f"{v:.4f}" for v in ds["X"][k]])

    print("\nKEY FEATURES (best first; class averages show which way it goes):")
    print(f"  {'feature':14s}{'F-score':>9s}   " + "   ".join(f"{c:>9s}" for c in classes))
    for i in order:
        means = "   ".join(f"{ds['X'][ds['y'] == c][:, i].mean():9.3f}" for c in classes)
        print(f"  {NAMES[i]:14s}{F[i]:9.1f}   {means}   <- {FEATURES[i][1]}")
    print(f"\nt-SNE silhouette score (in feature space): {sil:.2f}")
    print(f"Saved fig1_fft.png, fig2_features.png, fig3_tsne.png and features.csv in {a.out}/")
    print("Note: windows overlap and come from few walks, so F-scores and the silhouette look better than they would on new people.")
    if ds["synthetic"]:
        print("(Some or all data is SYNTHETIC - rehearsal only.)")


if __name__ == "__main__":
    main()
