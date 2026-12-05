#Implemented for Lab10 feature set

import argparse
import csv
import os
import sys

import numpy as np

import lab9_features as l9

K_BEST = 3


def make_model(k=None):
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    steps = [StandardScaler()]
    if k:
        steps.append(SelectKBest(f_classif, k=k))          
    steps.append(SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced"))
    return make_pipeline(*steps)


def make_folds(ds):
    """list of (name, train_indices, test_indices) and a text saying which scheme was used."""
    y, g, files = ds["y"], ds["group"], ds["file"]
    walks = {c: sorted(set(g[y == c])) for c in sorted(set(y))}
    if min(len(w) for w in walks.values()) >= 2:
        folds = []
        for walk in sorted(set(g)):
            te = np.where(g == walk)[0]
            tr = np.where(g != walk)[0]
            folds.append((walk, tr, te))
        return folds, "leave-one-walk-out"
    gap = int(np.ceil(l9.WIN_S / l9.HOP_S)) - 1             
    tr, te = [], []
    for fl in sorted(set(files)):
        idx = np.where(files == fl)[0]
        idx = idx[np.argsort(ds["start"][idx])]
        cut = int(0.6 * len(idx))
        tr += list(idx[:cut])
        te += list(idx[cut + gap:])
    return [("time split", np.array(tr), np.array(te))], "time split inside each recording (optimistic)"


def evaluate(ds, folds, k=None, X=None):
    X = ds["X"] if X is None else X
    y_true, y_pred, idx, per_fold = [], [], [], []
    for name, tr, te in folds:
        if len(te) == 0 or len(set(ds["y"][tr])) < 2:
            continue
        m = make_model(k).fit(X[tr], ds["y"][tr])
        p = m.predict(X[te])
        per_fold.append((name, float(np.mean(p == ds["y"][te])), len(te)))
        y_true += list(ds["y"][te])
        y_pred += list(p)
        idx += list(te)
    if not y_true:
        sys.exit("nothing to test on - the recordings are too short or there are too few of them")
    return np.array(y_true), np.array(y_pred), np.array(idx), per_fold


def cmd_train_test(a):
    ds = l9.build_dataset(a.data, True, a.fs)
    raw = l9.build_dataset(a.data, False, a.fs)
    for s in ds["skipped"]:
        print("  skipped:", s)
    classes = sorted(str(c) for c in set(ds["y"]))
    if len(ds["X"]) == 0 or len(classes) < 2:
        sys.exit("need walking windows from at least 2 classes (e.g. normal1_L.csv and limp1_L.csv)")
    os.makedirs(a.out, exist_ok=True)
    folds, scheme = make_folds(ds)
    print(f"\n{len(ds['X'])} windows, classes {classes}, validation: {scheme}")
    if "optimistic" in scheme:
        print("  WARNING: fewer than 2 walks in some class, so each recording is split in time instead.")
        print("  This test is too easy - say so in the report, or record more walks (e.g. normal1, normal2, limp1, limp2).")

    setups = [("A  filtered,\nall 9 features", ds["X"], None), ("B  raw (no filter),\nall 9 features", raw["X"], None),
              (f"C  filtered,\nbest {K_BEST} features", ds["X"], K_BEST)]
    results = []
    for label, X, k in setups:
        yt, yp, idx, per_fold = evaluate(ds, folds, k, X)
        acc = float(np.mean(yt == yp))
        results.append((label, acc, yt, yp, idx, per_fold))
        print(f"  {label.replace(chr(10), ' '):38s} accuracy {100 * acc:5.1f}%  ({len(yt)} test windows)")

    label, acc, yt, yp, idx, per_fold = results[0]
    print("\nSetup A, per test group:")
    for name, fa, n in per_fold:
        print(f"  {name:14s} {100 * fa:5.1f}% of {n} windows correct")
    print("\nSetup A, one vote per recording (majority of its windows):")
    for fl in sorted(set(ds["file"][idx])):
        m = ds["file"][idx] == fl
        votes = {c: int(np.sum(yp[m] == c)) for c in classes}
        win = max(votes, key=votes.get)
        print(f"  {fl:18s} true {yt[m][0]:8s} -> predicted {win:8s} ({100 * votes[win] / m.sum():.0f}% of {m.sum()} windows)")

    plt = l9.setup_plot()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    for j, (label, acc, *_rest) in enumerate(results):
        ax[0].bar(j, 100 * acc, 0.65, color=("#444444", "#ffffff", "#444444")[j], edgecolor="#444444", lw=1.2,
                  hatch=("", "///", "")[j])
        ax[0].text(j, 100 * acc, f"{100 * acc:.0f}%", ha="center", va="bottom", fontsize=10,
                   bbox=dict(fc="white", ec="none", pad=0.8))
    ax[0].set_xticks(range(3))
    ax[0].set_xticklabels([r[0] for r in results], fontsize=8)
    ax[0].set_ylim(0, 112)
    ax[0].set_ylabel("accuracy on unseen windows (%)")
    ax[0].set_title("Does the feature extraction help?", loc="left")
    ax[0].grid(axis="x", visible=False)
    cm = np.array([[np.sum((yt == t) & (yp == p)) for p in classes] for t in classes])
    ax[1].imshow(cm, cmap="Greys", vmin=0)
    ax[1].grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13,
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[1].set_xticks(range(len(classes)))
    ax[1].set_xticklabels(classes)
    ax[1].set_yticks(range(len(classes)))
    ax[1].set_yticklabels(classes)
    ax[1].set_xlabel("predicted")
    ax[1].set_ylabel("true")
    ax[1].set_title("Setup A: confusion matrix (windows)", loc="left")
    fig.suptitle(f"Lab 10 - SVM accuracy, validation: {scheme}", fontweight="bold", fontsize=10)
    l9.mark_synth(fig, ds)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(os.path.join(a.out, "fig_accuracy.png"))
    plt.close(fig)
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setup", "accuracy_pct", "test_windows", "validation"])
        for label, acc, yt_, *_ in results:
            w.writerow([label.replace("\n", " "), f"{100 * acc:.1f}", len(yt_), scheme])
    print(f"\nSaved fig_accuracy.png and results.csv in {a.out}/")
    if ds["synthetic"]:
        print("(Some or all data is SYNTHETIC - 100% here only shows the pipeline runs, not that it works on real gait.)")


def cmd_predict(a):
    ds = l9.build_dataset(a.data, True, a.fs)
    if len(set(ds["y"])) < 2 or len(ds["X"]) == 0:
        sys.exit("need training data from at least 2 classes in --data")
    model = make_model().fit(ds["X"], ds["y"])
    new = l9.dataset_from_files(a.files, True, a.fs)
    for s in new["skipped"]:
        print("  skipped:", s)
    if len(new["X"]) == 0:
        sys.exit("no walking windows in the new file(s)")
    pred = model.predict(new["X"])
    print(f"\ntrained on {len(ds['X'])} windows from {sorted(str(c) for c in set(ds['y']))}")
    for fl in sorted(set(new["file"])):
        m = new["file"] == fl
        votes = {c: int(np.sum(pred[m] == c)) for c in sorted(str(c) for c in set(ds["y"]))}
        win = max(votes, key=votes.get)
        print(f"  {fl}: {win.upper()}  ({100 * votes[win] / m.sum():.0f}% of {m.sum()} windows)   " +
              ", ".join(f"{c} {v}" for c, v in votes.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="lab10_output")
    ap.add_argument("--fs", type=float, default=104.0, help="sample rate for files that do not say (default 104)")
    p = sub.add_parser("predict", help="classify new recording(s) with an SVM trained on --data")
    p.add_argument("files", nargs="+")
    p.add_argument("--data", default="data")
    p.add_argument("--fs", type=float, default=104.0)
    a = ap.parse_args()
    (cmd_predict if a.cmd == "predict" else cmd_train_test)(a)


if __name__ == "__main__":
    main()
