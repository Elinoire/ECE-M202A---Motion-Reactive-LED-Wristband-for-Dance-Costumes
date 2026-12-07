"""Estimate how fast the LED color and the official movement react to a movement change.

Method
------
For each held-out session (leave-one-session-out, like train.py):
  1. Train the forest on all other sessions (same recipe as the export).
  2. For every ordered pair of movements (A -> B), splice the END of that session's
     A recording onto the START of its B recording. Sample index T is where B begins.
  3. Slide the 30-sample window over the spliced stream, get tree-vote fractions
     from the forest, and replay the firmware logic from main.cpp:
        vote()        -> score[] / cscore[] EMAs, fast and slow switch rules
        LED frame     -> color target (tgt) logic and the per-frame color easing
  4. Repeat for every stride phase (0..STRIDE-1), because a movement can start at any
     point relative to the 12-sample prediction schedule.
  5. Report, in ms after the movement starts: when the color target switches, when the
     displayed color is 10% / 90% of the way to the new color, and when the official
     movement switches.

Usage (from the repo root, with the venv active):
    python3 tools/sim_latency.py
    python3 tools/sim_latency.py --recipe "+gravity+aug" --csv sim_results.csv

Limitations (read before quoting numbers)
-----------------------------------------
* A splice is an instant cut between two recordings. Real transitions are gradual, so
  treat these as best-case delays.
* Only the first recording per (session, movement) is used.
* Classification time on the board (a few ms) and IMU read jitter are ignored.
* COLOR_* constants below must match main.cpp. SOFT_* come from train.py.
* "10% / 90% of the way" is measured on a one-hot color vector, which equals the
  fraction of the way along the straight RGB path from the old color to the new one.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

# ---- keep equal to main.cpp ----
COLOR_ALPHA = 0.25
COLOR_SWITCH = 0.45
COLOR_LEAD = 0.10
COLOR_EASE = 0.15
FRAME_MS = 16.0

FADE_START = 0.10   # fraction of the way to the new color that counts as "started"
FADE_DONE = 0.90    # ... and "mostly done"


class State:
    def __init__(self, n_classes):
        self.score = np.zeros(n_classes)
        self.cscore = np.zeros(n_classes)
        self.current = -1
        self.since = 0


def vote(st, frac, p):
    """Replica of vote() in main.cpp. Returns the movement to show."""
    st.since += 1
    first = st.current < 0
    if first:
        st.score = frac.copy()
        st.cscore = frac.copy()
    else:
        st.score = p["alpha"] * st.score + (1 - p["alpha"]) * frac
        st.cscore = COLOR_ALPHA * st.cscore + (1 - COLOR_ALPHA) * frac
    best = int(np.argmax(st.score))
    if first:
        st.since = 0
        return best
    if best == st.current:
        return st.current
    fast = (st.score[best] >= p["fast_score"]
            and st.score[best] >= st.score[st.current] + p["fast_margin"])
    slow = (st.since >= p["hold"] and st.score[best] >= p["min_score"]
            and st.score[best] >= st.score[st.current] + p["margin"])
    if not (fast or slow):
        return st.current
    st.since = 0
    return best


def run_trial(fracs, ends, T, iA, iB, hz, p):
    """Replay the firmware on one spliced stream. Times returned are ms after sample T."""
    C = fracs.shape[1]
    st = State(C)
    pred_ms = ends / hz * 1000.0
    T_ms = T / hz * 1000.0
    end_ms = pred_ms[-1] + 600.0           # run a little past the last prediction
    res = dict(target=None, fade10=None, fade90=None, official=None,
               wrong_target=False, wrong_official=False, ended_on_B=False)
    settled = False
    tgt, last_cur, d = -1, -1, None
    k = 0
    for n in range(int(end_ms // FRAME_MS) + 1):
        ft = n * FRAME_MS
        while k < len(ends) and pred_ms[k] <= ft:
            st.current = vote(st, fracs[k], p)
            if pred_ms[k] >= T_ms:
                if st.current == iB and res["official"] is None:
                    res["official"] = pred_ms[k] - T_ms
                if st.current not in (iA, iB):
                    res["wrong_official"] = True
            k += 1
        if st.current < 0:
            continue
        top = int(np.argmax(st.cscore))
        if tgt < 0 or st.current != last_cur:
            tgt, last_cur = st.current, st.current
        elif (top != tgt and st.cscore[top] >= COLOR_SWITCH
              and st.cscore[top] >= st.cscore[tgt] + COLOR_LEAD):
            tgt = top
        onehot = np.zeros(C)
        onehot[tgt] = 1.0
        d = onehot.copy() if d is None else d + COLOR_EASE * (onehot - d)
        if ft < T_ms:
            settled = (st.current == iA)
            continue
        t = ft - T_ms
        if tgt == iB and res["target"] is None:
            res["target"] = t
        if d[iB] >= FADE_START and res["fade10"] is None:
            res["fade10"] = t
        if d[iB] >= FADE_DONE and res["fade90"] is None:
            res["fade90"] = t
        if tgt not in (iA, iB):
            res["wrong_target"] = True
    res["ended_on_B"] = (st.current == iB)
    res["settled"] = settled
    return res


def load_raw(path, trim):
    df = pd.read_csv(path)
    return df[["ax", "ay", "az", "gx", "gy", "gz"]].to_numpy()[trim:-trim]


def pct(vals, q):
    vals = [v for v in vals if v is not None]
    return float(np.percentile(vals, q)) if vals else float("nan")


def fmt(x):
    return "   -  " if x != x else f"{x:6.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="+gravity+aug", help="name from CONFIGS in train.py")
    ap.add_argument("--pre", type=int, default=200, help="samples of A before the cut")
    ap.add_argument("--post", type=int, default=200, help="samples of B after the cut")
    ap.add_argument("--csv", default=None, help="save every trial to this CSV")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)
    sys.path.insert(0, os.path.join(root, "src", "train"))
    import train as T_

    cfg = {name: (groups, aug) for name, groups, aug in T_.CONFIGS}
    if args.recipe not in cfg:
        raise SystemExit(f"unknown recipe {args.recipe!r}; choose from {list(cfg)}")
    groups, use_aug = cfg[args.recipe]
    cols = T_.group_columns(groups)
    hz, win, stride = T_.SAMPLE_HZ, T_.WIN, T_.STRIDE
    p = dict(alpha=T_.SOFT_ALPHA, margin=T_.SOFT_MARGIN, min_score=T_.SOFT_MIN_SCORE,
             hold=T_.SOFT_HOLD, fast_score=T_.SOFT_FAST_SCORE if T_.SOFT_FAST_SCORE is not None else 9.0,
             fast_margin=T_.SOFT_FAST_MARGIN)

    print("Loading data and features ...")
    data = T_.load_data()
    F = np.vstack([d["F"] for d in data])
    Fa = np.concatenate([d["Faug"] for d in data])
    y = np.concatenate([[d["label"]] * len(d["F"]) for d in data])
    g = np.concatenate([[d["session"]] * len(d["F"]) for d in data])
    raw = {d["path"]: load_raw(d["path"], T_.TRIM) for d in data}

    trials = []
    for s in sorted(set(g)):
        te = g == s
        X, Y = T_._train_matrix(F[~te], Fa[~te], y[~te], cols, use_aug)
        clf = T_.make_model().fit(X, Y)
        classes = list(clf.classes_)
        files = {}
        for d in data:
            if d["session"] == s and d["label"] not in files:
                files[d["label"]] = raw[d["path"]]
        labels = [c for c in classes if c in files]
        print(f"session {s}: {len(labels)} classes, {len(labels) * (len(labels) - 1)} transitions")
        for A in labels:
            for B in labels:
                if A == B:
                    continue
                if len(files[A]) < args.pre or len(files[B]) < args.post:
                    continue
                stream = np.vstack([files[A][-args.pre:], files[B][:args.post]])
                cut = args.pre
                ends_all = np.arange(win - 1, len(stream))
                feats = np.array([T_.window_features(stream[e - win + 1:e + 1]) for e in ends_all])
                fracs_all = T_.vote_frac(clf, feats[:, cols])
                iA, iB = classes.index(A), classes.index(B)
                for off in range(stride):
                    idx = np.arange(off, len(ends_all), stride)
                    r = run_trial(fracs_all[idx], ends_all[idx], cut, iA, iB, hz, p)
                    r.update(session=s, A=A, B=B, offset=off)
                    trials.append(r)

    df = pd.DataFrame(trials)
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"saved {len(df)} trials to {args.csv}")

    ok = df[df["settled"]]
    print("\n" + "=" * 78)
    print(f"{len(df)} trials, {len(ok)} used (the model had settled on A before the cut)")
    print(f"recipe {args.recipe} | stride {stride} samples = {stride / hz * 1000:.0f} ms | "
          f"window {win} samples = {win / hz * 1000:.0f} ms")
    print(f"official switch reached B: {ok['official'].notna().mean():.0%} of trials")
    print(f"ended on B: {ok['ended_on_B'].mean():.0%} | wrong color target at some point: "
          f"{ok['wrong_target'].mean():.0%} | wrong official movement at some point: "
          f"{ok['wrong_official'].mean():.0%}")
    print("\nms after the movement starts (10th / median / 90th percentile, trials that got there)")
    for name, col in (("color target switches", "target"),
                      (f"color {FADE_START:.0%} of the way", "fade10"),
                      (f"color {FADE_DONE:.0%} of the way", "fade90"),
                      ("official switch", "official")):
        v = ok[col].dropna().tolist()
        print(f"  {name:<24}{fmt(pct(v, 10))}{fmt(pct(v, 50))}{fmt(pct(v, 90))}   (n={len(v)})")
    both = ok.dropna(subset=["target", "official"])
    if len(both):
        lead = (both["official"] - both["target"]).tolist()
        print(f"  color target leads official by {pct(lead, 50):.0f} ms (median); "
              f"{(both['official'] > both['target']).mean():.0%} of trials the target was earlier")

    print("\nper transition (median ms; reach = share of trials where official reached B)")
    print(f"  {'from':<12}{'to':<12}{'reach':>6}{'target':>8}{'fade10':>8}{'fade90':>8}{'official':>9}")
    rows = []
    for (A, B), grp in ok.groupby(["A", "B"]):
        rows.append((pct(grp["official"].dropna().tolist(), 50), A, B, grp))
    for _, A, B, grp in sorted(rows, key=lambda r: (r[0] != r[0], r[0])):
        print(f"  {A:<12}{B:<12}{grp['official'].notna().mean():>6.0%}"
              f"{fmt(pct(grp['target'].dropna().tolist(), 50)):>8}"
              f"{fmt(pct(grp['fade10'].dropna().tolist(), 50)):>8}"
              f"{fmt(pct(grp['fade90'].dropna().tolist(), 50)):>8}"
              f"{fmt(pct(grp['official'].dropna().tolist(), 50)):>9}")
    print("\nThese are splice-based best-case estimates, not measurements on the board.")


if __name__ == "__main__":
    main()