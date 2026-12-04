"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON {"snapshot_date": ..., "games": [...]} and writes
{"ranked": [...]} — up to 10 eligible games (visits < 25,000) most likely to
reach 100,000 visits within 30 days.

Approach: a logistic regression on growth / staying-power features of each
game's 14-day (sometimes shorter) daily-visits history — level, log-slope and
its square, up-fraction, last-day spike (with a quadratic term for the
inverted-U shape), favorites and session length, age, level-vs-needed pace,
launch indicators, recent-vs-prior ratio, fit quality (R^2) and pre-window
visits. Hard gates first (age < 90, spike < 8x median, no single-day log-jump
>= 1.2, last-day visits >= 10) remove one-day-spike traps that never break
out. Week type is read off established games (visits >= 25,000): in a
no-breakout week (few established games rising and negative drift) the
answer is the empty list; in a viral week (most established games rising)
up to 10 picks are emitted, otherwise 4, since the score denominator is
max(#picks, #breakouts).

Stdlib only, deterministic, no network, no randomness. Weights were fitted
offline on 12 practice weeks (logistic regression, L2=0.5) and shipped as
constants below; the log-slope is capped at 0.22/day (breakout rate peaks
there and falls for hotter growers — validated leave-one-week-out).

Usage: python3 main.py [case-id | input-path]
  INPUT_DIR / OUTPUT_DIR env vars override the default /input and /output.
  With no argument, the single *.in file in INPUT_DIR is processed.
"""

import json
import math
import os
import sys
from statistics import median

W = [0.4882, 0.4261, 0.3865, 0.8775, 0.0718, -0.6297, 0.4649, 0.1669,
     -0.3699, 0.8086, 0.2300, 0.0758, 0.0361, -0.0441, 0.3297, 0.2330, 0.6027]
MU = [4.7502, 0.0145, 0.0063, 0.4497, 0.2112, 0.4441, 0.0523, 1.3880,
      3.5728, -2.8976, 0.0224, 0.0955, 0.0743, 0.0051, 0.1315, 0.3657, 5.5961]
SD = [1.5602, 0.0783, 0.0110, 0.1480, 0.6321, 0.9913, 0.0293, 0.7675,
      1.5817, 1.0712, 0.1479, 0.2939, 0.6146, 0.0184, 0.4764, 0.3356, 3.6268]
B = -5.5777
# Log-slope is clipped at 0.22/day: breakout rate peaks for slopes in
# [0.20, 0.25) and falls off above it (over-hot growers flame out), so
# capping keeps a 0.3+/day grower from outranking steadier candidates.
# Validated leave-one-week-out: clip 0.21-0.23 is a flat plateau
# (LOO avg 0.669 vs 0.641 at the old 0.40 cap, 7/12 vs 6/12 at bar 0.6).
SLOPE_CAP = 0.22


def features(g):
    # Negative daily counts (should not occur) are clamped to 0 so log1p
    # can never fail on a malformed snapshot; on clean data this is a no-op.
    d = [v if v > 0 else 0 for v in g["daily_visits"]]
    first = next((i for i, v in enumerate(d) if v > 0), None)
    act = d[first:] if first is not None else []
    na = len(act)
    last = d[-1] if d else 0
    lvl = sum(act[-3:]) / min(3, na) if na else 0.0
    if na >= 4:
        ly = [math.log1p(v) for v in act]
        mx = (na - 1) / 2
        my = sum(ly) / na
        sxx = sum((x - mx) ** 2 for x in range(na))
        slope = (sum((x - mx) * (y - my) for x, y in enumerate(ly)) / sxx
                 if sxx else 0.0)
        sst = sum((y - my) ** 2 for y in ly)
        sse = sum((y - (my + slope * (x - mx))) ** 2 for x, y in enumerate(ly))
        r2 = 1 - sse / sst if sst > 0 else 0.0
        steps = [ly[i + 1] - ly[i] for i in range(na - 1)]
        up = sum(1 for s in steps if s > 0.02) / len(steps)
        jump = max(steps) if steps else 0.0
    else:
        slope, r2, up, jump = 0.0, 0.0, 0.5, 0.0
    med = median(act) if act else 0
    spike_any = max(act) / med if med > 0 else 0.0
    spike_last = 2.0
    if na >= 4:
        mp = median(act[:-1])
        spike_last = last / mp if mp > 0 else 99.0
    prior = (sum(act[:-3]) / max(len(act) - 3, 1) if na > 3
             else (sum(act) / na if na else 0.0))
    rec = lvl / prior if prior > 0 else (9.9 if lvl > 0 else 0.0)
    visits = g["visits"]
    fav = g.get("favorites", 0) / visits if visits > 0 else 0.0
    need = (100000 - visits) / 30.0
    pre = visits - sum(d)
    young = 1.0 if na <= 3 else 0.0
    sl = min(max(slope, -0.2), SLOPE_CAP)
    sp = math.log(min(max(spike_last, 0.5), 10.0))
    ln = min(max(lvl / need, 0.02), 2.0) if need > 0 else 2.0
    f = min(fav, 0.15)
    s = min(g.get("avg_session_min", 0), 40) / 10.0
    x = [math.log1p(lvl), sl, sl * sl, up, sp, sp * sp, f, s,
         math.log(max(g["days_since_release"], 1)), math.log(ln),
         1.0 if na == 1 else 0.0, young,
         math.log(min(max(rec, 0.2), 9.9)),
         f * young, s * young, r2, math.log1p(max(pre, 0))]
    gate = (g["days_since_release"] < 90 and spike_any < 8
            and jump < 1.2 and last >= 10)
    return x, gate


def resolve_paths():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if "/" in arg or arg.endswith(".in"):
            inp = arg
            stem = os.path.basename(arg)
            stem = stem[:-3] if stem.endswith(".in") else stem
            return inp, os.path.join(out_dir, stem + ".out")
        return (os.path.join(in_dir, arg + ".in"),
                os.path.join(out_dir, arg + ".out"))
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        raise SystemExit(f"no .in file found in {in_dir}")
    return (os.path.join(in_dir, names[0]),
            os.path.join(out_dir, names[0][:-3] + ".out"))


def main():
    inp, outp = resolve_paths()
    with open(inp) as fh:
        snap = json.load(fh)
    games = snap["games"]
    est = [g for g in games if g["visits"] >= 25000]
    if est:
        rising = sum(1 for g in est
                     if sum(g["daily_visits"][-3:]) / 3
                     > sum(g["daily_visits"][:3]) / 3)
        frac = rising / len(est)
        f3 = sum(sum(g["daily_visits"][:3]) for g in est)
        l3 = sum(sum(g["daily_visits"][-3:]) for g in est)
        drift = (l3 - f3) / f3 if f3 > 0 else 0.0
    else:
        frac, drift = 0.5, 0.0
    if frac < 0.22 and drift < -0.07:
        ranked = []
    else:
        scored = []
        for g in games:
            if g["visits"] >= 25000:
                continue
            x, gate = features(g)
            if not gate:
                continue
            # Rank by the raw logit z, not the sigmoid p: the sigmoid is
            # monotonic so the order is the same, but p ties at the clip
            # for |z| >= 30 while z keeps strong candidates distinct.
            z = B + sum(w * (v - m) / s
                        for w, v, m, s in zip(W, x, MU, SD))
            scored.append((z, g["id"]))
        scored.sort(key=lambda t: (-t[0], t[1]))
        k = 10 if frac >= 0.70 else 4
        ranked = [gid for _, gid in scored[:k]]
    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    with open(outp, "w") as fh:
        json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
