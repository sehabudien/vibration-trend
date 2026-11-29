"""Vibration Trend Classification and Onset Estimation.

make.fun bounty: u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
Reads a UTF-8 JSON line from a .in file in MAKEFUN_INPUT_DIR (default /input)
and writes a UTF-8 JSON line to the matching .out file in MAKEFUN_OUTPUT_DIR
(default /output), same stem.

Input:  {"timestamps": [...], "values": [...]}  (4..30000 elements)
Output: {"label": <one of the five labels>, "onset_time": <number|null>}

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.

Method (robust change-point analysis, no memorised answers):
  1. Floor detection: inactive periods log near-zero "floor" readings. The
     largest multiplicative gap in the sorted values below the 75th
     percentile (gap > 5x, lower cluster < 60% of readings, lower max <
     0.3x the upper median) marks the floor; those readings are excluded
     from level work but kept as timestamps for the span rules.
  2. A median filter (window 3) kills isolated sensor glitches. The
     smoothed series is summarised into ~50 equal-count time bins; the
     noise scale sigma is the MAD of the bin first-differences.
  3. Spike test first: the binned peak must exceed the pre-peak median by
     more than max(5*sigma, 0.4*pre) and a contiguous run of smoothed
     readings above pre + 0.25*elevation must cover >= 3 readings and
     >= 2 days, and the series must recover toward the pre level
     afterwards (late median near pre, peak clearly above late).
  4. Level-change split scan on the bin medians: the split with the largest
     relative level shift among splits with t-score > 4, with an
     autocorrelation-aware significance adjustment (lag-1 rho inflates the
     standard error). A shift is only real if it exceeds 1.5x the IQR of
     the pre-split bins (correlated-noise wander revisits its own levels)
     and is at least 15% of the pre level.
  5. Rise vs step: Theil-Sen slope over the post-split bins, the late/early
     post ratio, and a model comparison (flat-then-linear SSE vs two-level
     SSE on the bins). Any of the three saying "rise" makes it a rise.
  6. Onset: for a step, an adaptive-fraction threshold crossing (midpoint
     when the step is noisy relative to its height, early crossing when it
     is clean) with a sustained check (median of the next 5 readings above
     the threshold). For a spike, a low-threshold crossing at the start of
     the elevation. For a rise, the mean of (a) the mean of an L1
     flat-then-linear kink fit and a small-threshold crossing, and (b) a
     back-extrapolation of a line fitted to the early clearly-rising
     portion. All crossings are interpolated between adjacent readings.
  7. Confirmation validation (rules A/B/C and the brief's confirmation
     rules): a change needs >= 15 active readings spanning >= 14 days,
     >= 6 readings spanning >= 10 days before the onset, and >= 7 readings
     spanning >= 14 days at/after the onset; otherwise insufficient_data.
     Rule C (a clear upward departure only at the very end, 2-5 elevated
     tail readings, tail span < 7 days) is caught by the same validation:
     such a late onset leaves too few post-onset readings / too short a
     post-onset span.

Python 3.13, standard library only. Fast: the segmented fits run on at most
400 subsampled points, everything else is linear in the series length, so a
30000-reading case runs in well under the 1.2 s cap.
"""

import json
import math
import os
import statistics
import sys


# ---------------------------------------------------------------- helpers

def _median(a):
    return statistics.median(a)


def _quantile(a, q):
    s = sorted(a)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _mad_sigma(a):
    if not a:
        return 0.0
    m = _median(a)
    return 1.4826 * _median([abs(x - m) for x in a])


def _floor_mask(v):
    """True where a reading is an inactive-period floor reading."""
    n = len(v)
    sv = sorted(v)
    best_gap, best_idx = 1.0, -1
    lim = int(0.75 * n)
    for i in range(max(1, lim - 1)):
        lo, hi = sv[i], sv[i + 1]
        if lo <= 0:
            continue
        g = hi / lo
        if g > best_gap:
            best_gap, best_idx = g, i
    if best_idx < 0 or best_gap <= 5.0:
        return [False] * n
    cut = sv[best_idx]
    upper = [x for x in v if x > cut]
    if not upper or (best_idx + 1) > 0.60 * n:
        return [False] * n
    if cut >= 0.3 * _median(upper):
        return [False] * n
    return [x <= cut for x in v]


def _medfilt3(a):
    return [_median(a[max(0, i - 1):i + 2]) for i in range(len(a))]


def _make_bins(at, s, nb=50):
    n = len(s)
    nb = max(1, min(nb, n))
    bt, bm = [], []
    for b in range(nb):
        lo = b * n // nb
        hi = (b + 1) * n // nb
        if hi <= lo:
            continue
        bt.append(_median(at[lo:hi]))
        bm.append(_median(s[lo:hi]))
    return bt, bm


def _theil_sen(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return _median(slopes) if slopes else 0.0


def _subsample(at, s, cap=400):
    """Evenly subsample to at most `cap` points (for the O(n^2) kink fits)."""
    n = len(s)
    if n <= cap:
        return at, s
    step = n / cap
    idx = [int(i * step) for i in range(cap)]
    return [at[i] for i in idx], [s[i] for i in idx]


# ---------------------------------------------------------------- onset helpers

def _crossing_mid(at, s, thr, t_center, span):
    """First sustained threshold crossing near t_center, interpolated."""
    W = max(7.0, 0.2 * span)
    lo_t, hi_t = t_center - W, t_center + W
    for i in range(len(s)):
        if not (lo_t <= at[i] <= hi_t):
            continue
        if s[i] > thr:
            nxt = s[i:i + 5]
            if nxt and _median(nxt) > thr:
                return _interp_cross(at, s, i, thr)
    for i in range(len(s)):
        if s[i] > thr:
            nxt = s[i:i + 5]
            if nxt and _median(nxt) > thr:
                return _interp_cross(at, s, i, thr)
    return at[-1]


def _interp_cross(at, s, i, thr):
    if i == 0:
        return at[0]
    t0, t1 = at[i - 1], at[i]
    v0, v1 = s[i - 1], s[i]
    if v1 == v0:
        return t1
    frac = min(1.0, max(0.0, (thr - v0) / (v1 - v0)))
    return t0 + frac * (t1 - t0)


def _seg_fit(at, s, L0, space):
    """Flat-then-linear kink fit; returns the kink time (L2 or L1 cost)."""
    n = len(s)
    if space == "log":
        y = [math.log(max(x, 1e-12)) for x in s]
        l0 = math.log(max(L0, 1e-12))
    else:
        y = list(s)
        l0 = L0
    best = None
    for ki in range(3, n - 3):
        num = den = 0.0
        for j in range(ki, n):
            dt = at[j] - at[ki]
            num += dt * (y[j] - l0)
            den += dt * dt
        slope = num / den if den > 0 else 0.0
        if slope <= 0:
            continue
        cost = 0.0
        for j in range(n):
            pred = l0 if j < ki else l0 + slope * (at[j] - at[ki])
            r = y[j] - pred
            cost += abs(r) if space == "l1" else r * r
        if best is None or cost < best[0]:
            best = (cost, ki)
    return at[best[1]] if best else None


def _seg_sse_bins(bt, bm, L0):
    """Best flat-then-linear fit SSE on the binned series (L2)."""
    nb = len(bm)
    best = None
    for ki in range(3, nb - 3):
        num = den = 0.0
        for j in range(ki, nb):
            dt = bt[j] - bt[ki]
            num += dt * (bm[j] - L0)
            den += dt * dt
        slope = num / den if den > 0 else 0.0
        if slope <= 0:
            continue
        cost = 0.0
        for j in range(nb):
            pred = L0 if j < ki else L0 + slope * (bt[j] - bt[ki])
            cost += (bm[j] - pred) ** 2
        if best is None or cost < best:
            best = cost
    return best if best is not None else float("inf")


def _backextrap(at, s, L0, sig, v_thr):
    """Line fitted to the early clearly-rising portion, extrapolated to L0."""
    n = len(s)
    lo = L0 + max(2.0 * sig, 0.05 * (max(s) - L0))
    hi = L0 + 0.4 * (max(s) - L0)
    pts = [(at[i], s[i]) for i in range(n) if lo <= s[i] <= hi]
    if len(pts) >= 4:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        num = sum((p[0] - mx) * (p[1] - my) for p in pts)
        den = sum((p[0] - mx) ** 2 for p in pts)
        slope = num / den if den > 0 else 0.0
        if slope > 0:
            return mx + (L0 - my) / slope
    return v_thr


def _onset_kink(at, s, L0, sig, span):
    """Rise onset: mean of (L1 kink + small-threshold crossing)/2 and the
    early-rise back-extrapolation. Fits run on a subsample for speed."""
    n = len(s)
    thr_small = L0 + max(2.0 * sig, 0.05 * (max(s) - L0))
    v_thr = _crossing_mid(at, s, thr_small, at[n // 2], span)
    sub_t, sub_s = _subsample(at, s)
    v_l1 = _seg_fit(sub_t, sub_s, L0, "l1")
    if v_l1 is not None:
        v_l1thr = (v_l1 + v_thr) / 2.0
    else:
        v_l1thr = v_thr
    v_be = _backextrap(at, s, L0, sig, v_thr)
    return (v_l1thr + v_be) / 2.0


def _validate(at, onset):
    """Confirmation rules: enough readings and span overall, before and
    after the onset (covers rules A/B/C and the ambiguous zone)."""
    pre = [x for x in at if x < onset]
    post = [x for x in at if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if len(at) < 15 or at[-1] - at[0] < 14:
        return False
    if pre[-1] - pre[0] < 10:
        return False
    if post[-1] - post[0] < 14:
        return False
    return True


# ---------------------------------------------------------------- classifier

def classify(t, v):
    """Return (label, onset_time) for one series."""
    fl = _floor_mask(v)
    at = [t[i] for i in range(len(t)) if not fl[i]]
    av = [v[i] for i in range(len(t)) if not fl[i]]
    n = len(av)
    if n == 0:
        return "insufficient_data", None
    span = at[-1] - at[0]
    if n < 15 or span < 14:
        return "insufficient_data", None
    s = _medfilt3(av)
    bt, bm = _make_bins(at, s)
    nb = len(bm)
    diffs = [bm[i + 1] - bm[i] for i in range(nb - 1)]
    sig = max(_mad_sigma(diffs), 0.005 * _median(bm))

    # ---- spike test first ----
    pk = max(range(nb), key=lambda i: bm[i])
    peak = bm[pk]
    t_peak = bt[pk]
    pre_bins = bm[:max(1, pk - 1)]
    pre_med = _median(pre_bins)
    pre_p75 = _quantile(pre_bins, 0.75)
    late_med = _median(bm[-max(2, nb // 4):])
    elev = peak - pre_med
    if elev > max(5 * sig, 0.4 * pre_med):
        run_thr = pre_med + 0.25 * elev
        above = [i for i in range(n) if s[i] > run_thr]
        if above:
            j0 = min(above, key=lambda i: abs(at[i] - t_peak))
            lo = j0
            while lo - 1 >= 0 and s[lo - 1] > run_thr:
                lo -= 1
            hi = j0
            while hi + 1 < n and s[hi + 1] > run_thr:
                hi += 1
            run = list(range(lo, hi + 1))
            gaps = [at[i + 1] - at[i] for i in range(n - 1)]
            cov = (at[run[-1]] - at[run[0]] + _median(gaps)) if gaps else 0.0
            if len(run) >= 3 and cov >= 2.0:
                recovered = late_med < pre_p75 + 0.30 * (peak - pre_p75)
                clearly_above_late = peak > late_med * 1.25
                if recovered and clearly_above_late:
                    thr = pre_med + 0.25 * (peak - pre_med)
                    onset = _crossing_mid(at, s, thr, t_peak, span)
                    onset = min(max(onset, at[0]), at[-1])
                    if _validate(at, onset):
                        return "spike_recovery", onset
                    return "insufficient_data", None

    # ---- level-change split scan ----
    pre = [0.0]
    for x in bm:
        pre.append(pre[-1] + x)
    cands = []
    for k in range(2, nb - 3):
        m1 = pre[k] / k
        m2 = (pre[nb] - pre[k]) / (nb - k)
        if m1 <= 0:
            continue
        rel = abs(m2 - m1) / m1
        score = abs(m2 - m1) / (sig * math.sqrt(1.0 / k + 1.0 / (nb - k)) + 1e-12)
        cands.append((score, k, m1, m2, rel))
    sig_cands = [c for c in cands if c[0] > 4.0]
    if not sig_cands:
        return "no_change", None

    def adj_score(c):
        score, k, m1, m2, rel = c
        res = [(bm[i] - m1) if i < k else (bm[i] - m2) for i in range(nb)]
        mr = sum(res) / nb
        num = sum((res[i] - mr) * (res[i + 1] - mr) for i in range(nb - 1))
        den = sum((x - mr) ** 2 for x in res)
        rho = num / den if den > 0 else 0.0
        rho = max(0.0, min(0.9, rho))
        infl = math.sqrt((1 + rho) / (1 - rho)) if rho < 0.9 else 3.0
        return score / infl

    adj = [(adj_score(c), c) for c in sig_cands]
    adj = [(a, c) for a, c in adj if a > 4.0]
    if not adj:
        return "no_change", None
    score, k, m1, m2, rel = max(adj, key=lambda ac: ac[1][4])[1]
    if rel < 0.15:
        return "no_change", None
    # Confirmation rule (pre-onset group): a change whose pre group has
    # fewer than 6 readings or spans under 10 days cannot be confirmed, so
    # it is insufficient_data -- not no_change. This must run before the
    # wander guard, whose IQR is meaningless on a tiny pre group.
    pre_times = [x for x in at if x < bt[k]]
    if len(pre_times) < 6 or pre_times[-1] - pre_times[0] < 10:
        return "insufficient_data", None
    # wander guard: the shift must exceed the baseline's own IQR, else the
    # series is just correlated-noise wander revisiting its own levels.
    pre_bins = bm[:k]
    iqr_pre = _quantile(pre_bins, 0.75) - _quantile(pre_bins, 0.25)
    if abs(m2 - m1) <= 1.5 * iqr_pre:
        return "no_change", None

    post = bm[k:]
    skip = max(1, len(post) // 10)
    early = _median(post[skip:skip + max(2, len(post) // 3)]) if len(post) > skip + 1 else _median(post)
    late = _median(post[-max(2, len(post) // 3):])
    pre_level = _median(bm[:k])
    px = bt[k + skip:]
    py = bm[k + skip:]
    slope = _theil_sen(px, py) if len(px) >= 3 else 0.0
    post_span = px[-1] - px[0] if len(px) >= 2 else 0.0
    rise_slope = slope * post_span > 0.30 * max(late - pre_level, 0.0) and slope > 0
    rise_ratio = early > 0 and late > early * 1.3 and (late - early) > 3 * sig
    sse_step = sum((bm[i] - m1) ** 2 for i in range(k)) + sum((bm[i] - m2) ** 2 for i in range(k, nb))
    sse_rise = _seg_sse_bins(bt, bm, pre_level)
    rise_sse = sse_rise < 0.75 * sse_step
    if rise_slope or rise_ratio or rise_sse:
        onset = _onset_kink(at, s, pre_level, sig, span)
        onset = min(max(onset, at[0]), at[-1])
        if _validate(at, onset):
            return "sustained_rise", onset
        return "insufficient_data", None
    # step onset: adaptive fraction of the step height (transition START).
    # Noisy small steps need the midpoint (a low threshold fires on noise
    # clusters); clean large steps / ramps need an early crossing.
    elev_step = late - pre_level
    frac = min(0.5, max(0.12, 10.0 * sig / max(elev_step, 1e-12)))
    thr = pre_level + max(2.5 * sig, frac * elev_step)
    onset = _crossing_mid(at, s, thr, bt[k], span)
    onset = min(max(onset, at[0]), at[-1])
    if _validate(at, onset):
        return "step_stable", onset
    return "insufficient_data", None


# ---------------------------------------------------------------- I/O

def _process_file(in_path, out_path):
    """Read one .in file, classify it, write the .out file."""
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "insufficient_data", None
    if onset is not None:
        onset = min(max(float(onset), t[0]), t[-1])
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            _process_file(in_path, out_path)
        except Exception:
            # Never crash the whole run for one bad case: emit the safe
            # fallback so the case is scored as insufficient_data.
            try:
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"label": "insufficient_data",
                                        "onset_time": None}) + "\n")
            except Exception:
                pass


if __name__ == "__main__":
    main()
