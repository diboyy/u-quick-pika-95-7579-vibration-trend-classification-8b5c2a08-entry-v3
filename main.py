"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line {"timestamps","values"} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label","onset_time"} per matching .out file in MAKEFUN_OUTPUT_DIR
(default /output). Python 3.13, standard library only, deterministic.

Method (all in log10 amplitude space, active readings only):
 1. Split off low inactive "floor" readings at the largest log gap.
 2. Rules A/B: <15 active readings or active span <14 d -> insufficient.
 3. Bin active readings (median per bin), then fit segment models by
    weighted least squares: one split (step), two splits (spike:
    baseline / elevated / recovered), and a flat-then-linear kink
    (sustained rise). A departure must clear an absolute level
    threshold, improve the fit, and pass shape guards.
 4. A departure that cannot be confirmed (too few pre/post readings
    or too short a span) -> insufficient_data (rule C / ambiguous
    zone), unless it is a return to an earlier regime or a decaying
    restart transient, which are no_change.
 5. Onset = midpoint of the adjacent active readings bracketing the
    fitted change, refined by walking back to the first sustained
    elevated reading.
"""
import json
import math
import os

THR = 0.075        # min real level change, dex (~19%)
GAP_MIN = 0.12     # min log gap for the floor split, dex
GLITCH_DEX = 0.35  # isolated-reading deviation vs neighbours, dex


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def wmed(pairs):
    """Weighted median of [(value, weight), ...]."""
    tot = sum(w for _, w in pairs)
    if tot <= 0:
        return 0.0
    acc = 0.0
    for v, w in sorted(pairs):
        acc += w
        if acc >= 0.5 * tot:
            return v
    return pairs[-1][0]


def solve(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    lv = [math.log10(x) if x > 0 else -12.0 for x in v]

    # ---- 1. floor split: largest log gap in sorted values ------------
    order = sorted(range(n), key=lambda i: lv[i])
    sv = [lv[i] for i in order]
    best = None  # (gap, threshold)
    for j in range(len(sv) - 1):
        g = sv[j + 1] - sv[j]
        lo_n, hi_n = j + 1, len(sv) - j - 1
        if g < GAP_MIN or lo_n < 2 or hi_n < 5:
            continue
        if sv[j] - sv[0] > 1.2:
            continue
        if best is None or g > best[0]:
            best = (g, 0.5 * (sv[j] + sv[j + 1]))
    if best is not None:
        thr = best[1]
        lo = [i for i in range(n) if lv[i] <= thr]
        act = [i for i in range(n) if lv[i] > thr]
        # Validate the split: a big step with no floor readings looks
        # exactly like a floor split (low early block, high late
        # block). Do NOT split only when the lower group is a pure
        # prefix (all of it before all of the upper group), its level
        # is within 8x of the upper level (a floor is far lower), the
        # upper group spans >= 14 days, and the lower group was
        # sampled about as densely as the upper one (inactive floor
        # readings are sparse). In every other arrangement the lower
        # group is floor: interior blocks, interleaved readings,
        # a short upper tail, or a tiny lower group.
        lo_t0, lo_t1 = t[lo[0]], t[lo[-1]]
        up_t0, up_t1 = t[act[0]], t[act[-1]]
        is_prefix = lo_t1 <= up_t0
        ratio = 10 ** (med([lv[i] for i in lo])
                       - med([lv[i] for i in act]))
        lo_den = len(lo) / max(lo_t1 - lo_t0, 1.0)
        up_den = len(act) / max(up_t1 - up_t0, 1.0)
        if is_prefix and ratio >= 0.12 and (up_t1 - up_t0) >= 14.0 \
                and lo_den >= 0.7 * up_den:
            act = list(range(n))
    else:
        act = list(range(n))
    if not act:
        return "insufficient_data", None
    ta = [t[i] for i in act]
    la = [lv[i] for i in act]
    na = len(ta)

    # ---- 2. rules A / B ----------------------------------------------
    if na < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- glitches: isolated deviation from neighbour median ---------
    glitch = [False] * na
    for i in range(na):
        nb = [la[j] for j in (i - 2, i - 1, i + 1, i + 2)
              if 0 <= j < na]
        if nb and abs(la[i] - med(nb)) > GLITCH_DEX:
            glitch[i] = True
    lc = [med([la[j] for j in (i - 2, i - 1, i + 1, i + 2)
               if 0 <= j < na]) if glitch[i] else la[i]
          for i in range(na)]
    l_early = med(lc[:8])

    # ---- 3. bins ------------------------------------------------------
    span = ta[-1] - ta[0]
    w = min(30.0, max(0.25, span / 150.0))
    bins = {}
    for i in range(na):
        k = int((ta[i] - ta[0]) // w)
        bins.setdefault(k, []).append(i)
    keys = sorted(bins)
    bt, bt0, bt1, bv, bw = [], [], [], [], []
    for k in keys:
        idx = bins[k]
        bt.append(sum(ta[i] for i in idx) / len(idx))
        bt0.append(min(ta[i] for i in idx))
        bt1.append(max(ta[i] for i in idx))
        bv.append(med([lc[i] for i in idx]))
        bw.append(float(len(idx)))
    B = len(bt)
    if B < 6:
        return "no_change", None

    # smoothed bin levels: median of bin values within +-4 days
    sb = []
    for i in range(B):
        near = [bv[j] for j in range(B) if abs(bt[j] - bt[i]) <= 4.0]
        if len(near) < 3:
            lo = max(0, i - 2)
            hi = min(B, i + 3)
            near = [bv[j] for j in range(lo, hi)]
        sb.append(med(near))

    # prefix sums: weights, w*y, w*y^2, w*tt, w*tt^2, w*tt*y (tt rel.)
    trel = [x - bt[0] for x in bt]
    P0, P1, P2, Q1, Q2, Q3 = [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]
    for i in range(B):
        P0.append(P0[-1] + bw[i])
        P1.append(P1[-1] + bw[i] * bv[i])
        P2.append(P2[-1] + bw[i] * bv[i] * bv[i])
        Q1.append(Q1[-1] + bw[i] * trel[i])
        Q2.append(Q2[-1] + bw[i] * trel[i] * trel[i])
        Q3.append(Q3[-1] + bw[i] * trel[i] * bv[i])

    def seg_cost(i, j):
        wgt = P0[j] - P0[i]
        if wgt <= 0:
            return 0.0
        s1 = P1[j] - P1[i]
        s2 = P2[j] - P2[i]
        c = s2 - s1 * s1 / wgt
        return c if c > 0.0 else 0.0

    def seg_mean(i, j):
        wgt = P0[j] - P0[i]
        return (P1[j] - P1[i]) / wgt if wgt > 0 else 0.0

    def seg_n(i, j):
        return int(P0[j] - P0[i])

    C0 = seg_cost(0, B)

    def valid1(s, strict):
        if s < 2 or B - s < 1:
            return False
        if seg_n(0, s) < (6 if strict else 3):
            return False
        if seg_n(s, B) < (7 if strict else 2):
            return False
        if strict:
            if bt1[s - 1] - bt0[0] < 10.0:
                return False
            if bt1[B - 1] - bt0[s] < 14.0:
                return False
        return True

    # ---- best one-split (step), strict and unconstrained -------------
    def best_split(strict):
        best = None
        for s in range(B):
            if not valid1(s, strict):
                continue
            c = seg_cost(0, s) + seg_cost(s, B)
            if best is None or c < best[0]:
                best = (c, s)
        return best

    s1 = best_split(True)
    s1u = best_split(False)

    # ---- best two-split (spike), strict and unconstrained ------------
    def best_spike(strict):
        best = None
        for a in range(B):
            if seg_n(0, a) < (6 if strict else 3) or a < 2:
                continue
            if strict and bt1[a - 1] - bt0[0] < 10.0:
                continue
            for b in range(a + 1, B):
                if seg_n(a, b) < (3 if strict else 2) \
                        or seg_n(b, B) < (3 if strict else 1):
                    continue
                if seg_n(a, B) < (7 if strict else 2):
                    continue
                if strict:
                    if bt1[b - 1] - bt0[a] < 2.0:
                        continue
                    if bt1[B - 1] - bt0[a] < 14.0:
                        continue
                l1, l2, l3 = seg_mean(0, a), seg_mean(a, b), seg_mean(b, B)
                if l2 - l1 <= THR or l2 - l3 <= 0.05:
                    continue
                if l3 - l1 >= 0.5 * (l2 - l1):
                    continue
                c = seg_cost(0, a) + seg_cost(a, b) + seg_cost(b, B)
                if best is None or c < best[0]:
                    best = (c, a, b, l1, l2, l3)
        return best

    sp = best_spike(True)
    spu = best_spike(False)

    # ---- kink (flat then linear rise), strict -------------------------
    def kink_cost(s):
        # pre: flat mean; post: least squares line in trel
        cpre = seg_cost(0, s)
        wgt = P0[B] - P0[s]
        if wgt <= 0:
            return None
        u = trel[s]
        st = (Q1[B] - Q1[s]) - u * wgt
        stt = (Q2[B] - Q2[s]) - 2 * u * (Q1[B] - Q1[s]) + u * u * wgt
        sty = (Q3[B] - Q3[s]) - u * (P1[B] - P1[s])
        sy = P1[B] - P1[s]
        syy = P2[B] - P2[s]
        den = wgt * stt - st * st
        if den <= 1e-12:
            b = 0.0
        else:
            b = (wgt * sty - st * sy) / den
        if b < 0:
            b = 0.0
        a = (sy - b * st) / wgt
        cpost = syy - 2 * a * sy - 2 * b * sty + a * a * wgt \
            + 2 * a * b * st + b * b * stt
        return (cpre + (cpost if cpost > 0 else 0.0), b)

    kink = None
    for s in range(B):
        if not valid1(s, True):
            continue
        r = kink_cost(s)
        if r is None:
            continue
        c, b = r
        if kink is None or c < kink[0]:
            kink = (c, s, b)

    # ---- onset refinement on raw active readings ---------------------
    def refine(tau, lpre):
        k = na
        for i in range(na):
            if ta[i] >= tau:
                k = i
                break
        if k >= na:
            k = na - 1
        k0 = k
        steps = 0
        while k - 1 >= 0 and steps < 5:
            if ta[k0] - ta[k - 1] > 7.0:
                break
            prev = la[k - 1]
            nxt = [la[j] for j in range(k - 1, min(na, k + 3))]
            if prev > lpre + 0.10 and med(nxt) > lpre + 0.05:
                k -= 1
                steps += 1
            else:
                break
        if k <= 0:
            return ta[0], 0
        return 0.5 * (ta[k - 1] + ta[k]), k

    def breakout_onset(tau0, lpre):
        """Onset for a rise. The kink fit alone dates a rise too early
        when cycles / recurring levels precede it, because a line can
        absorb a flat in-range plateau. If the pre-change smoothed
        range is narrow the kink time is trustworthy and is used. If
        it is wide (blocks present), the onset is the first bin where
        the smoothed level breaks out of the pre-change range for
        good, where the range is read over tau0 + 14 days so a
        recurring high block just before the rise is included; then
        walk back to the first sustained elevated reading."""
        pre_sb = [sb[i] for i in range(B) if bt[i] < tau0]
        if len(pre_sb) >= 3:
            r0 = sorted(pre_sb)[int(0.9 * (len(pre_sb) - 1))]
            lbl = med(pre_sb)
        else:
            r0, lbl = lpre, lpre
        # Early baseline: median smoothed level over the first 10
        # days. The narrow test compares the pre-change range top
        # against the early baseline, not the pre-change median:
        # a smooth gradual rise inflates the median, so the median
        # test wrongly calls a two-stage rise "narrow" and trusts
        # a kink time that sits in the middle of the rise.
        early = [sb[i] for i in range(B) if bt[i] < ta[0] + 10.0]
        lbl_e = med(early) if len(early) >= 3 else lbl
        if r0 - lbl_e <= 0.03:
            return refine(tau0, lpre)
        ext_sb = [sb[i] for i in range(B) if bt[i] < tau0 + 14.0]
        # 80th percentile, not 90th: the extended window contains
        # rise bins too, and the 90th percentile sits inside the
        # rise when the kink is late (onset dates 6+ days late).
        r = sorted(ext_sb)[int(0.8 * (len(ext_sb) - 1))] \
            if ext_sb else r0
        thr_bo = r + 0.02
        start = 0
        for i in range(B):
            if bt[i] >= tau0 - 3.0:
                start = i
                break
        i0 = None
        for i in range(start, B):
            if sb[i] > thr_bo and med(sb[i:min(B, i + 4)]) > thr_bo:
                i0 = i
                break
        if i0 is None or bt[i0] - tau0 > 25.0:
            return refine(tau0, lpre)
        # Walk back along the smoothed level from the breakout bin
        # in two phases. Phase 1 stays above the breakout threshold
        # (the steep part of the rise). Phase 2, from the first bin
        # below the threshold, keeps walking only while the level
        # is still climbing over the last 7 days and stays above the
        # early baseline. A recurring high block fails phase 2: over
        # 7 days it is flat (its jump is behind it), while a gentle
        # rise keeps climbing. Walk at most 35 days back.
        j = i0
        while j - 1 >= 0 and sb[j - 1] > thr_bo:
            j -= 1
        while j - 1 >= 0 and bt[i0] - bt[j - 1] <= 35.0:
            if sb[j - 1] <= lbl_e + 0.03:
                break
            # Drop-rate test: walking back, the level must fall
            # gradually (a gentle rise). A sudden drop is either a
            # slope change (two-stage rise: the level below the
            # drop is still climbing) or a recurring block boundary
            # (the level below is flat). Compare against the median
            # of the next 3 bins so one noisy bin cannot stop the
            # walk; allow a small slope (0.012 dex/day) plus a noise
            # allowance.
            ref = med(sb[j:min(B, j + 3)])
            drop = ref - sb[j - 1]
            step = bt[j] - bt[j - 1]
            if drop <= 0.012 * step + 0.01:
                j -= 1
                continue
            below = [sb[m] for m in range(j)
                     if bt[j - 1] - bt[m] <= 7.0]
            if len(below) >= 4 \
                    and med(below[-2:]) - med(below[:2]) > 0.018:
                j -= 1
                continue
            break
        return refine(bt0[j], lbl_e)
        return 0.5 * (ta[k - 1] + ta[k]), k

    def gates(k, lpre=None, is_spike=False):
        if k <= 0:
            return False
        pre_n = k
        pre_span = ta[k - 1] - ta[0]
        post = [i for i in range(k, na) if not glitch[i]]
        post_n = len(post)
        post_span = ta[-1] - ta[k] if post else 0.0
        if pre_n < 6 or pre_span < 10.0 \
                or post_n < 7 or post_span < 14.0:
            return False
        if is_spike or lpre is None:
            return True
        # step/rise: the readings that actually carry the departure
        # must themselves confirm it, otherwise a kink fitted
        # 10-14 days before a short tail step passes the gates on
        # pre-departure baseline readings.
        elev = [i for i in post if la[i] > lpre + THR]
        return len(elev) >= 6 and ta[elev[-1]] - ta[elev[0]] >= 10.0

    def seg2_elev_frac(a, b, l1):
        """Fraction of the elevated segment's bins that sit above the
        pre level. A genuine spike elevates most of its bins; two
        isolated high noise readings with baseline between them
        do not."""
        vals = [bv[i] for i in range(a, b)]
        if not vals:
            return 1.0
        elev = [v for v in vals if v > l1 + 0.05]
        return len(elev) / len(vals)

    def tail_is_benign(k, lpre):
        """Return True if the tail departure is a return to an earlier
        regime or a decaying restart transient (both -> no_change)."""
        post = [la[i] for i in range(k, na) if not glitch[i]]
        if not post:
            return True
        if abs(med(post[:6]) - l_early) < 0.07 \
                and med(post[:6]) - lpre > THR:
            return True
        elev = [x for x in post if x > lpre + THR]
        if elev:
            first = med(elev[:2])
            last = med(elev[-2:])
            if first - last > 0.08:
                return True
        if post[-1] < lpre + 0.05 and elev and len(elev) <= 5:
            return True
        return False

    # ---- shape classification -----------------------------------------
    # spike
    if sp is not None:
        c3, a, b, l1, l2, l3 = sp
        # decay check: elevated block must not decay away (transient)
        seg2_vals = [bv[i] for i in range(a, b)]
        decaying = False
        if len(seg2_vals) >= 2:
            first = seg2_vals[0]
            last = seg2_vals[-1]
            mx = max(seg2_vals)
            if (first - last > 0.08 or mx - last > 0.12) \
                    and (bt1[b - 1] - bt0[a]) <= 4.0:
                decaying = True
        # density check: a genuine spike elevates most bins in its
        # window; two isolated high noise readings with baseline
        # between them are not a spike.
        sparse = seg2_elev_frac(a, b, l1) < 0.75
        c1 = s1[0] if s1 else C0
        if not decaying and not sparse and c3 < 0.90 * c1 \
                and (C0 - c3) / max(C0, 1e-9) > 0.10:
            tau = 0.5 * (bt1[a - 1] + bt0[a])
            l1m = wmed([(bv[i], bw[i]) for i in range(a)])
            onset, k = refine(tau, l1m)
            if gates(k, l1m, True):
                return "spike_recovery", onset
            if tail_is_benign(k, l1m):
                return "no_change", None
            return "insufficient_data", None

    # sustained rise via kink. A shallow line can also approximate a
    # small step, so a rise must still be climbing at the end: the
    # last 10% of the series must sit clearly above the 10% before
    # it (a step is flat there).
    if kink is not None and s1 is not None:
        c2, s, b = kink
        c1 = s1[0]
        post_bins = list(range(s, B))
        nb = len(post_bins)
        if nb >= 4 and b > 0:
            q3 = [bv[i] for i in post_bins[nb // 2: 3 * nb // 4]]
            q4 = [bv[i] for i in post_bins[3 * nb // 4:]]
            late_inc = med(q4) - med(q3) if q3 and q4 else 0.0
            total_rise = b * (bt1[B - 1] - bt0[s])
            t_end = bt1[B - 1]
            last10 = [bv[i] for i in range(B)
                      if bt[i] >= t_end - 0.1 * span]
            prev10 = [bv[i] for i in range(B)
                      if t_end - 0.2 * span <= bt[i] < t_end - 0.1 * span]
            late_diff = (med(last10) - med(prev10)) if last10 and prev10 \
                else 0.0
            tau = 0.5 * (bt1[s - 1] + bt0[s]) if s > 0 else bt0[0]
            # Local corroboration: a kink is only real if the level
            # just after it is already above the level just before
            # it. A tail step fitted as a shallow line fails this:
            # the line starts rising days before the level does.
            pre14 = [bv[i] for i in range(B)
                     if tau - 14.0 <= bt[i] < tau]
            post14 = [bv[i] for i in range(B)
                      if tau <= bt[i] < tau + 14.0]
            local_diff = (med(post14) - med(pre14)) \
                if pre14 and post14 else 0.0
            if c2 < 0.90 * c1 and total_rise > 0.08 \
                    and late_inc > 0.035 and late_diff > 0.02 \
                    and local_diff > 0.012:
                lpre = wmed([(bv[i], bw[i]) for i in range(s)])
                onset, k = breakout_onset(tau, lpre)
                if gates(k, lpre):
                    return "sustained_rise", onset
                if tail_is_benign(k, lpre):
                    return "no_change", None
                return "insufficient_data", None

    # step (levels as weighted medians: a restart transient inflates
    # a pre-segment mean enough to hide a small step)
    if s1 is not None:
        c1, s = s1
        lpre = wmed([(bv[i], bw[i]) for i in range(s)])
        lpost = wmed([(bv[i], bw[i]) for i in range(s, B)])
        d1 = lpost - lpre
        if d1 > THR and (C0 - c1) / max(C0, 1e-9) > 0.12:
            pre_vals = [(bv[i], bw[i]) for i in range(s)]
            post_vals = [(bv[i], bw[i]) for i in range(s, B)]
            pre_top = wmed([(v, w) for v, w in pre_vals
                            if v >= sorted(x for x, _ in pre_vals)
                            [int(0.75 * len(pre_vals))]])
            post_bot = wmed([(v, w) for v, w in post_vals
                             if v <= sorted(x for x, _ in post_vals)
                             [int(0.25 * len(post_vals))]])
            npre = len(pre_vals)
            npost = len(post_vals)
            pre_late = wmed([(bv[i], bw[i]) for i in
                             range(max(0, s - max(1, npre // 4)), s)])
            post_late = wmed([(bv[i], bw[i]) for i in
                              range(s + 3 * npost // 4, B)])
            ok = (pre_top - lpre < 0.6 * d1 + 0.02
                  and lpost - post_bot < 0.6 * d1 + 0.02
                  and abs(pre_late - lpre) < max(0.05, 0.5 * d1)
                  and abs(post_late - lpost) < max(0.05, 0.5 * d1))
            if ok:
                tau = 0.5 * (bt1[s - 1] + bt0[s]) if s > 0 else bt0[0]
                onset, k = refine(tau, lpre)
                if gates(k, lpre):
                    return "step_stable", onset
                if tail_is_benign(k, lpre):
                    return "no_change", None
                return "insufficient_data", None

    # ---- no confirmed change: real departure or just noise? -----------
    dep = False
    ku, lpre_u = None, None
    if s1u is not None:
        cu, su = s1u
        # medians, not means: a slow drift's post mean can exceed
        # THR on noise alone, but its post median barely moves.
        # And the pre segment must be substantial (the
        # unconstrained split loves to sit right after a few
        # noise-low early readings, whose median is meaningless).
        du = wmed([(bv[i], bw[i]) for i in range(su, B)]) \
            - wmed([(bv[i], bw[i]) for i in range(su)])
        if su >= 6 and (bt1[su - 1] - bt0[0]) >= 7.0 \
                and du > THR and (C0 - cu) / max(C0, 1e-9) > 0.10:
            dep = True
            ku, lpre_u = su, seg_mean(0, su)
    if spu is not None and not dep:
        c3u, au, bu, l1u, l2u, l3u = spu
        if (C0 - c3u) / max(C0, 1e-9) > 0.10 \
                and seg2_elev_frac(au, bu, l1u) >= 0.75:
            dep = True
            ku, lpre_u = au, l1u
    if not dep:
        return "no_change", None
    tau = 0.5 * (bt1[ku - 1] + bt0[ku]) if ku and ku > 0 else bt0[0]
    onset, k = refine(tau, lpre_u)
    if tail_is_benign(k, lpre_u):
        return "no_change", None
    return "insufficient_data", None


def process(indir, outdir):
    os.makedirs(outdir, exist_ok=True)
    for name in sorted(os.listdir(indir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(indir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read().strip())
        label, onset = solve(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(outdir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    process(indir, outdir)


if __name__ == "__main__":
    main()
