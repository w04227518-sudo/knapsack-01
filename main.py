"""0/1 knapsack solver: exact, fastest-method-per-case.

Reads one batch from /input/<id>.in, writes one answer per case to
/output/<id>.out. Every case meets at least one of four bounds, so the
solver picks the fast exact method for the bound the case meets:
  (1) n*W <= 2,000,000      -> DP over capacities
  (2) n*total_value <= 2M   -> DP over values (min weight per value)
  (3) n <= 30               -> meet in the middle
  (4) total weight <= W     -> every usable item fits, sum the values
A Pareto-frontier pass is kept as a safety net for any case that meets
none of the four (the rules say none exists).
"""
import os
from bisect import bisect_right

LIMIT = 2000000


def dp_cap(items, W):
    """Max value with capacity W; items is a list of (weight, value)."""
    dp = [0] * (W + 1)
    for wi, vi in items:
        for w in range(W, wi - 1, -1):
            nv = dp[w - wi] + vi
            if nv > dp[w]:
                dp[w] = nv
    return dp[W]


def dp_val(items, V, W):
    """Min weight per achievable value; answer is the largest value whose
    min weight fits in W. V is the total value of the items."""
    INF = 1 << 62
    dp = [INF] * (V + 1)
    dp[0] = 0
    for wi, vi in items:
        if vi:
            for v in range(V, vi - 1, -1):
                nw = dp[v - vi] + wi
                if nw < dp[v]:
                    dp[v] = nw
    for v in range(V, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def mitm(items, W):
    """Meet in the middle for n <= 30."""
    h = len(items) // 2
    A, B = items[:h], items[h:]

    def subsets(part):
        out = [(0, 0)]
        for wi, vi in part:
            out += [(w + wi, v + vi) for (w, v) in out if w + wi <= W]
        return out

    sa = subsets(A)
    sa.sort()
    ws, vs = [], []
    best = -1
    for w, v in sa:
        if v > best:
            best = v
            ws.append(w)
            vs.append(v)
    ans = 0
    for w, v in subsets(B):
        i = bisect_right(ws, W - w) - 1
        if i >= 0:
            tot = v + vs[i]
            if tot > ans:
                ans = tot
    return ans


def frontier(items, W):
    """Pareto frontier of (weight, value); safety net only."""
    pairs = [(0, 0)]
    for wi, vi in items:
        add = [(w + wi, v + vi) for w, v in pairs if w + wi <= W]
        if not add:
            continue
        merged = sorted(pairs + add)
        keep = []
        mv = -1
        for w, v in merged:
            if v > mv:
                if keep and keep[-1][0] == w:
                    keep.pop()
                keep.append((w, v))
                mv = v
        pairs = keep
    return pairs[-1][1]


def solve_filtered(usable, W, tw, tv):
    """Dispatch on pre-filtered usable items with their totals.
    usable: list of (weight, value) with 0 < weight <= W and value > 0.
    tw/tv: total weight / total value of the usable items."""
    if tw <= W:
        return tv
    n = len(usable)
    if n == 0:
        return 0
    if n * W <= LIMIT:
        return dp_cap(usable, W)
    if n * tv <= LIMIT:
        return dp_val(usable, tv, W)
    if n <= 30:
        return mitm(usable, W)
    return frontier(usable, W)


def solve_case(items, W):
    """items: raw (weight, value) pairs of one case. Returns max value.
    Kept for testing; main() filters inline to skip an intermediate list."""
    usable = []
    tw = 0
    tv = 0
    for w, v in items:
        if w <= W and v:
            usable.append((w, v))
            tw += w
            tv += v
    return solve_filtered(usable, W, tw, tv)


def main():
    # The harness mounts the case at /input and /output (Docker), or hands
    # the same directories over as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    # (process driver). Prefer the env vars when the harness sets them.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = list(map(int, f.read().split()))
    out = []
    idx = 1
    t = data[0]
    for _ in range(t):
        n = data[idx]
        W = data[idx + 1]
        idx += 2
        usable = []
        tw = 0
        tv = 0
        for _ in range(n):
            w = data[idx]
            v = data[idx + 1]
            idx += 2
            if w <= W and v:
                usable.append((w, v))
                tw += w
                tv += v
        out.append(str(solve_filtered(usable, W, tw, tv)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-2] + "out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
