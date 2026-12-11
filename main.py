"""Fast exact minimum spanning tree solver (Kruskal + union-find).

Reads one graph from /input/<id>.in and writes the exact MST total
weight (or -1 when disconnected) to /output/<id>.out.

Pure Python 3 standard library. Exact integers only: weights are
below 2**62 and the answer can pass 2**63, so no float is used anywhere.

Speed notes (measured on this machine, best of several runs):
- Parsing is one C-level pass: data.split() + map(int, ...).
- Edges are packed into a single int, key = (w << 32) | (u << 16) | v
  (n <= 50000 < 2**16), and sorted as plain ints: sorting ints is
  much faster than sorting (w, u, v) tuples.
- Union-find is a single array: parent[i] < 0 means i is a root and
  -parent[i] is the tree size. Iterative find with path halving,
  union by size, all inlined in the scan loop.
- When every weight is small (max <= 64, e.g. the many-equal-weights
  test with weights 1..3), sorting is skipped: edges are bucketed by
  weight and scanned in weight order, which is faster than a full
  sort when the weight range is tiny.
- The scan stops as soon as n-1 edges are taken, so dense graphs
  finish after a small prefix of the sorted edges.
"""

import os

# The harness mounts the case at /input and the answers at /output in a
# container; under the process driver the same directories arrive as
# environment variables (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR) pointing
# at host directories. Read the variable first, fall back to the literal
# mount path, so the program works under both drivers.
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

SMALL_WEIGHT = 64


def _kruskal_packed(keys, n):
    """Kruskal over packed (w << 32) | (u << 16) | v ints, ascending."""
    parent = [-1] * n
    total = 0
    taken = 0
    need = n - 1
    for k in keys:
        u = (k >> 16) & 0xFFFF
        v = k & 0xFFFF
        x = u
        while parent[x] >= 0:
            nxt = parent[x]
            if parent[nxt] >= 0:
                parent[x] = parent[nxt]
            x = nxt
        ru = x
        y = v
        while parent[y] >= 0:
            nxt = parent[y]
            if parent[nxt] >= 0:
                parent[y] = parent[nxt]
            y = nxt
        if ru != y:
            if parent[ru] > parent[y]:
                ru, y = y, ru
            parent[ru] += parent[y]
            parent[y] = ru
            total += k >> 32
            taken += 1
            if taken == need:
                break
    return total if taken == need else -1


def _kruskal_buckets(buckets, n):
    """Kruskal over edges bucketed by weight (buckets[w] = [(u, v)])."""
    parent = [-1] * n
    total = 0
    taken = 0
    need = n - 1
    for w, edges in enumerate(buckets):
        if not edges:
            continue
        for u, v in edges:
            x = u
            while parent[x] >= 0:
                nxt = parent[x]
                if parent[nxt] >= 0:
                    parent[x] = parent[nxt]
                x = nxt
            ru = x
            y = v
            while parent[y] >= 0:
                nxt = parent[y]
                if parent[nxt] >= 0:
                    parent[y] = parent[nxt]
                y = nxt
            if ru != y:
                if parent[ru] > parent[y]:
                    ru, y = y, ru
                parent[ru] += parent[y]
                parent[y] = ru
                total += w
                taken += 1
                if taken == need:
                    return total
    return total if taken == need else -1


def main():
    names = os.listdir(INPUT_DIR)
    name = names[0]
    with open(INPUT_DIR + "/" + name, "rb") as f:
        data = f.read()

    vals = list(map(int, data.split()))
    n = vals[0]
    m = vals[1] if len(vals) > 1 else 0

    if n <= 1:
        answer = "0"
    elif m == 0:
        answer = "-1"
    else:
        ws = vals[4::3]
        us = vals[2::3]
        vs = vals[3::3]
        if max(ws) <= SMALL_WEIGHT:
            buckets = [[] for _ in range(max(ws) + 1)]
            for i in range(m):
                buckets[ws[i]].append((us[i], vs[i]))
            total = _kruskal_buckets(buckets, n)
        else:
            keys = [(ws[i] << 32) | (us[i] << 16) | vs[i]
                    for i in range(m)]
            keys.sort()
            total = _kruskal_packed(keys, n)
        answer = str(total)

    stem = name[:-3] if name.endswith(".in") else name
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    except OSError:
        pass
    with open(OUTPUT_DIR + "/" + stem + ".out", "wb") as f:
        f.write(answer.encode("ascii") + b"\n")


if __name__ == "__main__":
    main()
