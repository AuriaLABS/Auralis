#!/usr/bin/env python3
"""ECA-2 on the closed questions: calibrate, certify the risk of answering, test.

Reads the `auralis sft-eval --out` reports of the three splits of
data/eca-cerradas-* (columns `answer` and `choice_logprobs`) and applies the
same rule as src/eca/metacognition.rs and src/eca/selective.rs (PR #489):

1. ajuste: one temperature from the fixed grid, by mean NLL of the softmax
   of the choice log-probabilities;
2. certificacion: with that temperature, the model answers when the top
   choice has probability >= 0.8; the rule is certified if the exact
   (Clopper-Pearson, alpha = 0.005) upper bound of its error rate on the
   answered items is <= 5 %. If it is not, it never answers: it asks to verify;
3. prueba: accuracy, calibration error (ECE, 10 bins) before and after the
   temperature, and coverage and error of the rule, once, on untouched items.

    python3 scripts/eca_calibrate.py AJUSTE.tsv CERTIFICACION.tsv PRUEBA.tsv

The Rust version in src/eca (once #489 is in main) is the reference; this is
the same arithmetic for the reports, with no dependencies.
"""
import math
import sys

GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0]
THRESHOLD = 0.8
RISK_LIMIT = 0.05
ALPHA = 0.005


def read(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        ia, il, ic = header.index("answer"), header.index("choice_logprobs"), header.index("category")
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) <= il or not c[il] or not c[ia]:
                continue
            rows.append((c[ic], int(c[ia]), [float(x) for x in c[il].split(",")]))
    if not rows:
        raise SystemExit(f"{path}: sin filas con choice_logprobs")
    return rows


def probs(lp, t):
    m = max(lp)
    e = [math.exp((x - m) / t) for x in lp]
    s = sum(e)
    return [x / s for x in e]


def top(p):
    return max(range(len(p)), key=lambda i: (p[i], -i))


def fit(rows):
    best = (math.inf, 1.0)
    for t in GRID:
        nll = sum(-math.log(max(probs(lp, t)[a], 1e-300)) for _, a, lp in rows) / len(rows)
        if nll < best[0] or (nll == best[0] and t == 1.0):
            best = (nll, t)
    return best[1]


def upper_bound(n, k):
    """Exact one-sided upper bound on the error rate: P_p(X <= k) = ALPHA."""
    if n == 0 or k == n:
        return 1.0
    if k == 0:
        return -math.expm1(math.log(ALPHA) / n)

    def cdf(p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cdf(mid) > ALPHA:
            lo = mid
        else:
            hi = mid
    return hi


def selective(rows, t):
    answered = errors = 0
    for _, a, lp in rows:
        p = probs(lp, t)
        if p[top(p)] >= THRESHOLD:
            answered += 1
            errors += top(p) != a
    return answered, errors


def ece(rows, t, bins=10):
    total = 0.0
    buckets = [[] for _ in range(bins)]
    for _, a, lp in rows:
        p = probs(lp, t)
        i = top(p)
        buckets[min(int(p[i] * bins), bins - 1)].append((p[i], i == a))
    for b in buckets:
        if b:
            conf = sum(c for c, _ in b) / len(b)
            acc = sum(ok for _, ok in b) / len(b)
            total += len(b) / len(rows) * abs(conf - acc)
    return total


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    fit_rows, cert_rows, test_rows = (read(p) for p in sys.argv[1:])
    t = fit(fit_rows)
    n, k = selective(cert_rows, t)
    up = upper_bound(n, k)
    certified = n > 0 and up <= RISK_LIMIT
    print(f"eca2 | temperatura={t} (ajuste, {len(fit_rows)} ítems)")
    print(f"eca2 | certificación: responde {n}/{len(cert_rows)}, errores {k}, cota superior {up:.3f} -> "
          + ("certificada" if certified else "no certificada: nunca responde, pide verificar"))
    acc = sum(top(probs(lp, 1.0)) == a for _, a, lp in test_rows) / len(test_rows)
    print(f"eca2 | prueba: acierto {acc:.1%}, ECE {ece(test_rows, 1.0):.3f} sin calibrar, {ece(test_rows, t):.3f} calibrada")
    for cat in sorted({c for c, _, _ in test_rows}):
        sub = [r for r in test_rows if r[0] == cat]
        n2, k2 = selective(sub, t)
        a2 = sum(top(probs(lp, 1.0)) == a for _, a, lp in sub) / len(sub)
        print(f"eca2 | prueba {cat}: acierto {a2:.1%}, con p>={THRESHOLD} respondería {n2}/{len(sub)} con {k2} errores")
    n3, k3 = selective(test_rows, t)
    if certified:
        print(f"eca2 | prueba, regla certificada: responde {n3}/{len(test_rows)} ({n3 / len(test_rows):.1%}), error {k3 / max(n3, 1):.1%}")
    else:
        print(f"eca2 | prueba, regla no certificada: 0 respuestas, {len(test_rows)} a verificar")


if __name__ == "__main__":
    main()
