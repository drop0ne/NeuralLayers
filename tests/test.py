"""Shared deterministic specification and numerical gradient oracle."""
import math
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import neurallayers as nl

SEED_CASE = [1, 2, 3, 4, 5, 6, 0.5, -0.5, -1, 1, 0.5, -0.5, 0, 0]
KINDS = ("relu", "tanh", "sigmoid")
IDS = (2, 0, 2)


def unpack(v):
    return (v[:3], v[3:6]), (v[6:8], v[8:10], v[10:12]), v[12:]


def flat(m):
    return [x for row in m for x in row]


def evaluate(v):
    x, w, b = unpack(v)
    y = nl.dense(x, w, b)
    loss, dy = nl.softmax_cross_entropy(y, [0, 1])
    dx, dw, db = nl.dense_backward(x, w, dy)
    result = flat(y) + [loss] + flat(dy) + flat(dx) + flat(dw) + list(db)
    for kind in KINDS:
        result.extend(flat(nl.activate(x, kind)))
        result.extend(flat(nl.activate_backward(x, x, kind)))
    result.extend(flat(nl.embedding(w, IDS)))
    result.extend(flat(nl.embedding_backward(3, IDS, w)))
    return result


def central(f, v):
    answer = []
    for i in range(len(v)):
        a, b = list(v), list(v)
        a[i] += 1e-5
        b[i] -= 1e-5
        answer.append((f(a) - f(b)) / (a[i] - b[i]))
    return answer


def reference(v):
    # Separate, direct formulas for small-magnitude fixtures only.
    def logits(t):
        x, w, b = unpack(t)
        return [sum(r[k]*w[k][j] for k in range(3)) + b[j]
                for r in x for j in range(2)]

    def loss(y):
        return (math.log1p(math.exp(y[1]-y[0])) + math.log1p(math.exp(y[2]-y[3]))) / 2

    def dot(a, b):
        return sum(u*t for u, t in zip(a, b))

    y = logits(v)
    values = y + [loss(y)] + central(loss, y) + central(lambda t: loss(logits(t)), v)
    for fun in (lambda t: max(0, t), math.tanh, lambda t: 1/(1+math.exp(-t))):
        values.extend(map(fun, v[:6]))
        values.extend(central(lambda t: dot(map(fun, t), v[:6]), v[:6]))

    def gather(w):
        return w[4:6] + w[:2] + w[4:6]

    weights = v[6:12]
    values.extend(gather(weights))
    values.extend(central(lambda t: dot(gather(t), weights), weights))
    return values


class Checks(unittest.TestCase):
    def test_joint(self):
        rng = random.Random(36521)
        cases = [SEED_CASE, [0]*14]
        for _ in range(48):
            cases.append([rng.choice((-1, 1))*rng.uniform(0.1, 2) for _ in range(14)])
        expected = [reference(v) for v in cases]
        python = [evaluate(v) for v in cases]
        lines = [" ".join(format(x, ".17g") for x in v) for v in cases]
        outputs = {"Python": python}
        for driver in DRIVERS:
            proc = subprocess.run([driver], input="\n".join(lines)+"\n", check=True,
                                  text=True, stdout=subprocess.PIPE)
            outputs[driver] = [list(map(float, row.split())) for row in proc.stdout.splitlines()]
        for name, rows in outputs.items():
            self.assertEqual(len(rows), len(expected))
            for index, (row, truth, baseline) in enumerate(zip(rows, expected, python)):
                self.assertEqual(len(row), 71)
                self.assertEqual(len(truth), 71)
                for j, (actual, target, py) in enumerate(zip(row, truth, baseline)):
                    where = (name, index, j, actual, target, py)
                    self.assertTrue(math.isclose(actual, target, abs_tol=1e-7, rel_tol=1e-7), where)
                    self.assertTrue(math.isclose(actual, py, abs_tol=1e-12, rel_tol=1e-12), where)
        print("PASS 50 common cases x 71 values, 2100 numerical gradient checks per language")

    def test_stability(self):
        x = [[1000, -1000]]
        self.assertEqual(nl.softmax_cross_entropy(x, [0]), (0, ((0, 0),)))
        self.assertEqual(nl.softmax_cross_entropy(x, [1]), (2000, ((1, -1),)))
        self.assertEqual(nl.softmax_cross_entropy([[2]], [0]), (0, ((0,),)))
        value, g = nl.softmax_cross_entropy([[40, 0]], [0])
        self.assertTrue(0 < value < 1e-16 and g[0][0] < 0 and g[0][1] == -g[0][0])
        tied, g = nl.softmax_cross_entropy([[1e300]*3], [1])
        self.assertAlmostEqual(tied, math.log(3))
        self.assertAlmostEqual(sum(g[0]), 0)
        self.assertEqual(nl.activate(x, "sigmoid"), ((1, 0),))
        self.assertEqual(nl.activate_backward([[0]], [[1]], "relu"), ((0,),))
        self.assertGreater(nl.activate_backward([[40]], [[1]], "sigmoid")[0][0], 0)
        self.assertEqual(nl.embedding_backward(3, [2, 0, 2], [[1], [2], [3]]),
                         ((2,), (0,), (4,)))

    def test_range(self):
        high = sys.float_info.max
        self.assertRaises(OverflowError, nl.dense, [[high]], [[2]], [0])
        self.assertRaises(OverflowError, nl.dense_backward, [[high]], [[1]], [[2]])
        self.assertRaises(OverflowError, nl.softmax_cross_entropy, [[high, -high]], [1])
        self.assertRaises(OverflowError, nl.embedding_backward, 1, [0, 0], [[high], [high]])

    def test_invalid(self):
        one = [[1]]
        big = [[1]*256]*256
        self.assertEqual(len(nl.activate(big, "relu")), 256)
        self.assertRaises(ValueError, nl.dense, big, big, [1]*256)
        self.assertRaises(ValueError, nl.dense, one, one, [0, 1])
        self.assertRaises(ValueError, nl.dense_backward, one, one, [[1, 2]])
        self.assertRaises(ValueError, nl.activate_backward, one, [[1, 2]], "relu")
        self.assertRaises(ValueError, nl.activate, one, "unknown")
        for bad in ([], [[]], [[0], [1, 2]], [[math.inf]], [[math.nan]], [[1]*65537]):
            self.assertRaises(ValueError, nl.activate, bad, "relu")
        for ids in ([], [True], [-1], [1], [0.0]):
            self.assertRaises(ValueError, nl.embedding, one, ids)
            self.assertRaises(ValueError, nl.embedding_backward, 1, ids, one)
            self.assertRaises(ValueError, nl.softmax_cross_entropy, one, ids)
        self.assertRaises(ValueError, nl.embedding_backward, 65537, [0], one)
        self.assertRaises(TypeError, nl.activate, [[True]], "relu")


def bench():
    x, w, b = unpack(SEED_CASE)
    total = 0.0
    start = time.process_time()
    for _ in range(10000):
        value, dy = nl.softmax_cross_entropy(nl.dense(x, w, b), [0, 1])
        _, dw, _ = nl.dense_backward(x, w, dy)
        total += value + dw[0][0]
    elapsed = time.process_time() - start
    if abs(total - 10000*(math.log(2)+0.75)) > 1e-6:
        raise RuntimeError("benchmark checksum failed")
    print(f"Python 10000 dense/loss/backward {elapsed:.6f} CPU seconds checksum {total:.10g}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    elif len(sys.argv) == 3:
        DRIVERS = sys.argv[1:]
        unittest.main(argv=[sys.argv[0]])
    else:
        sys.exit("Use make test or make bench")
