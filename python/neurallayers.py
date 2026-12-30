"""Bounded, dependency-free neural network primitives for nested sequences."""
import math

MAX_ELEMENTS = 65536
MAX_PRODUCTS = 4194304


def _size(n):
    if type(n) is not int or not 1 <= n <= MAX_ELEMENTS:
        raise ValueError("dimension outside allowed range")
    return n


def _number(v):
    if isinstance(v, bool) or not isinstance(v, (float, int)):
        raise TypeError("expected int or float")
    value = float(v)
    if not math.isfinite(value):
        raise ValueError("nonfinite input")
    return value


def _finite(value):
    if not math.isfinite(value):
        raise OverflowError("nonfinite result")
    return value


def _shape(n, d):
    if _size(n) * _size(d) > MAX_ELEMENTS:
        raise ValueError("matrix too large")


def _row(v, d):
    if len(v) != d:
        raise ValueError("width mismatch")
    return tuple(_number(v[j]) for j in range(d))


def _matrix(x):
    n = _size(len(x))
    d = len(x[0])
    _shape(n, d)
    return tuple(_row(x[i], d) for i in range(n))


def _ids(ids, rows, n):
    if len(ids) != n:
        raise ValueError("index count mismatch")
    result = tuple(ids[i] for i in range(n))
    if any(type(i) is not int or not 0 <= i < rows for i in result):
        raise ValueError("invalid index")
    return result


def _dense_inputs(x, w):
    x, w = _matrix(x), _matrix(w)
    n, p, q = len(x), len(w), len(w[0])
    _shape(n, q)
    if len(x[0]) != p or n*p*q > MAX_PRODUCTS:
        raise ValueError("dense shape mismatch or work limit exceeded")
    return x, w, n, p, q


def dense(x, w, b):
    """Return x @ w + b, broadcasting a one-dimensional bias across rows."""
    x, w, n, p, q = _dense_inputs(x, w)
    b = _row(b, q)
    result = []
    for i in range(n):
        row = list(b)
        for k in range(p):
            for j in range(q):
                row[j] += x[i][k] * w[k][j]
        result.append(tuple(map(_finite, row)))
    return tuple(result)


def dense_backward(x, w, dy):
    """Return (dx, dw, db). Incoming gradients determine the loss reduction."""
    x, w, n, p, q = _dense_inputs(x, w)
    dy = _matrix(dy)
    if len(dy) != n or len(dy[0]) != q:
        raise ValueError("upstream gradient shape mismatch")
    dx, dw, db = [[0.0]*p for _ in range(n)], [[0.0]*q for _ in range(p)], [0.0]*q
    for i in range(n):
        for j in range(q):
            g = dy[i][j]
            db[j] += g
            for k in range(p):
                dx[i][k] += g * w[k][j]
                dw[k][j] += x[i][k] * g
    return _freeze(dx), _freeze(dw), tuple(map(_finite, db))


def _freeze(x):
    return tuple(tuple(map(_finite, row)) for row in x)


def _activation(x, kind, backward):
    if kind == "relu":
        return float(x > 0) if backward else max(0.0, x)
    if kind == "tanh":
        if not backward:
            return math.tanh(x)
        t = math.exp(-2*abs(x)) if abs(x) < 380 else 0.0
        return 4*t / ((1+t)*(1+t))
    if kind == "sigmoid":
        t = math.exp(-abs(x))
        if backward:
            return t / ((1+t)*(1+t))
        return (1 if x >= 0 else t) / (1+t)
    raise ValueError("unknown activation")


def activate(x, kind):
    """Apply 'relu', 'tanh' or 'sigmoid' elementwise."""
    return tuple(tuple(_activation(v, kind, False) for v in row) for row in _matrix(x))


def activate_backward(x, dy, kind):
    """Use pre-activation x. ReLU's selected derivative at zero is zero."""
    x, dy = _matrix(x), _matrix(dy)
    if len(x) != len(dy) or len(x[0]) != len(dy[0]):
        raise ValueError("upstream gradient shape mismatch")
    return tuple(tuple(_finite(_activation(v, kind, True)*g) for v, g in zip(row, grad))
                 for row, grad in zip(x, dy))


def softmax_cross_entropy(logits, labels):
    """Return (mean natural-log loss, dlogits) for zero-based class indices."""
    logits = _matrix(logits)
    n = len(logits)
    labels = _ids(labels, len(logits[0]), n)
    mean, grads = 0.0, []
    for i, row in enumerate(logits):
        label = labels[i]
        peak = max(row)
        pivot = row.index(peak)
        weights = [math.exp(v - peak) for v in row]
        tail = sum(t for j, t in enumerate(weights) if j != pivot)
        value = _finite((peak - row[label]) + math.log1p(tail))
        mean += (value - mean) / (i + 1)
        # Preserve the small target gradient when the target probability rounds to 1.
        weights[label] = -sum(t for j, t in enumerate(weights) if j != label)
        grads.append(tuple(t / (1 + tail) / n for t in weights))
    return _finite(mean), tuple(grads)


def embedding(weights, ids):
    """Gather rows in the supplied order, permitting repeated indices."""
    weights = _matrix(weights)
    n = _size(len(ids))
    _shape(n, len(weights[0]))
    return tuple(weights[i] for i in _ids(ids, len(weights), n))


def embedding_backward(rows, ids, dy):
    """Sum gradients for each table row. Unselected rows receive zeros."""
    dy = _matrix(dy)
    d = len(dy[0])
    _shape(rows, d)
    ids = _ids(ids, rows, len(dy))
    result = [[0.0]*d for _ in range(rows)]
    for i, idx in enumerate(ids):
        for j in range(d):
            result[idx][j] += dy[i][j]
    return _freeze(result)
