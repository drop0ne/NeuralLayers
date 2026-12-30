# NeuralLayers 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

NeuralLayers provides dense affine transforms, three activations, mean softmax cross-entropy and embedding lookup with their backward passes. C11, C++17 and Python 3.9+ implementations are independent, use their language's standard library and run offline. Each call computes a result without retaining model parameters or training state.

## Shape and gradient conventions

All indices start at zero. Each batch member occupies one row. Let `n` denote batch size, `p` input features, `q` output features or classes, `r` embedding table rows and `d` embedding width.

| Operation | Input | Output |
| --- | --- | --- |
| `dense` | X[n,p], W[p,q], bias[q] | Y[n,q] = X W + bias |
| `dense_backward` | X[n,p], W[p,q], dY[n,q] | dX = dY Wᵀ, dW = Xᵀ dY, db = column sums of dY |
| `activate` | X[n,p], activation kind | A[n,p] |
| `activate_backward` | Pre-activation X[n,p], dA[n,p], kind | dX[n,p] |
| `softmax_cross_entropy` | Logits[n,q], labels[n] | Mean natural-log loss and dlogits[n,q] |
| `embedding` | W[r,d], IDs[n] | Selected rows Y[n,d] in input order |
| `embedding_backward` | Row count r, IDs[n], dY[n,d] | dW[r,d] with contributions summed per ID |

Only the cross-entropy operation averages over the batch. Pass its gradient directly to the preceding layer. Each separate backward call returns fresh gradients. Accumulate across calls explicitly when needed.

## Python

Place `python` on the import path. Matrices are rectangular indexed sequences of rows. The bias and its gradient are one-dimensional. Functions return immutable tuples containing floats or rows of floats. Numeric inputs accept Python integers and floats, excluding booleans. Indices must be integers.

```python
import neurallayers as nl

x = [[1, 2], [3, 4]]
w = [[0.5, -0.5], [-0.25, 0.25]]
logits = nl.dense(x, w, [0, 0])
loss, dy = nl.softmax_cross_entropy(logits, [0, 1])
dx, dw, db = nl.dense_backward(x, w, dy)
print(loss, db)

a = nl.activate(logits, "tanh")
grad = nl.activate_backward(logits, [[1, 1], [1, 1]], "tanh")
rows = nl.embedding(w, [1, 0, 1])
table_grad = nl.embedding_backward(2, [1, 0, 1], [[1, 2], [3, 4], [5, 6]])
assert table_grad == ((3, 4), (6, 8))
```

Activation names are `"relu"`, `"tanh"` and `"sigmoid"`. Invalid shapes, nonfinite inputs, unsupported activation names and bad indices raise `ValueError`. Invalid numeric types raise `TypeError` and arithmetic range failures raise `OverflowError`.

## C11

Compile the following as `example.c` with `cc -std=c11 -Ic example.c c/neurallayers.c -lm` from the project directory. The functions declared in `c/neurallayers.h` have an `nl_` prefix. Output matrices are caller-owned.

```c
#include "neurallayers.h"
#include <stdio.h>

int main(void) {
    double xv[] = {1, 2, 3, 4}, wv[] = {0.5, -0.5, -0.25, 0.25}, bv[] = {0, 0};
    double yv[4], dyv[4], dxv[4], dwv[4], dbv[2], loss;
    size_t labels[] = {0, 1};
    nl_matrix x = {2, 2, 4, xv}, w = {2, 2, 4, wv}, b = {1, 2, 2, bv};
    nl_matrix y = {2, 2, 4, yv}, dy = {2, 2, 4, dyv};
    nl_matrix dx = {2, 2, 4, dxv}, dw = {2, 2, 4, dwv}, db = {1, 2, 2, dbv};
    if (nl_dense(x, w, b, y) != NL_OK) return 1;
    if (nl_softmax_cross_entropy(y, labels, 2, &loss, dy) != NL_OK) return 2;
    if (nl_dense_backward(x, w, dy, dx, dw, db) != NL_OK) return 3;
    printf("%.9g %.9g %.9g\n", loss, dbv[0], dbv[1]);
    return 0;
}
```

An `nl_matrix` stores `{rows, cols, count, data}`. Provide exactly `count = rows * cols` contiguous row-major doubles and use a single row for biases. Labels and IDs use a `size_t` array and explicit length. Provide readable input spans and writable output spans with distinct storage. The implementation validates declared lengths and shapes but cannot verify the underlying allocation. Use `NL_RELU`, `NL_TANH` or `NL_SIGMOID` for activations. `nl_embedding_backward` takes its table row count from the output matrix.

Success returns `NL_OK`. Invalid arguments, including nonfinite inputs, return `NL_INVALID`. Nonfinite results return `NL_RANGE`. If temporary allocation fails, the call returns `NL_ALLOC`. Failures leave caller outputs untouched. The largest scratch allocation is bounded by three matrix buffers.

## C++17

The header-only API is in `cpp/neurallayers.hpp`. Compile this example with `c++ -std=c++17 -Icpp example.cpp`.

```cpp
#include "neurallayers.hpp"
#include <iostream>

int main() {
    namespace nl = neurallayers;
    nl::Matrix x{2, 2, {1, 2, 3, 4}}, w{2, 2, {0.5, -0.5, -0.25, 0.25}};
    auto logits = nl::dense(x, w, {1, 2, {0, 0}});
    auto [loss, dy] = nl::softmax_cross_entropy(logits, {0, 1});
    auto [dx, dw, db] = nl::dense_backward(x, w, dy);
    std::cout << loss << ' ' << db.data[0] << ' ' << db.data[1] << '\n';
    return 0;
}
```

A `Matrix` owns `{rows, cols, data}`, with `data` a row-major `std::vector<double>`. Biases have one row. Use `Indices` for class labels and embedding IDs, and `Activation::relu`, `Activation::tanh` or `Activation::sigmoid` for activation kinds. Operations validate shapes and numeric inputs and throw `std::invalid_argument` for bad arguments or `std::overflow_error` for nonfinite outputs. Allocation exceptions propagate.

## Numerics and limits

- Use binary64 arithmetic with standard nontrapping IEEE behavior and no fast-math options. Each dimension must be positive. Every matrix including outputs is limited to 65,536 elements. Dense operations additionally require `n * p * q <= 4,194,304`.
- ReLU uses zero as the selected derivative at zero. Sigmoid uses the exponential of a nonpositive argument. The tanh and sigmoid backward passes use the pre-activation to preserve small gradients after a forward value rounds to one.
- Cross-entropy subtracts the largest logit before exponentiation and computes `log1p` of the sum excluding one maximum. The target gradient uses the negative sum of the other probabilities, which retains small differences near probability one. The loss uses a running mean to avoid summing very large terms. A single out-of-range target gap fails the operation. Very small exponential tails may underflow to zero.
- Labels must be in `[0, q)` and embedding IDs in `[0, r)`. Repeated IDs accumulate in input order. Unselected table rows receive zeros. The table gradient is dense.
- Straightforward loops prioritize inspection and repeatability. Extreme sums can lose precision or exceed range. No optimizer, training loop, automatic differentiation, random initialization, device acceleration or model file format is included.

## Verification

Run from the project directory with GNU Make, GCC/G++ or compatible compilers and Python 3.9+. No package installation or network access is needed.

```sh
make -j2 test
make clean
```

`make test` runs both `make check` (optimized) and `make sanitize` (native AddressSanitizer and UndefinedBehaviorSanitizer with leak checks off). Use `make bench` to run the optimized benchmark alone. It measures process CPU time for 10,000 iterations of dense forward, mean loss and dense backward with a 2 × 3 input and 3 × 2 weights. The checked sum of loss and the first weight gradient is approximately 14,431.47181. Timing depends on the machine and compiler flags. All generated executables are under `build/`.

The executable test specification in `tests/test.py` supplies two fixed and 48 seeded cases to all three implementations. Each input row contains six input values, six weights and two biases in row-major order. Each output row contains 71 values covering dense, loss, activation and embedding results and gradients. Independent small-input formulas provide forward references. Central differences at step 1e-5 check 42 derivatives per case, using fixed upstream values for activation and embedding probes. Comparisons use absolute or relative tolerances of 1e-7 against references and 1e-12 across languages. Separate API tests cover invalid arguments, bounds, nonfinite values, extreme logits, repeated IDs and arithmetic overflow.

## History

**0.1.0** introduces checked forward and backward computations, stable mean cross-entropy, repeated-ID embeddings and a shared offline verification suite.
