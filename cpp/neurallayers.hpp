#ifndef NEURALLAYERS_HPP
#define NEURALLAYERS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace neurallayers {
using std::size_t;
using Indices = std::vector<size_t>;
inline constexpr size_t max_elements = 65536;
inline constexpr size_t max_products = 4194304;

struct Matrix {
    size_t rows, cols;
    std::vector<double> data;  // row-major
};
struct DenseGrad {
    Matrix dx, dw, db;
};
struct CrossEntropy {
    double loss;
    Matrix dlogits;
};
enum class Activation { relu, tanh, sigmoid };

namespace detail {
inline void require(bool condition) {
    if (!condition) throw std::invalid_argument("invalid shape, index, value or limit");
}

inline size_t count(size_t rows, size_t cols) {
    require(rows && cols && rows <= max_elements / cols);
    return rows * cols;
}

inline Matrix zeros(size_t rows, size_t cols) {
    return {rows, cols, std::vector<double>(count(rows,cols),0)};
}

inline void input(const Matrix& m) {
    require(count(m.rows,m.cols) == m.data.size());
    for (double x : m.data) require(std::isfinite(x));
}

inline void shape(const Matrix& m, size_t rows, size_t cols) {
    require(m.rows == rows && m.cols == cols);
    input(m);
}

inline void indices(const Indices& ids, size_t n, size_t limit) {
    require(ids.size() == n);
    for (auto i : ids) require(i < limit);
}

inline void check(const Matrix& m) {
    for (double x : m.data)
        if (!std::isfinite(x)) throw std::overflow_error("nonfinite output");
}

inline void dense_inputs(const Matrix& x, const Matrix& w) {
    input(x);
    input(w);
    require(x.cols == w.rows && x.data.size() <= max_products / w.cols);
    count(x.rows,w.cols);
}

inline double activation(double x, Activation kind, bool backward) {
    switch (kind) {
    case Activation::relu:
        return backward ? static_cast<double>(x > 0) : std::max(0.0,x);
    case Activation::tanh: {
        if (!backward) return std::tanh(x);
        const double t = std::abs(x) < 380 ? std::exp(-2*std::abs(x)) : 0.0;
        return 4*t/((1+t)*(1+t));
    }
    case Activation::sigmoid: {
        const double t = std::exp(-std::abs(x));
        if (backward) return t/((1+t)*(1+t));
        return (x >= 0 ? 1 : t)/(1+t);
    }
    }
    throw std::invalid_argument("unknown activation");
}
} // namespace detail

inline Matrix dense(const Matrix& x, const Matrix& w, const Matrix& b) {
    detail::dense_inputs(x,w);
    const size_t n = x.rows, p = x.cols, q = w.cols;
    detail::shape(b,1,q);
    auto out = detail::zeros(n,q);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < q; ++j) {
            double y = b.data[j];
            for (size_t k = 0; k < p; ++k) y += x.data[i*p+k] * w.data[k*q+j];
            out.data[i*q+j] = y;
        }
    }
    detail::check(out);
    return out;
}

inline DenseGrad dense_backward(const Matrix& x, const Matrix& w, const Matrix& dy) {
    detail::dense_inputs(x,w);
    const size_t n = x.rows, p = x.cols, q = w.cols;
    detail::shape(dy,n,q);
    DenseGrad g{detail::zeros(n,p), detail::zeros(p,q), detail::zeros(1,q)};
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < q; ++j) {
            const double u = dy.data[i*q+j];
            g.db.data[j] += u;
            for (size_t k = 0; k < p; ++k) {
                g.dx.data[i*p+k] += u * w.data[k*q+j];
                g.dw.data[k*q+j] += x.data[i*p+k] * u;
            }
        }
    }
    detail::check(g.dx);
    detail::check(g.dw);
    detail::check(g.db);
    return g;
}

inline Matrix activate(const Matrix& x, Activation kind) {
    detail::input(x);
    Matrix out = x;
    for (double& u : out.data) u = detail::activation(u,kind,false);
    return out;
}

inline Matrix activate_backward(const Matrix& x, const Matrix& dy, Activation kind) {
    detail::input(x);
    detail::shape(dy,x.rows,x.cols);
    Matrix out = dy;
    for (size_t i = 0; i < out.data.size(); ++i)
        out.data[i] *= detail::activation(x.data[i],kind,true);
    detail::check(out);
    return out;
}

inline CrossEntropy softmax_cross_entropy(const Matrix& logits, const Indices& labels) {
    detail::input(logits);
    const size_t n = logits.rows, d = logits.cols;
    detail::indices(labels,n,d);
    Matrix grad = detail::zeros(n,d);
    double mean = 0;
    for (size_t i = 0; i < n; ++i) {
        const double* x = logits.data.data() + i*d;
        double* g = grad.data.data() + i*d;
        const double* peak = std::max_element(x,x+d);
        double tail = 0, others = 0;
        for (size_t j = 0; j < d; ++j) {
            g[j] = std::exp(x[j]-*peak);
            if (x+j != peak) tail += g[j];
            if (j != labels[i]) others += g[j];
        }
        const double value = (*peak-x[labels[i]]) + std::log1p(tail);
        if (!std::isfinite(value)) throw std::overflow_error("loss out of range");
        mean += (value-mean)/static_cast<double>(i+1);
        // Avoid subtracting two nearly identical probabilities at the target.
        g[labels[i]] = -others;
        for (size_t j = 0; j < d; ++j)
            g[j] = g[j]/(1+tail)/static_cast<double>(n);
    }
    detail::check(grad);
    if (!std::isfinite(mean)) throw std::overflow_error("mean out of range");
    return {mean,std::move(grad)};
}

inline Matrix embedding(const Matrix& weights, const Indices& ids) {
    detail::input(weights);
    const size_t d = weights.cols;
    auto out = detail::zeros(ids.size(),d);
    detail::indices(ids,ids.size(),weights.rows);
    for (size_t i = 0; i < ids.size(); ++i)
        std::copy_n(weights.data.data()+ids[i]*d,d,out.data.data()+i*d);
    return out;
}

inline Matrix embedding_backward(size_t rows, const Indices& ids, const Matrix& dy) {
    detail::input(dy);
    const size_t d = dy.cols;
    detail::indices(ids,dy.rows,rows);
    auto result = detail::zeros(rows,d);
    for (size_t i = 0; i < ids.size(); ++i)
        for (size_t j = 0; j < d; ++j)
            result.data[ids[i]*d+j] += dy.data[i*d+j];
    detail::check(result);
    return result;
}
} // namespace neurallayers
#endif
