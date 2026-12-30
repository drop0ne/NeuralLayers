#include "neurallayers.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(SIZE_MAX / sizeof(double) >= 3u * NL_MAX_ELEMENTS, "size_t too small");

static int shape(nl_matrix m, size_t rows, size_t cols) {
    return m.data && m.rows == rows && m.cols == cols && rows && cols &&
           rows <= NL_MAX_ELEMENTS / cols && m.count == rows * cols;
}

static int valid(const double *v, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static int input(nl_matrix m) {
    return shape(m, m.rows, m.cols) && valid(m.data, m.count);
}

static int indices(const size_t *ids, size_t n, size_t limit) {
    if (!ids) return 0;
    for (size_t i = 0; i < n; ++i)
        if (ids[i] >= limit) return 0;
    return 1;
}

static void copy(nl_matrix dst, const double *src) {
    memcpy(dst.data, src, dst.count*sizeof(double));
}

static int dense_shape(nl_matrix x, nl_matrix w) {
    return input(x) && input(w) && x.cols == w.rows &&
           x.count <= NL_MAX_PRODUCTS / w.cols;
}

nl_status nl_dense(nl_matrix x, nl_matrix w, nl_matrix b, nl_matrix out) {
    const size_t n = x.rows, p = x.cols, q = w.cols;
    if (!dense_shape(x,w) || !shape(b,1,q) || !input(b) || !shape(out,n,q))
        return NL_INVALID;
    double *y = malloc(out.count*sizeof(double));
    if (!y) return NL_ALLOC;
    for (size_t i = 0; i < n; ++i) {
        memcpy(y+i*q, b.data, q*sizeof(double));
        for (size_t k = 0; k < p; ++k)
            for (size_t j = 0; j < q; ++j)
                y[i*q+j] += x.data[i*p+k] * w.data[k*q+j];
    }
    int ok = valid(y,out.count);
    if (ok) copy(out,y);
    free(y);
    return ok ? NL_OK : NL_RANGE;
}

nl_status nl_dense_backward(nl_matrix x, nl_matrix w, nl_matrix dy,
                            nl_matrix dx, nl_matrix dw, nl_matrix db) {
    const size_t n = x.rows, p = x.cols, q = w.cols;
    if (!dense_shape(x,w) || !shape(dy,n,q) || !input(dy) ||
        !shape(dx,n,p) || !shape(dw,p,q) || !shape(db,1,q))
        return NL_INVALID;
    const size_t count = dx.count + dw.count + db.count;
    double *a = calloc(count,sizeof(double));
    if (!a) return NL_ALLOC;
    double *b = a + dx.count, *c = b + dw.count;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < q; ++j) {
            double g = dy.data[i*q+j];
            c[j] += g;
            for (size_t k = 0; k < p; ++k) {
                a[i*p+k] += g * w.data[k*q+j];
                b[k*q+j] += x.data[i*p+k] * g;
            }
        }
    }
    int ok = valid(a,count);
    if (ok) {
        copy(dx,a);
        copy(dw,b);
        copy(db,c);
    }
    free(a);
    return ok ? NL_OK : NL_RANGE;
}

static double activation(double x, nl_activation kind, int backward) {
    if (kind == NL_RELU) return backward ? (double)(x > 0) : fmax(0,x);
    if (kind == NL_TANH) {
        if (!backward) return tanh(x);
        const double t = fabs(x) < 380 ? exp(-2*fabs(x)) : 0.0;
        return 4*t / ((1+t)*(1+t));
    }
    const double t = exp(-fabs(x));
    if (backward) return t / ((1+t)*(1+t));
    return (x >= 0 ? 1 : t) / (1+t);
}

static nl_status apply(nl_matrix x, const nl_matrix *dy, nl_activation kind,
                       nl_matrix out) {
    if (!input(x) || !shape(out,x.rows,x.cols) ||
        (dy && (!shape(*dy,x.rows,x.cols) || !input(*dy))) ||
        (kind != NL_RELU && kind != NL_TANH && kind != NL_SIGMOID))
        return NL_INVALID;
    double *tmp = malloc(x.count*sizeof(double));
    if (!tmp) return NL_ALLOC;
    for (size_t i = 0; i < x.count; ++i)
        tmp[i] = activation(x.data[i],kind,dy != NULL) * (dy ? dy->data[i] : 1.0);
    int ok = valid(tmp,x.count);
    if (ok) copy(out,tmp);
    free(tmp);
    return ok ? NL_OK : NL_RANGE;
}

nl_status nl_activate(nl_matrix x, nl_activation kind, nl_matrix out) {
    return apply(x,NULL,kind,out);
}

nl_status nl_activate_backward(nl_matrix x, nl_matrix dy, nl_activation kind,
                               nl_matrix dx) {
    return apply(x,&dy,kind,dx);
}

nl_status nl_softmax_cross_entropy(nl_matrix logits, const size_t *labels,
                                   size_t n, double *loss, nl_matrix dlogits) {
    const size_t d = logits.cols;
    if (!loss || !input(logits) || n != logits.rows || !shape(dlogits,n,d) ||
        !indices(labels,n,d)) return NL_INVALID;
    double *grad = malloc(logits.count*sizeof(double));
    if (!grad) return NL_ALLOC;
    double mean = 0;
    for (size_t i = 0; i < n; ++i) {
        const double *x = logits.data + i*d;
        double *g = grad + i*d;
        size_t pivot = 0;
        for (size_t j = 1; j < d; ++j)
            if (x[j] > x[pivot]) pivot = j;
        double tail = 0, others = 0;
        for (size_t j = 0; j < d; ++j) {
            g[j] = exp(x[j] - x[pivot]);
            if (j != pivot) tail += g[j];
            if (j != labels[i]) others += g[j];
        }
        const double value = (x[pivot]-x[labels[i]]) + log1p(tail);
        if (!isfinite(value)) {
            free(grad);
            return NL_RANGE;
        }
        mean += (value-mean)/(double)(i+1);
        /* Sum non-target weights to avoid cancellation for confident predictions. */
        g[labels[i]] = -others;
        for (size_t j = 0; j < d; ++j) g[j] = g[j]/(1+tail)/(double)n;
    }
    int ok = isfinite(mean) && valid(grad,logits.count);
    if (ok) {
        copy(dlogits,grad);
        *loss = mean;
    }
    free(grad);
    return ok ? NL_OK : NL_RANGE;
}

nl_status nl_embedding(nl_matrix weights, const size_t *ids, size_t n,
                       nl_matrix out) {
    const size_t d = weights.cols;
    if (!input(weights) || !shape(out,n,d) || !indices(ids,n,weights.rows))
        return NL_INVALID;
    for (size_t i = 0; i < n; ++i)
        memcpy(out.data+i*d, weights.data+ids[i]*d, d*sizeof(double));
    return NL_OK;
}

nl_status nl_embedding_backward(const size_t *ids, size_t n, nl_matrix dy,
                                nl_matrix dweights) {
    const size_t d = dy.cols;
    if (!input(dy) || n != dy.rows || !shape(dweights,dweights.rows,d) ||
        !indices(ids,n,dweights.rows)) return NL_INVALID;
    double *g = calloc(dweights.count,sizeof(double));
    if (!g) return NL_ALLOC;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < d; ++j)
            g[ids[i]*d+j] += dy.data[i*d+j];
    int ok = valid(g,dweights.count);
    if (ok) copy(dweights,g);
    free(g);
    return ok ? NL_OK : NL_RANGE;
}
