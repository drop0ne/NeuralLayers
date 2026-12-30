#ifndef NEURALLAYERS_H
#define NEURALLAYERS_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define NL_MAX_ELEMENTS 65536u
#define NL_MAX_PRODUCTS 4194304u

/* Caller-owned row-major buffer of exactly count = rows*cols doubles.
   Use distinct buffers. Input data is read only. Bias vectors have one row. */
typedef struct {
    size_t rows, cols, count;
    double *data;
} nl_matrix;

typedef enum { NL_OK, NL_INVALID, NL_RANGE, NL_ALLOC } nl_status;
typedef enum { NL_RELU, NL_TANH, NL_SIGMOID } nl_activation;

nl_status nl_dense(nl_matrix x, nl_matrix w, nl_matrix b, nl_matrix out);
nl_status nl_dense_backward(nl_matrix x, nl_matrix w, nl_matrix dy,
                            nl_matrix dx, nl_matrix dw, nl_matrix db);
nl_status nl_activate(nl_matrix x, nl_activation kind, nl_matrix out);
nl_status nl_activate_backward(nl_matrix x, nl_matrix dy, nl_activation kind,
                               nl_matrix dx);
nl_status nl_softmax_cross_entropy(nl_matrix logits, const size_t *labels,
                                   size_t n, double *loss, nl_matrix dlogits);
nl_status nl_embedding(nl_matrix weights, const size_t *ids, size_t n,
                       nl_matrix out);
nl_status nl_embedding_backward(const size_t *ids, size_t n, nl_matrix dy,
                                nl_matrix dweights);
#ifdef __cplusplus
}
#endif
#endif
