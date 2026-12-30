#include "neurallayers.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define REQUIRE(expr) do { if (!(expr)) { \
    fprintf(stderr, "C failed at line %d: %s\n", __LINE__, #expr); \
    exit(EXIT_FAILURE); } } while (0)
#define MATRIX(name,r,c) double name##_data[(r)*(c)] = {0}; \
    nl_matrix name = {(r),(c),(r)*(c),name##_data}

static void unit(void) {
    MATRIX(x,1,2);
    MATRIX(y,1,2);
    MATRIX(z,1,1);
    MATRIX(g,1,2);
    MATRIX(out,2,2);
    MATRIX(table,2,1);
    size_t label[] = {0,1};
    double loss = 17;
    x.data[0] = 1000; x.data[1] = -1000;
    REQUIRE(nl_softmax_cross_entropy(x,label,1,&loss,g) == NL_OK);
    REQUIRE(loss == 0 && g.data[0] == 0 && g.data[1] == 0);
    REQUIRE(nl_softmax_cross_entropy(x,label+1,1,&loss,g) == NL_OK);
    REQUIRE(loss == 2000 && g.data[0] == 1 && g.data[1] == -1);
    REQUIRE(nl_activate(x,NL_SIGMOID,y) == NL_OK && y.data[0] == 1 && y.data[1] == 0);
    REQUIRE(nl_activate_backward(z,z,NL_RELU,(nl_matrix){1,1,1,g.data}) == NL_OK);
    REQUIRE(g.data[0] == 0);
    x.data[0] = 40; x.data[1] = 0;
    REQUIRE(nl_softmax_cross_entropy(x,label,1,&loss,g) == NL_OK);
    REQUIRE(loss > 0 && loss < 1e-16 && g.data[0] < 0 && g.data[1] == -g.data[0]);
    REQUIRE(nl_softmax_cross_entropy(z,label,1,&loss,(nl_matrix){1,1,1,g.data}) == NL_OK);
    REQUIRE(loss == 0 && g.data[0] == 0);
    REQUIRE(nl_softmax_cross_entropy(z,label+1,1,&loss,g) == NL_INVALID);
    REQUIRE(nl_softmax_cross_entropy(x,NULL,1,&loss,g) == NL_INVALID);
    REQUIRE(nl_softmax_cross_entropy(x,label,2,&loss,g) == NL_INVALID);
    REQUIRE(nl_activate(x,(nl_activation)9,y) == NL_INVALID);
    REQUIRE(nl_activate_backward(x,z,NL_RELU,y) == NL_INVALID);
    REQUIRE(nl_dense(x,x,z,y) == NL_INVALID);
    REQUIRE(nl_dense_backward(x,x,x,x,x,x) == NL_INVALID);
    REQUIRE(nl_embedding(x,label,2,out) == NL_INVALID);
    REQUIRE(nl_embedding_backward(label,2,table,z) == NL_INVALID);
    nl_matrix bad = {SIZE_MAX,2,2,x.data};
    REQUIRE(nl_activate(bad,NL_TANH,y) == NL_INVALID);
    bad = (nl_matrix){1,2,1,x.data};
    REQUIRE(nl_activate(bad,NL_TANH,y) == NL_INVALID);
    bad = (nl_matrix){1,2,2,NULL};
    REQUIRE(nl_activate(bad,NL_TANH,y) == NL_INVALID);
    x.data[0] = NAN;
    REQUIRE(nl_activate(x,NL_TANH,y) == NL_INVALID);
    x.data[0] = DBL_MAX; x.data[1] = -DBL_MAX; g.data[0] = 42;
    REQUIRE(nl_softmax_cross_entropy(x,label+1,1,&loss,g) == NL_RANGE);
    REQUIRE(loss == 0 && g.data[0] == 42);
    table.data[0] = 2;
    nl_matrix scalar = {1,1,1,g.data};
    REQUIRE(nl_dense(x,table,z,scalar) == NL_RANGE && g.data[0] == 42);
    table.data[0] = DBL_MAX; table.data[1] = DBL_MAX;
    size_t twice[] = {0,0};
    REQUIRE(nl_embedding_backward(twice,2,table,scalar) == NL_RANGE && g.data[0] == 42);

    static double large[NL_MAX_ELEMENTS], copy[NL_MAX_ELEMENTS];
    nl_matrix a = {256,256,NL_MAX_ELEMENTS,large}, b = {256,256,NL_MAX_ELEMENTS,copy};
    REQUIRE(nl_activate(a,NL_RELU,b) == NL_OK);
    REQUIRE(nl_dense(a,a,(nl_matrix){1,256,256,large},b) == NL_INVALID);
}

static void print_matrix(nl_matrix x) {
    for (size_t i = 0; i < x.count; ++i) printf(" %.17g",x.data[i]);
}

static double run(double *v, int emit) {
    nl_matrix x = {2,3,6,v}, w = {3,2,6,v+6}, b = {1,2,2,v+12};
    MATRIX(y,2,2);
    MATRIX(dy,2,2);
    MATRIX(dx,2,3);
    MATRIX(dw,3,2);
    MATRIX(db,1,2);
    const size_t labels[] = {0,1};
    double loss;
    REQUIRE(nl_dense(x,w,b,y) == NL_OK);
    REQUIRE(nl_softmax_cross_entropy(y,labels,2,&loss,dy) == NL_OK);
    REQUIRE(nl_dense_backward(x,w,dy,dx,dw,db) == NL_OK);
    if (!emit) return loss + dw.data[0];
    print_matrix(y); printf(" %.17g",loss);
    print_matrix(dy); print_matrix(dx); print_matrix(dw); print_matrix(db);
    MATRIX(a,2,3);
    MATRIX(da,2,3);
    const nl_activation kinds[] = {NL_RELU, NL_TANH, NL_SIGMOID};
    for (size_t i = 0; i < 3; ++i) {
        REQUIRE(nl_activate(x,kinds[i],a) == NL_OK);
        REQUIRE(nl_activate_backward(x,x,kinds[i],da) == NL_OK);
        print_matrix(a); print_matrix(da);
    }
    const size_t ids[] = {2,0,2};
    MATRIX(e,3,2);
    MATRIX(de,3,2);
    REQUIRE(nl_embedding(w,ids,3,e) == NL_OK);
    REQUIRE(nl_embedding_backward(ids,3,w,de) == NL_OK);
    print_matrix(e); print_matrix(de); putchar('\n');
    return loss;
}

int main(int argc, char **argv) {
    double v[14] = {1,2,3,4,5,6,0.5,-0.5,-1,1,0.5,-0.5,0,0};
    if (argc == 2 && strcmp(argv[1],"--bench") == 0) {
        clock_t start = clock();
        double sum = 0;
        for (size_t i = 0; i < 10000; ++i) sum += run(v,0);
        REQUIRE(fabs(sum-10000*(log(2)+0.75)) < 1e-6);
        printf("C 10000 dense/loss/backward %.6f CPU seconds checksum %.10g\n",
               (double)(clock()-start)/CLOCKS_PER_SEC,sum);
        return 0;
    }
    unit();
    while (scanf("%lf",v) == 1) {
        for (size_t i = 1; i < 14; ++i) REQUIRE(scanf("%lf",v+i) == 1);
        run(v,1);
    }
    return feof(stdin) ? 0 : 1;
}
