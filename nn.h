#ifndef NN_H
#define NN_H

#include <stdlib.h>
#include <math.h>

typedef struct {
    int d;              /* число входных признаков */
    int h;              /* число нейронов скрытого слоя */
    double *W1;         /* матрица весов скрытого слоя */
    double *b1;         /* смещения скрытого слоя */
    double *w2;         /* веса выходного слоя */
    double b2;          /* смещение выходного нейрона */
    double *hidden;     /* буфер активаций */
    double *z1;         /* буфер линейных выходов */
    double output;      /* выход сети */
} Net;

void net_init(Net *net, int d, int h);
void net_free(Net *net);
double forward(Net *net, const double *x);
void backward(Net *net, const double *x, double y, double lr);
void zscore_fit(double *data, int n, int d, double *mean, double *std);
void zscore_apply(double *data, int n, int d, const double *mean, const double *std);

#endif
