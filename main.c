#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "nn.h"

int main(void) {
    srand(42);

    int n = 768, d = 8;
    double *X = malloc(n * d * sizeof(double));
    int *y = malloc(n * sizeof(int));

    int n_train = (int)(n * 0.8);
    int n_test = n - n_train;

    double *mean = malloc(d * sizeof(double));
    double *std = malloc(d * sizeof(double));
    zscore_fit(X, n_train, d, mean, std);
    zscore_apply(X, n, d, mean, std);

    Net net;
    net_init(&net, d, 12);

    double lr = 0.05;
    int epochs = 300;

    for (int e = 0; e < epochs; e++) {
        double total_loss = 0.0;
        for (int i = 0; i < n_train; i++) {
            double p = forward(&net, &X[i * d]);
            double eps = 1e-12;
            total_loss -= y[i] * log(p + eps) + (1 - y[i]) * log(1 - p + eps);
            backward(&net, &X[i * d], (double)y[i], lr);
        }
        if ((e + 1) % 50 == 0)
            printf("epoch %3d loss %.4f\n", e + 1, total_loss / n_train);
    }

    int tp = 0, fp = 0, fn = 0, tn = 0;
    for (int i = n_train; i < n; i++) {
        double p = forward(&net, &X[i * d]);
        int pred = (p >= 0.5) ? 1 : 0;
        if (pred == 1 && y[i] == 1) tp++;
        else if (pred == 1 && y[i] == 0) fp++;
        else if (pred == 0 && y[i] == 1) fn++;
        else tn++;
    }

    double acc = (double)(tp + tn) / n_test;
    double prec = (tp + fp) ? (double)tp / (tp + fp) : 0.0;
    double rec = (tp + fn) ? (double)tp / (tp + fn) : 0.0;

    printf("test accuracy %.2f precision %.2f recall %.2f\n", acc, prec, rec);

    net_free(&net);
    free(X); free(y); free(mean); free(std);
    return 0;
}
