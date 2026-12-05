#include "nn.h"

static double he_rand(int fan_in) {
    double limit = sqrt(6.0 / fan_in);
    return ((double)rand() / RAND_MAX) * 2.0 * limit - limit;
}

void net_init(Net *net, int d, int h) {
    net->d = d;
    net->h = h;
    net->W1 = malloc(h * d * sizeof(double));
    net->b1 = malloc(h * sizeof(double));
    net->w2 = malloc(h * sizeof(double));
    net->hidden = malloc(h * sizeof(double));
    net->z1 = malloc(h * sizeof(double));
    
    for (int i = 0; i < h; i++) {
        net->b1[i] = 0.0;
        net->w2[i] = he_rand(h);
        for (int j = 0; j < d; j++)
            net->W1[i * d + j] = he_rand(d);
    }
    net->b2 = 0.0;
    net->output = 0.0;
}

void net_free(Net *net) {
    free(net->W1);
    free(net->b1);
    free(net->w2);
    free(net->hidden);
    free(net->z1);
}

double forward(Net *net, const double *x) {
    for (int i = 0; i < net->h; i++) {
        double s = net->b1[i];
        for (int j = 0; j < net->d; j++)
            s += net->W1[i * net->d + j] * x[j];
        net->z1[i] = s;
        net->hidden[i] = (s > 0.0) ? s : 0.0;
    }
    
    double s = net->b2;
    for (int i = 0; i < net->h; i++)
        s += net->w2[i] * net->hidden[i];
        
    net->output = 1.0 / (1.0 + exp(-s));
    return net->output;
}

void backward(Net *net, const double *x, double y, double lr) {
    double delta_out = net->output - y;
    
    double *gw2 = malloc(net->h * sizeof(double));
    for (int i = 0; i < net->h; i++)
        gw2[i] = delta_out * net->hidden[i];
        
    double *dh = malloc(net->h * sizeof(double));
    for (int i = 0; i < net->h; i++) {
        double relu_grad = (net->z1[i] > 0.0) ? 1.0 : 0.0;
        dh[i] = delta_out * net->w2[i] * relu_grad;
    }
    
    for (int i = 0; i < net->h; i++)
        net->w2[i] -= lr * gw2[i];
    net->b2 -= lr * delta_out;
    
    for (int i = 0; i < net->h; i++) {
        for (int j = 0; j < net->d; j++)
            net->W1[i * net->d + j] -= lr * dh[i] * x[j];
        net->b1[i] -= lr * dh[i];
    }
    
    free(gw2);
    free(dh);
}

void zscore_fit(double *data, int n, int d, double *mean, double *std) {
    for (int j = 0; j < d; j++) {
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += data[i * d + j];
        mean[j] = sum / n;
        
        double sq = 0.0;
        for (int i = 0; i < n; i++) {
            double diff = data[i * d + j] - mean[j];
            sq += diff * diff;
        }
        std[j] = sqrt(sq / n);
        if (std[j] < 1e-8) std[j] = 1.0;
    }
}

void zscore_apply(double *data, int n, int d, const double *mean, const double *std) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++)
            data[i * d + j] = (data[i * d + j] - mean[j]) / std[j];
}
