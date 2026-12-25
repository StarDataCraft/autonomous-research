/* Exact-grid sequential design simulator.
 * One call runs N independent campaigns of T Bernoulli trials.
 * Every campaign may have its own data-generating curve (ptrue is N x D).
 * RNG: splitmix64, separate streams for design choice and outcomes. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double unif(uint64_t *s) { return (next(s) >> 11) * 0x1.0p-53; }
static inline double H(double p) {
    return (p <= 0 || p >= 1) ? 0 : -(p * log(p) + (1 - p) * log1p(-p));
}

enum { RANDOM = 0, BALANCED = 1, EIG_MODEL = 2, EIG_TOTAL = 3, REPLAY = 4 };

static int least_sampled(const int *n, int D, uint64_t *s) {
    int lo = n[0], c = 0, pick = 0;
    for (int d = 1; d < D; d++) if (n[d] < lo) lo = n[d];
    for (int d = 0; d < D; d++)
        if (n[d] == lo && unif(s) * (++c) < 1.0) pick = d;
    return pick;
}

/* stats per checkpoint: glr, logE(KT/sup), logBF(KT/class), oracle(truth/sup), mse */
#define NSTAT 5
int simulate(int G, int D, int M, const double *P, const int *mid,
             const double *ptrue, int T, int base, double eps, int okind,
             const uint8_t *replay, int nC, const int *ck, int N, uint64_t seed,
             double *pm_out, double *st_out, int *n_out,
             int *k_out, int *best_out, uint8_t *seq_out, uint8_t *y_out)
{
    double *lP = malloc(sizeof(double) * G * D), *lQ = malloc(sizeof(double) * G * D);
    double *HP = malloc(sizeof(double) * G * D), *w = malloc(sizeof(double) * G);
    double *pb = malloc(sizeof(double) * M * D), *hb = malloc(sizeof(double) * D);
    double *wm = malloc(sizeof(double) * M), *U = malloc(sizeof(double) * D);
    int *n = malloc(sizeof(int) * D), *k = malloc(sizeof(int) * D), *cnt = calloc(M, sizeof(int));
    if (!lP || !lQ || !HP || !w || !pb || !hb || !wm || !U || !n || !k || !cnt) return 1;
    for (int g = 0; g < G; g++) cnt[mid[g]]++;
    for (int i = 0; i < G * D; i++) { lP[i] = log(P[i]); lQ[i] = log1p(-P[i]); HP[i] = H(P[i]); }

    for (int c = 0; c < N; c++) {
        uint64_t sm = seed + 0xD1B54A32D192ED03ULL * (uint64_t)(c + 1);
        uint64_t sd = next(&sm), sy = next(&sm);
        const double *pt = ptrue + (size_t)c * D;
        memset(n, 0, sizeof(int) * D); memset(k, 0, sizeof(int) * D);
        for (int g = 0; g < G; g++) w[g] = 1.0 / (M * cnt[mid[g]]);
        double logev = 0; int ci = 0;
        for (int t = 0; t < T; t++) {
            int d, kind = base;
            if (eps > 0 && unif(&sd) < eps) kind = okind;
            if (kind == REPLAY) d = replay[(size_t)c * T + t];
            else if (kind == RANDOM) d = (int)(unif(&sd) * D);
            else if (kind == BALANCED) d = least_sampled(n, D, &sd);
            else {
                memset(pb, 0, sizeof(double) * M * D); memset(wm, 0, sizeof(double) * M);
                memset(hb, 0, sizeof(double) * D);
                for (int g = 0; g < G; g++) {
                    double wg = w[g]; double *q = pb + mid[g] * D; const double *p = P + (size_t)g * D;
                    wm[mid[g]] += wg;
                    for (int j = 0; j < D; j++) q[j] += wg * p[j];
                    if (kind == EIG_TOTAL) { const double *h = HP + (size_t)g * D;
                        for (int j = 0; j < D; j++) hb[j] += wg * h[j]; }
                }
                double best = -1; d = 0; int ties = 0;
                for (int j = 0; j < D; j++) {
                    double mix = 0, cond = 0;
                    for (int m = 0; m < M; m++) {
                        mix += pb[m * D + j];
                        if (kind == EIG_MODEL && wm[m] > 1e-300) cond += wm[m] * H(pb[m * D + j] / wm[m]);
                    }
                    if (kind == EIG_TOTAL) cond = hb[j];
                    U[j] = H(mix) - cond;
                    if (U[j] > best) best = U[j];
                }
                for (int j = 0; j < D; j++)
                    if (U[j] >= best - 1e-13 && unif(&sd) * (++ties) < 1.0) d = j;
            }
            int y = unif(&sy) < pt[d];
            n[d]++; k[d] += y;
            if (seq_out) seq_out[(size_t)c * T + t] = (uint8_t)d;
            if (y_out) y_out[(size_t)c * T + t] = (uint8_t)y;
            double z = 0;
            for (int g = 0; g < G; g++) { double p = P[(size_t)g * D + d]; w[g] *= y ? p : 1 - p; z += w[g]; }
            logev += log(z); double iz = 1 / z;
            for (int g = 0; g < G; g++) { double v = w[g] * iz; w[g] = v < 1e-200 ? 0 : v; } /* avoid slow denormals */

            if (ci < nC && t + 1 == ck[ci]) {
                size_t o = (size_t)c * nC + ci;
                int gbest = 0; double sup = -INFINITY, sat = 0, kt = 0, orc = 0, mse = 0;
                for (int g = 0; g < G; g++) {
                    double l = 0; const double *a = lP + (size_t)g * D, *b = lQ + (size_t)g * D;
                    for (int j = 0; j < D; j++) l += k[j] * a[j] + (n[j] - k[j]) * b[j];
                    if (l > sup) { sup = l; gbest = g; }
                }
                for (int j = 0; j < D; j++) {
                    int f = n[j] - k[j];
                    if (k[j]) sat += k[j] * log((double)k[j] / n[j]);
                    if (f) sat += f * log((double)f / n[j]);
                    if (n[j]) kt += lgamma(k[j] + .5) + lgamma(f + .5) - lgamma(n[j] + 1.0) - 2 * lgamma(.5);
                    orc += k[j] * log(pt[j]) + f * log1p(-pt[j]);
                }
                memset(wm, 0, sizeof(double) * M);
                for (int g = 0; g < G; g++) wm[mid[g]] += w[g];
                for (int j = 0; j < D; j++) {
                    double q = 0; for (int g = 0; g < G; g++) q += w[g] * P[(size_t)g * D + j];
                    mse += (q - pt[j]) * (q - pt[j]);
                }
                double *s = st_out + o * NSTAT;
                s[0] = sat - sup; s[1] = kt - sup; s[2] = kt - logev; s[3] = orc - sup; s[4] = mse / D;
                for (int m = 0; m < M; m++) pm_out[o * M + m] = wm[m];
                for (int j = 0; j < D; j++) { n_out[o * D + j] = n[j]; k_out[o * D + j] = k[j]; }
                best_out[o] = gbest;
                ci++;
            }
        }
    }
    free(lP); free(lQ); free(HP); free(w); free(pb); free(hb); free(wm); free(U); free(n); free(k); free(cnt);
    return 0;
}
