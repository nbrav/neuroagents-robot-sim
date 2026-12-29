// Float64 closed-loop truncated BPTT and rate E-prop for the detailed replica.
#include <math.h>
#include <mujoco/mujoco.h>
#include <stddef.h>
#include <stdlib.h>
enum { H = 32, I = 6 };
typedef struct {
    double wi[H][I], bi[H], wh[H][H], wo[2][H], bo[2];
} Net;
typedef struct {
    double x[4], h[H], u[2], tip[2], contact;
} State;
typedef struct {
    double a[16], b[8], z[I], gx[4], gu[2];
} Tape;
// Match the contiguous float64 buffers passed by engine.segment.
_Static_assert(sizeof(Net) == 1314 * sizeof(double), "Unexpected parameter layout");
_Static_assert(sizeof(State) == 41 * sizeof(double), "Unexpected state layout");
#include "eligibility.h"

// Training-specific working storage. Both methods also share the state log.
size_t workspace_bytes(int mode, int length) {
    return mode == 2 ? sizeof(Eligibility) : (length + 1) * sizeof(Tape);
}
int rollout(mjModel *m, mjData *d, int start, int stop, int delay, int train, Net *w, Net *g,
            State *s, double *scale, double (*ref)[2], double (*cmd)[2], double *loss) {
    if (m->nsite < 1 || m->nq != 2 || m->nv != 2 || m->nu != 2 || m->na != 0 ||
        mj_version() != mjVERSION_HEADER)
        return 1;
    // 0 evaluates, 1 differentiates the rollout, 2 accumulates local traces.
    if (train < 0 || train > 2)
        return 4;
    Tape *t = train == 1 ? calloc(stop - start + 1, sizeof(Tape)) : NULL;
    Eligibility *tr = train == 2 ? calloc(1, sizeof(Eligibility)) : NULL;
    if (train && !t && !tr)
        return 2;
    *loss = 0;
    for (int k = start; k < stop; k++) {
        State *now = s + k, *next = now + 1;
        double z[I];
        for (int a = 0; a < 2; a++) {
            z[a] = ref[k][a] / scale[a];
            z[2 + a] = k >= delay ? 3 * s[k - delay].x[a] / scale[a] : 0;
            z[4 + a] = k >= delay ? 3 * s[k - delay].x[a + 2] / scale[2 + a] : 0;
        }
        for (int j = 0; j < H; j++) {
            double acc = w->bi[j];
            for (int i = 0; i < I; i++)
                acc += w->wi[j][i] * z[i];
            for (int i = 0; i < H; i++)
                acc += w->wh[j][i] * now->h[i];
            next->h[j] = tanh(acc);
        }
        if (train)
            mj_resetData(m, d);
        for (int a = 0; a < 2; a++) {
            double acc = w->bo[a];
            for (int i = 0; i < H; i++)
                acc += w->wo[a][i] * next->h[i];
            d->ctrl[a] = next->u[a] = scale[4 + a] * tanh(acc);
            d->qpos[a] = now->x[a];
            d->qvel[a] = now->x[a + 2];
        }
        if (t) {
            Tape *v = t + k - start;
            for (int i = 0; i < I; i++)
                v->z[i] = z[i];
            mj_forward(m, d);
            mjd_transitionFD(m, d, 1e-6, 1, v->a, v->b, NULL, NULL);
        }
        next->contact = d->ncon > 0;
        mj_step(m, d);
        if (!train) {
            mj_forward(m, d);
            for (int a = 0; a < 2; a++)
                next->tip[a] = d->site_xpos[1 + a];
        }
        for (int a = 0; a < 2; a++) {
            next->x[a] = d->qpos[a];
            next->x[a + 2] = d->qvel[a];
            if (!isfinite(d->qpos[a]) || !isfinite(d->qvel[a]) || fabs(d->qvel[a]) > 200) {
                free(t);
                free(tr);
                return 3;
            }
            double e = (3 * next->x[a] - cmd[k][a]) / scale[a];
            double u = next->u[a] / scale[4 + a], du = (next->u[a] - now->u[a]) / scale[4 + a];
            *loss += .5 * (e * e + 1e-4 * (u * u + du * du));
            if (t) {
                Tape *v = t + k - start;
                v[1].gx[a] += 3 * e / scale[a];
                v[1].gu[a] += 1e-4 * (u + du) / scale[4 + a];
                v->gu[a] -= 1e-4 * du / scale[4 + a];
            }
        }
        if (tr)
            eprop_step(tr, w, g, now, next, z, scale, cmd[k]);
    }
    free(tr);
    *loss /= (stop - start);
    if (!t)
        return 0;
    // State adjoints also receive gradients from later delayed observations.
    double dh[H] = {0};
    for (int k = stop - 1; k >= start; k--) {
        Tape *v = t + k - start;
        State *now = s + k, *next = now + 1;
        double prev[H] = {0}, dz[I] = {0};
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++)
                v->gx[j] += v->a[4 * i + j] * v[1].gx[i];
            for (int j = 0; j < 2; j++)
                v[1].gu[j] += v->b[2 * i + j] * v[1].gx[i];
        }
        for (int a = 0; a < 2; a++) {
            double u = next->u[a] / scale[4 + a];
            double da = v[1].gu[a] * scale[4 + a] * (1 - u * u);
            g->bo[a] += da;
            for (int i = 0; i < H; i++) {
                g->wo[a][i] += da * next->h[i];
                dh[i] += da * w->wo[a][i];
            }
        }
        for (int j = 0; j < H; j++) {
            double da = dh[j] * (1 - next->h[j] * next->h[j]);
            g->bi[j] += da;
            for (int i = 0; i < I; i++) {
                g->wi[j][i] += da * v->z[i];
                dz[i] += da * w->wi[j][i];
            }
            for (int i = 0; i < H; i++) {
                g->wh[j][i] += da * now->h[i];
                prev[i] += da * w->wh[j][i];
            }
        }
        for (int i = 0; i < H; i++)
            dh[i] = prev[i];
        if (k - delay >= start)
            for (int i = 0; i < 4; i++)
                v[-delay].gx[i] += 3 * dz[2 + i] / scale[i];
    }
    free(t);
    return 0;
}
