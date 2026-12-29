// Rate E-prop for the two direct torque outputs of MotorRNN.
// Each cell retains only its local self-connection in the eligibility recursion.
// The actuator traces approximate how recent motor actions influence position.
typedef struct {
    Net local, filtered[2], previous[2];
} Eligibility;

static inline void trace_row(double *grad, double *local, double *filtered, double *previous,
                             const double *input, int n, double slope, double self,
                             double projection, double error, double effort, double change,
                             int update_local) {
    // 1 ms updates, 50 ms time constant, unit DC gain.
    const double beta = 0.9801986733067553;
    for (int i = 0; i < n; i++) {
        if (update_local)
            local[i] = slope * (input[i] + self * local[i]);
        double dz = projection * (local ? local[i] : input[i]);
        filtered[i] = beta * filtered[i] + (1 - beta) * dz;
        grad[i] += error * filtered[i] + effort * dz + change * (dz - previous[i]);
        previous[i] = dz;
    }
}

static void eprop_step(Eligibility *tr, const Net *w, Net *g, const State *now, const State *next,
                       const double *z, const double *scale, const double *cmd) {
    const double one = 1;
    for (int a = 0; a < 2; a++) {
        Net *f = tr->filtered + a, *p = tr->previous + a;
        double u = next->u[a] / scale[4 + a], slope = 1 - u * u;
        double du = u - now->u[a] / scale[4 + a];
        // Scale the signed normalized angle error by the inverse P gain.
        // This is a causal proxy for plant sensitivity, not a plant derivative.
        double err = (3 * next->x[a] - cmd[a]) / scale[a] * scale[4 + a] / (.18 * scale[a]);
        double effort = 1e-4 * u, change = 1e-4 * du;
        trace_row(g->wo[a], NULL, f->wo[a], p->wo[a], next->h, H, 0, 0, slope, err, effort, change,
                  0);
        trace_row(&g->bo[a], NULL, &f->bo[a], &p->bo[a], &one, 1, 0, 0, slope, err, effort, change,
                  0);
        for (int j = 0; j < H; j++) {
            double dh = 1 - next->h[j] * next->h[j], self = w->wh[j][j];
            // Symmetric feedback uses the actual readout weight. Advance the
            // shared hidden eligibility once, then reuse it for the second output.
            double proj = slope * w->wo[a][j];
            trace_row(g->wi[j], tr->local.wi[j], f->wi[j], p->wi[j], z, I, dh, self, proj, err,
                      effort, change, !a);
            trace_row(g->wh[j], tr->local.wh[j], f->wh[j], p->wh[j], now->h, H, dh, self, proj, err,
                      effort, change, !a);
            trace_row(&g->bi[j], &tr->local.bi[j], &f->bi[j], &p->bi[j], &one, 1, dh, self, proj,
                      err, effort, change, !a);
        }
    }
}
