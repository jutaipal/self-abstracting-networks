/* Local or frozen heads, same width and per-parameter rates as item_fit.c.
   Input x is densely packed, unlike the padded buffer in item_fit.c. */
#include <math.h>
enum {K=8, D=4, H=6, R=2, MAX=256};
typedef struct {double w[2][K][D][H], q[2][K][H][R];} Local;

void local_steps(Local *p, int b, const double x[2][K*b][D], int n,
                 const int *ii, const int *jj, const double *y, int steps,
                 double rate, double head_rate, double ridge) {
    for (int t=0;t<steps;t++) {
        Local grad={0};
        double a[2][MAX][H], z[2][MAX][R]={0}, dz[2][MAX][R]={0};
        for (int s=0;s<2;s++) for (int i=0;i<K*b;i++) {
            int k=i/b;
            for (int h=0;h<H;h++) {
                double v=0;
                for (int d=0;d<D;d++) v+=x[s][i][d]*p->w[s][k][d][h];
                a[s][i][h]=tanh(v);
                for (int r=0;r<R;r++) z[s][i][r]+=a[s][i][h]*p->q[s][k][h][r];
            }
        }
        for (int e=0;e<n;e++) {
            int i=ii[e], j=jj[e];
            double err=(64.0/n)*(y[e]-z[0][i][0]*z[1][j][0]-z[0][i][1]*z[1][j][1]);
            for (int r=0;r<R;r++) {
                dz[0][i][r]+=err*z[1][j][r];
                dz[1][j][r]+=err*z[0][i][r];
            }
        }
        for (int s=0;s<2;s++) for (int i=0;i<K*b;i++) {
            int k=i/b;
            for (int h=0;h<H;h++) {
                double v=0;
                for (int r=0;r<R;r++) {
                    grad.q[s][k][h][r]+=a[s][i][h]*dz[s][i][r];
                    v+=p->q[s][k][h][r]*dz[s][i][r];
                }
                v*=1-a[s][i][h]*a[s][i][h];
                for (int d=0;d<D;d++) grad.w[s][k][d][h]+=x[s][i][d]*v;
            }
        }
        for (int s=0;s<2;s++) for (int k=0;k<K;k++) for (int h=0;h<H;h++) {
            for (int d=0;d<D;d++)
                p->w[s][k][d][h]+=rate*(grad.w[s][k][d][h]-ridge*p->w[s][k][d][h]);
            for (int r=0;r<R;r++)
                p->q[s][k][h][r]+=head_rate*(grad.q[s][k][h][r]-ridge*p->q[s][k][h][r]);
        }
    }
}
