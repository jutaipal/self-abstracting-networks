/* Sparse full-batch version of hierarchy_validation.refit.
   Each response is evaluated once per step per model. */
#include <math.h>
#include <string.h>
enum { K=8, D=4, H=6, R=2, MAX=256 };
typedef struct { double w[2][K][D][H], q[H][R], l[2][K][D][R]; } Model;

void advance(Model *p, const double x[2][MAX][D], const int *ii,
             const int *jj, const double *labels, int b, int count, int steps,
             double rate, double head_rate, double ridge) {
    int n=K*b;
    const double scale=64.0/count;
    for (int t=0;t<steps;t++) {
        Model g={0};
        double a[2][MAX][H], f[2][MAX][4]={0}, df[2][MAX][4]={0};
        for (int s=0;s<2;s++) for (int i=0;i<n;i++) {
            int k=i/b;
            for (int h=0;h<H;h++) {
                double z=0;
                for (int d=0;d<D;d++) z+=x[s][i][d]*p->w[s][k][d][h];
                a[s][i][h]=tanh(z);
                for (int r=0;r<R;r++) f[s][i][r]+=a[s][i][h]*p->q[h][r];
            }
            for (int d=0;d<D;d++) for (int r=0;r<R;r++)
                f[s][i][2+r]+=x[s][i][d]*p->l[s][k][d][r];
        }
        for (int e=0;e<count;e++) {
            int i=ii[e], j=jj[e];
            for (int r=0;r<4;r+=2) {
                double err=scale*(labels[e]-f[0][i][r]*f[1][j][r]-f[0][i][r+1]*f[1][j][r+1]);
                for (int m=r;m<r+2;m++) {
                    df[0][i][m]+=err*f[1][j][m];
                    df[1][j][m]+=err*f[0][i][m];
                }
            }
        }
        for (int s=0;s<2;s++) for (int i=0;i<n;i++) {
            int k=i/b;
            for (int h=0;h<H;h++) {
                double z=0;
                for (int r=0;r<R;r++) {
                    g.q[h][r]+=a[s][i][h]*df[s][i][r];
                    z+=df[s][i][r]*p->q[h][r];
                }
                z*=1-a[s][i][h]*a[s][i][h];
                for (int d=0;d<D;d++) g.w[s][k][d][h]+=x[s][i][d]*z;
            }
            for (int d=0;d<D;d++) for (int r=0;r<R;r++)
                g.l[s][k][d][r]+=x[s][i][d]*df[s][i][2+r];
        }
        for (int s=0;s<2;s++) for (int k=0;k<K;k++) for (int d=0;d<D;d++) {
            for (int h=0;h<H;h++)
                p->w[s][k][d][h]+=rate*(g.w[s][k][d][h]-ridge*p->w[s][k][d][h]);
            for (int r=0;r<R;r++)
                p->l[s][k][d][r]+=rate*(g.l[s][k][d][r]-ridge*p->l[s][k][d][r]);
        }
        for (int h=0;h<H;h++) for (int r=0;r<R;r++)
            p->q[h][r]+=head_rate*(g.q[h][r]-ridge*p->q[h][r]);
    }
}
