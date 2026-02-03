#include<iostream>
#include<fstream>
#include<cstdlib>
#include<cstdio>
#include<cmath>
#include <chrono>
#include <omp.h>
// プログラムの冒頭に追加
#define drand48() ((double)rand() / RAND_MAX)
#define srand48(x) srand(x)

using namespace std;

static const int NMAX = 16384;

static double xtmp[NMAX][3];
static double k[NMAX][3], k1[NMAX][3], k2[NMAX][3], k3[NMAX][3], k4[NMAX][3];
static double l[NMAX][3], l1[NMAX][3], l2[NMAX][3], l3[NMAX][3], l4[NMAX][3];



void genIC( double (*x)[3], const int n){

  for( int i=0; i<n; i++){
    double r[3];
    double r2 = 0.0;
    do{
      r[0] = drand48()*2.0 - 1.0;
      r[1] = drand48()*2.0 - 1.0;
      r[2] = drand48()*2.0 - 1.0;
      r2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
    }while( r2 >= 1.0);
    x[i][0] = r[0];
    x[i][1] = r[1];
    x[i][2] = r[2];
  }

}



double Gaussian(){

  double x, y, r2;

  do{
    x = 2.0*drand48() - 1.0;
    y = 2.0*drand48() - 1.0;
    r2 = x*x + y*y;
  }while( r2 >= 1.0 || r2==0.0);

  return sqrt(-2.0*log(r2)/r2)*x;

}

//v2
void gravity(double (*x)[3], double *m, double (*a)[3], double *p, const double eps2, const int n) {

    for(int i=0; i<n; i++) {
        a[i][0] = a[i][1] = a[i][2] = p[i] = 0.0;
    }

    for(int i=0; i<n; i++) {
        for(int j=i+1; j<n; j++) {
            double dx = x[j][0] - x[i][0];
            double dy = x[j][1] - x[i][1];
            double dz = x[j][2] - x[i][2];
            double r2 = dx*dx + dy*dy + dz*dz + eps2;

            double rinv = 1.0 / sqrt(r2);
            double r3inv = rinv * rinv * rinv;

            double m_j_r3inv = m[j] * r3inv;
            a[i][0] += m_j_r3inv * dx;
            a[i][1] += m_j_r3inv * dy;
            a[i][2] += m_j_r3inv * dz;
            p[i]    -= m[j] * rinv;

            double m_i_r3inv = m[i] * r3inv;
            a[j][0] -= m_i_r3inv * dx;
            a[j][1] -= m_i_r3inv * dy;
            a[j][2] -= m_i_r3inv * dz;
            p[j]    -= m[i] * rinv;
        }
    }
}

/*v1
void gravity( double (*x)[3], double *m, double (*a)[3], double *p, const double eps2, const int n){

  #pragma omp parallel for
  for( int i=0; i<n; i++){
    a[i][0] = a[i][1] = a[i][2] = p[i] = 0.0;
    for( int j=0; j<n; j++){
      if( i==j )  continue;
      double dx = x[i][0] - x[j][0];
      double dy = x[i][1] - x[j][1];
      double dz = x[i][2] - x[j][2];
      double r2 = dx*dx + dy*dy + dz*dz + eps2;
      double rinv = 1.0 / sqrt(r2);
      double mjr3inv = m[j] * rinv * rinv * rinv;
      a[i][0] -= mjr3inv * dx;
      a[i][1] -= mjr3inv * dy;
      a[i][2] -= mjr3inv * dz;
      p[i]    -= m[j] * rinv;
    }
  }
}
*/

double energy( double (*v)[3], double *m, double *p, const int n){

  double psum = 0.0;
  double ksum = 0.0;
  for( int i=0; i<n; i++){
    psum += m[i] * p[i];
    ksum += m[i] * (v[i][0]*v[i][0] + v[i][1]*v[i][1] + v[i][2]*v[i][2]);
  }

  return 0.5*psum + 0.5*ksum;

}



void runge4( double (*x)[3], double (*v)[3], double *m, double (*a)[3], double *p,
	     const double eps2, const double dt, const int n){


  gravity( x, m, a, p, eps2, n);
  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k1[i][j] = v[i][j] * dt;
      l1[i][j] = a[i][j] * dt;
      xtmp[i][j] = x[i][j] + k1[i][j]*0.5;
    }
  }

  gravity( xtmp, m, a, p, eps2, n);
  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k2[i][j] = (v[i][j] + l1[i][j]*0.5) * dt;
      l2[i][j] = a[i][j] * dt;
      xtmp[i][j] = x[i][j] + k2[i][j]*0.5;
    }
  }

  gravity( xtmp, m, a, p, eps2, n);
  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k3[i][j] = (v[i][j] + l2[i][j]*0.5) * dt;
      l3[i][j] = a[i][j] * dt;
      xtmp[i][j] = x[i][j] + k3[i][j];
    }
  }

  gravity( xtmp, m, a, p, eps2, n);
  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k4[i][j] = (v[i][j] + l3[i][j]) * dt;
      l4[i][j] = a[i][j] * dt;
    }
  }

  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k[i][j] =( k1[i][j] + 2.0*k2[i][j] + 2.0*k3[i][j] + k4[i][j]) / 6.0;
      l[i][j] =( l1[i][j] + 2.0*l2[i][j] + 2.0*l3[i][j] + l4[i][j]) / 6.0;
    }
  }

  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      x[i][j] += k[i][j];
      v[i][j] += l[i][j];
    }
  }

}



void runge2( double (*x)[3], double (*v)[3], double *m, double (*a)[3], double *p,
	     const double eps2, const double dt, const int n){

  gravity( x, m, a, p, eps2, n);
  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k1[i][j] = v[i][j] * dt;
      l1[i][j] = a[i][j] * dt;
      xtmp[i][j] = x[i][j] + k1[i][j];
    }
  }

  gravity( xtmp, m, a, p, eps2, n);
  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k2[i][j] = (v[i][j] + l1[i][j]) * dt;
      l2[i][j] = a[i][j] * dt;
    }
  }

  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      k[i][j] = 0.5 * ( k1[i][j] + k2[i][j]);
      l[i][j] = 0.5 * ( l1[i][j] + l2[i][j]);
    }
  }

  for( int i=0; i<n; i++){
    for( int j=0; j<3; j++){
      x[i][j] += k[i][j];
      v[i][j] += l[i][j];
    }
  }

}



void dump( double (*x)[3], double (*v)[3], const int n, const char *outfile){

  ofstream fout( outfile, ios::out);
  for( int i=0; i<n; i++){
    fout << x[i][0] << "\t" << x[i][1] << "\t" << x[i][2] << "\t"
	 << v[i][0] << "\t" << v[i][1] << "\t" << v[i][2] << endl;
  }
  fout.close();

}

int main(){
  double x[NMAX][3];
  double v[NMAX][3];
  double a[NMAX][3];
  double m[NMAX];
  double p[NMAX];
  int n;
  double eps, sigma, dt, tend, dtsnap;
  char outdir[256];
  char outfile[256];

  omp_set_num_threads(12);
  cerr << "input n, eps, sigma, dt, tend, dtsnap, outdir" << endl;
  if(!(cin >> n >> eps >> sigma >> dt >> tend >> dtsnap >> outdir)){
      cerr << "Error: Input failed! Please check input.txt format." << endl;
      return 1;
  }
  cerr << n << "\t" << eps << "\t" << sigma << "\t" << dt << "\t" << tend << "\t" << dtsnap << "\t" << outdir << endl;


  auto start_time = std::chrono::high_resolution_clock::now();

  srand48(1);
  genIC( x, n);
  for( int i=0; i<n; i++){
    m[i] = 1.0 / (double)n;
    v[i][0] = sigma * Gaussian();
    v[i][1] = sigma * Gaussian();
    v[i][2] = sigma * Gaussian();
  }

  sprintf( outfile, "%s/ini.dat", outdir);
  dump( x, v, n, outfile);

  double eps2 = eps * eps;
  gravity( x, m, a, p, eps2, n);
  double e0 = energy( v, m, p, n);

  int nstep = 0;
  double tnow = 0.0;
  cout << nstep << "\t" << tnow << "\t" << e0 << "\t 0.0" << endl;
  double tsnap = dtsnap;

  while( tnow < tend){
    runge2( x, v, m, a, p, eps2, dt, n);
    //runge4( x, v, m, a, p, eps2, dt, n);
    gravity( x, m, a, p, eps2, n);
    double e = energy( v, m, p, n);
    tnow += dt;
    nstep ++;
    cout << nstep << "\t" << tnow << "\t" << e << "\t" << fabs((e-e0)/e0) << endl;
    if( tnow >= tsnap){
      sprintf( outfile, "%s/%lf.dat", outdir, tsnap);
      dump( x, v, n, outfile);
      tsnap += dtsnap;
    }
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> diff = end_time - start_time;

  // cerr に出すことで、標準出力のリダイレクトに邪魔されずコンソールに表示されます
  cerr << "========================================" << endl;
  cerr << "Total Execution Time: " << diff.count() << " seconds" << endl;
  cerr << "========================================" << endl;

  return 0;
}
