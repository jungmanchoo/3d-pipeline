#include <math.h>
void gwn(int np,const double*p,int nt,const int*t,const double*v,double*o){for(int i=0;i<np;i++){double s=0;for(int j=0;j<nt;j++){double a[3],b[3],c[3];for(int k=0;k<3;k++){a[k]=v[3*t[3*j]+k]-p[3*i+k];b[k]=v[3*t[3*j+1]+k]-p[3*i+k];c[k]=v[3*t[3*j+2]+k]-p[3*i+k];}
double A=sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]),B=sqrt(b[0]*b[0]+b[1]*b[1]+b[2]*b[2]),C=sqrt(c[0]*c[0]+c[1]*c[1]+c[2]*c[2]);
double d=a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]);
double e=A*B*C+(a[0]*b[0]+a[1]*b[1]+a[2]*b[2])*C+(b[0]*c[0]+b[1]*c[1]+b[2]*c[2])*A+(c[0]*a[0]+c[1]*a[1]+c[2]*a[2])*B;s+=2*atan2(d,e);}o[i]=s/12.566370614359172;}}
