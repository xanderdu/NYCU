#pragma once
#include <math.h>
namespace lab7 {
#include "tcn_weights.inc"
constexpr int R=L/2;
inline float sq(float v){return v*v;}
inline float clamp(float x,float a){return x>a?a:(x< -a?-a:x);}
inline void features(const float *a,const float *p,float *v){
 if(a[54]<=0)return;
 for(int i=0;i<12;i++){
  int q=15+3*i;bool good=a[q+2]>=.25f;
  v[24+i]=good;
  if(good)for(int k=0;k<2;k++){
   v[i*2+k]=a[q+k];
   if(p[q+2]>=.25f)v[102+2*i+k]=a[q+k]-p[q+k];
  }
 }
 int n=36;
 for(int i=0;i<12;i++)for(int j=i+1;j<12;j++,n++){
  if(v[24+i]&&v[24+j])v[n]=sqrtf(sq(v[2*i]-v[2*j])+sq(v[2*i+1]-v[2*j+1]));
 }
 if(p[54]>0)for(int j=0;j<4;j++){
  v[126+j]=clamp((a[51+j]-p[51+j])/fmaxf(.05f,p[54]),1);
  v[130+j]=fabsf(v[126+j]);
 }
 v[134]=a[53]/fmaxf(.03f,a[54]);
 const int joints[6][3]={{0,2,4},{1,3,5},{6,8,10},{7,9,11},{0,6,8},{1,7,9}};
 for(int i=0;i<6;i++){
  int u=joints[i][0],b=joints[i][1],w=joints[i][2];
  if(v[24+u]&&v[24+b]&&v[24+w]){
   float x=v[2*u]-v[2*b],y=v[2*u+1]-v[2*b+1],z=v[2*w]-v[2*b],h=v[2*w+1]-v[2*b+1];
   v[135+i]=(x*z+y*h)/fmaxf(1e-6f,sqrtf(x*x+y*y)*sqrtf(z*z+h*h));
  }
 }
 for(int i=0;i<141;i++)v[i]=clamp((v[i]-mu[i])/sd[i],4);
 v[141]=1;
}
// Fused convolution, batch normalization and ReLU. Input is time-major.
template<int C,int D>
inline void layer(const float x[][C],const float *w,const float *b,float y[][48]){
 for(int t=0;t<L;t++){
  for(int j=0;j<48;j++)y[t][j]=b[j];
  for(int k=0;k<3;k++){
   int s=t+(k-1)*D;if(s<0||s>=L)continue;
   for(int i=0;i<C;i++){
    const float u=x[s][i];if(u==0)continue;const float *a=w+(k*C+i)*48;
    for(int j=0;j<48;j++)y[t][j]+=u*a[j];
   }
  }
  for(int j=0;j<48;j++)if(y[t][j]<0)y[t][j]=0;
 }
}
inline void classify(const float x[][55],float *prob){
 float a[L][142]={},b[L][48],c[L][48];int present=0;
 for(int i=0;i<L;i++){
  features(x[i+1],x[i],a[i]);present+=a[i][141]>0;
 }
 layer<142,1>(a,w0,b0,b);layer<48,2>(b,w1,b1,c);layer<48,4>(c,w2,b2,b);
 float f[144]={};
 for(int j=0;j<48;j++){
  f[j]=b[R][j];
  for(int t=0;t<L;t++)if(a[t][141]>0){
   f[j+48]+=b[t][j];if(b[t][j]>f[j+96])f[j+96]=b[t][j];
  }
  f[j+48]/=present?present:1;
 }
 float high=-1e20f,sum=0;
 for(int j=0;j<16;j++){
  float q=b3[j];for(int i=0;i<144;i++)q+=f[i]*w3[144*j+i];prob[j]=q;
  if(q>high)high=q;
 }
 for(int j=0;j<16;j++){prob[j]=expf(prob[j]-high);sum+=prob[j];}
 for(int j=0;j<16;j++)prob[j]/=sum;
}
inline bool active(const float x[][55]){
 if(move_cut<=0)return true;
 for(int t=R-2;t<=R+2;t++)for(int j=15;j<=48;j+=3){
  if(x[t][j+2]<.40f||x[t+2][j+2]<.40f)continue;
  if(sq(x[t][j]-x[t+2][j])+sq(x[t][j+1]-x[t+2][j+1])>=sq(move_cut))return true;
 }
 return false;
}
inline int smooth(const float (*p)[16],int n,int t,float& high){
 int a=t>12?t-12:0,b=t+13<n?t+13:n,top=-1;high=-1;
 for(int j=0;j<16;j++){
  double v=0;for(int i=a;i<b;i++)v+=p[i][j];
  float s=float((1.-amount)*p[t][j]+amount*v/(b-a));
  if(s>high){top=j;high=s;}
 }
 return top;
}
}
