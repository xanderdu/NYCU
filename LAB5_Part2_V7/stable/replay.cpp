#include "part2.hpp"
#include <string.h>
#include <time.h>
#include <errno.h>
using namespace lab5p2;
static bool parse(char* s,Detection& d){
 double v[60];char* p=s;
 for(int i=0;i<60;i++){
  errno=0;char* e=nullptr;v[i]=strtod(p,&e);
  if(e==p||errno==ERANGE||!isfinite(v[i])||(i<59&&*e!=','))return false;
  p=e+(i<59?1:0);
 }
 if(p[strspn(p," \t\r\n")])return false;
 for(int i=0;i<4;i++)if(v[i]<0||v[i]>1000000000||v[i]!=floor(v[i]))return false;
 d.frame=(int)v[0];d.track=(int)v[1];d.width=(int)v[2];d.height=(int)v[3];
 for(int j=0;j<4;j++)d.box[j]=(float)v[4+j];
 d.confidence=(float)v[8];
 for(int j=0;j<51;j++)d.pose[j/3][j%3]=(float)v[9+j];
 return valid(d);
}
static double seconds(){
#if defined(__linux__)
 struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
 return t.tv_sec+t.tv_nsec*1e-9;
#else
 return double(clock())/CLOCKS_PER_SEC;
#endif
}
int main(int argc,char** argv){
 if(argc<3||argc>4){fprintf(stderr,"Usage: replay poses.csv result.csv [diagnostic.csv]\n");return 2;}
 double start=seconds();FILE* f=fopen(argv[1],"rb");if(!f){perror(argv[1]);return 2;}
 int n=0,cap=0;Detection* a=nullptr;char line[8192];
 while(fgets(line,sizeof line,f)){
  if(!line[strspn(line," \t\r\n")])continue;
  if(n==cap){
   if(cap>=1048576){fprintf(stderr,"Too many rows\n");fclose(f);free(a);return 2;}
   cap=cap?cap*2:128;
   auto p=(Detection*)realloc(a,sizeof(Detection)*cap);
   if(!p){fclose(f);free(a);return 2;}a=p;
  }
  if(!parse(line,a[n])){fprintf(stderr,"Bad row %d, expected 60 numbers without header\n",n+1);fclose(f);free(a);return 2;}
  ++n;
 }
 bool bad=ferror(f);fclose(f);if(bad||!n){fprintf(stderr,"Empty or unreadable input\n");free(a);return 2;}
 double t=seconds();int err=infer(a,n);double elapsed=seconds()-t;
 if(err){fprintf(stderr,"infer failed %d\n",err);free(a);return 2;}
 if(!write_csv(argv[2],a,n)){perror(argv[2]);free(a);return 2;}
 int emitted=0;
 for(int i=0;i<n;i++){int b[4];emitted+=a[i].label!=15&&rect(a[i],b);}
 printf("detections=%d output=%d classify_s=%.6f replay_s=%.6f (NO Pose or rendering)\n",n,emitted,elapsed,seconds()-start);
 if(argc==4){
  FILE* diag=fopen(argv[3],"wb");if(!diag){free(a);return 2;}
  for(int i=0;i<n;i++)fprintf(diag,"%d,%d,%d,%d\n",a[i].frame,a[i].track,a[i].raw,a[i].label);
  if(fclose(diag)){free(a);return 2;}
 }
 free(a);
 if(!emitted)fprintf(stderr,"Warning: no action rows, not a valid complete submission.\n");
 return 0;
}
