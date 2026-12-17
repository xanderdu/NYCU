#pragma once
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include "tcn.hpp"
// Single-video, offline inference for the V7 temporal classifier.
// Detected boxes and joints are in the coordinate system of the FULL frame.
namespace lab5p2 {
static const char *const labels[16]={"jump_shot","kick_ball","fall_down","push_up",
 "sit_up","lunge","squat","jump_rope","walk","run","sit_down","clap",
 "throw_ball","pick_up","hand_waving","background"};
struct Detection{
 int frame,track,width,height;
 float box[4],confidence,pose[17][3];
 int raw,label; // outputs after inference. 15 means background or filtered
};
struct Row{float f[55];int visible;};
inline bool valid(const Detection& d){
 if(d.width<2||d.height<2||d.frame<1||d.frame>1000000000||d.track<0||
    !isfinite(d.confidence)||d.confidence<0||d.confidence>1)return false;
 for(float v:d.box)if(!isfinite(v))return false;
 for(const auto& p:d.pose)for(float v:p)if(!isfinite(v))return false;
 return d.box[2]>d.box[0]&&d.box[3]>d.box[1]&&d.box[0]<d.width&&d.box[1]<d.height&&d.box[2]>0&&d.box[3]>0;
}
inline Row pack(const Detection& d){
 Row r={};
 double cx=(double(d.box[0])+d.box[2])*.5,cy=(double(d.box[1])+d.box[3])*.5;
 double w=double(d.box[2])-d.box[0],h=double(d.box[3])-d.box[1],scale=fmax(1.,fmax(w,h));
 for(int k=0;k<17;k++){
  const float* p=d.pose[k];if(p[2]<.25f)continue;
  r.f[3*k]=float((p[0]-cx)/scale);r.f[3*k+1]=float((p[1]-cy)/scale);
  r.f[3*k+2]=p[2];++r.visible;
 }
 r.f[51]=float(cx/d.width);r.f[52]=float(cy/d.height);
 r.f[53]=float(w/d.width);r.f[54]=float(h/d.height);return r;
}
inline int cmp(int a,int b){return (a>b)-(a<b);}
inline int by_track(const void* aa,const void* bb){
 const auto &a=*(const Detection*)aa,&b=*(const Detection*)bb;
 return a.track==b.track?cmp(a.frame,b.frame):cmp(a.track,b.track);
}
inline int by_frame(const void* aa,const void* bb){
 const auto &a=*(const Detection*)aa,&b=*(const Detection*)bb;
 return a.frame==b.frame?cmp(a.track,b.track):cmp(a.frame,b.frame);
}
// In-place sort: returned detections ordered by frame, then track.
// Nonzero return is a failure: 1 invalid, 2 duplicate track/frame, 3 allocation.
inline int infer(Detection* d,int n){
 if(n<0||(!d&&n))return 1;
 if(!n)return 0;
 for(int i=0;i<n;i++)if(!valid(d[i])||d[i].width!=d[0].width||d[i].height!=d[0].height)return 1;
 qsort(d,n,sizeof(Detection),by_track);
 int maxlen=0;
 for(int i=0;i<n;){
  int j=i+1;
  while(j<n&&d[j].track==d[i].track){
   if(d[j].frame==d[j-1].frame)return 2;
   ++j;
  }
  if(j-i>maxlen)maxlen=j-i;
  i=j;
 }
 Row* rows=(Row*)calloc(maxlen,sizeof(Row));
 float (*prob)[16]=(float(*)[16])calloc(maxlen,sizeof(float[16]));
 if(!rows||!prob){free(rows);free(prob);return 3;}
 for(int start=0;start<n;){
  int end=start+1;
  while(end<n&&d[end].track==d[start].track)++end;
  const int len=end-start;
  for(int i=0;i<len;i++)rows[i]=pack(d[start+i]);
  for(int i=0;i<len;i++){
   Detection& item=d[start+i];
   constexpr int R=lab7::R;
   // One look-back row for the first temporal derivative, then L observations.
   float x[lab7::L+1][55]={};int good=0;
   for(int j=(i>R+1?i-R-1:0);j<len&&j<=i+R;j++){
    int dt=d[start+j].frame-item.frame;
    if(dt< -R-1||dt>R)continue;
    for(int k=0;k<55;k++)x[dt+R+1][k]=rows[j].f[k];
    if(dt>=-7&&dt<=7)good+=rows[j].visible>=6;
   }
   lab7::classify(x,prob[i]);
   item.label=(good>=3&&item.confidence>=.25f&&lab7::active(x))?0:15;
  }
  for(int i=0;i<len;i++){
   Detection& item=d[start+i];float high=0;
   item.raw=lab7::smooth(prob,len,i,high);
   int votes=0;
   if(high>=.25f&&high<lab7::p_cut&&item.label!=15){
    for(int k=(i>2?i-2:0);k<len&&k<=i+2;k++){
     float ignored;
     if(lab7::smooth(prob,len,k,ignored)==item.raw)++votes;
    }
   }
   if(item.label!=15&&(high>=lab7::p_cut||votes>=3))item.label=item.raw;else item.label=15;
  }
  start=end;
 }
 free(prob);free(rows);qsort(d,n,sizeof(Detection),by_frame);return 0;
}
inline int pixel(float x,int dim){return (int)floorf(fmaxf(0.f,fminf(float(dim-1),x))+.5f);}
inline bool rect(const Detection& a,int* b){
 for(int j=0;j<4;j++)b[j]=pixel(a.box[j],(j&1)?a.height:a.width);
 return b[0]<b[2]&&b[1]<b[3];
}
inline bool write_csv(const char* path,const Detection* d,int n){
 FILE* f=fopen(path,"wb");if(!f)return false;
 bool ok=fputs("frame_id,action_label,x_min,y_min,x_max,y_max\n",f)>=0;
 for(int i=0;ok&&i<n;i++){
  const Detection& a=d[i];int b[4];
  if(a.label==15||!rect(a,b))continue;
  if(a.label<0||a.label>15){ok=false;break;}
  ok=fprintf(f,"%d,%s,%d,%d,%d,%d\n",a.frame,labels[a.label],b[0],b[1],b[2],b[3])>=0;
 }
 return fclose(f)==0&&ok;
}
}

