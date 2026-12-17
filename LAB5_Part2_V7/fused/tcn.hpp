#pragma once
#include "tcn_0.hpp"
#include "tcn_1.hpp"
namespace lab7 {
using expert0::R;using expert0::L;using expert0::p_cut;using expert0::active;using expert0::smooth;
static_assert(expert0::L==expert1::L,"Incompatible temporal window");
inline void classify(const float x[][55],float *prob){
 float p[16];expert0::classify(x,prob);expert1::classify(x,p);
 for(int c=0;c<16;c++)prob[c]=.5f*(prob[c]+p[c]);
}
}
