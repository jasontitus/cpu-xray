#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define PROTO(name) void name(const int i_min, const int i_max, const int j_min, const int j_max, const int qp_idx, \
  const uint16_t* rec_pnt, const int rec_stride, uint16_t* const* gdf_lap_pnt, const int gdf_lap_stride, \
  const uint32_t* gdf_cls_pnt, const int gdf_cls_stride, int16_t* err_pnt, const int err_stride, const int pxl_shift, const int ref_dst_idx)
PROTO(gdf_inference_unit_avx2); PROTO(orig_gdf_inference_unit_avx2); PROTO(gdf_inference_unit_c);
typedef PROTO((*fn));
static double now(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9;}
int main(void){
  enum { PAD = 32, W = 128 + 2*PAD, H = 64 + 2*PAD };
  static uint16_t rec[H*W]; static int16_t e[64*160];
  static uint16_t lapbuf[4][40*160] __attribute__((aligned(32))); static uint32_t cls[40*96] __attribute__((aligned(32)));
  srand(1); for (int i=0;i<H*W;i++) rec[i]=rand()%256; for(int g=0;g<4;g++) for(int i=0;i<40*160;i++) lapbuf[g][i]=rand()%1024; for(int i=0;i<40*96;i++) cls[i]=rand()&3;
  uint16_t* laps[4]={lapbuf[0],lapbuf[1],lapbuf[2],lapbuf[3]};
  fn f[3]={orig_gdf_inference_unit_avx2, gdf_inference_unit_avx2, gdf_inference_unit_c}; const char*nm[3]={"orig_avx2","new_avx2","c"};
  for (int rep=0; rep<3; rep++) for (int v=0; v<3; v++) for (int ref=0; ref<2; ref++) {
    double t0=now(); for (int it=0; it<1500; it++) f[v](0,64,0,128,it%6,rec+PAD*W+PAD,W,laps,160,cls,96,e,160,2,ref);
    printf("%s ref=%d %.1f ns/pixel\n", nm[v], ref, (now()-t0)/1500/(64*128)*1e9);
  }
}
