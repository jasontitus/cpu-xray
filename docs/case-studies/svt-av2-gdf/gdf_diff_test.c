#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define PROTO(name) void name(const int i_min, const int i_max, const int j_min, const int j_max, const int qp_idx, \
  const uint16_t* rec_pnt, const int rec_stride, uint16_t* const* gdf_lap_pnt, const int gdf_lap_stride, \
  const uint32_t* gdf_cls_pnt, const int gdf_cls_stride, int16_t* err_pnt, const int err_stride, const int pxl_shift, const int ref_dst_idx)
PROTO(gdf_inference_unit_c); PROTO(gdf_inference_unit_avx2); PROTO(orig_gdf_inference_unit_avx2);
static uint32_t rs = 12345; static uint32_t rnd(void){ rs ^= rs<<13; rs ^= rs>>17; rs ^= rs<<5; return rs; }
int main(void){
  enum { PAD = 32, W = 128 + 2*PAD, H = 64 + 2*PAD };
  static uint16_t rec[H*W]; static int16_t e0[64*160], e1[64*160], e2[64*160];
  static uint16_t lapbuf[4][40*160] __attribute__((aligned(32))); static uint32_t cls[40*96] __attribute__((aligned(32)));
  long n = 0, bad = 0, badc = 0;
  for (int iter = 0; iter < 30000; iter++) {
    int bd = (iter & 1) ? 10 : 8, pxl_shift = 10 - bd, maxv = (1<<bd)-1;
    int mode = rnd()%4;
    for (int i = 0; i < H*W; i++) { uint32_t r = rnd();
      rec[i] = mode==0 ? r % (maxv+1) : mode==1 ? ((r&1)? maxv : 0) : mode==2 ? (uint16_t)(128 + (r%7)) : ((r%3)==0 ? maxv : r%(maxv+1)); }
    for (int g = 0; g < 4; g++) for (int i = 0; i < 40*160; i++) { uint32_t r = rnd(); lapbuf[g][i] = (mode==1) ? 0xffff >> (r%4) : (uint16_t)(r % (1 << (6 + r%11))); }
    for (int i = 0; i < 40*96; i++) cls[i] = rnd() & 3;
    int hh = 2 * (1 + rnd()%32), ww = 16 * (1 + rnd()%8);
    int qp = rnd()%6, ref = rnd()%6;
    uint16_t* laps[4]; for (int g = 0; g < 4; g++) laps[g] = lapbuf[g];
    const uint16_t* rp = rec + PAD*W + PAD;
    memset(e0,0x55,sizeof e0); memset(e1,0x55,sizeof e1); memset(e2,0x55,sizeof e2);
    gdf_inference_unit_c(0, hh, 0, ww, qp, rp, W, laps, 160, cls, 96, e0, 160, pxl_shift, ref);
    orig_gdf_inference_unit_avx2(0, hh, 0, ww, qp, rp, W, laps, 160, cls, 96, e1, 160, pxl_shift, ref);
    gdf_inference_unit_avx2(0, hh, 0, ww, qp, rp, W, laps, 160, cls, 96, e2, 160, pxl_shift, ref);
    n++;
    if (memcmp(e1, e2, sizeof e1)) { if (bad++ < 5) printf("MISMATCH new vs orig avx2 iter %d bd %d hh %d ww %d qp %d ref %d\n", iter, bd, hh, ww, qp, ref); }
    if (memcmp(e0, e1, sizeof e1)) { badc++; }
  }
  printf("cases=%ld new_vs_orig_avx2_mismatch=%ld orig_avx2_vs_c_mismatch=%ld\n", n, bad, badc);
  return bad != 0;
}
