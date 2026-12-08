/*
 * ARM NEON (AArch64 Advanced SIMD) kernels -- Apple M1/M2/M3/M4, Graviton,
 * Snapdragon, Raspberry Pi 4/5 ...  32 q registers, 4 floats per vector.
 */
#include <arm_neon.h>
#include "nn.h"

#define NN_KNAME neon
#define NN_KDESC "AArch64 NEON intrinsics (Apple Silicon), register-blocked 4x6/4x4/6x4 tiles"
#define NN_KAVAILABLE NULL

#define VEC float32x4_t
#define VW 4
#define vzero() vdupq_n_f32(0.0f)
#define vload(p) vld1q_f32(p)
#define vstore(p, v) vst1q_f32((p), (v))
#define vset1(x) vdupq_n_f32(x)
#define vadd vaddq_f32
#define vsub vsubq_f32
#define vmul vmulq_f32
#define vdiv vdivq_f32
#define vfma(a, b, c) vfmaq_f32((c), (a), (b))
#define vreduce(v) vaddvq_f32(v)

#define NN_HAVE_VREDUCE4
static inline void vreduce4(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d, float* out) {
	vst1q_f32(out, vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d)));
}

static inline float32x4_t vexp(float32x4_t x) {
	x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
	float32x4_t fx = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
	x = vfmsq_n_f32(x, fx, 0.693359375f);
	x = vfmsq_n_f32(x, fx, -2.12194440e-4f);
	float32x4_t p = vdupq_n_f32(1.9875691500E-4f);
	p = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), p, x);
	p = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), p, x);
	p = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), p, x);
	p = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), p, x);
	p = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), p, x);
	p = vfmaq_f32(vaddq_f32(x, vdupq_n_f32(1.0f)), p, vmulq_f32(x, x));
	int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
	return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

#define NT_MR 4
#define NT_NR 6
#define NN_MR 4
#define NN_NC 4
#define TN_NR 6
#define TN_NC 4

#include "kernels_simd.inc"
