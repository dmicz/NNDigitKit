/* The plain C kernels again, under the name "autovec": compiled with the
 * compiler's auto-vectoriser on (see Makefile / NNDigitKit.vcxproj). */
#define NN_KNAME autovec
#define NN_KDESC "compiler auto-vectorised C (same source as scalar)"
#include "kernels_scalar.c"
