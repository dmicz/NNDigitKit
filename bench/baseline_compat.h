/*
 * Force-included when compiling the *original* sources with GCC/Clang so they
 * build unmodified outside MSVC (MSVC's <stdlib.h> provides min/max macros).
 */
#ifndef NN_BASELINE_COMPAT_H
#define NN_BASELINE_COMPAT_H
#ifndef min
#define min(a, b) (((a) < (b)) ? (a) : (b))
#endif
#ifndef max
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif
#endif
