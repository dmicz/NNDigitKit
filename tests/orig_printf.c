/* The original sources are compiled with -Dprintf=baseline_printf; the tests
 * silence their per-epoch output. */
int baseline_printf(const char* fmt, ...) { (void)fmt; return 0; }
