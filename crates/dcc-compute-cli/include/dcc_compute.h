#ifndef DCC_COMPUTE_H
#define DCC_COMPUTE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct { uint8_t *data; size_t len; } DccComputeBuffer;
enum { DCC_COMPUTE_ABI_VERSION = 1 };
/* UTF-8 spans, 1..16 MiB input, up to 64 MiB output. No NUL terminator.
 * The input and output slot must be valid and disjoint for the synchronous
 * call. Release each populated slot with the same library, including errors.
 * Never free a copied slot. Freeing NULL or the cleared original is safe. */
uint32_t dcc_compute_abi_version(void);
/* 0 OK, 1 null, 2 ABI mismatch, 3 size, 4 JSON/operation error, 5 internal. */
int32_t dcc_compute_call(uint32_t abi, const uint8_t *input, size_t len, DccComputeBuffer *out);
void dcc_compute_free(DccComputeBuffer *out);
#ifdef __cplusplus
}
#endif
#endif
