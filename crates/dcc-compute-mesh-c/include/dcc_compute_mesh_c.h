#ifndef DCC_COMPUTE_MESH_C_H
#define DCC_COMPUTE_MESH_C_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Expected C ABI version provided by this header. */
#define DCC_COMPUTE_MESH_C_ABI_VERSION 1u

/** Hard upper bound on input byte span length (16 MiB). */
#define DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES (16u * 1024u * 1024u)

/** Hard upper bound on any single identifier string in UTF-8 bytes. */
#define DCC_COMPUTE_MESH_C_MAX_ID_BYTES 256u

/** Hard upper bounds on snapshot counts to prevent report amplification. */
#define DCC_COMPUTE_MESH_C_MAX_OBJECTS 4096u
#define DCC_COMPUTE_MESH_C_MAX_VERTICES 100000u
#define DCC_COMPUTE_MESH_C_MAX_FACES 100000u

/** Explicit, stable status codes returned by dcc_compute_mesh_c_inspect_json. */
typedef enum DccComputeMeshCStatus {
    DCC_COMPUTE_MESH_C_OK = 0,
    DCC_COMPUTE_MESH_C_ERR_NULL_POINTER = 1,
    DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH = 2,
    DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8 = 3,
    DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE = 4,
    DCC_COMPUTE_MESH_C_ERR_INVALID_JSON = 5,
    DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT = 6,
    DCC_COMPUTE_MESH_C_ERR_SERIALIZE = 7,
    DCC_COMPUTE_MESH_C_ERR_PANIC = 8
} DccComputeMeshCStatus;

/**
 * Library-owned byte buffer.
 *
 * `data` is NOT guaranteed to be NUL-terminated; read exactly `len` bytes.
 * Always release with dcc_compute_mesh_c_buffer_free(&buf).
 */
typedef struct DccComputeMeshCBuffer {
    uint8_t *data;
    size_t len;
    size_t cap;
} DccComputeMeshCBuffer;

/** Function pointer typedefs for dynamic loading (LoadLibrary/dlopen). */
typedef uint32_t (*DccComputeMeshCAbiVersionFn)(void);
typedef size_t (*DccComputeMeshCMaxInputBytesFn)(void);
typedef int32_t (*DccComputeMeshCInspectJsonFn)(
    uint32_t expected_abi_version,
    const uint8_t *input_ptr,
    size_t input_len,
    DccComputeMeshCBuffer *out_buffer
);
typedef void (*DccComputeMeshCBufferFreeFn)(DccComputeMeshCBuffer *buffer);

/** Returns the runtime C ABI version implemented by the loaded library. */
uint32_t dcc_compute_mesh_c_abi_version(void);

/** Returns the hard maximum input length in bytes accepted by this library. */
size_t dcc_compute_mesh_c_max_input_bytes(void);

/**
 * Runs read-only `dcc_compute_mesh::inspect` on a bounded UTF-8 JSON byte span.
 *
 * On DCC_COMPUTE_MESH_C_OK, `*out_buffer` holds `{"ok":true,"report":...}`.
 * On error, `*out_buffer` holds `{"ok":false,"error_code":"...","message":"..."}`
 * (when allocation succeeds). Always call dcc_compute_mesh_c_buffer_free(out_buffer)
 * when done; freeing a zeroed or already-freed struct is a safe no-op.
 */
int32_t dcc_compute_mesh_c_inspect_json(
    uint32_t expected_abi_version,
    const uint8_t *input_ptr,
    size_t input_len,
    DccComputeMeshCBuffer *out_buffer
);

/**
 * Releases a buffer allocated by dcc_compute_mesh_c_inspect_json and zeroes `*buffer`.
 * Passing NULL or an empty/already-freed buffer is safe.
 */
void dcc_compute_mesh_c_buffer_free(DccComputeMeshCBuffer *buffer);

#ifdef __cplusplus
}
#endif

#endif /* DCC_COMPUTE_MESH_C_H */
