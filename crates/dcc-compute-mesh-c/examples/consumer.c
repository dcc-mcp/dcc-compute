#include "dcc_compute_mesh_c.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE LibHandle;
static LibHandle lib_open(const char *path) { return LoadLibraryA(path); }
static void *lib_sym(LibHandle lib, const char *name) { return (void *)GetProcAddress(lib, name); }
static void lib_close(LibHandle lib) { FreeLibrary(lib); }
#else
#include <dlfcn.h>
typedef void *LibHandle;
static LibHandle lib_open(const char *path) { return dlopen(path, RTLD_NOW); }
static void *lib_sym(LibHandle lib, const char *name) { return dlsym(lib, name); }
static void lib_close(LibHandle lib) { dlclose(lib); }
#endif

static int fail(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

static unsigned char *read_file_all(const char *path, size_t *out_len) {
    FILE *fp = NULL;
#ifdef _WIN32
    if (fopen_s(&fp, path, "rb") != 0 || !fp) {
        return NULL;
    }
#else
    fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
#endif
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    unsigned char *buf = (unsigned char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }
    buf[got] = 0;
    *out_len = got;
    return buf;
}

static int buf_contains(const DccComputeMeshCBuffer *buf, const char *needle) {
    size_t nlen = strlen(needle);
    if (!buf || !buf->data || nlen == 0 || buf->len < nlen) {
        return 0;
    }
    for (size_t i = 0; i + nlen <= buf->len; ++i) {
        if (memcmp(buf->data + i, needle, nlen) == 0) {
            return 1;
        }
    }
    return 0;
}

static void zero_buf(DccComputeMeshCBuffer *buf) {
    buf->data = NULL;
    buf->len = 0;
    buf->cap = 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <shared-lib-path> <fixture-json-path>\n", argv[0]);
        return 2;
    }

    LibHandle lib = lib_open(argv[1]);
    if (!lib) {
        return fail("failed to load shared library");
    }

    DccComputeMeshCAbiVersionFn abi_version =
        (DccComputeMeshCAbiVersionFn)lib_sym(lib, "dcc_compute_mesh_c_abi_version");
    DccComputeMeshCMaxInputBytesFn max_input_bytes =
        (DccComputeMeshCMaxInputBytesFn)lib_sym(lib, "dcc_compute_mesh_c_max_input_bytes");
    DccComputeMeshCInspectJsonFn inspect_json =
        (DccComputeMeshCInspectJsonFn)lib_sym(lib, "dcc_compute_mesh_c_inspect_json");
    DccComputeMeshCBufferFreeFn buffer_free =
        (DccComputeMeshCBufferFreeFn)lib_sym(lib, "dcc_compute_mesh_c_buffer_free");

    if (!abi_version || !max_input_bytes || !inspect_json || !buffer_free) {
        lib_close(lib);
        return fail("missing required exported symbol");
    }

    uint32_t ver = abi_version();
    size_t max_bytes = max_input_bytes();
    if (ver != DCC_COMPUTE_MESH_C_ABI_VERSION) {
        lib_close(lib);
        return fail("runtime ABI version mismatch");
    }
    if (max_bytes != DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES) {
        lib_close(lib);
        return fail("runtime max_input_bytes mismatch");
    }

    size_t fixture_len = 0;
    unsigned char *fixture = read_file_all(argv[2], &fixture_len);
    if (!fixture) {
        lib_close(lib);
        return fail("failed to read fixture file");
    }

    DccComputeMeshCBuffer first;
    DccComputeMeshCBuffer second;
    zero_buf(&first);
    zero_buf(&second);

    /* 1. Positive call + emit JSON envelope on stdout for cross-surface comparison. */
    int32_t rc = inspect_json(ver, fixture, fixture_len, &first);
    if (rc != DCC_COMPUTE_MESH_C_OK || !first.data || first.len == 0) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("positive inspect call failed");
    }
    if (!buf_contains(&first, "\"ok\":true") || !buf_contains(&first, "\"triangle_crossing\"")) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("positive output missing expected report markers");
    }

    /* 2. Repeated call determinism + paired frees. */
    rc = inspect_json(ver, fixture, fixture_len, &second);
    if (rc != DCC_COMPUTE_MESH_C_OK || second.len != first.len ||
        memcmp(first.data, second.data, first.len) != 0) {
        buffer_free(&first);
        buffer_free(&second);
        free(fixture);
        lib_close(lib);
        return fail("repeated inspect call was not deterministic");
    }

    /* Print verified envelope from the first call. */
    fwrite(first.data, 1u, first.len, stdout);
    fputc('\n', stdout);

    buffer_free(&first);
    buffer_free(&first); /* Idempotent double-free on zeroed struct must be a safe no-op. */
    buffer_free(NULL);
    buffer_free(&second);

    /* 3. ABI version mismatch. */
    zero_buf(&first);
    rc = inspect_json(ver + 1u, fixture, fixture_len, &first);
    if (rc != DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH ||
        !buf_contains(&first, "\"abi_version_mismatch\"")) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("ABI mismatch was not rejected cleanly");
    }
    buffer_free(&first);

    /* 4. Null and empty inputs. */
    if (inspect_json(ver, fixture, fixture_len, NULL) != DCC_COMPUTE_MESH_C_ERR_NULL_POINTER) {
        free(fixture);
        lib_close(lib);
        return fail("null out_buffer was not rejected");
    }
    zero_buf(&first);
    if (inspect_json(ver, NULL, 16u, &first) != DCC_COMPUTE_MESH_C_ERR_NULL_POINTER) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("null input_ptr was not rejected");
    }
    buffer_free(&first);
    if (inspect_json(ver, fixture, 0u, &first) != DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("empty input_len was not rejected");
    }
    buffer_free(&first);

    /* 5. Oversized input length (checked before reading input_ptr). */
    zero_buf(&first);
    rc = inspect_json(ver, fixture, max_bytes + 1u, &first);
    if (rc != DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE ||
        !buf_contains(&first, "\"input_too_large\"")) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("oversized input_len was not rejected");
    }
    buffer_free(&first);

    /* 6. Malformed JSON. */
    const unsigned char bad_json[] = "{not valid json";
    zero_buf(&first);
    rc = inspect_json(ver, bad_json, sizeof(bad_json) - 1u, &first);
    if (rc != DCC_COMPUTE_MESH_C_ERR_INVALID_JSON) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("malformed JSON was not rejected");
    }
    buffer_free(&first);

    /* 7. Invalid UTF-8. */
    const unsigned char bad_utf8[] = {0xffu, 0xfeu, 0xfdu};
    zero_buf(&first);
    rc = inspect_json(ver, bad_utf8, sizeof(bad_utf8), &first);
    if (rc != DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("invalid UTF-8 was not rejected");
    }
    buffer_free(&first);

    /* 8. Unsupported schema version. */
    const unsigned char bad_schema[] =
        "{\"schema_version\":99,\"coordinate_space\":\"world\",\"revision\":\"r1\",\"unit\":\"meters\",\"tolerance_m\":1e-6,\"objects\":[]}";
    zero_buf(&first);
    rc = inspect_json(ver, bad_schema, sizeof(bad_schema) - 1u, &first);
    if (rc != DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT) {
        buffer_free(&first);
        free(fixture);
        lib_close(lib);
        return fail("unsupported schema_version was not rejected");
    }
    buffer_free(&first);

    free(fixture);
    lib_close(lib);
    return 0;
}
