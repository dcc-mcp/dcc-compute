#include "dcc_compute.h"
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(void) {
#ifdef _WIN32
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) return 1;
#endif
    static const uint8_t request[] = "{\"command\":\"capabilities\"}";
    DccComputeBuffer result = {NULL, 0};
    if (dcc_compute_abi_version() != DCC_COMPUTE_ABI_VERSION) return 1;
    const int status = dcc_compute_call(DCC_COMPUTE_ABI_VERSION,
        request, sizeof(request) - 1, &result);
    int written = 0;
    if (status == 0 && result.data && result.len) {
        /* The final partial block must reach the pipe before reporting success. */
        written = fwrite(result.data, 1, result.len, stdout) == result.len &&
                  fflush(stdout) == 0 && !ferror(stdout);
    }
    dcc_compute_free(&result);
    return written && !result.data && !result.len ? 0 : 1;
}
