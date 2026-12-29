#include "dcc_compute.h"
#include <stdio.h>

int main(void) {
    static const uint8_t request[] = "{\"command\":\"capabilities\"}";
    DccComputeBuffer result = {NULL, 0};
    if (dcc_compute_abi_version() != DCC_COMPUTE_ABI_VERSION) return 1;
    const int status = dcc_compute_call(DCC_COMPUTE_ABI_VERSION,
        request, sizeof(request) - 1, &result);
    int written = 0;
    if (status == 0 && result.data && result.len) {
        written = fwrite(result.data, 1, result.len, stdout) == result.len;
    }
    dcc_compute_free(&result);
    return written && !result.data && !result.len ? 0 : 1;
}
