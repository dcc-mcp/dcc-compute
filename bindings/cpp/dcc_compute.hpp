#pragma once
#include "dcc_compute.h"
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace dcc_compute {
struct response {
    int32_t status;
    std::string json;
};

inline response invoke(std::string_view request) {
    struct slot {
        DccComputeBuffer value{};
        ~slot() { dcc_compute_free(&value); }
        slot() = default;
        slot(const slot&) = delete;
        slot& operator=(const slot&) = delete;
    } out;
    if (dcc_compute_abi_version() != DCC_COMPUTE_ABI_VERSION)
        throw std::runtime_error("Unsupported Compute ABI");
    auto status = dcc_compute_call(DCC_COMPUTE_ABI_VERSION,
        reinterpret_cast<const uint8_t*>(request.data()), request.size(), &out.value);
    if (!out.value.data) return {status, {}};
    return {status, std::string(reinterpret_cast<const char*>(out.value.data), out.value.len)};
}
}
