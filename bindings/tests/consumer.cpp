#include "dcc_compute.hpp"
#include <iostream>
#include <iterator>
#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

int main() {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1) return 1;
#endif
    std::string request(std::istreambuf_iterator<char>{std::cin}, {});
    const auto first = dcc_compute::invoke(request);
    if (first.json.empty()) return 1;
    std::cout.write(first.json.data(), static_cast<std::streamsize>(first.json.size()));
    std::cout.put('\n');
    std::cout.flush();
    return std::cout ? first.status : 1;
}
