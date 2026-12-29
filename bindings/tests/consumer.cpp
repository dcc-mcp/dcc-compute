#include "dcc_compute.hpp"
#include <iostream>
#include <iterator>

int main() {
    std::string request(std::istreambuf_iterator<char>{std::cin}, {});
    const auto first = dcc_compute::invoke(request);
    if (first.json.empty()) return 1;
    std::cout << first.json << '\n';
    return first.status;
}
