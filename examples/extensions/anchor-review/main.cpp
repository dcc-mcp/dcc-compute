// Optional C++17 policy process. No SDK library or DCC headers are needed.
#include <nlohmann/json.hpp>

#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;
using Strings = std::vector<std::string>;

bool attached(const std::string& state) {
    if (state == "attached") return true;
    if (state == "missing_face" || state == "reversed_winding" || state == "changed_corners")
        return false;
    throw std::invalid_argument("Unknown anchor state");
}

Json compare(const Json& args) {
    for (const std::string key : {"object_id", "bind_revision", "topology_revision"}) {
        const auto identity = args.at(key).get<std::string>();
        if (identity.empty() || identity != args.at("before_" + key).get<std::string>())
            throw std::invalid_argument("Different binding identities");
    }
    const auto prior_ids = args.at("before_ids").get<Strings>();
    const auto prior_states = args.at("before_states").get<Strings>();
    const auto ids = args.at("ids").get<Strings>();
    const auto states = args.at("states").get<Strings>();
    if (ids.empty() || ids.size() > 16384 || ids.size() != states.size() ||
        prior_ids.size() != ids.size() || prior_states.size() != ids.size())
        throw std::invalid_argument("Inconsistent row counts");

    std::map<std::string, bool> previous;
    for (std::size_t i = 0; i < prior_ids.size(); ++i) {
        if (prior_ids[i].empty() || !previous.emplace(prior_ids[i], attached(prior_states[i])).second)
            throw std::invalid_argument("Empty or duplicate ID");
    }
    Strings lost, restored, blocked;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        auto old = previous.extract(ids[i]);
        if (old.empty()) throw std::invalid_argument("New or repeated ID");
        const bool now = attached(states[i]);
        if (old.mapped() && !now) lost.push_back(ids[i]);
        if (!old.mapped() && now) restored.push_back(ids[i]);
        if (!old.mapped() && !now) blocked.push_back(ids[i]);
    }
    return {{"before_revision", args.at("before_revision").get<std::string>()},
            {"revision", args.at("revision").get<std::string>()}, {"lost", lost},
            {"restored", restored}, {"still_blocked", blocked}};
}
} // namespace

int main() {
    constexpr std::size_t limit = 1024 * 1024;
    try {
        std::string input(limit + 1, '\0');
        std::cin.read(input.data(), static_cast<std::streamsize>(input.size()));
        if (std::cin.bad() || !std::cin.eof()) return 2;
        input.resize(static_cast<std::size_t>(std::cin.gcount()));
        const auto message = Json::parse(input);
        if (message.at("protocol") != "dcc-compute/stdio-2" || message.at("version") != 2 ||
            message.at("operation") != "compare_anchors") return 2;
        const auto output = compare(message.at("arguments")).dump();
        if (output.size() > limit) return 2;
        std::cout << output << std::flush;
        return std::cout ? 0 : 2;
    } catch (const std::exception&) {
        return 2;
    }
}
