#include "cpu_topology.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace ds41 {
namespace {

std::string read_text(const std::filesystem::path & path) {
    std::ifstream stream(path);
    if (!stream) {
        return std::string();
    }
    return std::string(std::istreambuf_iterator<char>(stream),
                       std::istreambuf_iterator<char>());
}

std::string trimmed(const std::string & text) {
    const size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return std::string();
    }
    const size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

int parse_int_or(const std::string & text, int fallback) {
    try {
        return std::stoi(trimmed(text));
    } catch (const std::exception &) {
        return fallback;
    }
}

std::vector<int> parse_cpu_list(const std::string & text) {
    std::vector<int> result;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        token = trimmed(token);
        if (token.empty()) {
            continue;
        }
        const size_t dash = token.find('-');
        const int begin = parse_int_or(token.substr(0, dash), -1);
        if (begin < 0) {
            continue;
        }
        const int end = dash == std::string::npos ? begin
                                                  : parse_int_or(token.substr(dash + 1), begin);
        for (int cpu = begin; cpu <= end && cpu >= 0; ++cpu) {
            result.push_back(cpu);
        }
    }
    return result;
}

bool cpu_directory_name(const std::string & name, int * cpu_out) {
    if (name.size() < 4 || name.compare(0, 3, "cpu") != 0) {
        return false;
    }
    const std::string digits = name.substr(3);
    if (digits.empty() || !std::all_of(digits.begin(), digits.end(),
                                       [](unsigned char c) { return c >= '0' && c <= '9'; })) {
        return false;
    }
    *cpu_out = std::stoi(digits);
    return true;
}

} // namespace

CpuTopology read_cpu_topology(const std::string & sys_cpu_root,
                              const std::string & sys_node_root) {
    std::map<int, int> cpu_to_node;
    std::error_code ec;
    for (const auto & node_entry :
         std::filesystem::directory_iterator(std::filesystem::path(sys_node_root), ec)) {
        if (ec) {
            break;
        }
        const std::string name = node_entry.path().filename().string();
        if (name.compare(0, 4, "node") != 0) {
            continue;
        }
        const int node = parse_int_or(name.substr(4), -1);
        if (node < 0) {
            continue;
        }
        for (int cpu : parse_cpu_list(read_text(node_entry.path() / "cpulist"))) {
            cpu_to_node[cpu] = node;
        }
    }

    CpuTopology topology;
    ec.clear();
    for (const auto & cpu_entry :
         std::filesystem::directory_iterator(std::filesystem::path(sys_cpu_root), ec)) {
        if (ec) {
            break;
        }
        int logical = -1;
        if (!cpu_directory_name(cpu_entry.path().filename().string(), &logical)) {
            continue;
        }
        CpuTopologyEntry entry;
        entry.logical_cpu = logical;
        const std::filesystem::path topo = cpu_entry.path() / "topology";
        entry.physical_core = parse_int_or(read_text(topo / "core_id"), logical);
        entry.package_id = parse_int_or(read_text(topo / "physical_package_id"), 0);
        entry.thread_siblings = parse_cpu_list(read_text(topo / "thread_siblings_list"));
        if (entry.thread_siblings.empty()) {
            entry.thread_siblings.push_back(logical);
        }
        const auto node_it = cpu_to_node.find(logical);
        entry.numa_node = node_it == cpu_to_node.end() ? -1 : node_it->second;
        topology.push_back(entry);
    }
    std::sort(topology.begin(), topology.end(),
              [](const CpuTopologyEntry & a, const CpuTopologyEntry & b) {
                  return a.logical_cpu < b.logical_cpu;
              });
    return topology;
}

std::vector<int> select_physical_cpus(const CpuTopology & topology, size_t count) {
    struct CoreSlot {
        int numa = 0;
        int package = 0;
        int core = 0;
        int logical = 0;
    };
    std::map<std::pair<int, int>, CoreSlot> cores;
    for (const auto & entry : topology) {
        const auto key = std::make_pair(entry.package_id, entry.physical_core);
        const auto it = cores.find(key);
        if (it == cores.end() || entry.logical_cpu < it->second.logical) {
            cores[key] = CoreSlot{entry.numa_node, entry.package_id,
                                  entry.physical_core, entry.logical_cpu};
        }
    }
    std::vector<CoreSlot> ordered;
    ordered.reserve(cores.size());
    for (const auto & item : cores) {
        ordered.push_back(item.second);
    }
    std::sort(ordered.begin(), ordered.end(), [](const CoreSlot & a, const CoreSlot & b) {
        const int node_a = a.numa < 0 ? std::numeric_limits<int>::max() : a.numa;
        const int node_b = b.numa < 0 ? std::numeric_limits<int>::max() : b.numa;
        if (node_a != node_b) {
            return node_a < node_b;
        }
        if (a.package != b.package) {
            return a.package < b.package;
        }
        return a.core < b.core;
    });
    std::vector<int> result;
    for (size_t i = 0; i < count && i < ordered.size(); ++i) {
        result.push_back(ordered[i].logical);
    }
    return result;
}

} // namespace ds41
