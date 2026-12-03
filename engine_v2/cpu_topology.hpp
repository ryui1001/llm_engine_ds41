#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ds41 {

struct CpuTopologyEntry {
    int logical_cpu = -1;
    int physical_core = -1;
    int package_id = -1;
    int numa_node = -1;
    std::vector<int> thread_siblings;
};

using CpuTopology = std::vector<CpuTopologyEntry>;

// sysfs から物理コア・NUMA の対応表を作る。ルートを指定できるようにして
// 合成ツリーでの単体テストを可能にする（real sysfs は既定値を使用）。
CpuTopology read_cpu_topology(
    const std::string & sys_cpu_root = "/sys/devices/system/cpu",
    const std::string & sys_node_root = "/sys/devices/system/node");

// SMT 兄弟が重複しないよう、1 物理コアにつき 1 論理 CPU を選ぶ。
// NUMA ノード 0 → 1 の順、同一ノード内は package/core の昇順。
std::vector<int> select_physical_cpus(const CpuTopology & topology, size_t count);

} // namespace ds41
