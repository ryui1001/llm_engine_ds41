#!/bin/bash
set -euo pipefail

echo "========================================="
echo "=== GPU & NVLink Topology Diagnostics ==="
echo "========================================="

echo ""
echo "--- 1. GPU List & PCI Link Info ---"
nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.gpucurrent,pcie.link.gen.gpumax,pcie.link.width.current,pcie.link.width.max,memory.total,driver_version --format=csv

echo ""
echo "--- 2. nvidia-smi topo -m ---"
nvidia-smi topo -m

echo ""
echo "--- 3. P2P Read/Write Capability (Driver View) ---"
echo "[Read Capability]"
nvidia-smi topo -p2p r || true
echo "[Write Capability]"
nvidia-smi topo -p2p w || true

echo ""
echo "--- 4. NVLink Status ---"
nvidia-smi nvlink -s || true

echo ""
echo "--- 5. NVLink Capabilities ---"
nvidia-smi nvlink -c || true

echo ""
echo "Topology diagnostics complete."
