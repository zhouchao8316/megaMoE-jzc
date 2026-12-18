#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# One-Click Build & Real Multi-Node A5 (Ascend950 / arch35) DS-V4 Sweep Runner
#
# Step 1 (Run on each A5 node, or on shared NFS once + install per node):
#   OPP_INSTALL_PATH=/workspace/megamoe_a5_opp bash scripts/run_a5_multinode_dsv4.sh build
#
# Step 2 (Run simultaneously on all A5 nodes, e.g. 2 nodes x 8 NPUs = EP16):
#   Node 0: NNODES=2 NODE_RANK=0 NPROC_PER_NODE=8 MASTER_ADDR=<node0_ip> bash scripts/run_a5_multinode_dsv4.sh bench
#   Node 1: NNODES=2 NODE_RANK=1 NPROC_PER_NODE=8 MASTER_ADDR=<node0_ip> bash scripts/run_a5_multinode_dsv4.sh bench
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-bench}"

SOC_VERSION="${SOC_VERSION:-ascend950}"
OPP_INSTALL_PATH="${OPP_INSTALL_PATH:-/workspace/megamoe_a5_opp}"
OUT_DIR="${OUT_DIR:-/tmp/a5_megamoe_sweep}"

NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29750}"

WEIGHT_FORMAT="${WEIGHT_FORMAT:-nz}"   # nz (A8W8_NZ) or nd (A8W8_ND)
EXPERTS="${EXPERTS:-256}"
HIDDEN="${HIDDEN:-4096}"
INTER="${INTER:-2048}"
TOPK="${TOPK:-6}"
MAX_BS="${MAX_BS:-512}"
BS_LIST="${BS_LIST:-1,2,4,8,16,32,64,128,256,512}"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

activate_custom_opp() {
    for env_script in \
        "${OPP_INSTALL_PATH}/vendors/custom_transformer/bin/set_env.bash" \
        "${OPP_INSTALL_PATH}/vendors/customize/bin/set_env.bash"; do
        if [[ -f "${env_script}" ]]; then
            # shellcheck disable=SC1090
            source "${env_script}"
            echo "[A5] Sourced custom OPP env: ${env_script}"
            break
        fi
    done
}

if [[ "${MODE}" == "build" ]]; then
    cd "${REPO_ROOT}"
    echo "[A5] Building MegaMoE OPP for --soc=${SOC_VERSION} ..."
    bash build.sh --pkg --soc="${SOC_VERSION}" --ops=mega_moe

    RUN_PKG="$(ls -t build_out/*.run | head -n 1)"
    mkdir -p "${OPP_INSTALL_PATH}"
    echo "[A5] Installing ${RUN_PKG} -> ${OPP_INSTALL_PATH} ..."
    bash "${RUN_PKG}" --quiet --install-path="${OPP_INSTALL_PATH}"
    activate_custom_opp

    echo "[A5] Building & installing Python torch_extension ..."
    cd "${REPO_ROOT}/torch_extension"
    python3 setup.py develop
    echo "[A5] BUILD_AND_INSTALL_OK (SOC=${SOC_VERSION}, OPP=${OPP_INSTALL_PATH})"
    exit 0
fi

if [[ "${MODE}" == "bench" ]]; then
    activate_custom_opp
    export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
    export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"

    ARMS=("direct_bf16" "direct_fp8" "server_dedup_nolower" "server_dedup_autolower" "server_dedup_autolower_fp8")
    PORT_OFFSET=0
    for ARM in "${ARMS[@]}"; do
        PORT=$((MASTER_PORT_BASE + PORT_OFFSET))
        PORT_OFFSET=$((PORT_OFFSET + 1))
        echo "===================================================================="
        echo "[A5] Running arm=${ARM} (nodes=${NNODES}, node_rank=${NODE_RANK}, nproc=${NPROC_PER_NODE}, port=${PORT})"
        echo "===================================================================="
        torchrun \
            --nnodes="${NNODES}" \
            --node_rank="${NODE_RANK}" \
            --nproc_per_node="${NPROC_PER_NODE}" \
            --master_addr="${MASTER_ADDR}" \
            --master_port="${PORT}" \
            "${REPO_ROOT}/mc2/mega_moe/tests/bench_a5_multinode_dsv4.py" \
            --arm "${ARM}" \
            --hidden "${HIDDEN}" \
            --inter "${INTER}" \
            --experts "${EXPERTS}" \
            --topk "${TOPK}" \
            --max-bs "${MAX_BS}" \
            --bs-list "${BS_LIST}" \
            --weight-format "${WEIGHT_FORMAT}" \
            --out-dir "${OUT_DIR}"
    done

    if [[ "${NODE_RANK}" == "0" ]]; then
        python3 "${REPO_ROOT}/mc2/mega_moe/tests/bench_a5_multinode_dsv4.py" \
            --out-dir "${OUT_DIR}" \
            --summarize-only
    fi
    exit 0
fi

echo "Usage: bash scripts/run_a5_multinode_dsv4.sh [build|bench]"
exit 1
