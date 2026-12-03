#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDORS_DIR="${ROOT_DIR}/vendors"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "WARNING: This script is tailored for macOS (detected $(uname -s)). Continuing anyway..."
fi

# Options:
#   --no-slang  Skip downloading Slang (for pure DeviceNone builds with -DNRI_ENABLE_SLANG=OFF)
SKIP_SLANG=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-slang)
            SKIP_SLANG=1
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

ARCH="$(uname -m)"
if [[ "${ARCH}" == "arm64" ]]; then
    SLANG_ARCH="aarch64"
else
    SLANG_ARCH="x86_64"
fi

mkdir -p "${VENDORS_DIR}"

echo "============================================================================"
echo "Installing NoxRHI dependencies (macOS ${SLANG_ARCH}) into:"
echo "  ${VENDORS_DIR}"
echo "Skipped on macOS (Windows/Vulkan-only; native Metal backend planned):"
echo "  - VulkanMemoryAllocator-Hpp"
echo "  - D3D12MemoryAllocator"
echo "  - NVIDIA Streamline SDK"
echo "  - NVIDIA NRD / NRI SDK"
echo "  - Dear ImGui / SDL3 / stb (GPU examples deferred until Metal backend)"
echo "============================================================================"

# ----------------------------------------------------------------------------
# 1. Slang (v2026.22.1 macOS prebuilt binaries + headers — targets MSL/SPIR-V)
# ----------------------------------------------------------------------------
if [[ "${SKIP_SLANG}" -eq 1 ]]; then
    echo "[1/1] Skipping Slang (--no-slang). Pass -DNRI_ENABLE_SLANG=OFF to setup_build.sh."
else
    SLANG_VERSION="2026.22.1"
    SLANG_URL="https://github.com/shader-slang/slang/releases/download/v${SLANG_VERSION}/slang-${SLANG_VERSION}-macos-${SLANG_ARCH}.zip"
    SLANG_DIR="${VENDORS_DIR}/slang"
    SLANG_ZIP="${TMPDIR:-/tmp}/noxrhi-slang-${SLANG_VERSION}-macos-${SLANG_ARCH}.zip"

    SLANG_INSTALLED=""
    if [[ -f "${SLANG_DIR}/NOXRHI_SLANG_VERSION" ]]; then
        SLANG_INSTALLED="$(tr -d '\r\n' < "${SLANG_DIR}/NOXRHI_SLANG_VERSION")"
    fi
    if [[ "${SLANG_INSTALLED}" != "${SLANG_VERSION}-macos-${SLANG_ARCH}" && -d "${SLANG_DIR}" ]]; then
        echo "[1/1] Slang \"${SLANG_INSTALLED}\" installed, ${SLANG_VERSION}-macos-${SLANG_ARCH} pinned: replacing it."
        rm -rf "${SLANG_DIR}"
    fi

    if [[ ! -f "${SLANG_DIR}/lib/libslang-compiler.dylib" && ! -f "${SLANG_DIR}/lib/libslang.dylib" ]]; then
        echo "[1/1] Downloading Slang ${SLANG_VERSION} (macos-${SLANG_ARCH})..."
        curl -fSL "${SLANG_URL}" -o "${SLANG_ZIP}"
        rm -rf "${SLANG_DIR}"
        mkdir -p "${SLANG_DIR}"
        echo "      Extracting Slang to \"${SLANG_DIR}\"..."
        if command -v unzip >/dev/null 2>&1; then
            unzip -q -o "${SLANG_ZIP}" -d "${SLANG_DIR}"
        else
            tar -xf "${SLANG_ZIP}" -C "${SLANG_DIR}"
        fi
        rm -f "${SLANG_ZIP}"
        echo "${SLANG_VERSION}-macos-${SLANG_ARCH}" > "${SLANG_DIR}/NOXRHI_SLANG_VERSION"
    else
        echo "[1/1] Slang ${SLANG_VERSION} (macos-${SLANG_ARCH}) already present, skipping."
    fi
fi

echo
echo "All macOS NoxRHI dependencies are ready in \"${VENDORS_DIR}\"."
