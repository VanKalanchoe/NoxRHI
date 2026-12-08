#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDORS_DIR="${ROOT_DIR}/vendors"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "WARNING: This script is tailored for macOS (detected $(uname -s)). Continuing anyway..."
fi

# Options:
#   --no-slang     Skip downloading Slang (for pure DeviceNone builds with -DNRI_ENABLE_SLANG=OFF)
#   --no-examples  Skip Dear ImGui and vcpkg/SDL3/stb (headless / library-only builds)
SKIP_SLANG=0
SKIP_EXAMPLES=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-slang)
            SKIP_SLANG=1
            shift
            ;;
        --no-examples)
            SKIP_EXAMPLES=1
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
    VCPKG_TRIPLET="${VCPKG_TRIPLET:-arm64-osx}"
else
    SLANG_ARCH="x86_64"
    VCPKG_TRIPLET="${VCPKG_TRIPLET:-x64-osx}"
fi

mkdir -p "${VENDORS_DIR}"

echo "============================================================================"
echo "Installing NoxRHI dependencies (macOS ${SLANG_ARCH} / ${VCPKG_TRIPLET}) into:"
echo "  ${VENDORS_DIR}"
echo "Skipped on macOS (Windows/Vulkan-only):"
echo "  - VulkanMemoryAllocator-Hpp"
echo "  - D3D12MemoryAllocator"
echo "  - NVIDIA Streamline SDK"
echo "  - NVIDIA NRD / NRI SDK"
echo "============================================================================"

# ----------------------------------------------------------------------------
# 1. Slang (v2026.22.1 macOS prebuilt binaries + headers — targets MSL/SPIR-V)
# ----------------------------------------------------------------------------
if [[ "${SKIP_SLANG}" -eq 1 ]]; then
    echo "[1/4] Skipping Slang (--no-slang). Pass -DNRI_ENABLE_SLANG=OFF to setup_build.sh."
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
        echo "[1/4] Slang \"${SLANG_INSTALLED}\" installed, ${SLANG_VERSION}-macos-${SLANG_ARCH} pinned: replacing it."
        rm -rf "${SLANG_DIR}"
    fi

    if [[ ! -f "${SLANG_DIR}/lib/libslang-compiler.dylib" && ! -f "${SLANG_DIR}/lib/libslang.dylib" ]]; then
        echo "[1/4] Downloading Slang ${SLANG_VERSION} (macos-${SLANG_ARCH})..."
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
        echo "[1/4] Slang ${SLANG_VERSION} (macos-${SLANG_ARCH}) already present, skipping."
    fi
fi

# ----------------------------------------------------------------------------
# 2. Apple metal-cpp (Metal 4 C++ headers: Foundation, Metal, QuartzCore, MetalFX)
# ----------------------------------------------------------------------------
METAL_CPP_TAG="release/metal-cpp_macOS27.0.1_iOS27.0.1"
METAL_CPP_DIR="${VENDORS_DIR}/metal-cpp"
if [[ ! -f "${METAL_CPP_DIR}/Metal/Metal.hpp" ]]; then
    echo "[2/4] Cloning Apple metal-cpp (${METAL_CPP_TAG})..."
    rm -rf "${METAL_CPP_DIR}"
    git clone --depth 1 --branch "${METAL_CPP_TAG}" https://github.com/apple/metal-cpp "${METAL_CPP_DIR}"
else
    echo "[2/4] Apple metal-cpp already present, skipping."
fi

# ----------------------------------------------------------------------------
# 3. Dear ImGui (docking branch - standalone ImGuiDemo example only)
# ----------------------------------------------------------------------------
IMGUI_DIR="${VENDORS_DIR}/imgui"
if [[ "${SKIP_EXAMPLES}" -eq 1 ]]; then
    echo "[3/4] Skipping Dear ImGui (--no-examples)."
elif [[ ! -f "${IMGUI_DIR}/imgui.h" ]]; then
    echo "[3/4] Cloning Dear ImGui (docking branch)..."
    rm -rf "${IMGUI_DIR}"
    git clone --depth 1 --branch docking https://github.com/ocornut/imgui.git "${IMGUI_DIR}"
else
    echo "[3/4] Dear ImGui already present, skipping."
fi

# ----------------------------------------------------------------------------
# 4. vcpkg + SDL3 + stb (standalone examples only)
# ----------------------------------------------------------------------------
VCPKG_ROOT="${VENDORS_DIR}/vcpkg"
if [[ "${SKIP_EXAMPLES}" -eq 1 ]]; then
    echo "[4/4] Skipping vcpkg / SDL3 / stb (--no-examples)."
else
    if [[ ! -x "${VCPKG_ROOT}/vcpkg" ]]; then
        if [[ ! -d "${VCPKG_ROOT}/.git" ]]; then
            echo "[4/4] Cloning vcpkg into \"${VCPKG_ROOT}\"..."
            rm -rf "${VCPKG_ROOT}"
            git clone https://github.com/Microsoft/vcpkg.git "${VCPKG_ROOT}"
        else
            echo "[4/4] vcpkg repository already cloned, bootstrapping..."
        fi
        (cd "${VCPKG_ROOT}" && ./bootstrap-vcpkg.sh -disableMetrics)
    else
        echo "[4/4] vcpkg executable already present."
    fi

    VCPKG_CACHE_DIR="${TMPDIR:-/tmp}/vcpkg-cache"
    mkdir -p "${VCPKG_CACHE_DIR}"
    export VCPKG_BINARY_SOURCES="clear;files,${VCPKG_CACHE_DIR},readwrite"

    echo "      Ensuring SDL3, GLFW3, and stb (${VCPKG_TRIPLET}) are installed via vcpkg..."
    "${VCPKG_ROOT}/vcpkg" install sdl3 glfw3 stb --triplet="${VCPKG_TRIPLET}"
fi

echo
echo "All macOS NoxRHI dependencies are ready in \"${VENDORS_DIR}\"."
