#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
VCPKG_TOOLCHAIN="${ROOT_DIR}/vendors/vcpkg/scripts/buildsystems/vcpkg.cmake"

ARCH="$(uname -m)"
if [[ "${ARCH}" == "arm64" ]]; then
    VCPKG_TRIPLET="${VCPKG_TRIPLET:-arm64-osx}"
else
    VCPKG_TRIPLET="${VCPKG_TRIPLET:-x64-osx}"
fi

# Options:
#   --xcode    Generate an Xcode project instead of Ninja / Unix Makefiles
#   --release  Configure Release build type (default: Debug, for single-config generators)
#   --debug    Configure Debug build type
# Any other arguments are forwarded directly to CMake (e.g. -DNRI_STATIC_LIBRARY=ON -DNRI_ENABLE_SLANG=OFF).
USE_XCODE=1
BUILD_TYPE="Debug"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --xcode)
            USE_XCODE=1
            shift
            ;;
        --release)
            BUILD_TYPE="Release"
            shift
            ;;
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

CMAKE_ARGS=(
    -S "${ROOT_DIR}"
    -B "${BUILD_DIR}"
    -DNRI_ENABLE_VULKAN=OFF
    -DNRI_ENABLE_D3D12=OFF
    -DNRI_ENABLE_METAL=ON
    -DNRI_ENABLE_STREAMLINE=OFF
    -DNRI_ENABLE_NRD=OFF
    -DNRI_ENABLE_NONE=ON
)

if [[ -f "${VCPKG_TOOLCHAIN}" ]]; then
    CMAKE_ARGS+=("-DCMAKE_TOOLCHAIN_FILE=${VCPKG_TOOLCHAIN}" "-DVCPKG_TARGET_TRIPLET=${VCPKG_TRIPLET}")
fi

if [[ ! -f "${ROOT_DIR}/vendors/slang/include/slang.h" ]]; then
    CMAKE_ARGS+=(-DNRI_ENABLE_SLANG=OFF)
fi

if [[ "${USE_XCODE}" -eq 1 ]]; then
    echo "Configuring NoxRHI for macOS (${VCPKG_TRIPLET}) with Xcode (Metal 4 + None backend)..."
    CMAKE_ARGS+=(-G "Xcode")
elif command -v ninja >/dev/null 2>&1; then
    echo "Configuring NoxRHI for macOS (${VCPKG_TRIPLET}) with Ninja (${BUILD_TYPE}, Metal 4 + None backend)..."
    CMAKE_ARGS+=(-G "Ninja" "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}")
else
    echo "Configuring NoxRHI for macOS (${VCPKG_TRIPLET}) with Unix Makefiles (${BUILD_TYPE}, Metal 4 + None backend)..."
    CMAKE_ARGS+=(-G "Unix Makefiles" "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}")
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    CMAKE_ARGS+=("${EXTRA_ARGS[@]}")
fi

if ! cmake "${CMAKE_ARGS[@]}"; then
    echo
    echo "CMake configuration failed. Make sure you ran scripts/install_dependencies.sh first."
    exit 1
fi

echo
if [[ "${USE_XCODE}" -eq 1 ]]; then
    echo "Xcode project generated: \"${BUILD_DIR}/NoxRHI.xcodeproj\""
    echo "Open it in Xcode or build with: cmake --build \"${BUILD_DIR}\" --config ${BUILD_TYPE} --parallel"
else
    echo "Build configured in: \"${BUILD_DIR}\""
    echo "Build with: cmake --build \"${BUILD_DIR}\" --parallel"
    echo "Test with:  ctest --test-dir \"${BUILD_DIR}\" --output-on-failure"
fi
