#!/bin/bash
# build.sh -- builds ArcGap.
#   ./build.sh              GPU binaries in bin/ for sm_120 (RTX 50xx)
#   ARCH=sm_86 ./build.sh   another GPU: its compute capability
#   ./build.sh emul         CPU emulation builds (no GPU needed), for the CPU tests
#   ./build.sh test-cpu     emulation builds, then tests against an independent numpy sieve
#   ./build.sh test-gpu     GPU binaries, then the self-test and checks on the GPU
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
NVCC="${NVCC:-nvcc}"
ARCH="${ARCH:-sm_120}"
CXX="${CXX:-g++}"
mkdir -p bin
gpu() {
    for T in arcgap_search arcgap_sieve; do
        "$NVCC" -O3 -std=c++17 -arch=$ARCH -diag-suppress 68,177 -o bin/$T.new src/$T.cu || exit 1
        mv -f bin/$T.new bin/$T
    done
    echo "built bin/arcgap_search, bin/arcgap_sieve ($ARCH)"
}
emul() {
    for T in arcgap_search arcgap_sieve; do
        $CXX -x c++ -DEMUL -O2 -std=c++17 -Isrc -w -o bin/${T}_emul src/$T.cu || exit 1
    done
    $CXX -O2 -std=c++17 -Isrc -w -o bin/test_divq tests/test_divq.cpp || exit 1
    $CXX -O2 -std=c++17 -Isrc -Itests -w -o bin/test_gear_port tests/test_gear_port.cpp || exit 1
    echo "built the emulation and test binaries"
}
case "${1:-gpu}" in
    gpu)      gpu ;;
    emul)     emul ;;
    test-cpu) emul && bash tests/run_cpu_tests.sh ;;
    test-gpu) gpu && bash tests/run_gpu_tests.sh ;;
    *) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
