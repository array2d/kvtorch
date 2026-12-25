#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${FFMPEG_HEADERS:?set to configured FFmpeg 8 source tree}"
libs=$(python3 -c 'import av,pathlib;print(pathlib.Path(av.__file__).resolve().parents[1]/"av.libs")')
cuda=${CUDA_HOME:-/usr/local/cuda}
mkdir -p build
"${CXX:-g++}" -std=c++17 -I"$cuda/include" compile.cpp -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lnvrtc -o build/compile
build/compile < pixel.h > build/kernel.h
"${CXX:-g++}" -O3 -std=c++17 -pthread -shared -fPIC -I"$cuda/include" -I"$FFMPEG_HEADERS" \
    decode.cpp pack.cpp -L"$cuda/lib64/stubs" -lcuda -L"$cuda/lib64" -lcudart "$libs"/libavcodec-*.so.* "$libs"/libavutil-*.so.* \
    "-Wl,--disable-new-dtags,-rpath,$libs" -o build/hd.so
