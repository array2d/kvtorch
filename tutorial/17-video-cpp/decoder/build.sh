#!/usr/bin/env bash
# Standard FFmpeg development packages or a PyAV wheel with matching configured headers.
set -eu
cd "$(dirname "$0")"
if [ -n "${FFMPEG_HEADERS:-}" ]; then
    libs=$(python3 -c 'import av,pathlib;print(pathlib.Path(av.__file__).resolve().parents[1]/"av.libs")')
    set -- -I"$FFMPEG_HEADERS" "$libs"/libavcodec-*.so.* "$libs"/libavutil-*.so.* "-Wl,--disable-new-dtags,-rpath,$libs"
else
    set -- $(pkg-config --cflags --libs libavcodec libavutil)
fi
cuda=${CUDA_HOME:-/usr/local/cuda}
mkdir -p build
"${CXX:-g++}" -O3 -std=c++17 -pthread -shared -fPIC -I"$cuda/include" decode.cpp -L"$cuda/lib64" -lcudart -o build/decode.so "$@"
