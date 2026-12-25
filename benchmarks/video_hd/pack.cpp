#include <cuda.h>
#include <cstdint>
#include "pixel.h"
#include "build/kernel.h"

// Fixed-point BT.601 conversion followed by projection to the model's luma input.
// Launches asynchronously on a per-thread CUDA stream; call pack_sync once per row.
namespace {
thread_local CUstream stream = nullptr;
thread_local CUmodule module = nullptr;
thread_local CUfunction kernel = nullptr;

bool prepare() {
    if (!stream && cuStreamCreate(&stream, CU_STREAM_DEFAULT) != CUDA_SUCCESS) return false;
    if (!kernel) {
        if (cuModuleLoadData(&module, ptx) != CUDA_SUCCESS ||
            cuModuleGetFunction(&kernel, module, "sample") != CUDA_SUCCESS) return false;
    }
    return true;
}
} // namespace

extern "C" int pack(uint8_t *out, int clip, int height, const uint8_t *y, int pitch,
                    const uint8_t *u, int chroma, const uint8_t *v) {
    int k = height / 1080;
    Input src{y,u,v,pitch,chroma,5*k,(clip*37 % 160)*2*k,(clip*17 % 90)*2*k};
    if (v) {
        for (int i=0; i<320*180; ++i) out[i] = pixel(src,i);
        return 0;
    }
    if (!prepare()) return 1;
    void *args[] = {&src, &out};
    if (cuLaunchKernel(kernel,225,1,1,256,1,1,0,stream,args,nullptr) != CUDA_SUCCESS) return 1;
    return 0;
}

extern "C" int pack_sync() {
    if (!stream) return 0;
    return cuStreamSynchronize(stream) == CUDA_SUCCESS ? 0 : 1;
}

extern "C" void *pack_stream() {
    if (!prepare()) return nullptr;
    return (void *)stream;
}
