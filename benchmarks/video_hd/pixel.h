#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
#define INLINE __device__
#else
#define INLINE inline
#endif

struct Input {
    const uint8_t *y, *u, *v; // null v denotes interleaved NV12
    int pitch, chroma, scale, left, top;
};

INLINE int channel(int a) {
    a = (a + 128) >> 8;
    return a < 0 ? 0 : (a > 255 ? 255 : a);
}

INLINE uint8_t pixel(Input src, int i) {
    int x = src.left + (i % 320) * src.scale + src.scale / 2;
    int y = src.top + (i / 320) * src.scale + src.scale / 2;
    int pos = (y / 2) * src.chroma + (src.v ? x / 2 : (x / 2) * 2);
    int a = 298 * (src.y[y * src.pitch + x] - 16);
    int u = src.u[pos] - 128;
    int v = (src.v ? src.v[pos] : src.u[pos + 1]) - 128;
    int r = channel(a + 409*v), g = channel(a - 100*u - 208*v), b = channel(a + 516*u);
    return (77*r + 150*g + 29*b + 128) >> 8;
}

#ifdef __CUDACC_RTC__
extern "C" __global__ void sample(Input src, uint8_t *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 320 * 180) out[i] = pixel(src, i);
}

#endif
