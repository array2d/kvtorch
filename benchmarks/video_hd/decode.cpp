// One persistent FFmpeg context and one single-producer ring per local GPU.
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
}
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <atomic>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <vector>

struct Queue {
    const int64_t *ids;
    uint8_t *frames, *targets;
    uint64_t *published, *consumed;
};

extern "C" int pack(uint8_t *, int, int, const uint8_t *, int, const uint8_t *, int, const uint8_t *);
extern "C" int pack_sync();
extern "C" void *pack_stream();
namespace {
constexpr int pixels = 320 * 180;
void check(int result) {
    if (result < 0) {
        char msg[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(result, msg, sizeof(msg));
        throw std::runtime_error(msg);
    }
}

void produce(int device, const char *name, const uint8_t *bytes, const int64_t *offset,
             Queue q, int rows, int batch, int height, int length, int lanes, int slots, int lane,
             std::atomic<int>* finished, std::mutex* publish_lock, std::atomic<bool>& stop) {
    auto cuda = [](cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    };
    cuda(cudaSetDevice(device));
    cuda(cudaFree(nullptr));
    // The Python DataLoader gives every worker process its own CUDA context, which
    // lets NVDEC run several independent decode sessions per GPU. Inside this one
    // process, create a separate context per lane thread to get the same isolation.
    cuInit(0);
    CUdevice cu_device;
    if (cuDeviceGet(&cu_device, device) != CUDA_SUCCESS) throw std::runtime_error("cuDeviceGet failed");
    CUcontext lane_context = nullptr;
    if (cuCtxCreate(&lane_context, 0, cu_device) != CUDA_SUCCESS || cuCtxSetCurrent(lane_context) != CUDA_SUCCESS)
        throw std::runtime_error("cuCtxCreate failed");
    struct ContextGuard {
        CUcontext context;
        ~ContextGuard() {
            if (context) cuCtxDestroy(context);
        }
    } guard{lane_context};
    auto codec = avcodec_find_decoder_by_name(name);
    if (!codec) throw std::runtime_error("missing decoder");
    auto free_ctx = [](AVCodecContext *p) { avcodec_free_context(&p); };
    auto free_pkt = [](AVPacket *p) { av_packet_free(&p); };
    auto free_frame = [](AVFrame *p) { av_frame_free(&p); };
    std::unique_ptr<AVCodecContext, decltype(free_ctx)> ctx(avcodec_alloc_context3(codec), free_ctx);
    std::unique_ptr<AVPacket, decltype(free_pkt)> pkt(av_packet_alloc(), free_pkt);
    std::unique_ptr<AVFrame, decltype(free_frame)> frame(av_frame_alloc(), free_frame);
    if (!ctx || !pkt || !frame) throw std::bad_alloc();
    ctx->thread_count = 1;
    ctx->pkt_timebase = AVRational{1, 60};
    AVDictionary *options = nullptr;
    av_dict_set(&options, "primary_ctx", "0", 0);
    av_dict_set(&options, "current_ctx", "1", 0);
    int rc = av_hwdevice_ctx_create(&ctx->hw_device_ctx, AV_HWDEVICE_TYPE_CUDA, nullptr, options, 0);
    av_dict_free(&options);
    check(rc);
    ctx->get_format = [](AVCodecContext*, const AVPixelFormat *formats) {
        for (; *formats != AV_PIX_FMT_NONE; ++formats)
            if (*formats == AV_PIX_FMT_CUDA) return *formats;
        return AV_PIX_FMT_NONE;
    };
    check(avcodec_open2(ctx.get(), codec, nullptr));
    auto position = [length](int id) {
        if (id < 0 || id >= 450) throw std::runtime_error("bad clip");
        return (id >= 375 ? 320 : 0) + ((id % 375) % (320 / length)) * length;
    };
    auto publish_ready = [&]() {
        std::lock_guard<std::mutex> guard(*publish_lock);
        uint64_t current = __atomic_load_n(q.published, __ATOMIC_ACQUIRE);
        while (current < uint64_t(rows) && finished[current].load(std::memory_order_acquire) >= batch) {
            __atomic_store_n(q.published, current + 1, __ATOMIC_RELEASE);
            ++current;
        }
    };
    // Clips are spread across all rows, so the number of lanes is not capped by batch.
    const int total = rows * batch;
    for (int clip_index = lane; clip_index < total; clip_index += lanes) {
        int row = clip_index / batch;
        while (__atomic_load_n(q.consumed, __ATOMIC_ACQUIRE) + uint64_t(slots) <= uint64_t(row)) {
            if (stop.load()) return;
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        int64_t clip = q.ids[clip_index];
        if (clip < 0 || clip >= 450) throw std::runtime_error("bad clip");
        int base = position(clip);
        auto slot = q.frames + (clip_index % (slots * batch)) * 9 * pixels;
        std::vector<AVFrame*> held;
        for (int t = 0; t < length; ++t) {
            if (stop.load()) return;
            int pos = base + t;
            int64_t size = offset[pos + 1] - offset[pos];
            if (size <= 0 || size > INT32_MAX) throw std::runtime_error("bad packet");
            check(av_new_packet(pkt.get(), int(size)));
            std::memcpy(pkt->data, bytes + offset[pos], size);
            check(avcodec_send_packet(ctx.get(), pkt.get()));
            av_packet_unref(pkt.get());
            while (true) {
                int status = avcodec_receive_frame(ctx.get(), frame.get());
                if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) break;
                check(status);
                if (frame->width != height * 16 / 9 || frame->height != height ||
                    frame->format != AV_PIX_FMT_CUDA)
                    throw std::runtime_error("unexpected decoder output");
                if (t % (length / 8) == 0) {
                    AVFrame *copy = av_frame_alloc();
                    if (!copy) throw std::bad_alloc();
                    av_frame_move_ref(copy, frame.get());
                    if (pack(slot + t / (length / 8) * pixels, clip, height,
                             copy->data[0], copy->linesize[0], copy->data[1], copy->linesize[1], nullptr))
                        throw std::runtime_error("CUDA crop failed");
                    held.push_back(copy);
                } else {
                    av_frame_unref(frame.get());
                }
            }
        }
        cuda(cudaMemcpyAsync(slot + 8*pixels, q.targets + clip*pixels, pixels,
                             cudaMemcpyDeviceToDevice, (cudaStream_t)pack_stream()));
        if (pack_sync()) throw std::runtime_error("CUDA crop sync failed");
        for (AVFrame *copy : held) av_frame_free(&copy);
        finished[row].fetch_add(1, std::memory_order_acq_rel);
        publish_ready();
    }
    while (__atomic_load_n(q.consumed, __ATOMIC_ACQUIRE) < uint64_t(rows)) {
        if (stop.load()) return;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
} // namespace

extern "C" int decode(const char *name, const uint8_t *bytes, const int64_t *offset,
                      Queue *queues, int workers, int rows, int batch, int height, int length, int lanes,
                      int slots) {
    if (lanes < 1 || lanes > 64 || slots < 2 || slots > 32 ||
        (height != 1080 && height != 2160) || (length != 32 && length != 64)) return 1;
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    std::unique_ptr<std::atomic<int>[]> finished;
    std::unique_ptr<std::mutex[]> locks;
    try {
        locks.reset(new std::mutex[workers]);
        finished.reset(new std::atomic<int>[workers * rows]);
        for (int j = 0; j < workers * rows; ++j) finished[j].store(0);
        for (int i=0; i<workers * lanes; ++i) threads.emplace_back([&, i] {
            try { produce(i/lanes, name, bytes, offset, queues[i/lanes], rows, batch, height, length,
                          lanes, slots, i%lanes, finished.get() + (i/lanes)*rows, &locks[i/lanes], stop); }
            catch (const std::exception& e) {
                std::fprintf(stderr, "decoder %d: %s\n", i, e.what());
                stop.store(true);
            }
        });
    } catch (...) { stop.store(true); }
    for (auto& thread : threads) thread.join();
    return stop.load() ? 1 : 0;
}
