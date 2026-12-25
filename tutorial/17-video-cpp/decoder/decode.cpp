// One persistent FFmpeg context and one single-producer ring per local GPU.
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
}
#include <cuda_runtime_api.h>
#include <atomic>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

struct Queue {
    const int64_t *ids;
    uint8_t *frames, *targets;
    uint64_t *published, *consumed;
};

namespace {
constexpr int width = 320, height = 180, pixels = width * height;
void check(int result) {
    if (result < 0) {
        char msg[AV_ERROR_MAX_STRING_SIZE];
        av_strerror(result, msg, sizeof(msg));
        throw std::runtime_error(msg);
    }
}

void produce(int device, const char *name, const uint8_t *bytes, const int64_t *offset,
             Queue q, int rows, int batch, std::atomic<bool>& stop) {
    auto cuda = [](cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    };
    cuda(cudaSetDevice(device));
    cuda(cudaFree(nullptr));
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
    const int stride = batch * 8;
    int count = 0;
    for (int index = 0; index <= rows * stride; ++index) {
        if (stop.load()) return;
        if (index == rows * stride) {
            check(avcodec_send_packet(ctx.get(), nullptr));
        } else {
            int64_t clip = q.ids[index / 8];
            if (clip < 0 || clip >= 450) throw std::runtime_error("bad clip");
            int pos = int(clip) * 8 + index % 8;
            int64_t size = offset[pos+1] - offset[pos];
            if (size <= 0 || size > INT32_MAX) throw std::runtime_error("bad packet");
            check(av_new_packet(pkt.get(), int(size)));
            std::memcpy(pkt->data, bytes + offset[pos], size);
            check(avcodec_send_packet(ctx.get(), pkt.get()));
            av_packet_unref(pkt.get());
        }
        while (true) {
            int status = avcodec_receive_frame(ctx.get(), frame.get());
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) break;
            check(status);
            if (count >= rows * stride || frame->width != width || frame->height != height ||
                frame->format != AV_PIX_FMT_CUDA)
                throw std::runtime_error("unexpected decoder output");
            int row = count / stride;
            if (count % stride == 0) {
                while (__atomic_load_n(q.consumed, __ATOMIC_ACQUIRE) + 2 <= uint64_t(row)) {
                    if (stop.load()) return;
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
            }
            // Pack pitched NVDEC surfaces and the reference into the GPU slot once.
            int clip = count / 8;
            auto slot = q.frames + (clip % (2 * batch)) * 9 * pixels;
            cuda(cudaMemcpy2D(slot + (count%8)*pixels, width, frame->data[0], frame->linesize[0],
                              width, height, cudaMemcpyDeviceToDevice));
            if (count%8 == 7)
                cuda(cudaMemcpy(slot + 8*pixels, q.targets + q.ids[clip]*pixels, pixels, cudaMemcpyDeviceToDevice));
            av_frame_unref(frame.get());
            if (++count % stride == 0) {
                cuda(cudaStreamSynchronize(nullptr));
                __atomic_store_n(q.published, uint64_t(row + 1), __ATOMIC_RELEASE);
            }
        }
    }
    if (count != rows * stride) throw std::runtime_error("short decode");
    while (__atomic_load_n(q.consumed, __ATOMIC_ACQUIRE) < uint64_t(rows)) {
        if (stop.load()) return;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
} // namespace

extern "C" int decode(const char *name, const uint8_t *bytes, const int64_t *offset,
                      Queue *queues, int workers, int rows, int batch) {
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    try {
        for (int i=0; i<workers; ++i) threads.emplace_back([&, i] {
            try { produce(i, name, bytes, offset, queues[i], rows, batch, stop); }
            catch (const std::exception& e) {
                std::fprintf(stderr, "decoder %d: %s\n", i, e.what());
                stop.store(true);
            }
        });
    } catch (...) { stop.store(true); }
    for (auto& thread : threads) thread.join();
    return stop.load() ? 1 : 0;
}
