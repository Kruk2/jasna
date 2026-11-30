#include <stdint.h>

// bwdif deinterlacing of one NV12/P010 frame: keeps one field and rebuilds the other.
//
// Port of FFmpeg's bwdif filter (LGPL-2.1-or-later, Thomas Mundt), bit-exact with
// `bwdif=mode=send_frame:deint=all` and `mode=send_field`; jasna/media/deinterlace.py holds the
// Torch reference. The first frame passes itself as `prev`, the last one as `next`.
// A frame is the luma plane followed by the interleaved chroma plane, both `stride` samples
// apart per row. Every rebuilt sample reads only its own column, so the interleaved UV plane
// filters like FFmpeg's planar U and V. One launch covers both planes.

namespace {

constexpr int kCoefLf0 = 4309, kCoefLf1 = 213;
constexpr int kCoefHf0 = 5570, kCoefHf1 = 3801, kCoefHf2 = 1016;
constexpr int kCoefSp0 = 5077, kCoefSp1 = 981;

// Reach is FFmpeg's bytes per sample, which its row bounds compare as rows.
template <typename Sample, int Shift, int Peak, int Reach>
__device__ __forceinline__ void deinterlace_sample(
    const Sample* __restrict__ prev,
    const Sample* __restrict__ cur,
    const Sample* __restrict__ next,
    Sample* __restrict__ dst,
    int stride,
    int height,
    int width,
    int kept_parity,
    int second_field,
    int intra
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int frame_row = blockIdx.y * blockDim.y + threadIdx.y;
    const int luma_height = height;
    const int rows = luma_height + luma_height / 2;
    if (col >= width || frame_row >= rows) {
        return;
    }
    const bool chroma = frame_row >= luma_height;
    const int base = chroma ? luma_height : 0;
    const int h = chroma ? luma_height / 2 : luma_height;
    const int y = frame_row - base;
    const int at = frame_row * stride + col;
    if (((y ^ kept_parity) & 1) == 0) {
        dst[at] = cur[at];
        return;
    }

    // The two copies of the rebuilt field around it in time: FFmpeg's prev2 and next2.
    const Sample* early = second_field ? cur : prev;
    const Sample* late = second_field ? next : cur;
    auto load = [&](const Sample* plane, int row) {
        return static_cast<int>(plane[(base + row) * stride + col] >> Shift);
    };
    const int last = h - 1;
    const int m1 = y > Reach - 1 ? y - 1 : y + 1;
    const int p1 = y + Reach < h ? y + 1 : y - 1;
    const int m2 = max(y - 2, 0), p2 = min(y + 2, last);
    const int m3 = max(y - 3, 0), p3 = min(y + 3, last);

    const int c = load(cur, m1);
    const int e = load(cur, p1);
    int value;
    if (intra && y >= 3 && y + 3 < h) {
        const int intra_m3 = y > 3 * Reach - 1 ? y - 3 : y + 1;
        const int intra_p3 = y + 3 * Reach < h ? y + 3 : y - 1;
        value = (kCoefSp0 * (c + e) - kCoefSp1 * (load(cur, intra_m3) + load(cur, intra_p3))) >> 13;
        value = min(max(value, 0), Peak);
    } else {
        const int early0 = load(early, y);
        const int late0 = load(late, y);
        const int d = (early0 + late0) >> 1;
        const int temporal_diff0 = abs(early0 - late0);
        const int temporal_diff1 = (abs(load(prev, m1) - c) + abs(load(prev, p1) - e)) >> 1;
        const int temporal_diff2 = (abs(load(next, m1) - c) + abs(load(next, p1) - e)) >> 1;
        int diff = max(max(temporal_diff0 >> 1, temporal_diff1), temporal_diff2);
        if (diff == 0) {
            value = d;
        } else {
            const bool edge = y < 4 || y + 5 > h;
            const bool spatial = !(y < 2 || y + 3 > h);
            int above2 = 0, below2 = 0;
            if (!edge || spatial) {
                above2 = load(early, m2) + load(late, m2);
                below2 = load(early, p2) + load(late, p2);
                const int b = (above2 >> 1) - c;
                const int f = (below2 >> 1) - e;
                const int dc = d - c;
                const int de = d - e;
                const int highest = max(max(de, dc), min(b, f));
                const int lowest = min(min(de, dc), max(b, f));
                diff = max(max(diff, lowest), -highest);
            }
            int interpol;
            if (edge) {
                interpol = (c + e) >> 1;
            } else {
                const int outer3 = load(cur, m3) + load(cur, p3);
                if (abs(c - e) > temporal_diff0) {
                    const int m4 = y - 4, p4 = y + 4;
                    const int high_frequency = (
                        kCoefHf0 * (early0 + late0)
                        - kCoefHf1 * (above2 + below2)
                        + kCoefHf2 * (load(early, m4) + load(late, m4) + load(early, p4) + load(late, p4))
                    ) >> 2;
                    interpol = (high_frequency + kCoefLf0 * (c + e) - kCoefLf1 * outer3) >> 13;
                } else {
                    interpol = (kCoefSp0 * (c + e) - kCoefSp1 * outer3) >> 13;
                }
            }
            interpol = min(max(interpol, d - diff), d + diff);
            value = min(max(interpol, 0), Peak);
        }
    }
    dst[at] = static_cast<Sample>(value << Shift);
}

}  // namespace

extern "C" __global__ void bwdif_nv12(
    const uint8_t* prev, const uint8_t* cur, const uint8_t* next, uint8_t* dst,
    int stride, int height, int width, int kept_parity, int second_field, int intra
) {
    deinterlace_sample<uint8_t, 0, 255, 1>(
        prev, cur, next, dst, stride, height, width, kept_parity, second_field, intra);
}

extern "C" __global__ void bwdif_p010(
    const uint16_t* prev, const uint16_t* cur, const uint16_t* next, uint16_t* dst,
    int stride, int height, int width, int kept_parity, int second_field, int intra
) {
    deinterlace_sample<uint16_t, 6, 1023, 2>(
        prev, cur, next, dst, stride, height, width, kept_parity, second_field, intra);
}
