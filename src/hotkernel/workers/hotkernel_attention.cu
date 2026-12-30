// FlashAttention-2 with every query head of one KV head in a single block, so each key page is read once.
#include <cuda_runtime.h>
#include "flash.h"
#include "flash_fwd_kernel.h"

using namespace FLASH_NAMESPACE;
// FA2 reduces keys in blocks of 128 for heads up to 64 wide and in blocks of 64 for wider ones.
template <int Head>
using Traits = Flash_fwd_kernel_traits<Head, 32, Head <= 64 ? 128 : 64, 2, false, false, cutlass::bfloat16_t>;

struct Args {
    void *q, *k, *v, *out, *lse;
    int *pages, *lengths, *starts;
    int batch, heads, groups, head, maximum, page, slots, stride;
    int64_t qstride, ostride, kbatch, krow, khead;
    float scale;
};

// No argument is modified. Only fields actually used by FA2 become registers.
template <int Head>
__global__ void grouped(__grid_constant__ const Args args) {
    using Traits = ::Traits<Head>;
    static_assert(Traits::kSmemSize <= 48 * 1024);
    static_assert(Traits::kNThreads / Traits::kGmemThreadsPerRow >= 8);
    const int b = blockIdx.z;
    const int h = blockIdx.y;
    const int start = args.starts[b];
    const int count = args.starts[b + 1] - start;
    const int group = args.groups;
    const int n = count * group;
    if (count <= 0 || count > args.maximum || args.lengths[b] < count) return;
    Flash_fwd_params p{};
    p.is_bf16 = p.is_causal = true;
    p.k_ptr = args.k;
    p.v_ptr = args.v;
    p.block_table = args.pages;
    p.block_table_batch_stride = args.stride;
    p.seqused_k = args.lengths;
    p.page_block_size = args.page;
    p.b = args.batch;
    p.h = p.h_k = args.heads;
    p.h_h_k_ratio = 1;
    p.d = p.d_rounded = Head;
    p.seqlen_q = n;
    p.seqlen_q_rounded = 128;
    p.total_q = p.b*p.seqlen_q;
    p.seqlen_k = args.slots*args.page;
    p.seqlen_k_rounded = ((p.seqlen_k + 127)/128)*128;
    p.num_splits = 1;
    p.scale_softmax = args.scale;
    p.scale_softmax_log2 = float(double(args.scale) * M_LOG2E);
    p.scale_softmax_rp_dropout = args.scale;
    p.p_dropout = p.rp_dropout = 1.f;
    p.p_dropout_in_uint8_t = 255;
    p.window_size_left = -1;
    p.q_head_stride = p.o_head_stride = args.groups*p.d;
    p.q_row_stride = p.o_row_stride = p.d;
    p.k_batch_stride = p.v_batch_stride = args.kbatch;
    p.k_row_stride = p.v_row_stride = args.krow;
    p.k_head_stride = p.v_head_stride = args.khead;
    p.softmax_lse_ptr = static_cast<float *>(args.lse) + (b*p.h + h)*(args.maximum*group - n);
    // CuTe's coalesced Q load and O store assign eight adjacent threads to
    // one row. Higher rows owned by the same thread lie outside this tile.
    const int copy_row = threadIdx.x / Traits::kGmemThreadsPerRow;
    const int token = copy_row < n ? copy_row / group : 0;
    p.q_ptr = static_cast<cutlass::bfloat16_t *>(args.q)
         + start*args.qstride + token*(args.qstride - p.q_head_stride);
    p.o_ptr = static_cast<cutlass::bfloat16_t *>(args.out)
         + start*args.ostride + token*(args.ostride - p.o_head_stride);
    // An MMA lane owns rows r and r+8. At most eight packed rows are live.
    // Shift FA2's right edge to K - count + floor(r / group) inclusive.
    const int r = (threadIdx.x & 31) / 4;
    p.window_size_right = r < n ? n - count + r/group - r : 0;
    compute_attn_1rowblock_splitkv<Traits, true, false, false, false, true, false, false, false>(p, b, h, 0, 0, 1);
}

template <int Head>
int start(const Args *a, cudaStream_t stream) {
    if (a->page < 1 || a->page % Traits<Head>::kGmemRowsPerThread || a->groups < 1 ||
        a->maximum < 1 || a->groups*a->maximum > 8) return -1;
    grouped<Head><<<dim3(1, a->heads, a->batch), Traits<Head>::kNThreads, Traits<Head>::kSmemSize, stream>>>(*a);
    return cudaGetLastError();
}

extern "C" int launch(const Args *a, cudaStream_t stream) {
    return a->head == 64 ? start<64>(a, stream) : a->head == 128 ? start<128>(a, stream) : -1;
}
