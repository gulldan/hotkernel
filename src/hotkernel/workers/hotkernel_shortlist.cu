// Select the exact 32 largest BF16 scores of each row in one pass over the vocabulary.
#include <cuda_runtime.h>
#include <cstdint>

// Total order: NaNs first, +0 and -0 equal, smaller token IDs first on ties.
__device__ __forceinline__ unsigned int rank_key(unsigned short raw, unsigned int token) {
    unsigned int bits = raw;
    if ((bits & 0x7fffu) == 0u) bits=0;
    unsigned int rank = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
    if ((bits & 0x7fffu) > 0x7f80u) rank=0xffffu;
    return (rank << 16) | (0xffffu - token);
}

constexpr unsigned mask=0xffffffffu;
constexpr int K=32;
constexpr int CAP=256;

template<int Threads, int Count>
__global__ __launch_bounds__(Threads) void select_rows(const unsigned short* scores, long long* ids, int n) {
    const int t=threadIdx.x, lane=t&31, warp=t/32;
    scores+=static_cast<long long>(blockIdx.x)*n;
    ids+=static_cast<long long>(blockIdx.x)*K;
    __shared__ unsigned maxima[32][33], pool[CAP], count, bound, winners[32], winner;
    // Keep scores packed to 16 bits until local election. Fetch 128 bits
    // per lane on the aligned path. Odd row lengths use masked scalar loads.
    unsigned keys[Count / 2];
    unsigned high=0;
    if (!t) count=0;
    const bool aligned=(n&7)==0 && (reinterpret_cast<uintptr_t>(scores)&15)==0;
    #pragma unroll
    for (int j=0; j<Count/8; ++j) {
        const int base=(t+j*Threads)*8;
        union alignas(16) Packet { uint4 raw; unsigned short elem[8]; } value;
        if(aligned && base<n) {
            value.raw=*reinterpret_cast<const uint4*>(scores+base);
        } else {
            #pragma unroll
            for(int p=0;p<8;++p) {
                value.elem[p]=base+p<n ? scores[base+p] : 0;
            }
        }
        #pragma unroll
        for(int p=0;p<8;++p) {
            unsigned key=base+p<n ? rank_key(value.elem[p],base+p) : 0;
            if (p%2) keys[j*4+p/2]|=key&0xffff0000u;
            else keys[j*4+p/2]=key>>16;
            high=max(high,key);
        }
    }
    // Every index residue supplies a distinct candidate. Their minimum is a
    // safe lower bound on the 32nd largest key, regardless of distribution.
    maxima[warp][lane]=high;
    __syncthreads();

    #pragma unroll
    for(int i=0; i<32; i+=Threads/32) {
        int group=warp+i;
        unsigned v=lane < Threads/32 ? maxima[lane][group] : 0;
        v=__reduce_max_sync(mask,v);
        if (!lane) winners[group]=v;
    }
    __syncthreads();
    if (!warp) {
        unsigned l=__reduce_min_sync(mask,winners[lane]);
        if (!lane) bound=l;
    }
    __syncthreads();
    if (high>=bound) {
        #pragma unroll
        for(int j=0; j<Count; ++j) {
            int idx=8*(t+(j/8)*Threads)+(j%8);
            unsigned key=((keys[j/2] << (16*(1-j%2))) & 0xffff0000u)|(0xffffu-idx);
            if(idx<n && key>=bound) {
                unsigned pos=atomicAdd(&count,1u);
                if(pos<CAP) pool[pos]=key;
            }
        }
    }
    __syncthreads();
    if (count<=CAP) {
        if (!warp) {
            unsigned cand[CAP/32];
            #pragma unroll
            for(int i=0;i<CAP/32;i++) cand[i]=lane+i*32<count ? pool[lane+i*32] : 0;
            #pragma unroll 2
            for(int r=0;r<K;r++) {
                unsigned m=0;
                #pragma unroll
                for(int i=0;i<CAP/32;i++) m=max(m,cand[i]);
                unsigned chosen=__reduce_max_sync(mask,m);
                if(!lane) ids[r]=0xffffu-(chosen&0xffffu);
                #pragma unroll
                for(int i=0;i<CAP/32;i++) cand[i]=(cand[i]==chosen) ? 0 : cand[i];
            }
        }
        return;
    }
    // Adversarially concentrated rows can exceed the shared candidate buffer.
    // Elect winners directly from the original keys, with no truncation.
    #pragma unroll 1
    for(int r=0;r<K;r++) {
        unsigned m=__reduce_max_sync(mask,high);
        if(!lane) winners[warp]=m;
        __syncthreads();
        if(!warp) {
            unsigned chosen=__reduce_max_sync(mask,lane < Threads/32 ? winners[lane] : 0);
            if(!lane) { winner=chosen; ids[r]=0xffffu-(chosen&0xffffu); }
        }
        __syncthreads();
        unsigned chosen=winner;
        if(high==chosen) {
            high=0;
            #pragma unroll
            for(int j=0;j<Count;j++) {
                int idx=8*(t+(j/8)*Threads)+(j%8);
                unsigned key=((keys[j/2] << (16*(1-j%2))) & 0xffff0000u)|(0xffffu-idx);
                if(key==chosen) keys[j/2]&=~(0xffffu<<(16*(j%2)));
                high=max(high,(key==chosen) ? 0u : key);
            }
        }
        __syncthreads();
    }
}

extern "C" int launch(const unsigned short* scores, long long* ids, int m, int n, cudaStream_t stream) {
    if(n<K||n>65536||m<1) return cudaErrorInvalidValue;
    if(n<=16384) select_rows<256,64><<<m,256,0,stream>>>(scores,ids,n);
    else if(n<=32768) select_rows<512,64><<<m,512,0,stream>>>(scores,ids,n);
    else select_rows<1024,64><<<m,1024,0,stream>>>(scores,ids,n);
    return cudaGetLastError();
}
