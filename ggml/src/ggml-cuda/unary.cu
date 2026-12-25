#include "common-context.cuh"
#include "common-launch.cuh"
#include "unary.cuh"
#include "convert.cuh"

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_neg(float x) {
    return -x;
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_gelu(float x) {
    return ggml_cuda_op_gelu_single(x);
}

static __device__ __forceinline__ float op_gelu_erf(float x) {
    const float SQRT_2_INV = 0.70710678118654752440084436210484f;

    return 0.5f*x*(1.0f + erff(x*SQRT_2_INV));
}

static __device__ __forceinline__ float op_gelu_quick(float x) {
    const float GELU_QUICK_COEF = -1.702f;

    return x * (1.0f / (1.0f + expf(GELU_QUICK_COEF * x)));
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_relu(float x) {
    return fmaxf(x, 0);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqr(float x) {
    return x * x;
}

static __device__ __forceinline__ float op_relu_sqr(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_sin(float x) {
    return sinf(x);
}

static __device__ __forceinline__ float op_cos(float x) {
    return cosf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_expm1(float x) {
    return expm1f(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static __device__ __forceinline__ float op_floor(float x) {
    return floorf(x);
}

static __device__ __forceinline__ float op_ceil(float x) {
    return ceilf(x);
}

static __device__ __forceinline__ float op_round(float x) {
    return roundf(x);
}

static __device__ __forceinline__ float op_trunc(float x) {
    return trunc(x);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel(const T * x, T * dst, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[i])));
}

template <float (*op)(float), typename T>
static void unary_cuda(const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel<op, T>, launch_params, x, dst, k);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    int64_t rem = i;
    const int64_t i0 = rem % ne00; rem /= ne00;
    const int64_t i1 = rem % ne01; rem /= ne01;
    const int64_t i2 = rem % ne02;
    const int64_t i3 = rem / ne02;
    const size_t src_byte_offset = i0 * nb00 + i1 * nb01 + i2 * nb02 + i3 * nb03;
    const size_t dst_byte_offset = i0 * nb0  + i1 * nb1  + i2 * nb2  + i3 * nb3;
    const T * src_ptr = (const T *)((const char *)x   + src_byte_offset);
          T * dst_ptr = (      T *)((      char *)dst + dst_byte_offset);

    ggml_cuda_pdl_sync();
    *dst_ptr = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(*src_ptr)));
}

template <float (*op)(float), typename T>
static void unary_cuda_strided(
        const T * x, T * dst, const int k,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const size_t nb00, const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_op_kernel_strided<op, T>, launch_params,
        x, dst, k, ne00, ne01, ne02, nb00, nb01, nb02, nb03, nb0, nb1, nb2, nb3);
}

template <float (*op)(float)>
void ggml_cuda_op_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), stream);
        } else {
            unary_cuda<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), stream);
        }
    } else {
        if (src0->type == GGML_TYPE_F16) {
            unary_cuda_strided<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else if (src0->type == GGML_TYPE_BF16) {
            unary_cuda_strided<op>((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        } else {
            unary_cuda_strided<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0),
                src0->ne[0], src0->ne[1], src0->ne[2],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], stream);
        }
    }
}

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_abs>(ctx, dst);
}

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sgn>(ctx, dst);
}

void ggml_cuda_op_neg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_neg>(ctx, dst);
}

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_step>(ctx, dst);
}

void ggml_cuda_op_gelu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu>(ctx, dst);
}

void ggml_cuda_op_gelu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_gelu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_quick>(ctx, dst);
}

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_tanh>(ctx, dst);
}

void ggml_cuda_op_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_relu>(ctx, dst);
}

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sigmoid>(ctx, dst);
}

void ggml_cuda_op_hardsigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardsigmoid>(ctx, dst);
}

void ggml_cuda_op_hardswish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardswish>(ctx, dst);
}

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_exp>(ctx, dst);
}

void ggml_cuda_op_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqr>(ctx, dst);
}

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqrt>(ctx, dst);
}

void ggml_cuda_op_sin(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sin>(ctx, dst);
}

void ggml_cuda_op_cos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_cos>(ctx, dst);
}

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_log>(ctx, dst);
}

void ggml_cuda_op_elu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_elu>(ctx, dst);
}

void ggml_cuda_op_floor(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_floor>(ctx, dst);
}

void ggml_cuda_op_ceil(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_ceil>(ctx, dst);
}

void ggml_cuda_op_round(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_round>(ctx, dst);
}

void ggml_cuda_op_trunc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_trunc>(ctx, dst);
}

void ggml_cuda_op_expm1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_expm1>(ctx, dst);
}

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_softplus>(ctx, dst);
}
/* gated ops */

template <float (*op)(float), typename T>
static __global__ void unary_gated_op_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1) {
    ggml_cuda_pdl_lc();
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    ggml_cuda_pdl_sync();
    dst[i] = ggml_cuda_cast<T>(op(ggml_cuda_cast<float>(x[j0])) * ggml_cuda_cast<float>(g[j1]));
}

template <float (*op)(float), typename T>
static void unary_gated_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params((dim3)num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(unary_gated_op_kernel<op, T>, launch_params, x, g, dst, k, n, o0, o1);
}

template <float (*op)(float)>
void ggml_cuda_op_unary_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ((const int32_t *) dst->op_params)[1];

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (half *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        nv_bfloat16 * src0_p = (nv_bfloat16 *) src0_d;
        nv_bfloat16 * src1_p = (nv_bfloat16 *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (nv_bfloat16 *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(nv_bfloat16), src1_o / sizeof(nv_bfloat16), stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), stream);
    }
}

void ggml_cuda_op_reglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_relu>(ctx, dst);
}

void ggml_cuda_op_geglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu>(ctx, dst);
}

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst);
}

void ggml_cuda_op_geglu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_geglu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_quick>(ctx, dst);
}

// swiglu_oai

template <typename T>
static __global__ void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float alpha, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = ggml_cuda_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float alpha, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_oai_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, g, dst, k, n, o0, o1, alpha, limit);
}

void ggml_cuda_op_swiglu_oai(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    //const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    float * src0_p = (float *) src0_d;
    float * src1_p = (float *) src1_d;

    if (!src1) {
        src0_p += swapped ? nc : 0;
        src1_p += swapped ? 0 : nc;
    }

    swiglu_oai_cuda(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), alpha, limit, stream);
}

// swiglu_clamp

template <typename T>
static __global__ void swiglu_clamp_kernel(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T) ggml_cuda_op_swiglu_clamp_single((float) gate[j0], (float) up[j1], limit);
}

template <typename T>
static void swiglu_clamp_cuda(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_clamp_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(gate, up, dst, k, n, o0, o1, limit);
}

void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float limit = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

/* CUDA kernel + launcher for xIELU */

template <typename T>
static __global__ void xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float xi = ggml_cuda_cast<float>(x[i]);

    const float gate_pos = (xi > 0.0f);
    const float y_pos = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = fminf(xi, eps);
    const float y_neg = (expm1f(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;

    dst[i] = ggml_cuda_cast<T>(out);
}

template <typename T>
static void xielu_cuda(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_XIELU_BLOCK_SIZE) / CUDA_XIELU_BLOCK_SIZE;
    xielu_kernel<<<num_blocks, CUDA_XIELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, alpha_n, alpha_p, beta, eps);
}

void ggml_cuda_op_xielu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16 ||  dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(src0->type == dst->type);

    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta    = ggml_get_op_params_f32(dst, 3);
    const float eps     = ggml_get_op_params_f32(dst, 4);

    if (src0->type == GGML_TYPE_F16) {
        xielu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else if (src0->type == GGML_TYPE_BF16) {
        xielu_cuda((const nv_bfloat16 *)src0_d, (nv_bfloat16 *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else {
        xielu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    }
}



/* silu_back */

static __device__ __forceinline__ float op_silu_back(float grad, float x) {
    const float s = 1.0f / (1.0f + expf(-x));
    return grad * s * (1.0f + x * (1.0f - s));
}

template <class T>
static __global__ void silu_back_kernel(const T * grad, const T * xf, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_silu_back((float)grad[i], (float)xf[i]);
}

template <class T>
static void silu_back_cuda(const T * grad, const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SILU_BACK_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE;
    silu_back_kernel<<<num_blocks, CUDA_SILU_BACK_BLOCK_SIZE, 0, stream>>>(grad, x, dst, k);
}

void ggml_cuda_op_silu_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // input from forward pass
    const ggml_tensor * src1 = dst->src[1]; // grads of forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        silu_back_cuda((const half *)src0_d, (const half *)src1_d, (half *)dst_d, ggml_nelements(src0), stream);
    } else {
        silu_back_cuda((const float*)src0_d, (const float*)src1_d, (float *)dst_d, ggml_nelements(src0), stream);
    }
}

/* leaky relu */

static __device__ __forceinline__ float op_leaky_relu(float x, const float negative_slope) {
    return fmaxf(x, 0) + fminf(x, 0.0f) * negative_slope;
}

template <class T>
static __global__ void leaky_relu_kernel(const T * x, T * dst, const int k, const float negative_slope) {
    const int i  = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_leaky_relu((float)x[i], negative_slope);
}

template <class T>
static void leaky_relu_cuda(const T * x, T * dst, const int k, const float negative_slope, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_RELU_BLOCK_SIZE - 1) / CUDA_RELU_BLOCK_SIZE;
    leaky_relu_kernel<<<num_blocks, CUDA_RELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, negative_slope);
}

void ggml_cuda_op_leaky_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F16) {
        leaky_relu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), negative_slope, stream);
    } else {
        leaky_relu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), negative_slope, stream);
    }
}

/* fused unary + mul */

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_impl(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    // unary_node: UNARY op applied to unary_node->src[0]
    // mul_node:   MUL(a, b) where one of a/b is unary_node
    // Output goes to mul_node->data

    const ggml_tensor * unary_src = unary_node->src[0];  // input to the unary op
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(unary_src));
    GGML_ASSERT(unary_src->nb[0] == ggml_element_size(unary_src));
    GGML_ASSERT(ggml_is_contiguous_1(other_src));
    GGML_ASSERT(other_src->nb[0] == ggml_element_size(other_src));
    GGML_ASSERT(ggml_are_same_shape(unary_src, other_src));

    GGML_ASSERT(unary_src->type == GGML_TYPE_F32 || unary_src->type == GGML_TYPE_F16 || unary_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(unary_src->type == other_src->type);
    GGML_ASSERT(unary_src->type == mul_node->type);

    cudaStream_t stream = ctx.stream();

    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = unary_src->ne[0];
    const int64_t unary_stride = unary_src->nb[1];
    const int64_t other_stride = other_src->nb[1];

    if (unary_src->type == GGML_TYPE_F16) {
        unary_gated_cuda<op>((const half *) unary_src->data, (const half *) other_src->data,
                             (half *) mul_node->data, k, nc,
                             unary_stride / sizeof(half), other_stride / sizeof(half), stream);
    } else if (unary_src->type == GGML_TYPE_BF16) {
        unary_gated_cuda<op>((const nv_bfloat16 *) unary_src->data, (const nv_bfloat16 *) other_src->data,
                             (nv_bfloat16 *) mul_node->data, k, nc,
                             unary_stride / sizeof(nv_bfloat16), other_stride / sizeof(nv_bfloat16), stream);
    } else {
        unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                             (float *) mul_node->data, k, nc,
                             unary_stride / sizeof(float), other_stride / sizeof(float), stream);
    }
}

void ggml_cuda_op_unary_mul(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_mul_impl<op_silu>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_impl<op_sigmoid>(ctx, unary_node, mul_node);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_mul_impl<op_softplus>(ctx, unary_node, mul_node);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused unary+mul");
    }
}

/* fused relu + sqr */

void ggml_cuda_op_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * relu_node, ggml_tensor * sqr_node) {
    const ggml_tensor * src = relu_node->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(src->type == sqr_node->type);

    const int k = ggml_nelements(src);
    if (src->type == GGML_TYPE_F16) {
        unary_cuda<op_relu_sqr>((const half *)src->data, (half *)sqr_node->data, k, stream);
    } else {
        unary_cuda<op_relu_sqr>((const float *)src->data, (float *)sqr_node->data, k, stream);
    }
}

/* fused relu + sqr + sparse-column BF16 GEMV (for ReLU^2 MLP ffn_down decode) */

static __global__ void transpose_bf16_kernel(
        const nv_bfloat16 * __restrict__ src,
        nv_bfloat16 * __restrict__ dst,
        const int64_t K,
        const int64_t M) {
    __shared__ nv_bfloat16 tile[32][33];
    const int64_t c_base = (int64_t) blockIdx.x * 32;
    const int64_t r_base = (int64_t) blockIdx.y * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    for (int i = 0; i < 32; i += 8) {
        const int64_t r = r_base + ty + i;
        const int64_t c = c_base + tx;
        if (r < M && c < K) {
            tile[ty + i][tx] = src[r * K + c];
        }
    }
    __syncthreads();

    for (int i = 0; i < 32; i += 8) {
        const int64_t c = c_base + ty + i;
        const int64_t r = r_base + tx;
        if (c < K && r < M) {
            dst[c * M + r] = tile[tx][ty + i];
        }
    }
}

// Single-block deterministic ReLU^2 + stream compaction for K = 12288 (1024 threads, 12 elems/thread via 3 float4s)
template <int ITEMS_PER_THREAD>
static __global__ void relu_sqr_compact_f32_kernel(
        const float * __restrict__ src,
        uint16_t * __restrict__ d_idx,
        float * __restrict__ d_val,
        uint32_t * __restrict__ d_count,
        const int K) {
    __shared__ uint32_t warp_cnt[32];
    __shared__ uint32_t warp_base[32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float vals[ITEMS_PER_THREAD];
    uint16_t idxs[ITEMS_PER_THREAD];
    uint32_t my_cnt = 0;

    const int n_vec4 = K >> 2;
    const float4 * src4 = reinterpret_cast<const float4 *>(src);

    #pragma unroll
    for (int g = 0; g < ITEMS_PER_THREAD / 4; ++g) {
        const int v4_idx = g * 1024 + tid;
        if (v4_idx < n_vec4) {
            const float4 v = src4[v4_idx];
            const int base = v4_idx << 2;
            const float r0 = v.x > 0.0f ? v.x * v.x : 0.0f;
            const float r1 = v.y > 0.0f ? v.y * v.y : 0.0f;
            const float r2 = v.z > 0.0f ? v.z * v.z : 0.0f;
            const float r3 = v.w > 0.0f ? v.w * v.w : 0.0f;
            vals[g * 4 + 0] = r0; idxs[g * 4 + 0] = (uint16_t)(base + 0); my_cnt += (r0 > 0.0f);
            vals[g * 4 + 1] = r1; idxs[g * 4 + 1] = (uint16_t)(base + 1); my_cnt += (r1 > 0.0f);
            vals[g * 4 + 2] = r2; idxs[g * 4 + 2] = (uint16_t)(base + 2); my_cnt += (r2 > 0.0f);
            vals[g * 4 + 3] = r3; idxs[g * 4 + 3] = (uint16_t)(base + 3); my_cnt += (r3 > 0.0f);
        } else {
            vals[g * 4 + 0] = 0.0f; vals[g * 4 + 1] = 0.0f;
            vals[g * 4 + 2] = 0.0f; vals[g * 4 + 3] = 0.0f;
        }
    }

    // Inclusive scan within warp
    uint32_t incl = my_cnt;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, incl, offset);
        if (lane >= offset) {
            incl += n;
        }
    }
    const uint32_t my_lane_off = incl - my_cnt;
    if (lane == 31) {
        warp_cnt[wid] = incl;
    }
    __syncthreads();

    if (wid == 0) {
        const uint32_t wc = warp_cnt[lane];
        uint32_t wincl = wc;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wincl, offset);
            if (lane >= offset) {
                wincl += n;
            }
        }
        warp_base[lane] = wincl - wc;
        if (lane == 31) {
            *d_count = wincl;
        }
    }
    __syncthreads();

    uint32_t pos = warp_base[wid] + my_lane_off;
    #pragma unroll
    for (int q = 0; q < ITEMS_PER_THREAD; ++q) {
        if (vals[q] > 0.0f) {
            d_idx[pos] = idxs[q];
            d_val[pos] = vals[q];
            ++pos;
        }
    }
}

// Sparse-column AXPY: y[row] = sum_{p=0..count-1} d_val[p] * W_T[d_idx[p] * M + row]
// Grid: (M/32), Block: 256 (8 warps). Each warp loads 32 contiguous BF16 (64B = 2 GDDR6 sectors).
static __global__ void mul_mat_vec_sparse_bf16_T_kernel(
        const nv_bfloat16 * __restrict__ W_T,
        const uint16_t * __restrict__ d_idx,
        const float * __restrict__ d_val,
        const uint32_t * __restrict__ d_count,
        float * __restrict__ dst,
        const int M) {
    __shared__ uint16_t s_idx[256];
    __shared__ float s_val[256];
    __shared__ float s_acc[8][32];

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int row = blockIdx.x * 32 + lane;
    const uint32_t count = *d_count;

    float acc = 0.0f;
    for (uint32_t base = 0; base < count; base += 256) {
        const uint32_t tile = (count - base < 256u) ? (count - base) : 256u;
        if ((uint32_t) threadIdx.x < tile) {
            s_idx[threadIdx.x] = d_idx[base + threadIdx.x];
            s_val[threadIdx.x] = d_val[base + threadIdx.x];
        }
        __syncthreads();

        uint32_t p = wid;
        for (; p + 24u < tile; p += 32u) {
            const int64_t c0 = s_idx[p +  0];
            const int64_t c1 = s_idx[p +  8];
            const int64_t c2 = s_idx[p + 16];
            const int64_t c3 = s_idx[p + 24];
            const float v0 = s_val[p +  0];
            const float v1 = s_val[p +  8];
            const float v2 = s_val[p + 16];
            const float v3 = s_val[p + 24];
            const float w0 = __bfloat162float(__ldg(&W_T[c0 * M + row]));
            const float w1 = __bfloat162float(__ldg(&W_T[c1 * M + row]));
            const float w2 = __bfloat162float(__ldg(&W_T[c2 * M + row]));
            const float w3 = __bfloat162float(__ldg(&W_T[c3 * M + row]));
            acc = fmaf(v0, w0, acc);
            acc = fmaf(v1, w1, acc);
            acc = fmaf(v2, w2, acc);
            acc = fmaf(v3, w3, acc);
        }
        for (; p < tile; p += 8u) {
            const int64_t c = s_idx[p];
            const float v = s_val[p];
            acc = fmaf(v, __bfloat162float(__ldg(&W_T[c * M + row])), acc);
        }
        __syncthreads();
    }

    s_acc[wid][lane] = acc;
    __syncthreads();
    if (wid == 0) {
        dst[row] = s_acc[0][lane] + s_acc[1][lane] + s_acc[2][lane] + s_acc[3][lane]
                 + s_acc[4][lane] + s_acc[5][lane] + s_acc[6][lane] + s_acc[7][lane];
    }
}

// Single-block zero-spill deterministic union ReLU^2 + compaction for batch B (2 <= B <= 8), K = 12288
// Pass 1 computes active mask in a uint16_t register; Pass 2 reads active values from L2 cache (~240 KB total).
template <int B>
static __global__ void relu_sqr_compact_union_f32_kernel(
        const float * __restrict__ src,
        uint16_t * __restrict__ d_idx,
        float * __restrict__ d_val,
        uint32_t * __restrict__ d_count,
        const int K) {
    __shared__ uint32_t warp_cnt[32];
    __shared__ uint32_t warp_base[32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    uint32_t act_mask = 0u;
    uint32_t my_cnt = 0u;

    // Pass 1: identify union-active channels (bit q in act_mask)
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int v4_idx = g * 1024 + tid;
        uint32_t m4 = 0u;
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const float4 v = reinterpret_cast<const float4 *>(src + (size_t) b * K)[v4_idx];
            if (v.x > 0.0f) m4 |= 1u;
            if (v.y > 0.0f) m4 |= 2u;
            if (v.z > 0.0f) m4 |= 4u;
            if (v.w > 0.0f) m4 |= 8u;
        }
        act_mask |= (m4 << (g * 4));
        my_cnt += __popc(m4);
    }

    uint32_t incl = my_cnt;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, incl, offset);
        if (lane >= offset) {
            incl += n;
        }
    }
    const uint32_t my_lane_off = incl - my_cnt;
    if (lane == 31) {
        warp_cnt[wid] = incl;
    }
    __syncthreads();

    if (wid == 0) {
        const uint32_t wc = warp_cnt[lane];
        uint32_t wincl = wc;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, wincl, offset);
            if (lane >= offset) {
                wincl += n;
            }
        }
        warp_base[lane] = wincl - wc;
        if (lane == 31) {
            *d_count = wincl;
        }
    }
    __syncthreads();

    // Pass 2: emit only active channels + squared ReLU values across B tokens
    uint32_t pos = warp_base[wid] + my_lane_off;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int c_base = (g * 1024 + tid) * 4;
        const uint32_t m4 = (act_mask >> (g * 4)) & 0xfu;
        if (m4 == 0u) {
            continue;
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (m4 & (1u << q)) {
                const int c = c_base + q;
                d_idx[pos] = (uint16_t) c;
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    const float x = src[(size_t) b * K + c];
                    d_val[pos * B + b] = x > 0.0f ? x * x : 0.0f;
                }
                ++pos;
            }
        }
    }
}

// Batched union sparse-column AXPY: reads each active W_T column ONCE for all B tokens
template <int B>
static __global__ void mul_mat_vec_sparse_bf16_T_batch_kernel(
        const nv_bfloat16 * __restrict__ W_T,
        const uint16_t * __restrict__ d_idx,
        const float * __restrict__ d_val,
        const uint32_t * __restrict__ d_count,
        float * __restrict__ dst,
        const int M) {
    __shared__ uint16_t s_idx[128];
    __shared__ float s_val[128 * B];
    __shared__ float s_acc[8][B][32];

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int row = blockIdx.x * 32 + lane;
    const uint32_t count = *d_count;

    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        acc[b] = 0.0f;
    }

    for (uint32_t base = 0; base < count; base += 128) {
        const uint32_t tile = (count - base < 128u) ? (count - base) : 128u;
        if ((uint32_t) threadIdx.x < tile) {
            s_idx[threadIdx.x] = d_idx[base + threadIdx.x];
        }
        for (uint32_t idx = (uint32_t) threadIdx.x; idx < tile * B; idx += 256u) {
            s_val[idx] = d_val[base * B + idx];
        }
        __syncthreads();

        uint32_t p = wid;
        for (; p + 8u < tile; p += 16u) {
            const int64_t c0 = s_idx[p];
            const int64_t c1 = s_idx[p + 8];
            const float w0 = __bfloat162float(__ldg(&W_T[c0 * M + row]));
            const float w1 = __bfloat162float(__ldg(&W_T[c1 * M + row]));
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                acc[b] = fmaf(s_val[p * B + b], w0, acc[b]);
                acc[b] = fmaf(s_val[(p + 8) * B + b], w1, acc[b]);
            }
        }
        for (; p < tile; p += 8u) {
            const int64_t c = s_idx[p];
            const float w = __bfloat162float(__ldg(&W_T[c * M + row]));
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                acc[b] = fmaf(s_val[p * B + b], w, acc[b]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        s_acc[wid][b][lane] = acc[b];
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            dst[(size_t) b * M + row] =
                  s_acc[0][b][lane] + s_acc[1][b][lane] + s_acc[2][b][lane] + s_acc[3][b][lane]
                + s_acc[4][b][lane] + s_acc[5][b][lane] + s_acc[6][b][lane] + s_acc[7][b][lane];
        }
    }
}

bool ggml_cuda_op_relu_sqr_mul_mat(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * relu_node,
        ggml_tensor * sqr_node,
        ggml_tensor * mm_node) {
    GGML_UNUSED(sqr_node);
    const ggml_tensor * src = relu_node->src[0];
    const ggml_tensor * W   = mm_node->src[0];
    const int64_t K = W->ne[0];
    const int64_t M = W->ne[1];
    const int64_t B = src->ne[1];
    if (K != 12288 || (M % 32) != 0 || B < 1 || B > 8) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                           (cap_status != cudaStreamCaptureStatusNone);

    auto it = ctx.sparse_bf16_cache.find(W->data);
    if (it == ctx.sparse_bf16_cache.end() || it->second.K != K || it->second.M != M) {
        if (capturing) {
            return false;
        }
        ggml_cuda_set_device(ctx.device);

        // Ensure scratch buffers exist (sized for max batch B=8)
        if (ctx.sparse_act_idx == nullptr) {
            CUDA_CHECK(cudaMalloc(&ctx.sparse_act_idx, 16384 * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&ctx.sparse_act_val, 16384 * 8 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&ctx.sparse_act_cnt, sizeof(uint32_t)));
        }

        // Leave at least 1 GiB free VRAM
        size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const size_t need_bytes = (size_t) K * (size_t) M * sizeof(nv_bfloat16);
        if (free_bytes < need_bytes + (1024ULL * 1024ULL * 1024ULL)) {
            return false;
        }

        void * data_T = nullptr;
        CUDA_CHECK(cudaMalloc(&data_T, need_bytes));
        const dim3 grid((K + 31) / 32, (M + 31) / 32);
        const dim3 block(32, 8);
        transpose_bf16_kernel<<<grid, block, 0, stream>>>(
            (const nv_bfloat16 *) W->data, (nv_bfloat16 *) data_T, K, M);
        CUDA_CHECK(cudaGetLastError());

        ggml_backend_cuda_context::sparse_bf16_entry entry;
        entry.data_T = data_T;
        entry.K = K;
        entry.M = M;
        entry.bytes = need_bytes;
        it = ctx.sparse_bf16_cache.insert_or_assign(W->data, entry).first;
    }

    auto * idx_ptr = (uint16_t *) ctx.sparse_act_idx;
    auto * val_ptr = (float *) ctx.sparse_act_val;
    auto * cnt_ptr = (uint32_t *) ctx.sparse_act_cnt;
    auto * wt_ptr  = (const nv_bfloat16 *) it->second.data_T;
    auto * src_ptr = (const float *) src->data;
    auto * dst_ptr = (float *) mm_node->data;

    #define LAUNCH_BATCH(BS) \
        relu_sqr_compact_union_f32_kernel<BS><<<1, 1024, 0, stream>>>(src_ptr, idx_ptr, val_ptr, cnt_ptr, (int) K); \
        CUDA_CHECK(cudaGetLastError()); \
        mul_mat_vec_sparse_bf16_T_batch_kernel<BS><<<(int)(M / 32), 256, 0, stream>>>(wt_ptr, idx_ptr, val_ptr, cnt_ptr, dst_ptr, (int) M); \
        CUDA_CHECK(cudaGetLastError());

    switch (B) {
        case 1:
            relu_sqr_compact_f32_kernel<12><<<1, 1024, 0, stream>>>(src_ptr, idx_ptr, val_ptr, cnt_ptr, (int) K);
            CUDA_CHECK(cudaGetLastError());
            mul_mat_vec_sparse_bf16_T_kernel<<<(int)(M / 32), 256, 0, stream>>>(wt_ptr, idx_ptr, val_ptr, cnt_ptr, dst_ptr, (int) M);
            CUDA_CHECK(cudaGetLastError());
            break;
        case 2: LAUNCH_BATCH(2); break;
        case 3: LAUNCH_BATCH(3); break;
        case 4: LAUNCH_BATCH(4); break;
        case 5: LAUNCH_BATCH(5); break;
        case 6: LAUNCH_BATCH(6); break;
        case 7: LAUNCH_BATCH(7); break;
        case 8: LAUNCH_BATCH(8); break;
        default: return false;
    }
    #undef LAUNCH_BATCH

    return true;
}
