// SPDX-License-Identifier: MIT
#include "paged_mqa_logits/dispatch.h"

#include "paged_mqa_logits/opus/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <string>

namespace deepgemm {
namespace {

enum class Backend { opus, native };

bool is_one_of(int64_t value, std::initializer_list<int64_t> values) {
    for (const int64_t candidate : values) {
        if (value == candidate) return true;
    }
    return false;
}

// This is the only cross-implementation selection point. Device tensor contents,
// including context_lens and block_table, must not affect the selected backend.
Backend select_backend(const torch::Tensor& q,
                       const std::string& implementation, int64_t kernel_id, bool gfx936,
                       bool opus_supported, bool native_supported) {
    std::string requested = implementation;
    const char* override = std::getenv("DEEPGEMM_PAGED_MQA_LOGITS_BACKEND");
    const bool overridden = override && *override;
    // The environment override takes precedence on both architectures, including
    // explicit implementation/kernel_id arguments. An unsupported override fails.
    if (overridden) {
        TORCH_CHECK(std::strcmp(override, "opus") == 0 || std::strcmp(override, "native") == 0,
                    "paged_mqa_logits: DEEPGEMM_PAGED_MQA_LOGITS_BACKEND must be opus or native");
        requested = override;
    }
    TORCH_CHECK(requested == "auto" || requested == "opus" || requested == "native",
                "paged_mqa_logits: implementation must be auto, opus, or native");
    if (requested == "opus" || (requested == "auto" && kernel_id != -1)) {
        TORCH_CHECK(opus_supported, "paged_mqa_logits: OPUS backend does not support these tensor metadata");
        return Backend::opus;
    }
    if (requested == "native") {
        TORCH_CHECK(native_supported, "paged_mqa_logits: native backend does not support these tensor metadata");
        TORCH_CHECK(overridden || kernel_id == -1,
                    "paged_mqa_logits: kernel_id applies only to the OPUS backend");
        return Backend::native;
    }
    TORCH_CHECK(opus_supported || native_supported,
                "paged_mqa_logits: neither backend supports these tensor metadata");
    if (!native_supported) return Backend::opus;
    if (!opus_supported) return Backend::native;

    // Prefer OPUS for supported single-request shapes on either architecture.
    return !gfx936 || q.size(0) == 1 ? Backend::opus : Backend::native;
}

void print_debug_info(const torch::Tensor& q,
                      const torch::Tensor& fused_kv_cache,
                      const torch::Tensor& weights,
                      const torch::Tensor& context_lens,
                      const torch::Tensor& block_table,
                      int64_t max_model_len,
                      const std::optional<torch::Tensor>& out,
                      bool clean_logits,
                      const std::string& implementation,
                      int64_t kernel_id,
                      bool gfx936,
                      Backend backend) {
    hipStreamCaptureStatus capture_status{};
    TORCH_CHECK(hipStreamIsCapturing(at::hip::getCurrentHIPStream(), &capture_status) == hipSuccess,
                "paged_mqa_logits: cannot query HIP stream capture status");
    const char* phase = capture_status == hipStreamCaptureStatusNone ? "eager" :
                        capture_status == hipStreamCaptureStatusActive ? "capture" : "capture_invalidated";
    std::ostringstream log;
    log << "[paged_mqa_logits] arch=" << (gfx936 ? "gfx936" : "gfx938")
        << " logical_device=" << static_cast<int>(q.get_device()) << " phase=" << phase << '\n'
        << "  backend=" << (backend == Backend::opus ? "opus" : "native")
        << " requested_implementation=" << implementation << " requested_kernel_id=" << kernel_id << '\n';
    const auto print_tensor = [&log](const char* name, const torch::Tensor& tensor) {
        log << "  " << name << ": shape=" << tensor.sizes() << " dtype=" << tensor.scalar_type()
            << " stride=" << tensor.strides() << '\n';
    };
    print_tensor("q", q);
    print_tensor("fused_kv_cache", fused_kv_cache);
    print_tensor("weights", weights);
    print_tensor("context_lens", context_lens);
    print_tensor("block_table", block_table);
    if (out) {
        print_tensor("out", *out);
    } else {
        log << "  out: None\n";
    }
    // Debug-only blocking copy on the current stream. Never read device values
    // during capture; graph replay does not re-enter this host logging path.
    if (capture_status == hipStreamCaptureStatusNone) {
        const torch::Tensor lengths = context_lens.cpu();
        const int32_t* values = lengths.data_ptr<int32_t>();
        const auto bounds = std::minmax_element(values, values + lengths.numel());
        log << "  context_lens: values=[";
        for (int64_t i = 0; i < lengths.numel(); ++i) {
            if (i != 0) log << ", ";
            log << values[i];
        }
        log << "] min=" << *bounds.first << " max=" << *bounds.second << '\n';
    } else {
        log << "  context_lens: values/min/max=<not read during capture>\n";
    }
    log << "  max_model_len=" << max_model_len << " clean_logits=" << (clean_logits ? "true" : "false") << '\n';
    std::fputs(log.str().c_str(), stderr);
}

}  // namespace

torch::Tensor paged_mqa_logits(const torch::Tensor& q,
                               const torch::Tensor& fused_kv_cache,
                               const torch::Tensor& weights,
                               const torch::Tensor& context_lens,
                               const torch::Tensor& block_table,
                               int64_t max_model_len,
                               std::optional<torch::Tensor> out,
                               bool clean_logits,
                               const std::string& implementation,
                               int64_t kernel_id) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.size(0) > 0 && q.size(3) == 128,
                "paged_mqa_logits: Q must be GPU [B,R,H,128] with B>0");
    const int64_t batch = q.size(0), next_n = q.size(1), heads = q.size(2);
    TORCH_CHECK(batch * next_n <= 65535 && is_one_of(heads, {8, 16, 32, 64}),
                "paged_mqa_logits: B*R must fit uint16 and H must be 8/16/32/64");
    TORCH_CHECK(max_model_len > 0 && max_model_len <= INT_MAX,
                "paged_mqa_logits: max_model_len must be a positive int32 width");
    TORCH_CHECK(fused_kv_cache.dim() == 4 && fused_kv_cache.size(0) > 0 && fused_kv_cache.size(2) == 1,
                "paged_mqa_logits: cache must be [P,S,1,D+scale]");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch * next_n && weights.size(1) == heads &&
                weights.scalar_type() == at::kFloat,
                "paged_mqa_logits: weights must be FP32 [B*R,H]");
    TORCH_CHECK(context_lens.dim() == 1 && context_lens.size(0) == batch &&
                context_lens.scalar_type() == at::kInt,
                "paged_mqa_logits: context_lens must be int32 [B]");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == batch && block_table.size(1) > 0 &&
                block_table.scalar_type() == at::kInt,
                "paged_mqa_logits: block_table must be int32 [B,T]");
    for (const auto& tensor : {q, fused_kv_cache, weights, context_lens, block_table}) {
        TORCH_CHECK(tensor.is_cuda() && tensor.device() == q.device() && !tensor.requires_grad(),
                    "paged_mqa_logits: inputs must be inference tensors on the same GPU");
    }
    TORCH_CHECK(q.is_contiguous() && weights.is_contiguous() && context_lens.is_contiguous(),
                "paged_mqa_logits: Q, weights, and context_lens must be contiguous");
    TORCH_CHECK(fused_kv_cache.stride(3) == 1 &&
                fused_kv_cache.stride(2) == fused_kv_cache.size(3) &&
                fused_kv_cache.stride(1) == fused_kv_cache.size(3) &&
                fused_kv_cache.stride(0) % sizeof(float) == 0 && block_table.stride(1) == 1,
                "paged_mqa_logits: unsupported fused cache or page-table strides");
    if (out) {
        TORCH_CHECK(out->is_cuda() && out->device() == q.device() && out->is_contiguous() &&
                    !out->requires_grad() && out->scalar_type() == at::kFloat && out->dim() == 2 &&
                    out->size(0) == batch * next_n && out->size(1) == max_model_len,
                    "paged_mqa_logits: out must be contiguous FP32 [B*R,max_model_len] on input GPU");
        for (const auto& tensor : {q, fused_kv_cache, weights, context_lens, block_table}) {
            TORCH_CHECK(!out->is_alias_of(tensor), "paged_mqa_logits: out must not alias inputs");
        }
    }

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(device_of(q));
    static thread_local int cached_device = -1;
    static thread_local bool cached_gfx936 = false;
    static thread_local bool cached_gfx938 = false;
    if (cached_device != q.get_device()) {
        hipDeviceProp_t prop{};
        TORCH_CHECK(hipGetDeviceProperties(&prop, q.get_device()) == hipSuccess,
                    "paged_mqa_logits: cannot query HIP device");
        cached_gfx936 = std::strncmp(prop.gcnArchName, "gfx936", 6) == 0;
        cached_gfx938 = std::strncmp(prop.gcnArchName, "gfx938", 6) == 0;
        cached_device = q.get_device();
    }
    const bool gfx936 = cached_gfx936;
    const bool gfx938 = cached_gfx938;
    TORCH_CHECK(gfx936 || gfx938, "paged_mqa_logits: this build supports gfx936/gfx938 only");

    const int64_t page_size = fused_kv_cache.size(1);
    const auto q_dtype = q.scalar_type(), cache_dtype = fused_kv_cache.scalar_type();
    const bool fp8_cache = cache_dtype == at::kByte && fused_kv_cache.size(3) == 132;
    const bool int8_cache = cache_dtype == at::kChar && fused_kv_cache.size(3) == 132;
    const bool half_cache = (cache_dtype == at::kHalf || cache_dtype == at::kBFloat16) &&
                            fused_kv_cache.size(3) == 128;
    const bool fp8_q = q_dtype == at::ScalarType::Float8_e4m3fn;
    const bool opus_supported = fp8_q && fp8_cache && is_one_of(page_size, {1, 64}) &&
                                 is_one_of(next_n, {1, 2, 4}) && is_one_of(heads, {32, 64}) &&
                                 fused_kv_cache.size(0) <= INT_MAX / (page_size * 132) &&
                                 fused_kv_cache.is_contiguous() && block_table.is_contiguous();
    const bool native_supported = is_one_of(page_size, {4, 8, 16, 32, 64}) &&
                                   ((fp8_cache && (fp8_q || q_dtype == at::kBFloat16) &&
                                     is_one_of(next_n, {1, 2})) ||
                                    (int8_cache && q_dtype == at::kChar && next_n >= 1 && next_n <= 5) ||
                                    (half_cache && q_dtype == cache_dtype && next_n >= 1 && next_n <= 5));
    const Backend backend = select_backend(q, implementation, kernel_id, gfx936,
                                           opus_supported, native_supported);
    const char* debug = std::getenv("DEEPGEMM_PAGED_MQA_LOGITS_DEBUG");
    if (debug && std::strcmp(debug, "1") == 0) {
        print_debug_info(q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
                         out, clean_logits, implementation, kernel_id, gfx936, backend);
    }
    if (backend == Backend::opus) {
        return opus::paged_mqa_logits(q, fused_kv_cache, weights, context_lens, block_table,
                                       out, max_model_len, kernel_id, clean_logits);
    }

    // gfx936 has no native FP8 MMAC. Match the upstream native public wrapper's
    // FP8-Q to BF16 conversion; gfx938 keeps FP8 Q for its native FP8 MMAC path.
    const torch::Tensor compute_q = gfx936 && fp8_q && fp8_cache ? q.to(at::kBFloat16) : q;
    const bool small_block = page_size < 16;
    torch::Tensor result = paged_mqa_logits_native(
        compute_q, fused_kv_cache, weights, context_lens, block_table,
        static_cast<int>(max_model_len), clean_logits, small_block ? std::nullopt : out);
    if (out && small_block) {
        // The upstream small-block kernel writes into padded storage. Preserve
        // an exact-width supplied output without changing its boundary stores.
        out->copy_(result);
        return *out;
    }
    return result;
}

}  // namespace deepgemm
