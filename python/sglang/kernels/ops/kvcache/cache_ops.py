import torch
import triton
import triton.language as tl

_FP8_E4M3_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def _prepare_scale(scale):
    if scale is None:
        return 1.0, False, False
    if isinstance(scale, torch.Tensor) and scale.device.type != "cpu":
        return scale, True, True
    scalar = float(scale.item()) if isinstance(scale, torch.Tensor) else float(scale)
    return 1.0 / scalar, True, False


@triton.jit
def reshape_and_cache_flash(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_ptr,
    swa_slot_mapping_ptr,
    k_scale_ptr,
    v_scale_ptr,
    block_stride,
    value_block_stride,
    cache_token_stride: tl.constexpr,
    cache_head_stride: tl.constexpr,
    value_cache_token_stride: tl.constexpr,
    value_cache_head_stride: tl.constexpr,
    key_stride,
    value_stride,
    key_head_stride,
    value_head_stride,
    num_heads,
    head_size,
    BLOCK_SIZE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SWA: tl.constexpr,
    USE_K_SCALE: tl.constexpr,
    USE_V_SCALE: tl.constexpr,
    K_SCALE_IS_TENSOR: tl.constexpr,
    V_SCALE_IS_TENSOR: tl.constexpr,
    CLAMP_K_FP8: tl.constexpr,
    CLAMP_V_FP8: tl.constexpr,
    IS_FNUZ: tl.constexpr,
):
    """
    Triton kernel for reshaping per-token K/V tensors into paged KV cache layout.

    Source layout:
        key/value: [num_tokens, num_heads, head_size]

    Target cache layout:
        cache: [num_blocks, block_size, num_heads, head_size]
        Token and head strides may describe a view of physical HND storage.

    Each Triton program instance handles:
        - one token (program_id(0))
        - one block of heads (program_id(1))

    Features:
        - optional SWA slot remapping
        - optional independent per-tensor K/V scaling and FP8 E4M3 saturation

    Args:
        key_ptr: Pointer to source key tensor.
        value_ptr: Pointer to source value tensor.
        key_cache_ptr: Pointer to destination key cache tensor.
        value_cache_ptr: Pointer to destination value cache tensor.
        slot_mapping_ptr: Maps token -> cache slot.
        swa_slot_mapping_ptr: Optional second-stage slot remap for SWA mode.
        k_scale_ptr: Optional device key scale pointer or precomputed host inverse scale.
        v_scale_ptr: Optional device value scale pointer or precomputed host inverse scale.
        block_stride: Stride between key cache blocks.
        value_block_stride: Stride between value cache blocks.
        cache_token_stride: Stride between key cache tokens.
        cache_head_stride: Stride between key cache heads.
        value_cache_token_stride: Stride between value cache tokens.
        value_cache_head_stride: Stride between value cache heads.
        key_stride: Stride between source key tokens.
        value_stride: Stride between source value tokens.
        key_head_stride: Stride between source key heads.
        value_head_stride: Stride between source value heads.
        num_heads: Number of attention heads.
        head_size: Hidden dimension per head.
        BLOCK_SIZE: Number of slots per cache block.
        HEAD_BLOCK: Number of heads processed per program.
        BLOCK_D: Vectorized dimension size (power-of-2 padded).
        HAS_SWA: Enable SWA remapping.
        USE_K_SCALE: Enable key scale division before storing.
        USE_V_SCALE: Enable value scale division before storing.
        K_SCALE_IS_TENSOR: Load key scale from device pointer instead of host scalar.
        V_SCALE_IS_TENSOR: Load value scale from device pointer instead of host scalar.
        CLAMP_K_FP8: Saturate keys to the FP8 E4M3 finite range before casting.
        CLAMP_V_FP8: Saturate values to the FP8 E4M3 finite range before casting.
        IS_FNUZ: Use the float8_e4m3fnuz finite bound (240.0) instead of 448.0.
    """

    token_idx = tl.program_id(0).to(tl.int64)
    head_block_idx = tl.program_id(1)

    # int64 offsets prevent int32 wraparound on >2 GiB per-layer KV pools.
    # Slot 0 is a valid write target; only negative slots are skipped.
    slot_idx = tl.load(slot_mapping_ptr + token_idx).to(tl.int64)
    if slot_idx < 0:
        return
    if HAS_SWA:
        slot_idx = tl.load(swa_slot_mapping_ptr + slot_idx).to(tl.int64)
        if slot_idx < 0:
            return

    block_idx = slot_idx // BLOCK_SIZE
    block_offset = slot_idx % BLOCK_SIZE
    key_base = key_ptr + token_idx * key_stride
    val_base = value_ptr + token_idx * value_stride
    k_cache_base = (
        key_cache_ptr + block_idx * block_stride + block_offset * cache_token_stride
    )
    v_cache_base = (
        value_cache_ptr
        + block_idx * value_block_stride
        + block_offset * value_cache_token_stride
    )

    head_idx = head_block_idx * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    head_mask = head_idx < num_heads
    head_idx = head_idx.to(tl.int64)
    dim_idx = tl.arange(0, BLOCK_D)
    mask = head_mask[:, None] & (dim_idx[None, :] < head_size)
    # Explicit E4M3 saturation (fnuz=240, fn=448) avoids overflow-to-NaN while preserving NaN.
    fp8_max = 240.0 if IS_FNUZ else 448.0

    src_k_off = head_idx[:, None] * key_head_stride + dim_idx[None, :]
    k = tl.load(key_base + src_k_off, mask=mask)
    if USE_K_SCALE:
        inv_k_scale = (
            tl.div_rn(1.0, tl.load(k_scale_ptr).to(tl.float32))
            if K_SCALE_IS_TENSOR
            else k_scale_ptr
        )
        k = k.to(tl.float32) * inv_k_scale
    if CLAMP_K_FP8:
        k_f32 = k.to(tl.float32)
        k = tl.where(
            k_f32 > fp8_max, fp8_max, tl.where(k_f32 < -fp8_max, -fp8_max, k_f32)
        )
    tgt_k_off = head_idx[:, None] * cache_head_stride + dim_idx[None, :]
    tl.store(k_cache_base + tgt_k_off, k.to(key_cache_ptr.dtype.element_ty), mask=mask)

    src_v_off = head_idx[:, None] * value_head_stride + dim_idx[None, :]
    v = tl.load(val_base + src_v_off, mask=mask)
    if USE_V_SCALE:
        inv_v_scale = (
            tl.div_rn(1.0, tl.load(v_scale_ptr).to(tl.float32))
            if V_SCALE_IS_TENSOR
            else v_scale_ptr
        )
        v = v.to(tl.float32) * inv_v_scale
    if CLAMP_V_FP8:
        v_f32 = v.to(tl.float32)
        v = tl.where(
            v_f32 > fp8_max, fp8_max, tl.where(v_f32 < -fp8_max, -fp8_max, v_f32)
        )
    tgt_v_off = head_idx[:, None] * value_cache_head_stride + dim_idx[None, :]
    tl.store(
        v_cache_base + tgt_v_off, v.to(value_cache_ptr.dtype.element_ty), mask=mask
    )


def launch_reshape_and_cache_flash(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    swa_slot_mapping=None,
    k_scale=None,
    v_scale=None,
):
    """
    Launch wrapper for reshape_and_cache_flash Triton kernel.

    This wrapper prepares launch configuration and dispatches the Triton kernel
    that writes token-major K/V tensors into paged KV cache layout (including
    HND permuted views). Slots < 0 are skipped; slot 0 is a valid write target.
    Supports optional SWA remapping, per-tensor K/V scales, and FP8 E4M3 saturation.

    Args:
        key: Source key tensor [num_tokens, num_heads, head_size], contiguous in the last dim.
        value: Source value tensor [num_tokens, num_heads, head_size], contiguous in the last dim.
        key_cache: Destination key cache [num_blocks, block_size, num_heads, head_size].
        value_cache: Destination value cache [num_blocks, block_size, num_heads, head_size].
        slot_mapping: Token-to-cache slot mapping.
        swa_slot_mapping: Optional SWA remapping table.
        k_scale: Optional key scaling factor (scalar or 0-dim/1-elem tensor).
        v_scale: Optional value scaling factor (scalar or 0-dim/1-elem tensor).
    """

    num_tokens, num_heads, head_size = key.shape
    if num_tokens == 0 or num_heads == 0 or head_size == 0:
        return

    BLOCK_D = triton.next_power_of_2(head_size)
    # Cap tile at 2048 elements to keep register pressure bounded while minimizing grid size.
    max_head_block = max(1, 2048 // BLOCK_D)
    HEAD_BLOCK = min(triton.next_power_of_2(num_heads), max_head_block)
    grid = (num_tokens, triton.cdiv(num_heads, HEAD_BLOCK))

    k_scale_arg, use_k_scale, k_scale_is_tensor = _prepare_scale(k_scale)
    v_scale_arg, use_v_scale, v_scale_is_tensor = _prepare_scale(v_scale)

    reshape_and_cache_flash[grid](
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        swa_slot_mapping,
        k_scale_arg,
        v_scale_arg,
        key_cache.stride(0),
        value_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        value_cache.stride(1),
        value_cache.stride(2),
        key.stride(0),
        value.stride(0),
        key.stride(1),
        value.stride(1),
        num_heads,
        head_size,
        BLOCK_SIZE=key_cache.shape[1],
        HEAD_BLOCK=HEAD_BLOCK,
        BLOCK_D=BLOCK_D,
        HAS_SWA=swa_slot_mapping is not None,
        USE_K_SCALE=use_k_scale,
        USE_V_SCALE=use_v_scale,
        K_SCALE_IS_TENSOR=k_scale_is_tensor,
        V_SCALE_IS_TENSOR=v_scale_is_tensor,
        CLAMP_K_FP8=(
            key_cache.dtype in _FP8_E4M3_DTYPES
            and (key.dtype != key_cache.dtype or k_scale is not None)
        ),
        CLAMP_V_FP8=(
            value_cache.dtype in _FP8_E4M3_DTYPES
            and (value.dtype != value_cache.dtype or v_scale is not None)
        ),
        IS_FNUZ=(
            key_cache.dtype == torch.float8_e4m3fnuz
            or value_cache.dtype == torch.float8_e4m3fnuz
        ),
    )
