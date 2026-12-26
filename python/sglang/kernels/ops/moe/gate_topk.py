import torch
import triton
import triton.language as tl


@triton.jit
def get_topmask_and_fullmask(x):
    tl.static_assert(
        x.dtype.is_int_unsigned(), "floating-point value must be passed as bits"
    )
    tm: tl.constexpr = 1 << (-1 + x.dtype.primitive_bitwidth)
    fm: tl.constexpr = (1 << x.dtype.primitive_bitwidth) - 1
    tm_arr = tl.full(x.shape, tm, dtype=x.dtype)
    fm_arr = tl.full(x.shape, fm, dtype=x.dtype)
    return tm_arr, fm_arr


@triton.jit
def fpval_to_key(x):
    tm, fm = get_topmask_and_fullmask(x)
    return x ^ tl.where((x & tm) != 0, fm, tm)


# Negative NaNs key below -inf padding under fpval_to_key;
# mask by dtype first (x != x can fold; uint16 conflates fp16/bf16).
@triton.jit
def _sanitize_nan_for_topk(
    x, x_dtype: tl.constexpr, x_utype: tl.constexpr, valid_mask=None
):
    u = x.to(x_utype, bitcast=True)
    if x_dtype == tl.float32:
        abs_mask_bits: tl.constexpr = 0x7FFFFFFF
        exp_mask_bits: tl.constexpr = 0x7F800000
        neg_inf_bits: tl.constexpr = 0xFF800000
    elif x_dtype == tl.bfloat16:
        abs_mask_bits: tl.constexpr = 0x7FFF
        exp_mask_bits: tl.constexpr = 0x7F80
        neg_inf_bits: tl.constexpr = 0xFF80
    elif x_dtype == tl.float16:
        abs_mask_bits: tl.constexpr = 0x7FFF
        exp_mask_bits: tl.constexpr = 0x7C00
        neg_inf_bits: tl.constexpr = 0xFC00
    elif x_dtype == tl.float8e5:
        abs_mask_bits: tl.constexpr = 0x7F
        exp_mask_bits: tl.constexpr = 0x7C
        neg_inf_bits: tl.constexpr = 0xFC
    else:
        tl.static_assert(False, "unsupported floating-point dtype")
    abs_mask = tl.full(u.shape, abs_mask_bits, dtype=x_utype)
    exp_mask = tl.full(u.shape, exp_mask_bits, dtype=x_utype)
    neg_inf = tl.full(u.shape, neg_inf_bits, dtype=x_utype)
    is_nan = (u & abs_mask) > exp_mask
    if valid_mask is not None:
        return tl.where(valid_mask & ~is_nan, u, neg_inf)
    return tl.where(is_nan, neg_inf, u)


@triton.jit
def key_to_fpval(x):
    tm, fm = get_topmask_and_fullmask(x)
    return x ^ tl.where((x & tm) == 0, fm, tm)


@triton.jit
def indx_to_key(idx, N_PAD: tl.constexpr):
    return N_PAD - idx


@triton.jit
def key_to_indx(idx, N_PAD: tl.constexpr):
    return N_PAD - idx


@triton.jit
def _streaming_topk_kernel(
    x_ptr,
    stride_xm,
    values_ptr,
    indices_ptr,
    M,
    N,  # num_experts
    N_PAD: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    RETURN_VALUES: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offs_m < M

    # Setup dtypes: sorting uses unsigned dtype where we pack the value into
    # the upper bits and the index into the lower bits
    x_nbits: tl.constexpr = x_ptr.dtype.element_ty.primitive_bitwidth
    x_utype: tl.constexpr = tl.dtype(f"uint{x_nbits}")
    if x_nbits < 16:
        # Ensure that we leave at least 16 bits for the expert index even if
        # the input dtype is smaller than 16 bits:
        y_nbits: tl.constexpr = 32
    else:
        y_nbits: tl.constexpr = x_nbits * 2
    x_ultype: tl.constexpr = tl.dtype(f"uint{y_nbits}")
    x_dtype: tl.constexpr = x_ptr.dtype.element_ty

    # Iterate in reverse column order to only mask cols on the 1st iter
    num_iters: tl.constexpr = N_PAD // BLOCK_SIZE_N - 1
    offs_x_n = num_iters * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_x_n < N

    # First masked iteration
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_x_n[None, :]
    x = tl.load(x_ptrs, mask=(mask_m[:, None] & mask_n[None, :]), other=float("-inf"))
    # Pass mask_n so fp8e5 padding gets exact -inf (0xFC); tl.load saturates -inf to 0xFB.
    x = _sanitize_nan_for_topk(x, x_dtype, x_utype, mask_n[None, :])
    x = fpval_to_key(x)
    x = (x.to(x_ultype) << 16) | indx_to_key(offs_x_n, N_PAD)[None, :]
    acc = tl.topk(x, K_POW2, dim=1)

    # Subsequent iterations
    for _i in (tl.static_range if num_iters <= 4 else range)(num_iters):
        acc = tl.bitonic_merge(acc)  # ensure sorted ascending for the merge
        x_ptrs -= BLOCK_SIZE_N
        offs_x_n -= BLOCK_SIZE_N
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=float("-inf"))
        x = _sanitize_nan_for_topk(x, x_dtype, x_utype)
        x = fpval_to_key(x)
        x = (x.to(x_ultype) << 16) | indx_to_key(offs_x_n, N_PAD)[None, :]
        acc = tl.maximum(acc, tl.topk(x, K_POW2, dim=1))

    offs_k = tl.arange(0, K_POW2)
    mask_k = offs_k < K
    # Sort by descending value
    acc = tl.sort(acc, dim=1, descending=True)
    # Mask out the last K_POW2 - K values
    acc = tl.where(mask_k[None, :], acc, 0)
    # Rotate expert index into upper 16 bits
    acc = (acc << (y_nbits - 16)) | (acc >> 16)
    # iiii0000vvvvvvvv --> 0000iiii:
    y_indices_raw = (acc >> (y_nbits - 16)).to(tl.uint32)
    y_indices = key_to_indx(y_indices_raw, N_PAD)
    # iiii0000vvvvvvvv --> vvvvvvvv:
    y_values_raw = acc.to(x_utype)
    y_values = key_to_fpval(y_values_raw).to(x_dtype, bitcast=True)

    offs_mk = offs_m[:, None] * K + offs_k[None, :]
    mask_mk = mask_m[:, None] & mask_k[None, :]
    if RETURN_VALUES:
        tl.store(values_ptr + offs_mk, y_values, mask=mask_mk)
    tl.store(indices_ptr + offs_mk, y_indices, mask=mask_mk)


def gate_topk(
    x: torch.Tensor,
    k: int,
    *,
    return_values: bool = True,
    _impl: str = "streaming",
):
    """
    Stable implementation of torch.topk(..., dim=-1) that is most efficient
    for small values of k.
    """
    assert x.is_contiguous(), f"{x.shape=} {x.stride()=}"
    assert x.ndim == 2, f"{x.shape=}"
    assert x.numel() <= 2**31, f"assumes int32 indexing: {x.shape=}"
    n_rows, n_cols = x.shape
    if return_values:
        values = torch.empty((n_rows, k), dtype=x.dtype, device=x.device)
    else:
        values = None
    # int32 indices: column ids fit int32 (numel <= 2**31, asserted above) and the
    # sole caller (Inkling gate) feeds the SRT MoeRunner topk-packing, which requires
    # int32. The kernel store casts to the buffer dtype, so this emits int32
    # directly — no separate .to(int32) downstream.
    indices = torch.empty((n_rows, k), dtype=torch.int32, device=x.device)
    if k > 32:
        # For larger topk, we need to reevaluate the kernel strategy
        raise NotImplementedError(f"topk kernels only support k <= 32: {k=}")

    if _impl == "streaming":
        BLOCK_SIZE_N = 32
        BLOCK_SIZE_M = 32
        grid = (triton.cdiv(n_rows, BLOCK_SIZE_M),)
        _streaming_topk_kernel[grid](
            x_ptr=x,
            stride_xm=x.stride(0),
            values_ptr=values,
            indices_ptr=indices,
            M=n_rows,
            N=n_cols,
            N_PAD=triton.cdiv(n_cols, BLOCK_SIZE_N) * BLOCK_SIZE_N,
            K=k,
            K_POW2=triton.next_power_of_2(k),
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            RETURN_VALUES=return_values,
        )
    else:
        raise NotImplementedError(
            f"topk kernels only support streaming implementation: {_impl=}"
        )

    if return_values:
        return values, indices
    return indices
