# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`FlashAttentionImpl.do_kv_cache_update` must write a cache without flash-attn.

`reshape_and_cache_flash` is imported only under
`is_flash_attn_varlen_func_available()`, so on a backend without a flash-attn
symbol the method used to raise `NameError` before writing a byte. Any
speculator whose draft keeps its own KV cache then died on the draft's first
forward -- measured on ROCm gfx1201 with the Inkling2 DSpark draft, where the
whole speculative path was unreachable.

The fallback calls `triton_reshape_and_cache_flash`, which reads the plane
strides off the two views of the interleaved cache, so the K/V split costs no
unpacking. These tests call the real method with a shim `self` and force the
missing-symbol branch, which makes them run on CUDA too -- they are not a check
of whether the flash-attn package happens to be installed:

* both planes receive their own values, at the interleaved layout's actual
  strides, compared against a reference that indexes by block and page;
* the quantized path applies `k_scale`/`v_scale` before the store, which is
  what the flash-attn op does and what a bare cast would silently skip;
* the padding case is covered: `slot_mapping` is shorter than the padded
  key/value, and only the mapped tokens are written.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends import flash_attn as flash_attn_backend
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="the KV cache write is a device kernel; skip instead of passing vacuously",
)

BLOCKS = 4
# 64 is what the Inkling2 draft cache is allocated with on gfx1201 -- measured
# (50354, 8, 64, 256) bf16 -- and the kernel reads the page size off the view.
PAGES = [64, 16]


def _impl(num_kv_heads: int, head_dim: int, kv_cache_dtype: str = "auto"):
    """The `self` the method actually touches, without building a whole backend."""
    return SimpleNamespace(
        attn_type=None,
        head_size=head_dim,
        kv_cache_dtype=kv_cache_dtype,
        num_kv_heads=num_kv_heads,
    )


def _cache(num_kv_heads: int, head_dim: int, page: int, dtype=torch.float32):
    """The cache shape vLLM's worker allocates: (blocks, heads, page, 2 * head_dim)."""
    return torch.zeros(
        BLOCKS, num_kv_heads, page, 2 * head_dim, device="cuda", dtype=dtype
    )


def _reference(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    head_dim: int,
    page: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """The write by plain indexing, in the interleaved layout the cache declares."""
    num_kv_heads = key.shape[1] if key.dim() == 3 else key.shape[-1] // head_dim
    out = kv_cache.clone()
    num_mapped = slot_mapping.shape[0]
    for t in range(num_mapped):
        slot = int(slot_mapping[t])
        if slot < 0:
            continue
        block, page_idx = divmod(slot, page)
        out[block, :, page_idx, :head_dim] = (k_scale * key[t]).reshape(
            num_kv_heads, head_dim
        )
        out[block, :, page_idx, head_dim:] = (v_scale * value[t]).reshape(
            num_kv_heads, head_dim
        )
    return out


@pytest.fixture(params=PAGES)
def page(request):
    return request.param


@pytest.fixture
def without_flash_attn(monkeypatch):
    """Force the branch a backend without the flash-attn symbol takes."""
    monkeypatch.setattr(
        flash_attn_backend, "is_flash_attn_varlen_func_available", lambda: False
    )
    monkeypatch.setattr(
        flash_attn_backend,
        "reshape_and_cache_flash",
        None,
        raising=False,
    )


def test_the_missing_symbol_branch_is_the_one_under_test(without_flash_attn):
    """Guard against the fixture silently not taking effect, testing the CUDA path."""
    assert flash_attn_backend.is_flash_attn_varlen_func_available() is False


@pytest.mark.parametrize("num_kv_heads", [8, 2])
@pytest.mark.parametrize("head_dim", [128, 64])
def test_the_fallback_writes_both_planes_at_the_cache_strides(
    num_kv_heads, head_dim, page, without_flash_attn
):
    torch.manual_seed(0)
    num_tokens = 9
    key = torch.randn(num_tokens, num_kv_heads * head_dim, device="cuda")
    value = torch.randn(num_tokens, num_kv_heads * head_dim, device="cuda")
    slot_mapping = torch.tensor([0, 1, 2, 15, 16, 17, 31, 32, 63], device="cuda")
    kv_cache = _cache(num_kv_heads, head_dim, page)
    layer = SimpleNamespace(
        _k_scale=torch.tensor(1.0, device="cuda"),
        _v_scale=torch.tensor(1.0, device="cuda"),
    )

    expected = _reference(key, value, kv_cache, slot_mapping, head_dim, page)
    FlashAttentionImpl.do_kv_cache_update(
        _impl(num_kv_heads, head_dim), layer, key, value, kv_cache, slot_mapping
    )

    torch.testing.assert_close(kv_cache, expected, rtol=0, atol=0)


def test_the_fallback_reads_a_three_dimensional_input_too(page, without_flash_attn):
    """A draft passes `(tokens, heads, head_size)`; the unflatten is not needed."""
    num_kv_heads, head_dim = 2, 64
    torch.manual_seed(1)
    key = torch.randn(4, num_kv_heads, head_dim, device="cuda")
    value = torch.randn(4, num_kv_heads, head_dim, device="cuda")
    slot_mapping = torch.tensor([3, 7, 20, 21], device="cuda")
    kv_cache = _cache(num_kv_heads, head_dim, page)
    layer = SimpleNamespace(
        _k_scale=torch.tensor(1.0, device="cuda"),
        _v_scale=torch.tensor(1.0, device="cuda"),
    )

    expected = _reference(key, value, kv_cache, slot_mapping, head_dim, page)
    FlashAttentionImpl.do_kv_cache_update(
        _impl(num_kv_heads, head_dim), layer, key, value, kv_cache, slot_mapping
    )

    torch.testing.assert_close(kv_cache, expected, rtol=0, atol=0)


def test_a_non_quantized_cache_is_written_through_unscaled(page, without_flash_attn):
    """`triton_reshape_and_cache_flash` scales only for a quantized cache.

    The wiring must not pre-scale on its way to the op, or an fp8 cache would
    be scaled twice; and a bf16 cache must land byte-exact. Both are visible
    here: the values below are compared with no scale applied at all.
    """
    num_kv_heads, head_dim = 2, 64
    torch.manual_seed(2)
    key = torch.randn(4, num_kv_heads * head_dim, device="cuda")
    value = torch.randn(4, num_kv_heads * head_dim, device="cuda")
    slot_mapping = torch.tensor([0, 1, 2, 3], device="cuda")
    layer = SimpleNamespace(
        # Deliberately not 1.0: a non-quantized write must ignore them.
        _k_scale=torch.tensor(0.5, device="cuda"),
        _v_scale=torch.tensor(0.25, device="cuda"),
    )

    kv_cache = _cache(num_kv_heads, head_dim, page, dtype=torch.bfloat16)
    expected = _reference(key, value, kv_cache, slot_mapping, head_dim, page)
    FlashAttentionImpl.do_kv_cache_update(
        _impl(num_kv_heads, head_dim), layer, key, value, kv_cache, slot_mapping
    )

    torch.testing.assert_close(kv_cache, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not (current_platform.has_device_capability(89) or current_platform.is_xpu()),
    reason="an fp8 KV cache needs native fp8e4nv, which this device does not have",
)
def test_an_fp8_cache_divides_by_the_scale_the_way_the_flash_attn_op_does(
    page, without_flash_attn
):
    """fp8 is the one case the op scales, and it divides -- so the wiring must not."""
    num_kv_heads, head_dim = 2, 64
    torch.manual_seed(4)
    key = torch.randn(4, num_kv_heads * head_dim, device="cuda")
    value = torch.randn(4, num_kv_heads * head_dim, device="cuda")
    slot_mapping = torch.tensor([0, 1, 2, 3], device="cuda")
    k_scale, v_scale = 0.5, 0.25
    layer = SimpleNamespace(
        _k_scale=torch.tensor(k_scale, device="cuda"),
        _v_scale=torch.tensor(v_scale, device="cuda"),
    )
    fp8 = current_platform.fp8_dtype()
    kv_cache = _cache(num_kv_heads, head_dim, page, dtype=fp8)

    expected = _reference(
        key,
        value,
        kv_cache,
        slot_mapping,
        head_dim,
        page,
        k_scale=1.0 / k_scale,
        v_scale=1.0 / v_scale,
    )
    FlashAttentionImpl.do_kv_cache_update(
        _impl(num_kv_heads, head_dim, kv_cache_dtype="fp8"),
        layer,
        key,
        value,
        kv_cache,
        slot_mapping,
    )

    torch.testing.assert_close(kv_cache, expected, rtol=0, atol=0)


def test_padded_tokens_beyond_the_slot_mapping_are_not_written(
    page, without_flash_attn
):
    """`key`/`value` are padded to the capture size while `slot_mapping` is not."""
    num_kv_heads, head_dim = 2, 64
    torch.manual_seed(3)
    key = torch.randn(6, num_kv_heads * head_dim, device="cuda")
    value = torch.randn(6, num_kv_heads * head_dim, device="cuda")
    slot_mapping = torch.tensor([0, 5, 6], device="cuda")  # 3 of 6 rows are padding
    kv_cache = _cache(num_kv_heads, head_dim, page)
    layer = SimpleNamespace(
        _k_scale=torch.tensor(1.0, device="cuda"),
        _v_scale=torch.tensor(1.0, device="cuda"),
    )

    expected = _reference(key, value, kv_cache, slot_mapping, head_dim, page)
    FlashAttentionImpl.do_kv_cache_update(
        _impl(num_kv_heads, head_dim), layer, key, value, kv_cache, slot_mapping
    )

    torch.testing.assert_close(kv_cache, expected, rtol=0, atol=0)
