"""CPU regression tests for examples/dequantize_gemm/quantize/utils.py general_compress."""

import importlib.util
from pathlib import Path

import pytest
import torch

_UTILS_PATH = Path(__file__).resolve().parents[3] / "examples" / "dequantize_gemm" / "quantize" / "utils.py"


def _load_general_compress():
    # Load utils.py directly to avoid importing native TileLang libraries via quantize/__init__.py.
    spec = importlib.util.spec_from_file_location("tilelang_dequantize_quantize_utils", _UTILS_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.general_compress


general_compress = _load_general_compress()


def _unpack(packed: torch.Tensor, source_bits: int) -> list[int]:
    mask = (1 << source_bits) - 1
    elems_per_byte = 8 // source_bits
    out: list[int] = []
    for byte in packed.to(torch.uint8).flatten().tolist():
        for k in range(elems_per_byte):
            out.append((byte >> (source_bits * k)) & mask)
    return out


@pytest.mark.parametrize(
    "source_bits, values",
    [
        (4, [-1, 3, -8, 7, 0, -2, 5, -5]),
        (2, [-1, 1, -2, 0, 1, -1, 0, -2]),
        (1, [-1, 0, -1, 1, 0, -1, 1, 0]),
        (8, [-128, -1, 0, 1, 127, -42, 42, -8]),
    ],
)
@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.int64, torch.float16])
def test_general_compress_masks_signed_values(source_bits, values, dtype):
    mask = (1 << source_bits) - 1
    weight = torch.tensor([values], dtype=dtype)
    packed = general_compress(weight, source_bits=source_bits, storage_dtype=torch.uint8)

    assert packed.shape == (1, len(values) // (8 // source_bits))
    assert packed.dtype == torch.uint8
    assert _unpack(packed, source_bits) == [v & mask for v in values]


def test_general_compress_masks_out_of_range_positive_values():
    weight = torch.tensor([[17, 2, 16, 3]], dtype=torch.int32)
    packed = general_compress(weight, source_bits=4, storage_dtype=torch.uint8)

    assert _unpack(packed, 4) == [1, 2, 0, 3]


def test_general_compress_unsigned_roundtrip_and_default_dtype():
    weight = torch.tensor([[0, 1, 7, 15, 8, 4, 2, 9]], dtype=torch.uint8)
    packed = general_compress(weight, source_bits=4)

    assert packed.dtype == torch.int8
    assert _unpack(packed, 4) == [0, 1, 7, 15, 8, 4, 2, 9]


def test_general_compress_preserves_leading_dims():
    weight = torch.tensor([[[-1, 3, -8, 7], [2, -3, 4, -5]]], dtype=torch.int8)
    packed = general_compress(weight, source_bits=4, storage_dtype=torch.uint8)

    assert packed.shape == (1, 2, 2)
    assert _unpack(packed, 4) == [v & 0xF for v in [-1, 3, -8, 7, 2, -3, 4, -5]]


@pytest.mark.parametrize("bad_bits", [0, -2, 3, 5, 6, 16])
def test_general_compress_rejects_invalid_source_bits(bad_bits):
    weight = torch.zeros((1, 8), dtype=torch.int8)
    with pytest.raises(ValueError, match="source_bits"):
        general_compress(weight, source_bits=bad_bits)
