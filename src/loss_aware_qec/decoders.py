"""Classical decoders applied to measured data bits and loss flags."""

from collections.abc import Sequence


def majority_decode(data_bits: Sequence[int]) -> int | None:
    """Strict majority of the bits; None on a tie."""
    ones = sum(data_bits)
    zeros = len(data_bits) - ones
    if ones == zeros:
        return None
    return int(ones > zeros)


def loss_aware_decode(data_bits: Sequence[int], loss_flags: Sequence[int]) -> int | None:
    """Drop flagged bits, then majority-vote the rest; None = abstain."""
    survivors = [bit for bit, flag in zip(data_bits, loss_flags, strict=True) if not flag]
    return majority_decode(survivors)
