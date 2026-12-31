"""Learn fixed permutations of quantized activation channels. Requires NumPy 2."""

import numpy as np


def fit_order(zeros, bits):
    """Group by shared zero events. Output indices are new-position -> original.

    Preserve each activation scale and both 16-wide Q6 integer dot products.
    Pair the most frequently quiet remaining channel with the one that
    maximizes their shared quiet count. Repeat with pairs, then quartets.
    """
    group = 16 if bits == 6 else 32
    events = np.packbits(zeros.T, axis=1)
    events = np.pad(events, ((0, 0), (0, -events.shape[1] % 8)))
    masks = np.ascontiguousarray(events).view(np.uint64).reshape(-1, group, events.shape[1] // 8)
    ids = np.arange(zeros.shape[1]).reshape(-1, group, 1)
    rows = np.arange(len(ids))
    target = 8 if bits in (4, 5) else 4
    while ids.shape[-1] < target:
        count = np.bitwise_count(masks).sum(axis=2, dtype=np.int32)
        pairs = []
        for _ in range(ids.shape[1] // 2):
            a = count.argmax(axis=1)
            count[rows, a] = -1
            joint = masks & masks[rows, a][:, None, :]
            score = np.bitwise_count(joint).sum(axis=2, dtype=np.int32)
            score[count < 0] = -1
            b = score.argmax(axis=1)
            count[rows, b] = -1
            pairs.extend((a, b))
        positions = np.stack(pairs, axis=1)
        ids = ids[rows[:, None], positions].reshape(len(ids), -1, ids.shape[-1]*2)
        joined = masks[rows[:, None], positions]
        masks = joined[:, ::2] & joined[:, 1::2]
    # Align the quietest group across lanes. For nibble storage, channels
    # j and j+16 share a byte, so separate the halves of each octet.
    rank = np.argsort(-np.bitwise_count(masks).sum(axis=2, dtype=np.int32), axis=1, stable=True)
    ids = ids[rows[:, None], rank]
    if target == 8:
        ids = ids.reshape(-1, 4, 2, 4).transpose(0, 2, 1, 3)
    return ids.ravel()


def opportunities(zeros, bits):
    """Fractions of DP4A operands, weight words, 32-byte sectors and warps.

    Storage counts cover the main weight planes, excluding scale metadata
    and separate high-bit planes. Assume ideal predication on one token.
    """
    q = zeros.reshape(len(zeros), -1, 8, 4).all(axis=-1)
    words = q if bits == 8 else q[:, :, :4] & q[:, :, 4:]
    result = {"empty_dp4a": float(q.mean()), "empty_words": float(words.mean())}
    for width, name in ((8, "empty_sectors"), (32, "empty_warps")):
        if words.shape[1] % width == 0:
            result[name] = float(words.reshape(len(q), -1, width, words.shape[2]).all(axis=2).mean())
    return result
