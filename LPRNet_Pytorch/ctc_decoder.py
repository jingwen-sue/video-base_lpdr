"""CTC Prefix Beam Search with Chinese license-plate format constraints."""

from __future__ import annotations

import math

import numpy as np


NEG_INF = float("-inf")


def _log_add(left: float, right: float) -> float:
    """Numerically stable log(exp(left) + exp(right))."""
    if left == NEG_INF:
        return right
    if right == NEG_INF:
        return left
    maximum = max(left, right)
    return maximum + math.log1p(math.exp(-abs(left - right)))


def _allowed_indices(position: int, chars: list[str]) -> set[int]:
    """Return valid character indices for a seven/eight-character plate."""
    if position == 0:
        # CHARS的前31位为省份简称。
        return set(range(31))

    if position == 1:
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        return {chars.index(char) for char in alphabet}

    tail = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZO"
    return {chars.index(char) for char in tail}


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    chars: list[str],
    beam_width: int = 10,
    char_topk: int = 12,
    valid_lengths: tuple[int, ...] = (7,),
) -> list[int]:
    """
    Decode one CTC output with prefix beam search and plate constraints.

    Args:
        log_probs: shape=(class_count, time_steps), already log-softmaxed.
        chars: complete character table; the final item is the CTC blank.
        beam_width: number of prefixes retained at every time step.
        char_topk: number of highest-probability classes considered per step.
        valid_lengths: accepted final plate lengths.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)

    if log_probs.ndim != 2:
        raise ValueError(
            f"log_probs must have shape (classes, time), got {log_probs.shape}"
        )

    class_count, time_steps = log_probs.shape
    if class_count != len(chars):
        raise ValueError(
            f"class count {class_count} does not match CHARS {len(chars)}"
        )
    if beam_width < 1 or char_topk < 1:
        raise ValueError("beam_width and char_topk must be positive")
    if not valid_lengths or min(valid_lengths) < 1:
        raise ValueError("valid_lengths must contain positive lengths")

    blank = len(chars) - 1
    minimum_length = min(valid_lengths)
    maximum_length = max(valid_lengths)
    allowed_by_position = [
        _allowed_indices(position, chars)
        for position in range(maximum_length)
    ]

    # prefix -> (probability ending in blank, probability ending non-blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {
        (): (0.0, NEG_INF)
    }

    for time_index in range(time_steps):
        frame = log_probs[:, time_index]
        candidates_by_position = []
        for allowed_indices in allowed_by_position:
            allowed_list = np.fromiter(allowed_indices, dtype=np.int64)
            allowed_scores = frame[allowed_list]
            topk = min(char_topk, len(allowed_list))
            local_topk = np.argpartition(allowed_scores, -topk)[-topk:]
            position_candidates = allowed_list[local_topk].tolist()
            position_candidates.sort(
                key=lambda index: frame[index],
                reverse=True,
            )
            candidates_by_position.append(position_candidates)

        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        def update(
            prefix: tuple[int, ...],
            blank_score: float = NEG_INF,
            non_blank_score: float = NEG_INF,
        ) -> None:
            old_blank, old_non_blank = next_beams.get(
                prefix,
                (NEG_INF, NEG_INF),
            )
            next_beams[prefix] = (
                _log_add(old_blank, blank_score),
                _log_add(old_non_blank, non_blank_score),
            )

        for prefix, (prob_blank, prob_non_blank) in beams.items():
            total_probability = _log_add(prob_blank, prob_non_blank)

            # CTC blank keeps the current prefix.
            update(
                prefix,
                blank_score=total_probability + frame[blank],
            )

            if len(prefix) < maximum_length:
                candidate_indices = candidates_by_position[len(prefix)].copy()
            else:
                candidate_indices = []

            # 即使末尾字符不在Top-K中，也必须保留CTC重复路径。
            if prefix and prefix[-1] not in candidate_indices:
                candidate_indices.append(prefix[-1])

            for character_index in candidate_indices:

                character_probability = frame[character_index]

                # A repeated character without a blank keeps the same CTC prefix.
                if prefix and character_index == prefix[-1]:
                    update(
                        prefix,
                        non_blank_score=prob_non_blank + character_probability,
                    )

                    # A repeated character following a blank creates a new symbol.
                    if (
                        len(prefix) < maximum_length
                        and character_index in allowed_by_position[len(prefix)]
                    ):
                        update(
                            prefix + (character_index,),
                            non_blank_score=prob_blank + character_probability,
                        )
                    continue

                if len(prefix) >= maximum_length:
                    continue
                if character_index not in allowed_by_position[len(prefix)]:
                    continue

                update(
                    prefix + (character_index,),
                    non_blank_score=total_probability + character_probability,
                )

        remaining_steps = time_steps - time_index - 1
        feasible = [
            (prefix, probabilities)
            for prefix, probabilities in next_beams.items()
            if len(prefix) <= maximum_length
            and len(prefix) + remaining_steps >= minimum_length
        ]
        if not feasible:
            feasible = list(next_beams.items())

        feasible.sort(
            key=lambda item: _log_add(item[1][0], item[1][1]),
            reverse=True,
        )
        beams = dict(feasible[:beam_width])

    valid_beams = [
        (prefix, probabilities)
        for prefix, probabilities in beams.items()
        if len(prefix) in valid_lengths
    ]
    candidates = valid_beams or list(beams.items())
    best_prefix, _ = max(
        candidates,
        key=lambda item: _log_add(item[1][0], item[1][1]),
    )
    return list(best_prefix)


def ctc_beam_decode_batch(
    log_probs: np.ndarray,
    chars: list[str],
    beam_width: int = 10,
    char_topk: int = 12,
    valid_lengths: tuple[int, ...] = (7,),
) -> list[list[int]]:
    """Decode a batch with shape=(batch, classes, time)."""
    log_probs = np.asarray(log_probs)
    if log_probs.ndim != 3:
        raise ValueError(
            f"batch log_probs must have shape (batch, classes, time), "
            f"got {log_probs.shape}"
        )

    return [
        ctc_prefix_beam_search(
            sample,
            chars,
            beam_width=beam_width,
            char_topk=char_topk,
            valid_lengths=valid_lengths,
        )
        for sample in log_probs
    ]
