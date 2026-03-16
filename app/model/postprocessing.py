import numpy as np


def disambiguate_water_drink(recent_landmarks: list[np.ndarray]) -> str | None:
    """Check if dominant hand has W-handshape (3 fingers extended = water).

    Only call this when the model's top prediction is "drink".
    Returns "water" if W-hand detected, None otherwise.
    """
    if len(recent_landmarks) < 5:
        return None

    w_count = 0
    total = 0
    for lm in recent_landmarks[-8:]:
        for offset in [40, 61]:
            hand = lm[offset:offset + 21]
            if np.all(hand == 0):
                continue
            total += 1
            idx_ext = hand[8][1] < hand[6][1]
            mid_ext = hand[12][1] < hand[10][1]
            ring_ext = hand[16][1] < hand[14][1]
            pinky_ext = hand[20][1] < hand[18][1]

            extended = sum([idx_ext, mid_ext, ring_ext])
            if extended >= 2 and not pinky_ext:
                w_count += 1

    if total == 0:
        return None
    if w_count > total * 0.4:
        return "water"
    return None
