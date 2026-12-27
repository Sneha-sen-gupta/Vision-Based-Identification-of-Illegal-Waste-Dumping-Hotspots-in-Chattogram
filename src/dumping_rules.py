"""Project rule for one photo:

- bin detected, no pile outside it          -> legal
- every pile is beside a detected bin       -> partially legal
- pile with no detected bin: ask the user "Is there a bin right beside it?"
      yes -> partially legal     no -> suspected illegal

This is a project assumption, not a legal finding. A person must confirm every result.
Boxes are (x1, y1, x2, y2) in pixels.
"""

# How close counts as "right beside", as a fraction of the bin's width and height.
NEAR_FRACTION = 0.15

LEGAL = "legal"
PARTIAL = "partially legal"
ILLEGAL = "suspected illegal"
ASK = "ask: is there a bin right beside this garbage pile?"
NOTHING = "no garbage pile or bin detected"


def is_beside(pile, bin_box):
    """True if the pile box touches, overlaps or nearly touches the bin box."""
    margin_x = NEAR_FRACTION * (bin_box[2] - bin_box[0])
    margin_y = NEAR_FRACTION * (bin_box[3] - bin_box[1])
    gap_x = max(bin_box[0] - pile[2], pile[0] - bin_box[2], 0)
    gap_y = max(bin_box[1] - pile[3], pile[1] - bin_box[3], 0)
    return gap_x <= margin_x and gap_y <= margin_y


def judge(piles, bins, user_says_bin=None):
    """Return the status of a photo.

    user_says_bin: None (not asked yet), True (yes) or False (no).
    """
    if not piles:
        return LEGAL if bins else NOTHING
    if all(any(is_beside(p, b) for b in bins) for p in piles):
        return PARTIAL
    if user_says_bin is None:
        return ASK
    return PARTIAL if user_says_bin else ILLEGAL


if __name__ == "__main__":
    bin_box, near, far = (40, 160, 110, 247), (112, 186, 175, 231), (372, 156, 458, 170)
    assert judge([], [bin_box]) == LEGAL
    assert judge([near], [bin_box]) == PARTIAL
    assert judge([far], [bin_box]) == ASK
    assert judge([near], []) == ASK
    assert judge([near], [], True) == PARTIAL
    assert judge([near], [], False) == ILLEGAL
    assert judge([], []) == NOTHING
    print("All rule tests passed.")
