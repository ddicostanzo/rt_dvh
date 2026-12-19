"""The three contour-overlap warning codes and their fixed ``DVHWarning`` messages (#44).

Only the enum members and the message text are covered here; ``compute_dvh`` wiring is tested with the wiring.
"""

from __future__ import annotations

import pytest

from rt_dvh import DVHWarning, WarningCode

NEW_CODES = [
    (
        "NEAR_DUPLICATE_CONTOURS",
        "near_duplicate_contours",
        "{n:d} near-duplicate contour(s) on the same plane; "
        "contours that nearly coincide can cancel in the even-odd fill",
    ),
    (
        "SELF_INTERSECTING_CONTOURS",
        "self_intersecting_contours",
        "{n:d} contour(s) cross or retrace themselves; areas enclosed twice can drop out in the even-odd fill",
    ),
    (
        "OVERLAPPING_CONTOURS",
        "overlapping_contours",
        "{n:d} pair(s) of contours on the same plane overlap without nesting; "
        "their overlap can drop out in the even-odd fill",
    ),
]
IDS = [name for name, _, _ in NEW_CODES]


def test_the_new_codes_follow_duplicate_contours_in_declaration_order():
    names = [c.name for c in WarningCode]
    assert names[names.index("DUPLICATE_CONTOURS"):] == [
        "DUPLICATE_CONTOURS", "NEAR_DUPLICATE_CONTOURS", "SELF_INTERSECTING_CONTOURS", "OVERLAPPING_CONTOURS",
    ]


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_code_value(name, value, text):
    code = WarningCode[name]
    assert code == value and code.value == value
    assert isinstance(code, str)


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
@pytest.mark.parametrize("n", [0, 1, 2, 17, 12345])
def test_message_is_the_fixed_text(name, value, text, n):
    assert DVHWarning(WarningCode[name], count=n).message == text.format(n=n)


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_message_holds_only_the_count_and_fixed_words(name, value, text):
    msg = DVHWarning(WarningCode[name], count=3).message
    assert msg.startswith("3 ")
    assert msg == text.format(n=3)
    assert "SYNTHETIC" not in msg and "ROI" not in msg
    # the count is the only digit: no name, UID or DICOM value can have been formatted in
    assert [ch for ch in msg if ch.isdigit()] == ["3"]


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
@pytest.mark.parametrize("kw", [
    {},
    {"fraction": 0.5},
    {"count": 1, "fraction": 0.5},
    {"count": -1},
])
def test_count_is_required_and_a_fraction_or_negative_count_is_refused(name, value, text, kw):
    with pytest.raises(ValueError):
        DVHWarning(WarningCode[name], **kw)


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_a_fractional_count_is_refused(name, value, text):
    # the count is formatted with :d, so a float count is an error whichever way it is caught
    with pytest.raises((ValueError, TypeError)):
        _ = DVHWarning(WarningCode[name], count=1.5).message


@pytest.mark.parametrize(("name", "value", "text"), NEW_CODES, ids=IDS)
def test_zero_count_is_valid(name, value, text):
    assert DVHWarning(WarningCode[name], count=0).message == text.format(n=0)


def test_the_three_messages_differ():
    msgs = {DVHWarning(WarningCode[name], count=1).message for name, _, _ in NEW_CODES}
    assert len(msgs) == 3
