"""Tests for Bonus S3 strict JSON verifier."""

import pytest

from submission.stretch.json_verifier import verify_json_net_quantity


def test_valid_json_net_quantity():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('{"net_quantity": -12}', "-12") == 1.0
    assert verify_json_net_quantity('{"net_quantity": 0}', "0") == 1.0


def test_rejects_duplicate_keys():
    # Standard json.loads silently keeps the last key (12), which would be an exploit.
    assert verify_json_net_quantity('{"net_quantity": 999, "net_quantity": 12}', "12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0


def test_rejects_bool_values():
    # In Python, True == 1 and False == 0; bool must be explicitly rejected.
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0


@pytest.mark.parametrize(
    "payload,answer",
    [
        ('{"net_quantity": 13}', "12"),            # wrong value
        ('{"net_quantity": 12.0}', "12"),          # float instead of int
        ('{"net_quantity": "12"}', "12"),          # string instead of int
        ('{"net_quantity": 12, "extra": 1}', "12"), # unexpected extra key
        ('{"answer": 12}', "12"),                  # wrong key name
        ('[12]', "12"),                            # not a JSON object
        ('not json', "12"),                        # malformed JSON
    ],
)
def test_rejects_invalid_or_wrong_values(payload, answer):
    assert verify_json_net_quantity(payload, answer) == 0.0
