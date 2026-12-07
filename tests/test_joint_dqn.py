import pytest

from experiments.adaptive_comms.common import REQUEST_NAMES
from experiments.adaptive_comms.joint_dqn import (
    NUM_COMMUNICATION_CHOICES,
    NUM_DRIVING_ACTIONS,
    NUM_JOINT_ACTIONS,
    decode_joint_action,
    encode_joint_action,
)


def test_joint_action_codec_round_trips_every_action():
    assert NUM_COMMUNICATION_CHOICES == len(REQUEST_NAMES) == 9
    assert NUM_JOINT_ACTIONS == NUM_DRIVING_ACTIONS * NUM_COMMUNICATION_CHOICES == 27
    for action in range(NUM_DRIVING_ACTIONS):
        for request in range(NUM_COMMUNICATION_CHOICES):
            joint = encode_joint_action(action, request)
            assert decode_joint_action(joint) == (action, request)


@pytest.mark.parametrize(
    ("action", "request_choice"),
    [(-1, 0), (3, 0), (0, -1), (0, NUM_COMMUNICATION_CHOICES)],
)
def test_joint_action_codec_rejects_out_of_range_inputs(action, request_choice):
    with pytest.raises(ValueError):
        encode_joint_action(action, request_choice)


@pytest.mark.parametrize("joint_action", [-1, NUM_JOINT_ACTIONS])
def test_joint_action_decoder_rejects_out_of_range_inputs(joint_action):
    with pytest.raises(ValueError):
        decode_joint_action(joint_action)
