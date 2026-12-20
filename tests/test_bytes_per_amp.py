import pytest

from qsim_cluster.model import bytes_per_amp


def test_c64_state_vector_takes_eight_bytes_per_amplitude():
    assert bytes_per_amp("c64") == 8


def test_c128_state_vector_takes_sixteen_bytes_per_amplitude():
    assert bytes_per_amp("c128") == 16


def test_an_unknown_precision_is_refused_rather_than_guessed():
    with pytest.raises(ValueError):
        bytes_per_amp("c32")
