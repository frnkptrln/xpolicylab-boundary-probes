from itertools import combinations

import pytest

from boundary_probes import contract
from boundary_probes.contract import SharedObservationCanaryModel, run_contract_probe
from boundary_probes.identity import IdentityProbeModel
from boundary_probes.reset_leakage import (
    StatefulCanaryModel,
    probe_factory,
    run_reset_probe,
)


def test_contract_probe_passes():
    result = run_contract_probe()
    assert result["status"] == "pass"
    assert result["checks"]["single_batch_parity"]["status"] == "pass"
    assert result["checks"]["batch_ordering"]["status"] == "pass"
    assert result["checks"]["nontrivial_identity"]["distinct_signatures"] == 10


def test_contract_probe_rejects_a_shared_observation(monkeypatch):
    monkeypatch.setattr(contract, "IdentityProbeModel", SharedObservationCanaryModel)
    result = run_contract_probe()
    assert result["status"] == "fail"
    assert result["checks"]["single_batch_parity"]["status"] == "fail"
    assert result["checks"]["batch_ordering"]["status"] == "fail"


@pytest.mark.parametrize("pair", list(combinations(range(10), 2)))
def test_contract_probe_rejects_any_two_swapped_observations(monkeypatch, pair):
    first, second = pair

    class SwappedObservationModel(IdentityProbeModel):
        def update_obs_batch(self, obs_list):
            swapped = list(obs_list)
            swapped[first] = {**obs_list[second], "env_idx": first}
            swapped[second] = {**obs_list[first], "env_idx": second}
            super().update_obs_batch(swapped)

    monkeypatch.setattr(contract, "IdentityProbeModel", SwappedObservationModel)
    result = run_contract_probe()
    assert result["checks"]["single_batch_parity"]["status"] == "fail"


def test_reset_probe_passes_only_when_known_bad_canary_is_detected():
    result = run_reset_probe()
    assert result["status"] == "pass"
    assert result["checks"]["identity_probe"]["status"] == "pass"
    assert result["checks"]["correct_reset"]["status"] == "pass"
    assert result["checks"]["known_bad_reset"]["status"] == "pass"
    assert result["checks"]["known_bad_reset"]["detector_observed"] == "fail"


def test_reset_protocol_flags_leaky_policy():
    result = probe_factory(lambda: StatefulCanaryModel(clear_on_reset=False))
    assert result["status"] == "fail"
    assert result["max_abs"] > 0
