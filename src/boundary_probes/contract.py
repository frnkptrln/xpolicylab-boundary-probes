"""Stage 00: deterministic lifecycle, parity, and alignment controls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .compare import action_delta, within
from .fixtures import observation_batch
from .identity import IdentityProbeModel, observation_scalar

class SharedObservationCanaryModel(IdentityProbeModel):
    """Known-bad control: every environment is served the first observation."""

    def update_obs_batch(self, obs_list: Sequence[Mapping[str, Any]]) -> None:
        super().update_obs_batch(
            [{**obs_list[0], "env_idx": obs["env_idx"]} for obs in obs_list]
        )


DEFAULT_CONFIG = {"env_cfg_type": "arx_x5", "action_type": "joint", "chunk_size": 2}


def _largest_delta(deltas: list[dict[str, Any]]) -> float | None:
    """Largest numeric delta, or None if any pair could not be compared."""

    values = [delta["max_abs"] for delta in deltas]
    return None if None in values else max(values)


def run_contract_probe(batch_size: int = 10, atol: float = 1e-7) -> dict[str, Any]:
    observations = observation_batch(batch_size)

    singles = []
    for obs in observations:
        model = IdentityProbeModel(DEFAULT_CONFIG)
        model.reset()
        model.update_obs(obs)
        singles.append(model.get_action())

    batch_model = IdentityProbeModel(DEFAULT_CONFIG)
    batch_model.reset()
    batch_model.update_obs_batch(observations)
    indices = [int(obs["env_idx"]) for obs in observations]
    batched = batch_model.get_action_batch(indices)
    parity_deltas = [
        action_delta(single, batch)
        for single, batch in zip(singles, batched, strict=True)
    ]

    reversed_indices = list(reversed(indices))
    reordered = batch_model.get_action_batch(reversed_indices)
    expected = {env_idx: singles[position] for position, env_idx in enumerate(indices)}
    ordering_deltas = [
        action_delta(expected[env_idx], action)
        for env_idx, action in zip(reversed_indices, reordered, strict=True)
    ]

    canary_model = SharedObservationCanaryModel(DEFAULT_CONFIG)
    canary_model.reset()
    canary_model.update_obs_batch(observations)
    canary_deltas = [
        action_delta(single, action)
        for single, action in zip(
            singles, canary_model.get_action_batch(indices), strict=True
        )
    ]
    misrouted = [
        env_idx
        for env_idx, delta in zip(indices, canary_deltas, strict=True)
        if delta["max_abs"] is not None and not within(delta, atol)
    ]

    first_joint_values = [float(observation_scalar(obs)) for obs in observations]
    distinct = len(set(first_joint_values)) == len(first_joint_values)
    parity_pass = all(within(delta, atol) for delta in parity_deltas)
    ordering_pass = all(within(delta, atol) for delta in ordering_deltas)

    checks = {
        "single_batch_parity": {
            "status": "pass" if parity_pass else "fail",
            "max_abs": _largest_delta(parity_deltas),
        },
        "batch_ordering": {
            "status": "pass" if ordering_pass else "fail",
            "requested_env_idx": reversed_indices,
            "max_abs": _largest_delta(ordering_deltas),
        },
        "nontrivial_identity": {
            "status": "pass" if distinct else "fail",
            "distinct_signatures": len(set(first_joint_values)),
            "signature_range": [min(first_joint_values), max(first_joint_values)],
        },
        "known_bad_observation_routing": {
            "status": "pass" if misrouted == indices[1:] else "fail",
            "expected_env_idx": indices[1:],
            "detected_env_idx": misrouted,
            "criterion": "parity rejects every environment served another's observation",
        },
    }
    passed = all(check["status"] == "pass" for check in checks.values())
    return {
        "probe": "00_contract",
        "status": "pass" if passed else "fail",
        "atol": atol,
        "batch_size": batch_size,
        "checks": checks,
        "claim_boundary": "contract-level parity and env_idx alignment for deterministic fixtures only",
    }
