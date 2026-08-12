import json
import math
from pathlib import Path

import pytest

from cloud_edge_project.edge_service.src.model_input_contract import model_input_probe
from cloud_edge_project.model_training.bearing_random_forest.features import (
    FEATURE_COLUMNS,
    FeatureValueError,
    flatten_perception_features,
)


def test_feature_schema_has_exactly_27_ordered_numeric_inputs() -> None:
    assert FEATURE_COLUMNS == (
        "vibration.rms",
        "vibration.absolute_peak",
        "vibration.kurtosis",
        "vibration.dominant_frequency_hz",
        "vibration.band_power_ratio_500_2000",
        "vibration.spectral_entropy",
        "phase_current_1.rms_a",
        "phase_current_1.absolute_peak_a",
        "phase_current_2.rms_a",
        "phase_current_2.absolute_peak_a",
        "current_relationship.current_imbalance_ratio",
        "operating_context.shaft_speed_rpm.mean",
        "operating_context.shaft_speed_rpm.last",
        "operating_context.shaft_speed_rpm.minimum",
        "operating_context.shaft_speed_rpm.maximum",
        "operating_context.shaft_speed_rpm.standard_deviation",
        "operating_context.load_torque_nm.mean",
        "operating_context.load_torque_nm.last",
        "operating_context.load_torque_nm.minimum",
        "operating_context.load_torque_nm.maximum",
        "operating_context.load_torque_nm.standard_deviation",
        "operating_context.bearing_radial_load_n.mean",
        "operating_context.bearing_radial_load_n.last",
        "operating_context.bearing_radial_load_n.minimum",
        "operating_context.bearing_radial_load_n.maximum",
        "operating_context.bearing_radial_load_n.standard_deviation",
        "operating_context.bearing_module_temperature_c",
    )


def test_flatten_uses_schema_order_and_excludes_identity_and_units() -> None:
    flattened = flatten_perception_features(model_input_probe())

    assert tuple(flattened) == FEATURE_COLUMNS
    assert len(flattened) == 27
    assert all(math.isfinite(value) for value in flattened.values())
    assert not any("device_id" in name or "unit" in name for name in flattened)


def test_committed_schema_and_label_mapping_match_runtime_contract() -> None:
    schema_dir = Path(__file__).parents[1] / "schema"
    schema = json.loads((schema_dir / "feature_schema.json").read_text(encoding="utf-8"))
    labels = json.loads((schema_dir / "label_mapping.json").read_text(encoding="utf-8"))

    assert schema["schema_version"] == "bearing-rf-features/1.0"
    assert tuple(item["name"] for item in schema["features"]) == FEATURE_COLUMNS
    assert labels == {
        "schema_version": "bearing-rf-labels/1.0",
        "labels": {
            "healthy": 0,
            "outer_ring_damage": 1,
            "inner_ring_damage": 2,
        },
    }


@pytest.mark.parametrize("bad_value", [True, float("nan"), float("inf")])
def test_flatten_rejects_non_finite_or_boolean_feature(bad_value: object) -> None:
    payload = model_input_probe()
    payload["features"]["vibration"]["rms"] = bad_value

    with pytest.raises(FeatureValueError, match="vibration.rms"):
        flatten_perception_features(payload)
