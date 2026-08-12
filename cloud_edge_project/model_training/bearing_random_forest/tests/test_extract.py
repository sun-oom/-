from pathlib import Path

import pytest

from cloud_edge_project.edge_service.src.model_input_contract import validate_model_input
from cloud_edge_project.model_training.bearing_random_forest.config import (
    training_perception_config,
)
from cloud_edge_project.model_training.bearing_random_forest.dataset import (
    load_dataset_manifest,
)
from cloud_edge_project.model_training.bearing_random_forest.extract import extract_mat
from cloud_edge_project.model_training.bearing_random_forest.features import FEATURE_COLUMNS
from cloud_edge_project.model_training.bearing_random_forest.packets import (
    build_offline_packet,
    parse_mat_filename,
)
from cloud_edge_project.sender_module.sender.mat_reader import load_mat_record


from .dataset_env import DATASET_ROOT, REQUIRES_DATASET


pytestmark = REQUIRES_DATASET


def _first_development_mat():
    manifest = load_dataset_manifest(DATASET_ROOT)
    bearing = manifest.bearings[0]
    mat_path = sorted(bearing.target_directory.glob("*.mat"))[0]
    return bearing, mat_path


def test_real_mat_yields_80_complete_multirate_windows() -> None:
    _, mat_path = _first_development_mat()
    windows = list(load_mat_record(mat_path).windows(duration_ms=50, count=80))

    assert len(windows) == 80
    for channel in ("vibration", "phase_current_1_A", "phase_current_2_A"):
        assert windows[0].data[channel]["sample_count"] == 3_200
    for channel in ("shaft_speed_rpm", "load_torque_nm", "bearing_radial_load_n"):
        assert windows[0].data[channel]["sample_count"] == 200


def test_offline_packet_has_unique_traceable_identity_and_required_units() -> None:
    bearing, mat_path = _first_development_mat()
    window = next(load_mat_record(mat_path).windows(duration_ms=50, count=80))

    packet = build_offline_packet(window, bearing_ordinal=1, mat_ordinal=1)

    assert packet["bearing_id"] == "bearing_01"
    assert packet["task_id"] == "sd_01_tk_0001"
    assert packet["packet_id"] == "sd_01_tk_0001_bearing_01_pkt_001"
    assert packet["data"]["vibration"]["unit"] == "mm/s"
    assert packet["data"]["phase_current_1_A"]["unit"] == "A"


def test_mat_filename_metadata_is_parsed_without_guessing() -> None:
    metadata = parse_mat_filename(Path("N09_M07_F10_K001_17.mat"), "K001")

    assert metadata.operating_condition == "N09_M07_F10"
    assert metadata.repeat_index == 17


def test_extract_mat_reuses_edge_perception_and_flattens_27_features() -> None:
    bearing, mat_path = _first_development_mat()

    extraction = extract_mat(
        bearing,
        mat_path,
        bearing_ordinal=1,
        mat_ordinal=1,
        perception_config=training_perception_config(),
    )

    assert len(extraction.audit_records) == 80
    assert len(extraction.feature_rows) == 80
    assert extraction.errors == ()
    assert all(tuple(row[name] for name in FEATURE_COLUMNS) for row in extraction.feature_rows)
    assert all(row["source_bearing_code"] == "K001" for row in extraction.feature_rows)
    assert all(row["perception_quality_status"] in {"good", "warning"} for row in extraction.feature_rows)
    for record in extraction.audit_records:
        validate_model_input(record["perception_result"])


def test_short_final_window_is_rejected_by_edge_while_79_valid_windows_are_kept() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    bearing = next(item for item in manifest.bearings if item.bearing_id == "K002")
    mat_path = bearing.target_directory / "N09_M07_F10_K002_6.mat"

    extraction = extract_mat(
        bearing,
        mat_path,
        bearing_ordinal=2,
        mat_ordinal=86,
        perception_config=training_perception_config(),
    )

    assert len(extraction.feature_rows) == 79
    assert len(extraction.audit_records) == 79
    assert len(extraction.errors) == 1
    assert extraction.errors[0]["window_index"] == 80
    assert extraction.errors[0]["error_code"] == "DOWNSAMPLING_FAILED"
    assert extraction.errors[0]["failed_window_count"] == 1


def test_missing_signal_segment_rejects_only_unusable_windows() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    bearing = next(item for item in manifest.bearings if item.bearing_id == "KA05")
    mat_path = bearing.target_directory / "N15_M07_F10_KA05_16.mat"

    extraction = extract_mat(
        bearing,
        mat_path,
        bearing_ordinal=20,
        mat_ordinal=1_600,
        perception_config=training_perception_config(),
    )

    assert len(extraction.feature_rows) == 78
    assert [error["window_index"] for error in extraction.errors] == [79, 80]
    assert sum(error["failed_window_count"] for error in extraction.errors) == 2


def test_unreadable_mat_accounts_for_all_80_rejected_windows() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    bearing = next(item for item in manifest.bearings if item.bearing_id == "KA08")
    mat_path = bearing.target_directory / "N15_M01_F10_KA08_2.mat"

    extraction = extract_mat(
        bearing,
        mat_path,
        bearing_ordinal=21,
        mat_ordinal=1_700,
        perception_config=training_perception_config(),
    )

    assert extraction.feature_rows == ()
    assert extraction.audit_records == ()
    assert len(extraction.errors) == 1
    assert extraction.errors[0]["failed_window_count"] == 80
    assert extraction.errors[0]["stage"] == "load_mat"
