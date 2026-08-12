import json
import shutil
from dataclasses import replace
from pathlib import Path

import pandas as pd

from cloud_edge_project.model_training.bearing_random_forest.audit import audit_run
from cloud_edge_project.model_training.bearing_random_forest.dataset import (
    DatasetManifest,
    load_dataset_manifest,
)
from cloud_edge_project.model_training.bearing_random_forest.extract import (
    extract_dataset,
)
from cloud_edge_project.model_training.bearing_random_forest.features import FEATURE_COLUMNS


from .dataset_env import DATASET_ROOT, REQUIRES_DATASET


pytestmark = REQUIRES_DATASET


def test_one_mat_smoke_writes_auditable_jsonl_parquet_and_manifest(tmp_path: Path) -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)

    summary = extract_dataset(
        manifest,
        tmp_path,
        bearing_ids={"K001"},
        mat_limit_per_bearing=2,
        workers=1,
    )

    assert summary.complete is True
    assert summary.mat_count == 2
    assert summary.window_count == 160
    assert (tmp_path / "perception_records.jsonl").is_file()
    assert (tmp_path / "features.parquet").is_file()
    assert (tmp_path / "extraction_errors.csv").is_file()
    extraction_manifest = json.loads(
        (tmp_path / "extraction_manifest.json").read_text(encoding="utf-8")
    )
    assert extraction_manifest["feature_extractor_version"] == "edge-perception-rf-training-v1"
    assert extraction_manifest["counts"]["windows"] == 160

    features = pd.read_parquet(tmp_path / "features.parquet")
    assert len(features) == 160
    assert all(column in features.columns for column in FEATURE_COLUMNS)
    assert set(features["source_bearing_code"]) == {"K001"}
    records = [
        json.loads(line)
        for line in (tmp_path / "perception_records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    packet_ids = [item["perception_result"]["packet_id"] for item in records]
    assert len(packet_ids) == 160
    assert len(set(packet_ids)) == 160

    audit = audit_run(
        tmp_path,
        expected_bearings=1,
        expected_mats=2,
        expected_windows=160,
    )
    assert audit.passed is True
    assert audit.errors == ()


def test_partial_mat_run_passes_when_every_rejected_window_is_accounted(tmp_path: Path) -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    bearing = next(item for item in manifest.bearings if item.bearing_id == "K002")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    source = bearing.target_directory / "N09_M07_F10_K002_6.mat"
    shutil.copy2(source, input_dir / source.name)
    mini_manifest = DatasetManifest(
        manifest.root,
        (replace(bearing, target_directory=input_dir, mat_count=1),),
    )
    output_dir = tmp_path / "run"

    summary = extract_dataset(mini_manifest, output_dir, workers=1)
    audit = audit_run(
        output_dir,
        expected_bearings=1,
        expected_mats=1,
        expected_windows=80,
    )

    assert summary.complete is True
    assert summary.window_count == 79
    assert summary.rejected_window_count == 1
    assert summary.window_count + summary.rejected_window_count == 80
    assert audit.passed is True
    assert audit.rejected_window_count == 1

    resumed = extract_dataset(mini_manifest, output_dir, workers=1)
    assert resumed.complete is True
    assert resumed.window_count == 79
    assert resumed.rejected_window_count == 1


def test_parquet_shards_merge_nullable_fold_and_empty_quality_flags(tmp_path: Path) -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)

    summary = extract_dataset(
        manifest,
        tmp_path,
        bearing_ids={"K001", "KA01"},
        mat_limit_per_bearing=1,
        workers=1,
    )

    features = pd.read_parquet(tmp_path / "features.parquet")
    assert summary.complete is True
    assert len(features) == 160
    assert str(features["validation_fold"].dtype) == "Int64"
    assert set(features["perception_quality_flags"]) == {"[]"}
