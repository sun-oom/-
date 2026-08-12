import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from cloud_edge_project.model_training.bearing_random_forest.dataset import (
    CHALLENGE_SPLIT,
    DEVELOPMENT_SPLIT,
    LOCKED_TEST_SPLIT,
    load_dataset_manifest,
)
from cloud_edge_project.model_training.bearing_random_forest.features import FEATURE_COLUMNS
from cloud_edge_project.model_training.bearing_random_forest.train import (
    LockedTestAlreadyConsumed,
    build_parser,
    finalize_to_disk,
    fit_final_model,
    predict_frame,
    read_feature_splits,
    run_challenge_test,
    run_cv_to_disk,
    run_locked_test,
    run_cross_validation,
)


from .dataset_env import DATASET_ROOT, REQUIRES_DATASET


pytestmark = [REQUIRES_DATASET, pytest.mark.filterwarnings("error")]


def _synthetic_features() -> pd.DataFrame:
    manifest = load_dataset_manifest(DATASET_ROOT)
    label_value = {"healthy": 0.0, "outer_ring_damage": 10.0, "inner_ring_damage": 20.0}
    rows = []
    for bearing in manifest.bearings:
        for window in range(12):
            row = {
                "source_bearing_code": bearing.bearing_id,
                "source_mat_file": f"synthetic_{bearing.bearing_id}.mat",
                "window_index": window + 1,
                "label": bearing.label,
                "damage_source": bearing.damage_source,
                "split": bearing.split,
                "validation_fold": bearing.validation_fold,
                "perception_quality_status": "good",
            }
            for index, feature in enumerate(FEATURE_COLUMNS):
                row[feature] = label_value[bearing.label] + index * 0.001 + window * 0.00001
            rows.append(row)
    return pd.DataFrame(rows)


def _fast_config() -> dict:
    path = Path(__file__).parents[1] / "experiments.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["random_forest"]["n_estimators"] = 10
    config["random_forest"]["n_jobs"] = 1
    return config


def test_cross_validation_runs_16_real_bearing_validations_without_leakage() -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    frame = _synthetic_features()

    report = run_cross_validation(frame, manifest, _fast_config())

    assert len(report["experiments"]) == 4
    assert sum(len(item["folds"]) for item in report["experiments"]) == 16
    forbidden = {
        item.bearing_id
        for item in manifest.bearings
        if item.split in {LOCKED_TEST_SPLIT, CHALLENGE_SPLIT}
    }
    for experiment in report["experiments"]:
        assert experiment["window_macro_f1"] == 1.0
        for fold in experiment["folds"]:
            assert set(fold["train_bearing_ids"]).isdisjoint(fold["validation_bearing_ids"])
            assert forbidden.isdisjoint(fold["train_bearing_ids"])
            assert forbidden.isdisjoint(fold["validation_bearing_ids"])
    assert report["winner"]["experiment"] == "A1"
    assert report["cv_gate_passed"] is True


def test_final_model_round_trip_keeps_locked_predictions_identical(tmp_path: Path) -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    frame = _synthetic_features()
    config = _fast_config()
    cv_report = run_cross_validation(frame, manifest, config)

    artifact = fit_final_model(frame, manifest, cv_report["winner"], config)
    locked = frame[frame["split"] == LOCKED_TEST_SPLIT]
    before = predict_frame(artifact, locked)
    model_path = tmp_path / "random_forest.joblib"
    joblib.dump(artifact, model_path)
    loaded = joblib.load(model_path)
    after = predict_frame(loaded, locked)

    assert before.tolist() == locked["label"].tolist()
    assert after.tolist() == before.tolist()
    assert set(artifact["training_bearing_ids"]).isdisjoint(
        set(locked["source_bearing_code"])
    )


def test_locked_test_is_consumed_once_and_requires_exact_three_bearings(tmp_path: Path) -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    frame = _synthetic_features()
    config = _fast_config()
    cv_report = run_cross_validation(frame, manifest, config)
    artifact = fit_final_model(frame, manifest, cv_report["winner"], config)
    locked = frame[frame["split"] == LOCKED_TEST_SPLIT]

    report = run_locked_test(artifact, locked, tmp_path)

    assert report["bearing_majority_accuracy"] == 1.0
    assert report["window_macro_f1"] == 1.0
    assert report["locked_test_gate_passed"] is True
    assert set(report["bearing_predictions"]) == {"K006", "KA30", "KI17"}
    assert (tmp_path / "plots" / "final_test_confusion_matrix.png").is_file()
    with pytest.raises(LockedTestAlreadyConsumed):
        run_locked_test(artifact, locked, tmp_path)


def test_parquet_reader_physically_selects_only_requested_splits(tmp_path: Path) -> None:
    frame = _synthetic_features()
    path = tmp_path / "features.parquet"
    frame.to_parquet(path, index=False)

    development = read_feature_splits(path, {DEVELOPMENT_SPLIT})

    assert set(development["split"]) == {DEVELOPMENT_SPLIT}
    assert not set(development["source_bearing_code"]) & {"K006", "KA30", "KI17"}


def test_challenge_report_stays_separate_and_names_mixed_damage_bearings(tmp_path: Path) -> None:
    manifest = load_dataset_manifest(DATASET_ROOT)
    frame = _synthetic_features()
    config = _fast_config()
    cv_report = run_cross_validation(frame, manifest, config)
    artifact = fit_final_model(frame, manifest, cv_report["winner"], config)

    report = run_challenge_test(
        artifact,
        frame[frame["split"] == CHALLENGE_SPLIT],
        tmp_path,
    )

    assert set(report["bearing_predictions"]) == {"KB23", "KB24", "KB27"}
    assert report["mixed_damage_challenge"] is True
    assert (tmp_path / "challenge_report.json").is_file()
    assert (tmp_path / "plots" / "challenge_confusion_matrix.png").is_file()


def test_cv_and_finalize_commands_write_frozen_model_artifacts(tmp_path: Path) -> None:
    features_path = tmp_path / "features.parquet"
    config_path = tmp_path / "experiments.json"
    model_dir = tmp_path / "model"
    _synthetic_features().to_parquet(features_path, index=False)
    config_path.write_text(json.dumps(_fast_config()), encoding="utf-8")

    cv_report = run_cv_to_disk(features_path, DATASET_ROOT, model_dir, config_path)
    artifact = finalize_to_disk(features_path, DATASET_ROOT, model_dir, config_path)

    assert cv_report["cv_gate_passed"] is True
    assert (model_dir / "cross_validation_report.json").is_file()
    assert (model_dir / "frozen_selection.json").is_file()
    assert (model_dir / "random_forest.joblib").is_file()
    assert (model_dir / "model_manifest.json").is_file()
    assert (model_dir / "feature_schema.json").is_file()
    assert (model_dir / "label_mapping.json").is_file()
    assert (model_dir / "plots" / "cv_winner_confusion_matrix.png").is_file()
    assert (model_dir / "plots" / "feature_importance.png").is_file()
    assert artifact["experiment"] == cv_report["winner"]["experiment"]


@pytest.mark.parametrize("command", ["cv", "finalize", "locked-test", "challenge"])
def test_cli_exposes_four_explicit_stages(command: str) -> None:
    parser = build_parser()
    common = [
        command,
        "--features",
        "features.parquet",
        "--model-dir",
        "model",
    ]
    if command in {"cv", "finalize"}:
        common.extend(["--dataset-root", "dataset", "--experiments", "experiments.json"])

    args = parser.parse_args(common)

    assert args.command == command
