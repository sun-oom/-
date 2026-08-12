from cloud_edge_project.model_training.bearing_random_forest.evaluate import (
    LABELS,
    evaluate_predictions,
    select_winner,
)


def test_evaluation_reports_window_class_and_bearing_metrics() -> None:
    y_true = [
        "healthy", "healthy", "outer_ring_damage", "outer_ring_damage",
        "inner_ring_damage", "inner_ring_damage",
    ]
    y_pred = [
        "healthy", "healthy", "outer_ring_damage", "healthy",
        "inner_ring_damage", "inner_ring_damage",
    ]
    bearings = ["K1", "K1", "KA1", "KA1", "KI1", "KI1"]

    report = evaluate_predictions(y_true, y_pred, bearings)

    assert 0.0 < report["window_macro_f1"] < 1.0
    assert report["class_recall"] == {
        "healthy": 1.0,
        "outer_ring_damage": 0.5,
        "inner_ring_damage": 1.0,
    }
    assert report["bearing_majority_accuracy"] == 2 / 3
    assert report["bearing_predictions"] == {
        "K1": {"true": "healthy", "predicted": "healthy", "correct": True},
        "KA1": {"true": "outer_ring_damage", "predicted": "healthy", "correct": False},
        "KI1": {"true": "inner_ring_damage", "predicted": "inner_ring_damage", "correct": True},
    }
    assert len(report["confusion_matrix"]) == len(LABELS)


def test_winner_prefers_macro_f1_then_worst_bearing_then_simplicity() -> None:
    reports = [
        {"experiment": "A1", "window_macro_f1": 0.910, "worst_bearing_accuracy": 0.80, "feature_count": 6, "model_bytes": 100},
        {"experiment": "A2", "window_macro_f1": 0.930, "worst_bearing_accuracy": 0.70, "feature_count": 27, "model_bytes": 200},
    ]
    assert select_winner(reports, macro_f1_tie_tolerance=0.002)["experiment"] == "A2"

    close_reports = [
        {"experiment": "B2", "window_macro_f1": 0.931, "worst_bearing_accuracy": 0.82, "feature_count": 27, "model_bytes": 200},
        {"experiment": "A1", "window_macro_f1": 0.930, "worst_bearing_accuracy": 0.82, "feature_count": 6, "model_bytes": 100},
    ]
    assert select_winner(close_reports, macro_f1_tie_tolerance=0.002)["experiment"] == "A1"
