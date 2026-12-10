"""Tests for ModelAssessment with cross-validation and score histories."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from ThreeWToolkit.assessment import ModelAssessmentConfig
from ThreeWToolkit.core.base_models import BaseModels
from ThreeWToolkit.core.base_trainer import (
    CrossValidationResult,
    PredictionResult,
    TrainingHistory,
    TrainingResult,
)


def _training_result(history: TrainingHistory) -> TrainingResult:
    """Build a TrainingResult with a mocked model."""
    return TrainingResult.model_construct(
        model=MagicMock(spec=BaseModels),
        history=history,
        train_dataset_size=10,
        val_dataset_size=5,
        metadata={},
    )


def _cv_result(
    fold_predictions: list[PredictionResult | None],
    histories: list[TrainingHistory],
) -> CrossValidationResult:
    """Build a CrossValidationResult."""
    return CrossValidationResult.model_construct(
        fold_results=[_training_result(h) for h in histories],
        fold_predictions=fold_predictions,
        metadata={},
    )


def _prediction(y_true: list[int], y_pred: list[int]) -> PredictionResult:
    """Build a PredictionResult."""
    return PredictionResult(y_true=np.array(y_true), y_pred=np.array(y_pred))


@pytest.fixture
def assessment(tmp_path):
    """ModelAssessment writing to a temporary directory."""
    config = ModelAssessmentConfig(
        metrics=["accuracy"], output_dir=tmp_path, export_results=False
    )
    return config.build()


class TestCrossValidationMetrics:
    """Held-out fold metrics."""

    def test_metrics_from_held_out_folds(self, assessment) -> None:
        """Without a test set, metrics are the mean over folds."""
        cv = _cv_result(
            [_prediction([0, 1], [0, 1]), _prediction([0, 1], [0, 0])],
            [TrainingHistory(train_score=[1.0]) for _ in range(2)],
        )

        out = assessment.evaluate(cv, None)

        assert out.fold_metrics == [{"accuracy": 1.0}, {"accuracy": 0.5}]
        assert out.metrics == {"accuracy": pytest.approx(0.75)}
        assert out.training_history is None

    def test_test_predictions_take_precedence(self, assessment) -> None:
        """Explicit test predictions still define `metrics`."""
        cv = _cv_result(
            [_prediction([0, 1], [0, 1])],
            [TrainingHistory(train_score=[1.0])],
        )

        out = assessment.evaluate(cv, _prediction([0, 1], [1, 0]))

        assert out.metrics == {"accuracy": 0.0}
        assert out.fold_metrics == [{"accuracy": 1.0}]

    def test_no_predictions_gives_no_metrics(self, assessment) -> None:
        """Folds without predictions keep metrics as None."""
        cv = _cv_result([None], [TrainingHistory(train_loss=[0.1])])

        out = assessment.evaluate(cv, None)

        assert out.metrics is None
        assert out.fold_metrics is None

    def test_summary_reports_mean_and_std(self, assessment) -> None:
        """The summary includes per-metric mean ± std over folds."""
        cv = _cv_result(
            [_prediction([0, 1], [0, 1]), _prediction([0, 1], [0, 0])],
            [TrainingHistory(train_score=[0.9]) for _ in range(2)],
        )

        assessment.evaluate(cv, None)
        text = assessment.summary()

        assert "Final accuracy: 0.7500" in text
        assert "Final train_score: 0.9000" in text
        assert "train_loss" not in text


class TestScoreHistory:
    """Scikit-learn scores are not labelled as losses."""

    def test_single_run_summary_labels_scores(self, assessment) -> None:
        """Score histories are printed as train_score / val_score."""
        result = _training_result(
            TrainingHistory(train_score=[0.95], val_score=[0.91])
        )

        assessment.evaluate(result, _prediction([0, 1], [0, 1]))
        text = assessment.summary()

        assert "Final train_score: 0.9500" in text
        assert "Final val_score: 0.9100" in text
        assert "loss" not in text

    def test_loss_history_still_labelled_as_loss(self, assessment) -> None:
        """Loss-based histories keep their original labels."""
        result = _training_result(
            TrainingHistory(train_loss=[0.5, 0.2], val_loss=[0.6, 0.3])
        )

        assessment.evaluate(result, _prediction([0, 1], [0, 1]))
        text = assessment.summary()

        assert "Final train_loss: 0.2000" in text
        assert "Final val_loss: 0.3000" in text
