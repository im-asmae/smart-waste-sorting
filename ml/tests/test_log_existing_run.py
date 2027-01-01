
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock

import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "ml"
    / "src"
    / "log_existing_run.py"
)


def test_log_existing_model_successfully(monkeypatch, tmp_path):
    # Créer un faux checkpoint
    model_path = tmp_path / "ml" / "models" / "best_mobilenetv3.pth"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"fake model")

    monkeypatch.chdir(tmp_path)

    # Simuler MLflow
    mock_mlflow = MagicMock()
    mock_mlflow.start_run.return_value = nullcontext()

    monkeypatch.setitem(sys.modules, "mlflow", mock_mlflow)

    runpy.run_path(str(SCRIPT_PATH))

    mock_mlflow.set_experiment.assert_called_once_with(
        "smart-waste-classification"
    )

    mock_mlflow.log_params.assert_called_once_with({
        "architecture": "MobileNetV3-Small",
        "dataset": "TrashNet",
        "image_size": 224,
        "num_classes": 6,
        "dataset_images": 2527,
        "training_platform": "Kaggle GPU T4"
    })

    mock_mlflow.log_metrics.assert_called_once_with({
        "validation_accuracy": 0.8575,
        "test_accuracy": 0.8447
    })

    mock_mlflow.set_tag.assert_called_once_with(
        "run_type", "imported_existing_model"
    )

    args, kwargs = mock_mlflow.log_artifact.call_args

    assert Path(args[0]).as_posix() == "ml/models/best_mobilenetv3.pth"
    assert kwargs == {"artifact_path": "model"}
    


def test_missing_model_raises_error(monkeypatch, tmp_path):
    # Répertoire temporaire sans checkpoint
    monkeypatch.chdir(tmp_path)

    mock_mlflow = MagicMock()
    monkeypatch.setitem(sys.modules, "mlflow", mock_mlflow)

    with pytest.raises(
        FileNotFoundError,
        match="Modèle introuvable"
    ):
        runpy.run_path(str(SCRIPT_PATH))

    mock_mlflow.set_experiment.assert_called_once_with(
        "smart-waste-classification"
    )

    mock_mlflow.start_run.assert_not_called()
