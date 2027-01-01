import mlflow
from pathlib import Path

# Sélectionner l'expérience
mlflow.set_experiment("smart-waste-classification")

model_path = Path("ml/models/best_mobilenetv3.pth")

if not model_path.exists():
    raise FileNotFoundError(f"Modèle introuvable : {model_path}")

with mlflow.start_run(run_name="mobilenetv3_small_kaggle_baseline"):

    # Paramètres du modèle
    mlflow.log_params({
        "architecture": "MobileNetV3-Small",
        "dataset": "TrashNet",
        "image_size": 224,
        "num_classes": 6,
        "dataset_images": 2527,
        "training_platform": "Kaggle GPU T4"
    })

    # Métriques obtenues après entraînement
    mlflow.log_metrics({
        "validation_accuracy": 0.8575,
        "test_accuracy": 0.8447
    })

    # Indiquer qu'il s'agit d'un modèle déjà entraîné
    mlflow.set_tag("run_type", "imported_existing_model")

    # Enregistrer le checkpoint
    mlflow.log_artifact(str(model_path), artifact_path="model")

print("Résultats enregistrés dans MLflow avec succès !")