from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATASET_PATH = "bank-full.csv"
TARGET_COLUMN = "y"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    # El archivo usa ";" como separador y comillas en texto.
    data = pd.read_csv(DATASET_PATH, sep=";")

    # Para un escenario predictivo realista, no usamos "duration"
    # porque se conoce despues de la llamada (fuga de informacion).
    if "duration" in data.columns:
        data = data.drop(columns=["duration"])

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_columns = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("numeric", "passthrough", numeric_columns),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
        n_jobs=-1,
    )
    cv_summary = {
        "accuracy_mean": float(cv_scores["test_accuracy"].mean()),
        "precision_weighted_mean": float(cv_scores["test_precision_weighted"].mean()),
        "recall_weighted_mean": float(cv_scores["test_recall_weighted"].mean()),
        "f1_weighted_mean": float(cv_scores["test_f1_weighted"].mean()),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, preds)
    print(f"Accuracy: {accuracy:.4f}\n")
    print("Classification report:")
    print(classification_report(y_test, preds))
    print("Cross-validation (5 folds):")
    print(cv_summary)

    cm = confusion_matrix(y_test, preds, labels=["no", "yes"])
    cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["no", "yes"])
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    cm_display.plot(ax=ax_cm, cmap="Blues", colorbar=False)
    ax_cm.set_title("Confusion Matrix - Bank Marketing")
    fig_cm.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig_cm.savefig(cm_path, dpi=150)
    plt.close(fig_cm)

    # Top variables por importancia del Random Forest.
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .head(20)
    )

    fig_imp, ax_imp = plt.subplots(figsize=(10, 8))
    ax_imp.barh(importance_df["feature"][::-1], importance_df["importance"][::-1], color="#2E86AB")
    ax_imp.set_title("Top 20 Feature Importances")
    ax_imp.set_xlabel("Importance")
    fig_imp.tight_layout()
    importance_plot_path = output_dir / "feature_importance_top20.png"
    fig_imp.savefig(importance_plot_path, dpi=150)
    plt.close(fig_imp)

    importance_csv_path = output_dir / "feature_importance_top20.csv"
    importance_df.to_csv(importance_csv_path, index=False)

    model_path = output_dir / "bank_random_forest_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    report_dict = classification_report(y_test, preds, output_dict=True)
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "test_accuracy": accuracy,
                "cross_validation": cv_summary,
                "classification_report": report_dict,
                "confusion_matrix": cm.tolist(),
            },
            f,
            indent=2,
        )

    print(f"Confusion matrix guardada en: {cm_path}")
    print(f"Grafica de importancias guardada en: {importance_plot_path}")
    print(f"Importancias top 20 en CSV: {importance_csv_path}")
    print(f"Modelo serializado en: {model_path}")
    print(f"Metricas guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()
