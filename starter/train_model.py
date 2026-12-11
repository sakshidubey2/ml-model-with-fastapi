# Script to train machine learning model.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import CAT_FEATURES, process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    performance_on_categorical_slice,
    save_artifact,
    train_model,
)

# Paths are resolved from the project root so the script works from any
# working directory, locally and on the hosted platform.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "census.csv"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "model.pkl"
ENCODER_PATH = MODEL_DIR / "encoder.pkl"
LB_PATH = MODEL_DIR / "lb.pkl"
SLICE_OUTPUT_PATH = PROJECT_ROOT / "slice_output.txt"
LABEL = "salary"


def main() -> None:
    # Load the cleaned data from the project root.
    data = pd.read_csv(DATA_PATH, skipinitialspace=True)

    # Hold out 20% of the data for evaluation.
    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data[LABEL]
    )

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )

    # Process the test data with the process_data function.
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CAT_FEATURES,
        label=LABEL,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    # Train and save a model.
    model = train_model(X_train, y_train)
    save_artifact(model, MODEL_PATH)
    save_artifact(encoder, ENCODER_PATH)
    save_artifact(lb, LB_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved encoder to {ENCODER_PATH}")
    print(f"Saved label binarizer to {LB_PATH}")

    preds = inference(model, X_test)
    precision, recall, fbeta = compute_model_metrics(y_test, preds)
    print(
        f"Test set: Precision: {precision:.4f} | Recall: {recall:.4f} "
        f"| F1: {fbeta:.4f}"
    )

    # Compute the model performance on every slice of every categorical
    # feature in the test set and write the results to slice_output.txt.
    with open(SLICE_OUTPUT_PATH, "w") as f:
        for col in CAT_FEATURES:
            for slice_value in sorted(test[col].unique()):
                count = int((test[col] == slice_value).sum())
                p, r, fb = performance_on_categorical_slice(
                    test,
                    column_name=col,
                    slice_value=slice_value,
                    categorical_features=CAT_FEATURES,
                    label=LABEL,
                    encoder=encoder,
                    lb=lb,
                    model=model,
                )
                print(f"{col}: {slice_value}, Count: {count:,}", file=f)
                print(
                    f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}",
                    file=f,
                )
    print(f"Saved slice metrics to {SLICE_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
