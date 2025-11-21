import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def main():
    # Command line arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to StudentsPerformance.csv")
    ap.add_argument("--model-out", default="ml/model.joblib", help="Where to save trained model")
    args = ap.parse_args()

    # -------------------------------
    # 1. Load and normalize CSV
    # -------------------------------
    df = pd.read_csv(args.csv)

    # Fix column names automatically: lowercase + replace spaces and slashes
    df.columns = [c.strip().lower().replace(" ", "").replace("/", "") for c in df.columns]

    # -------------------------------
    # 2. Check required columns
    # -------------------------------
    required_columns = [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "reading_score",
        "writing_score",
        "math_score"
    ]

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}. Found: {list(df.columns)}")

    # -------------------------------
    # 3. Prepare features and target
    # -------------------------------
    X = df[
        [
            "gender",
            "race_ethnicity",
            "parental_level_of_education",
            "lunch",
            "test_preparation_course",
            "reading_score",
            "writing_score",
        ]
    ]
    y = df["math_score"]

    # -------------------------------
    # 4. Preprocess columns
    # -------------------------------
    cat_cols = ["gender", "race_ethnicity", "parental_level_of_education", "lunch", "test_preparation_course"]
    num_cols = ["reading_score", "writing_score"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    # -------------------------------
    # 5. Create pipeline and train
    # -------------------------------
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=300, random_state=42)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    # -------------------------------
    # 6. Evaluate model
    # -------------------------------
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    # -------------------------------
    # 7. Save model
    # -------------------------------
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)

    # -------------------------------
    # 8. Print summary
    # -------------------------------
    result = {
        "r2_score": round(r2, 4),
        "mae": round(mae, 2),
        "model_path": args.model_out,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
    }

    print(json.dumps(result, indent=2))


if __name__== "__main__":
    main()