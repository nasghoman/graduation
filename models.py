import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from preprocessing import SENSOR_COLS, TARGET_COLS


def derive_agronomic_policy(df: pd.DataFrame, quantities: np.ndarray) -> list:
    """
    10-Class Agronomic Policy Engine tailored for Omani agricultural conditions.
    Combines soil sensor readings (pH, S, T, M) with Linear Regression quantities
    to select safe fertilizer alternatives and irrigation strategies.
    """
    decisions = []
    for idx, row in df.iterrows():
        irr_l, n_g, p_g, k_g = quantities[idx]
        ph = row["pH"]
        salinity = row["S"]
        temp = row["T"]
        moisture = row["M"]

        if salinity > 2.4:
            decisions.append("1. Leaching Irrigation First + Low-Salt Humic Foliar (Avoid Granular NPK)")
        elif temp > 37.5 and moisture < 22.0:
            decisions.append("2. Split Night/Dawn Drip Irrigation + Seaweed Anti-Heat Stress")
        elif n_g > 10.0 and k_g > 8.0 and ph >= 7.5:
            decisions.append("3. Dual Acidifying N-K Blend: Ammonium Sulfate + SOP (High pH)")
        elif k_g > 8.0 and ph >= 7.5:
            decisions.append("4. Use Potassium Sulfate (SOP) + Sulfur (Avoid Potassium Nitrate due to High pH)")
        elif n_g > 10.0 and ph >= 7.5:
            decisions.append("5. Use Ammonium Sulfate (Acidifying N) instead of Urea (High pH)")
        elif p_g > 6.0 and ph >= 7.4:
            decisions.append("6. Use MAP + Chelated Fe/Zn (Avoid DAP in Alkaline Soil)")
        elif salinity > 1.85 and (n_g > 9.0 or k_g > 8.0):
            decisions.append("7. Low-EC Liquid Fertigation + 15% Extra Leaching Fraction")
        elif temp < 22.5 and p_g > 6.0:
            decisions.append("8. Dilute Phosphoric Acid Drip for Root Uptake in Cool Soil")
        elif irr_l < 2.2 and (n_g < 6.0 and p_g < 4.5 and k_g < 6.5):
            decisions.append("9. Optimal Soil Balance — Maintenance Drip Only (No Fertilizer)")
        else:
            decisions.append("10. Standard Balanced NPK Fertigation + Regular Drip Schedule")

    return decisions


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list,
    target_cols: list = TARGET_COLS,
):
    X_train = train_df[feature_cols]
    y_train_qty = train_df[target_cols]

    X_test = test_df[feature_cols]
    y_test_qty = test_df[target_cols]

    # Stage 1: Standardized Linear Regression (Quantitative Calculation)
    lr_model = make_pipeline(StandardScaler(), LinearRegression())
    lr_model.fit(X_train, y_train_qty)

    train_lr_preds = np.maximum(0.0, lr_model.predict(X_train))
    test_lr_preds = np.maximum(0.0, lr_model.predict(X_test))

    per_target = {}
    for idx, col in enumerate(target_cols):
        per_target[col] = {
            "R2": round(float(r2_score(y_test_qty.iloc[:, idx], test_lr_preds[:, idx])), 4),
            "MAE": round(float(mean_absolute_error(y_test_qty.iloc[:, idx], test_lr_preds[:, idx])), 4),
            "MSE": round(float(mean_squared_error(y_test_qty.iloc[:, idx], test_lr_preds[:, idx])), 4),
        }

    # Stage 2: Decision Tree Classifier (10 Agronomic Policies, Pruned to Remove Redundant Splits)
    dt_feature_cols = ["pH", "S", "T", "M", "pred_irrigation_L", "pred_N_g", "pred_P_g", "pred_K_g"]

    X_train_dt = train_df[["pH", "S", "T", "M"]].copy()
    X_train_dt[["pred_irrigation_L", "pred_N_g", "pred_P_g", "pred_K_g"]] = train_lr_preds

    X_test_dt = test_df[["pH", "S", "T", "M"]].copy()
    X_test_dt[["pred_irrigation_L", "pred_N_g", "pred_P_g", "pred_K_g"]] = test_lr_preds

    y_train_policy = derive_agronomic_policy(train_df, train_lr_preds)
    y_test_policy = derive_agronomic_policy(test_df, test_lr_preds)

    dt_classifier = DecisionTreeClassifier(
        max_depth=6,
        min_samples_leaf=5,
        ccp_alpha=0.008,
        random_state=42,
    )
    dt_classifier.fit(X_train_dt, y_train_policy)
    dt_policy_preds = dt_classifier.predict(X_test_dt)

    dt_accuracy = round(float(accuracy_score(y_test_policy, dt_policy_preds)), 4)
    dt_precision = round(
        float(precision_score(y_test_policy, dt_policy_preds, average="weighted", zero_division=0)),
        4,
    )
    dt_recall = round(
        float(recall_score(y_test_policy, dt_policy_preds, average="weighted", zero_division=0)),
        4,
    )
    dt_f1 = round(
        float(f1_score(y_test_policy, dt_policy_preds, average="weighted", zero_division=0)),
        4,
    )
    tree_rules = export_text(dt_classifier, feature_names=dt_feature_cols)

    return {
        "lr_model": lr_model,
        "dt_classifier": dt_classifier,
        "dt_feature_cols": dt_feature_cols,
        "lr_metrics": {
            "overall_R2": round(float(r2_score(y_test_qty, test_lr_preds)), 4),
            "overall_MAE": round(float(mean_absolute_error(y_test_qty, test_lr_preds)), 4),
            "per_target": per_target,
        },
        "dt_metrics": {
            "accuracy": dt_accuracy,
            "precision": dt_precision,
            "recall": dt_recall,
            "f1": dt_f1,
            "tree_rules": tree_rules,
        },
    }


def predict_sequential_pipeline(pipeline_artifacts: dict, sensor_readings: dict, feature_cols: list) -> dict:
    lr_model = pipeline_artifacts["lr_model"]
    dt_classifier = pipeline_artifacts["dt_classifier"]
    dt_feature_cols = pipeline_artifacts["dt_feature_cols"]

    row = {}
    for col in SENSOR_COLS:
        ema_key = f"{col}_EMA"
        raw_val = float(sensor_readings[col])
        ema_val = float(sensor_readings.get(ema_key, raw_val))
        row[col] = raw_val
        row[ema_key] = ema_val

    input_lr = pd.DataFrame([row])[feature_cols]
    quantities = np.maximum(0.0, lr_model.predict(input_lr)[0])

    irr_l, n_g, p_g, k_g = [round(float(x), 2) for x in quantities]

    input_dt = pd.DataFrame(
        [
            {
                "pH": float(sensor_readings.get("pH_EMA", sensor_readings["pH"])),
                "S": float(sensor_readings.get("S_EMA", sensor_readings["S"])),
                "T": float(sensor_readings.get("T_EMA", sensor_readings["T"])),
                "M": float(sensor_readings.get("M_EMA", sensor_readings["M"])),
                "pred_irrigation_L": irr_l,
                "pred_N_g": n_g,
                "pred_P_g": p_g,
                "pred_K_g": k_g,
            }
        ]
    )[dt_feature_cols]

    final_action = dt_classifier.predict(input_dt)[0]

    return {
        "irrigation_liters": irr_l,
        "fertilizer_N_g": n_g,
        "fertilizer_P_g": p_g,
        "fertilizer_K_g": k_g,
        "final_recommendation": final_action,
    }
