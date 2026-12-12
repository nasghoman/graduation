import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from preprocessing import SENSOR_COLS, TARGET_COLS, prepare_datasets


def train_and_evaluate(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list, target_cols: list = TARGET_COLS):
    """
    تدريب نموذجي Linear Regression و Decision Tree على بيانات التدريب النظيفة،
    وتقييم أدائهما على بيانات الاختبار المستقلة (test_data.csv).
    """
    X_train = train_df[feature_cols]
    y_train = train_df[target_cols]

    X_test = test_df[feature_cols]
    y_test = test_df[target_cols]

    # 1. نموذج الانحدار الخطي (Linear Regression)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)

    # 2. نموذج شجرة القرار (Decision Tree)
    dt_model = DecisionTreeRegressor(max_depth=8, min_samples_leaf=3, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_preds = dt_model.predict(X_test)

    # حساب المقاييس التفصيلية لكل هدف على حدة
    def evaluate_predictions(y_true, y_pred):
        per_target = {}
        for idx, col in enumerate(target_cols):
            per_target[col] = {
                'R2': round(float(r2_score(y_true.iloc[:, idx], y_pred[:, idx])), 4),
                'MAE': round(float(mean_absolute_error(y_true.iloc[:, idx], y_pred[:, idx])), 4),
                'MSE': round(float(mean_squared_error(y_true.iloc[:, idx], y_pred[:, idx])), 4),
            }
        return {
            'overall_R2': round(float(r2_score(y_true, y_pred)), 4),
            'overall_MAE': round(float(mean_absolute_error(y_true, y_pred)), 4),
            'overall_MSE': round(float(mean_squared_error(y_true, y_pred)), 4),
            'per_target': per_target,
            'predictions': y_pred
        }

    results = {
        'Linear Regression': {
            'model': lr_model,
            **evaluate_predictions(y_test, lr_preds)
        },
        'Decision Tree': {
            'model': dt_model,
            **evaluate_predictions(y_test, dt_preds)
        }
    }

    return results


def predict_recommendation(model, sensor_readings: dict, feature_cols: list, target_cols: list = TARGET_COLS) -> dict:
    """
    التنبؤ بكميات الري والتسميد لقراءة مستشعر واحدة جديدة (من الواجهة أو ESP32).
    """
    row = {}
    for col in SENSOR_COLS:
        val = float(sensor_readings[col])
        row[col] = val
        # إذا لم تتوفر سلسلة زمنية سابقة لقراءة مفردة، نستخدم القراءة الحالية كقيمة أولية لـ EMA
        row[f'{col}_EMA'] = float(sensor_readings.get(f'{col}_EMA', val))

    input_df = pd.DataFrame([row])[feature_cols]
    pred = model.predict(input_df)[0]

    # ضمان عدم وجود قيم سالبة في توصيات الري أو التسميد
    pred = np.maximum(0.0, pred)

    return {
        target_cols[i]: round(float(pred[i]), 2)
        for i in range(len(target_cols))
    }


# اختبار مستقل للملف للتأكد من الربط مع preprocessing.py
if __name__ == "__main__":
    train_df, test_df, features, targets, _ = prepare_datasets()
    results = train_and_evaluate(train_df, test_df, features, targets)

    for name, res in results.items():
        print(f"\n=== نموذج: {name} ===")
        print(f"الدقة العامة (Overall R2): {res['overall_R2']} | متوسط الخطأ (MAE): {res['overall_MAE']}")
        for target_name, metrics in res['per_target'].items():
            print(f"  - {target_name}: R2={metrics['R2']}, MAE={metrics['MAE']}")
