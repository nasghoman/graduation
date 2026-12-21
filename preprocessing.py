import pandas as pd

# أعمدة مستشعرات التربة السبعة في مشروع نسغ
SENSOR_COLS = ['N', 'P', 'K', 'pH', 'T', 'M', 'S']

# أعمدة المخرجات الأربعة (الري والتسميد)
TARGET_COLS = ['irrigation_liters', 'fertilizer_N_g', 'fertilizer_P_g', 'fertilizer_K_g']


def fit_iqr_bounds(df: pd.DataFrame, columns: list = SENSOR_COLS, factor: float = 1.5) -> dict:
    """
    حساب الحدود الدنيا والعليا (Lower & Upper Bounds) باستخدام خوارزمية IQR
    من بيانات التدريب فقط.
    """
    bounds = {}
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        bounds[col] = (lower_bound, upper_bound)
    return bounds


def apply_iqr_filter(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """
    حذف الصفوف التي تحتوي على قراءات شاذة خارج حدود IQR المحسوبة.
    """
    mask = pd.Series(True, index=df.index)
    for col, (low, high) in bounds.items():
        if col in df.columns:
            mask &= (df[col] >= low) & (df[col] <= high)
    return df[mask].reset_index(drop=True)


def add_ema_features(df: pd.DataFrame, columns: list = SENSOR_COLS, span: int = 5) -> pd.DataFrame:
    """
    ترتيب البيانات زمنياً (إن وُجد عمود timestamp) وحساب المتوسط المتحرك الأسي (EMA)
    لكل مستشعر لتنعيم الضوضاء واستخراج الاتجاه العام لقراءات التربة.
    """
    df = df.copy()
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)

    for col in columns:
        if col in df.columns:
            df[f'{col}_EMA'] = df[col].ewm(span=span, adjust=False).mean()

    return df


def prepare_datasets(train_path: str = 'training_data.csv', test_path: str = 'test_data.csv', span: int = 5):
    """
    الدالة الرئيسية التي تربط خط المعالجة بالكامل لبيانات التدريب والاختبار:
    1. قراءة الملفات
    2. تنظيف القيم الشاذة بـ IQR
    3. إضافة أعمدة EMA للمرجع والعرض
    4. تحديد قائمة المدخلات (7 ميزات نظيفة بعد IQR) والمخرجات (Targets)
    """
    train_raw = pd.read_csv(train_path)
    test_raw = pd.read_csv(test_path)

    # 1. حساب حدود IQR من التدريب وتنظيف الملفين
    iqr_bounds = fit_iqr_bounds(train_raw, SENSOR_COLS)
    train_clean = apply_iqr_filter(train_raw, iqr_bounds)
    test_clean = apply_iqr_filter(test_raw, iqr_bounds)

    # 2. حساب EMA لكل من التدريب والاختبار (للعرض والمقارنة فقط)
    train_processed = add_ema_features(train_clean, SENSOR_COLS, span=span)
    test_processed = add_ema_features(test_clean, SENSOR_COLS, span=span)

    # الميزات النهائية: 7 قراءات نظيفة (تُغذّى في البث المباشر بآخر قيم EMA)
    feature_cols = list(SENSOR_COLS)

    stats = {
        'train_before': len(train_raw),
        'train_after': len(train_processed),
        'test_before': len(test_raw),
        'test_after': len(test_processed),
        'iqr_bounds': iqr_bounds
    }

    return train_processed, test_processed, feature_cols, TARGET_COLS, stats


# اختبار سريع للملف عند تشغيله بشكل مستقل
if __name__ == "__main__":
    train_df, test_df, features, targets, info = prepare_datasets()
    print(f"التدريب: {info['train_before']} صف -> بعد IQR: {info['train_after']} صف")
    print(f"الاختبار: {info['test_before']} صف -> بعد IQR: {info['test_after']} صف")
    print(f"عدد الميزات الجاهزة للنماذج: {len(features)} ميزة ({features})")
    print("\nأول 3 صفوف بعد إضافة EMA:")
    cols_to_show = ['T', 'T_EMA', 'M', 'M_EMA', 'irrigation_liters']
    if 'timestamp' in train_df.columns:
        cols_to_show = ['timestamp'] + cols_to_show
    print(train_df[cols_to_show].head(3))
