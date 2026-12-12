import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from preprocessing import SENSOR_COLS, TARGET_COLS, prepare_datasets
from models import train_and_evaluate, predict_recommendation

# إعدادات الصفحة الرئيسية
st.set_page_config(
    page_title="نسغ | نظام الري والتسميد الذكي",
    page_icon="🌱",
    layout="wide"
)

# تنسيق اتجاه النص ودعم الواجهة العربية
st.markdown("""
    <style>
    .main { direction: rtl; text-align: right; }
    div[data-testid="stMetricValue"] { direction: ltr; text-align: right; }
    </style>
""", unsafe_allow_html=True)

st.title("🌱 مشروع نسغ (Nasgh) — لوحة تحكم الري والتسميد الذكي")
st.caption("خط معالجة البيانات وتعلم الآلة للبيئة الزراعية العُمانية: IQR ➔ EMA ➔ Linear Regression & Decision Tree")


# تحميل البيانات وتدريب النماذج مع التخزين المؤقت لتسريع التصفح
@st.cache_resource
def load_pipeline(ema_span: int):
    train_df, test_df, feature_cols, target_cols, stats = prepare_datasets(
        train_path='training_data.csv',
        test_path='test_data.csv',
        span=ema_span
    )
    results = train_and_evaluate(train_df, test_df, feature_cols, target_cols)
    return train_df, test_df, feature_cols, target_cols, stats, results


# الشريط الجانبي للتحكم بإعدادات الخوارزميات
with st.sidebar:
    st.header("⚙️ إعدادات الخوارزميات")
    ema_span = st.slider("نافذة تنعيم EMA (Span)", min_value=2, max_value=15, value=5)
    selected_model_name = st.selectbox(
        "النموذج المعتمد للتوصيات الفورية",
        options=["Linear Regression", "Decision Tree"],
        index=0
    )
    st.divider()
    st.info("المدخلات: N, P, K, pH, T, M, S\n\nالمخرجات: كمية الري (لتر) وكميات أسمدة NPK (جرام).")

train_df, test_df, feature_cols, target_cols, stats, results = load_pipeline(ema_span)

# ==========================================
# القسم الأول: ملخص تنظيف البيانات (IQR)
# ==========================================
st.subheader("1. نتائج تنظيف البيانات وتنعيمها (IQR & EMA)")
col1, col2, col3, col4 = st.columns(4)

train_removed = stats['train_before'] - stats['train_after']
test_removed = stats['test_before'] - stats['test_after']

col1.metric("بيانات التدريب (بعد IQR)", f"{stats['train_after']} صف", f"-{train_removed} شاذة", delta_color="inverse")
col2.metric("بيانات الاختبار (بعد IQR)", f"{stats['test_after']} صف", f"-{test_removed} شاذة", delta_color="inverse")
col3.metric("دقة الانحدار الخطي (R²)", f"{results['Linear Regression']['overall_R2'] * 100:.2f}%")
col4.metric("دقة شجرة القرار (R²)", f"{results['Decision Tree']['overall_R2'] * 100:.2f}%")

# رسم بياني تفاعلي لتأثير خوارزمية EMA
sensor_to_plot = st.selectbox(
    "اختر المستشعر لعرض تأثير تنعيم EMA على بيانات الاختبار:",
    options=SENSOR_COLS,
    index=4  # افتراضياً درجة الحرارة T
)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=test_df['timestamp'], y=test_df[sensor_to_plot],
    mode='lines+markers', name=f'القراءة النظيفة ({sensor_to_plot})',
    line=dict(color='#94a3b8', width=1.5), marker=dict(size=4)
))
fig.add_trace(go.Scatter(
    x=test_df['timestamp'], y=test_df[f'{sensor_to_plot}_EMA'],
    mode='lines', name=f'المتوسط المتحرك الأسي ({sensor_to_plot}_EMA)',
    line=dict(color='#16a34a', width=3)
))
fig.update_layout(
    title=f"مقارنة القراءات النظيفة مع تنعيم EMA للمستشعر ({sensor_to_plot})",
    xaxis_title="التوقيت (2026)",
    yaxis_title=sensor_to_plot,
    height=360,
    margin=dict(l=20, r=20, t=45, b=20)
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ==========================================
# القسم الثاني: مقارنة أداء النماذج
# ==========================================
st.subheader("2. مقارنة دقة النماذج على بيانات الاختبار المستقلة (test_data.csv)")

target_labels = {
    'irrigation_liters': 'كمية مياه الري (لتر)',
    'fertilizer_N_g': 'سماد النيتروجين N (جرام)',
    'fertilizer_P_g': 'سماد الفوسفور P (جرام)',
    'fertilizer_K_g': 'سماد البوتاسيوم K (جرام)'
}

comparison_rows = []
for t_key, t_arabic in target_labels.items():
    lr_m = results['Linear Regression']['per_target'][t_key]
    dt_m = results['Decision Tree']['per_target'][t_key]
    comparison_rows.append({
        "المخرج المستهدف": t_arabic,
        "Linear Regression (R²)": lr_m['R2'],
        "Linear Regression (MAE)": lr_m['MAE'],
        "Decision Tree (R²)": dt_m['R2'],
        "Decision Tree (MAE)": dt_m['MAE']
    })

st.dataframe(pd.DataFrame(comparison_rows), use_container_width=True, hide_index=True)

st.divider()

# ==========================================
# القسم الثالث: محاكي التوصيات الفورية
# ==========================================
st.subheader("3. محاكاة التنبؤ الفوري للري والتسميد")

if 'sample_row' not in st.session_state:
    st.session_state.sample_row = test_df.iloc[0].to_dict()

if st.button("🎲 جلب قراءة عشوائية من ملف الاختبار (test_data.csv)"):
    st.session_state.sample_row = test_df.sample(1).iloc[0].to_dict()

s = st.session_state.sample_row

c1, c2, c3, c4 = st.columns(4)
in_N = c1.number_input("النيتروجين N (mg/kg)", value=float(s['N']), step=0.5)
in_P = c2.number_input("الفوسفور P (mg/kg)", value=float(s['P']), step=0.5)
in_K = c3.number_input("البوتاسيوم K (mg/kg)", value=float(s['K']), step=1.0)
in_pH = c4.number_input("درجة الحموضة pH", value=float(s['pH']), step=0.1)

c5, c6, c7, _ = st.columns(4)
in_T = c5.number_input("درجة الحرارة T (°C)", value=float(s['T']), step=0.5)
in_M = c6.number_input("الرطوبة M (%)", value=float(s['M']), step=0.5)
in_S = c7.number_input("الملوحة S (dS/m)", value=float(s['S']), step=0.05)

current_readings = {
    'N': in_N, 'P': in_P, 'K': in_K,
    'pH': in_pH, 'T': in_T, 'M': in_M, 'S': in_S
}

active_model = results[selected_model_name]['model']
prediction = predict_recommendation(active_model, current_readings, feature_cols, target_cols)

st.markdown(f"#### التوصية الذكية باستخدام نموذج `{selected_model_name}`:")
r1, r2, r3, r4 = st.columns(4)
r1.metric("💧 كمية الري المطلوبة", f"{prediction['irrigation_liters']} لتر")
r2.metric("🌿 سماد النيتروجين (N)", f"{prediction['fertilizer_N_g']} جم")
r3.metric("🧪 سماد الفوسفور (P)", f"{prediction['fertilizer_P_g']} جم")
r4.metric("⚡ سماد البوتاسيوم (K)", f"{prediction['fertilizer_K_g']} جم")
