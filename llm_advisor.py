import os
import time
from google import genai

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
]


def generate_farmer_advice(
    sensor_readings: dict,
    pipeline_result: dict,
    api_key: str = "",
    language: str = "English"
) -> tuple[str, str]:
    """
    المرحلة الأخيرة في خط معالجة مشروع نسغ:
    تستلم مخرجات Linear Regression و Decision Tree وتحولها عبر LLM
    إلى توجيه زراعي واضح وسهل الفهم ومخصص للبيئة العُمانية.
    """
    resolved_key = api_key.strip() or os.getenv("GEMINI_API_KEY", "").strip()

    prompt = f"""
You are the smart agricultural advisor for 'Nasgh' (نسغ), an IoT precision agriculture system tailored for Omani farms.
Translate the technical ML pipeline outputs below into a clear, practical, and easy-to-follow field instruction for the farmer.

### Soil Sensor Readings:
- Nitrogen (N): {sensor_readings['N']} mg/kg
- Phosphorus (P): {sensor_readings['P']} mg/kg
- Potassium (K): {sensor_readings['K']} mg/kg
- Soil pH: {sensor_readings['pH']}
- Soil Temperature (T): {sensor_readings['T']} °C
- Soil Moisture (M): {sensor_readings['M']} %
- Soil Salinity (S): {sensor_readings['S']} dS/m

### Stage 1 Output (Linear Regression — Exact Quantities):
- Irrigation Water Required: {pipeline_result['irrigation_liters']} Liters
- Nitrogen Demand (N): {pipeline_result['fertilizer_N_g']} g
- Phosphorus Demand (P): {pipeline_result['fertilizer_P_g']} g
- Potassium Demand (K): {pipeline_result['fertilizer_K_g']} g

### Stage 2 Output (Decision Tree — Agronomic Rule & Safe Alternative):
- Policy Decision: {pipeline_result['final_recommendation']}

### Instructions:
1. Write the response strictly in {language}.
2. Keep it concise, structured in 3 short bullet points:
  - **Immediate Action:** Exact water and safe fertilizer type/amount to apply now.
  - **Why This Choice:** Simple explanation linking soil pH/salinity to the Decision Tree's safe alternative (no technical ML jargon).
  - **Best Timing:** Practical tip suited for Omani weather (e.g., early morning or post-sunset drip application).
"""

    if resolved_key:
        client = genai.Client(api_key=resolved_key)
        last_error = None

        for model_name in MODELS_TO_TRY:
            for attempt in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    return response.text, f"Gemini LLM (Live API — {model_name})"
                except Exception as e:
                    last_error = e
                    error_text = str(e)
                    if "503" in error_text or "UNAVAILABLE" in error_text:
                        time.sleep(1.5)
                        continue
                    break  # Move to next model on non-503 errors

        fallback = _build_local_fallback(sensor_readings, pipeline_result, language)
        return (
            f"{fallback}\n\n*(Note: Live LLM fallback triggered due to API error: {last_error})*",
            "Local Template Fallback",
        )

    return (
        _build_local_fallback(sensor_readings, pipeline_result, language),
        "Local Template (Add Gemini API Key in Sidebar for Live LLM)",
    )


def _build_local_fallback(
    sensor_readings: dict, pipeline_result: dict, language: str
) -> str:
    """
    صياغة بديلة محلية فورية تعمل بدون إنترنت أو مفتاح API أثناء الاختبار.
    """
    irr = pipeline_result["irrigation_liters"]
    n_g = pipeline_result["fertilizer_N_g"]
    p_g = pipeline_result["fertilizer_P_g"]
    k_g = pipeline_result["fertilizer_K_g"]
    action = pipeline_result["final_recommendation"]
    ph = sensor_readings["pH"]
    sal = sensor_readings["S"]

    if language == "Arabic":
        return (
            f"* **الإجراء الفوري:** ابدأ بري المحصول بمقدار **{irr} لتر** من المياه، وطبق التوصية السمادية الآمنة: **{action}** "
            f"(بكميات تقديرية: N={n_g} جم، P={p_g} جم، K={k_g} جم).\n"
            f"* **سبب الاختيار:** درجة حموضة التربة الحالية (**pH {ph}**) والملوحة (**{sal} dS/m**) تتطلب اختيار هذا النوع من السماد تحديداً لضمان امتصاص الجذور للعناصر دون رفع قلوية أو ملوحة التربة.\n"
            f"* **أفضل وقت للتطبيق:** يُنصح بالري والتسميد في الصباح الباكر أو بعد غروب الشمس لتقليل التبخر في الأجواء العُمانية."
        )

    return (
        f"* **Immediate Action:** Irrigate with **{irr} L** of water and apply **{action}** "
        f"(calculated nutrient demand: N = {n_g}g, P = {p_g}g, K = {k_g}g).\n"
        f"* **Why This Choice:** With your soil at **pH {ph}** and salinity **{sal} dS/m**, this specific fertilizer formulation prevents nutrient lockout and protects roots from salt stress.\n"
        f"* **Best Timing:** Apply via drip irrigation early in the morning or after sunset to minimize evaporation losses."
    )
