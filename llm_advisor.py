import numpy as np
import requests
from rag_engine import LocalRAG

_rag = LocalRAG()

MARKET_GRADES = [
    ("20-20-20", (20, 20, 20)),
    ("19-19-19", (19, 19, 19)),
    ("12-12-36", (12, 12, 36)),
    ("15-5-30", (15, 5, 30)),
    ("10-52-10", (10, 52, 10)),
    ("15-30-15", (15, 30, 15)),
    ("30-10-10", (30, 10, 10)),
    ("20-10-20", (20, 10, 20)),
]


def match_market_fertilizer(n_g: float, p_g: float, k_g: float) -> tuple[str, float]:
    """
    Matches predicted N, P, K gram demands to the closest commercial water-soluble
    NPK bag grade and calculates how many grams of that bag to dissolve per m².
    """
    total = float(n_g) + float(p_g) + float(k_g)
    if total <= 0.1:
        return "None (water only)", 0.0

    target_ratio = np.array([n_g / total, p_g / total, k_g / total])

    best_name, best_npk, best_dist = "20-20-20", (20, 20, 20), float("inf")
    for name, npk in MARKET_GRADES:
        s = sum(npk)
        grade_ratio = np.array([npk[0] / s, npk[1] / s, npk[2] / s])
        dist = float(np.linalg.norm(target_ratio - grade_ratio))
        if dist < best_dist:
            best_dist, best_name, best_npk = dist, name, npk

    active_fraction = sum(best_npk) / 100.0
    grams_to_dissolve = round(total / active_fraction, 1)
    return f"NPK {best_name}", grams_to_dissolve


def _format_weather_context(weather_context: dict | None) -> str:
    if not weather_context:
        return "No external weather API data provided."
    parts = []
    if weather_context.get("air_temp_c") is not None:
        parts.append(f"Air Temp={weather_context['air_temp_c']}°C")
    if weather_context.get("humidity_pct") is not None:
        parts.append(f"Humidity={weather_context['humidity_pct']}%")
    if weather_context.get("rain_mm") is not None:
        parts.append(f"Precipitation={weather_context['rain_mm']} mm")
    if weather_context.get("wind_kmh") is not None:
        parts.append(f"Wind={weather_context['wind_kmh']} km/h")
    return ", ".join(parts) if parts else "No external weather API data provided."


def _build_weather_note(weather_context: dict | None, language: str) -> str:
    if not weather_context:
        return ""
    rain_mm = float(weather_context.get("rain_mm") or 0.0)
    wind_kmh = float(weather_context.get("wind_kmh") or 0.0)
    air_temp = weather_context.get("air_temp_c")

    if rain_mm >= 2.0:
        return (
            f"تنبيه جوي: هطول مسجل ({rain_mm} ملم)، راجع جدول الري قبل الضخ."
            if language == "Arabic"
            else f"Weather note: {rain_mm} mm rain detected; verify schedule before pumping."
        )
    if air_temp is not None and float(air_temp) >= 40.0:
        return (
            f"تنبيه جوي: حرارة الهواء مرتفعة ({air_temp}°C)، راقب التبخر."
            if language == "Arabic"
            else f"Weather note: high air temperature ({air_temp}°C); watch evaporation."
        )
    if wind_kmh >= 25.0:
        return (
            f"تنبيه جوي: رياح نشطة ({wind_kmh} كم/س)، تجنب الرش الورقي."
            if language == "Arabic"
            else f"Weather note: breezy ({wind_kmh} km/h); avoid foliar spray."
        )
    return ""


def _build_fallback_advice(
    sensor_readings: dict,
    pipeline_result: dict,
    grade_name: str,
    bag_grams: float,
    language: str,
    weather_context: dict | None = None,
) -> str:
    water = float(pipeline_result.get("irrigation_liters", 0.0))
    policy = str(pipeline_result.get("final_recommendation", ""))
    ph = float(sensor_readings.get("pH", 7.0))
    ec = float(sensor_readings.get("S", 1.5))
    temp = float(sensor_readings.get("T", 30.0))
    weather_note = _build_weather_note(weather_context, language)

    if language == "Arabic":
        fert_line = (
            f"مع إذابة **{bag_grams} جم** من السماد التجاري **{grade_name}** لكل متر مربع"
            if bag_grams > 0
            else "بدون إضافة سماد في هذه الدفعة (ري بالماء فقط)"
        )
        base = (
            f"🌱 **توصية نسغ لمزرعتك:**\n\n"
            f"- **الإجراء الفوري:** أضف **{water:.2f} لتر/م²** من مياه الري عبر شبكة التنقيط، {fert_line}. "
            f"(السياسة المقترحة: {policy})\n"
            f"- **سبب الاختيار:** درجة الحموضة الحالية (**{ph:.2f}**) والملوحة (**{ec:.2f} dS/m**) ودرجة الحرارة (**{temp:.1f}°C**) "
            f"تحدد هذا التوازن لضمان امتصاص الجذور بأمان دون زيادة ملوحة التربة.\n"
            f"- **أفضل وقت للتنفيذ:** شغّل نظام الري في الصباح الباكر قبل شروق الشمس أو بعد الغروب لتقليل التبخر ورفع كفاءة الامتصاص."
        )
        return f"{base}\n- **الطقس:** {weather_note}" if weather_note else base

    fert_line = (
        f"dissolving **{bag_grams} g of commercial {grade_name}** water-soluble fertilizer per m²"
        if bag_grams > 0
        else "with plain water only (no fertilizer needed in this cycle)"
    )
    base = (
        f"🌱 **Nasgh Advisory for Your Farm:**\n\n"
        f"- **Immediate Action:** Apply **{water:.2f} L/m²** of irrigation water through your drip system, {fert_line}. "
        f"(Policy: {policy})\n"
        f"- **Why This Choice:** With soil pH at **{ph:.2f}**, salinity at **{ec:.2f} dS/m**, and temperature at **{temp:.1f}°C**, "
        f"matching your tank mix to a standard market grade keeps feeding practical while protecting the root zone from salt buildup.\n"
        f"- **Best Timing:** Run your drip irrigation early in the morning before sunrise or just after sunset to minimize evaporation under Omani heat."
    )
    return f"{base}\n- **Weather:** {weather_note}" if weather_note else base


def generate_farmer_advice(
    sensor_readings: dict,
    pipeline_result: dict,
    api_key: str = "",
    language: str = "English",
    weather_context: dict | None = None,
) -> tuple[str, str]:
    """
    Translates ML pipeline outputs into practical, farmer-friendly advice using
    commercial NPK market grades (e.g., 20-20-20, 12-12-36) and local RAG docs
    via Gemini API (clean paragraph text), with an offline 3-bullet fallback if
    no API key is provided or all requests fail.
    """
    n_g = float(pipeline_result.get("fertilizer_N_g", 0.0))
    p_g = float(pipeline_result.get("fertilizer_P_g", 0.0))
    k_g = float(pipeline_result.get("fertilizer_K_g", 0.0))
    water_l = float(pipeline_result.get("irrigation_liters", 0.0))
    policy = str(pipeline_result.get("final_recommendation", ""))

    grade_name, bag_grams = match_market_fertilizer(n_g, p_g, k_g)

    rag_query = (
        f"{policy} soil pH {sensor_readings.get('pH')} "
        f"salinity EC {sensor_readings.get('S')} "
        f"temperature {sensor_readings.get('T')} {grade_name}"
    )
    rag_hits = _rag.retrieve(rag_query, top_k=3)
    if rag_hits:
        rag_context = "\n\n".join(
            f"[Source: {hit['source']}]\n{hit['text']}" for hit in rag_hits
        )
        sources_list = ", ".join(sorted({hit["source"] for hit in rag_hits}))
    else:
        rag_context = "No matching local reference documents found."
        sources_list = ""

    weather_line = _format_weather_context(weather_context)

    if not api_key or not api_key.strip():
        return (
            _build_fallback_advice(
                sensor_readings,
                pipeline_result,
                grade_name,
                bag_grams,
                language,
                weather_context=weather_context,
            ),
            "Offline Advisor",
        )

    lang_instruction = (
        "Respond strictly in clear, practical Arabic suitable for a farmer in Oman."
        if language == "Arabic"
        else "Respond in clear, concise, practical English suitable for a farmer in Oman."
    )

    prompt = f"""
You are Nasgh, a practical agronomic advisor for farms in Oman.
{lang_instruction}

Given the following soil sensor readings and ML outputs:
- pH: {sensor_readings.get("pH")}
- Salinity (EC): {sensor_readings.get("S")} dS/m
- Temperature: {sensor_readings.get("T")} °C
- Soil Moisture: {sensor_readings.get("M")} %
- Predicted Irrigation Water Needed: {water_l:.2f} L/m²
- Matched Commercial Market Fertilizer Bag: {grade_name}
- Exact Bag Weight to Dissolve per m²: {bag_grams} g/m²
- Raw Predicted Nutrients (for reference only, DO NOT tell the farmer to weigh pure elements): N={n_g:.2f} g, P={p_g:.2f} g, K={k_g:.2f} g
- Decision Tree Policy: {policy}
- Advisory Weather Context (do NOT change L/m² or bag grams; use only as timing/evaporation/rain note): {weather_line}

Reference Knowledge Base (use these local guidelines first; do not contradict them):
{rag_context}

Write a short, direct advisory as ONE clean, flowing paragraph of plain text (3–4 sentences).
- State the exact water in L/m² and the exact grams of the commercial {grade_name} bag to dissolve per m² (never ask the farmer to weigh raw N, P, or K separately).
- Briefly explain why based on pH, salinity, or temperature, grounded in the reference knowledge base where relevant.
- Briefly mention the best time to run drip irrigation in Oman, accounting for weather context if present.
- Do NOT use bullet points, numbered lists, headings, bold labels, or phrases like "Immediate Action", "Why This Choice", or "Best Timing".
""".strip()

    candidate_models = [
        "gemini-3.8-flash",
        "gemini-flash-latest",
        "gemini-flash-lite-latest",
        "gemini-3.5-flash",
    ]

    last_err = ""
    for model_name in candidate_models:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key.strip()}"
            )
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            text = " ".join(
                p.get("text", "").strip()
                for p in parts
                if isinstance(p, dict) and p.get("text") and not p.get("thought")
            ).strip()
            if not text:
                text = parts[-1].get("text", "").strip()
            weather_tag = " + Weather" if weather_context else ""
            badge = (
                f"{model_name} + RAG ({sources_list}){weather_tag}"
                if sources_list
                else f"{model_name}{weather_tag}"
            )
            return text, badge
        except Exception as e:
            if hasattr(e, "response") and e.response is not None:
                last_err = f"{model_name} -> HTTP {e.response.status_code}: {e.response.text[:180]}"
            else:
                last_err = f"{model_name} -> {e}"

    return (
        _build_fallback_advice(
            sensor_readings,
            pipeline_result,
            grade_name,
            bag_grams,
            language,
            weather_context=weather_context,
        ),
        f"Offline Advisor (Fallback: {last_err})",
    )
