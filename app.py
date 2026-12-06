"""Streamlit UI for the multi-model Q&A demo (Arabic RTL).

Run:  streamlit run app.py   (needs GEMINI_API_KEY in the environment)
"""

import os

import streamlit as st

from router_demo import DOMAINS, build_graph, get_llm, run_question

st.set_page_config(
    page_title="نظام الأسئلة متعدد النماذج",
    page_icon="🧠",
    layout="centered",
)

# Arabic RTL styling
st.markdown(
    """
    <style>
    html, body, [class*="st-"] { direction: rtl; text-align: right; }
    .stTextInput input { direction: rtl; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 نظام الأسئلة متعدد النماذج")
st.write(
    "اسأل سؤالًا في الكورة ⚽ أو الطب 🩺 أو العلوم 🔬 أو التاريخ 🏛️ "
    "أو الجغرافيا 🌍 — الراوتر يحدد المجال، والمتخصصون يبحثون في "
    "ويكيبيديا بالتوازي، والموديل الأخير (القاضي) يراجع الإجابات "
    "ويعطيك أدق إجابة واحدة مع مصادرها."
)

EXAMPLES = [
    "من فاز بكأس العالم 2022؟",
    "ما هي أعراض مرض السكري؟",
    "ما هي عاصمة أستراليا؟",
    "متى قامت ثورة 1919 في مصر؟",
    "ما هو قانون نيوتن الثاني؟",
]

example = st.selectbox("أو جرّب سؤالًا جاهزًا:", [""] + EXAMPLES)
question = st.text_input("سؤالك:", value=example, placeholder="اكتب سؤالك هنا…")

if st.button("اسأل ❓", type="primary"):
    question = (question or "").strip()
    if not question:
        st.warning("اكتب سؤالًا أولًا.")
    elif not os.environ.get("GEMINI_API_KEY"):
        st.error(
            "مفتاح Gemini غير مضبوط. صدّر المتغير قبل التشغيل:\n\n"
            "export GEMINI_API_KEY='your-key-here'"
        )
    else:
        try:
            with st.spinner("المتخصصون يبحثون في ويكيبيديا…"):
                graph = build_graph(get_llm())
                state = run_question(graph, question)
        except TimeoutError:
            st.error(
                "⏰ انتهت المهلة دون إجابة — الخدمة بطيئة أو غير متاحة الآن. "
                "جرّب مرة أخرى بعد دقيقة."
            )
            st.stop()
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            msg = str(exc)
            if "429" in msg or "ResourceExhausted" in msg or "quota" in msg.lower():
                st.error(
                    "🚦 وصلنا لحد الاستخدام اليومي المجاني لـ Gemini. "
                    "جرّب تاني بكرة بعد تجدد الحصة."
                )
            else:
                st.error(f"حصل خطأ أثناء الإجابة: {msg}")
            st.stop()

        consulted = state.get("consulted") or []
        st.subheader("المتخصصون الذين تم استشارتهم")
        if consulted:
            st.write(" • ".join(f"**{c}**" for c in consulted))
        else:
            st.write("لا يوجد متخصص مناسب لهذا السؤال.")

        st.subheader("الإجابة النهائية")
        final_answer = state.get("final_answer", "")
        st.markdown(final_answer if isinstance(final_answer, str) else str(final_answer))

        results = state.get("results") or []
        if results:
            with st.expander("إجابات المتخصصين بالتفصيل"):
                for item in results:
                    st.markdown(f"### {item['source']}")
                    st.write(item["result"])

st.caption(
    "نسخة تجريبية: المتخصصون موديلات Gemini موجَّهة ببرومبتات متخصصة "
    "مع بحث في ويكيبيديا — وليست موديلات مدرَّبة من الصفر."
)
