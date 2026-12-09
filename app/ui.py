
import streamlit as st
import requests
from PIL import Image
import io


API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="FER2013 Hybrid Recognition",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# Custom interface
# --------------------------------------------------

st.title("🧠 Hybrid FER2013 Emotion Recognition")
st.caption(
    "Facial-expression classification using CNN "
    "and expert rules"
)

st.divider()

st.subheader("Image classification")

st.info(
    "Бұл жүйе суреттегі көрінетін бет әлпеті үлгілерін "
    "жіктейді. Ол адамның нақты эмоциясын немесе "
    "онлайн сабақтағы зейінін анықтамайды."
)

# --------------------------------------------------
# API health status
# --------------------------------------------------

try:
    health_response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    if health_response.status_code == 200:
        health = health_response.json()

        if health["model_loaded"]:
            st.success("API сервері қосылған. CNN моделі дайын.")
        else:
            st.warning("API жұмыс істейді, бірақ модель жүктелмеген.")
    else:
        st.error("API серверінің күйін тексеру мүмкін болмады.")

except requests.RequestException:
    st.error(
        "API серверіне қосылу мүмкін емес. "
        "Алдымен FastAPI серверін іске қосыңыз."
    )


# --------------------------------------------------
# Image upload
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Суретті таңдаңыз",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Uploaded image")
            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

        with col2:
            st.subheader("Image information")
            st.write("Filename:", uploaded_file.name)
            st.write("Dimensions:", image.size)
            st.write("Format:", image.format or "Image")

        st.divider()

        consent = st.checkbox(
            "Мен бұл суретті пайдалануға рұқсатым бар екенін "
            "және оны өңдеуге келісетінімді растаймын."
        )

        if st.button(
            "Classify facial expression",
            type="primary",
            use_container_width=True
        ):

            if not consent:
                st.warning(
                    "Алдымен суретті өңдеуге келісіміңізді растаңыз."
                )

            else:

                with st.spinner("CNN моделі суретті талдап жатыр..."):

                    try:
                        files = {
                            "file": (
                                uploaded_file.name,
                                image_bytes,
                                uploaded_file.type or "image/png"
                            )
                        }

                        data = {
                            "consent_confirmed": "true"
                        }

                        response = requests.post(
                            f"{API_URL}/predict",
                            files=files,
                            data=data,
                            timeout=120
                        )

                        if response.status_code == 200:

                            result = response.json()

                            st.divider()
                            st.subheader("Classification result")

                            if result.get("status") == "blocked":
                                st.error(result["message"])

                            elif result.get("status") == "review_required":
                                st.warning(
                                    "Қосымша тексеру қажет. "
                                    "Болжамды бірден қорытынды ретінде қабылдамаңыз."
                                )

                            else:
                                st.success(
                                    "Классификация аяқталды."
                                )

                            if result.get("predicted_class"):
                                st.metric(
                                    "Predicted class",
                                    result["predicted_class"]
                                )

                            if result.get("confidence") is not None:
                                confidence = result["confidence"]

                                st.metric(
                                    "Model confidence",
                                    f"{confidence * 100:.2f}%"
                                )

                                st.progress(
                                    min(max(confidence, 0.0), 1.0)
                                )

                            # Probability distribution
                            probabilities = result.get(
                                "probabilities"
                            )

                            if probabilities:
                                st.subheader(
                                    "Class probability distribution"
                                )

                                st.bar_chart(
                                    probabilities
                                )

                            # Expert rules
                            st.subheader(
                                "Expert rules explanation"
                            )

                            fired_rules = result.get(
                                "fired_rules", []
                            )

                            if fired_rules:

                                for rule in fired_rules:
                                    with st.expander(
                                        f"{rule['rule_id']} — {rule['group']}"
                                    ):
                                        st.write(
                                            "**Condition:**",
                                            rule["condition"]
                                        )
                                        st.write(
                                            "**Action:**",
                                            rule["action"]
                                        )
                                        st.write(
                                            "**Explanation:**",
                                            rule["message"]
                                        )
                                        st.write(
                                            "**Source:**",
                                            rule["source"]
                                        )
                            else:
                                st.write(
                                    "No expert rules were triggered."
                                )

                            st.divider()

                            st.caption(
                                result.get("disclaimer", "")
                            )

                        else:
                            st.error(
                                f"API error: {response.status_code}"
                            )
                            st.code(response.text)

                    except requests.RequestException as error:
                        st.error(
                            f"Connection error: {error}"
                        )

    except Exception as error:
        st.error(f"Image loading error: {error}")


st.divider()

st.caption(
    "Hybrid FER2013 Emotion Recognition | "
    "CNN + Expert Rules | Version 1.0.0"
)
