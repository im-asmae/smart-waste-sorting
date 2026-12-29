import streamlit as st
import requests
from PIL import Image
import os

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

st.set_page_config(
    page_title="Smart Waste Sorting",
    page_icon="",
    layout="centered"
)

st.title("Smart Waste Sorting")
st.write("Upload an image to identify the type of waste.")

uploaded_file = st.file_uploader(
    "Choose a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", width=300)

    if st.button("Classify Waste"):
        with st.spinner("Analyzing image..."):
            try:
                uploaded_file.seek(0)

                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file,
                            uploaded_file.type
                        )
                    },
                    timeout=60
                )

                response.raise_for_status()
                result = response.json()

                st.success(f"Predicted class: {result['predicted_class']}")
                st.metric(
                    "Confidence",
                    f"{result['confidence'] * 100:.2f}%"
                )
                st.info(result["instruction"])

            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the FastAPI server. Please start it first.")
            except requests.exceptions.RequestException as e:
                st.error(f"API error: {e}")