import time
import requests
import streamlit as st

ENDPOINT_URL = "http://localhost:9094/serve/sentiment"

st.title("Sentiment Analysis UI")

text = st.text_area("Enter text for analysis:", "")

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        try:
            start = time.time()
            resp = requests.post(
                ENDPOINT_URL,
                json={"text": text},
                headers={"Content-Type": "application/json"},
                timeout=30,
            )
            latency = time.time() - start
            if resp.status_code == 200:
                result = resp.json()
                label = result.get("label", "N/A")
                label_name = "positive" if label == 1 else "negative" if label == 0 else str(label)
                st.success(f"Label: {label_name} ({label})")
                st.info(f"Latency: {latency:.3f}s")
            else:
                st.error(f"Endpoint error {resp.status_code}: {resp.text}")
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to inference endpoint. Is it running?")
        except Exception as e:
            st.error(f"Error: {e}")
