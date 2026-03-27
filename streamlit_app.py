import streamlit as st
import requests

API_URL = "http://localhost:8000/predict"

st.set_page_config(page_title="Intelligent Ticket Routing", layout="centered")

st.title("Intelligent Ticket Routing System")

st.write("Enter your issue below and get automated support response.")

text = st.text_area("Describe your issue", height=150)

if st.button("Submit Ticket"):
    if text.strip() == "":
        st.warning("Please enter a message.")
    else:
        with st.spinner("Processing..."):
            try:
                response = requests.post(API_URL, json={"text": text})
                result = response.json()

                st.success("Response Generated")

                st.subheader("Generated Response")
                st.write(result["response"])
                st.info(f"Assigned to: {result['department']}")

                if result["priority"] == "high":
                    st.error("High Priority Ticket - Escalated")

            except Exception as e:
                st.error("Error connecting to backend API")
