import streamlit as st
import pickle
import pandas as pd
import os
from google import genai

#SET GOOGLE API KEY

client = genai.Client(api_key="")

#LOAD MODEL
try:
    with open("model.pkl", "rb") as f:
        model_data = pickle.load(f)

    if isinstance(model_data, tuple):
        model, columns = model_data
    else:
        model = model_data["model"]
        columns = model_data["columns"]

except Exception as e:
    st.error(f"❌ Model loading failed: {e}")
    st.stop()


#UI

st.set_page_config(page_title="Weather AI App", page_icon="🌦️")
st.title("🌦️ Weather Prediction + AI Explanation")

humidity = st.slider("Humidity", 0, 100, 50)
pressure = st.slider("Pressure", 950, 1050, 1013)
wind_speed = st.slider("Wind Speed", 0, 50, 10)

#PREDICT
if st.button("Predict & Explain"):

    try:
        #Use DataFrame
        input_df = pd.DataFrame([{
            "humidity": humidity,
            "pressure": pressure,
            "wind_speed": wind_speed
        }])

        # Match training columns
        input_df = input_df.reindex(columns=columns, fill_value=0)

        # Prediction
        prediction = model.predict(input_df)[0]

        #Convert label
        label_map = {
            0: "☀️ Sunny",
            1: "🌧️ Rainy",
            2: "⛅ Cloudy"
        }

        weather = label_map.get(prediction, "Unknown")

        st.success(f"🌤️ Prediction: {weather}")

      
        #GEMINI PROMPT
        
        prompt = f"""
        Weather data:
        Humidity: {humidity}
        Pressure: {pressure}
        Wind Speed: {wind_speed}

        The predicted weather is: {weather}.

        Explain in simple terms why this weather condition is expected.
        """

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        st.subheader("🤖 AI Explanation")
        st.write(response.text)

    except Exception as e:
        st.error(f"❌ Error: {e}")