
import streamlit as st
import requests

# API URL
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Flight Price Predictor",
    page_icon="✈️"
)

st.title("✈️ Flight Price Predictor")
st.write("Predict your flight ticket price using Machine Learning.")

airlines = [
    "SpiceJet", "AirAsia", "Vistara",
    "GO_FIRST", "Indigo", "Air_India"
]

cities = [
    "Delhi", "Mumbai", "Bangalore",
    "Kolkata", "Hyderabad", "Chennai"
]

airline = st.selectbox("Select Airline", airlines)

source_city = st.selectbox("Source City", cities)

destination_options = [
    city for city in cities if city != source_city
]

destination_city = st.selectbox(
    "Destination City", destination_options
)

cabin_class = st.selectbox(
    "Cabin Class", ["Economy", "Business"]
)

duration = st.number_input(
    "Flight Duration (Hours)",
    min_value=0.1,
    value=2.5
)

days_left = st.number_input(
    "Days Left", min_value=1, value=15
)

if st.button("Predict Flight Price"):

    data = {
        "airline": airline,
        "source_city": source_city,
        "destination_city": destination_city,
        "cabin_class": cabin_class,
        "duration": duration,
        "days_left": days_left
    }

    try:
        response = requests.post(
            API_URL + "/predict",
            json=data,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        st.success("Prediction Successful!")

        st.metric(
            "Estimated Flight Price",
            f"₹{result['predicted_price']:,.2f}"
        )

    except requests.RequestException as error:
        st.error("API connection failed. Please start FastAPI.")
