

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Airline Satisfaction Predictor",
    page_icon="✈️",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Airline Passenger Satisfaction Model.pkl"

print("Model path:", MODEL_PATH)
print("File exists:", MODEL_PATH.exists())

saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
threshold = saved_artifact["threshold"]

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1220, #152944);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172b46, #0d1b30);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #e2e8f0 !important;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #38d9c0 !important;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
}

.subtitle {
    color: #b8c9df;
    font-size: 16px;
}

.section-title {
    color: #38d9c0 !important;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
    padding: 10px 0;
    border-bottom: 1px solid #365675;
}

.stApp label {
    color: #e2e8f0 !important;
    font-weight: 600 !important;
}

.stNumberInput input {
    background-color: #263b56 !important;
    color: #ffffff !important;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #263b56 !important;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #087f8c, #14b8a6);
    color: #ffffff !important;
    border-radius: 10px;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172d49, #203c5b);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #3b5879;
}

div[data-testid="stMetricValue"] {
    color: #38d9c0 !important;
}

div[data-testid="stForm"] {
    background: #142943;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #365675;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## ✈️ Airline AI")

    st.caption("Passenger Satisfaction Prediction")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🔍 Predict Satisfaction",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** XGBoost")
    st.write("**Threshold:**", round(threshold, 3))

    st.divider()

    st.caption("Airline Passenger Satisfaction Prediction")


# ---------------- DASHBOARD ----------------

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">Airline Passenger Satisfaction Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Predict passenger satisfaction using Machine Learning.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset Records", "129,880")
    c2.metric("Input Features", "23")
    c3.metric("Problem Type", "Classification")

    st.divider()

    st.markdown("### Welcome to Airline AI")

    st.markdown("""
    This application uses a trained Machine Learning model
    to predict airline passenger satisfaction.

    **What can you do here?**

    - Enter passenger information.
    - Provide travel and flight details.
    - Enter airline service ratings.
    - Predict passenger satisfaction.
    - View the predicted satisfaction probability.
    """)

    st.info(
        "Go to Satisfaction Prediction from the sidebar "
        "to analyse a passenger."
    )

    st.divider()

    st.markdown("### Passenger Satisfaction Distribution")
    
    satisfaction_data = pd.DataFrame({
        "Satisfaction": [
            "Neutral or Dissatisfied",
            "Satisfied"
        ],
        "Passengers": [73452, 56428]
    })
    
    st.bar_chart(
        satisfaction_data.set_index("Satisfaction")
    )


# ---------------- PREDICTION PAGE ----------------

elif page == "🔍 Satisfaction Prediction":

    st.markdown(
        '<div class="main-title">Passenger Satisfaction Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter passenger and flight details to generate a prediction.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    with st.form("passenger_form"):

        # PASSENGER DETAILS

        st.markdown(
            '<div class="section-title">👤 Passenger Details</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

        with col2:
            age = st.number_input(
                "Age",
                min_value=7,
                max_value=85,
                value=30
            )

        with col3:
            customer_type = st.selectbox(
                "Customer Type",
                ["Loyal Customer", "disloyal Customer"]
            )

        col1, col2 = st.columns(2)

        with col1:
            travel_type = st.selectbox(
                "Type of Travel",
                ["Business travel", "Personal Travel"]
            )

        with col2:
            travel_class = st.selectbox(
                "Class",
                ["Business", "Eco", "Eco Plus"]
            )

        st.divider()

        # FLIGHT DETAILS

        st.markdown(
            '<div class="section-title">✈️ Flight Information</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            flight_distance = st.number_input(
                "Flight Distance",
                min_value=31,
                max_value=4983,
                value=1000
            )

        with col2:
            departure_delay = st.number_input(
                "Departure Delay",
                min_value=0,
                max_value=1592,
                value=0
            )

        with col3:
            arrival_delay = st.number_input(
                "Arrival Delay",
                min_value=0,
                max_value=1584,
                value=0
            )

        st.divider()

        # SERVICE RATINGS

        st.markdown(
            '<div class="section-title">⭐ Airline Service Ratings</div>',
            unsafe_allow_html=True
        )

        st.caption("Enter ratings from 0 to 5.")

        col1, col2, col3 = st.columns(3)

        with col1:
            time_convenience = st.number_input(
                "Departure and Arrival Time Convenience",
                min_value=0, max_value=5, value=3
            )

            online_booking = st.number_input(
                "Ease of Online Booking",
                min_value=0, max_value=5, value=3
            )

            checkin = st.number_input(
                "Check-in Service",
                min_value=0, max_value=5, value=3
            )

            online_boarding = st.number_input(
                "Online Boarding",
                min_value=0, max_value=5, value=3
            )

            gate_location = st.number_input(
                "Gate Location",
                min_value=0, max_value=5, value=3
            )

        with col2:
            onboard_service = st.number_input(
                "On-board Service",
                min_value=0, max_value=5, value=3
            )

            seat_comfort = st.number_input(
                "Seat Comfort",
                min_value=0, max_value=5, value=3
            )

            leg_room = st.number_input(
                "Leg Room Service",
                min_value=0, max_value=5, value=3
            )

            cleanliness = st.number_input(
                "Cleanliness",
                min_value=0, max_value=5, value=3
            )

            food_drink = st.number_input(
                "Food and Drink",
                min_value=0, max_value=5, value=3
            )

        with col3:
            inflight_service = st.number_input(
                "In-flight Service",
                min_value=0, max_value=5, value=3
            )

            wifi = st.number_input(
                "In-flight Wifi Service",
                min_value=0, max_value=5, value=3
            )

            entertainment = st.number_input(
                "In-flight Entertainment",
                min_value=0, max_value=5, value=3
            )

            baggage = st.number_input(
                "Baggage Handling",
                min_value=0, max_value=5, value=3
            )

        st.divider()

        submitted = st.form_submit_button(
            "🚀 Predict Passenger Satisfaction",
            use_container_width=True
        )

    # ---------------- PREDICTION RESULT ----------------

    if submitted:

        comfort_rating = (
            seat_comfort + onboard_service + leg_room
        ) / 3

        input_data = {
            "Gender": gender,
            "Age": age,
            "Customer Type": customer_type,
            "Type of Travel": travel_type,
            "Class": travel_class,
            "Flight Distance": flight_distance,
            "Departure Delay": departure_delay,
            "Arrival Delay": arrival_delay,
            "Departure and Arrival Time Convenience": time_convenience,
            "Ease of Online Booking": online_booking,
            "Check-in Service": checkin,
            "Online Boarding": online_boarding,
            "Gate Location": gate_location,
            "On-board Service": onboard_service,
            "Seat Comfort": seat_comfort,
            "Leg Room Service": leg_room,
            "Cleanliness": cleanliness,
            "Food and Drink": food_drink,
            "In-flight Service": inflight_service,
            "In-flight Wifi Service": wifi,
            "In-flight Entertainment": entertainment,
            "Baggage Handling": baggage,
            "Comfort Rating": comfort_rating
        }

        input_df = pd.DataFrame([input_data])

        probability = model.predict_proba(input_df)[0, 1]

        prediction = int(probability >= threshold)

        st.divider()

        st.markdown("## 📊 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Satisfaction Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.2f}%"
            )

        st.markdown("### Probability Indicator")

        st.progress(float(probability))

        if prediction == 1:

            st.success("✅ Predicted: Satisfied")

            st.write(
                "The model predicts that this passenger is satisfied."
            )

        else:

            st.warning(
                "Predicted: Neutral or Dissatisfied"
            )

            st.write(
                "The model predicts that this passenger is "
                "neutral or dissatisfied."
            )

        st.info(
            "This is a machine learning prediction, "
            "not a guarantee of passenger satisfaction."
        )


# ---------------- ABOUT PAGE ----------------

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="main-title">About This Project</div>',
        unsafe_allow_html=True
    )

    st.write("""
    ### Airline Passenger Satisfaction Prediction

    **Business Problem**

    Airlines want to understand passenger satisfaction
    and identify areas where their services can improve.

    **Machine Learning Approach**

    - Problem Type: Binary Classification
    - Algorithm: XGBoost Classifier
    - Hyperparameter Tuning: GridSearchCV
    - Evaluation: Accuracy, Precision, Recall, F1-score
      and ROC-AUC

    **Dataset**

    - 129,880 passenger records
    - 23 input features
    - Target: Satisfaction
    - Classes: Satisfied and Neutral or Dissatisfied

    **Feature Engineering**

    - Created Comfort Rating using Seat Comfort,
      On-board Service and Leg Room Service.
    - Removed the irrelevant ID column.

    """)

    st.caption(
        "Developed as a Machine Learning portfolio project."
    )
