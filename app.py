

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




# ---------------- CUSTOM CSS: NEON FLIGHT ----------------

st.markdown("""
<style>

/* APP BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #070d19, #0b1729, #101f35);
    color: #eaf4ff;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #081321;
    border-right: 1px solid #163b56;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #d7e8f7 !important;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #00e5ff !important;
}

/* GENERAL TITLES */
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #f4faff;
    letter-spacing: 0.5px;
}

.subtitle {
    color: #9bb5cf;
    font-size: 15px;
    margin-top: 8px;
}

/* DASHBOARD HERO */
.nf-hero {
    background: linear-gradient(115deg, #102c48, #101c32 65%, #12334c);
    border: 1px solid #087e9c;
    border-radius: 18px;
    padding: 32px;
    margin: 25px 0;
    box-shadow: 0 0 25px rgba(0, 229, 255, 0.10);
}

.nf-tag {
    color: #00e5ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.nf-hero h1 {
    color: #ffffff;
    font-size: 31px;
    margin: 15px 0 10px 0;
}

.nf-hero p {
    color: #b6cce0;
    font-size: 15px;
    line-height: 1.8;
    margin-bottom: 0;
}

/* KPI CARDS */
.nf-kpi {
    background: linear-gradient(145deg, #122943, #0c1a2c);
    border: 1px solid #1b526d;
    border-radius: 15px;
    padding: 22px;
    min-height: 135px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.20);
}

.nf-kpi-label {
    color: #9bb5cf;
    font-size: 13px;
    font-weight: 600;
}

.nf-kpi-value {
    color: #00e5ff;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.nf-kpi-caption {
    color: #7794b1;
    font-size: 11px;
    margin-top: 5px;
}

/* INFORMATION CARDS */
.nf-card {
    background: #101f34;
    border: 1px solid #1b455f;
    border-radius: 16px;
    padding: 24px;
    min-height: 220px;
    margin-top: 20px;
}

.nf-card h3 {
    color: #00e5ff;
    font-size: 19px;
    margin-bottom: 15px;
}

.nf-card p,
.nf-card li {
    color: #b8cce0;
    font-size: 14px;
    line-height: 1.8;
}

.nf-model {
    display: inline-block;
    background: rgba(0,229,255,0.10);
    border: 1px solid #087e9c;
    color: #00e5ff;
    border-radius: 20px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 700;
}

/* DISTRIBUTION CARD */
.nf-distribution {
    background: #101f34;
    border: 1px solid #1b455f;
    border-radius: 16px;
    padding: 25px;
    margin-top: 25px;
}

.nf-distribution h3 {
    color: #00e5ff;
    font-size: 21px;
    margin-bottom: 8px;
}

.nf-distribution p {
    color: #9bb5cf;
    font-size: 13px;
}

.nf-bar-label {
    display: flex;
    justify-content: space-between;
    color: #eaf4ff;
    font-size: 13px;
    font-weight: 600;
    margin: 22px 0 9px;
    gap: 10px;
}

.nf-bar-track {
    width: 100%;
    height: 13px;
    background: #263a50;
    border-radius: 20px;
    overflow: hidden;
}

.nf-bar-neutral {
    height: 100%;
    background: linear-gradient(90deg, #007d9f, #00e5ff);
    border-radius: 20px;
}

.nf-bar-satisfied {
    height: 100%;
    background: linear-gradient(90deg, #6554d9, #b18cff);
    border-radius: 20px;
}

/* PREDICTION PAGE STYLING */
.section-title {
    color: #00e5ff !important;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
    padding: 10px 0;
    border-bottom: 1px solid #1b526d;
}

.stApp label {
    color: #e2eaf4 !important;
    font-weight: 600 !important;
}

.stNumberInput input {
    background-color: #172b43 !important;
    color: #ffffff !important;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #172b43 !important;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #007d9f, #00cde8);
    color: #061421 !important;
    border-radius: 10px;
    font-weight: bold;
    border: none;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    box-shadow: 0 0 15px rgba(0,229,255,0.35);
}

div[data-testid="stMetric"] {
    background: #122943;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #1b526d;
}

div[data-testid="stMetricValue"] {
    color: #00e5ff !important;
}

div[data-testid="stForm"] {
    background: #101f34;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #1b455f;
}

/* FOOTER */
.nf-footer {
    text-align: center;
    color: #66829d;
    font-size: 12px;
    padding: 30px 0 5px;
}

/* MOBILE */
@media (max-width: 768px) {
    .main-title {
        font-size: 27px;
    }

    .nf-hero h1 {
        font-size: 24px;
    }

    .nf-kpi-value {
        font-size: 23px;
    }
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




# ---------------- DASHBOARD: NEON FLIGHT ----------------

if page == "🏠 Dashboard":

    # HEADER
    st.markdown("""
    <div class="main-title">
        ✈ AIRLINE INTELLIGENCE
    </div>
    <div class="subtitle">
        AI-POWERED PASSENGER EXPERIENCE ANALYTICS PLATFORM
    </div>
    """, unsafe_allow_html=True)


    # HERO SECTION
    st.markdown("""
    <div class="nf-hero">
        <div class="nf-tag">WELCOME TO THE FUTURE OF AVIATION</div>

        <h1>Passenger Satisfaction Analytics</h1>

        <p>
            Discover passenger experience insights and predict customer
            satisfaction using Artificial Intelligence and Machine Learning.
            Turn airline data into meaningful business decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)


    # KPI CARDS
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="nf-kpi">
            <div class="nf-kpi-label">TOTAL PASSENGERS</div>
            <div class="nf-kpi-value">129,880</div>
            <div class="nf-kpi-caption">Passenger records analyzed</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="nf-kpi">
            <div class="nf-kpi-label">INPUT FEATURES</div>
            <div class="nf-kpi-value">23</div>
            <div class="nf-kpi-caption">Passenger data variables</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="nf-kpi">
            <div class="nf-kpi-label">PROBLEM TYPE</div>
            <div class="nf-kpi-value">AI / ML</div>
            <div class="nf-kpi-caption">Binary classification</div>
        </div>
        """, unsafe_allow_html=True)


    # PROJECT INFORMATION
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="nf-card">
            <h3>🚀 About This Project</h3>
            <p>
                This application analyzes airline passenger experiences
                and predicts whether passengers are satisfied or
                neutral/dissatisfied.
                <br><br>
                It uses passenger information, flight details and
                airline service ratings to generate predictions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="nf-card">
            <h3>🧠 Machine Learning Engine</h3>

            <div class="nf-model">XGBOOST CLASSIFIER</div>

            <p>
                The XGBoost algorithm identifies patterns from
                passenger data and predicts satisfaction categories.
                <br><br>
                <b style="color:#00e5ff;">Objective:</b>
                Help airlines understand passenger experiences
                and improve service quality.
            </p>
        </div>
        """, unsafe_allow_html=True)


    # PLATFORM GUIDE
    st.markdown("""
    <div class="nf-card">
        <h3>⚡ Explore the Platform</h3>

        <p>
            <b style="color:#00e5ff;">01 &nbsp; Dashboard</b><br>
            Explore project information and passenger distribution.
            <br><br>

            <b style="color:#00e5ff;">02 &nbsp; Predict Satisfaction</b><br>
            Enter passenger details and generate a machine learning prediction.
            <br><br>

            <b style="color:#00e5ff;">03 &nbsp; About Project</b><br>
            Understand the dataset, business problem and machine learning approach.
        </p>
    </div>
    """, unsafe_allow_html=True)


    # PASSENGER SATISFACTION DISTRIBUTION
    satisfaction_data = pd.DataFrame({
        "Satisfaction": [
            "Neutral or Dissatisfied",
            "Satisfied"
        ],
        "Passengers": [73452, 56428]
    })

    total_passengers = satisfaction_data["Passengers"].sum()

    neutral_count = satisfaction_data["Passengers"].iloc[0]
    satisfied_count = satisfaction_data["Passengers"].iloc[1]

    neutral_percentage = neutral_count / total_passengers * 100
    satisfied_percentage = satisfied_count / total_passengers * 100

    st.markdown(f"""
    <div class="nf-distribution">

        <h3>📊 Passenger Satisfaction Distribution</h3>

        <p>
            Distribution of passenger satisfaction categories
            across the dataset.
        </p>

        <div class="nf-bar-label">
            <span>Neutral or Dissatisfied</span>
            <span>{neutral_percentage:.2f}% &nbsp; | &nbsp; {neutral_count:,}</span>
        </div>

        <div class="nf-bar-track">
            <div class="nf-bar-neutral"
                 style="width:{neutral_percentage:.2f}%;">
            </div>
        </div>

        <div class="nf-bar-label">
            <span>Satisfied</span>
            <span>{satisfied_percentage:.2f}% &nbsp; | &nbsp; {satisfied_count:,}</span>
        </div>

        <div class="nf-bar-track">
            <div class="nf-bar-satisfied"
                 style="width:{satisfied_percentage:.2f}%;">
            </div>
        </div>

    </div>
    """, unsafe_allow_html=True)


    # FOOTER
    st.markdown("""
    <div class="nf-footer">
        AIRLINE INTELLIGENCE PLATFORM | POWERED BY XGBOOST
    </div>
    """, unsafe_allow_html=True)


# ---------------- PREDICTION PAGE ----------------



# ---------------- PREDICTION PAGE ----------------

elif page == "🔍 Predict Satisfaction":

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
