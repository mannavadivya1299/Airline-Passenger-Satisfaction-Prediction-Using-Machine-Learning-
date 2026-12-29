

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



# ================= NEON FLIGHT THEME =================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #07111f 0%, #0b1728 55%, #101d32 100%);
    color: #eaf6ff;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #081321;
    border-right: 1px solid rgba(0, 229, 255, 0.18);
}

section[data-testid="stSidebar"] * {
    color: #d8eaff;
}

/* Main heading */
.neon-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: 1px;
    margin-bottom: 5px;
}

.neon-subtitle {
    color: #8da9c5;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Hero section */
.hero-card {
    background: linear-gradient(110deg, #102944, #102039, #102b43);
    border: 1px solid rgba(0, 229, 255, 0.45);
    border-radius: 18px;
    padding: 30px;
    margin: 15px 0 25px 0;
    box-shadow: 0 0 22px rgba(0, 229, 255, 0.10);
}

.hero-tag {
    color: #00e5ff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero-heading {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    margin: 12px 0;
}

.hero-description {
    color: #b1c8df;
    font-size: 15px;
    line-height: 1.7;
}

/* KPI cards */
.kpi-card {
    background: linear-gradient(145deg, #12263e, #0c1b2e);
    border: 1px solid rgba(0, 229, 255, 0.25);
    border-radius: 15px;
    padding: 22px 18px;
    min-height: 130px;
    box-shadow: 0 5px 20px rgba(0, 0, 0, 0.20);
}

.kpi-label {
    color: #8da9c5;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #00e5ff;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.kpi-note {
    color: #6f91ae;
    font-size: 11px;
    margin-top: 5px;
}

/* Content cards */
.neon-card {
    background: #102039;
    border: 1px solid rgba(0, 229, 255, 0.20);
    border-radius: 16px;
    padding: 24px;
    min-height: 205px;
    margin-bottom: 15px;
}

.card-heading {
    color: #00e5ff;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 15px;
}

.card-text {
    color: #b6c9dc;
    font-size: 14px;
    line-height: 1.8;
}

/* Model badge */
.model-badge {
    display: inline-block;
    background: rgba(0, 229, 255, 0.10);
    color: #00e5ff;
    border: 1px solid rgba(0, 229, 255, 0.4);
    border-radius: 20px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 700;
}

/* Distribution */
.distribution-card {
    background: #102039;
    border: 1px solid rgba(0, 229, 255, 0.20);
    border-radius: 16px;
    padding: 24px;
    margin-top: 10px;
}

.dist-label {
    color: #d8eaff;
    font-size: 14px;
    font-weight: 600;
    margin: 18px 0 8px 0;
}

.dist-track {
    height: 13px;
    width: 100%;
    background: #263a52;
    border-radius: 20px;
    overflow: hidden;
}

.dist-fill-neutral {
    height: 100%;
    width: 56.55%;
    background: linear-gradient(90deg, #008fb3, #00e5ff);
    border-radius: 20px;
    box-shadow: 0 0 12px rgba(0, 229, 255, 0.5);
}

.dist-fill-satisfied {
    height: 100%;
    width: 43.45%;
    background: linear-gradient(90deg, #6557df, #b38cff);
    border-radius: 20px;
    box-shadow: 0 0 12px rgba(155, 119, 255, 0.4);
}

.dist-percentage {
    color: #ffffff;
    font-size: 13px;
    float: right;
}

.footer-text {
    text-align: center;
    color: #617e9b;
    font-size: 12px;
    padding: 25px 0 5px 0;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #008fb3, #00d9f5);
    color: #061421;
    border: none;
    border-radius: 9px;
    font-weight: 700;
}

.stButton > button:hover {
    box-shadow: 0 0 15px rgba(0, 229, 255, 0.5);
    border: none;
    color: #061421;
}

/* Responsive */
@media (max-width: 768px) {
    .neon-title {
        font-size: 27px;
    }

    .hero-heading {
        font-size: 23px;
    }

    .kpi-value {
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



if page == "🏠 Dashboard":

    # ================= HEADER =================

    st.markdown("""
    <div class="neon-title">
        ✈ AIRLINE INTELLIGENCE
    </div>
    <div class="neon-subtitle">
        AI-POWERED PASSENGER EXPERIENCE ANALYTICS PLATFORM
    </div>
    """, unsafe_allow_html=True)


    # ================= HERO SECTION =================

    st.markdown("""
    <div class="hero-card">
        <div class="hero-tag">WELCOME TO THE FUTURE OF AVIATION</div>

        <div class="hero-heading">
            Passenger Satisfaction Analytics
        </div>

        <div class="hero-description">
            Explore passenger experience insights and predict customer
            satisfaction using an intelligent Machine Learning model.
            Transform airline data into meaningful decisions with AI.
        </div>
    </div>
    """, unsafe_allow_html=True)


    # ================= KPI CARDS =================

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">TOTAL PASSENGERS</div>
            <div class="kpi-value">129,880</div>
            <div class="kpi-note">Dataset records analyzed</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">INPUT FEATURES</div>
            <div class="kpi-value">23</div>
            <div class="kpi-note">Passenger-related variables</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">ML APPROACH</div>
            <div class="kpi-value">AI</div>
            <div class="kpi-note">Binary Classification</div>
        </div>
        """, unsafe_allow_html=True)


    st.markdown("<br>", unsafe_allow_html=True)


    # ================= INFORMATION CARDS =================

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="neon-card">
            <div class="card-heading">🚀 About This Project</div>

            <div class="card-text">
                This project analyzes airline passenger experiences
                and predicts whether a passenger is satisfied or
                neutral/dissatisfied.

                <br><br>

                The application uses passenger travel details,
                service ratings and flight information to generate
                predictions.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="neon-card">
            <div class="card-heading">🧠 Intelligence Engine</div>

            <div class="model-badge">XGBOOST CLASSIFIER</div>

            <br><br>

            <div class="card-text">
                An advanced gradient boosting algorithm is used
                to identify patterns in passenger data and
                predict satisfaction categories.

                <br><br>

                <b style="color:#00e5ff;">Objective:</b>
                Support data-driven airline service improvements.
            </div>
        </div>
        """, unsafe_allow_html=True)


    # ================= HOW TO USE =================

    st.markdown("""
    <div class="neon-card">
        <div class="card-heading">⚡ Explore the Platform</div>

        <div class="card-text">
            <b style="color:#00e5ff;">01 — Dashboard:</b>
            Explore the project overview and passenger distribution.
            <br><br>

            <b style="color:#00e5ff;">02 — Prediction:</b>
            Enter passenger details and generate a satisfaction prediction.
            <br><br>

            <b style="color:#00e5ff;">03 — Insights:</b>
            Understand passenger satisfaction patterns and model outcomes.
        </div>
    </div>
    """, unsafe_allow_html=True)


    # ================= SATISFACTION DISTRIBUTION =================

    st.markdown("""
    <div class="distribution-card">
        <div class="card-heading">
            📊 Passenger Satisfaction Distribution
        </div>

        <div class="card-text">
            Overall distribution of satisfaction categories in the dataset.
        </div>

        <div class="dist-label">
            Neutral or Dissatisfied
            <span class="dist-percentage">56.55% | 73,452</span>
        </div>

        <div class="dist-track">
            <div class="dist-fill-neutral"></div>
        </div>

        <div class="dist-label">
            Satisfied
            <span class="dist-percentage">43.45% | 56,428</span>
        </div>

        <div class="dist-track">
            <div class="dist-fill-satisfied"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


    # ================= FOOTER =================

    st.markdown("""
    <div class="footer-text">
        AIRLINE INTELLIGENCE PLATFORM | POWERED BY MACHINE LEARNING
    </div>
    """, unsafe_allow_html=True)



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
