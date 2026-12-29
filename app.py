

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

/* Dashboard Header */
.dashboard-header {
    background: linear-gradient(120deg, #14283F, #183C56, #12616D);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #28758A;
    margin-bottom: 20px;
}

.header-tag {
    color: #51E3D1;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

.dashboard-header h1 {
    color: #FFFFFF !important;
    font-size: 35px;
    font-weight: 800;
    margin: 12px 0;
}

.dashboard-header p {
    color: #B8D4E3;
    font-size: 15px;
}

/* KPI Cards */
.kpi-card {
    padding: 22px;
    border-radius: 16px;
    min-height: 165px;
    transition: 0.3s ease;
}

.kpi-card:hover {
    transform: translateY(-5px);
}

.kpi-card p {
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1.5px;
    color: #C2D4E2;
}

.kpi-card h2 {
    color: #FFFFFF !important;
    font-size: 27px;
    margin: 8px 0;
}

.kpi-card span {
    color: #B8CBD9;
    font-size: 12px;
}

.kpi-icon {
    font-size: 25px;
    color: #FFFFFF;
    margin-bottom: 8px;
}

.cyan {
    background: linear-gradient(135deg, #13556B, #087F91);
    border: 1px solid #35B6C8;
}

.purple {
    background: linear-gradient(135deg, #42366C, #6550A2);
    border: 1px solid #9986D4;
}

.orange {
    background: linear-gradient(135deg, #70452E, #A75E37);
    border: 1px solid #D58C61;
}

/* Welcome Card */
.welcome-card {
    background: linear-gradient(135deg, #192D46, #203D58);
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #365C78;
    min-height: 310px;
}

.welcome-label {
    color: #51E3D1;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 2px;
}

.welcome-card h2 {
    color: #FFFFFF !important;
    font-size: 25px;
}

.welcome-card p,
.welcome-card li {
    color: #C7D8E7;
    font-size: 14px;
    line-height: 1.8;
}

.welcome-card h4 {
    color: #51E3D1 !important;
}

/* Model Card */
.model-card {
    background: linear-gradient(145deg, #253452, #342D58);
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #655D94;
    min-height: 310px;
    text-align: center;
}

.model-icon {
    color: #C6B5FF;
    font-size: 38px;
}

.model-card p {
    color: #C4C4E3;
    font-size: 13px;
}

.model-card h2 {
    color: #D6C8FF !important;
    font-size: 32px;
}

.model-card h4 {
    color: #FFFFFF !important;
}

.model-line {
    height: 2px;
    background: linear-gradient(90deg, transparent, #A997F5, transparent);
    margin: 15px 0;
}

.model-status {
    color: #62E5BD;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1px;
}

/* Distribution Heading */
.distribution-heading {
    padding: 12px 0;
}

.distribution-heading span {
    color: #51E3D1;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: bold;
}

.distribution-heading h2 {
    color: #FFFFFF !important;
    font-size: 24px;
}

.distribution-heading p {
    color: #B8C9DC;
    font-size: 14px;
}

/* Distribution Cards */
.distribution-card {
    padding: 20px;
    border-radius: 15px;
    margin: 5px 0;
}

.distribution-card p {
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1px;
}

.distribution-card h2 {
    font-size: 28px;
    margin: 8px 0;
}

.distribution-card span {
    font-size: 13px;
}

.dissatisfied {
    background: linear-gradient(135deg, #563B3F, #71474B);
    border: 1px solid #B97878;
}

.dissatisfied p,
.dissatisfied h2,
.dissatisfied span {
    color: #FFD5D5 !important;
}

.satisfied {
    background: linear-gradient(135deg, #174C45, #216C5C);
    border: 1px solid #49B89A;
}

.satisfied p,
.satisfied h2,
.satisfied span {
    color: #A9F5D8 !important;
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

    # Main heading
    st.markdown("""
        <div class="dashboard-header">
            <div class="header-tag">✈ AIRLINE INTELLIGENCE PLATFORM</div>
            <h1>Passenger Satisfaction Analytics</h1>
            <p>Discover insights. Understand passengers. Predict satisfaction.</p>
        </div>
    """, unsafe_allow_html=True)

    st.write("")

    # KPI Cards
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
            <div class="kpi-card cyan">
                <div class="kpi-icon">✈</div>
                <p>DATASET RECORDS</p>
                <h2>129,880</h2>
                <span>Total passenger observations</span>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
            <div class="kpi-card purple">
                <div class="kpi-icon">◈</div>
                <p>INPUT FEATURES</p>
                <h2>23</h2>
                <span>Passenger and flight attributes</span>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
            <div class="kpi-card orange">
                <div class="kpi-icon">◎</div>
                <p>PROBLEM TYPE</p>
                <h2>Classification</h2>
                <span>Supervised Machine Learning</span>
            </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    # Welcome Section
    left, right = st.columns([1.5, 1])

    with left:
        st.markdown("""
            <div class="welcome-card">
                <span class="welcome-label">WELCOME ABOARD</span>
                <h2>Welcome to Airline AI</h2>
                <p>
                This intelligent application uses a trained
                XGBoost Machine Learning model to predict
                airline passenger satisfaction.
                </p>
                <h4>What can you explore?</h4>
                <ul>
                    <li>Enter passenger information.</li>
                    <li>Explore travel and flight details.</li>
                    <li>Evaluate airline service ratings.</li>
                    <li>Predict passenger satisfaction.</li>
                    <li>View predicted satisfaction probability.</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
            <div class="model-card">
                <div class="model-icon">✦</div>
                <p>POWERED BY</p>
                <h2>XGBoost</h2>
                <div class="model-line"></div>
                <h4>Machine Learning Engine</h4>
                <p>
                Intelligent classification to understand
                passenger experience and satisfaction.
                </p>
                <span class="model-status">● MODEL INTEGRATED</span>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.info(
        "Navigate to Satisfaction Prediction from the sidebar "
        "to analyse an individual passenger."
    )

    st.divider()

    # Satisfaction Distribution
    st.markdown("""
        <div class="distribution-heading">
            <span>DATA INSIGHTS</span>
            <h2>Passenger Satisfaction Distribution</h2>
            <p>Understanding the satisfaction pattern across all passengers.</p>
        </div>
    """, unsafe_allow_html=True)

    satisfaction_data = pd.DataFrame({
        "Satisfaction": [
            "Neutral or Dissatisfied",
            "Satisfied"
        ],
        "Passengers": [73452, 56428]
    })

    # Distribution percentages
    total = satisfaction_data["Passengers"].sum()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            <div class="distribution-card dissatisfied">
                <p>NEUTRAL OR DISSATISFIED</p>
                <h2>73,452</h2>
                <span>56.55% of passengers</span>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="distribution-card satisfied">
                <p>SATISFIED</p>
                <h2>56,428</h2>
                <span>43.45% of passengers</span>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.bar_chart(
        satisfaction_data.set_index("Satisfaction"),
        color="#27D9C2",
        horizontal=True
    )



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
