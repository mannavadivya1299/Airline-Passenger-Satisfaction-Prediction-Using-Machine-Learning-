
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

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Airline Passenger Satisfaction Model.pkl"

print("Model path:", MODEL_PATH)
print("File exists:", MODEL_PATH.exists())

saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
threshold = saved_artifact["threshold"]


# ---------------- NAVIGATION FUNCTION ----------------

def open_prediction_page():
    st.session_state["navigation"] = "🔍 Predict Satisfaction"


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
    color: #1e293b;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #102a43;
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Headings */
.dash-title {
    font-size: 34px;
    font-weight: 800;
    color: #12304a;
}

.dash-subtitle {
    font-size: 15px;
    color: #718096;
    margin-bottom: 25px;
}

/* Hero */
.hero {
    background: linear-gradient(110deg, #123b5d, #1976a5);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin: 20px 0;
}

.hero h2 {
    color: white;
    font-size: 27px;
}

.hero p {
    color: #e3f2fd;
    line-height: 1.7;
}

/* KPI */
.kpi {
    background: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #e3eaf2;
    box-shadow: 0 3px 12px rgba(20,50,80,0.05);
}

.kpi-label {
    color: #718096;
    font-size: 13px;
}

.kpi-value {
    color: #1676a8;
    font-size: 28px;
    font-weight: 800;
    margin-top: 10px;
}

/* Information cards */
.info-card {
    background: white;
    padding: 24px;
    border-radius: 12px;
    border: 1px solid #e3eaf2;
    min-height: 190px;
    margin-top: 20px;
}

.info-card h3 {
    color: #1676a8;
    font-size: 19px;
}

.info-card p {
    color: #64748b;
    line-height: 1.8;
    font-size: 14px;
}

/* Section */
.section-heading {
    color: #12304a;
    font-size: 22px;
    font-weight: 700;
    margin: 25px 0 12px;
}

/* Footer */
.dash-footer {
    text-align: center;
    color: #94a3b8;
    font-size: 12px;
    padding: 25px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e3eaf2;
    border-radius: 12px;
    padding: 18px;
}

div[data-testid="stMetricValue"] {
    color: #1676a8 !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: #1676a8;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #125b82;
    color: white;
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
        ],
        key="navigation"
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** XGBoost")
    st.write("**Threshold:**", round(threshold, 3))

    st.divider()

    st.caption("Airline Passenger Satisfaction Prediction")


# ---------------- DASHBOARD ----------------

if page == "🏠 Dashboard":

    # Header
    st.markdown("""
    <div class="dash-title">✈ Airline Analytics Dashboard</div>
    <div class="dash-subtitle">
        Passenger Satisfaction Prediction & Analytics
    </div>
    """, unsafe_allow_html=True)

    # Welcome section
    st.markdown("""
    <div class="hero">
        <h2>Welcome to Airline Intelligence</h2>
        <p>
            Understand passenger experiences, analyze airline
            service quality and predict passenger satisfaction
            using Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="kpi">
            <div class="kpi-label">TOTAL PASSENGERS</div>
            <div class="kpi-value">129,880</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="kpi">
            <div class="kpi-label">INPUT FEATURES</div>
            <div class="kpi-value">23</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="kpi">
            <div class="kpi-label">ML ALGORITHM</div>
            <div class="kpi-value">XGBoost</div>
        </div>
        """, unsafe_allow_html=True)

    # Project information
    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>About the Project</h3>
            <p>
                This project predicts airline passenger satisfaction
                based on passenger demographics, flight information
                and airline service ratings.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>Machine Learning Model</h3>
            <p>
                An XGBoost classification model identifies patterns
                in passenger data and predicts whether a passenger
                is satisfied or neutral/dissatisfied.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- PREDICTION NAVIGATION LINK ----------------

    st.markdown("""
    <div style="
        background: linear-gradient(100deg, #e8f4ff, #f0edff);
        padding: 22px;
        border-radius: 12px;
        margin-top: 25px;
        margin-bottom: 20px;
        border: 1px solid #cbdfff;
    ">
        <h3 style="color: #2455a4;">
            Ready to Predict Passenger Satisfaction?
        </h3>
        <p style="color: #52647a;">
            Enter passenger details and discover the predicted
            satisfaction category using our XGBoost model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.button(
        "🔗 Click Here to Predict Satisfaction",
        key="dashboard_predict",
        use_container_width=True,
        on_click=open_prediction_page
    )

    # ---------------- SATISFACTION DISTRIBUTION ----------------

    st.markdown(
        '<div class="section-heading">Passenger Satisfaction Distribution</div>',
        unsafe_allow_html=True
    )

    satisfaction_data = pd.DataFrame({
        "Satisfaction": [
            "Neutral or Dissatisfied",
            "Satisfied"
        ],
        "Passengers": [73452, 56428]
    })

    col1, col2 = st.columns([1.5, 1])

    with col1:
        st.bar_chart(
            satisfaction_data.set_index("Satisfaction"),
            color="#2584b8"
        )

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>Dataset Summary</h3>
            <p>
                <b>Neutral or Dissatisfied:</b> 73,452<br><br>
                <b>Satisfied:</b> 56,428<br><br>
                <b>Total:</b> 129,880
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div class="dash-footer">
        Airline Passenger Satisfaction Prediction | Machine Learning Project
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
