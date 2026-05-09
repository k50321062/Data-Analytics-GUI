import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Smart Travel Analytics System",
    page_icon="✈️",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f4f6f9;
}
.title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    color: #0e4d92;
    margin-top: 10px;
}
.subtitle {
    text-align: center;
    font-size: 20px;
    color: gray;
    margin-bottom: 30px;
}
.card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}
.metric-box {
    background: linear-gradient(135deg, #1f77b4, #4facfe);
    padding: 25px;
    border-radius: 15px;
    color: white;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
}
.footer {
    text-align: center;
    color: gray;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">✈️ Smart Travel Analytics & Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your AI-Powered Travel Assistant</div>',
    unsafe_allow_html=True
)

DATASET_PATH = "Travel_trip_dataset_orange.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATASET_PATH)

try:
    df = load_data()
except:
    st.error("Dataset file not found.")
    st.stop()

remove_cols = ['Trip_ID']

existing_remove_cols = [
    col for col in remove_cols if col in df.columns
]

df_model = df.drop(columns=existing_remove_cols)

TARGET = 'Transportation_cost'

X = df_model.drop(columns=[TARGET])
y = df_model[TARGET]

categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(exclude=['object']).columns.tolist()

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median'))
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)

average_transport_cost = df['Transportation_cost'].mean()
maximum_transport_cost = df['Transportation_cost'].max()
minimum_transport_cost = df['Transportation_cost'].min()

popular_destination = df['Destination'].mode()[0]
popular_transport = df['Transportation_type'].mode()[0]
popular_accommodation = df['Accommodation_type'].mode()[0]

menu = st.sidebar.radio(
    "📌 Navigation Menu",
    [
        "🏠 Home",
        "📊 Analytics Dashboard",
        "🤖 Cost Estimator",
        "🌍 Travel Insights",
        "📈 Cost Analysis",
        "🗺️ Destination Explorer"
    ]
)

st.sidebar.header("✈️ Enter Trip Details")

trip_duration = st.sidebar.number_input(
    "Duration (days)",
    min_value=1,
    max_value=100,
    value=5
)

trip_distance = st.sidebar.number_input(
    "Distance (km)",
    min_value=1,
    max_value=50000,
    value=500
)

accommodation_cost = st.sidebar.number_input(
    "Accommodation Cost",
    min_value=100,
    max_value=100000,
    value=5000
)

traveller_gender = st.sidebar.selectbox(
    "Traveller Gender",
    sorted(df['Traveller_gender'].dropna().unique())
)

traveller_nationality = st.sidebar.selectbox(
    "Traveller Nationality",
    sorted(df['Traveller_nationality'].dropna().unique())
)

starting_place = st.sidebar.selectbox(
    "Starting Place",
    sorted(df['Starting_place'].dropna().unique())
)

destination = st.sidebar.selectbox(
    "Destination",
    sorted(df['Destination'].dropna().unique())
)

transportation_type = st.sidebar.selectbox(
    "Transportation Type",
    sorted(df['Transportation_type'].dropna().unique())
)

accommodation_type = st.sidebar.selectbox(
    "Accommodation Type",
    sorted(df['Accommodation_type'].dropna().unique())
)

if menu == "🏠 Home":

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🌟 Project Overview")

    st.write("""
    Smart Travel Analytics System helps you estimate transportation
    costs and plan your trips based on real travel data.
    """)

    st.markdown('</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Trips Analyzed", df.shape[0])

    with c2:
        st.metric("Trip Details Captured", df.shape[1])

    with c3:
        st.metric("Unique Destinations", df['Destination'].nunique())

    with c4:
        st.metric("Average Cost", f"₹ {average_transport_cost:,.0f}")

if menu == "📊 Analytics Dashboard":

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📊 Analytics Dashboard")

    st.write("### 📈 Destination Analysis")

    destination_count = df['Destination'].value_counts().head(10)

    st.bar_chart(destination_count)

    st.write("### 🚌 Transportation Analysis")

    transport_count = df['Transportation_type'].value_counts()

    st.bar_chart(transport_count)

    st.write("### 🏨 Accommodation Analysis")

    accommodation_count = df['Accommodation_type'].value_counts()

    st.bar_chart(accommodation_count)

    st.markdown('</div>', unsafe_allow_html=True)

if menu == "🤖 Cost Estimator":

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🤖 Transportation Cost Estimator")

    if st.button("Estimate Transportation Cost"):

        input_df = pd.DataFrame({

            'Traveller_name': ['Sample Traveller'],
            'Start_date': ['2025-01-01'],
            'End_date': ['2025-01-10'],
            'Duration(in days)': [trip_duration],
            'Distance(in km)': [trip_distance],
            'Accommodation _cost': [accommodation_cost],
            'Traveller_gender': [traveller_gender],
            'Traveller_nationality': [traveller_nationality],
            'Starting_place': [starting_place],
            'Destination': [destination],
            'Transportation_type': [transportation_type],
            'Accommodation_type': [accommodation_type]
        })

        prediction = model.predict(input_df)[0]

        st.markdown(f"""
        <div class="metric-box">
        Estimated Transportation Cost <br><br>
        ₹ {prediction:,.2f}
        </div>
        """, unsafe_allow_html=True)

        total_trip_cost = prediction + accommodation_cost

        st.info(
            f"💰 Estimated Total Trip Expense: ₹ {total_trip_cost:,.2f}"
        )

        if prediction < average_transport_cost:
            st.success("✅ Budget Friendly Trip")
        else:
            st.warning("⚠️ High Budget Trip")

        st.write("### 📌 Travel Summary")
        st.write(f"🌍 Destination : {destination}")
        st.write(f"🚌 Transport : {transportation_type}")
        st.write(f"🏨 Accommodation : {accommodation_type}")
        st.write(f"📅 Duration : {trip_duration} Days")

    st.markdown('</div>', unsafe_allow_html=True)

if menu == "🌍 Travel Insights":

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🌍 Travel Insights")

    st.write(f"✅ Popular Destination : {popular_destination}")
    st.write(f"✅ Popular Transportation : {popular_transport}")
    st.write(f"✅ Popular Accommodation : {popular_accommodation}")
    st.write(f"✅ Average Transportation Cost : ₹ {average_transport_cost:,.2f}")
    st.write(f"✅ Maximum Transportation Cost : ₹ {maximum_transport_cost:,.2f}")
    st.write(f"✅ Minimum Transportation Cost : ₹ {minimum_transport_cost:,.2f}")

    st.markdown('</div>', unsafe_allow_html=True)

if menu == "📈 Cost Analysis":

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("📈 Transportation Cost Analysis")

    st.line_chart(df['Transportation_cost'].head(100))

    st.write("### 🚗 Cost by Transportation Type")

    avg_cost_transport = df.groupby(
        'Transportation_type'
    )['Transportation_cost'].mean()

    st.bar_chart(avg_cost_transport)

    st.markdown('</div>', unsafe_allow_html=True)



if menu == "🗺️ Destination Explorer":

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🗺️ Destination Explorer")

    selected_destination = st.selectbox(
        "Choose Destination",
        sorted(df['Destination'].unique())
    )

    filtered_df = df[
        df['Destination'] == selected_destination
    ]

    st.write("### 📂 Destination Records")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.write("### 🚗 Transportation Usage")

    transport_usage = filtered_df[
        'Transportation_type'
    ].value_counts()

    st.bar_chart(transport_usage)

    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)

st.subheader("📂 Recent Travel Records")

st.dataframe(df.head(10), use_container_width=True)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
<div class="footer">
Smart Travel Analytics System
</div>
""", unsafe_allow_html=True)