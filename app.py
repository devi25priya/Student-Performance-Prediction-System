
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Title
st.title("🎓 Student Performance Prediction System")
st.write("Analyze student academic information and predict potential performance.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")

df = load_data()

# Features and target
X = df.drop("Final_Score", axis=1)
y = df["Final_Score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions for model evaluation
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Sidebar
st.sidebar.header("Student Information")

study_hours = st.sidebar.slider("Daily Study Hours", 0, 12, 5)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 75)
previous_score = st.sidebar.slider("Previous Score", 0, 100, 60)
sleep_hours = st.sidebar.slider("Sleep Hours", 0, 12, 7)
assignments = st.sidebar.slider("Assignments Completed", 0, 10, 7)

# Dashboard metrics
st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Average Score", f"{df['Final_Score'].mean():.2f}")
col3.metric("Highest Score", f"{df['Final_Score'].max():.0f}")

# Prediction
st.subheader("Student Performance Prediction")

if st.button("Predict Performance"):

    new_student = pd.DataFrame([{
        "Study_Hours": study_hours,
        "Attendance": attendance,
        "Previous_Score": previous_score,
        "Sleep_Hours": sleep_hours,
        "Assignments_Completed": assignments
    }])

    prediction = model.predict(new_student)[0]
    prediction = np.clip(prediction, 0, 100)

    st.success(f"Predicted Academic Score: {prediction:.2f} / 100")

    if prediction >= 75:
        st.info("Predicted performance category: High")
    elif prediction >= 50:
        st.info("Predicted performance category: Moderate")
    else:
        st.warning("Predicted performance category: Needs Improvement")

# Dataset
st.subheader("Student Dataset")
st.dataframe(df, use_container_width=True)

# Score distribution
st.subheader("Student Score Distribution")

fig, ax = plt.subplots()
ax.hist(df["Final_Score"], bins=8, edgecolor="black")
ax.set_xlabel("Final Score")
ax.set_ylabel("Number of Students")
ax.set_title("Distribution of Student Scores")
st.pyplot(fig)

# Feature importance
st.subheader("Factors Affecting Prediction")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

fig2, ax2 = plt.subplots()
ax2.barh(importance["Feature"], importance["Importance"])
ax2.set_xlabel("Importance")
ax2.set_title("Feature Importance")
ax2.invert_yaxis()
st.pyplot(fig2)

# Model evaluation
st.subheader("Model Evaluation")

col1, col2 = st.columns(2)
col1.metric("Mean Absolute Error", f"{mae:.2f}")
col2.metric("R² Score", f"{r2:.2f}")

st.caption(
    "Educational demonstration using a small synthetic sample dataset. "
    "Predictions are estimates, not actual academic assessments."
)