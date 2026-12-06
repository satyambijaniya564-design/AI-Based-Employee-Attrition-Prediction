
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HR Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)


# ==========================================
# 2. DASHBOARD CUSTOM STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #EAF2F8;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #DCE6F1;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0px 2px 5px rgba(0,0,0,0.05);
}

h1 {
    color: #163A5F;
    font-weight: bold;
}

h2, h3 {
    color: #245B85;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).parent

DATA_PATH = BASE_DIR / "data" / "employee_attrition.csv"

dataset = pd.read_csv(DATA_PATH)

employee_data = dataset.copy()

# Load Trained ML Model

MODEL_PATH = BASE_DIR / "best_attrition_model.pkl"

model = joblib.load(MODEL_PATH)


# ==========================================
# 4. SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dashboard Filters")

departments = st.sidebar.multiselect(
    "Select Department",
    dataset["Department"].unique(),
    default=dataset["Department"].unique()
)

genders = st.sidebar.multiselect(
    "Select Gender",
    dataset["Gender"].unique(),
    default=dataset["Gender"].unique()
)

job_roles = st.sidebar.multiselect(
    "Select Job Role",
    dataset["JobRole"].unique(),
    default=dataset["JobRole"].unique()
)


# Apply Filters

dataset = dataset[
    (dataset["Department"].isin(departments)) &
    (dataset["Gender"].isin(genders)) &
    (dataset["JobRole"].isin(job_roles))
]


# ==========================================
# 5. DASHBOARD TITLE
# ==========================================

st.title("HR Analytics Dashboard")

st.write("Employee Attrition Analysis")


# ==========================================
# 6. CALCULATE KPI VALUES
# ==========================================

total_employees = len(dataset)

attrition_count = (dataset["Attrition"] == "Yes").sum()

active_employees = (dataset["Attrition"] == "No").sum()

if total_employees > 0:

    attrition_rate = (
        attrition_count / total_employees
    ) * 100

    average_age = dataset["Age"].mean()

else:

    attrition_rate = 0

    average_age = 0


# ==========================================
# 7. DISPLAY KPI CARDS
# ==========================================

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Employees", total_employees)

col2.metric("Active Employees", active_employees)

col3.metric("Total Attrition", attrition_count)

col4.metric("Attrition Rate", f"{attrition_rate:.2f}%")

col5.metric("Average Age", f"{average_age:.0f}")


# ==========================================
# 8. DEPARTMENT AND GENDER ANALYSIS
# ==========================================

st.subheader("Employee Attrition Analysis")

department_data = dataset[
    dataset["Attrition"] == "Yes"
]

gender_data = dataset[
    dataset["Attrition"] == "Yes"
]


# Department Count

department_count = (
    department_data.groupby("Department")
    .size()
    .reset_index(name="Employees Left")
)


# Gender Count

gender_count = (
    gender_data.groupby("Gender")
    .size()
    .reset_index(name="Employees Left")
)


# Create Two Columns

col1, col2 = st.columns(2)


# Department Chart

with col1:

    if not department_count.empty:

        fig = px.pie(
            department_count,
            names="Department",
            values="Employees Left",
            title="Attrition by Department",
            hole=0.4
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("No department data available.")


# Gender Chart

with col2:

    if not gender_count.empty:

        fig_gender = px.bar(
            gender_count,
            x="Employees Left",
            y="Gender",
            orientation="h",
            title="Attrition by Gender",
            color="Gender"
        )

        st.plotly_chart(
            fig_gender,
            use_container_width=True
        )

    else:

        st.info("No gender data available.")


# ==========================================
# 9. EMPLOYEE AGE DISTRIBUTION
# ==========================================

st.subheader("Employee Age Analysis")

if not dataset.empty:

    fig_age = px.histogram(
        dataset,
        x="Age",
        nbins=15,
        title="Employee Distribution by Age",
        color_discrete_sequence=["#2786C7"]
    )

    fig_age.update_layout(
        xaxis_title="Employee Age",
        yaxis_title="Number of Employees"
    )

    st.plotly_chart(
        fig_age,
        use_container_width=True
    )

else:

    st.info("No employee data available.")


# ==========================================
# 10. JOB SATISFACTION ANALYSIS
# ==========================================

st.subheader("Job Satisfaction Analysis")

satisfaction_data = dataset[
    dataset["Attrition"] == "Yes"
]

satisfaction_pivot = satisfaction_data.pivot_table(
    index="JobRole",
    columns="JobSatisfaction",
    values="Attrition",
    aggfunc="count",
    fill_value=0
)

if not satisfaction_pivot.empty:

    fig_satisfaction = px.imshow(
        satisfaction_pivot,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Job Satisfaction by Job Role"
    )

    fig_satisfaction.update_layout(
        xaxis_title="Job Satisfaction Rating",
        yaxis_title="Job Role"
    )

    st.plotly_chart(
        fig_satisfaction,
        use_container_width=True
    )

else:

    st.info("No job satisfaction data available.")


# ==========================================
# 11. EDUCATION FIELD ANALYSIS
# ==========================================

st.subheader("Education Field Analysis")

education_data = dataset[
    dataset["Attrition"] == "Yes"
]

education_count = (
    education_data.groupby("EducationField")
    .size()
    .reset_index(name="Employees Left")
    .sort_values(
        "Employees Left",
        ascending=True
    )
)

if not education_count.empty:

    fig_education = px.bar(
        education_count,
        x="Employees Left",
        y="EducationField",
        orientation="h",
        title="Attrition by Education Field",
        color="Employees Left",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(
        fig_education,
        use_container_width=True
    )

else:

    st.info("No education field data available.")


# ==========================================
# 12. DOWNLOAD FILTERED EMPLOYEE DATA
# ==========================================

st.subheader("Download Employee Data")

csv_data = dataset.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download CSV",
    data=csv_data,
    file_name="employee_attrition_report.csv",
    mime="text/csv"
)


# PART 10: EMPLOYEE ATTRITION PREDICTION

st.divider()

st.header("Predict Employee Attrition")

st.write(
    "Enter employee details to predict whether "
    "the employee is likely to leave the company."
)

# Get the exact features used during model training
feature_names = model.feature_names_in_

input_data = {}

# Create a form
with st.form("attrition_prediction_form"):

    st.subheader("Employee Information")

    columns = st.columns(2)

    for index, column_name in enumerate(feature_names):

        with columns[index % 2]:

            # Check whether the feature is numerical
            if pd.api.types.is_numeric_dtype(
                employee_data[column_name]
            ):

                minimum = float(employee_data[column_name].min())
                maximum = float(employee_data[column_name].max())
                default = float(employee_data[column_name].median())

                # Integer input
                if pd.api.types.is_integer_dtype(
                    employee_data[column_name]
                ):

                    input_data[column_name] = st.number_input(
                        column_name,
                        min_value=int(minimum),
                        max_value=int(maximum),
                        value=int(default),
                        step=1
                    )

                # Decimal input
                else:

                    input_data[column_name] = st.number_input(
                        column_name,
                        min_value=minimum,
                        max_value=maximum,
                        value=default
                    )

            # Categorical input
            else:

                options = sorted(
                    employee_data[column_name]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                input_data[column_name] = st.selectbox(
                    column_name,
                    options
                )

    submit_button = st.form_submit_button(
        "Predict Employee Attrition"
    )


# Make prediction after form submission

if submit_button:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    classes = list(model.classes_)

    yes_probability = probabilities[classes.index("Yes")]

    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.error("Employee is predicted to leave.")
    else:
        st.success("Employee is predicted to stay.")

    # Display probability
    st.metric(
        "Estimated Attrition Probability",
        f"{yes_probability:.2%}"
    )

    # Display probability bar
    st.progress(float(yes_probability))

    st.caption(
        "This bar represents the model's estimated "
        "probability that the employee will leave."
    )


# ==========================================
# FEATURE IMPORTANCE ANALYSIS
# ==========================================

st.markdown("---")
st.header("Feature Importance Analysis")

# Load feature importance data
feature_importance = pd.read_csv("feature_importance.csv")

# Select top 15 features
top_features = feature_importance.head(15)

# Create bar chart
fig = px.bar(
    top_features.sort_values("Importance"),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 15 Important Features",
    color="Importance",
    color_continuous_scale="Blues"
)

fig.update_layout(
    yaxis_title="Features",
    xaxis_title="Importance",
    height=600
)

st.plotly_chart(fig, width="stretch")
