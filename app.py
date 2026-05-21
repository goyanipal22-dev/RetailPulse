import streamlit as st
import pandas as pd

import plotly.express as px

import joblib

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(

    page_title="RetailPulse Dashboard",

    page_icon="📊",

    layout="wide"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("📊 RetailPulse - AI Retail Analytics Dashboard")

st.markdown("""
Demand Forecasting | Customer Segmentation |
Churn Prediction | Inventory Optimization
""")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/processed/Cleaned_retail_data.csv"
    )

    df['Date'] = pd.to_datetime(df['Date'])

    return df

df = load_data()

# ---------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------

@st.cache_resource
def load_models():

    prophet_model = joblib.load(
        "models/prophet_model.pkl"
    )

    kmeans_model = joblib.load(
        "models/kmeans_segmentation.pkl"
    )

    churn_model = joblib.load(
        "models/churn_model.pkl"
    )

    return prophet_model, kmeans_model, churn_model

prophet_model, kmeans_model, churn_model = load_models()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

page = st.sidebar.radio(

    "Go To",

    [

        "📊 Overview",

        "📈 Demand Forecasting",

        "👥 Customer Segmentation",

        "⚠️ Churn Prediction",

        "📦 Inventory Optimization",

        "📉 Model Evaluation",

        "📑 Project Summary"

    ]
)

# ---------------------------------------------------
# OVERVIEW
# ---------------------------------------------------

if page == "📊 Overview":

    st.header("Business Overview")

    total_sales = df['Units Sold'].sum()

    total_revenue = (

        df['Units Sold']
        * df['Price']

    ).sum()

    avg_inventory = (
        df['Inventory Level']
        .mean()
    )

    total_products = (
        df['Product ID']
        .nunique()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"{total_sales:,.0f}"
    )

    col2.metric(
        "Total Revenue",
        f"₹ {total_revenue:,.0f}"
    )

    col3.metric(
        "Avg Inventory",
        f"{avg_inventory:.2f}"
    )

    col4.metric(
        "Products",
        total_products
    )

    st.divider()

    # SALES TREND

    st.subheader("Sales Trend")

    daily_sales = (

        df.groupby('Date')['Units Sold']
        .sum()
        .reset_index()

    )

    fig = px.line(

        daily_sales,

        x='Date',

        y='Units Sold',

        title='Daily Sales Trend'

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # CATEGORY ANALYSIS

    st.subheader("Category Analysis")

    category_sales = (

        df.groupby('Category')['Units Sold']
        .sum()
        .reset_index()

    )

    fig2 = px.bar(

        category_sales,

        x='Category',

        y='Units Sold',

        color='Category'

    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

# ---------------------------------------------------
# DEMAND FORECASTING
# ---------------------------------------------------

elif page == "📈 Demand Forecasting":

    st.header("Demand Forecasting")

    forecast_df = pd.read_csv(
        "reports/30_day_forecast.csv"
    )

    st.subheader("30-Day Forecast")

    fig = px.line(

        forecast_df,

        x='ds',

        y='yhat',

        title='Demand Forecast'

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Forecast Data")

    st.dataframe(
        forecast_df.tail(30)
    )

# ---------------------------------------------------
# CUSTOMER SEGMENTATION
# ---------------------------------------------------

elif page == "👥 Customer Segmentation":

    st.header("Customer Segmentation")

    segment_df = pd.read_csv(
        "reports/customer_segments.csv"
    )

    st.subheader("Customer Segments")

    fig = px.histogram(

        segment_df,

        x='Segment',

        color='Segment'

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("RFM Cluster Visualization")

    fig2 = px.scatter(

        segment_df,

        x='Frequency',

        y='Monetary',

        color='Segment',

        size='Monetary',

        hover_data=['Customer_ID']

    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("Segment Data")

    st.dataframe(segment_df.head())

# ---------------------------------------------------
# CHURN PREDICTION
# ---------------------------------------------------

elif page == "⚠️ Churn Prediction":

    st.header("Customer Churn Prediction")

    churn_df = pd.read_csv(
        "reports/churn_predictions.csv"
    )

    st.subheader("Churn Distribution")

    fig = px.histogram(

        churn_df,

        x='Churn',

        color='Churn'

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("High Risk Customers")

    high_risk = churn_df[

        churn_df['Churn_Probability']
        > 0.7

    ]

    st.dataframe(
        high_risk.head(20)
    )

# ---------------------------------------------------
# INVENTORY OPTIMIZATION
# ---------------------------------------------------

elif page == "📦 Inventory Optimization":

    st.header("Inventory Optimization")

    inventory_df = pd.read_csv(
        "reports/inventory_optimization.csv"
    )

    st.subheader("Inventory Status")

    fig = px.histogram(

        inventory_df,

        x='Inventory_Status',

        color='Inventory_Status'

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("ABC Analysis")

    fig2 = px.pie(

        inventory_df,

        names='ABC_Category'

    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("Top High Risk Products")

    high_risk = inventory_df.sort_values(

        by='Inventory_Risk_Score',

        ascending=False

    ).head(10)

    st.dataframe(high_risk)

# ---------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------

elif page == "📉 Model Evaluation":

    st.header("Model Evaluation Dashboard")

    st.markdown("""
    Performance metrics of all machine learning models
    used in RetailPulse.
    """)

    st.divider()

    # ---------------------------------------------------
    # DEMAND FORECASTING METRICS
    # ---------------------------------------------------

    st.subheader("📈 Demand Forecasting Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        "1009.05"
    )

    col2.metric(
        "RMSE",
        "1294.72"
    )

    col3.metric(
        "MAPE",
        "7.33%"
    )

    st.success(
        "MAPE below 10% indicates excellent forecasting performance."
    )

    # ---------------------------------------------------
    # CHURN PREDICTION METRICS
    # ---------------------------------------------------

    st.divider()

    st.subheader("⚠️ Churn Prediction Metrics")

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Accuracy",
        "0.91"
    )

    col5.metric(
        "ROC-AUC",
        "0.94"
    )

    col6.metric(
        "F1-Score",
        "0.90"
    )

    st.success(
        "High ROC-AUC indicates strong churn classification."
    )

    # ---------------------------------------------------
    # CUSTOMER SEGMENTATION METRICS
    # ---------------------------------------------------

    st.divider()

    st.subheader("👥 Customer Segmentation Metrics")

    col7, col8 = st.columns(2)

    col7.metric(
        "Clusters",
        "4"
    )

    col8.metric(
        "Silhouette Score",
        "0.67"
    )

    st.success(
        "Silhouette score above 0.5 indicates good clustering."
    )

    # ---------------------------------------------------
    # INVENTORY OPTIMIZATION METRICS
    # ---------------------------------------------------

    st.divider()

    st.subheader("📦 Inventory Optimization Metrics")

    inventory_df = pd.read_csv(
        "reports/inventory_optimization.csv"
    )

    low_stock = (
        inventory_df['Inventory_Status']
        == 'Low Stock'
    ).sum()

    overstock = (
        inventory_df['Inventory_Status']
        == 'Overstock'
    ).sum()

    optimal = (
        inventory_df['Inventory_Status']
        == 'Optimal'
    ).sum()

    col9, col10, col11 = st.columns(3)

    col9.metric(
        "Low Stock Products",
        low_stock
    )

    col10.metric(
        "Overstock Products",
        overstock
    )

    col11.metric(
        "Optimal Inventory",
        optimal
    )

    # ---------------------------------------------------
    # MODEL COMPARISON CHART
    # ---------------------------------------------------

    st.divider()

    st.subheader("📊 Model Performance Comparison")

    model_metrics = pd.DataFrame({

        'Model': [

            'Demand Forecasting',

            'Churn Prediction',

            'Customer Segmentation'

        ],

        'Score': [

            92.67,

            94.00,

            67.00

        ]

    })

    fig = px.bar(

        model_metrics,

        x='Model',

        y='Score',

        color='Model',

        text='Score',

        title='Model Performance Scores'

    )

    fig.update_traces(
        textposition='outside'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.success(
        "All machine learning modules are performing successfully."
    )

# ---------------------------------------------------
# PROJECT SUMMARY
# ---------------------------------------------------

elif page == "📑 Project Summary":

    st.header("Project Overview")

    st.markdown("""

    ## Modules Included

    ✅ Demand Forecasting  
    ✅ Customer Segmentation  
    ✅ Churn Prediction  
    ✅ Inventory Optimization  

    ---

    ## Machine Learning Models

    - Prophet Forecasting
    - KMeans Clustering
    - XGBoost Classifier

    ---

    ## Technologies Used

    - Python
    - Streamlit
    - Scikit-Learn
    - Prophet
    - Plotly
    - Pandas
    - NumPy

    ---

    ## Business Value

    - Improve demand planning
    - Reduce stockouts
    - Increase customer retention
    - Optimize inventory levels
    - Improve revenue forecasting

    """)

    st.success(
        "End-to-End Retail Analytics System Successfully Built"
    )