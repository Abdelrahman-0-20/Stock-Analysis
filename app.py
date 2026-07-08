import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from io import BytesIO
import base64

# 
# Page configuration
# 
st.set_page_config(page_title="Crypto Analysis Suite", layout="wide")

# 
# Helper functions
# 
@st.cache_data
def load_data(uploaded_file):
    """Load and preprocess the uploaded CSV file."""
    df = pd.read_csv('data.csv')
    # Ensure proper datetime parsing
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    # Drop rows with missing timestamps if any
    df = df.dropna(subset=['timestamp'])
    return df

def create_download_link(df, filename="data.csv"):
    """Generate a downloadable CSV link."""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download CSV File</a>'
    return href

# 
# Sidebar Navigation
# 
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Select Section",
                            [" Case Study",
                             " EDA & Visualization",
                             " 3D Explorer",
                             " Data Download",
                             " Machine Learning"])

# 
# Data loading (common to all sections)
# 
st.sidebar.header("Data Source")
uploaded_file = st.sidebar.file_uploader("Upload your crypto CSV", type=["csv"])

if uploaded_file is None:
    st.info(" Please upload a CSV file to get started (sample structure shown in the sidebar).")
    st.sidebar.markdown("""
    **Expected columns:**  
    `open, high, low, close, volume, marketCap, timestamp, crypto_name, date`
    """)
    st.stop()

df = load_data(uploaded_file)
# Sort data by crypto and time
df = df.sort_values(['crypto_name', 'timestamp']).reset_index(drop=True)

# 
# 1. Case Study
# 
if app_mode == " Case Study":
    st.title(" Cryptocurrency Price Analysis – Case Study")
    st.markdown("""
    ### Background
    Cryptocurrencies have evolved from a niche digital asset to a mainstream financial instrument.
    Understanding their price movements, volatility, and interrelationships is critical for investors,
    traders, and researchers.

    ### Objectives
    - **Exploratory Data Analysis (EDA):** Identify trends, seasonality, and anomalies in historical data.
    - **Visualization:** Communicate complex patterns using interactive plots.
    - **3D Exploration:** Reveal hidden structures in multivariate price data.
    - **Machine Learning:** Build simple predictive models for short‑term price forecasting.

    ### Data Overview
    The dataset consists of daily OHLCV (Open, High, Low, Close, Volume) and market cap for multiple
    cryptocurrencies (e.g., Bitcoin, Litecoin). Each record includes a timestamp and the cryptocurrency name.

    ### Key Questions
    - How do returns and volatility differ between assets?
    - Are there clusters of similar price behaviour?
    - Can we predict tomorrow’s closing price using today’s information?
    """)

# 
# 2. EDA & Visualization
# 
elif app_mode == " EDA & Visualization":
    st.title(" Exploratory Data Analysis & Visualization")

    crypto_list = df['crypto_name'].unique()
    selected_crypto = st.multiselect("Select cryptocurrencies", crypto_list, default=crypto_list[:2])

    if selected_crypto:
        eda_df = df[df['crypto_name'].isin(selected_crypto)]

        #  Summary statistics 
        st.subheader("Summary Statistics")
        st.dataframe(eda_df.describe())

        #  Time series of Close price 
        st.subheader("Close Price Over Time")
        fig = px.line(eda_df, x='timestamp', y='close', color='crypto_name',
                      title="Daily Close Price", labels={'close': 'Price (USD)'})
        st.plotly_chart(fig, use_container_width=True)

        #  Distribution of Daily Returns 
        st.subheader("Distribution of Daily Returns")
        # Calculate daily returns within each crypto group
        returns_list = []
        for crypto, group in eda_df.groupby('crypto_name'):
            group = group.sort_values('timestamp')
            group['daily_return'] = group['close'].pct_change() * 100
            returns_list.append(group[['timestamp', 'crypto_name', 'daily_return']])
        returns_df = pd.concat(returns_list).dropna()
        fig = px.histogram(returns_df, x='daily_return', color='crypto_name',
                           nbins=50, marginal='box', opacity=0.6,
                           title="Daily Returns (%) Distribution")
        st.plotly_chart(fig, use_container_width=True)

        #  Correlation matrix of numeric columns 
        st.subheader("Correlation Matrix")
        num_cols = ['open', 'high', 'low', 'close', 'volume', 'marketCap']
        corr_df = eda_df[num_cols].corr()
        fig = px.imshow(corr_df, text_auto=True, aspect="auto",
                        title="Feature Correlations", color_continuous_scale='RdBu_r')
        st.plotly_chart(fig, use_container_width=True)

        #  Market Cap vs Volume 
        st.subheader("Market Cap vs Volume")
        fig = px.scatter(eda_df, x='marketCap', y='volume', color='crypto_name',
                         size='close', hover_data=['timestamp'],
                         title="Market Cap vs Volume (size = Close Price)")
        st.plotly_chart(fig, use_container_width=True)

# 
# 3. 3D Explorer
# 
elif app_mode == " 3D Explorer":
    st.title(" 3D Data Explorer")

    # Select numeric features for axes
    numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'marketCap']
    col1, col2, col3 = st.columns(3)
    with col1:
        x_axis = st.selectbox("X axis", numeric_cols, index=0)
    with col2:
        y_axis = st.selectbox("Y axis", numeric_cols, index=3)
    with col3:
        z_axis = st.selectbox("Z axis", numeric_cols, index=5)

    color_by = st.selectbox("Color by", ['crypto_name'] + numeric_cols)
    use_pca = st.checkbox("Use PCA to reduce dimensions (3 components)", False)

    if use_pca:
        st.markdown("**PCA on selected features**")
        features = st.multiselect("Features for PCA", numeric_cols, default=numeric_cols)
        if features:
            X = df[features].dropna()
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            pca = PCA(n_components=3)
            components = pca.fit_transform(X_scaled)
            pca_df = pd.DataFrame(components, columns=['PC1', 'PC2', 'PC3'])
            pca_df['crypto_name'] = df.loc[X.index, 'crypto_name'].values
            pca_df['timestamp'] = df.loc[X.index, 'timestamp'].values
            fig = px.scatter_3d(pca_df, x='PC1', y='PC2', z='PC3',
                                color='crypto_name' if color_by == 'crypto_name' else None,
                                hover_data=['timestamp'],
                                title="3D PCA Projection")
            st.plotly_chart(fig, use_container_width=True)
    else:
        # Standard 3D scatter
        fig = px.scatter_3d(df, x=x_axis, y=y_axis, z=z_axis,
                            color=color_by,
                            hover_data=['timestamp', 'crypto_name'],
                            title=f"3D Scatter: {x_axis} vs {y_axis} vs {z_axis}")
        st.plotly_chart(fig, use_container_width=True)

# 
# 4. Data Download
# 
elif app_mode == " Data Download":
    st.title(" Download Filtered Data")

    st.markdown("Filter the dataset and download it as a CSV file.")

    # Filter options
    crypto_choice = st.multiselect("Select cryptocurrencies", df['crypto_name'].unique(),
                                   default=df['crypto_name'].unique())
    date_min = df['timestamp'].min().date()
    date_max = df['timestamp'].max().date()
    start_date, end_date = st.date_input("Select date range",
                                         [date_min, date_max],
                                         min_value=date_min,
                                         max_value=date_max)

    if crypto_choice:
        filtered = df[(df['crypto_name'].isin(crypto_choice)) &
                      (df['timestamp'].dt.date >= start_date) &
                      (df['timestamp'].dt.date <= end_date)]
    else:
        filtered = df

    st.write(f"**Rows selected:** {len(filtered)}")
    st.dataframe(filtered.head(100))

    # Download button
    if not filtered.empty:
        csv_data = filtered.to_csv(index=False)
        st.download_button(
            label="Download filtered data as CSV",
            data=csv_data,
            file_name="filtered_crypto_data.csv",
            mime="text/csv"
        )
    else:
        st.warning("No data matches your filters.")

# 
# 5. Machine Learning
# 
elif app_mode == " Machine Learning":
    st.title(" Machine Learning – Price Prediction")

    st.markdown("""
    Build a simple model to predict **tomorrow's closing price** using today's features.
    The model is trained on a single cryptocurrency at a time.
    """)

    # Choose cryptocurrency
    crypto_choice = st.selectbox("Select cryptocurrency", df['crypto_name'].unique())
    crypto_df = df[df['crypto_name'] == crypto_choice].sort_values('timestamp').copy()

    if len(crypto_df) < 30:
        st.error("Not enough data for this cryptocurrency (minimum 30 rows).")
        st.stop()

    # Feature engineering: create target = next day's close
    crypto_df['target'] = crypto_df['close'].shift(-1)
    crypto_df = crypto_df.dropna(subset=['target'])

    # Choose features
    available_features = ['open', 'high', 'low', 'close', 'volume', 'marketCap']
    features = st.multiselect("Select features", available_features,
                              default=['open', 'high', 'low', 'close', 'volume'])
    if not features:
        st.warning("Please select at least one feature.")
        st.stop()

    X = crypto_df[features]
    y = crypto_df['target']

    # Train/test split
    test_size = st.slider("Test set size (%)", 10, 40, 20) / 100
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=False)

    # Model selection
    model_type = st.selectbox("Choose model", ["Linear Regression", "Random Forest"])
    if model_type == "Random Forest":
        n_estimators = st.slider("Number of trees", 50, 300, 100)
        model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    else:
        model = LinearRegression()

    # Train
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", f"${mae:.2f}")
    col2.metric("RMSE", f"${rmse:.2f}")
    col3.metric("R² Score", f"{r2:.4f}")

    # Plot actual vs predicted
    result_df = pd.DataFrame({
        'timestamp': crypto_df.loc[y_test.index, 'timestamp'],
        'Actual': y_test.values,
        'Predicted': y_pred
    }).sort_values('timestamp')

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=result_df['timestamp'], y=result_df['Actual'],
                             mode='lines+markers', name='Actual'))
    fig.add_trace(go.Scatter(x=result_df['timestamp'], y=result_df['Predicted'],
                             mode='lines+markers', name='Predicted'))
    fig.update_layout(title=f"{crypto_choice} – Actual vs Predicted Close Price",
                      xaxis_title="Date", yaxis_title="Price (USD)")
    st.plotly_chart(fig, use_container_width=True)

    # Feature importance (if Random Forest)
    if model_type == "Random Forest":
        st.subheader("Feature Importances")
        importances = model.feature_importances_
        feat_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values('Importance')
        fig = px.bar(feat_df, x='Importance', y='Feature', orientation='h',
                     title="Random Forest Feature Importance")
        st.plotly_chart(fig, use_container_width=True)

# 
# Footer
# 
st.sidebar.markdown("---")
st.sidebar.info("Built with Streamlit • Data: Daily cryptocurrency OHLCV")