# Urban Air Quality Pattern Analysis Dashboard
# This Streamlit app provides an interactive dashboard for analyzing air quality patterns with enhanced interpretations, warnings, and recommendations.

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans

# Set page configuration
st.set_page_config(
    page_title="Urban Air Quality Pattern Analysis Dashboard",
    page_icon="🌍",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('clustered_air_quality.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return df

# Train ML models for AQI prediction
@st.cache_data
def train_aqi_model(df):
    # Define features and target
    features = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
    X = df[features]
    y = df['AQI']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42)
    }
    
    best_model = None
    best_score = -np.inf
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        score = r2_score(y_test, y_pred)
        if score > best_score:
            best_score = score
            best_model = model
    
    return best_model, features

df = load_data()
best_model, pollutant_features = train_aqi_model(df)

# Page title
st.title("🌍 Urban Air Quality Pattern Analysis Dashboard")

# Sidebar filters
st.sidebar.header("Filters")

# City filter
cities = sorted(df['City'].unique())
selected_cities = st.sidebar.multiselect(
    "Select City",
    cities,
    default=cities[:3] if len(cities) > 3 else cities
)

# Pollutant filter
pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
selected_pollutants = st.sidebar.multiselect(
    "Select Pollutants",
    pollutants,
    default=pollutants  # Default to all
)

# Year filter
years = sorted(df['Year'].unique())
selected_year = st.sidebar.selectbox(
    "Select Year",
    ["All"] + list(years),
    index=0
)

# Filter data based on selections
filtered_df = df.copy()
if selected_cities:
    filtered_df = filtered_df[filtered_df['City'].isin(selected_cities)]
if selected_year != "All":
    filtered_df = filtered_df[filtered_df['Year'] == selected_year]
if not selected_pollutants:
    selected_pollutants = pollutants  # Default to all if none selected

# 1. Cluster Interpretation
st.header("🎯 Cluster Interpretation")
st.markdown("""
**Cluster 0 – Low Pollution**  
Cities with relatively low pollutant concentrations.

**Cluster 1 – Moderate Pollution**  
Cities with moderate pollutant levels and occasional spikes.

**Cluster 2 – High Pollution**  
Cities with consistently high pollutant concentrations.
""")

# 3. AQI Trend Section
st.header("📈 AQI Trend Section")
if not filtered_df.empty:
    # Aggregate AQI by date for selected cities
    aqi_trends = filtered_df.groupby('Date')['AQI'].mean().reset_index()

    fig_aqi = px.line(
        aqi_trends,
        x='Date',
        y='AQI',
        title=f'AQI Trends Over Time ({", ".join(selected_cities) if selected_cities else "All Cities"})',
        labels={'AQI': 'Air Quality Index', 'Date': 'Date'}
    )
    fig_aqi.update_layout(height=400)
    st.plotly_chart(fig_aqi, use_container_width=True)
    
    # Dynamic description
    avg_aqi = filtered_df['AQI'].mean()
    if avg_aqi < 100:
        st.markdown("The selected cities show relatively low pollution levels.")
    elif avg_aqi < 200:
        st.markdown("The selected cities show moderate pollution levels.")
    else:
        st.markdown("The selected cities show high pollution levels and require attention.")
else:
    st.warning("No data available for the selected filters.")

# 4. AQI Category for Selected Cities
st.header("📊 AQI Category for Selected Cities")
if selected_cities and not filtered_df.empty:
    # Calculate average AQI for selected cities
    aqi_avg = filtered_df.groupby('City')['AQI'].mean().reset_index()
    
    def get_aqi_category(aqi):
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Satisfactory"
        elif aqi <= 200:
            return "Moderate"
        elif aqi <= 300:
            return "Poor"
        elif aqi <= 400:
            return "Very Poor"
        else:
            return "Severe"
    
    aqi_avg['Category'] = aqi_avg['AQI'].apply(get_aqi_category)
    st.table(aqi_avg[['City', 'AQI', 'Category']])
else:
    st.info("Select cities and ensure data is available.")

# 5. Pollution Warning Alerts
st.header("⚠️ Pollution Warning Alerts")
if filtered_df.empty:
    st.warning("No data available for selected filters.")
    st.stop()

city_stats = filtered_df.groupby('City').agg(
    avg_aqi=('AQI', 'mean'),
    max_aqi=('AQI', 'max'),
    high_days=('AQI', lambda x: (x > 150).sum()),
    total_days=('AQI', 'count')
)
city_stats['high_pollution_percentage'] = (city_stats['high_days'] / city_stats['total_days']) * 100

for city, row in city_stats.iterrows():
    if row['max_aqi'] >= 185 or row['high_pollution_percentage'] > 20:
        st.error(f"🚨 Severe air pollution detected in {city}")
    elif row['avg_aqi'] >= 100 or row['max_aqi'] >= 150:
        st.warning(f"⚠ Moderate pollution levels detected in {city}")
    else:
        st.success(f"✅ Acceptable air quality in {city}")
    
    st.markdown(f"**{city}**\n- Average AQI: {row['avg_aqi']:.1f}\n- Maximum AQI: {row['max_aqi']:.1f}\n- High Pollution Days: {row['high_pollution_percentage']:.1f}%")

# 5.1 Pollution Reason
st.header("🔍 Pollution Reason")
if not filtered_df.empty and selected_pollutants:
    dominant_pollutant = filtered_df[selected_pollutants].mean().idxmax()
    reason_map = {
        'PM2.5': 'traffic emissions, construction dust',
        'PM10': 'road dust, construction activity',
        'NO2': 'vehicle exhaust and industrial combustion',
        'SO2': 'coal burning and power plants',
        'CO': 'incomplete fuel combustion',
        'O3': 'chemical reactions between pollutants in sunlight',
        'NO': 'vehicle exhaust',
        'NOx': 'industrial and vehicle emissions',
        'NH3': 'agricultural activities',
        'Benzene': 'industrial processes and vehicle emissions',
        'Toluene': 'industrial solvents and paints',
        'Xylene': 'industrial solvents and paints'
    }
    reason = reason_map.get(dominant_pollutant, 'various sources')
    st.markdown(f"**Reason for Pollution:** The dominant pollutant in the selected cities is {dominant_pollutant}, which indicates that {reason} are major contributors.")
else:
    st.warning("No data available or no pollutants selected.")

# 5.2 Pollution Reduction Suggestions
st.header("🛠️ Pollution Reduction Suggestions")
if not filtered_df.empty and selected_pollutants:
    dominant_pollutant = filtered_df[selected_pollutants].mean().idxmax()
    suggestions_map = {
        'PM2.5': ['• Promote electric vehicles', '• Control construction dust', '• Improve public transport'],
        'PM10': ['• Water spraying on roads', '• Regulate construction activity'],
        'NO2': ['• Reduce traffic congestion', '• Encourage carpooling', '• Improve fuel quality'],
        'SO2': ['• Reduce coal usage', '• Install industrial scrubbers'],
        'CO': ['• Improve vehicle emission standards'],
        'O3': ['• Control precursor pollutants (NOx and VOCs)'],
        'NO': ['• Reduce traffic congestion', '• Encourage carpooling'],
        'NOx': ['• Reduce industrial emissions', '• Improve vehicle standards'],
        'NH3': ['• Regulate agricultural practices'],
        'Benzene': ['• Control industrial emissions', '• Improve fuel quality'],
        'Toluene': ['• Regulate industrial solvents', '• Improve ventilation'],
        'Xylene': ['• Regulate industrial solvents', '• Improve ventilation']
    }
    suggestions = suggestions_map.get(dominant_pollutant, ['• General measures: Reduce emissions'])
    st.markdown("**Suggestions:**")
    for sug in suggestions:
        st.markdown(sug)
else:
    st.warning("No data available or no pollutants selected.")

# 6. Pollution Reduction Measures
st.header("🛠️ Pollution Reduction Measures")
if selected_cities and selected_pollutants:
    for city in selected_cities:
        city_data = filtered_df[filtered_df['City'] == city]
        if not city_data.empty:
            avg_aqi = city_data['AQI'].mean()
            if avg_aqi > 200:
                # Find dominant pollutant
                dominant = city_data[selected_pollutants].mean().idxmax()
                st.subheader(f"Recommendations for {city}")
                if dominant in ['PM2.5', 'PM10']:
                    st.markdown("• Reduce vehicle emissions\n• Promote public transportation\n• Encourage electric vehicles")
                elif dominant in ['NO', 'NO2', 'NOx']:
                    st.markdown("• Control industrial emissions\n• Monitor traffic congestion")
                elif dominant == 'SO2':
                    st.markdown("• Reduce coal usage\n• Implement industrial scrubbers")
                else:
                    st.markdown("• General measures: Reduce emissions, promote green energy")
        else:
            st.markdown(f"No data for {city} with selected filters.")
else:
    st.info("Select cities and pollutants to view recommendations.")

# 7. PCA Cluster Visualization
st.header("🔍 PCA Cluster Visualization")
# Compute PCA for clustering visualization
@st.cache_data
def compute_pca(df, features):
    X = df[features]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    pca_df['Cluster'] = df['Cluster'].values
    pca_df['City'] = df['City'].values
    return pca_df

pca_df = compute_pca(df, selected_pollutants)

fig_clusters = px.scatter(
    pca_df,
    x='PC1',
    y='PC2',
    color='Cluster',
    title='Pollution Clusters (PCA Reduced Dimensions)',
    labels={'PC1': 'Principal Component 1', 'PC2': 'Principal Component 2'},
    color_continuous_scale='viridis'
)
fig_clusters.update_layout(height=400)
st.plotly_chart(fig_clusters, use_container_width=True)

# Cluster description for selected cities
if selected_cities:
    st.subheader("Cluster Interpretations for Selected Cities")
    for city in selected_cities:
        city_data = filtered_df[filtered_df['City'] == city]
        if not city_data.empty:
            cluster = city_data['Cluster'].mode().iloc[0]
            st.markdown(f"**{city}:** Belongs to Cluster {cluster} - {'Low pollution pattern' if cluster == 0 else 'Moderate pollution pattern' if cluster == 1 else 'High pollution pattern'}.")
        else:
            st.markdown(f"**{city}:** No data available for selected filters.")
else:
    st.info("Select cities to view cluster interpretations.")

# 7.1 Cluster Quality Evaluation
st.header("📊 Cluster Quality Evaluation")

# Compute scaled features for metrics
features = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
cluster_labels = df['Cluster']

sil_score = silhouette_score(X_scaled, cluster_labels)
db_score = davies_bouldin_score(X_scaled, cluster_labels)

col1, col2 = st.columns(2)
with col1:
    st.metric("Silhouette Score", round(sil_score, 3))
with col2:
    st.metric("Davies-Bouldin Index", round(db_score, 3))

# Interpretation
if sil_score > 0.5:
    interpretation = "Strong clusters - well-separated pollution patterns"
elif sil_score > 0.25:
    interpretation = "Moderate clusters - acceptable separation"
else:
    interpretation = "Weak clustering - overlapping pollution patterns"

st.markdown(f"**Interpretation:** {interpretation}")

st.markdown("### What does this mean?")
st.markdown("""
**Silhouette Score** measures how well pollution data points belong to their clusters.  
- **> 0.5**: Pollution clusters are well separated and patterns are clear.  
- **0.25 – 0.5**: Clusters exist but overlap slightly.  
- **< 0.25**: Clustering is weak and pollution patterns are not clearly separated.  

**Davies-Bouldin Index**: Lower values indicate better cluster separation. A score below 1.0 suggests good clustering quality.
""")

st.info("Clusters group cities with similar pollution patterns so we can understand how air quality behaves across regions.")

# 7.2 Elbow Method Visualization
st.header("📈 Elbow Method for Optimal Clusters")

wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

elbow_df = pd.DataFrame({'Clusters': range(1, 11), 'WCSS': wcss})
fig_elbow = px.line(elbow_df, x='Clusters', y='WCSS', title='Elbow Method for Optimal Clusters', markers=True)
fig_elbow.update_layout(xaxis=dict(tickmode='linear', tick0=1, dtick=1))
st.plotly_chart(fig_elbow, use_container_width=True)

st.markdown("### What does this mean?")
st.markdown("""
The Elbow Method helps determine the optimal number of pollution clusters in the dataset.  
The "elbow point" in the graph represents the best number of clusters because adding more clusters after this point provides little improvement.  
This helps identify natural pollution patterns across cities.
""")

st.info("The elbow point shows where adding more clusters stops improving the model significantly, helping us find the right number of pollution groups.")

# 7.3 Pollution Anomaly Detection
st.header("🚨 Pollution Anomaly Detection")

iso = IsolationForest(contamination=0.05, random_state=42)
df_copy = df.copy()
df_copy['Anomaly'] = iso.fit_predict(X_scaled)

num_anomalies = (df_copy['Anomaly'] == -1).sum()
st.metric("Detected Pollution Anomalies", num_anomalies)

st.markdown("### What does this mean?")
st.markdown(f"""
Pollution anomalies represent unusual pollution levels that differ significantly from normal patterns.  
These could indicate:  
- Industrial pollution spikes  
- Traffic congestion  
- Weather-related pollution events  

{num_anomalies} unusual pollution events were detected in the selected dataset.
""")

st.info("Anomalies highlight unusual pollution spikes that might need immediate attention, such as sudden increases from factories or heavy traffic.")

# Visualize anomalies
anomaly_pca = compute_pca(df_copy, features)
anomaly_pca['Anomaly'] = df_copy['Anomaly']

fig_anomaly = px.scatter(
    anomaly_pca,
    x='PC1',
    y='PC2',
    color='Anomaly',
    color_discrete_map={1: 'blue', -1: 'red'},
    title='Pollution Anomalies in PCA Space',
    labels={'PC1': 'Principal Component 1', 'PC2': 'Principal Component 2'}
)
st.plotly_chart(fig_anomaly, use_container_width=True)

# 8. Pollutant Comparison Chart
if not filtered_df.empty and selected_pollutants:
    # Average pollutant levels by city for selected pollutants
    pollutant_avg = filtered_df.groupby('City')[selected_pollutants].mean().reset_index().melt(id_vars='City', var_name='Pollutant', value_name='Level')

    fig_pollutant = px.bar(
        pollutant_avg,
        x='City',
        y='Level',
        color='Pollutant',
        title='Average Pollutant Levels by City',
        labels={'Level': 'Pollutant Level', 'City': 'City', 'Pollutant': 'Pollutant'}
    )
    fig_pollutant.update_layout(height=400)
    st.plotly_chart(fig_pollutant, use_container_width=True)
else:
    st.warning("No data available for the selected filters or no pollutants selected.")

# 9. Feature Impact Heatmap
st.header("🔗 Feature Impact Heatmap")
if not filtered_df.empty and selected_pollutants:
    # Correlation between selected pollutants and AQI
    corr_matrix = filtered_df[selected_pollutants + ['AQI']].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', ax=ax)
    ax.set_title('Correlation Heatmap of Selected Pollutants and AQI')
    st.pyplot(fig)
    # Dynamic Insight
    aqi_corr = corr_matrix['AQI'].drop('AQI')
    dominant_pollutant = aqi_corr.abs().idxmax()
    corr_value = aqi_corr[dominant_pollutant]
    reason_map = {
        'PM2.5': 'traffic emissions, construction dust',
        'PM10': 'road dust, construction activity',
        'NO2': 'vehicle exhaust and industrial combustion',
        'SO2': 'coal burning and power plants',
        'CO': 'incomplete fuel combustion',
        'O3': 'chemical reactions between pollutants in sunlight',
        'NO': 'vehicle exhaust',
        'NOx': 'industrial and vehicle emissions',
        'NH3': 'agricultural activities',
        'Benzene': 'industrial processes and vehicle emissions',
        'Toluene': 'industrial solvents and paints',
        'Xylene': 'industrial solvents and paints'
    }
    reason = reason_map.get(dominant_pollutant, 'various sources')
    st.markdown(f"**Insight:** {dominant_pollutant} shows the strongest correlation ({corr_value:.2f}) with AQI for the selected filters, meaning {reason} may be the dominant pollution source.")
else:
    st.warning("No data available for the selected filters or no pollutants selected.")

# 10. Time Series Pollution Insights
st.header("📅 Time Series Pollution Insights")
if not filtered_df.empty:
    # Monthly AQI trend
    monthly_aqi = filtered_df.groupby(filtered_df['Date'].dt.month)['AQI'].mean().reset_index()
    monthly_aqi.columns = ['Month', 'Average AQI']
    fig_monthly = px.line(
        monthly_aqi,
        x='Month',
        y='Average AQI',
        title='Monthly AQI Trend',
        labels={'Month': 'Month', 'Average AQI': 'Average AQI'}
    )
    st.plotly_chart(fig_monthly, use_container_width=True)
    
    # Dynamic insights
    monthly_avg = filtered_df.groupby(filtered_df['Date'].dt.month)['AQI'].mean()
    max_month = monthly_avg.idxmax()
    min_month = monthly_avg.idxmin()
    insight_text = f"""
Highest pollution occurs during month {max_month}.  
Lowest pollution occurs during month {min_month}.  

Higher pollution during certain months may be caused by:  
- Increased vehicle emissions  
- Industrial activity  
- Seasonal weather conditions that trap pollutants in the air  
"""
    st.markdown(f"**Insights:** {insight_text}")
else:
    st.warning("No data available for the selected filters.")

st.info("Time series insights reveal seasonal pollution patterns, helping predict when air quality might worsen due to weather or human activities.")

# 11. Top Polluted Cities
st.header("🏙️ Top Polluted Cities")
top_cities = df.groupby('City')['AQI'].mean().sort_values(ascending=False).head(5).reset_index()
fig_top = px.bar(
    top_cities,
    x='City',
    y='AQI',
    title='Top 5 Most Polluted Cities by Average AQI',
    labels={'AQI': 'Average AQI', 'City': 'City'}
)
st.plotly_chart(fig_top, use_container_width=True)
st.markdown("**Explanation:** These cities may experience higher pollution due to industrial activities, traffic, and urban density.")

# 12. City-Wise Interpretation Text
st.header("📝 City-Wise Interpretation Text")
if selected_cities and selected_pollutants:
    for city in selected_cities:
        city_data = filtered_df[filtered_df['City'] == city]
        if not city_data.empty:
            avg_aqi = city_data['AQI'].mean()
            cluster = city_data['Cluster'].mode().iloc[0]
            dominant_pollutant = city_data[selected_pollutants].mean().idxmax()
            severity = 'severe' if avg_aqi > 200 else 'moderate' if avg_aqi > 100 else 'low'
            reason_map = {
                'PM2.5': 'traffic emissions, construction dust',
                'PM10': 'road dust, construction activity',
                'NO2': 'vehicle exhaust and industrial combustion',
                'SO2': 'coal burning and power plants',
                'CO': 'incomplete fuel combustion',
                'O3': 'chemical reactions between pollutants in sunlight',
                'NO': 'vehicle exhaust',
                'NOx': 'industrial and vehicle emissions',
                'NH3': 'agricultural activities',
                'Benzene': 'industrial processes and vehicle emissions',
                'Toluene': 'industrial solvents and paints',
                'Xylene': 'industrial solvents and paints'
            }
            reason = reason_map.get(dominant_pollutant, 'various sources')
            st.markdown(f"{city} shows an average AQI of {avg_aqi:.1f} during the selected period, indicating {severity} pollution. The dominant pollutant is {dominant_pollutant}, suggesting {reason} as key contributors. The city belongs to Cluster {cluster}.")
        else:
            st.markdown(f"No data for {city} with selected filters.")
else:
    st.info("Select cities and pollutants to view interpretations.")

# 13. Pollutant Impact AQI Prediction
st.header("🔬 Pollutant Impact AQI Prediction")

# City selection
selected_city = st.selectbox("Select City", sorted(df["City"].unique()), key="city_pollution_prediction")

# Pollutant selection
pollutant_list = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
selected_pollutants = st.multiselect("Select Pollutants to Modify", pollutant_list, default=[], key="multi_pollutant_selector")

# Create input boxes for selected pollutants
pollutant_inputs = {}
for pollutant in selected_pollutants:
    pollutant_inputs[pollutant] = st.number_input(
        f"Enter value for {pollutant}",
        min_value=0.0,
        step=1.0,
        key=f"input_{pollutant}"
    )

# Prediction button
if st.button("Predict AQI", key="multi_pollutant_prediction"):
    # Filter data for selected city
    city_data = df[df["City"] == selected_city]
    if not city_data.empty:
        # Calculate average pollutant values
        avg_pollutants = city_data[pollutant_list].mean()
        
        # Replace selected pollutants with user inputs
        for pollutant, value in pollutant_inputs.items():
            avg_pollutants[pollutant] = value
        
        # Make prediction
        predicted_aqi = best_model.predict([avg_pollutants])[0]
        
        # Display result
        st.metric(f"Predicted AQI for {selected_city}", f"{predicted_aqi:.1f}")
        
        # Interpretation
        if predicted_aqi < 100:
            interpretation = "Acceptable Pollution"
            color = "green"
        elif predicted_aqi <= 200:
            interpretation = "Moderate Pollution"
            color = "yellow"
        elif predicted_aqi <= 300:
            interpretation = "High Pollution"
            color = "orange"
        else:
            interpretation = "Severe Pollution"
            color = "red"
        
        st.markdown(f"**Interpretation:** {interpretation}")
        
        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=predicted_aqi,
            title={'text': f"AQI Prediction for {selected_city}"},
            gauge={
                'axis': {'range': [0, 500]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 100], 'color': "green"},
                    {'range': [100, 200], 'color': "yellow"},
                    {'range': [200, 300], 'color': "orange"},
                    {'range': [300, 500], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': predicted_aqi
                }
            }
        ))
        st.plotly_chart(fig)
        
        # Explanation
        st.markdown("This prediction shows how changes in pollutant concentrations influence the overall AQI based on the trained machine learning model.")
    else:
        st.warning("No data available for the selected city.")

# 15. Instructions on how to run the dashboard
st.markdown("---")
st.header("🚀 Instructions on How to Run the Dashboard")
st.code("streamlit run app.py", language="bash")
st.write("Make sure you have all required packages installed:")
st.code("pip install streamlit pandas numpy plotly matplotlib seaborn scikit-learn", language="bash")