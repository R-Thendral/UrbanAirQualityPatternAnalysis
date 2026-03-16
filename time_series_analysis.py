# Time Series Analysis for Air Quality Data
# This script performs time series analysis on the clustered air quality dataset.

# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Step 1: Load dataset
df = pd.read_csv('clustered_air_quality.csv')
print("Dataset loaded successfully. Shape:", df.shape)
print("Columns:", df.columns.tolist())

# Step 2: Time Series Preparation

# 2.1 Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])
print("Date column converted to datetime.")

# 2.2 Set Date as index
df.set_index('Date', inplace=True)
print("Date set as index.")

# 2.3 Aggregate AQI values by date (mean across all cities)
daily_aqi = df['AQI'].resample('D').mean()
# Handle missing values by forward filling, then drop remaining NaNs
daily_aqi = daily_aqi.fillna(method='ffill').dropna()
print("AQI aggregated by date. Shape:", daily_aqi.shape)

# Step 3: Trend Visualization
plt.figure(figsize=(12, 6))
plt.plot(daily_aqi, label='Daily AQI')
plt.title('AQI Trends Over Time')
plt.xlabel('Date')
plt.ylabel('AQI')
plt.legend()
plt.grid(True)
plt.savefig('aqi_trends.png')
plt.close()
print("AQI trends plot saved as 'aqi_trends.png'.")

# Step 4: Seasonal Decomposition
# Use seasonal_decompose with period=365 for yearly seasonality
decomposition = seasonal_decompose(daily_aqi, model='additive', period=365)
print("Seasonal decomposition completed.")

# Plot all components
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 16))
decomposition.observed.plot(ax=ax1)
ax1.set_title('Observed')
decomposition.trend.plot(ax=ax2)
ax2.set_title('Trend')
decomposition.seasonal.plot(ax=ax3)
ax3.set_title('Seasonal')
decomposition.resid.plot(ax=ax4)
ax4.set_title('Residual')
plt.tight_layout()
plt.savefig('seasonal_decomposition.png')
plt.close()
print("Seasonal decomposition plot saved as 'seasonal_decomposition.png'.")

# Step 5: ARIMA Model
# Implement a basic ARIMA model (p=5, d=1, q=0) - these parameters can be tuned
model = ARIMA(daily_aqi, order=(5, 1, 0))
model_fit = model.fit()
print("ARIMA model fitted.")
print(model_fit.summary())

# Plot residuals
residuals = model_fit.resid
plt.figure(figsize=(12, 6))
plt.plot(residuals)
plt.title('ARIMA Model Residuals')
plt.xlabel('Date')
plt.ylabel('Residuals')
plt.grid(True)
plt.savefig('arima_residuals.png')
plt.close()
print("ARIMA residuals plot saved as 'arima_residuals.png'.")

# Forecast next 30 days
forecast = model_fit.forecast(steps=30)
plt.figure(figsize=(12, 6))
plt.plot(daily_aqi[-100:], label='Historical')
plt.plot(forecast.index, forecast, label='Forecast', color='red')
plt.title('AQI Forecast (Next 30 Days)')
plt.xlabel('Date')
plt.ylabel('AQI')
plt.legend()
plt.grid(True)
plt.savefig('aqi_forecast.png')
plt.close()
print("AQI forecast plot saved as 'aqi_forecast.png'.")

# Step 6: Cluster Evaluation
# Select the pollutant features used in clustering
features = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
X = df[features]

# Standardize the features (as done in clustering)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Get cluster labels
cluster_labels = df['Cluster']

# Calculate Silhouette Score
sil_score = silhouette_score(X_scaled, cluster_labels)
print(f"Silhouette Score: {sil_score:.4f}")

# Calculate Davies-Bouldin Index
db_score = davies_bouldin_score(X_scaled, cluster_labels)
print(f"Davies-Bouldin Index: {db_score:.4f}")

# Explain cluster quality
print("\nCluster Quality Explanation:")
if sil_score > 0.5:
    print("- Silhouette Score > 0.5: Well-separated clusters.")
elif sil_score > 0.25:
    print("- Silhouette Score 0.25-0.5: Reasonably separated clusters.")
else:
    print("- Silhouette Score < 0.25: Overlapping clusters.")

if db_score < 1:
    print("- Davies-Bouldin Index < 1: Good clustering quality.")
elif db_score < 2:
    print("- Davies-Bouldin Index 1-2: Acceptable clustering quality.")
else:
    print("- Davies-Bouldin Index > 2: Poor clustering quality.")

# Step 7: Generate summary insights about pollution patterns across cities
print("\nSummary Insights:")

# Overall statistics
print(f"- Total observations: {len(df)}")
print(f"- Number of cities: {df['City'].nunique()}")
print(f"- Date range: {df.index.min()} to {df.index.max()}")

# AQI statistics by cluster
cluster_stats = df.groupby('Cluster')['AQI'].agg(['mean', 'std', 'min', 'max', 'count'])
print("\nAQI Statistics by Cluster:")
print(cluster_stats)

# Top polluted cities
city_aqi = df.groupby('City')['AQI'].mean().sort_values(ascending=False)
print("\nTop 5 Most Polluted Cities (Average AQI):")
print(city_aqi.head())

# Pollution patterns over time
monthly_aqi = df.groupby(df.index.month)['AQI'].mean()
plt.figure(figsize=(10, 6))
monthly_aqi.plot(kind='bar')
plt.title('Average AQI by Month')
plt.xlabel('Month')
plt.ylabel('Average AQI')
plt.xticks(range(12), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
plt.grid(True)
plt.savefig('monthly_aqi_patterns.png')
plt.close()
print("Monthly AQI patterns plot saved as 'monthly_aqi_patterns.png'.")

# Cluster distribution
cluster_dist = df['Cluster'].value_counts().sort_index()
plt.figure(figsize=(8, 6))
cluster_dist.plot(kind='bar')
plt.title('Cluster Distribution')
plt.xlabel('Cluster')
plt.ylabel('Number of Observations')
plt.grid(True)
plt.savefig('cluster_distribution.png')
plt.close()
print("Cluster distribution plot saved as 'cluster_distribution.png'.")

print("\nAnalysis completed successfully!")