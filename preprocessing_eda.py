# Urban Air Quality Pattern Analysis - Preprocessing and EDA Script
# This script performs data preprocessing and exploratory data analysis on the air quality dataset.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Step 1 — Load Dataset
# Load the dataset from the CSV file
df = pd.read_csv('city_day.csv')

# Display dataset information
print("Dataset shape:", df.shape)
print("Column names:", df.columns.tolist())
print("Data types:\n", df.dtypes)
print("First 5 rows:\n", df.head())

# Step 2 — Inspect Data
# Check for missing values
print("Missing values:\n", df.isnull().sum())

# Check for duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# Basic statistics
print("Basic statistics:\n", df.describe())

# Step 3 — Data Cleaning
# 1. Handle missing values: Fill numerical columns using median
numerical_cols = df.select_dtypes(include=[np.number]).columns
df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].median())

# 2. Remove duplicate rows
df = df.drop_duplicates()

# 3. Detect and remove outliers using the IQR method
for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

# Step 4 — Feature Selection
# Select the specified features
selected_features = ['City', 'Date', 'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene', 'AQI']
df = df[selected_features]

# Step 5 — Date Processing
# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

# Create Year and Month columns
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month

# Step 6 — Feature Scaling
# Normalize numerical features using StandardScaler
# Note: Scaling pollutants, excluding City, Date, Year, Month, AQI
scale_cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

# Step 7 — Save Clean Dataset
# Save the cleaned dataset
df.to_csv('clean_air_quality.csv', index=False)

# Step 8 — Exploratory Data Analysis
# Create visualizations folder
os.makedirs('visualizations', exist_ok=True)

# 1. AQI distribution histogram
plt.figure(figsize=(8,6))
sns.histplot(df['AQI'], bins=30, kde=True)
plt.title('AQI Distribution')
plt.savefig('visualizations/aqi_distribution.png')
plt.close()

# 2. Pollutant correlation heatmap
plt.figure(figsize=(12,10))
corr = df[scale_cols + ['AQI']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Pollutant Correlation Heatmap')
plt.savefig('visualizations/pollutant_correlation.png')
plt.close()

# 3. Average AQI by city (bar chart)
avg_aqi_city = df.groupby('City')['AQI'].mean().sort_values()
plt.figure(figsize=(10,8))
avg_aqi_city.plot(kind='barh')
plt.title('Average AQI by City')
plt.xlabel('Average AQI')
plt.savefig('visualizations/avg_aqi_by_city.png')
plt.close()

# 4. Pollution trend over time
# Average AQI over time
df_time = df.groupby('Date')['AQI'].mean().reset_index()
plt.figure(figsize=(12,6))
plt.plot(df_time['Date'], df_time['AQI'])
plt.title('Pollution Trend Over Time')
plt.xlabel('Date')
plt.ylabel('Average AQI')
plt.savefig('visualizations/pollution_trend.png')
plt.close()

# 5. Boxplots for pollutants
# Note: Boxplots are on scaled data; for original scale, consider plotting before scaling
plt.figure(figsize=(15,10))
df[scale_cols].boxplot()
plt.title('Boxplots for Pollutants (Scaled)')
plt.xticks(rotation=45)
plt.savefig('visualizations/pollutant_boxplots.png')
plt.close()