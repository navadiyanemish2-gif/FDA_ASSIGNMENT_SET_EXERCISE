# Task 1: Exploratory Data Analysis (EDA)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import statsmodels.api as sm

# 1. Load the dataset

df = pd.read_csv("monthly-beer-production-in-austr.csv")

# Convert Month column to datetime
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)

# Rename target column for convenience
df.rename(columns={"Monthly beer production": "Beer_Production"}, inplace=True)

# 2. Summary statistics

print("Summary Statistics:")
print(df['Beer_Production'].describe())

# 3. Time series plot

plt.figure(figsize=(12,6))
plt.plot(df.index, df['Beer_Production'], label='Beer Production')
plt.title("Monthly Beer Production Over Time")
plt.xlabel("Date")
plt.ylabel("Beer Production (millions of litres)")
plt.legend()
plt.show()

# ---
# 4. Correlation heatmap with Lag features
# ---
# Create Lag features for correlation analysis
df['Lag_1'] = df['Beer_Production'].shift(1)
df['Lag_12'] = df['Beer_Production'].shift(12)

corr_matrix = df[['Beer_Production', 'Lag_1', 'Lag_12']].corr()

plt.figure(figsize=(6,4))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap with Lag Features")
plt.show()

# ---
# 5. Seasonal decomposition
# ---
# Using additive decomposition
result = seasonal_decompose(df['Beer_Production'].dropna(), model='additive', period=12)

# Plot decomposition
result.plot()
plt.show()

# ---
# 6. Autocorrelation and Partial Autocorrelation
# ---
fig, axes = plt.subplots(1,2, figsize=(15,4))
sm.graphics.tsa.plot_acf(df['Beer_Production'].dropna(), lags=36, ax=axes[0])
sm.graphics.tsa.plot_pacf(df['Beer_Production'].dropna(), lags=36, ax=axes[1])
plt.show()

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---
# 1. Load and prepare dataset
# ---
df = pd.read_csv("monthly-beer-production-in-austr.csv")
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)
df.rename(columns={"Monthly beer production": "Beer_Production"}, inplace=True)

# ---
# 2. Handle missing values
# ---
# Forward fill, then interpolate for any remaining gaps
df['Beer_Production'] = df['Beer_Production'].fillna(method='ffill')
df['Beer_Production'] = df['Beer_Production'].interpolate()

# ---
# 3. Detect and handle outliers
# ---
# Using IQR method
Q1 = df['Beer_Production'].quantile(0.25)
Q3 = df['Beer_Production'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers_iqr = df[(df['Beer_Production'] < lower_bound) | (df['Beer_Production'] > upper_bound)]

# Using Z-score method
z_scores = np.abs(stats.zscore(df['Beer_Production']))
outliers_z = df[z_scores > 3]

print("IQR Outliers:", outliers_iqr.shape[0])
print("Z-score Outliers:", outliers_z.shape[0])

# Winsorize or cap outliers (here copying at bounds)
df['Beer_Production'] = np.where(df['Beer_Production'] > upper_bound, upper_bound,
np.where(df['Beer_Production'] < lower_bound, lower_bound, df['Beer_Production']))

# ---
# 4. Feature engineering
# ---
# Time-based features
df['Month_Num'] = df.index.month
df['Day_Of_Week'] = df.index.dayofweek
df['Season'] = df.index.month%12 // 3 + 1

# Log features
df['Lag_1'] = df['Beer_Production'].shift(1)
df['Lag_12'] = df['Beer_Production'].shift(12)

# Drop NA created by log features
df = df.dropna()

# ---
# 5. Correlation analysis
# ---
plt.figure(figsize=(8,6))
corr_matrix = df.corr()
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Pearson Correlation Matrix")
plt.show()

# ---
# 6. Normalization
# ---
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[['Beer_Production', 'Lag_1', 'Lag_12']])

scaled_df = pd.DataFrame(scaled_features,
    columns=['Beer_Production_scaled', 'Lag_1_scaled', 'Lag_12_scaled'],
    index=df.index)

# Merge back into dataframe
df = pd.concat([df, scaled_df], axis=1)

# ---
# 7. Final dataset
# ---
print("Final preprocessed dataset shape:", df.shape)
print(df.head())

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# 1. Load preprocessed dataset

df = pd.read_csv("monthly-beer-production-in-austr.csv")
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)
df.rename(columns={"Monthly beer production": "Beer_Production"}, inplace=True)

# Recreate features (some as Task 2)
df['Month_Num'] = df.index.month
df['Day_Of_Week'] = df.index.dayofweek
df['Season'] = df.index.month % 12 // 3 + 1
df['Lag_1'] = df['Beer_Production'].shift(1)
df['Lag_12'] = df['Beer_Production'].shift(12)

# Drop NA from Lag features
df = df.dropna()

# Features and target
X = df[['Month_Num', 'Day_Of_Week', 'Season', 'Lag_1', 'Lag_12']]
y = df['Beer_Production']

# 2. Split data

# First split into train + temp (validation+test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, train_size=0.7, shuffle=False)

# Split temp into validation (15%) and test (15%)
val_size = int(len(X_temp) * 0.5)
X_val, X_test = X_temp.iloc[:val_size], X_temp.iloc[val_size:]
y_val, y_test = y_temp.iloc[:val_size], y_temp.iloc[val_size:]

print("Train size:", X_train.shape[0])
print("Validation size:", X_val.shape[0])
print("Test size:", X_test.shape[0])

# ---
# 3. Linear Regression Model
# ---
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predictions
lr_val_pred = lr_model.predict(X_val)
lr_test_pred = lr_model.predict(X_test)

# Evaluation
lr_val_mse = mean_squared_error(y_val, lr_val_pred)
lr_val_mae = mean_absolute_error(y_val, lr_val_pred)
lr_val_r2 = r2_score(y_val, lr_val_pred)

lr_test_mse = mean_squared_error(y_test, lr_test_pred)
lr_test_mae = mean_absolute_error(y_test, lr_test_pred)
lr_test_r2 = r2_score(y_test, lr_test_pred)

print("\nLinear Regression Performance:")
print("Validation -> MSE:", lr_val_mse, "MAE:", lr_val_mae, "R2:", lr_val_r2)
print("Test -> MSE:", lr_test_mse, "MAE:", lr_test_mae, "R2:", lr_test_r2)

# ---
# 4. Random Forest Model
# ---
rf = RandomForestRegressor(random_state=42)

# Hyperparameter tuning using GridSearchCV
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5]
}
grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
print("\nBest Random Forest Parameters:", grid_search.best_params_)

# Predictions
rf_val_pred = best_rf.predict(X_val)
rf_test_pred = best_rf.predict(X_test)

# Evaluation
rf_val_mse = mean_squared_error(y_val, rf_val_pred)
rf_val_mae = mean_absolute_error(y_val, rf_val_pred)
rf_val_r2 = r2_score(y_val, rf_val_pred)

rf_test_mse = mean_squared_error(y_test, rf_test_pred)
rf_test_mae = mean_absolute_error(y_test, rf_test_pred)
rf_test_r2 = r2_score(y_test, rf_test_pred)

print("\nRandom Forest Performance:")
print("Validation -> MSE:", rf_val_mse, "MAE:", rf_val_mae, "R2:", rf_val_r2)
print("Test -> MSE:", rf_test_mse, "MAE:", rf_test_mae, "R2:", rf_test_r2)

# ---
# 5. Feature Importance
# ---
importances = best_rf.feature_importances_
feat_importance = pd.Series(importances, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(8,5))
feat_importance.plot(kind='bar')
plt.title("Feature Importance (Random Forest)")
plt.ylabel("Importance")
plt.show()

# ---
# 6. Prediction vs Actual
# ---
plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test, label="Actual")
plt.plot(y_test.index, rf_test_pred, label="Random Forest Predictions")
plt.plot(y_test.index, lr_test_pred, label="Linear Regression Predictions")
plt.title("Model Predictions vs Actual (Test Set)")
plt.xlabel("Date")
plt.ylabel("Beer Production")
plt.legend()
plt.show()