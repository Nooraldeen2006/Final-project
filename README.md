# Final-project
# =========================================================
# ONLINE NEWS POPULARITY PROJECT
# =========================================================

# =========================================================
# IMPORT LIBRARIES
# =========================================================

import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from google.colab import files

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    learning_curve
)

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from sklearn.decomposition import PCA

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

# Regression Models
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

# Metrics
from sklearn.metrics import *

# Feature Selection
from sklearn.feature_selection import RFE

# Explainability
import shap

# Statistics
import scipy.stats as stats

# =========================================================
# UPLOAD DATASET
# =========================================================

print("Please upload OnlineNewsPopularity.csv")

uploaded = files.upload()

# =========================================================
# LOAD DATASET
# =========================================================

file_name = list(uploaded.keys())[0]

df = pd.read_csv(file_name)

# =========================================================
# DATASET INSPECTION
# =========================================================

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Info")
print(df.info())

print("\nStatistical Summary")
print(df.describe().T)

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

print("\nMemory Usage")
print(df.memory_usage(deep=True))

# =========================================================
# EXPLORATORY DATA ANALYSIS
# =========================================================

# Shares Distribution
plt.figure(figsize=(10,5))

sns.histplot(df['shares'], bins=50)

plt.title("Shares Distribution")

plt.show()

# Density Plot
plt.figure(figsize=(10,5))

sns.kdeplot(df['shares'], fill=True)

plt.title("Density Plot")

plt.show()

# Log Transformation
df['log_shares'] = np.log1p(df['shares'])

plt.figure(figsize=(10,5))

sns.histplot(df['log_shares'], bins=50)

plt.title("Log Shares Distribution")

plt.show()

# Boxplot
plt.figure(figsize=(10,5))

sns.boxplot(x=df['shares'])

plt.title("Outliers in Shares")

plt.show()

# Correlation Heatmap
corr = df.corr(numeric_only=True)

plt.figure(figsize=(18,10))

sns.heatmap(corr)

plt.title("Correlation Heatmap")

plt.show()

# Scatter Plot
plt.figure(figsize=(8,5))

sns.scatterplot(
    x='num_imgs',
    y='shares',
    data=df
)

plt.title("Images vs Shares")

plt.show()

# Pairplot
sample_df = df.sample(1000)

sns.pairplot(
    sample_df[
        [
            'shares',
            'num_imgs',
            'num_hrefs',
            'n_tokens_content'
        ]
    ]
)

plt.show()

# =========================================================
# FEATURE ENGINEERING
# =========================================================

df['is_weekend'] = (
    df['weekday_is_saturday'] +
    df['weekday_is_sunday']
)

df['image_density'] = (
    df['num_imgs'] /
    (df['n_tokens_content'] + 1)
)

df['link_density'] = (
    df['num_hrefs'] /
    (df['n_tokens_content'] + 1)
)

# =========================================================
# CLASSIFICATION TASK
# =========================================================

median_shares = df['shares'].median()

df['popular'] = (
    df['shares'] > median_shares
).astype(int)

# Features & Labels
X = df.drop(
    ['shares', 'log_shares', 'popular'],
    axis=1
)

y = df['popular']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# =========================================================
# LOGISTIC REGRESSION
# =========================================================

lr = LogisticRegression()

lr.fit(X_train_scaled, y_train)

lr_pred = lr.predict(X_test_scaled)

print("\nLogistic Regression Report")

print(classification_report(y_test, lr_pred))

# =========================================================
# KNN
# =========================================================

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train_scaled, y_train)

knn_pred = knn.predict(X_test_scaled)

print("\nKNN Report")

print(classification_report(y_test, knn_pred))

# =========================================================
# SVM
# =========================================================

svm = SVC(probability=True)

svm.fit(X_train_scaled, y_train)

svm_pred = svm.predict(X_test_scaled)

print("\nSVM Report")

print(classification_report(y_test, svm_pred))

# =========================================================
# DECISION TREE
# =========================================================

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("\nDecision Tree Report")

print(classification_report(y_test, dt_pred))

# =========================================================
# RANDOM FOREST
# =========================================================

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("\nRandom Forest Report")

print(classification_report(y_test, rf_pred))

# =========================================================
# GRADIENT BOOSTING
# =========================================================

gb = GradientBoostingClassifier()

gb.fit(X_train, y_train)

gb_pred = gb.predict(X_test)

print("\nGradient Boosting Report")

print(classification_report(y_test, gb_pred))

# =========================================================
# CLASSIFICATION METRICS
# =========================================================

probs = rf.predict_proba(X_test)[:,1]

print("\nRandom Forest Metrics")

print("Accuracy:",
      accuracy_score(y_test, rf_pred))

print("Precision:",
      precision_score(y_test, rf_pred))

print("Recall:",
      recall_score(y_test, rf_pred))

print("F1 Score:",
      f1_score(y_test, rf_pred))

print("AUC:",
      roc_auc_score(y_test, probs))

# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6,4))

sns.heatmap(cm, annot=True, fmt='d')

plt.title("Confusion Matrix")

plt.show()

# =========================================================
# ROC CURVE
# =========================================================

fpr, tpr, _ = roc_curve(y_test, probs)

plt.figure(figsize=(6,4))

plt.plot(fpr, tpr)

plt.title("ROC Curve")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.show()

# =========================================================
# PRECISION RECALL CURVE
# =========================================================

precision, recall, _ = precision_recall_curve(
    y_test,
    probs
)

plt.figure(figsize=(6,4))

plt.plot(recall, precision)

plt.title("Precision Recall Curve")

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.show()

# =========================================================
# REGRESSION TASK
# =========================================================

X_reg = df.drop(
    ['shares', 'log_shares', 'popular'],
    axis=1
)

y_reg = df['log_shares']

# Train Test Split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

# Scaling
X_train_reg_scaled = scaler.fit_transform(X_train_reg)

X_test_reg_scaled = scaler.transform(X_test_reg)

# =========================================================
# LINEAR REGRESSION
# =========================================================

lin_reg = LinearRegression()

lin_reg.fit(X_train_reg_scaled, y_train_reg)

lin_pred = lin_reg.predict(X_test_reg_scaled)

print("\nLinear Regression Metrics")

print("MAE:",
      mean_absolute_error(y_test_reg, lin_pred))

print("RMSE:",
      np.sqrt(mean_squared_error(y_test_reg, lin_pred)))

print("R2:",
      r2_score(y_test_reg, lin_pred))

# =========================================================
# RIDGE
# =========================================================

ridge = Ridge()

ridge.fit(X_train_reg_scaled, y_train_reg)

ridge_pred = ridge.predict(X_test_reg_scaled)

# =========================================================
# LASSO
# =========================================================

lasso = Lasso()

lasso.fit(X_train_reg_scaled, y_train_reg)

lasso_pred = lasso.predict(X_test_reg_scaled)

# =========================================================
# ELASTIC NET
# =========================================================

elastic = ElasticNet()

elastic.fit(X_train_reg_scaled, y_train_reg)

elastic_pred = elastic.predict(X_test_reg_scaled)

# =========================================================
# KNN REGRESSOR
# =========================================================

knn_reg = KNeighborsRegressor()

knn_reg.fit(X_train_reg_scaled, y_train_reg)

knn_reg_pred = knn_reg.predict(X_test_reg_scaled)

# =========================================================
# SVR
# =========================================================

svr = SVR()

svr.fit(X_train_reg_scaled, y_train_reg)

svr_pred = svr.predict(X_test_reg_scaled)

# =========================================================
# RANDOM FOREST REGRESSOR
# =========================================================

rf_reg = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf_reg.fit(X_train_reg, y_train_reg)

rf_reg_pred = rf_reg.predict(X_test_reg)

print("\nRandom Forest Regressor Metrics")

print("MAE:",
      mean_absolute_error(y_test_reg, rf_reg_pred))

print("RMSE:",
      np.sqrt(mean_squared_error(y_test_reg, rf_reg_pred)))

print("R2:",
      r2_score(y_test_reg, rf_reg_pred))

# =========================================================
# GRADIENT BOOSTING REGRESSOR
# =========================================================

gbr = GradientBoostingRegressor()

gbr.fit(X_train_reg, y_train_reg)

gbr_pred = gbr.predict(X_test_reg)

print("\nGradient Boosting Regressor Metrics")

print("MAE:",
      mean_absolute_error(y_test_reg, gbr_pred))

print("RMSE:",
      np.sqrt(mean_squared_error(y_test_reg, gbr_pred)))

print("R2:",
      r2_score(y_test_reg, gbr_pred))

# =========================================================
# ACTUAL VS PREDICTED
# =========================================================

plt.figure(figsize=(6,6))

plt.scatter(y_test_reg, rf_reg_pred)

plt.xlabel("Actual")

plt.ylabel("Predicted")

plt.title("Actual vs Predicted")

plt.show()

# =========================================================
# RESIDUAL PLOT
# =========================================================

residuals = y_test_reg - rf_reg_pred

plt.figure(figsize=(8,5))

sns.histplot(residuals)

plt.title("Residual Distribution")

plt.show()

# =========================================================
# Q-Q PLOT
# =========================================================

stats.probplot(
    residuals,
    dist="norm",
    plot=plt
)

plt.title("Q-Q Plot")

plt.show()

# =========================================================
# HYPERPARAMETER TUNING
# =========================================================

params = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10]
}

grid = GridSearchCV(
    RandomForestClassifier(),
    params,
    cv=3
)

grid.fit(X_train, y_train)

print("\nBest Parameters")

print(grid.best_params_)

# =========================================================
# LEARNING CURVE
# =========================================================

train_sizes, train_scores, test_scores = learning_curve(
    RandomForestClassifier(),
    X_train,
    y_train,
    cv=3
)

plt.figure(figsize=(8,5))

plt.plot(
    train_sizes,
    np.mean(train_scores, axis=1),
    label='Training Score'
)

plt.plot(
    train_sizes,
    np.mean(test_scores, axis=1),
    label='Validation Score'
)

plt.legend()

plt.title("Learning Curve")

plt.show()

# =========================================================
# PCA
# =========================================================

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_train_scaled)

plt.figure(figsize=(8,5))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=y_train,
    alpha=0.5
)

plt.title("PCA Visualization")

plt.show()

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df.head(10)
)

plt.title("Top 10 Important Features")

plt.show()

# =========================================================
# SHAP EXPLAINABILITY
# =========================================================

explainer = shap.TreeExplainer(rf)

shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test)

# =========================================================
# SHAP DEPENDENCE PLOT
# =========================================================

shap.dependence_plot(
    "num_imgs",
    shap_values,
    X_test
)

# =========================================================
# FEATURE SELECTION
# =========================================================

selector = RFE(
    RandomForestClassifier(),
    n_features_to_select=10
)

selector.fit(X_train, y_train)

selected_features = X.columns[selector.support_]

print("\nSelected Features")

print(selected_features)

# =========================================================
# ROBUSTNESS TESTING
# =========================================================

numeric_cols = X_train.select_dtypes(include=np.number).columns

X_train_noisy = X_train.copy()

X_train_noisy[numeric_cols] += np.random.normal(
    0,
    0.1,
    X_train_noisy[numeric_cols].shape
)

print("\nNoise Injection Completed")

# =========================================================
# REDUCED TRAINING DATA
# =========================================================

sample_10 = df.sample(frac=0.1)

sample_30 = df.sample(frac=0.3)

sample_50 = df.sample(frac=0.5)

print("\nReduced Training Samples Created")

# =========================================================
# MODEL COMPARISON TABLE
# =========================================================

results = pd.DataFrame({
    'Model': [
        'Logistic Regression',
        'KNN',
        'SVM',
        'Decision Tree',
        'Random Forest',
        'Gradient Boosting'
    ],

    'Accuracy': [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, knn_pred),
        accuracy_score(y_test, svm_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, gb_pred)
    ]
})

print("\nClassification Model Comparison")

print(results)

# =========================================================
# FINAL MESSAGE
# =========================================================

print("\nProject Completed Successfully")
