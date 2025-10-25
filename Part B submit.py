#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[3]:


import pandas as pd
import numpy as np
import statsmodels.api as sm


df = pd.read_csv("/Users/iyaadafifi/Desktop/Concrete_Data.csv")

response_var = "Concrete compressive strength(MPa, megapascals) "
predictor_vars = [col for col in df.columns if col != response_var]


test = df.iloc[500:630].copy()
train = pd.concat([df.iloc[:500], df.iloc[630:]]).copy()


X_train = train[predictor_vars].values
X_test = test[predictor_vars].values
y_train = train[response_var].values
y_test = test[response_var].values

print("Train samples:", len(train))
print("Test samples:", len(test))



def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def r_squared(y_true, y_pred):
    residual_sum_squares = np.sum((y_true - y_pred) ** 2)
    total_sum_squares = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (residual_sum_squares / total_sum_squares)



X_train_with_intercept = sm.add_constant(X_train)
X_test_with_intercept = sm.add_constant(X_test)

model_raw = sm.OLS(y_train, X_train_with_intercept).fit()

y_pred_train = model_raw.predict(X_train_with_intercept)
y_pred_test = model_raw.predict(X_test_with_intercept)

print("Raw Data")
print("Train MSE:", round(mse(y_train, y_pred_train), 6))
print("Test MSE:", round(mse(y_test, y_pred_test), 6))
print("Train R²:", round(model_raw.rsquared, 6))
print("Test R²:", round(r_squared(y_test, y_pred_test), 6))


# Q2: Show p-values
print("p-values")
pvalues_df = pd.DataFrame({
    'Feature': predictor_vars,
    'Coefficient': model_raw.params[1:],
    'p-value': model_raw.pvalues[1:]
})
pvalues_df = pvalues_df.sort_values('p-value')
print(pvalues_df.to_string(index=False))


# Q3: Standardize X using training stats
train_mean = X_train.mean(axis=0)
train_std = X_train.std(axis=0)

X_train_standardized = (X_train - train_mean) / train_std
X_test_standardized = (X_test - train_mean) / train_std

X_train_std_with_intercept = sm.add_constant(X_train_standardized)
X_test_std_with_intercept = sm.add_constant(X_test_standardized)

model_standardized = sm.OLS(y_train, X_train_std_with_intercept).fit()

y_pred_train_std = model_standardized.predict(X_train_std_with_intercept)
y_pred_test_std = model_standardized.predict(X_test_std_with_intercept)

print("Standardized Data ")
print("Train MSE:", round(mse(y_train, y_pred_train_std), 6))
print("Test MSE:", round(mse(y_test, y_pred_test_std), 6))
print("Train R²:", round(model_standardized.rsquared, 6))
print("Test R²:", round(r_squared(y_test, y_pred_test_std), 6))

print(" p-values:")
pvalues_std_df = pd.DataFrame({
    'Feature': predictor_vars,
    'Coefficient': model_standardized.params[1:],
    'p-value': model_standardized.pvalues[1:]
})
pvalues_std_df = pvalues_std_df.sort_values('p-value')
print(pvalues_std_df.to_string(index=False))


# Q4: Log transform X
X_train_log = np.log1p(X_train)
X_test_log = np.log1p(X_test)

X_train_log_with_intercept = sm.add_constant(X_train_log)
X_test_log_with_intercept = sm.add_constant(X_test_log)

model_log = sm.OLS(y_train, X_train_log_with_intercept).fit()

y_pred_train_log = model_log.predict(X_train_log_with_intercept)
y_pred_test_log = model_log.predict(X_test_log_with_intercept)

print("Log-transformed Data")
print("Train MSE:", round(mse(y_train, y_pred_train_log), 6))
print("Test MSE:", round(mse(y_test, y_pred_test_log), 6))
print("Train R²:", round(model_log.rsquared, 6))
print("Test R²:", round(r_squared(y_test, y_pred_test_log), 6))

print("p-values:")
pvalues_log_df = pd.DataFrame({
    'Feature': predictor_vars,
    'Coefficient': model_log.params[1:],
    'p-value': model_log.pvalues[1:]
})
pvalues_log_df = pvalues_log_df.sort_values('p-value')
print(pvalues_log_df.to_string(index=False))


# In[ ]:




