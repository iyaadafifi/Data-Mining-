#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Setup
import pandas as pd
import numpy as np

df = pd.read_csv("/Users/iyaadafifi/Desktop/Concrete_Data.csv")
response_var = "Concrete compressive strength(MPa, megapascals) "   
predictor_vars = []  

for c in df.columns:
    if c != response_var:
        predictor_vars.append(c)
        
#split data into training and testing 
test  = df.iloc[501:631].copy()
train = pd.concat([df.iloc[:501], df.iloc[631:]], axis=0).copy()


# In[2]:


#KEEP IN FOR NORMALIZED DATA

# for col in predictor_vars:
#     mean = train[col].mean()
#     std  = train[col].std()
#     train[col] = (train[col] - mean) / std
#     test[col]  = (test[col]  - mean) / std
        



# In[3]:


def gradient_descent_calc(x, y, m, b, alpha):
    
    n = len(x)
    errors = []

    # Calculate predicted values and errors
    for i in range(n):
        y_i = m * x[i] + b
        errors.append(y[i] - y_i)

    # Compute partial derivative totals
    partial_derivative_m_total = 0
    partial_derivative_b_total = 0

    for i in range(n):
        partial_derivative_m_total += errors[i] * x[i]
        partial_derivative_b_total += errors[i]

    # Compute mean gradients 
    partial_derivative_m = (-2 / n) * partial_derivative_m_total
    partial_derivative_b = (-2 / n) * partial_derivative_b_total

    # Update parameters
    m = m - alpha * partial_derivative_m
    b = b - alpha * partial_derivative_b

    return m, b


# In[4]:


def mse(y, yhat):
    return np.mean((y - yhat)**2)

def variance_explained(y, yhat):
    return 1 - np.sum((y - yhat)**2) / np.sum((y - np.mean(y))**2)


# In[6]:


y_train = train[response_var].values.astype(float)
y_test  = test[response_var].values.astype(float)
X_train = train[predictor_vars].values.astype(float)
X_test  = test[predictor_vars].values.astype(float)

num_samples, num_features = X_train.shape
weights = np.zeros(num_features, dtype=float)
b = float(y_train.mean())

alpha = 3e-8      
iters = 500000

for _ in range(iters):
    y_hat = X_train @ weights + b
    error = y_hat - y_train
    derivative_weights = (2.0 / num_samples) * (X_train.T @ error)
    derivative_b = (2.0 / num_samples) * error.sum()
    weights = weights - alpha * derivative_weights
    b = b - alpha * derivative_b
    
y_hat_train = X_train @ weights + b
y_hat_test  = X_test @ weights + b

print("\n=== Q2.3 Multivariate Raw Data (8 predictors) ===")
print("Intercept (b):", round(float(b), 6))
print("Train MSE:", round(mse(y_train, y_hat_train), 4))
print("Test  MSE:", round(mse(y_test, y_hat_test), 4))
print("Train VE:",  round(variance_explained(y_train, y_hat_train), 4))
print("Test  VE:",  round(variance_explained(y_test, y_hat_test), 4))

# nice to see feature weights
weight_series = pd.Series(weights, index=predictor_vars, name="weight")
print("\nFeature weights (sorted by |weight|):")
print(weight_series.reindex(weight_series.abs().sort_values(ascending=False).index))


# In[ ]:





# In[ ]:





# In[ ]:




