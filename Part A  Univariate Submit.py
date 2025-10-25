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


#comment out this for raw data 
for col in predictor_vars:
    mean = train[col].mean()
    std  = train[col].std()
    train[col] = (train[col] - mean) / std
    test[col]  = (test[col]  - mean) / std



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


# In[5]:


y_train = train[response_var].values.astype(float)
y_test  = test[response_var].values.astype(float)

results = []

for col in predictor_vars:
    
    X_train = train[col].values.astype(float)
    X_test  = test[col].values.astype(float)
    
    m = 0
    b = float(y_train.mean())   

    # Hyperparameters
    if "Cement" in col:
        alpha, iters = 7e-4, 120000
    elif "Water" in col:
        alpha, iters = 4e-4, 100000
    else:
        alpha, iters = 3e-4, 80000 #for all other predictors

    for _ in range(iters):
        m, b = gradient_descent_calc(X_train, y_train, m, b, alpha)

    # Predict on TRAIN and TEST
    yhat_train = m * X_train + b
    yhat_test  = m * X_test  + b

    # Evaluate train and  test
    VE_train  = variance_explained(y_train, yhat_train)
    VE_test   = variance_explained(y_test,  yhat_test)
    train_mse = mse(y_train, yhat_train)
    test_mse  = mse(y_test,  yhat_test)

    results.append({
        "Predictor": col,
        "alpha": alpha,
        "iters": iters,
        "Slope (m)": round(float(m), 4),
        "Intercept (b)": round(float(b), 4),
        "Train MSE": round(float(train_mse), 4),
        "Train VE": round(float(VE_train), 4),
        "Test MSE": round(float(test_mse), 4),
        "Test VE": round(float(VE_test), 4)
    })

results_df = pd.DataFrame(results).sort_values("Test VE", ascending=False)
print(results_df)



# In[ ]:





# In[ ]:





# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load your data
df = pd.read_csv("/Users/iyaadafifi/Desktop/Concrete_Data.csv")
response_var = "Concrete compressive strength(MPa, megapascals) "

# Get Age and Strength columns
age = df["Age (day)"].values
strength = df[response_var].values

# Create scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(age, strength, alpha=0.6, edgecolors='black', s=50)
plt.xlabel('Age (days)', fontsize=12)
plt.ylabel('Concrete Compressive Strength (MPa)', fontsize=12)
plt.title('Effect of Curing Time on Concrete Strength', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Add trend line
z = np.polyfit(age, strength, 1)
p = np.poly1d(z)
plt.plot(age, p(age), "r--", linewidth=2, label=f'Trend: y = {z[0]:.3f}x + {z[1]:.2f}')
plt.legend()

plt.tight_layout()
plt.savefig('age_vs_strength.png', dpi=300, bbox_inches='tight')
plt.show()

# Print summary statistics
print(f"Correlation between Age and Strength: {np.corrcoef(age, strength)[0,1]:.4f}")
print(f"Slope (strength gain per day): {z[0]:.4f} MPa/day")


# In[ ]:





# In[ ]:




