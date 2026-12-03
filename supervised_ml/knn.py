# --- KNN Classifier (Supervised — Predict Purchased 0 or 1) ---

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Direct in-code data (Classification: target 'purchased' is 0 or 1)
data = {
    'age':       [19, 21, 25, 28, 33, 42, 47, 50, 54, 58],
    'salary':    [19000, 22000, 33000, 45000, 50000, 80000, 95000, 110000, 130000, 150000],
    'purchased': [0,     0,     0,     0,     0,     1,     1,     1,      1,      1]
}
df = pd.DataFrame(data)

X = df[['age', 'salary']]
y = df['purchased']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MANDATORY: Scale features because salary >> age
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Initialize & Train (odd K=3 avoids voting ties)
knn_clf = KNeighborsClassifier(n_neighbors=3)
knn_clf.fit(X_train_s, y_train)

y_pred = knn_clf.predict(X_test_s)
print("Actual Purchased:   ", y_test.values)
print("Predicted Purchased:", y_pred)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Predict a brand-new user (MUST scale with same scaler!)
new_user = pd.DataFrame({'age': [45], 'salary': [90000]})
new_user_s = scaler.transform(new_user)
print("New user prediction (0=No, 1=Yes):", knn_clf.predict(new_user_s))


# --- KNN Regressor (Supervised — Predict Continuous House Price) ---

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Direct in-code data (Regression: target 'price' is continuous)
data = {
    'size_sqft': [800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 2800],
    'bedrooms':  [1,   2,    2,    3,    3,    3,    4,    4,    4,    5],
    'price':     [120, 150,  175,  210,  240,  265,  300,  330,  375,  420]
}
df = pd.DataFrame(data)

X = df[['size_sqft', 'bedrooms']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MANDATORY: Scale features because size_sqft >> bedrooms
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Predicts average price of 3 closest training houses
knn_reg = KNeighborsRegressor(n_neighbors=3)
knn_reg.fit(X_train_s, y_train)

y_pred = knn_reg.predict(X_test_s)
print("Actual Prices:   ", y_test.values)
print("Predicted Prices:", y_pred)
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict a brand-new house (MUST scale with same scaler!)
new_house = pd.DataFrame({'size_sqft': [1900], 'bedrooms': [3]})
new_house_s = scaler.transform(new_house)
print("Predicted house price:", knn_reg.predict(new_house_s))
