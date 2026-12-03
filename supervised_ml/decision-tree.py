# --- DecisionTreeClassifier (Predicts Class 0 or 1: Pass / Fail) ---

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Direct in-code data (Classification: target 'passed' is 0 or 1)
data = {
    'study_hours': [1, 2, 2, 3, 4, 6, 7, 7, 8, 9],
    'attendance':  [45, 55, 60, 50, 65, 80, 85, 78, 92, 95],
    'passed':      [0,  0,  0,  0,  0,  1,  1,  1,  1,  1]
}
df = pd.DataFrame(data)

X = df[['study_hours', 'attendance']]   # 2D features
y = df['passed']                        # 1D discrete class (0 or 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize & Train
dt_clf = DecisionTreeClassifier(random_state=42)
dt_clf.fit(X_train, y_train)

# Predict on test set
y_pred = dt_clf.predict(X_test)
print("Predicted classes:", y_pred)

# Evaluate
print("Training Accuracy:", dt_clf.score(X_train, y_train))
print("Testing Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Predict for a brand-new student (5 study hours, 82% attendance)
new_student = pd.DataFrame({'study_hours': [5], 'attendance': [82]})
print("New student prediction (0=Fail, 1=Pass):", dt_clf.predict(new_student))

# --- DecisionTreeRegressor (Predicts Continuous Number: House Price) ---

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Direct in-code data (Regression: target 'price' is a continuous number)
data = {
    'size_sqft': [800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 2800],
    'bedrooms':  [1,   2,    2,    3,    3,    3,    4,    4,    4,    5],
    'price':     [120, 150,  175,  210,  240,  265,  300,  330,  375,  420]
}
df = pd.DataFrame(data)

X = df[['size_sqft', 'bedrooms']]       # 2D features
y = df['price']                         # 1D continuous numbers

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Initialize & Train
dt_reg = DecisionTreeRegressor(random_state=42)
dt_reg.fit(X_train, y_train)

# Predict continuous values on test set
y_pred = dt_reg.predict(X_test)
print("Actual prices:   ", y_test.values)
print("Predicted prices:", y_pred)

# Evaluate
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict for a brand-new house (1900 sqft, 3 bedrooms)
new_house = pd.DataFrame({'size_sqft': [1900], 'bedrooms': [3]})
print("Predicted house price:", dt_reg.predict(new_house))
