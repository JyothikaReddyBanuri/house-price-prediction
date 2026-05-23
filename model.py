import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("kc_house_data.csv")

# Select features
X = df[['bedrooms', 'bathrooms', 'sqft_living']]

# Target column
y = df['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy
score = r2_score(y_test, predictions)

print("Model Accuracy:", score)

# Save model
pickle.dump(model, open('model/house_price_model.pkl', 'wb'))

print("Model saved successfully")