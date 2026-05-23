from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('model/house_price_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    bedrooms = float(request.form['bedrooms'])
    bathrooms = float(request.form['bathrooms'])
    sqft = float(request.form['sqft'])

    features = np.array([[bedrooms, bathrooms, sqft]])

    prediction = model.predict(features)

    return render_template(
        'index.html',
        prediction_text=f'Predicted Price: ${prediction[0]:,.2f}'
    )

if __name__ == "__main__":
    app.run(debug=True, port=5001)