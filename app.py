import os
print("Current working directory:", os.getcwd())
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
import os
model_path = os.path.join(os.path.dirname(__file__), 'heart_model.pkl')
model = pickle.load(open(model_path, 'rb'))


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    if request.method == 'POST':
        # Get form data
        age = int(request.form['age'])
        sex = int(request.form['sex'])
        chestpain = int(request.form['chestpain'])
        bp = int(request.form['bp'])
        chol = int(request.form['cholestrol'])
        st_depression = float(request.form['st_depression'])
        slope = int(request.form['slope_of_st'])
        vessels = int(request.form['number_of_vessels'])
        thallium = int(request.form['thallium'])

        # Convert to numpy array for model
        input_features = np.array([[age, sex, chestpain, bp, chol,
                                    st_depression, slope, vessels, thallium]])
        
        # Predict
        prediction = model.predict(input_features)[0]

        # Determine risk text
        if prediction == 0:
            risk_text = "Low Risk"
        else:
            risk_text = "High Risk"

        return render_template('result.html', prediction_text=risk_text)
    else:
        return render_template('prediction.html')

if __name__ == '__main__':
    app.run(debug=True)
