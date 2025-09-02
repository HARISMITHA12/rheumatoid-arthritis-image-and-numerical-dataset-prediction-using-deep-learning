import os
import numpy as np
from flask import Flask, request, render_template
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import joblib


# -------------------- Load Models --------------------
# X-ray CNN Model
cnn_model = load_model("models/cnn_model.h5")
class_labels = ['ra', 'normal']  # Ensure matches your training labels

# Numerical model (example)
# Load Keras model (.h5)
model = load_model('numerical/numerical_model.h5')

# Load scaler (.pkl)
scaler = joblib.load('numerical/numerical_scaler.pkl')
# -------------------- Flask App --------------------
app = Flask(__name__)

# -------------------- Home Page --------------------
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

# -------------------- X-ray Page --------------------
@app.route('/xray', methods=['GET', 'POST'])
def xray():
    prediction = None
    image_path = None

    if request.method == 'POST':
        file = request.files.get('xray_image')
        if not file or file.filename == '':
            prediction = "⚠️ No file selected."
        else:
            # Save file
            image_path = os.path.join("static", file.filename)
            file.save(image_path)

            # Preprocess image
            img = image.load_img(image_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            # Predict
            predictions = cnn_model.predict(img_array)[0]
            predicted_index = np.argmax(predictions)
            predicted_class = class_labels[predicted_index]
            confidence = predictions[predicted_index] * 100

            # Decision
            if confidence < 50:
                prediction = f"✅ Normal — No RA detected "
            elif predicted_class == 'ra':
                prediction = f"⚠️ RA is DETECTED "
            else:
                prediction = f"⚠️ Low confidence."

    return render_template('xray.html', prediction=prediction, image_path=image_path)

# -------------------- Numerical Page --------------------
@app.route('/predict_numerical', methods=['GET', 'POST'])
def predict_numerical():
    if request.method == 'POST':
        try:
            # Get form inputs
            age = float(request.form['age'])
            gender = float(request.form['gender'])  # 0 = Male, 1 = Female
            esr = float(request.form['esr'])
            crp = float(request.form['crp'])
            rf = float(request.form['rf'])
            anti_ccp = float(request.form['anti_ccp'])

            # Prepare input for model
            input_data = np.array([[age, gender, esr, crp, rf, anti_ccp]])
            input_scaled = scaler.transform(input_data)

            # Get prediction probability (Keras model outputs logits or probability)
            prediction_proba = float(model.predict(input_scaled)[0][0] * 100)

            # Stage classification
            if prediction_proba >= 80:
                result_text = "RA Detected"
                color_class = "ra"
            elif prediction_proba >= 50:
                result_text = "Possible RA (Early Stage)"
                color_class = "possible"
            else:
                result_text = "Normal"
                color_class = "normal"

            # Normal ranges
            normal_ranges = {
                "ESR": (0, 20) if gender == 0 else (0, 30),
                "CRP": (0, 10),
                "RF": (0, 20),
                "Anti-CCP": (0, 20)
            }

            # Status check
            status = {
                "ESR": esr <= normal_ranges["ESR"][1],
                "CRP": crp <= normal_ranges["CRP"][1],
                "RF": rf < normal_ranges["RF"][1],
                "Anti-CCP": anti_ccp < normal_ranges["Anti-CCP"][1]
            }

            return render_template(
                'numerical_result.html',
                probability=round(prediction_proba, 2),
                result=result_text,
                color_class=color_class,
                values={
                    "Age": age,
                    "Gender": "Male" if gender == 0 else "Female",
                    "ESR": esr,
                    "CRP": crp,
                    "RF": rf,
                    "Anti-CCP": anti_ccp
                },
                status=status
            )

        except Exception as e:
            return f"Error: {e}"
    else:
        return render_template('numerical.html')


# -------------------- Run App --------------------
if __name__ == '__main__':
    app.run(debug=True)
