from flask import Flask, render_template, request, jsonify, url_for, flash, redirect
from werkzeug.utils import secure_filename
from predict import PneumoniaPredictor
import os
import cv2

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'jfif'}

# Initialize the predictor
predictor = PneumoniaPredictor()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        if 'file' not in request.files:
            error_message ="No file part"
            return redirect(request.url, error_message=error_message)
        
        file = request.files['file']
        
        if file.filename == '':
            error_message ="No selected file"
            return redirect(request.url, error_message=error_message)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Make prediction
            cv_image = cv2.imread(filepath)
            is_pneumonia, class_name = predictor.predict(cv_image)

            # Delete the uploaded file after making the prediction
            os.remove(filepath)

            # flash(f"Prediction: {class_name}", 'success')

            # return redirect(request.url)

            return jsonify({
                'is_pneumonia': is_pneumonia,
                'class_name': class_name
            })
        
    image_path = url_for('static', filename='image/bg2.jfif')
    return render_template("index.html", image_path=image_path)

@app.route("/symptoms", methods=["GET", "POST"])
def symptoms():
    image_path = url_for('static', filename='image/bg1.jfif')
    return render_template("symptoms.html", image_path=image_path)

@app.route("/about", methods=["GET", "POST"])
def about():
    image_path = url_for('static', filename='image/bg1.jfif')
    return render_template("about.html", image_path=image_path)


if __name__ == "__main__":
    app.run(debug=True)
