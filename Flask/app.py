import numpy as np
import os
from uuid import uuid4
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024

# --- CONFIGURATION ---
# Get the absolute path to the model file to avoid "File Not Found" errors
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'mushroom.h5')
UPLOADS_DIR = os.path.join(BASE_DIR, 'uploads')
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'webp'}

# Load the trained model
print("Loading model from:", MODEL_PATH)
model = load_model(MODEL_PATH)

# Define the classes (Must match your training output: 0=Boletus, 1=Lactarius, 2=Russula)
class_map = {
    0: 'Boletus', 
    1: 'Lactarius', 
    2: 'Russula'
}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_for_model(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return x / 255.0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return render_template('index.html', error_text='No file uploaded.'), 400
    
    f = request.files['image']
    
    if f.filename == '':
        return render_template('index.html', error_text='No file selected.'), 400

    if not allowed_file(f.filename):
        return render_template('index.html', error_text='Unsupported file type. Use JPG, JPEG, PNG, or WEBP.'), 400

    if f.mimetype is None or not f.mimetype.startswith('image/'):
        return render_template('index.html', error_text='Uploaded file is not a valid image.'), 400

    # Save the file to ./uploads folder
    # Create uploads folder if it doesn't exist
    if not os.path.exists(UPLOADS_DIR):
        os.makedirs(UPLOADS_DIR)

    safe_name = secure_filename(f.filename)
    ext = safe_name.rsplit('.', 1)[1].lower()
    file_name = f"{uuid4().hex}.{ext}"
    file_path = os.path.join(UPLOADS_DIR, file_name)

    try:
        f.save(file_path)
        x = preprocess_for_model(file_path)

        preds = model.predict(x, verbose=0)
        pred_class_index = int(np.argmax(preds, axis=1)[0])
        confidence = float(np.max(preds) * 100)
        result = class_map[pred_class_index]

        return render_template(
            'index.html',
            prediction_text=result,
            confidence_text=f"{confidence:.2f}%"
        )
    except Exception:
        return render_template('index.html', error_text='Prediction failed. Please try another image.'), 500
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

if __name__ == '__main__':
    debug_mode = os.environ.get('FLASK_DEBUG', '0') == '1'
    port = int(os.environ.get('PORT', '5000'))
    app.run(debug=debug_mode, port=port)