import os

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=all, 1=filter INFO, 2=filter INFO+WARNING, 3=only FATAL
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN optimizations to avoid numerical differences warning

from flask import Flask, render_template, request, session, redirect, url_for
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os
import json
from werkzeug.security import generate_password_hash, check_password_hash
import logging

app = Flask(__name__)
app.secret_key = 'your_secret_key_change_this'

# Simple user database persistence (file-based for demo purposes)
USERS_DB_FILE = 'users_db.json'

users_db = {}

if os.path.exists(USERS_DB_FILE):
    try:
        with open(USERS_DB_FILE, 'r', encoding='utf-8') as f:
            users_db = json.load(f)
    except Exception as e:
        print(f"[INIT] Failed to read {USERS_DB_FILE}: {e}")

# Seed default user if empty
if not users_db:
    users_db['test@example.com'] = {
        'username': 'Test User',
        'password': generate_password_hash('Test1234')
    }
    print('[INIT] Added default test user: test@example.com / Test1234')


def save_users_db():
    try:
        with open(USERS_DB_FILE, 'w', encoding='utf-8') as f:
            json.dump(users_db, f, indent=2)
    except Exception as e:
        print(f"[ERROR] Could not save users DB: {e}")

# Load model
model = None
try:
    model = load_model('model.h5')
    print('[INIT] Loaded model.h5 successfully')
except Exception as e:
    print(f"[INIT] Warning: could not load model.h5: {e}")
    model = None

# Suppress TensorFlow logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = os.path.abspath(UPLOAD_FOLDER)

# Create upload folder if it doesn't exist
try:
    upload_path = app.config['UPLOAD_FOLDER']
    if os.path.isfile(upload_path):
        os.remove(upload_path)
        print(f"[INIT] Removed file that was blocking upload folder: {upload_path}")
    
    if not os.path.isdir(upload_path):
        os.makedirs(upload_path, exist_ok=True)
        print(f"[INIT] Created upload folder at: {upload_path}")
    else:
        print(f"[INIT] Upload folder already exists at: {upload_path}")
except Exception as e:
    print(f"[INIT] Warning: Could not ensure upload folder - {e}")

# Prediction function
# Set to True if model output is probability of REAL images (1=real, 0=fake).
# Set to False if model output is probability of FAKE images (1=fake, 0=real).
MODEL_PROBABILITY_IS_REAL = True

def predict_image(path, model_prob_is_real=False):
    try:
        print(f"[DEBUG] Loading image from: {path}")
        
        # Open and preprocess image
        img = Image.open(path)
        print(f"[DEBUG] Original image size: {img.size}, mode: {img.mode}")
        
        img = img.convert('RGB')
        print(f"[DEBUG] Converted to RGB")
        
        img = img.resize((224, 224))
        print(f"[DEBUG] Resized to 224x224")
        
        img_array = np.array(img, dtype=np.float32) / 255.0
        print(f"[DEBUG] Image array shape: {img_array.shape}, dtype: {img_array.dtype}")
        print(f"[DEBUG] Image array range: min={img_array.min()}, max={img_array.max()}")
        
        img_batch = np.expand_dims(img_array, axis=0)
        print(f"[DEBUG] Batch shape: {img_batch.shape}")
        
        # Make prediction
        print(f"[DEBUG] Model input shape expected: (None, 224, 224, 3)")
        print(f"[DEBUG] Running model.predict()...")
        prediction = model.predict(img_batch, verbose=0)
        print(f"[DEBUG] Prediction output shape: {prediction.shape}")
        print(f"[DEBUG] Prediction value: {prediction}")
        
        raw_score = float(prediction[0][0])
        print(f"[DEBUG] Raw model score: {raw_score}")

        # Interpret score based on model type
        if model_prob_is_real:
            real_score = raw_score
        else:
            real_score = 1.0 - raw_score

        fake_score = 1.0 - real_score
        if real_score >= 0.5:
            label = 'Real'
            confidence = round(real_score * 100, 2)
        else:
            label = 'Fake'
            confidence = round(fake_score * 100, 2)

        # Explanation
        if label == 'Real':
            if confidence >= 90:
                explanation = 'High confidence: model strongly indicates authentic image traits.'
            elif confidence >= 75:
                explanation = 'Moderate confidence: model indicates authentic characteristics, but some ambiguity exists.'
            else:
                explanation = 'Low confidence: model leans authentic, but this may be close to the decision boundary.'
        else:
            if confidence >= 90:
                explanation = 'High confidence: model strongly detects deepfake artifacts (blend, blur, lighting mismatches).'
            elif confidence >= 75:
                explanation = 'Moderate confidence: model detects suspicious manipulations, but further review is advised.'
            else:
                explanation = 'Low confidence: model indicates possible deepfake, but this could be subtle and uncertain.'

        print(f"[DEBUG] Result: {label}, Confidence: {confidence}%, Explanation: {explanation}")
        return label, confidence, explanation
        
    except Exception as e:
        import traceback
        print(f"[ERROR] Prediction failed: {e}")
        print(traceback.format_exc())
        raise

# Routes
from flask import Flask, render_template

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        if not email or not password:
            return render_template('login.html', mode='login', error='Please enter email and password')

        user = users_db.get(email)
        if user and check_password_hash(user['password'], password):
            session['user_email'] = email
            session['username'] = user['username']
            return redirect(url_for('home'))

        return render_template('login.html', mode='login', error='Invalid email or password')

    return render_template('login.html', mode='login')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not username or not email or not password or not confirm_password:
            return render_template('login.html', mode='signup', error='All fields are required')

        if email in users_db:
            return render_template('login.html', mode='signup', error='Email already registered')

        if password != confirm_password:
            return render_template('login.html', mode='signup', error='Passwords do not match')

        if len(password) < 6:
            return render_template('login.html', mode='signup', error='Password must be at least 6 characters')

        users_db[email] = {
            'username': username,
            'password': generate_password_hash(password)
        }
        save_users_db()

        session['user_email'] = email
        session['username'] = username
        return redirect(url_for('home'))

    return render_template('login.html', mode='signup')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/')
def home():
    if 'user_email' not in session:
        return redirect(url_for('login'))

    return render_template('index.html', username=session.get('username'))

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_email' not in session:
        return redirect(url_for('login'))

    if model is None:
        return render_template('result.html', error_message='Model not available. Contact administrator.', username=session.get('username'))
    
    try:
        if 'image' not in request.files:
            return render_template('result.html', error_message='No image part in request.', username=session.get('username'))

        file = request.files['image']

        if file.filename == '':
            return render_template('result.html', error_message='No file selected.', username=session.get('username'))

        # Save file with secure filename
        from werkzeug.utils import secure_filename
        filename = secure_filename(file.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        print(f"[DEBUG] Saving file to: {path}")
        file.save(path)
        print(f"[DEBUG] File saved successfully at: {path}")

        label, confidence, explanation = predict_image(path, MODEL_PROBABILITY_IS_REAL)

        return render_template('result.html', 
                               result=label, 
                               confidence=confidence,
                               explanation=explanation,
                               image_filename=filename,
                               username=session.get('username'))

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(tb)
        return render_template('result.html', error_message=f"Error: {e}", traceback=tb, username=session.get('username'))

if __name__ == '__main__':
    app.run(debug=False)