from flask import Flask, render_template, request, jsonify, send_file
from PIL import Image
import numpy as np
import os
import io
import sqlite3
from datetime import datetime
import tensorflow as tf
from tensorflow.keras import layers
from fpdf import FPDF

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'crop_model.keras')
DB_PATH = os.path.join(os.path.dirname(__file__), 'predictions.db')
MODEL = None
MODEL_AVAILABLE = False
CLASS_NAMES = ['healthy', 'late_blight', 'leaf_spot', 'mosaic_virus']

DISEASES = {
    'healthy': {
        'name': 'Healthy Leaf',
        'confidence': 0.0,
        'description': 'Your crop appears healthy. Keep up the current watering and nutrient schedule.',
        'treatment': 'Maintain regular irrigation, balanced fertilization, and inspect leaves weekly for early signs of stress.',
        'prevention': 'Use crop rotation, monitor soil moisture, and avoid overwatering.'
    },
    'late_blight': {
        'name': 'Late Blight',
        'confidence': 0.0,
        'description': 'Late blight is a serious fungal disease that causes dark lesions and rapid tissue decay.',
        'treatment': 'Remove infected leaves immediately, improve airflow, and apply a copper-based or fungicidal treatment as directed.',
        'prevention': 'Avoid overhead irrigation, rotate crops, and remove plant debris after harvest.'
    },
    'leaf_spot': {
        'name': 'Leaf Spot',
        'confidence': 0.0,
        'description': 'Leaf spot causes circular brown spots and may reduce photosynthesis if left untreated.',
        'treatment': 'Prune affected foliage, improve spacing, and apply a recommended fungicide if the infection is spreading.',
        'prevention': 'Keep foliage dry, sanitize tools, and prevent overcrowding in the field.'
    },
    'mosaic_virus': {
        'name': 'Mosaic Virus',
        'confidence': 0.0,
        'description': 'Mosaic virus causes mottled discoloration and stunted growth in infected plants.',
        'treatment': 'Remove and destroy infected plants, control insect vectors, and use virus-free seedlings.',
        'prevention': 'Use certified disease-free seeds and manage insects that transmit the virus.'
    },
}

TELUGU_TRANSLATIONS = {
    'healthy': {
        'name': 'ఆరోగ్యకరమైన ఆకు',
        'description': 'మీ పంట ఆరోగ్యంగా ఉంది. ప్రస్తుతం నీటిని సముచితంగా నిర్వహించి పోషకాహారాన్ని సరైన రీతిలో అందించాలి.',
    },
    'late_blight': {
        'name': 'లేట్ బ్లైట్',
        'description': 'లేట్ బ్లైట్ ఒక తీవ్రమైన ఫంగస్ వ్యాధి, ఇది ఆకులపై నల్ల మచ్చలు మరియు వేగవంతమైన నాశనం కలిగిస్తుంది.',
    },
    'leaf_spot': {
        'name': 'లీఫ్ స్పాట్',
        'description': 'లీఫ్ స్పాట్ ఆకులపై సరిహద్దులేని గులాబీ బిందువులను కలిగిస్తుంది మరియు ఫోటోసింథసిస్‌ను తగ్గిస్తుంది.',
    },
    'mosaic_virus': {
        'name': 'మొజాయిక్ వైరస్',
        'description': 'మొజాయిక్ వైరస్ ఆకులను రంగు మార్పులతో మరియు వృద్ధిలో సమస్యలతో ప్రభావితం చేస్తుంది.',
    },
}


def get_prediction_messages(disease_key: str, confidence: float):
    disease = DISEASES[disease_key]
    telugu = TELUGU_TRANSLATIONS[disease_key]
    message_en = f"The crop is likely {disease['name']} with {confidence}% confidence. {disease['description']}"
    message_te = f"ఈ పంట {telugu['name']} ఉందని {confidence}% విశ్వాసంతో భావించవచ్చు. {telugu['description']}"
    return message_en, message_te


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            disease_key TEXT,
            disease_name TEXT,
            confidence REAL,
            description TEXT,
            treatment TEXT,
            prevention TEXT,
            message_en TEXT,
            message_te TEXT,
            image_url TEXT,
            image_path TEXT
        )
    ''')
    conn.commit()
    conn.close()


def save_prediction(disease_key: str, disease: dict, image_url: str, image_path: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        '''
        INSERT INTO predictions (
            created_at, disease_key, disease_name, confidence, description,
            treatment, prevention, message_en, message_te, image_url, image_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''',
        (
            datetime.utcnow().isoformat(),
            disease_key,
            disease['name'],
            disease['confidence'],
            disease['description'],
            disease['treatment'],
            disease['prevention'],
            disease['message_en'],
            disease['message_te'],
            image_url,
            image_path,
        )
    )
    conn.commit()
    row_id = cursor.lastrowid
    conn.close()
    return row_id


def get_prediction_history(limit: int = 15):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        '''
        SELECT id, created_at, disease_name, confidence, description, treatment, prevention, message_en, message_te, image_url
        FROM predictions
        ORDER BY id DESC
        LIMIT ?
        ''',
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            'id': row[0],
            'created_at': row[1],
            'disease_name': row[2],
            'confidence': row[3],
            'description': row[4],
            'treatment': row[5],
            'prevention': row[6],
            'message_en': row[7],
            'message_te': row[8],
            'image_url': row[9],
        }
        for row in rows
    ]


def get_prediction_by_id(prediction_id: int):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        '''
        SELECT id, created_at, disease_key, disease_name, confidence, description, treatment, prevention, message_en, message_te, image_url, image_path
        FROM predictions
        WHERE id = ?
        ''',
        (prediction_id,),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    return {
        'id': row[0],
        'created_at': row[1],
        'disease_key': row[2],
        'disease_name': row[3],
        'confidence': row[4],
        'description': row[5],
        'treatment': row[6],
        'prevention': row[7],
        'message_en': row[8],
        'message_te': row[9],
        'image_url': row[10],
        'image_path': row[11],
    }


def generate_pdf_report(prediction: dict):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 12, 'AI Crop Doctor Report', ln=1, align='C')
    pdf.ln(6)
    pdf.set_font('Arial', '', 12)
    pdf.cell(0, 8, f"Prediction ID: {prediction['id']}", ln=1)
    pdf.cell(0, 8, f"Created: {prediction['created_at']}", ln=1)
    pdf.cell(0, 8, f"Disease: {prediction['disease_name']}", ln=1)
    pdf.cell(0, 8, f"Confidence: {prediction['confidence']}%", ln=1)
    pdf.ln(4)
    pdf.multi_cell(0, 8, f"Description: {prediction['description']}")
    pdf.ln(2)
    pdf.multi_cell(0, 8, f"Treatment: {prediction['treatment']}")
    pdf.ln(2)
    pdf.multi_cell(0, 8, f"Prevention: {prediction['prevention']}")
    pdf.ln(6)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 8, 'Telugu message:', ln=1)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 8, prediction['message_te'])
    if prediction['image_path'] and os.path.exists(prediction['image_path']):
        try:
            pdf.ln(4)
            pdf.image(prediction['image_path'], w=160)
        except Exception:
            pass
    buffer = io.BytesIO()
    pdf.output(buffer)
    buffer.seek(0)
    return buffer


def simple_chatbot_response(message: str):
    message_lower = message.lower()
    for key in CLASS_NAMES:
        disease_name = DISEASES[key]['name'].lower()
        if disease_name in message_lower or key.replace('_', ' ') in message_lower:
            return {
                'reply': f"{DISEASES[key]['name']}: {DISEASES[key]['description']} Treatment: {DISEASES[key]['treatment']} Prevention: {DISEASES[key]['prevention']}"
            }
    if 'confidence' in message_lower:
        return {'reply': 'The confidence score indicates how sure the model is about the predicted disease.'}
    if 'weather' in message_lower:
        return {'reply': 'Use the weather panel to look up conditions by city name.'}
    return {'reply': 'Ask me about your crop disease, treatment, prevention or weather for the farm.'}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Only JPG, PNG, and JPEG files are allowed'}), 400

    image_path = save_upload(file)
    result = analyze_image(image_path)
    return jsonify(result)


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'jpg', 'jpeg', 'png'}


def save_upload(file) -> str:
    filename = f"{os.urandom(8).hex()}_{file.filename}"
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(path)
    return path


def ensure_model():
    global MODEL, MODEL_AVAILABLE
    if MODEL is not None:
        MODEL_AVAILABLE = True
        return

    if os.path.exists(MODEL_PATH):
        MODEL = tf.keras.models.load_model(MODEL_PATH)
    else:
        MODEL = build_model()
        MODEL.save(MODEL_PATH)

    MODEL_AVAILABLE = True


def build_model():
    model = tf.keras.Sequential([
        layers.Input(shape=(6,)),
        layers.Dense(16, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])
    X_train, y_train = generate_synthetic_data()
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=12, verbose=0)
    return model


def generate_synthetic_data():
    rng = np.random.default_rng(42)
    X = []
    y = []
    for _ in range(140):
        brightness = float(rng.uniform(0.2, 0.9))
        red = float(rng.uniform(0.1, 0.8))
        green = float(rng.uniform(0.1, 0.8))
        blue = float(rng.uniform(0.1, 0.8))
        saturation = float(rng.uniform(0.05, 0.65))
        contrast = float(rng.uniform(0.05, 0.8))

        if brightness < 0.4 and green < 0.45:
            label = 1
        elif saturation > 0.5 and blue < 0.45:
            label = 2
        elif red > 0.7 and green < 0.55:
            label = 3
        else:
            label = 0

        features = np.array([brightness, red, green, blue, saturation, contrast], dtype=np.float32)
        X.append(features)
        one_hot = np.zeros(len(CLASS_NAMES), dtype=np.float32)
        one_hot[label] = 1.0
        y.append(one_hot)

    return np.stack(X), np.stack(y)


def extract_features(image_path: str):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((128, 128))
    array = np.array(img, dtype=np.float32) / 255.0
    mean_rgb = array.mean(axis=(0, 1))
    mean_brightness = float(array.mean())
    saturation = float(np.mean(np.abs(array[..., 0] - array[..., 1]) + np.abs(array[..., 1] - array[..., 2])))
    contrast = float(np.std(array))
    return np.array([[mean_brightness, mean_rgb[0], mean_rgb[1], mean_rgb[2], saturation, contrast]], dtype=np.float32)


def analyze_image(image_path: str):
    ensure_model()
    features = extract_features(image_path)
    preds = MODEL.predict(features, verbose=0)[0]
    probs = preds / preds.sum()
    idx = int(np.argmax(probs))
    disease_key = CLASS_NAMES[idx]
    disease = DISEASES[disease_key].copy()
    disease['confidence'] = round(float(probs[idx]) * 100, 1)
    message_en, message_te = get_prediction_messages(disease_key, disease['confidence'])
    disease['message_en'] = message_en
    disease['message_te'] = message_te
    image_url = '/' + image_path.replace('\\', '/')
    disease['image_url'] = image_url

    prediction_id = save_prediction(disease_key, disease, image_url, image_path)

    return {
        'success': True,
        'disease': disease,
        'model': 'tensorflow',
        'prediction_id': prediction_id,
    }


@app.route('/history', methods=['GET'])
def history():
    limit = request.args.get('limit', 15, type=int)
    return jsonify({'history': get_prediction_history(limit)})


@app.route('/report/<int:prediction_id>', methods=['GET'])
def report(prediction_id):
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        return jsonify({'error': 'Prediction not found'}), 404
    pdf_buffer = generate_pdf_report(prediction)
    return send_file(
        pdf_buffer,
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f'crop_report_{prediction_id}.pdf',
    )


@app.route('/chatbot', methods=['POST'])
def chatbot():
    data = request.get_json() or {}
    message = data.get('message', '')
    if not message:
        return jsonify({'error': 'Message is required'}), 400
    return jsonify(simple_chatbot_response(message))


init_db()


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
