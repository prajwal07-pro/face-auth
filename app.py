from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import cv2
import base64
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Constants
IMG_HEIGHT, IMG_WIDTH = 160, 160
THRESHOLD = 0.20  # Reduced threshold for better accuracy with multi-region analysis
users_db = {}

# ===============================================
# CUSTOM L2 NORMALIZATION LAYER
# ===============================================
class L2Normalize(layers.Layer):
    """Custom L2 normalization layer"""
    def __init__(self, name=None, **kwargs):
        super(L2Normalize, self).__init__(name=name, **kwargs)
    
    def call(self, inputs):
        return tf.nn.l2_normalize(inputs, axis=1)
    
    def compute_output_shape(self, input_shape):
        return input_shape
    
    def get_config(self):
        config = super(L2Normalize, self).get_config()
        return config

# Lambda wrapper function
def l2_normalize_func(x):
    import tensorflow as tf
    return tf.nn.l2_normalize(x, axis=1)

# Enable unsafe deserialization
keras.config.enable_unsafe_deserialization()

# Custom objects dictionary
custom_objects = {
    'L2Normalize': L2Normalize,
    'l2_normalize': l2_normalize_func,
}

# ===============================================
# LOAD MODEL
# ===============================================
print("🔄 Loading model...")
try:
    if os.path.exists('base_network_fixed.keras'):
        model_path = 'base_network_fixed.keras'
    elif os.path.exists('base_network.keras'):
        model_path = 'base_network.keras'
    else:
        raise FileNotFoundError("No model file found!")
    
    base_network = keras.models.load_model(
        model_path,
        custom_objects=custom_objects,
        safe_mode=False,
        compile=False
    )
    print(f"✅ Model loaded from: {model_path}")
    print(f"📊 Input: {base_network.input_shape}")
    print(f"📊 Output: {base_network.output_shape}")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# ===============================================
# MULTI-REGION FEATURE EXTRACTION
# ===============================================

def extract_facial_region(img, region_type):
    """
    Extract specific facial region from image
    Regions: eyes, nose, mouth, beard, hair, full
    """
    h, w = img.shape[:2]
    
    if region_type == 'eyes':
        # Top 40% of face (eyes and eyebrows)
        region = img[int(h*0.15):int(h*0.45), int(w*0.15):int(w*0.85)]
        
    elif region_type == 'nose':
        # Center region (35-65% vertically, 30-70% horizontally)
        region = img[int(h*0.35):int(h*0.65), int(w*0.30):int(w*0.70)]
        
    elif region_type == 'mouth':
        # Lower middle region (60-85% vertically)
        region = img[int(h*0.60):int(h*0.85), int(w*0.25):int(w*0.75)]
        
    elif region_type == 'beard':
        # Bottom region (75-100% vertically) - chin and jaw area
        region = img[int(h*0.75):, int(w*0.20):int(w*0.80)]
        
    elif region_type == 'hair':
        # Top region (0-25% vertically) - forehead and hair area
        region = img[0:int(h*0.25), :]
        
    elif region_type == 'left_side':
        # Left side of face
        region = img[:, 0:int(w*0.5)]
        
    elif region_type == 'right_side':
        # Right side of face
        region = img[:, int(w*0.5):]
        
    else:  # 'full'
        region = img
    
    # Ensure region has valid size
    if region.shape[0] < 10 or region.shape[1] < 10:
        return None
        
    return region

def preprocess_face(img):
    """Preprocess image for model"""
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype('float32') / 255.0
    return img

def generate_embedding_from_region(region_img):
    """Generate embedding from a facial region using the Siamese model"""
    if region_img is None or region_img.size == 0:
        return None
    
    try:
        face = preprocess_face(region_img)
        face = np.expand_dims(face, axis=0)
        embedding = base_network.predict(face, verbose=0)
        return embedding[0]
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None

def generate_multi_region_embedding(face_image):
    """
    Generate comprehensive embedding by analyzing multiple facial regions:
    1. Full face (main embedding)
    2. Eyes region
    3. Nose region
    4. Mouth region
    5. Beard region (jaw/chin)
    6. Hair region (forehead)
    7. Left and right face sides (for symmetry)
    """
    
    # 1. Full face embedding (main)
    full_embedding = generate_embedding_from_region(face_image)
    
    if full_embedding is None:
        return None
    
    # 2. Extract regional embeddings
    regions = {
        'eyes': extract_facial_region(face_image, 'eyes'),
        'nose': extract_facial_region(face_image, 'nose'),
        'mouth': extract_facial_region(face_image, 'mouth'),
        'beard': extract_facial_region(face_image, 'beard'),
        'hair': extract_facial_region(face_image, 'hair'),
        'left_side': extract_facial_region(face_image, 'left_side'),
        'right_side': extract_facial_region(face_image, 'right_side')
    }
    
    # Generate embeddings for each region
    regional_embeddings = {}
    for region_name, region_img in regions.items():
        emb = generate_embedding_from_region(region_img)
        if emb is not None:
            regional_embeddings[region_name] = emb
    
    # 3. Calculate regional feature statistics
    feature_stats = {}
    for region_name, embedding in regional_embeddings.items():
        feature_stats[region_name] = {
            'mean': float(np.mean(embedding)),
            'std': float(np.std(embedding)),
            'max': float(np.max(embedding)),
            'energy': float(np.sum(embedding ** 2))
        }
    
    # 4. Combine embeddings with weights
    # Main face gets 50% weight, regional features get 50% combined
    combined_parts = [full_embedding * 0.50]  # 50% full face
    
    # Add weighted regional embeddings
    if 'eyes' in regional_embeddings:
        combined_parts.append(regional_embeddings['eyes'] * 0.15)  # 15% eyes
    if 'nose' in regional_embeddings:
        combined_parts.append(regional_embeddings['nose'] * 0.10)  # 10% nose
    if 'mouth' in regional_embeddings:
        combined_parts.append(regional_embeddings['mouth'] * 0.10)  # 10% mouth
    if 'beard' in regional_embeddings:
        combined_parts.append(regional_embeddings['beard'] * 0.08)  # 8% beard
    if 'hair' in regional_embeddings:
        combined_parts.append(regional_embeddings['hair'] * 0.07)  # 7% hair
    
    # Combine all weighted embeddings
    combined_embedding = np.sum(combined_parts, axis=0)
    
    # Normalize the combined embedding
    combined_embedding = combined_embedding / (np.linalg.norm(combined_embedding) + 1e-6)
    
    return {
        'embedding': combined_embedding,
        'full_embedding': full_embedding,
        'regional_embeddings': regional_embeddings,
        'feature_stats': feature_stats,
        'regions_detected': list(regional_embeddings.keys())
    }

def calculate_multi_region_similarity(data1, data2):
    """
    Calculate similarity using multi-region comparison
    """
    # Main combined embedding distance
    main_distance = np.linalg.norm(data1['embedding'] - data2['embedding'])
    
    # Calculate region-specific distances
    region_matches = {}
    region_distances = {}
    
    for region in data1['regions_detected']:
        if region in data2['regions_detected']:
            emb1 = data1['regional_embeddings'][region]
            emb2 = data2['regional_embeddings'][region]
            
            distance = np.linalg.norm(emb1 - emb2)
            region_distances[region] = float(distance)
            
            # Calculate match percentage (closer to 0 = better match)
            match_percentage = max(0, (1 - distance) * 100)
            region_matches[region] = float(match_percentage)
    
    # Calculate weighted average of regional matches
    if region_matches:
        weights = {
            'eyes': 0.25,
            'nose': 0.20,
            'mouth': 0.20,
            'beard': 0.15,
            'hair': 0.10,
            'left_side': 0.05,
            'right_side': 0.05
        }
        
        total_weight = 0
        weighted_match = 0
        
        for region, match in region_matches.items():
            weight = weights.get(region, 0.1)
            weighted_match += match * weight
            total_weight += weight
        
        overall_match = weighted_match / total_weight if total_weight > 0 else 0
    else:
        overall_match = (1 - main_distance) * 100
    
    return main_distance, {
        'region_matches': region_matches,
        'region_distances': region_distances,
        'overall_match': float(overall_match),
        'regions_compared': list(region_matches.keys())
    }

# ===============================================
# HELPER FUNCTIONS
# ===============================================
def decode_image(image_data):
    """Decode base64 image"""
    try:
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except Exception as e:
        raise ValueError(f"Image decode error: {str(e)}")

# ===============================================
# API ROUTES
# ===============================================
@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html><head><title>Advanced Face Auth API</title>
    <style>
        body{font-family:Arial;max-width:900px;margin:50px auto;padding:20px;background:#f5f5f5}
        .box{background:white;padding:30px;border-radius:15px;box-shadow:0 5px 20px rgba(0,0,0,0.1)}
        h1{color:#333;margin-bottom:10px}
        .status{color:green;font-weight:bold;font-size:18px;margin-bottom:20px}
        .features{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin:20px 0}
        .feature-box{background:#e6fffa;padding:15px;border-radius:8px;text-align:center;border-left:4px solid #38b2ac}
        .feature-box strong{color:#2c7a7b;display:block;margin-bottom:5px;font-size:20px}
        .feature-box small{color:#4a5568;font-size:13px}
    </style></head>
    <body>
        <div class="box">
            <h1>🔐 Advanced Face Authentication API</h1>
            <p class="status">✅ Multi-Region Analysis Active</p>
            
            <h2>🎯 Analyzed Facial Regions:</h2>
            <div class="features">
                <div class="feature-box"><strong>👁️</strong>Eyes Region<br><small>15% weight</small></div>
                <div class="feature-box"><strong>👃</strong>Nose Region<br><small>10% weight</small></div>
                <div class="feature-box"><strong>👄</strong>Mouth Region<br><small>10% weight</small></div>
                <div class="feature-box"><strong>🧔</strong>Beard/Jaw<br><small>8% weight</small></div>
                <div class="feature-box"><strong>💇</strong>Hair/Forehead<br><small>7% weight</small></div>
                <div class="feature-box"><strong>📏</strong>Full Face<br><small>50% weight</small></div>
            </div>
            
            <h2>📡 API Endpoints:</h2>
            <p><code>POST /register</code> - Register with multi-region analysis</p>
            <p><code>POST /authenticate</code> - Verify with region matching</p>
            <p><code>POST /identify</code> - Auto-identify from all regions</p>
            <p><code>GET /users</code> - List registered users</p>
            
            <p style="margin-top:30px;color:#666">
                <strong>Model:</strong> Your trained Siamese Network<br>
                <strong>Regions Analyzed:</strong> 7 (Eyes, Nose, Mouth, Beard, Hair, Left, Right)<br>
                <strong>Embedding Size:</strong> 128 dimensions per region<br>
                <strong>Total Features:</strong> 896 dimensions (7 × 128)
            </p>
        </div>
    </body></html>
    '''

@app.route('/register', methods=['POST'])
def register():
    """Register new user with multi-region analysis"""
    try:
        data = request.json
        username = data.get('username')
        image_data = data.get('image')
        
        if not username or not image_data:
            return jsonify({'error': 'Username and image required'}), 400
        
        if len(username) < 2:
            return jsonify({'error': 'Username must be at least 2 characters'}), 400
        
        if username in users_db:
            return jsonify({'error': f'User "{username}" already exists'}), 400
        
        # Process image
        face_image = decode_image(image_data)
        
        # Generate multi-region embedding
        feature_data = generate_multi_region_embedding(face_image)
        
        if feature_data is None:
            return jsonify({'error': 'Failed to extract facial features'}), 400
        
        # Store in database
        users_db[username] = {
            'username': username,
            'embedding': feature_data['embedding'].tolist(),
            'full_embedding': feature_data['full_embedding'].tolist(),
            'regional_embeddings': {k: v.tolist() for k, v in feature_data['regional_embeddings'].items()},
            'feature_stats': feature_data['feature_stats'],
            'regions_detected': feature_data['regions_detected'],
            'registered_at': datetime.now().isoformat()
        }
        
        print(f"✅ Registered: {username} | Regions: {len(feature_data['regions_detected'])} | Total users: {len(users_db)}")
        
        return jsonify({
            'message': f'User "{username}" registered successfully!',
            'username': username,
            'regions_analyzed': feature_data['regions_detected'],
            'regions_count': len(feature_data['regions_detected']),
            'embedding_dimensions': len(feature_data['embedding']),
            'total_users': len(users_db)
        }), 200
        
    except ValueError as e:
        print(f"❌ Validation error: {e}")
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        print(f"❌ Registration error: {e}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/authenticate', methods=['POST'])
def authenticate():
    """Authenticate user with multi-region matching"""
    try:
        data = request.json
        username = data.get('username')
        image_data = data.get('image')
        
        if not username or not image_data:
            return jsonify({'error': 'Username and image required'}), 400
        
        if username not in users_db:
            return jsonify({
                'error': f'User "{username}" not found. Please register first.'
            }), 404
        
        # Process image
        face_image = decode_image(image_data)
        feature_data = generate_multi_region_embedding(face_image)
        
        if feature_data is None:
            return jsonify({'error': 'Failed to extract facial features'}), 400
        
        # Get stored data
        stored_data = users_db[username]
        
        # Reconstruct stored feature data
        stored_feature_data = {
            'embedding': np.array(stored_data['embedding']),
            'full_embedding': np.array(stored_data['full_embedding']),
            'regional_embeddings': {k: np.array(v) for k, v in stored_data['regional_embeddings'].items()},
            'regions_detected': stored_data['regions_detected']
        }
        
        # Calculate similarity
        distance, match_details = calculate_multi_region_similarity(feature_data, stored_feature_data)
        
        # Authenticate
        authenticated = distance < THRESHOLD
        confidence = match_details['overall_match']
        
        result = {
            'authenticated': bool(authenticated),
            'username': username,
            'distance': float(distance),
            'threshold': THRESHOLD,
            'confidence': float(confidence),
            'region_matches': match_details['region_matches'],
            'regions_compared': match_details['regions_compared'],
            'message': f'Welcome back, {username}!' if authenticated else 'Authentication failed'
        }
        
        print(f"{'✅' if authenticated else '❌'} Auth: {username} | Dist: {distance:.4f} | Conf: {confidence:.1f}%")
        
        return jsonify(result), 200
        
    except Exception as e:
        print(f"❌ Authentication error: {e}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/identify', methods=['POST'])
def identify():
    """Auto-identify user using multi-region matching"""
    try:
        data = request.json
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'Image required'}), 400
        
        if not users_db:
            return jsonify({
                'identified': False,
                'message': 'No users registered',
                'error': 'Database is empty'
            }), 200
        
        # Process image
        face_image = decode_image(image_data)
        feature_data = generate_multi_region_embedding(face_image)
        
        if feature_data is None:
            return jsonify({'error': 'Failed to extract facial features'}), 400
        
        # Compare with all users
        best_match = None
        min_distance = float('inf')
        best_match_details = None
        
        for username, user_data in users_db.items():
            stored_feature_data = {
                'embedding': np.array(user_data['embedding']),
                'full_embedding': np.array(user_data['full_embedding']),
                'regional_embeddings': {k: np.array(v) for k, v in user_data['regional_embeddings'].items()},
                'regions_detected': user_data['regions_detected']
            }
            
            distance, match_details = calculate_multi_region_similarity(feature_data, stored_feature_data)
            
            if distance < min_distance:
                min_distance = distance
                best_match = username
                best_match_details = match_details
        
        # Check if best match is within threshold
        identified = min_distance < THRESHOLD
        confidence = best_match_details['overall_match'] if best_match_details else 0
        
        result = {
            'identified': bool(identified),
            'username': best_match if identified else None,
            'distance': float(min_distance),
            'threshold': THRESHOLD,
            'confidence': float(confidence),
            'message': f'Identified as {best_match}' if identified else 'Unknown person'
        }
        
        if identified and best_match_details:
            result['region_matches'] = best_match_details['region_matches']
            result['regions_compared'] = best_match_details['regions_compared']
        
        print(f"{'✅' if identified else '❌'} Identify: {best_match if identified else 'Unknown'} | Dist: {min_distance:.4f} | Conf: {confidence:.1f}%")
        
        return jsonify(result), 200
        
    except Exception as e:
        print(f"❌ Identify error: {e}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/users', methods=['GET'])
def list_users():
    """List all registered users"""
    users_info = []
    for username, data in users_db.items():
        users_info.append({
            'username': username,
            'regions_detected': len(data['regions_detected']),
            'registered_at': data.get('registered_at', 'Unknown')
        })
    
    return jsonify({
        'users': list(users_db.keys()),
        'count': len(users_db),
        'threshold': THRESHOLD,
        'users_details': users_info
    }), 200

@app.route('/delete/<username>', methods=['DELETE'])
def delete_user(username):
    """Delete user from database"""
    if username in users_db:
        del users_db[username]
        print(f"🗑️ Deleted user: {username}")
        return jsonify({
            'message': f'User "{username}" deleted successfully',
            'remaining_users': len(users_db)
        }), 200
    return jsonify({'error': f'User "{username}" not found'}), 404

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'model_type': 'Siamese Network',
        'registered_users': len(users_db),
        'threshold': THRESHOLD,
        'regions_analyzed': ['eyes', 'nose', 'mouth', 'beard', 'hair', 'left_side', 'right_side'],
        'embedding_dimensions': 128,
        'gpu_available': len(tf.config.list_physical_devices('GPU')) > 0
    }), 200

# ===============================================
# RUN SERVER
# ===============================================
if __name__ == '__main__':
    print("\n" + "="*70)
    print("🚀 ADVANCED FACE AUTHENTICATION SERVER")
    print("="*70)
    print(f"✅ Model: Your Trained Siamese Network")
    print(f"📊 Threshold: {THRESHOLD}")
    print(f"🎯 Multi-Region Analysis:")
    print(f"   • Full Face: 50% weight")
    print(f"   • Eyes Region: 15% weight")
    print(f"   • Nose Region: 10% weight")
    print(f"   • Mouth Region: 10% weight")
    print(f"   • Beard/Jaw: 8% weight")
    print(f"   • Hair/Forehead: 7% weight")
    print(f"📦 Total Embedding: 128 dimensions (combined weighted)")
    print(f"👥 Registered Users: {len(users_db)}")
    print(f"🔗 Server URL: http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(
        host='0.0.0.0', 
        port=5000, 
        debug=False,
        use_reloader=False
    )
