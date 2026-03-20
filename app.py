
import os
import shutil
import requests
from urllib.parse import quote
from dotenv import load_dotenv
from datetime import datetime
import csv
import json

# Force TensorFlow to use the CPU
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from flask import Flask, render_template, request, jsonify, redirect, url_for, send_from_directory, flash
from werkzeug.utils import secure_filename
import pandas as pd
from deepface import DeepFace
import logging

# --- Initial Setup ---
load_dotenv()
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] [%(levelname)s] - %(message)s')

# --- App Configuration ---
app = Flask(__name__, static_folder='static')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['DB_PATH'] = os.path.join(app.config['UPLOAD_FOLDER'], 'representations_vgg_face.pkl')
app.secret_key = os.getenv("SECRET_KEY", os.urandom(24))
DB_JSON_PATH = 'faces.json'
LOG_FILE = 'surveillance_log.csv'

# --- Environment Variables & Message Templates ---
WHATSAPP_API_KEY = os.getenv("WHATSAPP_API_KEY") # Admin's main API Key
ADMIN_PHONE_NUMBER = os.getenv("ADMIN_PHONE_NUMBER")

MESSAGE_PARENT_ALERT = os.getenv("MESSAGE_PARENT_ALERT", "Activity Alert: {user_name} was seen by the camera at {timestamp}.")
MESSAGE_ADMIN_UNKNOWN_USER = os.getenv("MESSAGE_ADMIN_UNKNOWN_USER", "SECURITY ALERT: {details} at {timestamp}")
MESSAGE_ADMIN_LOG = os.getenv("MESSAGE_ADMIN_LOG", "LOG: User '{user_name}' recognized at {timestamp}. Parent notified.")
MESSAGE_SYSTEM_STARTUP = os.getenv("MESSAGE_SYSTEM_STARTUP", "System Status: Online at {timestamp}")
MESSAGE_TEST_ALERT = os.getenv("MESSAGE_TEST_ALERT", "This is a test message from the Surveillance System, sent at {timestamp}.")

# --- Ensure Directories and Files Exist ---
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Timestamp', 'Event Type', 'Details'])

# --- WhatsApp & Logging Functions ---
def send_whatsapp_message(phone, text, api_key):
    if not api_key or not phone:
        logging.warning("WhatsApp API Key or phone number is missing for a notification. Skipping.")
        return
    try:
        encoded_text = quote(text)
        url = f"https://api.callmebot.com/whatsapp.php?phone={phone}&text={encoded_text}&apikey={api_key}"
        response = requests.get(url)
        response.raise_for_status()
        logging.info(f"Successfully sent WhatsApp message to {phone}.")
    except requests.exceptions.RequestException as e:
        logging.error(f"Failed to send WhatsApp message to {phone} using key ending in ...{api_key[-4:]}. Error: {e}")

def log_surveillance_event(event_type, details="N/A"):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, event_type, details])

# --- Pre-load Model ---
logging.info("Building and loading VGG-Face model into memory...")
DeepFace.build_model('VGG-Face')
logging.info("VGG-Face model loaded successfully.")

# --- Helper Functions ---
def get_user_data():
    if not os.path.exists(DB_JSON_PATH): return []
    with open(DB_JSON_PATH, 'r') as f:
        try: return json.load(f)
        except json.JSONDecodeError: return []

def save_user_data(data):
    with open(DB_JSON_PATH, 'w') as f: json.dump(data, f, indent=4)
    # Whenever user data is updated, the DeepFace model needs to be re-indexed.
    if os.path.exists(app.config['DB_PATH']):
        os.remove(app.config['DB_PATH'])
        logging.info("DeepFace representation model cache cleared for re-indexing.")

# --- Standard Routes ---
@app.route('/')
def index(): return render_template('index.html')

@app.route('/login', methods=['POST'])
def login(): return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard(): return render_template('dashboard.html', users=get_user_data())

@app.route('/admin')
def admin(): return render_template('admin.html', users=get_user_data())

@app.route('/registration')
def registration(): return render_template('registration.html')

@app.route('/surveillance')
def surveillance(): return render_template('surveillance.html')

@app.route('/manage-users')
def manage_users(): return render_template('manage_users.html', users=get_user_data())

# --- Log Viewer & Admin Actions ---
@app.route('/admin/log')
def view_log():
    log_data = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'r') as f:
            reader = csv.DictReader(f)
            log_data = sorted(list(reader), key=lambda r: r['Timestamp'], reverse=True)
    return render_template('log.html', log_data=log_data)

@app.route('/admin/log/download')
def download_log():
    return send_from_directory(os.getcwd(), LOG_FILE, as_attachment=True)

@app.route('/admin/test_notification', methods=['POST'])
def test_notification():
    if not ADMIN_PHONE_NUMBER or not WHATSAPP_API_KEY:
        flash("Cannot send: ADMIN_PHONE_NUMBER or WHATSAPP_API_KEY is not set in .env file.", "error")
    else:
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        test_message = MESSAGE_TEST_ALERT.format(timestamp=timestamp)
        send_whatsapp_message(ADMIN_PHONE_NUMBER, test_message, WHATSAPP_API_KEY)
        flash(f"Test notification sent to {ADMIN_PHONE_NUMBER}.", "info")
    return redirect(url_for('admin'))

# --- API Routes ---

@app.route('/api/register-family', methods=['POST'])
def register_family():
    try:
        data = request.form
        all_users = get_user_data()

        # --- Process Parent ---
        parent_name = data.get('parent_name')
        parent_api_key = data.get('parent_api_key')
        if not parent_name or not parent_api_key:
            return jsonify({'success': False, 'message': 'Parent Name and API Key are mandatory.'}), 400

        parent_id = secure_filename(parent_name.lower().replace(' ', '_'))
        if any(u['user_id'] == parent_id for u in all_users):
            return jsonify({'success': False, 'message': f'A user named "{parent_name}" already exists.'}), 409

        parent_images = request.files.getlist('parent_images')
        if not parent_images:
            return jsonify({'success': False, 'message': 'At least one image for the parent is required.'}), 400

        parent_dir = os.path.join(app.config['UPLOAD_FOLDER'], parent_id)
        os.makedirs(parent_dir, exist_ok=True)
        parent_image_paths = []
        for i, image in enumerate(parent_images):
            filename = f"{parent_id}_capture_{i+1}.jpg"
            image_path = os.path.join(parent_dir, filename)
            image.save(image_path)
            parent_image_paths.append(image_path)

        parent_entry = {
            'user_id': parent_id,
            'name': parent_name,
            'user_type': 'parent',
            'phone': data.get('parent_phone'),
            'api_key': parent_api_key,
            'image_paths': parent_image_paths
        }
        all_users.append(parent_entry)

        # --- Process Children ---
        children_data = json.loads(data.get('children_data', '[]'))
        for i, child in enumerate(children_data):
            child_name = child.get('name')
            if not child_name:
                continue

            child_id = secure_filename(child_name.lower().replace(' ', '_'))
            if any(u['user_id'] == child_id for u in all_users):
                logging.warning(f'Skipping child "{child_name}" because user ID already exists.')
                continue

            child_images = request.files.getlist(f'child_{i}_images')
            if not child_images:
                logging.warning(f'Skipping child "{child_name}" due to missing images.')
                continue

            child_dir = os.path.join(app.config['UPLOAD_FOLDER'], child_id)
            os.makedirs(child_dir, exist_ok=True)
            child_image_paths = []
            for j, image in enumerate(child_images):
                filename = f"{child_id}_capture_{j+1}.jpg"
                image_path = os.path.join(child_dir, filename)
                image.save(image_path)
                child_image_paths.append(image_path)

            child_entry = {
                'user_id': child_id,
                'name': child_name,
                'user_type': 'child',
                'parent_id': parent_id, # Link to parent
                'image_paths': child_image_paths
            }
            all_users.append(child_entry)

        save_user_data(all_users)
        return jsonify({'success': True, 'message': 'Family registered successfully!'})

    except Exception as e:
        logging.error(f"Family registration failed: {e}")
        return jsonify({'success': False, 'message': f'An internal error occurred: {e}'}), 500


@app.route('/api/unregister-user/<user_id>', methods=['DELETE'])
def unregister_user(user_id):
    all_users = get_user_data()
    user_to_remove = next((u for u in all_users if u.get('user_id') == user_id), None)
    if not user_to_remove:
        return jsonify({'success': False, 'message': 'User not found.'}), 404

    # Also remove any children linked to this parent
    users_to_keep = [u for u in all_users if u.get('user_id') != user_id and u.get('parent_id') != user_id]

    # Remove image directories
    user_dir = os.path.join(app.config['UPLOAD_FOLDER'], user_id)
    if os.path.exists(user_dir): shutil.rmtree(user_dir)
    
    if user_to_remove.get('user_type') == 'parent':
        children_to_remove = [u for u in all_users if u.get('parent_id') == user_id]
        for child in children_to_remove:
            child_dir = os.path.join(app.config['UPLOAD_FOLDER'], child['user_id'])
            if os.path.exists(child_dir): shutil.rmtree(child_dir)

    save_user_data(users_to_keep)
    return jsonify({'success': True, 'message': f'User {user_to_remove["name"]} and any linked children have been unregistered.'})


@app.route('/api/recognize', methods=['POST'])
def recognize_face():
    if 'image' not in request.files: return jsonify({'success': False, 'message': 'No image frame uploaded'}), 400
    
    image = request.files['image']
    temp_dir = 'temp_uploads'
    os.makedirs(temp_dir, exist_ok=True)
    # Use a more unique filename to prevent race conditions if ever needed
    image_path = os.path.join(temp_dir, secure_filename(f"frame_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"))
    image.save(image_path)

    all_users = get_user_data()
    if not all_users: 
        if os.path.exists(image_path): os.remove(image_path)
        return jsonify({'success': False, 'message': 'No faces registered in the system.'})

    response = None
    try:
        dfs = DeepFace.find(img_path=image_path, db_path=app.config['UPLOAD_FOLDER'], model_name='VGG-Face', distance_metric='cosine', enforce_detection=True, silent=True)
        
        # Process results
        known_identities = []
        unknown_faces_count = 0
        if isinstance(dfs, list):
            for df in dfs:
                if not df.empty and df.iloc[0]['distance'] <= 0.40:
                    user_id = os.path.basename(os.path.dirname(df.iloc[0]['identity']))
                    user_info = next((u for u in all_users if u.get('user_id') == user_id), None)
                    if user_info: 
                        known_identities.append(user_info)
                    else: 
                        unknown_faces_count += 1
                else:
                    unknown_faces_count += 1
        
        timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Handle unknown faces
        if unknown_faces_count > 0:
            details = f"{unknown_faces_count} unknown face(s) detected."
            if known_identities: details += f" Seen with: {', '.join([u['name'] for u in known_identities])}."
            log_surveillance_event("Unknown User Detected", details)
            send_whatsapp_message(ADMIN_PHONE_NUMBER, MESSAGE_ADMIN_UNKNOWN_USER.format(details=details, timestamp=timestamp_str), WHATSAPP_API_KEY)

        # Handle known faces and send notifications
        if known_identities:
            user = known_identities[0] # Focus on the most likely user
            log_surveillance_event("Recognized User", f"Name: {user['name']}")

            # Find the parent for notification
            if user.get('user_type') == 'parent':
                notification_target = user
            elif user.get('user_type') == 'child':
                parent_id = user.get('parent_id')
                notification_target = next((u for u in all_users if u.get('user_id') == parent_id), None)
            else: # Fallback for older data
                notification_target = user

            if notification_target and notification_target.get('api_key'):
                send_whatsapp_message(notification_target['phone'], MESSAGE_PARENT_ALERT.format(user_name=user['name'], timestamp=timestamp_str), notification_target['api_key'])
                # Also log to admin if it wasn't an unknown person event
                if not unknown_faces_count > 0:
                    send_whatsapp_message(ADMIN_PHONE_NUMBER, MESSAGE_ADMIN_LOG.format(user_name=user['name'], timestamp=timestamp_str), WHATSAPP_API_KEY)
            
            response = jsonify({'success': True, 'name': user['name'], 'user_type': user.get('user_type')})

        elif unknown_faces_count > 0:
            response = jsonify({'success': True, 'message': 'Unknown User Detected'})
        else:
            response = jsonify({'success': False, 'message': 'No conclusive face match found.'})

    except Exception as e:
        # Check for specific deepface error
        is_no_face_error = "Face could not be detected" in str(e) or "cannot be empty" in str(e)
        error_msg = "No face detected in the uploaded frame." if is_no_face_error else "An internal error occurred during recognition."
        log_event = "No Face Detected" if is_no_face_error else "Recognition Error"
        log_surveillance_event(log_event, str(e))
        response = jsonify({'success': False, 'message': error_msg})
    finally:
        # Cleanup the temporary image file
        if os.path.exists(image_path): os.remove(image_path)
    
    return response


# --- System Startup ---
if __name__ == '__main__':
    with app.app_context():
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        send_whatsapp_message(ADMIN_PHONE_NUMBER, MESSAGE_SYSTEM_STARTUP.format(timestamp=timestamp), WHATSAPP_API_KEY)
        log_surveillance_event("System Startup")
    app.run(debug=True, port=os.environ.get('PORT', 8080))
