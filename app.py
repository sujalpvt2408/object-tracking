import os
import cv2
import uuid
import time
import base64
import numpy as np
import threading
from flask import Flask, request, jsonify, render_template, send_from_directory

app = Flask(__name__)

# Directory setup
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# In-memory stores
webcam_sessions = {}
video_tasks = {}

# Session clean-up thread (removes sessions inactive for > 5 minutes)
def cleanup_sessions_loop():
    while True:
        time.sleep(60)
        now = time.time()
        
        # Cleanup webcam sessions
        expired_webcam = [sid for sid, s in webcam_sessions.items() if now - s['last_active'] > 300]
        for sid in expired_webcam:
            webcam_sessions.pop(sid, None)
            
        # Cleanup video tasks older than 1 hour to free disk space
        expired_tasks = [tid for tid, t in list(video_tasks.items()) if now - t.get('created_at', 0) > 3600]
        for tid in expired_tasks:
            task = video_tasks.pop(tid, None)
            if task:
                # Delete files associated with the task
                try:
                    if 'input_path' in task and os.path.exists(task['input_path']):
                        os.remove(task['input_path'])
                    if 'output_path' in task and os.path.exists(task['output_path']):
                        os.remove(task['output_path'])
                    first_frame = os.path.join(UPLOAD_FOLDER, f"{task.get('video_id')}_first_frame.jpg")
                    if os.path.exists(first_frame):
                        os.remove(first_frame)
                except Exception as e:
                    print(f"Error cleaning files for task {tid}: {e}")

# Start clean-up thread
threading.Thread(target=cleanup_sessions_loop, daemon=True).start()

# Tracker creator helper
def create_tracker(tracker_type):
    if tracker_type == 'MIL':
        return cv2.TrackerMIL_create()
    elif tracker_type == 'KCF':
        return cv2.TrackerKCF_create()
    else: # Default to CSRT
        return cv2.TrackerCSRT_create()

# Image helper: base64 to OpenCV image
def decode_base64_image(base64_str):
    if ',' in base64_str:
        base64_str = base64_str.split(',')[1]
    img_data = base64.b64decode(base64_str)
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

@app.route('/')
def index():
    return render_template('index.html')

# --- LIVE WEBCAM API ENDPOINTS ---

@app.route('/api/webcam/init', methods=['POST'])
def init_webcam():
    try:
        data = request.json
        tracker_type = data.get('tracker_type', 'CSRT')
        bbox = data.get('bbox') # [x, y, w, h]
        image_b64 = data.get('image')
        
        if not bbox or not image_b64:
            return jsonify({'error': 'Missing bounding box or image data'}), 400
            
        img = decode_base64_image(image_b64)
        if img is None:
            return jsonify({'error': 'Invalid image data'}), 400
            
        tracker = create_tracker(tracker_type)
        # Bounding box format for OpenCV: (x, y, w, h)
        x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        success = tracker.init(img, (x, y, w, h))
        
        if not success:
            return jsonify({'error': 'Failed to initialize tracker with given region'}), 400
            
        session_id = str(uuid.uuid4())
        webcam_sessions[session_id] = {
            'tracker': tracker,
            'last_active': time.time()
        }
        
        return jsonify({'session_id': session_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/webcam/track', methods=['POST'])
def track_webcam():
    try:
        data = request.json
        session_id = data.get('session_id')
        image_b64 = data.get('image')
        
        if not session_id or not image_b64:
            return jsonify({'error': 'Missing session_id or image data'}), 400
            
        session = webcam_sessions.get(session_id)
        if not session:
            return jsonify({'error': 'Session expired or not found. Please re-initialize.'}), 404
            
        img = decode_base64_image(image_b64)
        if img is None:
            return jsonify({'error': 'Invalid image data'}), 400
            
        tracker = session['tracker']
        success, bbox = tracker.update(img)
        session['last_active'] = time.time()
        
        if success:
            return jsonify({
                'success': True,
                'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
            })
        else:
            return jsonify({'success': False})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# --- VIDEO FILE UPLOAD & TRACKING ENDPOINTS ---

@app.route('/api/video/upload', methods=['POST'])
def upload_video():
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file uploaded'}), 400
            
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
            
        video_id = str(uuid.uuid4())
        ext = os.path.splitext(file.filename)[1].lower()
        if not ext:
            ext = '.mp4'
            
        filename = f"{video_id}{ext}"
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)
        
        # Load video to extract first frame
        cap = cv2.VideoCapture(input_path)
        success, frame = cap.read()
        
        if not success:
            cap.release()
            os.remove(input_path)
            return jsonify({'error': 'Could not read uploaded video file'}), 400
            
        # Get dimensions
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        # Save first frame as JPEG
        first_frame_filename = f"{video_id}_first_frame.jpg"
        first_frame_path = os.path.join(app.config['UPLOAD_FOLDER'], first_frame_filename)
        cv2.imwrite(first_frame_path, frame)
        
        return jsonify({
            'video_id': video_id,
            'first_frame_url': f'/static/uploads/{first_frame_filename}',
            'width': width,
            'height': height
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def process_video_async(task_id, video_id, tracker_type, bbox, input_path, output_filename, output_path):
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            video_tasks[task_id]['status'] = 'failed'
            video_tasks[task_id]['error'] = 'Could not open input video file'
            return
            
        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or np.isnan(fps):
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Read the first frame to initialize the tracker
        success, frame = cap.read()
        if not success:
            cap.release()
            video_tasks[task_id]['status'] = 'failed'
            video_tasks[task_id]['error'] = 'Empty video file'
            return
            
        tracker = create_tracker(tracker_type)
        x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        tracker.init(frame, (x, y, w, h))
        
        # Attempt to create VideoWriter. Fall back to standard codecs if necessary.
        # Chrome/Firefox prefer mp4v or avc1 in mp4
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            # Fall back to Motion JPEG in AVI
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            output_filename = output_filename.replace('.mp4', '.avi')
            output_path = output_path.replace('.mp4', '.avi')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
        if not out.isOpened():
            cap.release()
            video_tasks[task_id]['status'] = 'failed'
            video_tasks[task_id]['error'] = 'Could not initialize video writer'
            return
            
        # Draw bounding box on first frame and write
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 4)
        out.write(frame)
        
        processed_frames = 1
        
        while True:
            success, frame = cap.read()
            if not success:
                break
                
            success, bbox_out = tracker.update(frame)
            if success:
                bx, by, bw, bh = int(bbox_out[0]), int(bbox_out[1]), int(bbox_out[2]), int(bbox_out[3])
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (255, 0, 0), 4)
            else:
                cv2.putText(frame, 'Object Lost', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
            out.write(frame)
            processed_frames += 1
            
            # Update progress
            progress = int((processed_frames / total_frames) * 100)
            video_tasks[task_id]['progress'] = min(progress, 99)
            
        cap.release()
        out.release()
        
        # Set task to complete
        video_tasks[task_id]['progress'] = 100
        video_tasks[task_id]['status'] = 'completed'
        video_tasks[task_id]['output_url'] = f'/static/uploads/{output_filename}'
        
    except Exception as e:
        video_tasks[task_id]['status'] = 'failed'
        video_tasks[task_id]['error'] = str(e)

@app.route('/api/video/track', methods=['POST'])
def start_video_tracking():
    try:
        data = request.json
        video_id = data.get('video_id')
        tracker_type = data.get('tracker_type', 'CSRT')
        bbox = data.get('bbox')
        
        if not video_id or not bbox:
            return jsonify({'error': 'Missing video_id or bounding box'}), 400
            
        input_filename = f"{video_id}.mp4"
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
        
        # Check if file exists, if not try other extension
        if not os.path.exists(input_path):
            # Scan directory for matching file
            found = False
            for file in os.listdir(app.config['UPLOAD_FOLDER']):
                if file.startswith(video_id) and not file.endswith('_first_frame.jpg'):
                    input_filename = file
                    input_path = os.path.join(app.config['UPLOAD_FOLDER'], file)
                    found = True
                    break
            if not found:
                return jsonify({'error': 'Video file not found'}), 404
                
        task_id = str(uuid.uuid4())
        output_filename = f"output_{video_id}.mp4"
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        
        # Initialize task info
        video_tasks[task_id] = {
            'video_id': video_id,
            'status': 'processing',
            'progress': 0,
            'input_path': input_path,
            'output_path': output_path,
            'created_at': time.time()
        }
        
        # Start background processing thread
        thread = threading.Thread(
            target=process_video_async,
            args=(task_id, video_id, tracker_type, bbox, input_path, output_filename, output_path)
        )
        thread.start()
        
        return jsonify({'task_id': task_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/video/status/<task_id>', methods=['GET'])
def get_video_status(task_id):
    task = video_tasks.get(task_id)
    if not task:
        return jsonify({'error': 'Task not found'}), 404
        
    return jsonify({
        'status': task['status'],
        'progress': task['progress'],
        'output_url': task.get('output_url'),
        'error': task.get('error')
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
