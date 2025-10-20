from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import cv2, base64, eventlet
from deepface import DeepFace

app = Flask(__name__)
socketio = SocketIO(app)
cap = cv2.VideoCapture(0)

@app.route('/')
def index():
    return render_template('index.html')

# Background colors based on emotion
emotion_colors = {
    "happy": "#ffeb3b",
    "sad": "#3f51b5",
    "angry": "#f44336",
    "surprise": "#ff7043",
    "neutral": "#9e9e9e",
    "fear": "#9c27b0",
    "disgust": "#4caf50"
}

def capture_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (320, 240))

        try:
            result = DeepFace.analyze(frame, actions=['age', 'gender', 'emotion'], enforce_detection=False)

            # Handle single or list result format
            if isinstance(result, list):
                face = result[0]
            else:
                face = result

            age = face['age']
            gender = face['dominant_gender']
            emotion = face['dominant_emotion']

        except Exception:
            age = "N/A"
            gender = "N/A"
            emotion = "neutral"

        color = emotion_colors.get(emotion, "#9e9e9e")

        _, buffer = cv2.imencode('.jpg', frame)
        frame_data = base64.b64encode(buffer).decode('utf-8')

        socketio.emit('frame', {'image': frame_data, 'emotion': emotion, 'age': age, 'gender': gender, 'color': color})
        eventlet.sleep(0.1)

@socketio.on('connect')
def connect():
    socketio.start_background_task(capture_frames)

if __name__ == "__main__":
    print("Open your browser at http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000)
