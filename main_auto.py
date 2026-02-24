
import sys
import cv2
import mediapipe as mp
import numpy as np
import time
from PyQt5.QtWidgets import QApplication, QLabel, QTextEdit, QPushButton, QVBoxLayout, QHBoxLayout, QWidget
from PyQt5.QtGui import QImage, QPixmap, QColor, QPalette, QKeyEvent
from PyQt5.QtCore import QTimer, Qt
from utils import landmarks_to_feature, StableSignal, Debouncer
import pyttsx3
import pickle

# -----------------------------
# Load your trained model
# -----------------------------
def load_model(model_path="models/gesture_model.pkl"):
    try:
        import joblib
        return joblib.load(model_path)
    except:
        with open(model_path, "rb") as f:
            return pickle.load(f)

model = load_model()

# -----------------------------
# MediaPipe Hands
# -----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# -----------------------------
# TTS function
# -----------------------------
def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

# -----------------------------
# Gesture processing helpers
# -----------------------------
def process_gesture(gesture):
    if gesture == "space": return " "
    elif gesture == "del": return "del"
    elif gesture == "speak": return "speak"
    return gesture

def detect_auto_add_gesture(hand_landmarks):
    if not hand_landmarks: return False
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    return thumb_tip.y < index_tip.y - 0.1

def add_letter_to_sentence(detected_gesture, sentence):
    processed = process_gesture(detected_gesture)
    if processed == "del":
        return (sentence[:-1] if sentence else ""), "🗑️ Deleted last character!"
    elif processed == "speak":
        if sentence:
            speak_text(sentence)
            return sentence, "🔊 Speech completed!"
        else:
            return sentence, "⚠️ No sentence to speak"
    else:
        sentence += processed
        return sentence, f"✅ Added '{processed}'!"

# -----------------------------
# Text wrapping
# -----------------------------
def wrap_text_expanding(text, max_width, font_scale=0.7):
    if not text: return [""]
    chars = list(text)
    lines, current_line = [], ""
    for char in chars:
        test_line = current_line + char
        (w, _), _ = cv2.getTextSize(test_line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        if w <= max_width: current_line = test_line
        else:
            if current_line: lines.append(current_line)
            current_line = char
    if current_line: lines.append(current_line)
    return lines if lines else [""]

# -----------------------------
# Main PyQt5 GUI
# -----------------------------
class SignLanguageApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🤟Sign Language Detection")
        self.setGeometry(100, 100, 1200, 700)
        # Use a very light background and dark text for projector visibility
        self.setStyleSheet("background-color: #FFFFFF;")

        # Webcam feed
        self.video_label = QLabel(self)
        self.video_label.setFixedSize(960, 540)
        self.video_label.setStyleSheet("border: 4px solid #444444; border-radius: 15px;")

        # Static instruction (UI, not drawn on camera)
        self.hold_label = QLabel("Hold for at least 5 sec for better accuracy", self)
        self.hold_label.setAlignment(Qt.AlignCenter)
        self.hold_label.setFixedHeight(60)
        # Large readable style for projector / UI
        self.hold_label.setStyleSheet("color: #000000; font-size: 26px; font-weight: bold; padding: 8px;")

        # Sentence box
        self.text_box = QTextEdit(self)
        self.text_box.setPlaceholderText("✏️ Your sentence will appear here...")
        self.text_box.setFixedHeight(180)
        # Larger font-size and dark text for projector readability
        self.text_box.setStyleSheet("""
            QTextEdit {background-color: #FFFFFF; color: #000000;
                       border: 2px solid #444444; border-radius: 12px;
                       padding: 12px; font-size: 28px; font-family: Arial;}
        """)
        self.text_box.setReadOnly(True)

        # Feedback
        self.feedback_label = QLabel("", self)
        self.feedback_label.setAlignment(Qt.AlignCenter)
        # Make feedback large and dark for projection
        self.feedback_label.setStyleSheet("color: #000000; font-size: 36px; font-weight: bold;")

        # Buttons (optional)
        self.speak_btn = QPushButton("🔊 Speak")
        self.delete_btn = QPushButton("🗑️ Delete")
        self.clear_btn = QPushButton("❌ Clear")
        for btn in [self.speak_btn, self.delete_btn, self.clear_btn]:
            # Light button background, dark text, larger font
            btn.setStyleSheet("""
                QPushButton {background-color: #E0E0E0; color: #000000; font-size: 22px;
                             border-radius: 12px; padding: 10px 16px; font-family: Arial;}
                QPushButton:hover {background-color: #D5D5D5;}
            """)

        # Layout
        right_layout = QVBoxLayout()
        right_layout.addWidget(self.text_box)
        right_layout.addWidget(self.feedback_label)
        right_layout.addWidget(self.speak_btn)
        right_layout.addWidget(self.delete_btn)
        right_layout.addWidget(self.clear_btn)
        right_layout.addStretch()

        # Left layout contains the static instruction label above the video feed
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.hold_label)
        left_layout.addWidget(self.video_label)

        main_layout = QHBoxLayout()
        main_layout.addLayout(left_layout)
        main_layout.addLayout(right_layout)
        self.setLayout(main_layout)

        # Camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        # Logic
        self.sentence = ""
        self.stable_signal = StableSignal(window=15)
        self.debouncer = Debouncer()
        self.last_detection_time = 0
        self.detection_cooldown = 1.5
        self.auto_add_cooldown = 2.0
        self.last_auto_add_time = 0
        self.feedback_message = ""
        self.feedback_time = 0
        self.feedback_duration = 2.0

        # Button actions
        self.speak_btn.clicked.connect(lambda: self.handle_manual_key("p"))
        self.delete_btn.clicked.connect(lambda: self.handle_manual_key("d"))
        self.clear_btn.clicked.connect(lambda: self.handle_manual_key("c"))

    # Keyboard shortcuts
    def keyPressEvent(self, event: QKeyEvent):
        key = event.text().lower()
        if key in ['s','p','d','c','q']:
            self.handle_manual_key(key)

    def handle_manual_key(self, key):
        if key == "s":  # manual add
          if self.stable_signal.majority() and len(self.stable_signal.buf) >= 10:
            detected = self.stable_signal.majority()
            self.sentence, feedback = add_letter_to_sentence(detected, self.sentence)
            self.feedback_label.setText(feedback)
            self.stable_signal.buf.clear()
            self.text_box.setPlainText(self.sentence)  # <<< Update text box
          else:
            self.feedback_label.setText("⚠️ Wait for stable gesture!")

        elif key == "p":
            self.sentence, feedback = add_letter_to_sentence("speak", self.sentence)
            self.feedback_label.setText(feedback)

        elif key == "d":
            self.sentence, feedback = add_letter_to_sentence("del", self.sentence)
            self.feedback_label.setText(feedback)
            self.text_box.setPlainText(self.sentence)  # <<< Update text box here

        elif key == "c":
            self.sentence = ""
            self.text_box.clear()  # <<< Clears text box
            self.feedback_label.setText("❌ Sentence cleared!")

        elif key == "q":
            self.close()


    # Main frame update
    def update_frame(self):
        
        ret, frame = self.cap.read()
        if not ret: return
        frame = cv2.flip(frame,1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        feats = [np.zeros(63), np.zeros(63)]
        
        if results.multi_hand_landmarks:
            
            for i, handLms in enumerate(results.multi_hand_landmarks[:2]):
                mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
                feats[i] = landmarks_to_feature(handLms.landmark)
            data = np.concatenate(feats).reshape(1,-1)
            try:
                pred = model.predict(data)[0]
                self.stable_signal.push(pred)
                stable_pred = self.stable_signal.majority()
                emitted = self.debouncer.update(stable_pred)
                current_time = time.time()
                if stable_pred:
                    if emitted and (current_time - self.last_detection_time) > self.detection_cooldown:
                        self.last_detection_time = current_time
                    # Auto-add gesture
                    if (current_time - self.last_auto_add_time) > self.auto_add_cooldown:
                        for handLms in results.multi_hand_landmarks:
                            if detect_auto_add_gesture(handLms):
                                detected = self.stable_signal.majority()
                                self.sentence, feedback = add_letter_to_sentence(detected, self.sentence)
                                self.feedback_label.setText(feedback)
                                self.text_box.setPlainText(self.sentence)
                                self.stable_signal.buf.clear()
                                self.last_auto_add_time = current_time
                                break
            except:
                pass
         # -----------------------------
# Overlay detected info on frame
# -----------------------------
            if self.stable_signal.buf:
                stable_pred = self.stable_signal.majority()
                stability = len(self.stable_signal.buf)

                # Current prediction (larger, dark for projector)
                cv2.putText(frame, f"Current: {stable_pred}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)

                # Stability (bigger and dark)
                stability_color = (0, 0, 0)
                cv2.putText(frame, f"Stability: {stability}/15", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, stability_color, 3)

                # Instructions (larger)
                cv2.putText(frame, "Thumbs up: Auto-add | S: Manual add | D: Delete | C: Clear | P: Speak",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)

                # Display feedback on frame (optional, in addition to PyQt label)
                if self.feedback_message and (time.time() - self.feedback_time) < self.feedback_duration:
                    cv2.putText(frame, self.feedback_message, (10, 150),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)


        # Display webcam feed in PyQt
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        qt_img = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img.rgbSwapped()))

    def closeEvent(self, event):
        self.cap.release()
        super().closeEvent(event)

if __name__=="__main__":
    app = QApplication(sys.argv)
    window = SignLanguageApp()
    window.show()
    sys.exit(app.exec_())
