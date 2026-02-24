import cv2, json, os, time
import numpy as np
import mediapipe as mp
from joblib import load
import pyttsx3

from utils import landmarks_to_feature, StableSignal, Debouncer

MODEL_DIR = "models"
clf = load(os.path.join(MODEL_DIR, "model.pkl"))
labels = json.load(open(os.path.join(MODEL_DIR, "label_set.json")))

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

speaker = pyttsx3.init()
speaker.setProperty('rate', 175)  # tweak if needed

# prediction stabilizers
stabilizer = StableSignal(window=9)
debouncer = Debouncer()

sentence = ""

def speak(text):
    if not text.strip():
        return
    speaker.say(text)
    speaker.runAndWait()

def main():
    global sentence
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        last_pred = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            stable_label = None
            if res.multi_hand_landmarks:
                hand_landmarks = res.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
                feat = landmarks_to_feature(hand_landmarks.landmark).reshape(1, -1)
                pred_id = clf.predict(feat)[0]
                pred_label = labels[pred_id]
                stabilizer.push(pred_label)
                stable_label = stabilizer.majority()
            else:
                stabilizer.push(None)
                stable_label = stabilizer.majority()

            emitted = debouncer.update(stable_label)

            # Handle emitted symbols
            if emitted is not None:
                if emitted == "space":
                    sentence += " "
                elif emitted == "del":
                    sentence = sentence[:-1]
                elif emitted == "speak":
                    speak(sentence)
                elif emitted is not None and len(emitted) == 1 and emitted.isalpha():
                    sentence += emitted

            # Draw UI
            h, w, _ = frame.shape
            cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
            cv2.putText(frame, f"Stable: {stable_label}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            cv2.putText(frame, f"Sentence: {sentence[-40:]}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1, (200,255,200), 2)
            cv2.putText(frame, "Show 'speak' gesture to read aloud. Press q to quit.", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,255), 2)

            cv2.imshow("Sign → Text → Speech", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
