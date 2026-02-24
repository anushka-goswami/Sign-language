import cv2
import numpy as np
import mediapipe as mp
import csv, os, time, string
from utils import landmarks_to_feature

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
CSV_PATH = os.path.join(DATA_DIR, "gestures.csv")

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# Map keys to labels
LETTER_KEYS = {ord(ch): ch for ch in string.ascii_uppercase}  # A-Z
SPECIAL = {
    32: "space",   # spacebar
    ord('-'): "del",
    ord(';'): "speak",
   
    ord('1'): "love_you",
    ord('2'): "hate_you",
    ord('3'): "thank_you",
    ord('4'): "sorry",
ord('5'): "yes",
ord('6'): "no",
    ord('7'): "please",
    ord('8'): "hello",
    

}

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    current_label = None
    recording = False
    samples = 0

    # Header: label + 126 features (63 per hand × 2)
    header = ["label"] + [f"f{i}" for i in range(126)]
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            # Default empty features for 2 hands (padding if missing)
            feats = [np.zeros(63, dtype=np.float32), np.zeros(63, dtype=np.float32)]

            if res.multi_hand_landmarks:
                for i, hand_landmarks in enumerate(res.multi_hand_landmarks[:2]):
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )
                    # Extract features for this hand
                    feats[i] = landmarks_to_feature(hand_landmarks.landmark)

                if recording and current_label is not None:
                    # Concatenate both hands (always 126 features)
                    row = [current_label] + np.concatenate(feats).tolist()
                    with open(CSV_PATH, "a", newline="") as f:
                        csv.writer(f).writerow(row)
                    samples += 1

            # UI
            h, w, _ = frame.shape
            cv2.rectangle(frame, (0,0), (w, 100), (0,0,0), -1)
            cv2.putText(frame, f"Label: {current_label}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            cv2.putText(frame, f"Recording: {recording} | Samples: {samples}", (10,65), cv2.FONT_HERSHEY_SIMPLEX, 1, (200,255,200), 2)
            cv2.putText(frame, "Keys: A-Z=set label, [space]=space, -=del, ;=speak, r=toggle record, q=quit", (10,95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,255), 1)

            cv2.imshow("Collect Data", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            if k == ord('r'):
                recording = not recording
            if k in LETTER_KEYS:
                current_label = LETTER_KEYS[k]
            if k in SPECIAL:
                current_label = SPECIAL[k]

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
