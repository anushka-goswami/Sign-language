# Indian Sign Language (ISL) → Text → Speech

A full-featured **offline project** to recognize **Indian Sign Language (ISL) gestures** from your webcam, convert them into text, and optionally read the sentence aloud using offline text-to-speech (TTS). Supports gestures A–Z, `space`, `del`, `speak`, and custom gestures like `love_you`, `thank_you`, `sorry`, `yes`, `no`, `please`, `hello`.

---

## Features

* **Gesture recognition:** Detects ISL hand gestures using **MediaPipe Hands**.
* **RandomForest classifier:** Trained on collected gesture landmarks.
* **Real-time text generation:** Build sentences from detected gestures.
* **Text-to-speech (TTS):** Make the `"speak"` gesture to read aloud offline via **pyttsx3**.
* **Manual & auto-add:** Add gestures manually or automatically using thumb-index detection.
* **Prediction stabilizers:** Ensures only stable gestures are appended to the sentence using `StableSignal` and `Debouncer`.
* **PyQt5 GUI (optional):** Interactive interface with webcam feed, sentence display, and feedback.

---

## Installation

1. Clone the repository:

```bash
git clone <your-repo-url>
cd Sign_Language_Detection
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. Optional: Ensure your webcam works and lighting is sufficient.

---

## Collect Gesture Data (`collect_data.py`)

Run this script to record ISL gestures:

```bash
python collect_data.py
```

**Controls:**

* Press **A-Z** keys for letters.
* Press **space** for space.
* Press **-** for delete (`del`).
* Press **;** for speak (`speak` gesture).
* Press **r** to start/stop recording frames.
* Press **q** to quit.

Collected data is saved in:

```
data/gestures.csv
```

---

## Train Model (`train_model.py`)

Train a **RandomForest classifier** on your collected gestures:

```bash
python train_model.py
```

* Saves model to `models/gesture_model.pkl`.
* Saves label order to `models/label_set.json`.
* Uses your full gesture label set:

```
"A"-"Z", "del", "space", "speak", "love_you", "thank_you", "sorry", "yes", "no", "please", "hello"
```

**Notes:**

* Accuracy depends on lighting, camera angle, and data quality.
* Start with a small subset of gestures and gradually expand.

---

## Real-Time Inference & TTS (`infer_and_tts.py`)

Run this script to **recognize gestures from the webcam** and optionally read them aloud:

```bash
python infer_and_tts.py
```

**Features:**

* Detects hand landmarks using **MediaPipe Hands**.
* Predicts gestures using the trained model.
* Uses **StableSignal** and **Debouncer** to ensure stability.
* Handles special gestures:

  * `"space"` → adds a space.
  * `"del"` → deletes last character.
  * `"speak"` → reads the current sentence aloud.
* Press **q** to quit.

**TTS Settings:**

* `pyttsx3` speech rate is set to 175; adjust if needed.

---

## Folder Structure

```
Sign_Language_Detection/
│
├─ data/
│   └─ gestures.csv          # Collected gesture samples
│
├─ models/
│   ├─ gesture_model.pkl     # Trained RandomForest model
│   └─ label_set.json        # Label order
│
├─ main_auto.py              # Auto-add gesture version
├─ infer_and_tts.py          # Inference + TTS script
├─ collect_data.py           # Data collection script
├─ train_model.py            # Model training script
├─ fix_model.py              # Model compatibility fixer
├─ utils.py                  # Landmark processing, stabilizer, debouncer
└─ requirements.txt          # Python dependencies
```

---

## Supported Labels

```
"A","B","C","D","E","F","G","H","I","J","K","L","M",
"N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
"del","space","speak",
"love_you","thank_you","sorry","yes","no","please","hello"
```

---

## Notes

* Works best in good lighting and with a clear hand in front of the camera.
* Use lower webcam resolution if FPS is low.
* RandomForest is offline and simple; you may experiment with other classifiers.
* Start small and gradually expand gestures.

---

## Roadmap / Future Extensions

* Add **two-hand gestures** and numbers 0–9.
* Integrate a **small neural network** for improved accuracy.
* Add **language correction** or **auto-complete**.
* Export to **mobile platforms** using MediaPipe Tasks (Android/iOS).

---

## License

**MIT License** — free to use, no warranty.
