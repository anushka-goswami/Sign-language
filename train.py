import os, csv, json
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump

DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "gestures.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

X, y = [], []
with open(CSV_PATH, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        y.append(row["label"])
        feats = [float(row[f"f{i}"]) for i in range(126)]
        X.append(feats)

X = np.array(X, dtype=np.float32)
y = np.array(y)

labels = sorted(list(set(y.tolist())), key=lambda s: (len(s), s))  # space/del/speak go last-ish
label_to_id = {lab: i for i, lab in enumerate(labels)}
y_ids = np.array([label_to_id[lab] for lab in y], dtype=np.int64)

X_train, X_test, y_train, y_test = train_test_split(X, y_ids, test_size=0.2, random_state=42, stratify=y_ids)

clf = KNeighborsClassifier(n_neighbors=7, weights="distance")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.3f}")
try:
    print(classification_report(y_test, y_pred, target_names=labels))
except Exception:
    pass

dump(clf, os.path.join(MODEL_DIR, "model.pkl"))
with open(os.path.join(MODEL_DIR, "label_set.json"), "w") as f:
    json.dump(labels, f, indent=2)

print("Saved model to models/model.pkl and labels to models/label_set.json")
