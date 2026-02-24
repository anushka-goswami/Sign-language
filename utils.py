import numpy as np

# 21 hand landmarks, each with (x, y, z). We'll flatten to 63 features after normalization.
# Normalization: translate so wrist is at origin, then divide by a scale (palm span).
WRIST = 0
INDEX_MCP = 5
PINKY_MCP = 17

def landmarks_to_feature(landmarks):
    # landmarks: list of 21 items, each with .x, .y, .z in [0,1] image coordinates from MediaPipe
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = pts[WRIST]
    pts -= wrist  # translate to wrist-origin

    # scale by approximate palm width (distance between Index MCP and Pinky MCP)
    span = np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP]) + 1e-6
    pts /= span

    return pts.flatten()  # 63-dim

class StableSignal:
    """Majority vote over a sliding window to stabilize predictions."""
    def __init__(self, window=7):
        self.window = window
        self.buf = []

    def push(self, label):
        self.buf.append(label)
        if len(self.buf) > self.window:
            self.buf.pop(0)

    def majority(self):
        if not self.buf:
            return None
        # Filter out None values before processing
        valid_labels = [label for label in self.buf if label is not None]
        if not valid_labels:
            return None
        vals, counts = np.unique(valid_labels, return_counts=True)
        return vals[np.argmax(counts)]

class Debouncer:
    """Emit a label only when it changes from None->X and then X->None (or different).
    Prevents repeated letters every frame."""
    def __init__(self):
        self.last_emitted = None
        self.current_hold = None

    def update(self, stable_label):
        # stable_label may be None
        emitted = None
        if stable_label != self.current_hold:
            # transitioned
            if self.current_hold is not None:
                # we just left a hold -> emit it once
                emitted = self.current_hold
            self.current_hold = stable_label
        return emitted
