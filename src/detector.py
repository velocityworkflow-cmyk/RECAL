"""CPU-only ONNX wake-word detector with consecutive-hit smoothing."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .features import INPUT_SHAPE, log_mel, to_float


def make_session(model_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Spinning threads burn CPU between inferences.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])


class WakeWordDetector:
    def __init__(self, model_path, threshold=0.85, consecutive_hits=2, min_rms=0.003):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model not found: {model_path}. Train it first (see README).")
        self.session = make_session(str(model_path))
        inp = self.session.get_inputs()[0]
        if tuple(inp.shape[1:]) != INPUT_SHAPE[1:]:
            raise ValueError(f"Model input {inp.shape} does not match features {INPUT_SHAPE}")
        self.input_name = inp.name
        self.threshold = threshold
        self.consecutive_hits = consecutive_hits
        self.min_rms = min_rms
        self.reset()

    def reset(self):
        self._hits = 0
        self._armed = True

    def score(self, window: np.ndarray) -> float:
        x = to_float(window)
        # Per-window CMVN scales faint hiss up to speech level, so gate silence first.
        if np.std(x) < self.min_rms:
            return 0.0
        logits = self.session.run(None, {self.input_name: log_mel(window)})[0][0]
        exp = np.exp(logits - logits.max())
        return float(exp[1] / exp.sum())

    def update(self, score: float) -> bool:
        """Feed one score. Returns True once per detection."""
        if score < self.threshold:
            self.reset()
            return False
        self._hits += 1
        if self._armed and self._hits >= self.consecutive_hits:
            self._armed = False      # re-arms only after the score drops
            return True
        return False

    def process(self, window: np.ndarray) -> tuple[float, bool]:
        score = self.score(window)
        return score, self.update(score)
