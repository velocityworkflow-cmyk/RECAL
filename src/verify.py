"""Second check: offline speech-to-text confirms the wake phrase after the model fires."""
import json

import numpy as np

from .features import SAMPLE_RATE

PHRASE = "recall that"
# Restricting the vocabulary is fast. The extra entries give similar speech somewhere else to go.
GRAMMAR = [PHRASE, "recall", "that", "we call that", "call that", "[unk]"]


class PhraseVerifier:
    def __init__(self, model_name: str):
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        self._model = Model(model_name=model_name)  # downloads on first use
        self._recognizer = KaldiRecognizer
        self.heard = ""

    def confirm(self, audio: np.ndarray) -> bool:
        recognizer = self._recognizer(self._model, SAMPLE_RATE, json.dumps(GRAMMAR))
        silence = np.zeros(SAMPLE_RATE // 3, dtype=np.float32)
        audio = np.concatenate([silence, audio, silence])
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        texts = []
        if recognizer.AcceptWaveform(pcm):
            texts.append(json.loads(recognizer.Result()).get("text", ""))
        texts.append(json.loads(recognizer.FinalResult()).get("text", ""))
        self.heard = " ".join(t for t in texts if t)
        words = f" {self.heard} ".replace(" we call that ", " ")
        return f" {PHRASE} " in words
