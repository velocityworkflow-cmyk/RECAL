"""OBS WebSocket v5: SaveReplayBuffer with cooldown and reconnect."""
import logging
import time

import obsws_python as obs
from obsws_python.error import OBSSDKRequestError

from .clips import last_clip

# obsws-python logs the password at INFO and dumps tracebacks on refused connections.
logging.getLogger("obsws_python").setLevel(logging.CRITICAL + 1)

SAVED, COOLDOWN, INACTIVE, ERROR = "saved", "cooldown", "inactive", "error"


class ObsClient:
    def __init__(self, host="localhost", port=4455, password="", cooldown=4.0,
                 timeout=3.0, client_factory=obs.ReqClient, clock=time.monotonic):
        self._params = dict(host=host, port=int(port), password=password, timeout=timeout)
        self.cooldown = cooldown
        self._factory = client_factory
        self._clock = clock
        self._client = None
        self._last_save = float("-inf")
        self.last_error = ""
        self.previous_clip = ""

    def connect(self) -> bool:
        self.close()
        try:
            self._client = self._factory(**self._params)
            return True
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            return False

    @property
    def params(self) -> dict:
        return dict(self._params)

    def close(self):
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception:
                pass
            self._client = None

    def replay_active(self) -> bool:
        """Raises if OBS cannot be reached, after one reconnect attempt."""
        for attempt in (1, 2):
            if self._client is None and not self.connect():
                continue
            try:
                return bool(self._client.get_replay_buffer_status().output_active)
            except OBSSDKRequestError:
                raise
            except Exception as e:       # stale socket, e.g. OBS restarted
                self.last_error = f"{type(e).__name__}: {e}"
                self.close()
        raise ConnectionError(self.last_error)

    def save_replay(self) -> str:
        if self._clock() - self._last_save < self.cooldown:
            return COOLDOWN
        try:
            # The status call also flushes out dead connections before we save.
            if not self.replay_active():
                return INACTIVE
            self.previous_clip = last_clip(self._client)
            self._client.save_replay_buffer()
        except Exception as e:
            # Not retried: the save may already have reached OBS.
            self.last_error = f"{type(e).__name__}: {e}"
            if not isinstance(e, OBSSDKRequestError):
                self.close()
            return ERROR
        self._last_save = self._clock()
        return SAVED
