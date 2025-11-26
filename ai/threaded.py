# ai/threaded.py
import threading, traceback

class ThreadedTrainer:
    def __init__(self, training_fn, *args, **kwargs):
        self.training_fn = training_fn
        self.args = args; self.kwargs = kwargs
        self._lock = threading.Lock()
        self._progress = {"percent":0.0,"history":[],"status":"idle","done":False,"extra":{}}
        self._thread = None

    def start(self):
        if self.is_running(): return False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start(); return True

    def _run(self):
        try:
            self._update(status="running", percent=0.0, done=False)
            # training_fn expected to call callback passed to it
            self.training_fn(self._update, *self.args, **self.kwargs)
            self._update(status="finished", percent=1.0, done=True)
        except Exception as e:
            tb = traceback.format_exc()
            self._update(status=f"error:{e}", extra={"trace":tb}, done=True)

    def _update(self, **kwargs):
        with self._lock:
            for k,v in kwargs.items():
                if k == 'history':
                    self._progress['history'] = list(v)
                elif k == 'extra':
                    self._progress['extra'].update(v)
                else:
                    self._progress[k] = v

    def get_progress(self):
        with self._lock:
            return dict(self._progress)

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()
