"""Load the initial model once without holding a browser status request open."""
import threading
import weakref


class ModelStartup:
    def __init__(self):
        self._lock = threading.RLock()
        self._thread = None
        self._record = None
        self.requested = threading.Event()

    def _status(self, engine):
        record = self._record
        if record is None or record['engine']() is not engine:
            return {'loading': False, 'phase': 'idle', 'error': None}
        return {'loading': record['phase'] in ('loading', 'restoring'),
                'phase': record['phase'], 'error': record['error']}

    def status(self, engine):
        with self._lock:
            return self._status(engine)

    def request(self, engine, load):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._status(engine)
            if self._record is not None and self._record['engine']() is engine:
                return self._status(engine)
            self.requested.set()
            record = {'engine': weakref.ref(engine), 'phase': 'loading', 'error': None}
            self._record = record
            self._thread = threading.Thread(target=self._run, args=(engine, load, record),
                                            name='initial-model-load', daemon=True)
            self._thread.start()
            return self._status(engine)

    def _run(self, engine, load, record):
        def phase(value):
            with self._lock:
                record['phase'] = value
        try:
            load(engine, phase)
            phase('ready')
        except Exception as error:
            with self._lock:
                record.update(phase='error', error=str(error))
