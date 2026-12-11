"""Equipment-local cooperative cancellation and pause state."""
import threading


class InspectionControl:
    def __init__(self):
        self.lock = threading.RLock()
        self.generations = {}
        self.paused = set()
        self.active = set()

    def snapshot(self, equipment):
        with self.lock:
            return (equipment, self.generations.setdefault(equipment, 0)) if equipment else None

    def stop_all(self):
        with self.lock:
            for equipment in list(self.generations):
                self.stop(equipment)
            self.paused.clear()

    def stop(self, equipment):
        with self.lock:
            self.generations[equipment] = self.generations.get(equipment, 0) + 1
            self.paused.discard(equipment)

    def cancelled(self, token):
        with self.lock:
            return bool(token and token[1] != self.generations.get(token[0], 0))

    def set_paused(self, equipment, paused):
        with self.lock:
            if paused:
                self.paused.add(equipment)
            else:
                self.paused.discard(equipment)

    def is_paused(self, equipment):
        with self.lock:
            return equipment in self.paused

    def begin(self, equipment):
        """Claim one equipment without blocking another equipment's worker."""
        with self.lock:
            if equipment in self.active:
                return False
            self.active.add(equipment)
            return True

    def finish(self, equipment):
        with self.lock:
            self.active.discard(equipment)

    def running(self):
        with self.lock:
            return bool(self.active)
