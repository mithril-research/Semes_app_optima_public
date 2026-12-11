"""Durable display snapshots, independent of inspection/model loading."""
import hashlib
import json
import threading
import time
from pathlib import Path
from .runtime_cache import JsonFileCache


class OverviewViewStore:
    def __init__(self, directory):
        self.directory=Path(directory)
        self.lock=threading.RLock()
        self.writer=JsonFileCache()

    def _path(self, equipment, suffix='data'):
        key=hashlib.sha256(equipment.encode('utf-8')).hexdigest()
        return self.directory/(key+'.'+suffix+'.json')

    def _read(self, path):
        try:
            value=json.loads(path.read_text(encoding='utf-8'))
            return value if isinstance(value,dict) else None
        except (OSError,ValueError):
            return None

    @staticmethod
    def validate(payload, full=False):
        if payload.get('schema')!=1 or not isinstance(payload.get('data_id'),str) or not payload['data_id']:
            raise ValueError('조회 화면 저장 형식이 올바르지 않습니다.')
        if not isinstance(payload.get('layout'),dict) or full and not isinstance(payload.get('data'),dict):
            raise ValueError('조회 화면 자료가 올바르지 않습니다.')
        json.dumps(payload,allow_nan=False)

    def save(self, equipment, payload, full=True):
        self.validate(payload,full)
        with self.lock:
            value=dict(payload,equipment=equipment,saved_at=time.time())
            self.writer.write(self._path(equipment,'data' if full else 'layout'),value)
            if not (self.directory/'last.json').exists():self.writer.write(self.directory/'last.json',{'equipment':equipment})
        return {'saved':True,'data_id':payload['data_id']}

    def load(self, equipment):
        with self.lock:
            value=self._read(self._path(equipment))
            if not value or value.get('equipment')!=equipment:return None
            try:self.validate(value,True)
            except (ValueError,TypeError):return None
            layout=self._read(self._path(equipment,'layout'))
            if layout and layout.get('equipment')==equipment and layout.get('data_id')==value['data_id'] and layout.get('saved_at',0)>=value.get('saved_at',0):
                value['layout']=layout.get('layout') or value['layout']
            return value

    def active(self, equipment):
        with self.lock:self.writer.write(self.directory/'last.json',{'equipment':equipment})

    def metadata(self, registered):
        with self.lock:
            existing=[key for key in sorted(registered) if self._path(key).is_file()]
            last=(self._read(self.directory/'last.json') or {}).get('equipment')
            return {'equipment_ids':existing,'last_equipment':last if last in existing else max(existing,key=lambda key:self._path(key).stat().st_mtime_ns,default='')}

    def delete(self, equipment):
        with self.lock:
            for suffix in ['data','layout']:
                try:self._path(equipment,suffix).unlink()
                except FileNotFoundError:pass

    def clear(self):
        with self.lock:
            if self.directory.exists():
                for path in self.directory.glob('*.json'):path.unlink()
