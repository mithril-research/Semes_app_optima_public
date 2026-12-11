"""Persistent nine-slot equipment registration and exact history scoping."""
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from src.app.runtime_cache import JsonFileCache


def equipment_id(value):
    return str(value or '').strip().upper()


def row_equipment(row):
    explicit = row.get('equipment') or row.get('tool')
    if explicit:
        return equipment_id(explicit)
    stem = str(row.get('wafer_id') or '')
    for separator in ('*', '_'):
        if separator in stem:
            return equipment_id(stem.split(separator, 1)[0])
    return equipment_id(stem)


def equipment_rows(rows, equipment=''):
    selected = equipment_id(equipment)
    return [r for r in rows if row_equipment(r) == selected] if selected else rows


class DuplicateEquipment(ValueError):
    def __init__(self, identifier, slot, registry):
        super().__init__(f'이미 등록된 설비 ID입니다: {identifier} (슬롯 {slot + 1}). 해당 슬롯에서 수정하거나 삭제하세요.')
        self.identifier, self.slot, self.registry = identifier, slot, registry


class EquipmentRegistry:
    """One registry per running server; atomic persistence survives restarts."""
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.cache = JsonFileCache()

    def load(self):
        def validate(data):
            slots = data.get('slots')
            if not isinstance(slots, list) or len(slots) != 9:
                raise ValueError('설비 등록 파일의 슬롯 구성이 올바르지 않습니다.')
            ids = [entry['id'] for entry in slots if entry]
            if len(ids) != len(set(ids)) or data.get('default_equipment', '') not in ['', *ids]:
                raise ValueError('설비 등록 파일의 기본 설비 또는 ID가 올바르지 않습니다.')
        with self.lock:
            return self.cache.read(self.path, default=lambda: {'slots': [None]*9, 'default_equipment': ''}, validate=validate)

    def _save(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=self.path.name + '.', dir=str(self.path.parent))
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as output:
                json.dump(data, output, ensure_ascii=False, indent=2)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, str(self.path))
            self.cache.invalidate()
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def folder(self, entry):
        value = str(entry.get('data_path') or '').strip()
        if not value:
            return None
        path = Path(value).expanduser()
        return path if path.is_absolute() else self.path.parent / path

    def chamber_paths(self, entry, check_exists=True):
        if 'chamber_paths' in entry:
            return {f'dsv{i}': entry['chamber_paths'].get(f'dsv{i}', '') for i in range(1, 7)}
        root = self.folder(entry)
        children = {}
        if root and check_exists:
            try:
                children = {p.name.lower(): p for p in root.iterdir()}
            except OSError:
                pass
        return {f'dsv{i}': str(children.get(f'dsv{i}', root / f'DSV{i}')) if root else ''
                for i in range(1, 7)}

    def configured_folders(self, entry):
        if 'chamber_paths' not in entry:
            root = self.folder(entry)
            return [(None, root)] if root else []
        return [(ch, self.folder({'data_path': path}))
                for ch, path in self.chamber_paths(entry).items() if path]

    def folder_owner(self, folder):
        path = Path(folder).resolve()
        for entry in self.load()['slots']:
            if entry:
                for _, root in self.configured_folders(entry):
                    root = root.resolve()
                    if path == root or root in path.parents:
                        return entry['id']
        return ''

    def set_inspection_enabled(self, identifier, enabled):
        with self.lock:
            data = self.load()
            entry = next((e for e in data['slots'] if e and e['id'] == equipment_id(identifier)), None)
            if entry is None:
                raise ValueError('등록된 설비를 선택하세요.')
            entry['inspection_enabled'] = bool(enabled)
            self._save(data)
            return data

    def scan_targets(self, exists=None, equipment=''):
        routes = self.scan_routes(exists=exists, equipment=equipment)
        return None if routes is None else [(ch, path) for owner, ch, path in routes]

    def scan_routes(self, exists=None, equipment=''):
        """None retains legacy settings; configured missing folders never fall back."""
        slots = self.load()['slots']
        selected = equipment_id(equipment)
        if selected and not any(e and e['id'] == selected for e in slots):
            raise ValueError('등록된 설비를 선택하세요.')
        entries = [e for e in slots if e and (e.get('data_path') or 'chamber_paths' in e)]
        if not entries:
            return None
        if selected:
            entries = [e for e in entries if e['id'] == selected]
        exists = exists or (lambda p: p.is_dir())
        targets = []
        for entry in entries:
            if 'chamber_paths' in entry:
                targets.extend((entry['id'], ch, path) for ch, path in self.configured_folders(entry) if exists(path))
                continue
            root = self.folder(entry)
            if not exists(root):
                continue
            # Root supports flat logs; immediate DSV folders support chamber layout.
            # Manual inspection reads recursively and deduplicates the root pass.
            try:
                children = sorted(root.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            targets.extend((entry['id'], p.name.lower(), p) for p in children
                           if re.fullmatch(r'dsv[1-6]', p.name.lower()) and p.is_dir())
            targets.append((entry['id'], None, root))
        return targets

    def register(self, slot, identifier, name, data_path='', chamber_paths=None):
        identifier, name = equipment_id(identifier), str(name or '').strip()
        if not isinstance(slot, int) or isinstance(slot, bool) or not 0 <= slot < 9:
            raise ValueError('설비 슬롯은 1~9번에서 선택하세요.')
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9_.-]{0,63}', identifier):
            raise ValueError('설비 ID는 영문·숫자·밑줄·점·하이픈으로 입력하세요 (최대 64자).')
        if len(name) > 80:
            raise ValueError('설비명은 80자 이내로 입력하세요. (생략 가능)')
        data_path = str(data_path or '').strip().strip('"')
        if '\x00' in data_path or len(data_path) > 4096:
            raise ValueError('데이터 폴더 경로를 확인하세요.')
        normalized = None
        if chamber_paths is not None:
            if not isinstance(chamber_paths, dict) or any(k not in {f'dsv{i}' for i in range(1, 7)} for k in chamber_paths):
                raise ValueError('DSV1~DSV6 폴더를 지정하세요.')
            normalized = {}
            for ch in (f'dsv{i}' for i in range(1, 7)):
                value = str(chamber_paths.get(ch) or '').strip().strip('"')
                if '\x00' in value or len(value) > 4096:
                    raise ValueError(f'{ch.upper()} 데이터 폴더 경로를 확인하세요.')
                normalized[ch] = value
        with self.lock:
            data = self.load()
            for i, entry in enumerate(data['slots']):
                if i != slot and entry and entry['id'] == identifier:
                    raise DuplicateEquipment(identifier, i, data)
            previous = data['slots'][slot]
            data['slots'][slot] = {'id': identifier, 'name': name, 'inspection_enabled': False}
            if previous and previous.get('id') == identifier and 'inspection_enabled' in previous:
                data['slots'][slot]['inspection_enabled'] = previous['inspection_enabled']
            if previous and 'favorite' in previous:
                data['slots'][slot]['favorite'] = previous['favorite']
            if normalized is not None:
                data['slots'][slot]['chamber_paths'] = normalized
            elif data_path:
                data['slots'][slot]['data_path'] = data_path
            roots = [p.resolve() for _, p in self.configured_folders(data['slots'][slot])]
            for index, root in enumerate(roots):
                for other in roots[:index]:
                    if root == other or root in other.parents or other in root.parents:
                        raise ValueError('한 설비의 챔버별 데이터 폴더는 서로 겹치지 않도록 지정하세요.')
            if not data['default_equipment'] or (previous and previous['id'] == data['default_equipment']):
                data['default_equipment'] = identifier
            self._save(data)
            return data

    def set_default(self, identifier):
        with self.lock:
            data = self.load()
            identifier = equipment_id(identifier)
            if not identifier or not any(e and e['id'] == identifier for e in data['slots']):
                raise ValueError('등록된 설비를 선택하세요.')
            data['default_equipment'] = identifier
            self._save(data)
            return data

    def set_favorite(self, identifier, favorite):
        if not isinstance(favorite, bool):
            raise ValueError('즐겨찾기 지정 여부를 확인하세요.')
        with self.lock:
            data = self.load()
            identifier = equipment_id(identifier)
            entry = next((e for e in data['slots'] if e and e['id'] == identifier), None)
            if entry is None:
                raise ValueError('등록된 설비를 선택하세요.')
            entry['favorite'] = favorite
            self._save(data)
            return data

    def remove(self, slot, identifier):
        if not isinstance(slot, int) or isinstance(slot, bool) or not 0 <= slot < 9:
            raise ValueError('설비 슬롯은 1~9번에서 선택하세요.')
        with self.lock:
            data = self.load()
            previous = data['slots'][slot]
            if previous is None:
                return data
            if previous['id'] != equipment_id(identifier):
                raise ValueError('설비 등록 정보가 변경되었습니다. 새로고침 후 다시 삭제하세요.')
            data['slots'][slot] = None
            if data['default_equipment'] == previous['id']:
                data['default_equipment'] = next((e['id'] for e in data['slots'] if e), '')
            self._save(data)
            return data
