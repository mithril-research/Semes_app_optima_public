"""Small runtime caches with external-file and revision invalidation."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import json
import os
import tempfile
import threading
import time


class JsonFileCache:
    def __init__(self):
        self.lock = threading.RLock()
        self.key = None
        self.value = None
        self.reads = 0
        self.hits = 0

    @staticmethod
    def signature(path):
        path = Path(path)
        try:
            stat = path.stat()
            return (str(path.absolute()), stat.st_dev, stat.st_ino, stat.st_size,
                    stat.st_mtime_ns, stat.st_ctime_ns)
        except FileNotFoundError:
            return (str(path.absolute()), None)

    def invalidate(self):
        with self.lock:
            self.key = None
            self.value = None

    def read(self, path, default=dict, validate=None):
        path = Path(path)
        with self.lock:
            for attempt in range(3):
                key = self.signature(path)
                if key == self.key:
                    self.hits += 1
                    return deepcopy(self.value)
                if key[-1] is None:
                    value = default()
                else:
                    value = json.loads(path.read_text(encoding='utf-8'))
                    self.reads += 1
                if key != self.signature(path):
                    continue
                if validate is not None:
                    validate(value)
                self.key, self.value = key, value
                return deepcopy(value)
            raise OSError('설정 파일이 변경 중입니다. 잠시 후 다시 시도하세요.')

    def write(self, path, value):
        path = Path(path)
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.tmp')
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                    json.dump(value, stream, ensure_ascii=False, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(name, path)
                self.invalidate()
            finally:
                if os.path.exists(name):
                    os.unlink(name)


class HistoryIndex:
    """Immutable row containers rebuilt once per history generation."""
    def __init__(self):
        self.snapshot = None
        self.builds = 0

    def get(self, history):
        # The caller holds the history lock while reading and building indexes.
        generation = (id(history['rows']), history.get('epoch'), history.get('revision', 0))
        if self.snapshot is not None and self.snapshot['generation'] == generation:
            return self.snapshot
        def row_equipment(row):
            explicit = row.get('equipment') or row.get('tool')
            stem = str(explicit or row.get('wafer_id') or '')
            if not explicit:
                for separator in ('*', '_'):
                    if separator in stem:
                        stem = stem.split(separator, 1)[0]
                        break
            return stem.strip().upper()
        ordered = history.get('sorted')
        if ordered is None:
            ordered = sorted(history['rows'].values(), key=lambda row: str(row.get('ts') or ''))
            history['sorted'] = ordered
        groups, owners = {}, {}
        for row in ordered:
            equipment = row_equipment(row)
            groups.setdefault(equipment, []).append(row)
            owners.setdefault(str(row.get('wafer_id')), equipment)
        self.snapshot = dict(generation=generation, rows=tuple(ordered),
                             equipment={key: tuple(value) for key, value in groups.items()},
                             owners=owners, matched={})
        self.builds += 1
        return self.snapshot


class JsonResponseCache:
    """Byte-bounded LRU; immutable payloads prevent caller mutations leaking."""
    def __init__(self, max_bytes=16*1024*1024, max_entries=128, clock=time.monotonic):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.clock = clock
        self.entries = OrderedDict()
        self.size = 0
        self.lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.size = 0

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            deadline, payload = entry
            if self.clock() >= deadline:
                self.size -= len(payload)
                del self.entries[key]
                self.misses += 1
                return None
            self.entries.move_to_end(key)
            self.hits += 1
        return json.loads(payload)

    def put(self, key, data, max_age):
        if max_age <= 0:
            return
        try:
            payload = json.dumps(data, ensure_ascii=False, allow_nan=False,
                                 separators=(',', ':')).encode('utf-8')
        except (TypeError, ValueError):
            return  # Optional acceleration must not change response semantics.
        if len(payload) > self.max_bytes:
            return
        with self.lock:
            previous = self.entries.pop(key, None)
            if previous:
                self.size -= len(previous[1])
            self.entries[key] = (self.clock()+max_age, payload)
            self.size += len(payload)
            while self.size > self.max_bytes or len(self.entries) > self.max_entries:
                _, (_, removed) = self.entries.popitem(last=False)
                self.size -= len(removed)


def cached_text_parser(parser, maxsize=16384):
    """Cache immutable parse results; normalize unhashable/None inputs as before."""
    from functools import lru_cache, wraps
    cached = lru_cache(maxsize=maxsize)(parser)
    @wraps(parser)
    def parse(value):
        return cached(str(value))
    parse.cache_info = cached.cache_info
    parse.cache_clear = cached.cache_clear
    return parse



def estimated_bytes(value, stop_after=None):
    """Conservative resident-size estimate without making a JSON copy."""
    import sys
    pending=[value];seen=set();total=0
    while pending:
        item=pending.pop();identity=id(item)
        if identity in seen:
            continue
        seen.add(identity);total+=sys.getsizeof(item)
        if stop_after is not None and total>stop_after:
            return total
        if isinstance(item,dict):
            pending.extend(item.keys());pending.extend(item.values())
        elif isinstance(item,(list,tuple,set,frozenset)):
            pending.extend(item)
        elif hasattr(item,'nbytes') and getattr(item,'base',None) is not None:
            pending.append(item.base)
    return total


class ByteBoundedMap:
    """TTL/LRU for response objects, bounded by estimated resident bytes and count."""
    def __init__(self,max_bytes=64*1024*1024,max_entries=16,ttl=60,clock=time.monotonic):
        self.max_bytes=max_bytes;self.max_entries=max_entries;self.ttl=ttl;self.clock=clock
        self.entries=OrderedDict();self.size=0;self.evictions=0;self.lock=threading.RLock()

    def clear(self):
        with self.lock:
            self.entries.clear();self.size=0

    def __len__(self):
        with self.lock:
            self._expire();return len(self.entries)

    def _expire(self):
        now=self.clock()
        for key in list(self.entries):
            if self.entries[key][0]<=now:
                _,size,_=self.entries.pop(key);self.size-=size;self.evictions+=1

    def __contains__(self,key):
        with self.lock:
            self._expire();return key in self.entries

    def __getitem__(self,key):
        with self.lock:
            self._expire();deadline,size,value=self.entries[key]
            self.entries.move_to_end(key);return value

    def get(self,key,default=None):
        try:return self[key]
        except KeyError:return default

    def pop(self,key,default=None):
        with self.lock:
            entry=self.entries.pop(key,None)
            if entry is None:return default
            self.size-=entry[1];return entry[2]

    def __setitem__(self,key,value):
        size=estimated_bytes(value,self.max_bytes)
        with self.lock:
            self._expire()
            previous=self.entries.pop(key,None)
            if previous:self.size-=previous[1]
            if size>self.max_bytes or self.max_bytes<=0 or self.max_entries<=0:
                return
            self.entries[key]=(self.clock()+self.ttl,size,value);self.size+=size
            while self.size>self.max_bytes or len(self.entries)>self.max_entries:
                _,(_,removed,_)=self.entries.popitem(last=False);self.size-=removed;self.evictions+=1


def trim_records(records,max_entries,max_bytes):
    """Keep the newest records fitting both budgets; oversized raw arrays stay on disk."""
    keep=set();total=0
    for key in reversed(list(records)):
        if max_entries>0 and len(keep)>=max_entries:
            break
        size=estimated_bytes(records[key],max_bytes if max_bytes>0 else None)
        if max_bytes>0 and total+size>max_bytes:
            continue
        keep.add(key);total+=size
    for key in list(records):
        if key not in keep:records.pop(key,None)
    return total
