"""Read sensor names without constructing a model or loading its weight arrays."""
from pathlib import Path
import threading
import numpy as np
from src import sensor_names as SN
from src.app.runtime_cache import ByteBoundedMap

_CACHE = ByteBoundedMap(max_bytes=1024*1024, max_entries=32)
_LOCK = threading.RLock()
_FIELDS = {'input_sensors': 'input_sensor_cols', 'recon_sensors': 'sensor_cols', 'io': 'io_cols'}


def artifact_sensor_catalog(folder):
    if not folder:
        return {}
    try:
        root = Path(folder)
        directories = [root] + [p for p in root.iterdir() if p.is_dir() and p.name.lower() in {f'dsv{i}' for i in range(1, 7)}]
        paths = set()
        for directory in directories:
            entries = list(directory.iterdir())
            for p in entries:
                if p.name.lower() == 'recon_meta.npz':
                    paths.add(p)
                elif p.suffix.lower() == '.onnx' and p.with_suffix('.npz').is_file():
                    paths.add(p.with_suffix('.npz'))
        paths = sorted(paths)
        signature = (SN.mapping_signature(), tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in paths))
    except (OSError, ValueError, TypeError):
        return {}
    with _LOCK:
        cached = _CACHE.get(signature)
        if cached is not None:
            return {field: list(names) for field, names in cached.items()}
    values = {field: set() for field in _FIELDS}
    for path in paths:
        try:
            # Model metadata is the same locally selected/trusted NPZ used by the
            # ONNX loader. Read only the name arrays, never weights/normalization.
            with np.load(path, allow_pickle=True) as metadata:
                for field, key in _FIELDS.items():
                    if key in metadata:
                        values[field].update(SN.name(name) for name in metadata[key].reshape(-1).tolist() if str(name))
        except (OSError, ValueError, KeyError, EOFError):
            continue
    result = {field: sorted(names) for field, names in values.items()}
    with _LOCK:
        _CACHE[signature] = result
    return {field: list(names) for field, names in result.items()}
