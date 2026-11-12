"""Select app-local VC runtimes from the hash-locked Win7 wheel bundle.

Do not take msvcp140.dll from the build host's System32/PATH: a newer
redistributable can introduce APIs that do not exist on Windows 7.
No system or Python installation files are modified by this module.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import zipfile

RUNTIME_NAMES = ('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll')
WHEEL_SOURCES = {
    'msvcp140.dll': ('scikit-learn', 'sklearn/.libs/msvcp140.dll'),
    'vcruntime140_1.dll': ('pandas', 'pandas/_libs/window/vcruntime140_1.dll'),
}


def file_version(data):
    """Read VS_FIXEDFILEINFO; this is diagnostic metadata, not a trust check."""
    offset = data.find(b'\xbd\x04\xef\xfe\x00\x00\x01\x00')
    if offset < 0:
        raise RuntimeError('VC runtime has no VS_FIXEDFILEINFO version')
    ms, ls = struct.unpack_from('<II', data, offset + 8)
    return (ms >> 16, ms & 65535, ls >> 16, ls & 65535)


def _checker():
    path = Path(__file__).with_name('check_win7_compat.py')
    spec = importlib.util.spec_from_file_location('_win7_vc_compat', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_runtime(name, data):
    checker = _checker()
    try:
        pe = struct.unpack_from('<I', data, 0x3c)[0]
        if data[:2] != b'MZ' or data[pe:pe + 4] != b'PE\0\0':
            raise ValueError('not a PE binary')
        if struct.unpack_from('<H', data, pe + 4)[0] != 0x8664:
            raise ValueError('not x64')
        imports = checker._imports(data)
        if imports is None:
            raise ValueError('no PE import table')
        hits = [dll + '!' + function for (kind, dll), functions in imports.items()
                if kind == 'import' for function in functions
                if function.lower() in checker.WIN8_PLUS]
        if hits:
            raise ValueError('Windows 8+ imports: ' + ', '.join(hits))
        version = file_version(data)
        if version[0] != 14 or version[1] > 36:
            raise ValueError('outside the reviewed VC runtime versions: ' + str(version))
        return version
    except (ValueError, IndexError, struct.error) as exc:
        raise RuntimeError('Unsafe Windows 7 runtime {}: {}'.format(name, exc))


def prepare_runtime(repo, destination, python_home):
    """Copy three reviewed DLLs into a private build directory, never System32."""
    repo, destination, python_home = Path(repo), Path(destination), Path(python_home)
    wheels = repo / 'offline/win7/onnx'
    manifest = json.loads((wheels / 'manifest.json').read_text(encoding='utf-8'))
    packages = {entry['name']: entry for entry in manifest['packages']}
    selected, records = {}, []
    for name, (package_name, member) in WHEEL_SOURCES.items():
        entry = packages.get(package_name)
        if not entry:
            raise RuntimeError('Win7 runtime source wheel missing: ' + package_name)
        wheel = wheels / entry['file']
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != entry['sha256']:
            raise RuntimeError('Corrupt Win7 runtime source wheel: ' + str(wheel))
        with zipfile.ZipFile(wheel) as archive:
            data = archive.read(member)
        selected[name] = (data, str(wheel.name) + ':' + member)
    python_dll = python_home / 'vcruntime140.dll'
    if not python_dll.is_file():
        raise RuntimeError('Python 3.8 x64 runtime missing: {}. Repair the official Python 3.8 installation.'.format(python_dll))
    selected['vcruntime140.dll'] = (python_dll.read_bytes(), str(python_dll))
    # Validate every candidate before publishing any runtime file.
    for name in RUNTIME_NAMES:
        data, source = selected[name]
        version = validate_runtime(name, data)
        records.append(dict(file=name, version=list(version), source=source,
                            sha256=hashlib.sha256(data).hexdigest()))
    destination.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_NAMES:
        temporary = destination / (name + '.tmp')
        temporary.write_bytes(selected[name][0])
        os.replace(str(temporary), str(destination / name))
    (destination / 'runtime_manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    return {name: str(destination / name) for name in RUNTIME_NAMES}


def pin_binary_table(entries, runtime, ensure_root=True):
    """Replace all copies (including pandas subfolders), plus ensure root DLLs."""
    result, root_names = [], set()
    for target, source, kind in entries:
        # PyInstaller TOC names are Windows paths even when tested on Linux.
        name = str(target).replace('\\', '/').rsplit('/', 1)[-1].lower()
        if name in runtime:
            source = runtime[name]
        result.append((target, source, kind))
        if '/' not in str(target).replace('\\', '/'):
            root_names.add(name)
    for name, source in runtime.items() if ensure_root else ():
        if name not in root_names:
            result.append((name, source, 'BINARY'))
    return result
