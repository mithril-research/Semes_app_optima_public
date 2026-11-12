import hashlib
import importlib.util
import json
from pathlib import Path
import struct
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('win7_vc', ROOT / 'src/app/win7_vc_runtime.py')
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def fake_pe(function='CreateFileW', machine=0x8664, minor=29):
    """A real PE import table, not an executable native-code fixture."""
    data = bytearray(2048)
    data[:2] = b'MZ'
    struct.pack_into('<I', data, 0x3c, 0x80)
    data[0x80:0x84] = b'PE\0\0'
    struct.pack_into('<HH', data, 0x84, machine, 1)
    struct.pack_into('<H', data, 0x94, 240)
    struct.pack_into('<H', data, 0x98, 0x20b)
    struct.pack_into('<II', data, 0x108 + 8, 0x1000, 40)
    struct.pack_into('<III', data, 0x188 + 12, 0x1000, 0x600, 0x200)
    struct.pack_into('<IIIII', data, 0x200, 0x1100, 0, 0, 0x1080, 0x1100)
    data[0x280:0x28d] = b'kernel32.dll\0'
    struct.pack_into('<Q', data, 0x300, 0x1140)
    name = function.encode() + b'\0'
    data[0x342:0x342 + len(name)] = name
    struct.pack_into('<IIII', data, 0x400, 0xfeef04bd, 0x10000, (14 << 16) | minor, 30139 << 16)
    return bytes(data)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wheels = self.root / 'offline/win7/onnx'
        self.wheels.mkdir(parents=True)
        packages = []
        for name, (package, member) in runtime.WHEEL_SOURCES.items():
            wheel = self.wheels / (package + '.whl')
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr(member, fake_pe())
            packages.append(dict(name=package, file=wheel.name, sha256=hashlib.sha256(wheel.read_bytes()).hexdigest()))
        (self.wheels / 'manifest.json').write_text(json.dumps({'packages': packages}))
        self.python = self.root / 'Python38'
        self.python.mkdir()
        (self.python / 'vcruntime140.dll').write_bytes(fake_pe())
        self.destination = self.root / 'private-runtime'

    def test_private_runtime_is_verified_and_system_files_untouched(self):
        before = (self.python / 'vcruntime140.dll').read_bytes()
        result = runtime.prepare_runtime(self.root, self.destination, self.python)
        self.assertEqual(set(result), set(runtime.RUNTIME_NAMES))
        self.assertEqual((self.python / 'vcruntime140.dll').read_bytes(), before)
        manifest = json.loads((self.destination / 'runtime_manifest.json').read_text())
        self.assertEqual(len(manifest), 3)
        for row in manifest:
            self.assertEqual(row['sha256'], hashlib.sha256(Path(result[row['file']]).read_bytes()).hexdigest())

    def test_corrupt_wheel_rejected_before_publishing(self):
        next(self.wheels.glob('*.whl')).write_bytes(b'corrupt')
        with self.assertRaisesRegex(RuntimeError, 'Corrupt'):
            runtime.prepare_runtime(self.root, self.destination, self.python)
        self.assertFalse(self.destination.exists())

    def test_createfile2_rejected_even_with_valid_wheel_hash(self):
        wheel = self.wheels / 'scikit-learn.whl'
        with zipfile.ZipFile(wheel, 'w') as archive:
            archive.writestr(runtime.WHEEL_SOURCES['msvcp140.dll'][1], fake_pe('CreateFile2'))
        manifest = json.loads((self.wheels / 'manifest.json').read_text())
        manifest['packages'][0]['sha256'] = hashlib.sha256(wheel.read_bytes()).hexdigest()
        (self.wheels / 'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(RuntimeError, 'CreateFile2'):
            runtime.prepare_runtime(self.root, self.destination, self.python)
        self.assertFalse(self.destination.exists())

    def test_wrong_architecture_and_unreviewed_version_rejected(self):
        for data in [fake_pe(machine=0x14c), fake_pe(minor=50), b'not a PE file']:
            with self.subTest():
                with self.assertRaises(RuntimeError):
                    runtime.validate_runtime('msvcp140.dll', data)

    def test_all_runtime_copies_are_pinned_and_root_files_present(self):
        mapping = {name: '/private/' + name for name in runtime.RUNTIME_NAMES}
        table = [('MSVCP140.dll', '/System32/msvcp140.dll', 'BINARY'),
                 ('pandas\\_libs\\window\\msvcp140.dll', '/old/msvcp140.dll', 'BINARY'),
                 ('other.pyd', '/package/other.pyd', 'EXTENSION')]
        result = runtime.pin_binary_table(table, mapping)
        self.assertEqual(result[0][1], mapping['msvcp140.dll'])
        self.assertEqual(result[1][1], mapping['msvcp140.dll'])
        self.assertEqual(result[2], table[2])
        self.assertTrue(all(any(target.lower() == name for target, _, _ in result) for name in mapping))
        data = runtime.pin_binary_table([('pandas/msvcp140.dll', '/old', 'DATA')], mapping, ensure_root=False)
        self.assertEqual(data, [('pandas/msvcp140.dll', mapping['msvcp140.dll'], 'DATA')])

    def test_real_bundled_dlls_pass_static_review(self):
        wheels = ROOT / 'offline/win7/onnx'
        manifest = json.loads((wheels / 'manifest.json').read_text())
        packages = {p['name']: p for p in manifest['packages']}
        for name, (package, member) in runtime.WHEEL_SOURCES.items():
            with self.subTest(dll=name):
                wheel = wheels / packages[package]['file']
                self.assertEqual(hashlib.sha256(wheel.read_bytes()).hexdigest(), packages[package]['sha256'])
                with zipfile.ZipFile(wheel) as archive:
                    version = runtime.validate_runtime(name, archive.read(member))
                self.assertEqual(version[0], 14)

    def test_spec_pins_binary_and_data_dlls_after_analysis(self):
        mapping = {name: '/reviewed/' + name for name in runtime.RUNTIME_NAMES}
        hooks = ModuleType('PyInstaller.utils.hooks')
        hooks.collect_all = lambda package: ([], [], [])
        helper = SimpleNamespace(prepare_runtime=lambda *args: mapping,
                                 pin_binary_table=runtime.pin_binary_table)
        analysis = SimpleNamespace(
            binaries=[('msvcp140.dll', '/host/new-msvcp140.dll', 'BINARY')],
            datas=[('pandas/_libs/window/msvcp140.dll', '/host/other.dll', 'DATA')],
            pure=[], scripts=[])
        collected = []
        scope = dict(SPECPATH=str(ROOT / 'src/app'), Analysis=lambda *args, **kwargs: analysis,
                     PYZ=lambda *args: None, EXE=lambda *args, **kwargs: None,
                     COLLECT=lambda *args, **kwargs: collected.append(args))
        with patch.dict('sys.modules', {'PyInstaller.utils.hooks': hooks,
                                        'win7_vc_runtime': helper}), \
             patch.dict('os.environ', {'IO_WES7_BACKEND': 'onnx', 'IO_WES7_UI': 'browser'}):
            source = (ROOT / 'src/app/io_console_win7.spec').read_text()
            exec(compile(source, 'io_console_win7.spec', 'exec'), scope)
        self.assertEqual(analysis.binaries[0][1], mapping['msvcp140.dll'])
        self.assertEqual(analysis.datas[0][1], mapping['msvcp140.dll'])
        self.assertIs(collected[0][1], analysis.binaries)
        self.assertIs(collected[0][2], analysis.datas)

    def test_unreadable_native_files_fail_compatibility_check(self):
        checker = runtime._checker()
        directory = self.root / 'bad-build'
        directory.mkdir()
        (directory / 'broken.dll').write_bytes(b'MZ')
        with patch('sys.argv', ['check_win7_compat.py', str(directory)]):
            self.assertEqual(checker.main(), 2)

    def test_win7_prerequisites_do_not_download_latest_runtime(self):
        download = (ROOT / '윈도우7_설치본_받기.bat').read_bytes()
        install = (ROOT / '윈도우7_전제조건_설치.bat').read_bytes()
        self.assertIn(b'/vs/16/release/14.29.30157/VC_redist.x64.exe', download)
        self.assertNotIn(b'/vs/17/release/', download)
        filename = b'vc_redist_2019_14.29.30157_x64.exe'
        self.assertIn(filename, download)
        self.assertIn(filename, install)
