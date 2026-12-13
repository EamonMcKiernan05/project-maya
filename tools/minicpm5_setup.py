"""Install and launch the single-GPU MiniCPM5 engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from maya_quants import MINICPM5

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / 'tools/minicpm5/download.json').read_text())


def catalog():
    return [dict(label=MINICPM5, rel=f"{MINICPM5}/{q['name']}", size=q['size'], sha=[q['sha256']])
            for q in MANIFEST['quants'].values()]


def verify(path, q):
    if path.stat().st_size != q['size']:
        raise SystemExit(f'Unexpected size: {path}; refusing to load or replace it')
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != q['sha256']:
        raise SystemExit(f'SHA256 mismatch: {path}')


def install(folder, q):
    path = folder / q['name']
    if path.exists():
        verify(path, q)
        return path
    folder.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(folder).free < q['size']:
        raise SystemExit(f'Not enough free space under {folder}')
    url = f"https://huggingface.co/{MANIFEST['repo']}/resolve/{MANIFEST['revision']}/{path.name}"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        part = Path(tmp) / path.name
        subprocess.run(['curl', '-fL', '--retry', '4', '--connect-timeout', '20', '--speed-limit',
                        '10000', '--speed-time', '90', '-o', str(part), url], check=True)
        verify(part, q)
        os.link(part, path)  # never replace another installer's file
    return path


def inspect_header(path, q, context, kv):
    """Read only the directory: this works even as the payload downloads."""
    from gguf_reader import GGUFFile
    gguf = GGUFFile(path)
    meta = gguf.metadata
    if meta['general.architecture'] != 'minicpm5_moe' or len(gguf.tensors) != 418:
        raise SystemExit('Unexpected architecture or tensor count')
    prefix = 'minicpm5_moe.'
    stride = (meta[prefix + 'block_count'] * meta[prefix + 'attention.head_count_kv'] *
              (meta[prefix + 'attention.key_length'] + meta[prefix + 'attention.value_length']))
    cursor = gguf.data_start
    for tensor in sorted(gguf.tensors, key=lambda t: t.offset):
        start = gguf.data_start + tensor.offset
        size = tensor.expected_bytes()
        if not size or start < cursor or start % gguf.alignment or start + size > q['size']:
            raise SystemExit(f'Invalid tensor geometry: {tensor.name}')
        cursor = start + size
    print(json.dumps(dict(architecture=meta['general.architecture'], tensors=gguf.by_type(),
                          payload_end=cursor, expected_bytes=q['size'], present_bytes=path.stat().st_size,
                          raw_kv_bytes=stride * context * (2 if kv == 'f16' else 1),
                          note='Header only, not SHA-verified. KV excludes scales and scratch.')))


def main(argv):
    ap = argparse.ArgumentParser(prog='maya.py minicpm5', description=MINICPM5 + ' (single GPU, localhost)')
    ap.add_argument('--quant', choices=MANIFEST['quants'], default='Q8_0')
    ap.add_argument('--gguf-dir', type=Path, default=ROOT / 'models' / MINICPM5)
    ap.add_argument('--context', type=int, default=8192)
    ap.add_argument('--kv', choices=['f16', 'q8'], default='f16')
    ap.add_argument('--port', type=int, default=18085)
    ap.add_argument('--no-start', action='store_true')
    ap.add_argument('--inspect-header', type=Path, help='check tensor geometry without fetching weights or starting Maya')
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--arch', type=int, default=70, help='CUDA compute capability, e.g. 70 for V100')
    a = ap.parse_args(argv)
    if not 1 <= a.port <= 65535 or not 1 <= a.context <= 524288:
        ap.error('port must be 1..65535 and context 1..524288')
    if a.inspect_header:
        inspect_header(a.inspect_header, MANIFEST['quants'][a.quant], a.context, a.kv)
        return 0
    build = ROOT / 'build-minicpm5'
    exe = build / 'maya-minicpm5'
    if a.build:
        subprocess.run(['cmake', '-S', ROOT, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
                        '-DMAYA_ENABLE_CUDA=ON', '-DMAYA_BUILD_TESTS=OFF', '-DMAYA_NATIVE_EXPERTS=OFF',
                        f'-DCMAKE_CUDA_ARCHITECTURES={a.arch}'], check=True)
        subprocess.run(['cmake', '--build', build, '--target', exe.name, '-j4'], check=True)
    if not a.no_start and not os.access(exe, os.X_OK):
        ap.error('missing native engine; pass --build')
    gguf = install(a.gguf_dir.expanduser().resolve(), MANIFEST['quants'][a.quant])
    cfg = dict(family='minicpm5', model=MINICPM5, gguf=str(gguf), exe=str(exe),
               context=a.context, kv=a.kv, host='127.0.0.1', port=a.port)
    build.mkdir(exist_ok=True)
    config = build / f'maya-minicpm5-{a.quant}-{a.port}.json'
    with tempfile.NamedTemporaryFile('w', dir=build, delete=False) as f:
        json.dump(cfg, f, indent=2)
    os.replace(f.name, config)
    print(f'Verified {gguf}; config: {config}', flush=True)
    if not a.no_start:
        os.execv(sys.executable, [sys.executable, str(ROOT / 'serve/server.py'), '--config', str(config)])
    return 0
