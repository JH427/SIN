"""Golden completion, native backend parity, and optional external cross-check."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
model = Path(sys.argv[1])
assert hashlib.file_digest(model.open('rb'), 'sha256').hexdigest() == (
    '270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d'
), 'test requires the reference stories260K.gguf; see README'
prompt = 'Once upon a time'
expected = (b', there was a little girl named Lily. She loved to play outside '
            b'in the park. One day, she saw\n')
ids = b'432 383 286 261 376 298 315 421 395 317 426 338 401 396 267 337 410 408 419 292 411 322 265 282 295 433 426 385 328 432 358 394'


def run(mode, text=prompt, count=32, file=model, fail=False):
    proc = subprocess.run([ROOT / 'sin', 'generate', file, text, str(count), mode],
                          capture_output=True, timeout=20)
    if fail:
        assert proc.returncode in (1, 2) and not proc.stdout, proc
    else:
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr.count(b' -> ') == 5
        if mode != 'auto':
            assert proc.stderr.count(b' -> ' + mode.encode() + b'\n') == 5
    return proc


for mode in ['auto', 'gcc', 'clang', 'ftlc', 'device', 'pinned', 'mapped']:
    proc = run(mode)
    assert proc.stdout == expected, proc
    assert proc.stderr.endswith(b'prompt=5 generated IDs: ' + ids + b'\n'), proc
    print('PASS', mode, '32 IDs and decoded bytes')
    if mode == 'auto':
        print(proc.stderr.decode().strip())
        print(prompt + proc.stdout.decode().strip())

run('clang', count=2048, fail=True)
run('invalid', fail=True)
run('auto', count=0, fail=True)
with tempfile.TemporaryDirectory() as tmp:
    bad = Path(tmp) / 'bad.gguf'
    data = model.read_bytes()
    for content in (data[:12], data[:-256], b'BAD!' + data[4:],
                    data[:24] + b'\xff' * 8 + data[32:],
                    data.replace(b'blk.1.attn_q.weight', b'blk.0.attn_q.weight')):
        bad.write_bytes(content)
        run('clang', file=bad, fail=True)
print('PASS malformed/truncated GGUF, invalid mode/count and context bounds')

if len(sys.argv) == 3:
    # No llama.cpp code is loaded by SIN. Run a separate CPU reference.
    ref = Path(sys.argv[2]).resolve()
    for text in [prompt, 'The little dog', 'A cat sat', 'Lily was', 'One day, Tom',
                 'Hello', 'The sun', 'A', 'A little boy named Tom', 'It was raining outside.']:
        golden = subprocess.run([ref, '-m', model, '-ngl', '0', '-p', text, '-n', '64',
                                 '--temp', '0', '--no-conversation', '--no-display-prompt',
                                 '--no-perf', '-t', '1'], capture_output=True, check=True,
                                env=dict(os.environ, LD_LIBRARY_PATH=str(ref.parent)), timeout=30)
        got = run('auto', text, 64)
        assert got.stdout.rstrip(b'\n') == golden.stdout.rstrip(b'\n'), (text, got.stdout, golden.stdout)
        print('PASS reference text:', repr(text))
