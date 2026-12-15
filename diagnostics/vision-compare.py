# Compare GPU vision encoder output (diagnostics/check-vision-gpu) with the
# llama.cpp goldens in runs/vision/golden (A section 10/11 acceptance).
# usage: python3 -I vision-compare.py <golden_prefix> <gpu_prefix> [taps...]
import sys, os, struct, math
import numpy as np

gold, mine, taps = sys.argv[1], sys.argv[2], sys.argv[3:]

def golden_tensor(name):
    path = f'{gold}.{name}.f32'
    if not os.path.exists(path): return None
    with open(path, 'rb') as f:
        ne = struct.unpack('4q', f.read(32))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(-1)

def embd(path):
    with open(path, 'rb') as f:
        n, d = struct.unpack('2i', f.read(8))
        return np.frombuffer(f.read(), dtype=np.float32).reshape(n, d)

def report(tag, a, b):
    a = a.reshape(-1).astype(np.float64); b = b.reshape(-1).astype(np.float64)
    nmse = ((a - b) ** 2).sum() / max((b ** 2).sum(), 1e-30)
    cos = (a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum())
    print(f'{tag:16s} nmse={nmse:.3e} cos={cos:.8f} maxabs={np.abs(a - b).max():.3e} ref_rms={math.sqrt((b * b).mean()):.4f}')
    return nmse, cos

for name in taps:
    if name.startswith('attn_out-'):
        layer = name.split('-')[1]
        before = np.fromfile(f'{mine}.x_before_out-{layer}.f32', dtype=np.float32)
        after = np.fromfile(f'{mine}.x_after_out-{layer}.f32', dtype=np.float32)
        a = after - before   # rounding of the residual add stays far below the tolerance
    else:
        a = np.fromfile(f'{mine}.{name}.f32', dtype=np.float32)
    b = golden_tensor(name)
    if b is None:
        print(f'{name:16s} (no golden dump)'); continue
    report(name, a, b)

g = embd(f'{gold}.embd.f32'); m = embd(f'{mine}.embd.f32')
assert g.shape == m.shape, (g.shape, m.shape)
nmse, cos = report('final_embd', m, g)
gm, mm_ = g.astype(np.float64), m.astype(np.float64)
tok = (gm * mm_).sum(1) / np.sqrt((gm * gm).sum(1) * (mm_ * mm_).sum(1))
print(f'per-token cos: min={tok.min():.6f} (token {tok.argmin()}) p01={np.percentile(tok, 1):.6f} median={np.median(tok):.6f}  tokens={len(tok)}')
ok = nmse <= 3e-3 and cos >= 0.998
print('PASS' if ok else 'FAIL', '(nmse <= 3e-3 and cos >= 0.998)')
