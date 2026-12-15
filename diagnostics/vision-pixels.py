# Prepare GPU vision encoder input from a golden decoded image, with the same
# preprocessing as runs/vision/golden/tool/ref_encoder.py (llama.cpp's float32
# smart resize, Pillow bicubic, (u8/255 - 0.5)/0.5).
# usage: python3 -I vision-pixels.py <decoded.rgb> <out.f32>
# decoded.rgb: int32 width, int32 height, u8[height][width][3] (golden harness output).
# out.f32: int32 nx, int32 ny (merged tokens), then f32[3][32*ny][32*nx] (planar, as
# Citron::Vision#preprocess returns it).
import sys, struct, math
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
f, MIN_PX, MAX_PX = 32, 8 * 1024, 2116 * 1024

def smart_size(w, h):
    rb = lambda x: int(np.rint(np.float32(x) / np.float32(f))) * f
    cb = lambda x: int(math.ceil(np.float32(x) / np.float32(f))) * f
    fb = lambda x: int(math.floor(np.float32(x) / np.float32(f))) * f
    wb, hb = max(f, rb(w)), max(f, rb(h))
    if hb * wb > MAX_PX:
        beta = np.sqrt(np.float32(h) * np.float32(w) / np.float32(MAX_PX))
        hb, wb = max(f, fb(np.float32(h) / beta)), max(f, fb(np.float32(w) / beta))
    elif hb * wb < MIN_PX:
        beta = np.sqrt(np.float32(MIN_PX) / (np.float32(h) * np.float32(w)))
        hb, wb = cb(np.float32(h) * beta), cb(np.float32(w) * beta)
    return wb, hb

with open(src, 'rb') as fh:
    w, h = struct.unpack('2i', fh.read(8))
    rgb = np.frombuffer(fh.read(), dtype=np.uint8).reshape(h, w, 3)
tw, th = smart_size(w, h)
img = Image.fromarray(rgb)
if (tw, th) != (w, h):
    img = img.resize((tw, th), Image.BICUBIC)
px = np.asarray(img).astype(np.float32)
px = (px / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
with open(dst, 'wb') as fh:
    fh.write(struct.pack('2i', tw // 32, th // 32))
    fh.write(np.ascontiguousarray(px.transpose(2, 0, 1), dtype=np.float32).tobytes())
print(f'{w}x{h} -> {tw}x{th}, {tw // 32}x{th // 32} tokens')
