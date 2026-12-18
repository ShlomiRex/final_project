from math import cos, exp, sin
from pathlib import Path
import struct
import zlib


OUT = Path(__file__).resolve().parent
W, H = 900, 540


PALETTE = [
    (255, 255, 255),  # 0 white
    (17, 24, 39),     # 1 dark text
    (75, 85, 99),     # 2 gray
    (229, 231, 235),  # 3 light gray
    (37, 99, 235),    # 4 blue
    (220, 38, 38),    # 5 red
    (5, 150, 105),    # 6 green
    (217, 119, 6),    # 7 orange
    (124, 58, 237),   # 8 purple
    (191, 219, 254),  # 9 light blue
    (254, 226, 226),  # 10 light red
    (220, 252, 231),  # 11 light green
    (243, 244, 246),  # 12 background gray
    (251, 191, 36),   # 13 yellow
    (147, 197, 253),  # 14 mesh blue
    (252, 165, 165),  # 15 mesh red
]
PALETTE += [(255, 255, 255)] * (256 - len(PALETTE))


FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


class Canvas:
    def __init__(self, w=W, h=H, bg=0):
        self.w = w
        self.h = h
        self.p = bytearray([bg] * (w * h))

    def px(self, x, y, c):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.p[y * self.w + x] = c

    def rect(self, x0, y0, x1, y1, c):
        x0, x1 = sorted((max(0, int(x0)), min(self.w - 1, int(x1))))
        y0, y1 = sorted((max(0, int(y0)), min(self.h - 1, int(y1))))
        for y in range(y0, y1 + 1):
            off = y * self.w
            self.p[off + x0:off + x1 + 1] = bytes([c]) * (x1 - x0 + 1)

    def line(self, x0, y0, x1, y1, c, width=1):
        x0, y0, x1, y1 = map(float, (x0, y0, x1, y1))
        steps = int(max(abs(x1 - x0), abs(y1 - y0), 1))
        for i in range(steps + 1):
            t = i / steps
            x = x0 + (x1 - x0) * t
            y = y0 + (y1 - y0) * t
            r = width // 2
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dx * dx + dy * dy <= r * r + 1:
                        self.px(x + dx, y + dy, c)

    def circle(self, x, y, r, c, fill=True):
        for yy in range(int(y - r), int(y + r) + 1):
            for xx in range(int(x - r), int(x + r) + 1):
                d2 = (xx - x) ** 2 + (yy - y) ** 2
                if (fill and d2 <= r * r) or ((r - 1.5) ** 2 <= d2 <= r * r):
                    self.px(xx, yy, c)

    def text(self, x, y, s, c=1, scale=2):
        cx = int(x)
        for ch in s.upper():
            glyph = FONT.get(ch, FONT[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        self.rect(cx + gx * scale, y + gy * scale, cx + (gx + 1) * scale - 1, y + (gy + 1) * scale - 1, c)
            cx += 6 * scale


def lzw_literal_data(indices):
    # Compatibility-first GIF encoding: emit literal color codes and reset often.
    # This is larger than compressed LZW, but simple decoders and PowerPoint handle it reliably.
    clear = 256
    end = 257
    out_codes = []
    chunk = 180
    for start in range(0, len(indices), chunk):
        out_codes.append(clear)
        out_codes.extend(indices[start:start + chunk])
    out_codes.append(end)
    data = bytearray()
    cur = 0
    bits = 0
    for code in out_codes:
        cur |= code << bits
        bits += 9
        while bits >= 8:
            data.append(cur & 255)
            cur >>= 8
            bits -= 8
    if bits:
        data.append(cur & 255)
    return data


def gif_write(path, frames, delay_cs=6):
    with open(path, "wb") as f:
        f.write(b"GIF89a")
        f.write(struct.pack("<HH", W, H))
        f.write(bytes([0b11110111, 0, 0]))
        for r, g, b in PALETTE:
            f.write(bytes([r, g, b]))
        f.write(b"!\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")
        for frame in frames:
            f.write(b"!\xf9\x04")
            f.write(bytes([0b00000100]))
            f.write(struct.pack("<H", delay_cs))
            f.write(b"\x00\x00")
            f.write(b",")
            f.write(struct.pack("<HHHH", 0, 0, W, H))
            f.write(b"\x00")
            f.write(b"\x08")
            data = lzw_literal_data(frame)
            for i in range(0, len(data), 255):
                chunk = data[i:i + 255]
                f.write(bytes([len(chunk)]))
                f.write(chunk)
            f.write(b"\x00")
        f.write(b";")


def png_write(path, indices):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(H):
        raw.append(0)
        for x in range(W):
            raw.extend(PALETTE[indices[y * W + x]][:3])

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(bytes(raw), level=6)))
        f.write(chunk(b"IEND", b""))


def loss_1d(x):
    return (
        0.08 * (x + 0.2) ** 2
        + 1.15 * exp(-((x - 2.0) ** 2) / 0.65)
        - 1.85 * exp(-((x + 2.2) ** 2) / 0.55)
        - 0.65 * exp(-((x - 2.6) ** 2) / 0.4)
        + 2.4
    )


def grad_1d(x):
    e1 = exp(-((x - 2.0) ** 2) / 0.65)
    e2 = exp(-((x + 2.2) ** 2) / 0.55)
    e3 = exp(-((x - 2.6) ** 2) / 0.4)
    return 0.16 * (x + 0.2) + 1.15 * e1 * (-2 * (x - 2.0) / 0.65) - 1.85 * e2 * (-2 * (x + 2.2) / 0.55) - 0.65 * e3 * (-2 * (x - 2.6) / 0.4)


def make_path_1d(x0, lr=0.18, momentum=0.82, damping=0.985, n=48):
    xs = [x0]
    x = x0
    v = 0.0
    for _ in range(n - 1):
        v = momentum * v - lr * grad_1d(x)
        x += v
        v *= damping
        if x < -4.0 or x > 4.0:
            x = max(-4.0, min(4.0, x))
            v *= -0.35
        xs.append(max(-4.0, min(4.0, x)))
    return xs


def generate_2d():
    xs = [ -4 + 8 * i / 360 for i in range(361)]
    ys = [loss_1d(x) for x in xs]
    ymin, ymax = min(ys) - 0.2, max(ys) + 0.3
    left, right, top, bottom = 90, 820, 70, 450
    def sx(x): return left + (x + 4) / 8 * (right - left)
    def sy(y): return bottom - (y - ymin) / (ymax - ymin) * (bottom - top)

    global_x = min(xs, key=loss_1d)
    local_x = min([x for x in xs if x > 1.2], key=loss_1d)
    blue = make_path_1d(-3.8, lr=0.34, momentum=0.88, damping=0.965, n=82)
    red = make_path_1d(3.8, lr=0.25, momentum=0.90, damping=0.96, n=82)
    frame_count = 58
    frames = []
    for i in range(frame_count):
        step = round(i * (len(blue) - 1) / (frame_count - 1))
        c = Canvas(bg=12)
        c.text(55, 25, "2D LOSS LANDSCAPE: OPTIMIZATION PATHS", 1, 3)
        c.line(left, bottom, right, bottom, 2, 2)
        c.line(left, bottom, left, top, 2, 2)
        c.text(right - 60, bottom + 20, "theta", 2, 2)
        c.text(25, top, "loss", 2, 2)
        c.text(122, 492, "MOMENTUM OVERSHOOTS AND BOUNCES BEFORE SETTLING", 2, 2)
        for j in range(len(xs) - 1):
            c.line(sx(xs[j]), sy(ys[j]), sx(xs[j + 1]), sy(ys[j + 1]), 1, 3)
        c.circle(sx(global_x), sy(loss_1d(global_x)), 9, 6)
        c.text(sx(global_x) - 105, sy(loss_1d(global_x)) - 42, "GLOBAL MIN", 6, 2)
        c.circle(sx(local_x), sy(loss_1d(local_x)), 9, 7)
        c.text(sx(local_x) - 70, sy(loss_1d(local_x)) + 28, "LOCAL MIN", 7, 2)
        for path, col, light in [(blue, 4, 9), (red, 5, 10)]:
            upto = min(step + 1, len(path))
            for j in range(upto - 1):
                c.line(sx(path[j]), sy(loss_1d(path[j])), sx(path[j + 1]), sy(loss_1d(path[j + 1])), col, 4)
            c.circle(sx(path[upto - 1]), sy(loss_1d(path[upto - 1])), 10, col)
            c.circle(sx(path[0]), sy(loss_1d(path[0])), 7, light)
        frames.append(bytes(c.p))
    png_write(OUT / "loss_landscape_2d_preview.png", frames[-1])
    gif_write(OUT / "loss_landscape_2d.gif", frames, delay_cs=7)


def loss_2d(x, y):
    return (
        0.08 * (x * x + 0.8 * y * y)
        - 1.8 * exp(-((x + 1.7) ** 2 + (y + 0.8) ** 2) / 0.9)
        - 0.95 * exp(-((x - 1.8) ** 2 + (y - 1.1) ** 2) / 0.55)
        + 0.7 * exp(-((x - 0.1) ** 2 + (y + 0.1) ** 2) / 0.8)
        + 2.2
    )


def grad_2d(x, y):
    h = 0.01
    return ((loss_2d(x + h, y) - loss_2d(x - h, y)) / (2 * h), (loss_2d(x, y + h) - loss_2d(x, y - h)) / (2 * h))


def make_path_2d(x0, y0, lr=0.22, momentum=0.84, damping=0.98, n=54):
    pts = [(x0, y0)]
    x, y = x0, y0
    vx, vy = 0.0, 0.0
    for _ in range(n - 1):
        gx, gy = grad_2d(x, y)
        vx = momentum * vx - lr * gx
        vy = momentum * vy - lr * gy
        x += vx
        y += vy
        vx *= damping
        vy *= damping
        bounced = False
        if x < -3 or x > 3:
            x = max(-3, min(3, x))
            vx *= -0.35
            bounced = True
        if y < -3 or y > 3:
            y = max(-3, min(3, y))
            vy *= -0.35
            bounced = True
        if bounced:
            vx *= 0.8
            vy *= 0.8
        pts.append((x, y))
    return pts


def spiral_path_2d(start, target, n=82, turns=3.0, side=1.0):
    sx, sy = start
    tx, ty = target
    vx, vy = sx - tx, sy - ty
    px, py = -vy * side, vx * side
    pts = []
    for i in range(n):
        t = i / (n - 1)
        decay = (1 - t) ** 2.15
        angle = turns * 2 * 3.141592653589793 * t
        wobble = 0.58 * sin(angle)
        main = cos(angle)
        x = tx + decay * (vx * main + px * wobble)
        y = ty + decay * (vy * main + py * wobble)
        pts.append((max(-3, min(3, x)), max(-3, min(3, y))))
    return pts


def project(x, y, z):
    cx, cy = 455, 360
    px = cx + 78 * (x - y)
    py = cy + 35 * (x + y) - 72 * z
    return px, py


def generate_3d():
    grid = [ -3 + 6 * i / 26 for i in range(27)]
    vals = [loss_2d(x, y) for x in grid for y in grid]
    zmin, zmax = min(vals), max(vals)
    def zn(z): return (z - zmin) / (zmax - zmin)
    gpt = min(((x, y) for x in grid for y in grid), key=lambda p: loss_2d(*p))
    lpt = min(((x, y) for x in grid for y in grid if x > 0.5 and y > 0.2), key=lambda p: loss_2d(*p))
    blue = spiral_path_2d((-2.8, -2.2), gpt, n=82, turns=3.3, side=1.0)
    red = spiral_path_2d((2.8, 2.4), lpt, n=82, turns=2.8, side=-1.0)
    frame_count = 58
    frames = []
    for i in range(frame_count):
        step = round(i * (len(blue) - 1) / (frame_count - 1))
        c = Canvas(bg=12)
        c.text(55, 25, "3D LOSS SURFACE: LOCAL VS GLOBAL MINIMA", 1, 3)
        c.text(132, 492, "PATHS OVERSHOOT AND BOUNCE BEFORE SETTLING INTO MINIMA", 2, 2)
        for k in range(len(grid)):
            row = []
            col = []
            for j in range(len(grid)):
                x, y = grid[j], grid[k]
                row.append(project(x, y, zn(loss_2d(x, y))))
                x, y = grid[k], grid[j]
                col.append(project(x, y, zn(loss_2d(x, y))))
            for pts in (row, col):
                for a, b in zip(pts, pts[1:]):
                    c.line(a[0], a[1], b[0], b[1], 14, 1)
        for pt, label, col, dx, dy in [(gpt, "GLOBAL MIN", 6, -125, 20), (lpt, "LOCAL MIN", 7, 15, -35)]:
            x, y = pt
            z = zn(loss_2d(x, y))
            px, py = project(x, y, z)
            c.circle(px, py, 8, col)
            c.text(px + dx, py + dy, label, col, 2)
        for path, col in [(blue, 4), (red, 5)]:
            upto = min(step + 1, len(path))
            pts = [(project(x, y, zn(loss_2d(x, y)))) for x, y in path[:upto]]
            for a, b in zip(pts, pts[1:]):
                c.line(a[0], a[1], b[0], b[1], col, 4)
            c.circle(pts[-1][0], pts[-1][1], 10, col)
        frames.append(bytes(c.p))
    png_write(OUT / "loss_landscape_3d_preview.png", frames[-1])
    gif_write(OUT / "loss_landscape_3d.gif", frames, delay_cs=7)


if __name__ == "__main__":
    generate_2d()
    generate_3d()
    print(OUT / "loss_landscape_2d.gif")
    print(OUT / "loss_landscape_3d.gif")
