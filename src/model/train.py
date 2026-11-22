

def _write_simple_png(width, height, pixels, out_path):
    import struct
    import zlib

    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row_start = y * width * 3
        raw.extend(pixels[row_start : row_start + width * 3])

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(out_path, "wb") as f:
        f.write(png_bytes)


def save_loss_plot(train_losses, val_losses, output_path):
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
        plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("EatWiseModel Training vs Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        return
    except Exception:
        pass

    w, h = 640, 400
    buf = bytearray([255, 255, 255] * (w * h))

    def plot_px(x, y, r, g, b):
        if 0 <= x < w and 0 <= y < h:
            idx = (y * w + x) * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    for x in range(40, w - 20):
        plot_px(x, h - 40, 180, 180, 180)
    for y in range(20, h - 40):
        plot_px(40, y, 180, 180, 180)

    all_vals = list(train_losses) + list(val_losses)
    if len(all_vals) > 0:
        vmin, vmax = min(all_vals), max(all_vals)
        if vmax == vmin:
            vmax = vmin + 1e-6

        def draw_series(vals, rgb):
            if len(vals) == 1:
                px = w // 2
                py = int((h - 40) - ((vals[0] - vmin) / (vmax - vmin)) * (h - 70))
                for dx in range(-3, 4):
                    for dy in range(-3, 4):
                        plot_px(px + dx, py + dy, *rgb)
                return
            pts = []
            for i, v in enumerate(vals):
                px = int(50 + (i / (len(vals) - 1)) * (w - 80))
                py = int((h - 40) - ((v - vmin) / (vmax - vmin)) * (h - 70))
                pts.append((px, py))
            for k in range(len(pts) - 1):
                x0, y0 = pts[k]
                x1, y1 = pts[k + 1]
                steps = max(abs(x1 - x0), abs(y1 - y0), 1)
                for s in range(steps + 1):
                    xi = int(round(x0 + (x1 - x0) * (s / steps)))
                    yi = int(round(y0 + (y1 - y0) * (s / steps)))
                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            plot_px(xi + dx, yi + dy, *rgb)

        draw_series(train_losses, (31, 119, 180))
        draw_series(val_losses, (214, 39, 40))

    _write_simple_png(w, h, buf, output_path)
