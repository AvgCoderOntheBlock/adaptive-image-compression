"""Local, one-image-at-a-time demonstration. No upload directory or remote services."""

from http.server import HTTPServer, BaseHTTPRequestHandler
import argparse, base64, io, json
from PIL import Image
from weights import load, ROOT
from compress import prepare, compress

LIMIT = 20 * 1024 * 1024
WEB = ROOT / "web"
files = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/sample.js": ("sample.js", "text/javascript"),
}


def encode(data):
    return base64.b64encode(data).decode("ascii")


def png(im):
    f = io.BytesIO()
    im.save(f, "PNG")
    return encode(f.getvalue())


def process(data, tau, model):
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "AVIF"]) as raw:
        if raw.width * raw.height > 25000000 or getattr(raw, "n_frames", 1) != 1:
            raise ValueError("Choose a still image up to 25 megapixels.")
        original = raw.size
        im = prepare(raw)
    payload, row = compress(im, model, "multi", tau)
    row["attempts"] = json.loads(row["attempts"])
    with Image.open(io.BytesIO(payload)) as result:
        return dict(
            **row,
            original=original,
            dimensions=im.size,
            reference=png(im),
            preview=png(result.convert("RGB")),
            file=encode(payload),
        )


class App(BaseHTTPRequestHandler):
    def send(self, status, data, typ="application/json"):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", typ + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        host = self.headers.get("Host")
        return (
            host
            in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            )
            and self.headers.get("Origin", "http://" + host) == "http://" + host
        )

    def do_GET(self):
        if not self.allowed() or self.path not in files:
            return self.send(404, {})
        name, typ = files[self.path]
        self.send(200, (WEB / name).read_bytes(), typ)

    def do_POST(self):
        if not self.allowed() or self.path != "/compress":
            return self.send(403, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= LIMIT:
                return self.send(413, dict(error="Choose a file up to 20 MB."))
            tau = float(self.headers.get("X-SSIM", "0"))
            if tau not in (0.9, 0.95, 0.98):
                return self.send(400, dict(error="Choose a listed SSIM target."))
            result = process(self.rfile.read(n), tau, self.server.model)
        except Exception as e:
            print(type(e).__name__, flush=True)
            return self.send(
                400,
                dict(
                    error="Use a valid JPEG, PNG, WebP or AVIF still image, up to 25 MP and at least 11 pixels per side after resizing."
                ),
            )
        self.send(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), App) as server:
        server.model = load()
        print(
            f"Open http://localhost:{server.server_port}   ·   Ctrl+C to quit",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
