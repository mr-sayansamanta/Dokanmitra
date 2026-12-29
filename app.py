"""DokanMitra AI web server. Run: python app.py"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import model

ROOT = Path(__file__).parent


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, (ROOT / "static" / "index.html").read_bytes(), "text/html")
        if self.path == "/sample.csv":
            return self.send(200, (ROOT / "sample_sales.csv").read_bytes(), "text/csv")
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/analyse" or self.headers.get_content_type() != "application/json":
            return self.send(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2_000_000:
                return self.send(413, {"error": "CSV is too large (limit 2 MB)."})
            data = json.loads(self.rfile.read(length))
            products = model.parse(str(data["csv"]))
            name = data.get("product") or next(iter(products))
            number = lambda key: None if data.get(key) in (None, "") else float(data[key])
            result = model.analyse(
                products[name], stock=number("stock") or 0, cost=number("cost"), price=number("price"),
                days=int(number("days") or 7), festival=bool(data.get("festival")))
            self.send(200, {"products": list(products), "product": name, **result})
        except ValueError as error:
            self.send(400, {"error": str(error)})
        except (KeyError, TypeError, AttributeError, OverflowError):
            self.send(400, {"error": "Invalid request."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"DokanMitra AI running at http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
