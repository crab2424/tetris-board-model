"""
replay_bridge.py
ブラウザで動かしている TETLABO（開発サーバー）と，このフォルダの間でファイルをやり取りする小さなサーバー．

  GET  /replays            → final_work/data/replays/ の .tlreplay の一覧（JSON）
  GET  /replays/<name>     → そのファイル（gzip のまま）
  POST /save?name=<name>   → 送られた本文を final_work/data/human/<name> に保存

localhost からしか受け付けない．使い方:  python3 final_work/sim/replay_bridge.py  （ポート 8765）
"""
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

HERE = os.path.dirname(os.path.abspath(__file__))
REPLAYS = os.path.normpath(os.path.join(HERE, "..", "data", "replays"))
OUT = os.path.normpath(os.path.join(HERE, "..", "data", "human"))
os.makedirs(OUT, exist_ok=True)
SAFE = re.compile(r"^[A-Za-z0-9._-]+$")


class H(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/replays":
            body = json.dumps(sorted(f for f in os.listdir(REPLAYS) if f.endswith(".tlreplay"))).encode()
            ctype = "application/json"
        elif p.startswith("/replays/"):
            name = unquote(p[len("/replays/"):])
            if not SAFE.match(name) or not os.path.isfile(os.path.join(REPLAYS, name)):
                self.send_error(404)
                return
            body = open(os.path.join(REPLAYS, name), "rb").read()
            ctype = "application/octet-stream"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        u = urlparse(self.path)
        name = parse_qs(u.query).get("name", [""])[0]
        if u.path != "/save" or not SAFE.match(name):
            self.send_error(400)
            return
        n = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(n)
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(data)
        self.send_response(200)
        self._cors()
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
