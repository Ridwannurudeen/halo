"""Local OpenAI-compatible front for OpenRouter, for the base-model headroom eval.

Answers GET /health (OpenRouter has none), forwards /v1/* to OpenRouter with the real key (the eval process only
ever holds a dummy key, so the key cannot reach the agent sandbox or the trajectories), and appends each completion's
usage and cost to a JSONL ledger so spend is exact.

usage: or_proxy.py <port> <key_file> <ledger.jsonl>
"""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UPSTREAM = "https://openrouter.ai/api"
PORT = int(sys.argv[1])
KEY = Path(sys.argv[2]).read_text().strip()
LEDGER = sys.argv[3]
LOCK = threading.Lock()


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def _reply(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method, body=None):
        request = urllib.request.Request(UPSTREAM + self.path, data=body, method=method)
        request.add_header("Authorization", f"Bearer {KEY}")
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, b"{}")
            return
        self._reply(*self._forward("GET"))

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        status, reply = self._forward("POST", body)
        if self.path.endswith("/chat/completions"):
            try:
                data = json.loads(reply)
                entry = {
                    "status": status,
                    "provider": data.get("provider"),
                    "usage": data.get("usage"),
                    "finish": [choice.get("finish_reason") for choice in data.get("choices") or []],
                    "error": data.get("error"),
                }
            except ValueError:
                entry = {"status": status, "error": reply[:300].decode(errors="replace")}
            with LOCK, open(LEDGER, "a") as ledger:
                ledger.write(json.dumps(entry) + "\n")
        self._reply(status, reply)


ThreadingHTTPServer.daemon_threads = True
ThreadingHTTPServer(("127.0.0.1", PORT), Proxy).serve_forever()
