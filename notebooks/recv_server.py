"""Tiny localhost receiver: saves text POSTed from the browser (Kaggle log text already visible on screen) to a file.
usage: py notebooks/recv_server.py <out_file> [port]   (exits after the first successful POST)"""
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
OUT = sys.argv[1]; PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765


class H(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Access-Control-Allow-Private-Network', 'true')

    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0)); data = self.rfile.read(n)
        open(OUT, 'wb').write(data)
        self.send_response(200); self._cors(); self.end_headers(); self.wfile.write(b'saved %d' % len(data))
        global done; done = True


done = False
srv = HTTPServer(('127.0.0.1', PORT), H)
while not done:
    srv.handle_request()
print('saved', OUT)
