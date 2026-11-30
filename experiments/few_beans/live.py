"""Live view of a running simulation: an MJPEG stream over HTTP (no files, no viewer window).

    from live import LiveStream
    live = LiveStream(port=8770)          # http://127.0.0.1:8770/ on the machine that runs the sim
    live.push(rgb)                        # H x W x 3 uint8, call it every rendered frame
    live.status('drag 31 / 90, lip 2 mm above the floor')

Watch from the laptop: ssh -N -L 8770:127.0.0.1:8770 user@gpu-server, then open http://localhost:8770/
(experiments/few_beans/watch.sh does both). The page shows the stream and the status line."""
import json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2, numpy as np

PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>few-bean sim (live)</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px/1.4 system-ui,sans-serif}
#s{padding:8px 12px;white-space:pre-wrap}img{display:block;max-width:100vw;max-height:calc(100vh - 60px);margin:auto}</style></head>
<body><div id="s">connecting...</div><img src="/stream">
<script>setInterval(async()=>{try{const r=await fetch('/status');const j=await r.json();
document.getElementById('s').textContent=j.text+'   ['+j.frames+' frames, '+j.fps.toFixed(0)+' fps]'}catch(e){
document.getElementById('s').textContent='sim not running (waiting)'}},500)</script></body></html>"""


class LiveStream:
    def __init__(self, port=8770, quality=80, host='127.0.0.1'):
        self.jpg, self.n, self.text, self.t = None, 0, '', []
        self.cv, self.quality = threading.Condition(), int(quality)
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith('/stream'):
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f')
                    self.send_header('Cache-Control', 'no-store'); self.end_headers()
                    last = -1
                    try:
                        while True:
                            with outer.cv:
                                outer.cv.wait_for(lambda: outer.n != last, timeout=2.)
                                last, jpg = outer.n, outer.jpg
                            if jpg is None:
                                continue
                            self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(jpg))
                            self.wfile.write(jpg); self.wfile.write(b'\r\n')
                    except (BrokenPipeError, ConnectionResetError):
                        return
                elif self.path.startswith('/status'):
                    body = json.dumps(dict(text=outer.text, frames=outer.n, fps=outer.fps())).encode()
                    self.send_response(200); self.send_header('Content-Type', 'application/json')
                    self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)
                else:
                    self.send_response(200); self.send_header('Content-Type', 'text/html'); self.end_headers()
                    self.wfile.write(PAGE)

            def log_message(self, *a):
                pass
        self.srv = ThreadingHTTPServer((host, port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def fps(self):
        t = [x for x in self.t if x > time.time() - 2.]
        return len(t)/2.

    def status(self, text):
        self.text = str(text)

    def push(self, rgb):
        ok, buf = cv2.imencode('.jpg', cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self.cv:
            self.jpg, self.n = buf.tobytes(), self.n + 1
            self.t = (self.t + [time.time()])[-120:]
            self.cv.notify_all()


def side_by_side(*imgs, height=480, labels=None):
    """Panels scaled to one height, left to right, each with an optional label."""
    out = []
    for k, im in enumerate(imgs):
        im = cv2.resize(im, (int(round(im.shape[1]*height/im.shape[0])), height))
        if labels:
            im = im.copy(); cv2.putText(im, labels[k], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2, cv2.LINE_AA)
        out.append(im)
    return np.hstack(out)
