"""Local transport benchmark. No real AI, database, keys or user data are used."""
import asyncio
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import statistics
import sys
from threading import Thread
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.ai_resources import ai_resources, ai_http_client


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


async def measure(url, pooled):
    samples = []
    async with ai_resources() if pooled else nullcontext():
        for _ in range(3):
            started = time.perf_counter()
            for stage in ["understand", "plan", "complete", "verify"]:
                async with ai_http_client(3) as client:
                    response = await client.post(url, json={"stage": stage})
                    response.raise_for_status()
            samples.append((time.perf_counter() - started) * 1000)
    return {"pooled": pooled, "turns": 3, "requests_per_turn": 4,
        "cold_ms": round(samples[0], 2), "warm_median_ms": round(statistics.median(samples[1:]), 2),
        "total_ms": round(sum(samples), 2)}


async def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/test"
        for pooled in [False, True]:
            print(json.dumps(await measure(url, pooled)))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    asyncio.run(main())
