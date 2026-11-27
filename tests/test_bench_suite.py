# tests/test_bench_suite.py
import unittest
import threading
import time
import json
import os
import sys
from http.server import HTTPServer, BaseHTTPRequestHandler

# Import bench_suite
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bench_suite

class MockOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)
        req = json.loads(body.decode('utf-8'))
        
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        
        # Simulate TTFT delay (e.g. 50ms prefill)
        time.sleep(0.05)
        
        # Stream 5 tokens
        tokens = ["Hello", " world", " from", " mock", " server!"]
        for t in tokens:
            chunk = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": req.get("model", "mock-model"),
                "choices": [{
                    "index": 0,
                    "delta": {"content": t},
                    "finish_reason": None
                }]
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode('utf-8'))
            self.wfile.flush()
            time.sleep(0.01) # 10ms per token
            
        final_chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": req.get("model", "mock-model"),
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        }
        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode('utf-8'))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, format, *args):
        pass # Silence logs

class TestBenchSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(('127.0.0.1', 0), MockOpenAIHandler)
        cls.port = cls.server.server_port
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_single_request(self):
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        prompt_data = {
            "name": "test_prompt",
            "category": "coding",
            "system_prompt": "You are a test assistant.",
            "user_prompt": "Say hello world.",
            "approx_tokens": 10
        }
        
        result = bench_suite.run_single_benchmark(
            api_url=url,
            model_name="mock-model",
            prompt_data=prompt_data,
            sampling_mode="deterministic",
            temperature=0.0,
            top_p=1.0,
            max_tokens=64,
            seed=42,
            is_warmup=False
        )
        
        self.assertGreater(result["ttft_ms"], 40.0) # > 40ms
        self.assertEqual(result["output_tokens"], 5)
        self.assertEqual(result["output_text"], "Hello world from mock server!")
        self.assertGreater(result["decode_tok_per_sec"], 0.0)
        self.assertIn("gpu_vram_peaks_mb", result)
        self.assertIn("host_ram_peak_mb", result)
        self.assertIn("ssd_read_bytes", result)

    def test_hardware_monitor(self):
        monitor = bench_suite.HardwareMonitor()
        monitor.start()
        time.sleep(0.2)
        metrics = monitor.stop()
        
        self.assertIn("gpu_vram_peaks_mb", metrics)
        self.assertIn("host_ram_peak_mb", metrics)
        self.assertIn("ssd_read_bytes", metrics)

if __name__ == '__main__':
    unittest.main()
