#!/usr/bin/env python3
"""Ollama-compatible shim over OpenVINO GenAI LLMPipeline (NPU).

Speaks enough of Ollama's /api/chat for the campaign batteries:
POST /api/chat {model, messages:[{role,content}], options:{num_predict}}
-> {message:{content}, eval_count, prompt_eval_count, eval_duration}

Single model per shim instance (NPU pipeline is heavyweight); requests
are serialized behind a lock. Launch:
  MODEL_DIR=~/AI/models/openvino/Qwen3-8B-int4-cw-ov PORT=11435 python3 npu_ollama_shim.py
"""
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL_DIR = os.environ.get('MODEL_DIR', os.path.expanduser(
    '~/AI/models/openvino/Qwen3-8B-int4-cw-ov'))
PORT = int(os.environ.get('PORT', '11435'))
DEVICE = os.environ.get('DEVICE', 'NPU')

# Launch with the npu-project env sourced (mandatory: PYTHONPATH +
# LD_LIBRARY_PATH for OpenVINO/GenAI + NPU plugin compiler):
#   cd ~/AI/npu-project && source ./env.sh && \
#   MODEL_DIR=~/AI/models/openvino/Qwen3-8B-int4-cw-ov PORT=11435 \
#   python3 ~/.FlossWare/scratch/local-llm-campaign/npu_ollama_shim.py
import openvino_genai as genai

print(f'loading {MODEL_DIR} on {DEVICE}...', flush=True)
_t0 = time.time()
# stateful NPU pipelines default to a 1024-token prompt cap; battery
# prompts run ~3-4K tokens, so raise it (per npu-project npuw-tuning.md)
CFG = {
    'MAX_PROMPT_LEN': int(os.environ.get('NPU_MAX_PROMPT_LEN', '8192')),
    'MIN_RESPONSE_LEN': int(os.environ.get('NPU_MIN_RESPONSE_LEN', '1024')),
    'CACHE_DIR': os.environ.get('NPU_CACHE_DIR',
        os.path.expanduser('~/.FlossWare/scratch/local-llm-campaign/npuw-cache')),
}
PIPE = genai.LLMPipeline(MODEL_DIR, device=DEVICE, config=CFG)
TOK = PIPE.get_tokenizer()
LOCK = threading.Lock()
print(f'loaded in {time.time()-_t0:.0f}s — serving /api/chat on 127.0.0.1:{PORT}', flush=True)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        if self.path != '/api/chat':
            self.send_error(404)
            return
        n = int(self.headers.get('Content-Length', 0))
        req = json.loads(self.rfile.read(n) or b'{}')
        messages = [{'role': m.get('role', 'user'),
                     'content': m.get('content', '')}
                    for m in req.get('messages', [])]
        opts = req.get('options') or {}
        max_new = int(opts.get('num_predict', 200))
        t0 = time.time()
        with LOCK:
            try:
                try:
                    # qwen3-family templates support disabling thinking
                    prompt = TOK.apply_chat_template(
                        messages, add_generation_prompt=True,
                        enable_thinking=False)
                except (TypeError, RuntimeError):
                    prompt = TOK.apply_chat_template(
                        messages, add_generation_prompt=True)
                    if isinstance(prompt, str) and 'qwen3' in MODEL_DIR.lower():
                        # documented qwen3 non-thinking hack: force-close
                        # the think block the template opens
                        prompt = prompt + '<think/>\n\n'
                config = genai.GenerationConfig()
                config.max_new_tokens = max_new
                out = PIPE.generate(prompt, config)
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
                return
        wall = time.time() - t0
        def count(s):
            try:
                t = TOK.encode(s)
                ids = getattr(t, 'input_ids', None)
                if ids is None and isinstance(t, dict):
                    ids = t.get('input_ids')
                for attr in ('size', 'shape'):
                    v = getattr(ids, attr, None)
                    if isinstance(v, int):
                        return v
                    if isinstance(v, (list, tuple)) and v and isinstance(v[0], int):
                        return v[0]
                try:
                    return len(list(ids))
                except TypeError:
                    return 0
            except Exception:
                return 0
        n_prompt = count(prompt)
        n_out = count(out)
        body = json.dumps({
            'model': req.get('model', 'npu'),
            'message': {'role': 'assistant', 'content': out},
            'done': True,
            'prompt_eval_count': n_prompt,
            'eval_count': n_out,
            'eval_duration': int(wall * 1e9),
        }).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
