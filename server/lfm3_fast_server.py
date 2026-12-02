#!/usr/bin/env python3
"""
Ultra-fast OpenAI-compatible HTTP server for LFM3-1.7B + DSpark Native Blackwell sm_120a CUDA Engine.
Exposes /health, /props, /v1/models, /v1/chat/completions (SSE + non-streaming), /v1/completions.
"""
import argparse
import ctypes
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from jinja2 import Environment
from tokenizers import Tokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_DLL = os.path.join(REPO_ROOT, "build", "lfm3_cuda.dll")
DEFAULT_PACK = os.path.join(REPO_ROOT, "models", "lfm3-1.7b-sm120.nvf4")
DEFAULT_TOK = os.path.join(REPO_ROOT, "models", "tokenizer.json")
DEFAULT_TMPL = os.path.join(REPO_ROOT, "models", "chat_template.jinja")

EOS_TOK = 124900  # <|im_end|>


class LFM3Stats(ctypes.Structure):
    _fields_ = [
        ("prompt_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prompt_n", ctypes.c_int32),
        ("prompt_cached_n", ctypes.c_int32),
        ("gen_n", ctypes.c_int32),
        ("draft_n", ctypes.c_int32),
        ("draft_acc", ctypes.c_int32),
    ]


TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p)


def load_cuda_dll(dll_path):
    # Ensure CUDA runtime DLLs are discoverable via CUDA_BIN_DIR, CUDA_PATH, PATH, or local build/runtime dirs
    if hasattr(os, "add_dll_directory"):
        candidates = []
        if os.environ.get("CUDA_BIN_DIR"):
            candidates.append(os.environ["CUDA_BIN_DIR"])
        if os.environ.get("CUDA_PATH"):
            candidates.append(os.path.join(os.environ["CUDA_PATH"], "bin"))
        nvcc_path = shutil.which("nvcc")
        if nvcc_path:
            candidates.append(os.path.dirname(nvcc_path))
        candidates.extend([
            os.path.join(REPO_ROOT, "runtime"),
            os.path.dirname(os.path.abspath(dll_path)),
            SCRIPT_DIR,
        ])
        seen = set()
        for d in candidates:
            if d and os.path.isdir(d) and d not in seen:
                seen.add(d)
                os.add_dll_directory(d)

    lib = ctypes.CDLL(dll_path)
    lib.lfm3_create.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.lfm3_create.restype = ctypes.c_void_p
    if hasattr(lib, "lfm3_create_ex"):
        lib.lfm3_create_ex.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.lfm3_create_ex.restype = ctypes.c_void_p
    lib.lfm3_destroy.argtypes = [ctypes.c_void_p]
    lib.lfm3_destroy.restype = None
    lib.lfm3_reset_cache.argtypes = [ctypes.c_void_p]
    lib.lfm3_reset_cache.restype = None
    lib.lfm3_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        TOKEN_CB,
        ctypes.c_void_p,
        ctypes.POINTER(LFM3Stats),
    ]
    lib.lfm3_generate.restype = ctypes.c_int
    return lib


def build_template(tmpl_path):
    src = open(tmpl_path, "r", encoding="utf-8").read()
    # Jinja2 does not have HF's custom {% generation %} tags; strip them safely
    src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
    env = Environment(autoescape=False)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    return env.from_string(src)


def normalize_messages(messages):
    """Ensure tool_calls.function.arguments is a dict (required by LFM3 chat_template.jinja)."""
    out = []
    for m in messages:
        nm = dict(m)
        if nm.get("tool_calls"):
            ntcs = []
            for tc in nm["tool_calls"]:
                ntc = dict(tc)
                if "function" in ntc and isinstance(ntc["function"], dict):
                    fn = dict(ntc["function"])
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if s:
                            try:
                                fn["arguments"] = json.loads(s)
                            except Exception:
                                fn["arguments"] = {"raw": s}
                        else:
                            fn["arguments"] = {}
                    ntc["function"] = fn
                ntcs.append(ntc)
            nm["tool_calls"] = ntcs
        out.append(nm)
    return out


_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FN_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _coerce_param(val_str):
    s = val_str.strip()
    if s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except Exception:
            return val_str
    if s and (s[0] in "{[" or re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", s)):
        try:
            return json.loads(s)
        except Exception:
            return val_str
    return val_str


def parse_tool_calls(text):
    """Parse LFM3 XML <tool_call><function=name><parameter=k>v</parameter></function></tool_call> blocks."""
    tool_calls = []
    clean_parts = []
    last = 0
    for idx, m in enumerate(_TC_BLOCK_RE.finditer(text)):
        clean_parts.append(text[last : m.start()])
        last = m.end()
        body = m.group(1)
        fm = _FN_RE.search(body)
        if not fm:
            # Fallback: JSON inside <tool_call>...</tool_call>
            try:
                obj = json.loads(body)
                name = obj.get("name", "")
                args = obj.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                })
            except Exception:
                clean_parts.append(m.group(0))
            continue
        fn_name = fm.group(1).strip()
        fn_body = fm.group(2)
        args = {}
        for pm in _PARAM_RE.finditer(fn_body):
            k = pm.group(1).strip()
            v = pm.group(2)
            # Strip a single leading/trailing newline from template formatting, preserving inner whitespace
            if v.startswith("\n"):
                v = v[1:]
            if v.endswith("\n"):
                v = v[:-1]
            args[k] = _coerce_param(v)
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:10]}",
            "type": "function",
            "function": {"name": fn_name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    clean_parts.append(text[last:])
    return "".join(clean_parts).strip(), tool_calls


class StreamParser:
    """Incremental <think>...</think> and <tool_call>...</tool_call> parser for real-time SSE."""

    def __init__(self, in_thinking=True, has_tools=False):
        self.in_thinking = in_thinking
        self.has_tools = has_tools
        self.buf = ""
        self.in_tool_call = False
        self.tool_raw = []

    def feed(self, piece):
        """Returns list of (kind, text) where kind is 'reasoning' or 'content'."""
        self.buf += piece
        events = []

        if self.in_thinking:
            end_tag = "</think>"
            idx = self.buf.find(end_tag)
            if idx >= 0:
                if idx > 0:
                    events.append(("reasoning", self.buf[:idx]))
                self.buf = self.buf[idx + len(end_tag) :]
                self.in_thinking = False
            else:
                # Zero-holdback unless tail starts a partial prefix of "</think>" (instant TTFT!)
                lt = self.buf.rfind("<")
                if lt < 0:
                    if self.buf:
                        events.append(("reasoning", self.buf))
                        self.buf = ""
                else:
                    tail = self.buf[lt:]
                    if end_tag.startswith(tail):
                        if lt > 0:
                            events.append(("reasoning", self.buf[:lt]))
                            self.buf = tail
                    else:
                        events.append(("reasoning", self.buf))
                        self.buf = ""
                return events

        # Content / tool_call phase
        if not self.has_tools:
            if self.buf:
                events.append(("content", self.buf))
                self.buf = ""
            return events

        while self.buf:
            if not self.in_tool_call:
                start_tag = "<tool_call>"
                idx = self.buf.find(start_tag)
                if idx >= 0:
                    if idx > 0:
                        events.append(("content", self.buf[:idx]))
                    self.buf = self.buf[idx:]
                    self.in_tool_call = True
                else:
                    lt = self.buf.rfind("<")
                    if lt < 0:
                        events.append(("content", self.buf))
                        self.buf = ""
                    else:
                        tail = self.buf[lt:]
                        if start_tag.startswith(tail):
                            if lt > 0:
                                events.append(("content", self.buf[:lt]))
                                self.buf = tail
                        else:
                            events.append(("content", self.buf))
                            self.buf = ""
                    break
            else:
                end_tag = "</tool_call>"
                idx = self.buf.find(end_tag)
                if idx >= 0:
                    block = self.buf[: idx + len(end_tag)]
                    self.tool_raw.append(block)
                    self.buf = self.buf[idx + len(end_tag) :]
                    self.in_tool_call = False
                else:
                    break
        return events

    def finish(self):
        events = []
        if self.buf:
            if self.in_thinking:
                events.append(("reasoning", self.buf))
            elif self.in_tool_call:
                self.tool_raw.append(self.buf)
            else:
                events.append(("content", self.buf))
            self.buf = ""
        tool_calls = []
        if self.tool_raw:
            _, tool_calls = parse_tool_calls("\n".join(self.tool_raw))
        return events, tool_calls


class EngineRuntime:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        self.tok = Tokenizer.from_file(args.tokenizer)
        self.tmpl = build_template(args.chat_template)
        self.lib = load_cuda_dll(args.dll)
        kv_map = {"fp16": 0, "f16": 0, "q8": 1, "q8_0": 1, "nvfp4": 2, "q8k4v": 3, "fp8": 4}
        kv_code = kv_map.get(str(args.kv_type).lower(), 1)
        if hasattr(self.lib, "lfm3_create_ex"):
            self.handle = self.lib.lfm3_create_ex(args.pack.encode("utf-8"), int(args.ctx_size), int(kv_code))
        else:
            self.handle = self.lib.lfm3_create(args.pack.encode("utf-8"), int(args.ctx_size))
        if not self.handle:
            raise RuntimeError(f"Failed to load {args.pack}")
        self.load_s = time.perf_counter() - t0
        self.out_buf = (ctypes.c_int32 * 16384)()
        self.req_counter = 0
        # Warmup CUDA graph on startup so first user request is instant!
        w_ids = self.tok.encode("<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>", add_special_tokens=False).ids
        self.generate_tokens(w_ids, max_tokens=16, temperature=0.0, top_k=1, spec_mode=args.spec_mode)
        self.lib.lfm3_reset_cache(self.handle)
        print(
            f"[lfm3-cuda] Ready on http://{args.host}:{args.port} | alias={args.alias} | "
            f"ctx={args.ctx_size} | kv={args.kv_type} | spec_mode={args.spec_mode} | load={self.load_s:.2f}s",
            flush=True,
        )

    def render_prompt(self, messages, tools=None, enable_thinking=True):
        norm_msgs = normalize_messages(messages)
        return self.tmpl.render(
            bos_token="<|startoftext|>",
            messages=norm_msgs,
            tools=tools or None,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            preserve_thinking=False,
        )

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode_ids(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def generate_tokens(self, prompt_ids, max_tokens=1024, temperature=0.1, top_k=50, seed=None, spec_mode=None, on_ids=None):
        if spec_mode is None:
            spec_mode = self.args.spec_mode
        if seed is None:
            self.req_counter += 1
            seed = (int(time.time() * 1000) ^ (self.req_counter * 2654435761)) & 0xFFFFFFFF

        with self.lock:
            n_p = len(prompt_ids)
            p_arr = (ctypes.c_int32 * n_p)(*prompt_ids)
            stats = LFM3Stats()

            if on_ids is not None:
                def _cb(ptr, n_new, _ud):
                    chunk = [ptr[i] for i in range(n_new)]
                    return 1 if on_ids(chunk) else 0
                c_cb = TOKEN_CB(_cb)
            else:
                c_cb = TOKEN_CB(0)

            n_out = self.lib.lfm3_generate(
                self.handle,
                p_arr,
                n_p,
                int(max_tokens),
                float(temperature),
                int(top_k),
                int(seed),
                int(spec_mode),
                self.out_buf,
                c_cb,
                None,
                ctypes.byref(stats),
            )
            out_ids = [self.out_buf[i] for i in range(n_out)]
            return out_ids, stats


def make_handler(rt: EngineRuntime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if rt.args.verbose:
                super().log_message(fmt, *args)

        def _cors(self):
            origin = self.headers.get("Origin")
            if origin and (origin.startswith("http://127.0.0.1:") or origin.startswith("http://localhost:")):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                return self._send_json(200, {"status": "ok"})
            if path in ("/v1/models", "/models"):
                return self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": rt.args.alias,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "lfm3-cuda-sm120a",
                                "meta": {
                                    "n_ctx_train": 262144,
                                    "n_embd": 2048,
                                    "n_params": 1700000000,
                                    "engine": "lfm3-cuda-sm120a-nvfp4-dspark",
                                },
                            }
                        ],
                    },
                )
            if path == "/props":
                return self._send_json(
                    200,
                    {
                        "default_generation_settings": {
                            "n_ctx": rt.args.ctx_size,
                            "params": {
                                "temperature": rt.args.temp,
                                "top_k": rt.args.top_k,
                            },
                        },
                        "total_slots": 1,
                        "model_alias": rt.args.alias,
                        "model_path": rt.args.pack,
                        "modalities": {"vision": False, "audio": False},
                    },
                )
            return self._send_json(404, {"error": f"not found: {path}"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:
                return self._send_json(400, {"error": f"invalid json: {e}"})

            if path == "/reset-cache":
                with rt.lock:
                    rt.lib.lfm3_reset_cache(rt.handle)
                return self._send_json(200, {"status": "ok"})

            if path in ("/v1/chat/completions", "/chat/completions"):
                return self._handle_chat(body)

            if path in ("/v1/completions", "/completion"):
                return self._handle_completion(body)

            return self._send_json(404, {"error": f"not found: {path}"})

        def _build_timings(self, stats: LFM3Stats):
            pp_new = max(1, stats.prompt_n - stats.prompt_cached_n)
            pp_tps = (pp_new / (stats.prompt_ms / 1000.0)) if stats.prompt_ms > 0 else 0.0
            gen_n = max(0, stats.gen_n)
            dec_tps = (max(0, gen_n - 1) / (stats.decode_ms / 1000.0)) if stats.decode_ms > 0 and gen_n > 1 else 0.0
            return {
                "cache_n": int(stats.prompt_cached_n),
                "prompt_n": int(stats.prompt_n),
                "prompt_ms": round(stats.prompt_ms, 2),
                "prompt_per_second": round(pp_tps, 1),
                "predicted_n": int(gen_n),
                "predicted_ms": round(stats.decode_ms, 2),
                "predicted_per_second": round(dec_tps, 1),
                "draft_n": int(stats.draft_n),
                "draft_n_accepted": int(stats.draft_acc),
            }

        def _handle_completion(self, body):
            prompt = body.get("prompt", "")
            prompt_ids = prompt if isinstance(prompt, list) else rt.encode(str(prompt))
            max_toks = int(body.get("max_tokens") or body.get("n_predict") or 512)
            temp = float(body.get("temperature", rt.args.temp))
            top_k = int(body.get("top_k", rt.args.top_k))
            seed = body.get("seed")
            spec_mode = int(body.get("spec_mode", rt.args.spec_mode))
            if body.get("cache_prompt") is False:
                with rt.lock:
                    rt.lib.lfm3_reset_cache(rt.handle)

            out_ids, stats = rt.generate_tokens(
                prompt_ids, max_tokens=max_toks, temperature=temp, top_k=top_k, seed=seed, spec_mode=spec_mode
            )
            trimmed = [i for i in out_ids if i != EOS_TOK]
            text = rt.decode_ids(trimmed)
            timings = self._build_timings(stats)
            return self._send_json(
                200,
                {
                    "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": body.get("model") or rt.args.alias,
                    "content": text,
                    "choices": [{"index": 0, "text": text, "finish_reason": "stop" if EOS_TOK in out_ids else "length"}],
                    "usage": {
                        "prompt_tokens": int(stats.prompt_n),
                        "completion_tokens": int(stats.gen_n),
                        "total_tokens": int(stats.prompt_n + stats.gen_n),
                    },
                    "timings": timings,
                },
            )

        def _handle_chat(self, body):
            messages = body.get("messages") or []
            tools = body.get("tools") or None
            kwargs = body.get("chat_template_kwargs") or {}
            enable_thinking = bool(kwargs.get("enable_thinking", True))
            if body.get("reasoning_effort") == "none":
                enable_thinking = False

            max_toks = int(body.get("max_tokens") or body.get("max_completion_tokens") or 2048)
            temp = float(body.get("temperature", rt.args.temp))
            top_k = int(body.get("top_k", rt.args.top_k))
            seed = body.get("seed")
            spec_mode = int(body.get("spec_mode", rt.args.spec_mode))
            stream = bool(body.get("stream", False))
            stop_seqs = body.get("stop") or []
            if isinstance(stop_seqs, str):
                stop_seqs = [stop_seqs]

            prompt_str = rt.render_prompt(messages, tools=tools, enable_thinking=enable_thinking)
            prompt_ids = rt.encode(prompt_str)
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            model_name = body.get("model") or rt.args.alias

            if not stream:
                out_ids, stats = rt.generate_tokens(
                    prompt_ids, max_tokens=max_toks, temperature=temp, top_k=top_k, seed=seed, spec_mode=spec_mode
                )
                hit_eos = EOS_TOK in out_ids
                clean_ids = []
                for tid in out_ids:
                    if tid == EOS_TOK:
                        break
                    clean_ids.append(tid)
                full_text = rt.decode_ids(clean_ids)
                for s in stop_seqs:
                    if s and s in full_text:
                        full_text = full_text.split(s, 1)[0]
                        hit_eos = True
                reasoning = ""
                content = full_text
                if enable_thinking:
                    if "</think>" in full_text:
                        reasoning, content = full_text.split("</think>", 1)
                    else:
                        reasoning, content = full_text, ""
                tool_calls = []
                if tools and "<tool_call>" in content:
                    content, tool_calls = parse_tool_calls(content)
                msg = {"role": "assistant", "content": content if (content or not tool_calls) else None}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                finish = "tool_calls" if tool_calls else ("stop" if hit_eos else "length")
                timings = self._build_timings(stats)
                return self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                        "usage": {
                            "prompt_tokens": int(stats.prompt_n),
                            "completion_tokens": int(stats.gen_n),
                            "total_tokens": int(stats.prompt_n + stats.gen_n),
                        },
                        "timings": timings,
                    },
                )

            # Streaming SSE!
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def write_sse(payload):
                line = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            parser = StreamParser(in_thinking=enable_thinking, has_tools=bool(tools))
            all_ids = []
            pending_ids = []
            emitted_tail = ""
            sent_role = False
            client_dead = False
            hit_stop = False
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass

            def emit_events(events):
                nonlocal sent_role, client_dead
                for kind, txt in events:
                    if not txt:
                        continue
                    delta = {}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    delta["reasoning_content" if kind == "reasoning" else "content"] = txt
                    try:
                        write_sse({
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        })
                    except Exception:
                        client_dead = True
                        return

            def on_ids(chunk_ids):
                nonlocal emitted_tail, hit_stop
                if client_dead:
                    return True
                for tid in chunk_ids:
                    if tid == EOS_TOK:
                        hit_stop = True
                        break
                    all_ids.append(tid)
                    pending_ids.append(tid)
                if not pending_ids:
                    return hit_stop or client_dead
                # O(1) incremental decode (no O(N^2) full-sequence re-decode!)
                # Hold back incomplete multi-byte UTF-8 sequences (\ufffd) until completed.
                delta_txt = rt.decode_ids(pending_ids)
                if "\ufffd" in delta_txt:
                    return hit_stop
                pending_ids.clear()
                if delta_txt:
                    if stop_seqs:
                        window = emitted_tail + delta_txt
                        for s in stop_seqs:
                            if s and s in window:
                                cut = window.find(s)
                                keep = max(0, cut - len(emitted_tail))
                                if keep > 0:
                                    emit_events(parser.feed(delta_txt[:keep]))
                                hit_stop = True
                                return True
                        emitted_tail = window[-64:]
                    emit_events(parser.feed(delta_txt))
                return hit_stop or client_dead

            out_ids, stats = rt.generate_tokens(
                prompt_ids,
                max_tokens=max_toks,
                temperature=temp,
                top_k=top_k,
                seed=seed,
                spec_mode=spec_mode,
                on_ids=on_ids,
            )

            # Flush any trailing buffered text or parsed tool_calls
            if not client_dead:
                if pending_ids:
                    delta_txt = rt.decode_ids(pending_ids)
                    pending_ids.clear()
                    if delta_txt:
                        emit_events(parser.feed(delta_txt))
                tail_events, tool_calls = parser.finish()
                emit_events(tail_events)

                if tool_calls:
                    tc_deltas = []
                    for i, tc in enumerate(tool_calls):
                        tc_deltas.append({
                            "index": i,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        })
                    delta = {"tool_calls": tc_deltas}
                    if not sent_role:
                        delta["role"] = "assistant"
                        sent_role = True
                    write_sse({
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    })

                hit_eos = hit_stop or (EOS_TOK in out_ids)
                finish = "tool_calls" if tool_calls else ("stop" if hit_eos else "length")
                timings = self._build_timings(stats)
                write_sse({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": int(stats.prompt_n),
                        "completion_tokens": int(stats.gen_n),
                        "total_tokens": int(stats.prompt_n + stats.gen_n),
                    },
                    "timings": timings,
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

    return Handler


def main():
    ap = argparse.ArgumentParser(description="LFM3-1.7B Blackwell sm_120a Fast Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--alias", default="lfm3-1.7b")
    ap.add_argument("--spec-mode", type=int, default=3, help="0=nospec, 1=lin_k5, 2=lin_k6, 3=tree8_k6 (default), 4=tree16_k7, 5=lin_k7")
    ap.add_argument("--kv-type", default="q8", help="Full-attn KV format: fp16, q8, nvfp4, q8k4v, fp8")
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--dll", default=DEFAULT_DLL)
    ap.add_argument("--pack", default=DEFAULT_PACK)
    ap.add_argument("--tokenizer", default=DEFAULT_TOK)
    ap.add_argument("--chat-template", default=DEFAULT_TMPL)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    rt = EngineRuntime(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(rt))
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        rt.lib.lfm3_destroy(rt.handle)


if __name__ == "__main__":
    main()
