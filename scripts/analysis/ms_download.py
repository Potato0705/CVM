#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Download a model from ModelScope via direct HTTP (HF + hf-mirror are unreachable from this
server; only modelscope.cn is). No modelscope package needed. Resumable-ish: skips files whose
size already matches. Usage: python ms_download.py Qwen/Qwen2.5-7B-Instruct models/Qwen2.5-7B-Instruct
"""
import urllib.request, json, os, sys, shutil

MODEL_ID = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-7B-Instruct"
OUT = sys.argv[2] if len(sys.argv) > 2 else "models/" + MODEL_ID.split("/")[-1]
API = f"https://modelscope.cn/api/v1/models/{MODEL_ID}/repo/files?Revision=master"
BASE = f"https://modelscope.cn/models/{MODEL_ID}/resolve/master/"
os.makedirs(OUT, exist_ok=True)


def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    return urllib.request.urlopen(req, timeout=timeout)


files = json.load(fetch(API))["Data"]["Files"]
print(f"[ms] {MODEL_ID} -> {OUT}: {len(files)} entries", flush=True)
for f in files:
    path, size = f["Path"], f.get("Size", 0)
    if f.get("Type") == "tree":
        continue
    dst = os.path.join(OUT, path)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if os.path.exists(dst) and size > 0 and abs(os.path.getsize(dst) - size) < 4096:
        print(f"[ms] skip {path} (have {os.path.getsize(dst)} ~ {size})", flush=True)
        continue
    for attempt in range(4):
        try:
            print(f"[ms] GET {path} ({size/1e6:.1f}MB) try{attempt+1}", flush=True)
            with fetch(BASE + path, timeout=180) as r, open(dst, "wb") as w:
                shutil.copyfileobj(r, w, 1 << 20)
            got = os.path.getsize(dst)
            if size > 0 and abs(got - size) > 4096:
                raise IOError(f"size mismatch got {got} want {size}")
            print(f"[ms]   done {got/1e6:.1f}MB", flush=True)
            break
        except Exception as e:
            print(f"[ms]   ERR {type(e).__name__} {str(e)[:140]}", flush=True)
            if attempt == 3:
                print("[ms] FAILED", flush=True)
                sys.exit(1)
print("ALL_FILES_DONE", flush=True)
