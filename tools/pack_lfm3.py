"""Pack LFM3-1.7B-Q8_0.gguf + LFM3-1.7B-DSpark-Q8_0.gguf into native Blackwell sm_120a NVFP4 binary."""
import argparse, os, struct, time
import numpy as np

# Build exact E4M3FN positive lookup table (0x00..0x7E)
UE4M3_LUT = np.zeros(127, dtype=np.float32)
for u in range(127):
    e = (u >> 3) & 0xF
    m = u & 0x7
    UE4M3_LUT[u] = (m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
# Midpoints for nearest-value UE4M3 quantization
UE4M3_MID = 0.5 * (UE4M3_LUT[:-1] + UE4M3_LUT[1:])

# E2M1 positive levels: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
E2M1_MID = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

def read_gguf(path):
    """Parse GGUF header and return (kv_dict, tensors_dict, data_offset)."""
    with open(path, 'rb') as f:
        magic, ver, n_tensors, n_kv = struct.unpack('<4sIQQ', f.read(24))
        assert magic == b'GGUF'
        def rstr():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n).decode('utf-8', 'replace')
        def rval(t):
            if t == 0: return struct.unpack('<B', f.read(1))[0]
            if t == 1: return struct.unpack('<b', f.read(1))[0]
            if t == 2: return struct.unpack('<H', f.read(2))[0]
            if t == 3: return struct.unpack('<h', f.read(2))[0]
            if t == 4: return struct.unpack('<I', f.read(4))[0]
            if t == 5: return struct.unpack('<i', f.read(4))[0]
            if t == 6: return struct.unpack('<f', f.read(4))[0]
            if t == 7: return struct.unpack('<B', f.read(1))[0] != 0
            if t == 8: return rstr()
            if t == 10: return struct.unpack('<Q', f.read(8))[0]
            if t == 11: return struct.unpack('<q', f.read(8))[0]
            if t == 12: return struct.unpack('<d', f.read(8))[0]
            if t == 9:
                et, ln = struct.unpack('<IQ', f.read(12))
                if ln > 64:
                    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(et)
                    if sz: f.seek(sz * ln, 1); return None
                    for _ in range(ln): rval(et)
                    return None
                return [rval(et) for _ in range(ln)]
            raise ValueError(f'bad kv type {t}')
        kv = {}
        for _ in range(n_kv):
            k = rstr(); t = struct.unpack('<I', f.read(4))[0]; kv[k] = rval(t)
        tensors = {}
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack(f'<{nd}Q', f.read(8 * nd))
            tt = struct.unpack('<I', f.read(4))[0]
            off = struct.unpack('<Q', f.read(8))[0]
            tensors[name] = (dims, tt, off)
        align = kv.get('general.alignment', 32)
        pos = f.tell()
        data_off = (pos + align - 1) // align * align
    return kv, tensors, data_off

def load_tensor_f32(f, data_off, info):
    dims, tt, off = info
    # GGUF dims are reversed relative to numpy row-major: dims=(K, N) -> shape (N, K)
    shape = tuple(reversed(dims))
    numel = 1
    for d in shape: numel *= d
    f.seek(data_off + off)
    if tt == 0: # F32
        return np.frombuffer(f.read(numel * 4), dtype=np.float32).reshape(shape).copy()
    if tt == 1: # F16
        return np.frombuffer(f.read(numel * 2), dtype=np.float16).astype(np.float32).reshape(shape)
    if tt == 30: # BF16
        u16 = np.frombuffer(f.read(numel * 2), dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    if tt == 8: # Q8_0: 32 weights per block = 2B f16 scale + 32B int8 = 34 bytes
        n_blk = numel // 32
        raw = np.frombuffer(f.read(n_blk * 34), dtype=np.uint8).reshape(n_blk, 34)
        scales = raw[:, :2].copy().view(np.float16).astype(np.float32) # (n_blk, 1)
        qs = raw[:, 2:].view(np.int8).astype(np.float32)              # (n_blk, 32)
        return (qs * scales).reshape(shape)
    if tt == 27: # I64
        return np.frombuffer(f.read(numel * 8), dtype=np.int64).reshape(shape).copy()
    raise ValueError(f'Unsupported ggml type {tt} for shape {shape}')

def pack_nvf4_mma(W_f32):
    """
    Pack W_f32 [N, K] (N % 16 == 0, K % 64 == 0) into exact sm_120a m16n8k64.nvf4 layout:
      - alpha_w: float32 global tensor scale
      - W_q: uint32 [N/16, K/64, 32, 4]  (each lane's a0, a1, a2, a3)
      - W_s: uint32 [N/16, K/64, 16]     (each row's 4 x UE4M3 scales packed)
    """
    N, K = W_f32.shape
    assert N % 16 == 0 and K % 64 == 0, f"Bad shape {W_f32.shape}"
    g_amax = float(np.max(np.abs(W_f32)))
    # Leave headroom below 448.0 so UE4M3 never clips
    alpha_w = np.float32(max(g_amax / (6.0 * 384.0), 1e-12))

    # Block-16 quantization
    W_blk = W_f32.reshape(N, K // 16, 16)
    b_amax = np.max(np.abs(W_blk), axis=-1) # [N, K/16]
    s_raw = b_amax / (6.0 * float(alpha_w))
    s_u8 = np.searchsorted(UE4M3_MID, s_raw).astype(np.uint8) # [N, K/16], 0..126
    s_dec = UE4M3_LUT[s_u8] * float(alpha_w)                  # [N, K/16]
    inv_s = np.where(s_dec > 1e-30, 1.0 / np.maximum(s_dec, 1e-30), 0.0).astype(np.float32)

    scaled = W_blk * inv_s[:, :, None] # [-6, 6]
    sign = (scaled < 0).astype(np.uint8) << 3
    mag = np.searchsorted(E2M1_MID, np.abs(scaled)).astype(np.uint8) # 0..7
    nib = (sign | mag).reshape(N, K) # [N, K] uint8 (0..15)

    # Tile to [N/16, K/64, 16, 64]
    NT, KT = N // 16, K // 64
    nib_t = nib.reshape(NT, 16, KT, 64).transpose(0, 2, 1, 3) # [NT, KT, 16, 64]
    # Pack 8 consecutive nibbles along K into uint32 -> [NT, KT, 16, 8]
    nib_g = nib_t.reshape(NT, KT, 16, 8, 8).astype(np.uint32)
    u32 = (
        nib_g[..., 0] | (nib_g[..., 1] << 4) | (nib_g[..., 2] << 8) | (nib_g[..., 3] << 12) |
        (nib_g[..., 4] << 16) | (nib_g[..., 5] << 20) | (nib_g[..., 6] << 24) | (nib_g[..., 7] << 28)
    ) # [NT, KT, 16, 8]

    # Map to 32 lanes (g=0..7, t=0..3):
    #   a0 = u32[:, :, g,     t]
    #   a1 = u32[:, :, g + 8, t]
    #   a2 = u32[:, :, g,     t + 4]
    #   a3 = u32[:, :, g + 8, t + 4]
    W_q = np.empty((NT, KT, 8, 4, 4), dtype=np.uint32)
    W_q[:, :, :, :, 0] = u32[:, :, 0:8,  0:4]
    W_q[:, :, :, :, 1] = u32[:, :, 8:16, 0:4]
    W_q[:, :, :, :, 2] = u32[:, :, 0:8,  4:8]
    W_q[:, :, :, :, 3] = u32[:, :, 8:16, 4:8]
    W_q = W_q.reshape(NT, KT, 32, 4)

    # Pack scales: [N, K/16] -> [NT, 16, KT, 4] -> [NT, KT, 16, 4] -> uint32 [NT, KT, 16]
    s_t = s_u8.reshape(NT, 16, KT, 4).transpose(0, 2, 1, 3).astype(np.uint32)
    W_s = s_t[..., 0] | (s_t[..., 1] << 8) | (s_t[..., 2] << 16) | (s_t[..., 3] << 24)
    return float(alpha_w), np.ascontiguousarray(W_q), np.ascontiguousarray(W_s)

def main():
    ap = argparse.ArgumentParser(description="Pack LFM3-1.7B GGUF + DSpark GGUF into sm_120a NVFP4 binary.")
    ap.add_argument("--target", default="LFM3-1.7B-Q8_0.gguf")
    ap.add_argument("--dspark", default="LFM3-1.7B-DSpark-Q8_0.gguf")
    ap.add_argument("--out", default=os.path.join("models", "lfm3-1.7b-sm120.nvf4"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    tgt_path = args.target
    dsp_path = args.dspark
    out_path = args.out

    kv_t, ten_t, off_t = read_gguf(tgt_path)
    kv_d, ten_d, off_d = read_gguf(dsp_path)

    ft = open(tgt_path, 'rb')
    fd = open(dsp_path, 'rb')

    # Print rope_freqs to verify exact RoPE behavior!
    rf = load_tensor_f32(ft, off_t, ten_t['rope_freqs.weight'])
    print("rope_freqs.weight (64):", rf[:8], "...", rf[28:36], "...", rf[-4:])

    # Record directory of named blobs: (name, dtype_code, shape, alpha, raw_bytes)
    # dtype_code: 0=F32, 1=F16, 2=I32, 10=NVF4_MMA (payload = W_q then W_s)
    entries = []
    def add_raw(name, arr, code):
        b = np.ascontiguousarray(arr).tobytes()
        entries.append((name, code, list(arr.shape), 1.0, b))

    def add_nvf4(name, W_f32):
        alpha, wq, ws = pack_nvf4_mma(W_f32)
        b = wq.tobytes() + ws.tobytes()
        entries.append((name, 10, list(W_f32.shape), alpha, b))

    # --- TARGET MODEL ---
    print("Packing target token_embd / lm_head...")
    embd = load_tensor_f32(ft, off_t, ten_t['token_embd.weight']) # [128000, 2048]
    add_raw('tgt.tok_embd_f16', embd.astype(np.float16), 1)       # lossless embedding gather (524 MB)
    add_nvf4('tgt.lm_head', embd)                                  # fast NVFP4 lm_head (147 MB)
    del embd
    add_raw('tgt.output_norm', load_tensor_f32(ft, off_t, ten_t['output_norm.weight']), 0)
    add_raw('tgt.rope_freqs', rf, 0)

    is_attn_layers = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    for il in range(24):
        p = f'blk.{il}.'
        add_raw(f'tgt.L{il}.attn_norm', load_tensor_f32(ft, off_t, ten_t[p+'attn_norm.weight']), 0)
        add_raw(f'tgt.L{il}.attn_post_norm', load_tensor_f32(ft, off_t, ten_t[p+'post_attention_norm.weight']), 0)
        add_raw(f'tgt.L{il}.ffn_norm', load_tensor_f32(ft, off_t, ten_t[p+'ffn_norm.weight']), 0)
        add_raw(f'tgt.L{il}.ffn_post_norm', load_tensor_f32(ft, off_t, ten_t[p+'post_ffw_norm.weight']), 0)

        if il in is_attn_layers:
            wq = load_tensor_f32(ft, off_t, ten_t[p+'attn_q.weight'])
            wk = load_tensor_f32(ft, off_t, ten_t[p+'attn_k.weight'])
            wv = load_tensor_f32(ft, off_t, ten_t[p+'attn_v.weight'])
            add_nvf4(f'tgt.L{il}.qkv', np.concatenate([wq, wk, wv], axis=0))
            add_nvf4(f'tgt.L{il}.wo', load_tensor_f32(ft, off_t, ten_t[p+'attn_output.weight']))
            add_raw(f'tgt.L{il}.q_norm', load_tensor_f32(ft, off_t, ten_t[p+'attn_q_norm.weight']), 0)
            add_raw(f'tgt.L{il}.k_norm', load_tensor_f32(ft, off_t, ten_t[p+'attn_k_norm.weight']), 0)
            add_raw(f'tgt.L{il}.attn_gate', load_tensor_f32(ft, off_t, ten_t[p+'attn_gate.weight']).astype(np.float16), 1)
        else:
            add_nvf4(f'tgt.L{il}.conv_in', load_tensor_f32(ft, off_t, ten_t[p+'shortconv.in_proj.weight']))
            add_nvf4(f'tgt.L{il}.conv_out', load_tensor_f32(ft, off_t, ten_t[p+'shortconv.out_proj.weight']))
            add_raw(f'tgt.L{il}.conv_w', load_tensor_f32(ft, off_t, ten_t[p+'shortconv.conv.weight']), 0) # [2048, 7]

        fg = load_tensor_f32(ft, off_t, ten_t[p+'ffn_gate.weight'])
        fu = load_tensor_f32(ft, off_t, ten_t[p+'ffn_up.weight'])
        add_nvf4(f'tgt.L{il}.ffn_gu', np.concatenate([fg, fu], axis=0))
        add_nvf4(f'tgt.L{il}.ffn_dn', load_tensor_f32(ft, off_t, ten_t[p+'ffn_down.weight']))
        if il % 6 == 5:
            print(f"  packed target layers 0..{il} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # --- DSPARK DRAFTER ---
    print("Packing DSpark-Q8_0 -> NVFP4...", flush=True)
    add_nvf4('dsp.fc', load_tensor_f32(fd, off_d, ten_d['fc.weight']))
    add_raw('dsp.enc_norm', load_tensor_f32(fd, off_d, ten_d['enc.output_norm.weight']), 0)
    add_raw('dsp.output_norm', load_tensor_f32(fd, off_d, ten_d['output_norm.weight']), 0)
    add_nvf4('dsp.output', load_tensor_f32(fd, off_d, ten_d['output.weight'])) # [32000, 2048]
    add_raw('dsp.markov_w1_f16', load_tensor_f32(fd, off_d, ten_d['markov_w1.weight']).astype(np.float16), 1) # [128000, 256]
    add_nvf4('dsp.markov_w2', load_tensor_f32(fd, off_d, ten_d['markov_w2.weight'])) # [32000, 256]
    add_raw('dsp.d2t', load_tensor_f32(fd, off_d, ten_d['d2t']).astype(np.int32), 2) # [32000]
    add_raw('dsp.conf_w', load_tensor_f32(fd, off_d, ten_d['conf_proj.weight']), 0)
    add_raw('dsp.conf_b', load_tensor_f32(fd, off_d, ten_d['conf_proj.bias']), 0)

    for il in range(4):
        p = f'blk.{il}.'
        add_raw(f'dsp.L{il}.attn_norm', load_tensor_f32(fd, off_d, ten_d[p+'attn_norm.weight']), 0)
        add_raw(f'dsp.L{il}.ffn_norm', load_tensor_f32(fd, off_d, ten_d[p+'ffn_norm.weight']), 0)
        wq = load_tensor_f32(fd, off_d, ten_d[p+'attn_q.weight'])
        wk = load_tensor_f32(fd, off_d, ten_d[p+'attn_k.weight'])
        wv = load_tensor_f32(fd, off_d, ten_d[p+'attn_v.weight'])
        add_nvf4(f'dsp.L{il}.qkv', np.concatenate([wq, wk, wv], axis=0))
        add_nvf4(f'dsp.L{il}.kv', np.concatenate([wk, wv], axis=0)) # separate fused KV for fast inject!
        add_nvf4(f'dsp.L{il}.wo', load_tensor_f32(fd, off_d, ten_d[p+'attn_output.weight']))
        add_raw(f'dsp.L{il}.q_norm', load_tensor_f32(fd, off_d, ten_d[p+'attn_q_norm.weight']), 0)
        add_raw(f'dsp.L{il}.k_norm', load_tensor_f32(fd, off_d, ten_d[p+'attn_k_norm.weight']), 0)
        fg = load_tensor_f32(fd, off_d, ten_d[p+'ffn_gate.weight'])
        fu = load_tensor_f32(fd, off_d, ten_d[p+'ffn_up.weight'])
        add_nvf4(f'dsp.L{il}.ffn_gu', np.concatenate([fg, fu], axis=0))
        add_nvf4(f'dsp.L{il}.ffn_dn', load_tensor_f32(fd, off_d, ten_d[p+'ffn_down.weight']))

    ft.close(); fd.close()

    # Write binary pack with 256-byte aligned payloads:
    # Header: magic 'LFM3NVF4' (8B), version uint32 (1), n_entries uint32
    # Directory: for each entry: name_len u16, name bytes, code u32, ndim u32, dims[4] u32, alpha f32, offset u64, nbytes u64
    dir_entries = []
    # Compute header+dir size first
    hdr_sz = 16
    for name, code, shape, alpha, b in entries:
        hdr_sz += 2 + len(name.encode()) + 4 + 4 + 16 + 4 + 8 + 8
    cur_off = (hdr_sz + 255) // 256 * 256
    with open(out_path, 'wb') as out:
        out.write(b'LFM3NVF4')
        out.write(struct.pack('<II', 1, len(entries)))
        offsets = []
        for name, code, shape, alpha, b in entries:
            nb = len(b)
            offsets.append(cur_off)
            dims4 = (shape + [1, 1, 1, 1])[:4]
            nb_name = name.encode()
            out.write(struct.pack('<H', len(nb_name)))
            out.write(nb_name)
            out.write(struct.pack('<II4IfQQ', code, len(shape), *dims4, float(alpha), cur_off, nb))
            cur_off = (cur_off + nb + 255) // 256 * 256
        for (name, code, shape, alpha, b), off in zip(entries, offsets):
            pad = off - out.tell()
            if pad > 0: out.write(b'\x00' * pad)
            out.write(b)

    sz_mb = os.path.getsize(out_path) / 1e6
    print(f"DONE! Wrote {out_path} ({sz_mb:.1f} MB, {len(entries)} tensors) in {time.perf_counter()-t0:.1f}s")

if __name__ == '__main__':
    main()
