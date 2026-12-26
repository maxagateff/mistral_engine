import os
import json
import time
import threading
from pathlib import Path

import torch
import torch.nn.functional as F

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from safetensors import safe_open
from tokenizers import Tokenizer


DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16

CHECKPOINT = Path("./checkpoint")
GPU_LAYERS = int(os.getenv("GPU_LAYERS", "8"))
MAX_CONTEXT = 2048


class Mistral:
    def __init__(self):
        with (CHECKPOINT / "config.json").open() as f: self.config = json.load(f)
        self.n_layers = self.config["num_hidden_layers"]
        self.n_heads = self.config["num_attention_heads"]
        self.n_kv_heads = self.config["num_key_value_heads"]
        self.head_dim = self.config["hidden_size"] // self.n_heads
        self.eps = self.config["rms_norm_eps"]
        self.tokenizer = Tokenizer.from_file(str(CHECKPOINT / "tokenizer.json")).compile()
        self.cpu_weights = {}
        self.gpu_weights = {}
        self.load_checkpoint()
        self.inv_freq = 1.0 / (self.config["rope_theta"] ** (torch.arange(0, self.head_dim, 2, device=DEVICE, dtype=torch.float32) / self.head_dim))

    def load_checkpoint(self):
        for path in sorted(CHECKPOINT.glob("model-*.safetensors")):
            print(f"Loading {path.name}", flush=True)
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for name in f.keys():
                    self.cpu_weights[name] = f.get_tensor(name)

        for name, weight in self.cpu_weights.items():
            resident = not name.startswith("model.layers.")

            if name.startswith("model.layers."):
                layer_id = int(name.split(".")[2])
                resident = layer_id < GPU_LAYERS

            if resident: self.gpu_weights[name] = weight.to(DEVICE, dtype=DTYPE)

        print(f"Persistent GPU layers: {GPU_LAYERS}")
        print(f"VRAM allocated: {round(torch.cuda.memory_allocated() / 2**30, 2)} GiB")

    def weight(self, name):
        if name in self.gpu_weights: return self.gpu_weights[name]
        return self.cpu_weights[name].to(DEVICE, dtype=DTYPE)

    def norm(self, x, weight):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)

        return y.to(x.dtype) * weight

    @staticmethod
    def rotate_half(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((-b, a), dim=-1)

    def rope(self, q, k, positions):
        freqs = torch.outer(positions.float(), self.inv_freq)
        freqs = torch.cat((freqs, freqs), dim=-1)

        cos = freqs.cos()[None, None].to(q.dtype)
        sin = freqs.sin()[None, None].to(q.dtype)

        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin

        return q, k

    def layer(self, x, index, positions, cache):
        prefix = f"model.layers.{index}"
        def w(name): return self.weight(f"{prefix}.{name}.weight")

        residual = x
        h = self.norm(x, w("input_layernorm"))

        batch, seq, _ = h.shape

        q = F.linear(h, w("self_attn.q_proj"))
        k = F.linear(h, w("self_attn.k_proj"))
        v = F.linear(h, w("self_attn.v_proj"))

        q = q.view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k, positions)

        # KV Cache
        previous = cache[index]

        if previous is not None:
            k = torch.cat((previous[0], k), dim=2)
            v = torch.cat((previous[1], v), dim=2)

        cache[index] = (k, v)

        # Grouped Query Attention
        groups = self.n_heads // self.n_kv_heads

        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=(previous is None), dropout_p=0.0)
        attn = attn.transpose(1, 2).reshape(batch, seq, -1)
        x = residual + F.linear(attn, w("self_attn.o_proj"))
        # Feed-forward / SwiGLU
        residual = x
        h = self.norm(x, w("post_attention_layernorm"))
        gate = F.silu(F.linear(h, w("mlp.gate_proj")))
        up = F.linear(h, w("mlp.up_proj"))
        return residual + F.linear(gate * up, w("mlp.down_proj"))

    @torch.inference_mode()
    def forward(self, tokens, cache):
        offset = 0
        if cache[0] is not None: offset = cache[0][0].shape[2]
        positions = torch.arange(offset, offset + tokens.shape[1], device=DEVICE)
        x = F.embedding(tokens, self.weight("model.embed_tokens.weight"))
        for index in range(self.n_layers): x = self.layer(x, index, positions, cache)
        x = self.norm(x, self.weight("model.norm.weight"))
        return F.linear(x[:, -1], self.weight("lm_head.weight"))

    @torch.inference_mode()
    def generate(self, prompt, max_tokens):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        ids.insert(0, self.config["bos_token_id"])
        if len(ids) + max_tokens > MAX_CONTEXT: raise ValueError("Context limit exceeded")
        tokens = torch.tensor([ids], device=DEVICE, dtype=torch.long)

        cache = [None] * self.n_layers
        generated = []

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        for _ in range(max_tokens):
            logits = self.forward(tokens, cache)
            token = logits.argmax(dim=-1).item()
            generated.append(token)
            if token == self.config["eos_token_id"]: break
            tokens = torch.tensor([[token]], device=DEVICE, dtype=torch.long)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        return {
            "text": self.tokenizer.decode(
                generated,
                skip_special_tokens=True,
            ),
            "generated_tokens": len(generated),
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": round(
                len(generated) / elapsed, 2
            ),
            "peak_vram_gib": round(
                torch.cuda.max_memory_reserved() / 2**30, 2
            ),
        }


app = FastAPI(title="Mistral Inference")

model = Mistral()
lock = threading.Lock()


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(default=32, ge=1, le=128)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": torch.cuda.get_device_name(0),
        "gpu_layers": GPU_LAYERS,
    }


@app.post("/generate")
def generate(request: GenerateRequest):
    with lock:
        try: return model.generate(request.prompt, request.max_tokens)
        except ValueError as exc: raise HTTPException(status_code=400, detail=str(exc))

if __name__ == "__main__": uvicorn.run(app, host="127.0.0.1", port=8000)
