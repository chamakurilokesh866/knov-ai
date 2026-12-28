"""WiseNtry-1B Hugging Face Space: ZeroGPU Gradio UI + OpenAI API.

Serves the merged WiseNtry-1B checkpoint (Qwen2.5-1.5B-Instruct QLoRA
fine-tune) as a Gradio SDK Space so it can run on free ZeroGPU:

  /                       Gradio chat UI (ZeroGPU via the Gradio queue)
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream=true supported via SSE)

ZeroGPU notes (https://huggingface.co/docs/hub/spaces-zerogpu):
  * The Space must use the Gradio SDK (see README.md frontmatter),
    not Docker, and `import spaces` + `@spaces.GPU` request the GPU.
  * The model is loaded to CUDA at startup; ZeroGPU virtualises the
    device and only attaches a real GPU inside @spaces.GPU calls.
  * GPU allocation happens through the Gradio queue, so the chat UI
    (and its /gradio_api/ endpoint) is the ZeroGPU path. The FastAPI
    /v1/chat/completions route calls the same decorated function and
    works on CPU / dedicated-GPU hardware; on ZeroGPU prefer the
    Gradio API for guaranteed GPU allocation.

Environment (set as Space secrets/variables, never in code):
  MODEL_ID       HF model repo id, e.g. "<user>/knov-1b" (required)
  HF_TOKEN       only if the model repo is private
  SPACE_API_KEY  optional bearer key; when set, API requests must send it
  MAX_NEW_TOKENS default generation cap (default 512)

Point WiseNtry AI at this Space from Render:
  WISENTRY_BASE_URL=https://<user>-knov-1b.hf.space/v1
  WISENTRY_MODEL=knov-1b
  WISENTRY_API_KEY=<same value as SPACE_API_KEY, if set>
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import Iterator, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

try:  # ZeroGPU runtime; absent on local/CPU runs.
    import spaces

    HAS_SPACES = True
except ImportError:  # pragma: no cover - local fallback
    HAS_SPACES = False

    class _SpacesFallback:
        """No-op @spaces.GPU so the app also runs off ZeroGPU."""

        @staticmethod
        def GPU(_fn=None, **_kwargs):
            if _fn is None:
                return lambda fn: fn
            return _fn

    spaces = _SpacesFallback()  # type: ignore[assignment]

try:
    import gradio as gr
except ImportError:  # pragma: no cover - API-only local run
    gr = None  # type: ignore[assignment]

MODEL_ID = os.environ.get("MODEL_ID", "").strip()
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "knov-1b").strip()
SPACE_API_KEY = os.environ.get("SPACE_API_KEY", "").strip()
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))

app = FastAPI(title="WiseNtry-1B", version="2.0.0")

_lock = threading.Lock()
_model = None
_tokenizer = None
_load_error: Optional[str] = None


def _load_model() -> None:
    """Lazy-load once; record (don't raise) load errors for /health."""
    global _model, _tokenizer, _load_error
    if _model is not None or _load_error is not None:
        return
    if not MODEL_ID:
        _load_error = "MODEL_ID env var is not set"
        return
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token = os.environ.get("HF_TOKEN") or None
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
        if HAS_SPACES:
            # ZeroGPU pattern: load to CUDA at startup; the real GPU is
            # attached only while an @spaces.GPU function runs.
            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, token=token, torch_dtype=torch.float16,
            ).to("cuda")
        elif torch.cuda.is_available():
            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, token=token, torch_dtype=torch.float16,
                device_map="auto",
            )
        else:
            # Free CPU Spaces: float32, slow but functional for a 1.5B model.
            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, token=token, torch_dtype=torch.float32,
            )
        _model.eval()
    except Exception as exc:  # surfaced via /health, never a stack trace
        _load_error = f"{type(exc).__name__}: {exc}"[:300]


# On ZeroGPU, preload at startup so the first queued request does not
# spend its GPU duration downloading/loading the checkpoint.
if HAS_SPACES and MODEL_ID:
    _load_model()


def _check_auth(authorization: Optional[str]) -> None:
    if not SPACE_API_KEY:
        return
    expected = f"Bearer {SPACE_API_KEY}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = SERVED_MODEL_NAME
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    stream: bool = False


@spaces.GPU(duration=180)
def _generate_gpu(messages: list[dict], temperature: float,
                  max_new_tokens: int) -> tuple[str, int, int]:
    """Generate one reply. On ZeroGPU this is where the GPU attaches."""
    import torch

    _load_model()
    if _model is None:
        raise RuntimeError(f"model not loaded: {_load_error}")
    prompt = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = _tokenizer(prompt, return_tensors="pt").to(_model.device)
    prompt_tokens = int(inputs["input_ids"].shape[1])
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": _tokenizer.eos_token_id,
    }
    if temperature and temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kwargs.update(do_sample=False)
    with torch.no_grad():
        output = _model.generate(**inputs, **kwargs)
    new_tokens = output[0][prompt_tokens:]
    text = _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text, prompt_tokens, int(new_tokens.shape[0])


def _generate_text(messages: list[dict], temperature: float,
                   max_new_tokens: int) -> tuple[str, int, int]:
    with _lock:
        return _generate_gpu(messages, temperature, max_new_tokens)


@app.get("/health")
def health() -> dict:
    _load_model()
    return {
        "ok": _model is not None,
        "model": SERVED_MODEL_NAME,
        "model_id": MODEL_ID or None,
        "loaded": _model is not None,
        "zerogpu": HAS_SPACES,
        "error": _load_error,
    }


@app.get("/v1/models")
def list_models(authorization: Optional[str] = Header(default=None)) -> dict:
    _check_auth(authorization)
    return {
        "object": "list",
        "data": [{
            "id": SERVED_MODEL_NAME,
            "object": "model",
            "owned_by": "wisentry",
        }],
    }


@app.post("/v1/chat/completions")
def chat_completions(
    body: ChatRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
):
    _check_auth(authorization)
    _load_model()
    if _model is None:
        raise HTTPException(status_code=503,
                            detail=f"model not loaded: {_load_error}")
    messages = [{"role": m.role, "content": m.content} for m in body.messages]
    max_new = body.max_tokens or DEFAULT_MAX_NEW_TOKENS
    max_new = max(1, min(int(max_new), 2048))
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if body.stream:
        def events() -> Iterator[str]:
            # Generate first, then stream word-sized chunks so
            # OpenAI-compatible clients see standard SSE deltas.
            text, _p, _c = _generate_text(messages, body.temperature, max_new)
            words = text.split(" ")
            for i, word in enumerate(words):
                piece = word if i == 0 else " " + word
                chunk = {
                    "id": completion_id, "object": "chat.completion.chunk",
                    "created": created, "model": SERVED_MODEL_NAME,
                    "choices": [{"index": 0,
                                 "delta": {"content": piece},
                                 "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
            final = {
                "id": completion_id, "object": "chat.completion.chunk",
                "created": created, "model": SERVED_MODEL_NAME,
                "choices": [{"index": 0, "delta": {},
                             "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    text, prompt_tokens, completion_tokens = _generate_text(
        messages, body.temperature, max_new,
    )
    return JSONResponse({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": SERVED_MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    })


def _gradio_respond(message: str, history: list,
                    temperature: float, max_new_tokens: int):
    """Gradio chat handler; runs through the queue so ZeroGPU attaches."""
    history = list(history or [])
    text = (message or "").strip()
    if not text:
        return history, ""
    messages = [
        {"role": item["role"], "content": item["content"]}
        for item in history
        if isinstance(item, dict) and item.get("role") in ("user", "assistant")
    ]
    messages.append({"role": "user", "content": text})
    try:
        reply, _p, _c = _generate_text(
            messages, float(temperature),
            max(1, min(int(max_new_tokens), 2048)),
        )
    except Exception as exc:  # shown in-chat, never a stack trace
        reply = f"Model unavailable: {type(exc).__name__}: {exc}"[:300]
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    return history, ""


def _build_demo():
    with gr.Blocks(title="WiseNtry-1B") as demo:
        gr.Markdown(
            "# WiseNtry-1B\n"
            "Qwen2.5-1.5B-Instruct QLoRA fine-tune (28,150 examples), "
            "served on ZeroGPU. OpenAI-compatible API at "
            "`/v1/chat/completions`."
        )
        chatbot = gr.Chatbot(type="messages", label="WiseNtry-1B")
        msg = gr.Textbox(label="Message", placeholder="Ask WiseNtry-1B…")
        with gr.Row():
            temperature = gr.Slider(0.0, 1.0, value=0.2, step=0.05,
                                    label="Temperature")
            max_new = gr.Slider(16, 2048, value=DEFAULT_MAX_NEW_TOKENS,
                                step=16, label="Max new tokens")
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear")
        inputs = [msg, chatbot, temperature, max_new]
        outputs = [chatbot, msg]
        send.click(_gradio_respond, inputs=inputs, outputs=outputs,
                   api_name="chat")
        msg.submit(_gradio_respond, inputs=inputs, outputs=outputs)
        clear.click(lambda: ([], ""), outputs=outputs)
    return demo


def _attach_api_routes(gradio_app) -> None:
    """Attach the FastAPI API routes to Gradio's own server.

    Single-server design: Gradio's launch() is the only server/bind
    (0.0.0.0:7860). Mounting Gradio into a second FastAPI/uvicorn
    server made the Space double-bind and fall back to port 7861,
    which the HF proxy does not route to. The /health and /v1 routes
    are inserted at the front of Gradio's router so they keep
    priority over Gradio's own paths, on the same port.
    """
    if gradio_app is None:
        return
    existing = {getattr(route, "path", None)
                for route in gradio_app.router.routes}
    api_paths = {"/health", "/v1/models", "/v1/chat/completions"}
    api_routes = [
        route for route in app.routes
        if getattr(route, "path", None) in api_paths
        and getattr(route, "path", None) not in existing
    ]
    gradio_app.router.routes[0:0] = api_routes


if __name__ == "__main__":
    if gr is None:  # pragma: no cover - gradio is a Space requirement
        raise RuntimeError("gradio is required to run the WiseNtry-1B Space")
    demo = _build_demo()
    # The queue is required for ZeroGPU allocation (@spaces.GPU above).
    demo.queue(default_concurrency_limit=1)
    # One launch, one bind: no uvicorn/mount_gradio_app second server.
    gradio_app, _local_url, _share_url = demo.launch(
        server_name="0.0.0.0", server_port=7860,
        prevent_thread_lock=True,
    )
    _attach_api_routes(gradio_app)
    demo.block_thread()
