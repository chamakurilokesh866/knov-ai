#!/usr/bin/env python3
"""Upload the merged WiseNtry-1B checkpoint + Space to Hugging Face.

Token comes ONLY from the HF_TOKEN environment variable (create a write
token at https://huggingface.co/settings/tokens). Never hardcode it and
never paste it into chat.

Usage:
  HF_TOKEN=hf_... python training/huggingface/upload_model.py \
      --username <hf-username> --model-dir /path/to/knov-1b

  # also create/update the serving Space:
  HF_TOKEN=hf_... python training/huggingface/upload_model.py \
      --username <hf-username> --model-dir /path/to/knov-1b --space

The model dir is the Kaggle output folder `knov-1b/` containing
model.safetensors, config.json, tokenizer files, etc. Checkpoints and
optimizer state are intentionally NOT uploaded.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_FILES = [
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True,
                        help="Hugging Face username")
    parser.add_argument("--model-dir", required=True,
                        help="Folder with the merged checkpoint")
    parser.add_argument("--model-repo", default="knov-1b")
    parser.add_argument("--space", action="store_true",
                        help="Also create/update the serving Space")
    parser.add_argument("--space-repo", default="knov-1b")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("ERROR: set HF_TOKEN in the environment (write token from "
              "https://huggingface.co/settings/tokens).", file=sys.stderr)
        return 2

    model_dir = Path(args.model_dir)
    if not (model_dir / "model.safetensors").exists():
        print(f"ERROR: {model_dir}/model.safetensors not found. Download "
              "the Kaggle output folder knov-1b/ first.",
              file=sys.stderr)
        return 2

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    model_id = f"{args.username}/{args.model_repo}"
    api.create_repo(model_id, repo_type="model",
                    private=args.private, exist_ok=True)
    for name in MODEL_FILES:
        path = model_dir / name
        if path.exists():
            print(f"uploading {name} ({path.stat().st_size / 1e6:.1f} MB)")
            api.upload_file(path_or_fileobj=str(path), path_in_repo=name,
                            repo_id=model_id, repo_type="model")
    # Model card from this package (overrides the training README).
    api.upload_file(path_or_fileobj=str(HERE / "README.md"),
                    path_in_repo="README.md",
                    repo_id=model_id, repo_type="model")
    print(f"model ready: https://huggingface.co/{model_id}")

    if args.space:
        space_id = f"{args.username}/{args.space_repo}"
        api.create_repo(space_id, repo_type="space", space_sdk="docker",
                        private=args.private, exist_ok=True)
        api.upload_folder(folder_path=str(HERE / "space"),
                          repo_id=space_id, repo_type="space")
        print(f"space ready: https://huggingface.co/spaces/{space_id}")
        print("Set Space variable MODEL_ID=" + model_id)
        print("Then in Render set:")
        host = f"{args.username}-{args.space_repo}".lower()
        print(f"  WISENTRY_BASE_URL=https://{host}.hf.space/v1")
        print("  WISENTRY_MODEL=knov-1b")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
