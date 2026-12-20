"""Hugging Face hosting package: syntax + honest-content markers."""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "training" / "huggingface"


class TestHuggingFacePackage(unittest.TestCase):
    def test_python_files_parse(self):
        for path in (HF / "space" / "app.py", HF / "upload_model.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_model_card_honest(self):
        card = (HF / "README.md").read_text(encoding="utf-8")
        for marker in ("Qwen/Qwen2.5-1.5B-Instruct", "Apache 2.0",
                       "28,150", "0.9998", "not trained from scratch",
                       "Limitations"):
            self.assertIn(marker, card)

    def test_space_openai_compatible(self):
        app = (HF / "space" / "app.py").read_text(encoding="utf-8")
        for marker in ("/v1/chat/completions", "/v1/models", "/health",
                       "MODEL_ID", "SPACE_API_KEY", "text/event-stream",
                       "import spaces", "@spaces.GPU",
                       "demo.queue",
                       'demo.launch(\n        server_name="0.0.0.0", '
                       "server_port=7860"):
            self.assertIn(marker, app)
        # Single launch/bind only: a second uvicorn/mounted server
        # double-binds and Gradio falls back to port 7861.
        self.assertEqual(app.count("demo.launch("), 1)
        self.assertNotIn("import uvicorn", app)
        self.assertNotIn("uvicorn.run", app)
        self.assertNotIn("gr.mount_gradio_app", app)
        self.assertIn('if __name__ == "__main__":', app)
        reqs = (HF / "space" / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("spaces", reqs)
        self.assertIn("gradio", reqs)
        readme = (HF / "space" / "README.md").read_text(encoding="utf-8")
        self.assertIn("sdk: gradio", readme)
        self.assertNotIn("hf_", app.replace("hf.space", ""))

    def test_upload_token_env_only(self):
        script = (HF / "upload_model.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("HF_TOKEN"', script)
        self.assertNotIn("hf_", script.replace("hf_...", ""))

    def test_space_files_present(self):
        for name in ("app.py", "requirements.txt", "Dockerfile", "README.md"):
            self.assertTrue((HF / "space" / name).exists(), name)
        dockerfile = (HF / "space" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("7860", dockerfile)


if __name__ == "__main__":
    unittest.main()
