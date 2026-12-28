import json, pathlib, re, unittest
ROOT = pathlib.Path(__file__).resolve().parents[1] / "training" / "drafts"
EXPECTED = {"qwen35_2b_chat_sft","qwen_coder_codemind","bge_m3_embeddings","donut_ocr","trocr","indictrans2","whisper","smolvlm_qwenvl","sdxl_visionmind_lora","muse_glimmer_teacher","whisper_large_turbo","kokoro_voice","flux_schnell_lora","ocr_benchmark_models","sarvam_teacher"}
class DraftNotebooks(unittest.TestCase):
    def test_all_drafts_valid_and_safe(self):
        files = {p.stem for p in ROOT.glob("*.ipynb")}
        self.assertEqual(files, EXPECTED)
        self.assertTrue((ROOT/"README.md").exists())
        for p in ROOT.glob("*.ipynb"):
            nb = json.loads(p.read_text())
            self.assertEqual(nb["nbformat"], 4)
            src = "\n".join("".join(c.get("source",[])) for c in nb["cells"])
            self.assertIn("RUN = False", src, p.name)
            self.assertIn("Licence", src, p.name)
            self.assertIn("HF_TOKEN", src, p.name)
            self.assertIsNone(re.search(r"hf_[A-Za-z0-9]{20,}", src), p.name)
            for c in nb["cells"]:
                if c["cell_type"]=="code":
                    compile("".join(c["source"]), p.name, "exec")
if __name__ == "__main__":
    unittest.main()
