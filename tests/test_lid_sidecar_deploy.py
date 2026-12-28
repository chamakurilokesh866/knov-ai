"""Indic LID sidecar deployment: Dockerfile, entrypoint, Render.

Static checks pin the verified artifacts; entrypoint behaviour is
tested for real with stub sidecar/app processes (no model needed).
"""
import os
import subprocess
import tempfile
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


class DockerfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docker = read("Dockerfile")
        cls.start = read("deploy", "start.sh")
        cls.render = read("render.yaml")

    def test_pinned_artifacts_with_checksums(self):
        self.assertIn("llama.cpp/releases/download/b13731/"
                      "llama-b13731-bin-ubuntu-x64.tar.gz", self.docker)
        self.assertIn(
            "c5bc6cea4854fb976cfe0c642f18802ed32f66dd6ba33f745b3f731beeb2d1db",
            self.docker)
        self.assertIn("altslate/indic-chat-lid-small-GGUF/resolve/main/"
                      "indic-chat-lid-small-Q8_0.gguf", self.docker)
        self.assertIn(
            "ebf37e6a7ec2a167520b1d5a1a210164967cd00ba55e12a299d00942de1cd88b",
            self.docker)
        self.assertEqual(self.docker.count("sha256sum -c -"), 2)

    def test_localhost_only_and_env(self):
        self.assertIn("KNOV_LID_URL=http://127.0.0.1:18080",  # legacy image env; WISENTRY_* also accepted
                      self.docker)
        self.assertIn("--host 127.0.0.1", self.start)
        self.assertNotIn("--host 0.0.0.0 --port \"$LID_PORT\"",
                         self.start)
        self.assertIn("--embedding --pooling mean", self.start)
        self.assertIn("CMD [\"sh\", \"deploy/start.sh\"]", self.docker)

    def test_render_docker_runtime(self):
        self.assertIn("runtime: docker", self.render)
        self.assertIn("dockerfilePath: ./Dockerfile", self.render)
        self.assertIn("value: http://127.0.0.1:18080", self.render)
        self.assertIn("key: KNOV_LID_ENABLED", self.render)  # live dashboard name kept

    def test_start_script_syntax(self):
        subprocess.run(["sh", "-n", os.path.join(ROOT, "deploy",
                                                 "start.sh")],
                       check=True)


class EntrypointBehaviourTests(unittest.TestCase):
    def run_entrypoint(self, env_extra, stub_lid=True):
        tmp = tempfile.mkdtemp()
        marker = os.path.join(tmp, "lid-args.txt")
        app_env = os.path.join(tmp, "app-env.txt")
        env = dict(os.environ)
        env.pop("WISENTRY_LID_URL", None); env.pop("KNOV_LID_URL", None)
        env.pop("WISENTRY_LID_ENABLED", None); env.pop("KNOV_LID_ENABLED", None)
        if stub_lid:
            lid = os.path.join(tmp, "llama-server")
            with open(lid, "w", encoding="utf-8") as fh:
                fh.write(textwrap.dedent(f"""\
                    #!/bin/sh
                    echo "$@" > {marker}
                    exec sleep 30
                    """))
            os.chmod(lid, 0o755)
            model = os.path.join(tmp, "model.gguf")
            open(model, "wb").write(b"GGUF")
            env.update(WISENTRY_LID_BIN=lid, WISENTRY_LID_MODEL=model)
        env["WISENTRY_APP_CMD"] = (
            f"sleep 1; echo \"url=$WISENTRY_LID_URL\" > {app_env}; exit 7")
        env.update(env_extra)
        proc = subprocess.run(
            ["sh", os.path.join(ROOT, "deploy", "start.sh")],
            env=env, capture_output=True, text=True, timeout=30)
        marker_text = (open(marker).read() if os.path.exists(marker)
                       else "")
        app_text = (open(app_env).read() if os.path.exists(app_env)
                    else "")
        return proc, marker_text, app_text

    def test_sidecar_started_and_app_exit_code_propagates(self):
        proc, marker, app = self.run_entrypoint({})
        self.assertEqual(proc.returncode, 7)
        self.assertIn("--embedding --pooling mean", marker)
        self.assertIn("--host 127.0.0.1 --port 18080", marker)
        self.assertIn("url=http://127.0.0.1:18080", app)

    def test_disabled_clears_url_and_skips_sidecar(self):
        proc, marker, app = self.run_entrypoint(
            {"WISENTRY_LID_ENABLED": "0",
             "WISENTRY_LID_URL": "http://127.0.0.1:18080"})
        self.assertEqual(proc.returncode, 7)
        self.assertEqual(marker, "")
        self.assertIn("url=\n", app)

    def test_legacy_knov_env_still_disables(self):
        proc, marker, app = self.run_entrypoint(
            {"KNOV_LID_ENABLED": "0",
             "KNOV_LID_URL": "http://127.0.0.1:18080"})
        self.assertEqual(proc.returncode, 7)
        self.assertEqual(marker, "")
        self.assertIn("url=\n", app)

    def test_missing_sidecar_still_runs_app(self):
        proc, marker, app = self.run_entrypoint(
            {"WISENTRY_LID_BIN": "/nonexistent/llama-server"},
            stub_lid=False)
        self.assertEqual(proc.returncode, 7)
        self.assertIn("url=\n", app)


if __name__ == "__main__":
    unittest.main()
