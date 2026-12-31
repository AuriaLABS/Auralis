"""End-to-end check for cargo test --test web_chat, entirely on loopback."""

import json
import os
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from server import LocalServer, Model, chat_input, cut_reply, read_alphabet


@unittest.skipUnless(os.environ.get("AURALIS_TEST_BIN"), "run cargo test --test web_chat")
class NativeInference(unittest.TestCase):
    def test_chat_matches_native_sample(self):
        binary = os.environ["AURALIS_TEST_BIN"]
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "mini.bin"
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text("".join(
                f"Usuario: Hola\nAuralis: Bien\nUsuario: ¿Qué tal? {i} {i*i}\n"
                for i in range(500)
            ), encoding="utf-8")
            subprocess.run([
                binary, "train-fresh", "1", str(checkpoint), "7", "1", "1",
                "--corpus", str(corpus), "--eval-windows", "2", "--skip-test",
            ], cwd=tmp, stdout=subprocess.DEVNULL, check=True, timeout=60)

            # The emoji (and the end marker's characters) are absent from the
            # corpus: the BPE decoder echoes an unknown token instead. Only
            # the continuation belongs in the reply, cut where the reply ends.
            data = {"messages": [
                {"role": "user", "content": "Hola"},
                {"role": "assistant", "content": "Bien"},
                {"role": "user", "content": "¿Qué tal? 🌌"},
            ], "max_tokens": 12, "temperature": 0.7}
            prompt = chat_input(data, 400)[0]
            self.assertEqual(prompt, "Usuario: Hola\nAuralis: Bien<|fin|>\nUsuario: ¿Qué tal? 🌌\nAuralis: ")
            alphabet, unknown = read_alphabet(checkpoint)
            prefix = "".join(c if c in alphabet else unknown for c in prompt)
            # The first seed whose reply is not cut to nothing (a tiny model
            # often starts a new turn at once).
            for seed in range(31, 131):
                sample = subprocess.check_output([
                    binary, "sample", str(checkpoint), "--seed", str(seed), "--tokens", "12",
                    "--temperature", "0.7", "--prompt", prompt,
                ], cwd=tmp, encoding="utf-8", timeout=30).split("\n", 2)[2]
                self.assertTrue(sample.startswith(prefix))
                expected = cut_reply(sample[len(prefix):])
                if expected:
                    break
            self.assertTrue(expected)

            with LocalServer(0, Model(binary, checkpoint, timeout=30)) as app:
                thread = threading.Thread(target=app.serve_forever, daemon=True)
                thread.start()
                try:
                    client = HTTPConnection("127.0.0.1", app.server_port, timeout=35)
                    client.request("GET", "/")
                    page = client.getresponse()
                    self.assertEqual(page.status, 200)
                    self.assertIn(b"auralis", page.read().lower())
                    client.request("GET", "/api/status")
                    self.assertTrue(json.load(client.getresponse())["ready"])
                    headers = {"Content-Type": "application/json",
                               "Origin": f"http://127.0.0.1:{app.server_port}"}
                    # Fix only the sampling seed. Both requests use the real binary.
                    with patch("server.secrets.randbits", return_value=seed):
                        client.request("POST", "/api/chat", json.dumps(data), headers)
                        reply = client.getresponse()
                        self.assertEqual(reply.status, 200)
                        self.assertEqual(json.load(reply)["text"], expected)
                finally:
                    client.close()
                    app.shutdown()
                    thread.join(timeout=5)

    def test_browser_and_native_greedy_c1_fixture(self):
        # The JS test checks a fixed continuation, the BPE IDs and six logits
        # against a separate NumPy calculation. Replay that input in Rust.
        import shutil
        node = shutil.which("node")
        if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 20:
            self.skipTest("Node 20+ required for the browser fixture")
        subprocess.run([node, "checks/test-worker.cjs"], timeout=90, check=True)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "fixture.bin"
            with checkpoint.open("wb") as stream:
                subprocess.run([node, "checks/fixture.cjs"], stdout=stream, timeout=30, check=True)
            result = subprocess.check_output([
                os.environ["AURALIS_TEST_BIN"], "sample", str(checkpoint),
                "--seed", "31", "--tokens", "5", "--temperature", "0.000001",
                "--prompt", "abab cdé😀",
            ], cwd=tmp, encoding="utf-8", timeout=90)
            self.assertEqual(result.split("\n", 2)[2].rstrip("\n"), "abab cdé<|unk|>nvnvnvQQ")

    def test_browser_matches_native_tied_rmsnorm(self):
        # A trained model with the options of the C2 experiments: tied and
        # scaled output, plus RMSNorm. Greedy continuations must agree.
        import shutil
        node = shutil.which("node")
        if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 20:
            self.skipTest("Node 20+ required for the browser worker")
        binary = os.environ["AURALIS_TEST_BIN"]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text("".join(
                f"En un lugar de la Mancha vivía un hidalgo {i}. ¿Qué tal? Bien, gracias.\n"
                for i in range(400)), encoding="utf-8")
            arch = Path(tmp) / "arch.cfg"
            arch.write_text("auralis_architecture=6\nn_embd=32\nn_head=4\nn_kv_head=4\n"
                            "attention_window=0\nn_layer=2\nblock=32\nn_ff=64\n"
                            "normalization=rmsnorm\nposition=learned_absolute\n"
                            "embeddings=tied\noutput_scale=inv_sqrt_d\n", encoding="utf-8")
            checkpoint = Path(tmp) / "tied.bin"
            subprocess.run([
                binary, "train-fresh", "30", str(checkpoint), "7", "4", "1",
                "--corpus", str(corpus), "--model-config", str(arch),
                "--eval-windows", "2", "--skip-test",
            ], cwd=tmp, stdout=subprocess.DEVNULL, check=True, timeout=120)
            sidecar = Path(str(checkpoint) + ".architecture")
            self.assertIn("embeddings=tied", sidecar.read_text())
            prompt = "En un lugar de la"
            native = subprocess.check_output([
                binary, "sample", str(checkpoint), "--seed", "1", "--tokens", "20",
                "--temperature", "0.000001", "--prompt", prompt,
            ], cwd=tmp, encoding="utf-8", timeout=60).split("\n", 2)[2].rstrip("\n")
            browser = json.loads(subprocess.check_output([
                node, "checks/run-worker.cjs", str(checkpoint), str(sidecar), prompt, "20",
            ], encoding="utf-8", timeout=60))
            self.assertEqual(prompt + browser, native)
            # Without the sidecar the output scale is unknown: refuse.
            refused = subprocess.run([node, "checks/run-worker.cjs", str(checkpoint), "-", prompt],
                                     capture_output=True, encoding="utf-8", timeout=60)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn(".architecture", refused.stderr)

    def test_browser_matches_native_byte_bpe(self):
        # A model with the BPE over bytes of C3 (src/byte_bpe.rs): the
        # browser must split and merge exactly like Rust, in any script, and
        # decode byte tokens that end inside a character.
        import shutil
        node = shutil.which("node")
        if not node or int(subprocess.check_output([node, "-p", "process.versions.node.split('.')[0]"])) < 20:
            self.skipTest("Node 20+ required for the browser worker")
        binary = os.environ["AURALIS_TEST_BIN"]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text("".join(
                f"En un lugar de la Mancha vivía un hidalgo {i}. A casa é bonita.\n"
                f"La ciutat és gran; o rio corre.  ¿Qué tal? 日本語のテキスト 🙂 x{i % 7}\n\n"
                for i in range(300)), encoding="utf-8")
            arch = Path(tmp) / "arch.cfg"
            arch.write_text("auralis_architecture=5\nn_embd=32\nn_head=4\nn_kv_head=4\n"
                            "attention_window=0\nn_layer=2\nblock=32\nn_ff=64\n"
                            "normalization=layernorm\nposition=learned_absolute\n", encoding="utf-8")
            manifest = Path(tmp) / "mini.dataset"
            subprocess.run([binary, "dataset", "build", "mini", "mini.dataset", "--source", "prueba",
                            "--license", "prueba", "--tokenizer", "bytebpe", "--bpe-merges", "300", "corpus.txt"],
                           cwd=tmp, stdout=subprocess.DEVNULL, check=True, timeout=60)
            checkpoint = Path(tmp) / "bytes.bin"
            subprocess.run([
                binary, "train-fresh", "30", str(checkpoint), "3", "4", "1",
                "--dataset", str(manifest), "--model-config", str(arch),
                "--eval-windows", "2", "--skip-test",
            ], cwd=tmp, stdout=subprocess.DEVNULL, check=True, timeout=120)
            sidecar = Path(str(checkpoint) + ".architecture")
            for text in ["En un lugar  de la Mancha, 2024.\n\nLa ciutat és gran",
                         "  ¿Qué?\r\n日本語🙂 o rio\tcorre x7", "ñ"]:
                native = subprocess.check_output([binary, "bytebpe", "encode", str(checkpoint), text],
                                                 encoding="utf-8", timeout=60).split()
                browser = json.loads(subprocess.check_output(
                    [node, "checks/encode-worker.cjs", str(checkpoint), text], encoding="utf-8", timeout=60))
                self.assertEqual([int(x) for x in native], browser, text)
            prompt = "En un lugar de la"
            native = subprocess.check_output([
                binary, "sample", str(checkpoint), "--seed", "1", "--tokens", "20",
                "--temperature", "0.000001", "--prompt", prompt,
            ], cwd=tmp, encoding="utf-8", timeout=60).split("\n", 2)[2].rstrip("\n")
            browser = json.loads(subprocess.check_output([
                node, "checks/run-worker.cjs", str(checkpoint), str(sidecar), prompt, "20",
            ], encoding="utf-8", timeout=60))
            self.assertEqual(prompt + browser, native)
