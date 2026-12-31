"""Pruebas del puente sin GPU, red externa, Rust ni pesos reales."""

import http.client
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest

import server
from server import Catalog, LocalServer, MAX_BODY, Model, chat_input, read_alphabet

# Python se ejecuta con el argumento "sample" como nombre del script.
# Los mensajes viajan por argv como en el binario nativo de Auralis.
STUB = r'''
from pathlib import Path
import json, sys, time
sys.stdout.reconfigure(encoding="utf-8", newline="\n")
args = sys.argv[2:]
assert len(args) == 8
Path("used.txt").write_text(sys.argv[1])
fields = dict(zip(args[::2], args[1::2]))
prompt = fields["--prompt"]
Path("args.json").write_text(json.dumps(fields))
if "ERROR" in prompt: sys.exit(1)
if "TIMEOUT" in prompt: time.sleep(2)
print("sample | ckpt=" + sys.argv[1] + " prompts=1")
print("-- prompt=" + repr(prompt) + " temperature=" + fields["--temperature"] + " --")
if "INVALID" in prompt: print("prefijo incorrecto")
else: print(prompt.replace("☀", "<|unk|>") + "una línea\ny otra.")
'''

ALPHABET = sorted(set("".join(chr(c) for c in range(32, 127)) + "\nÁéñ¿"))


def checkpoint(path, char_only=False):
    tokens = ALPHABET if char_only else ALPHABET + ["<|unk|>", "la"]
    with path.open("wb") as stream:
        stream.write(b"AURLIS03")
        stream.write(struct.pack("<7I", len(tokens), 16, 1, 1, 32, 64, int(not char_only)))
        if not char_only:
            stream.write(struct.pack("<I", len(tokens)))
        for text in (["".join(tokens)] if char_only else tokens):
            data = text.encode("utf-8")
            stream.write(struct.pack("<I", len(data)) + data)


def question(content="Hola", **kwargs):
    return {"messages": [{"role": "user", "content": content}], **kwargs}


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.addClassCleanup(os.chdir, Path.cwd())
        os.chdir(temp.name)
        server.SETTLE_SECONDS = 0
        Path("sample").write_text(STUB, encoding="utf-8")
        cls.path = Path("Mi modelo.bin")
        checkpoint(cls.path)
        cls.model = Model(sys.executable, cls.path)
        root = Path("dist")
        root.mkdir()
        (root / "index.html").write_text("<p>Auralis</p>")
        (root / "auralis-worker.js").write_text("postMessage(1)")
        (root / "secret.bin").write_bytes(b"privado")
        Path("private.html").write_text("privado")
        cls.server = LocalServer(0, cls.model, root)
        cls.addClassCleanup(cls.server.server_close)
        cls.address = cls.server.server_address
        cls.origin = "http://127.0.0.1:" + str(cls.address[1])
        thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.shutdown)

    def call(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.address, timeout=5)
        try:
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            raw = response.read()
            self.assertIsNone(response.getheader("Access-Control-Allow-Origin"))
            if response.getheader("Content-Type").startswith("application/json"):
                raw = json.loads(raw)
            return response.status, raw
        finally:
            connection.close()

    def post(self, payload):
        return self.call("POST", "/api/chat", json.dumps(payload),
                         {"Content-Type": "application/json", "Origin": self.origin})

    def test_static_and_status(self):
        self.assertEqual(self.address[0], "127.0.0.1")
        self.assertEqual(self.call("GET", "/"), (200, b"<p>Auralis</p>"))
        self.assertEqual(self.call("GET", "/auralis-worker.js?v=3")[0], 200)
        self.assertEqual(self.call("GET", "/api/status"),
                         (200, {"ready": True, "model": "Mi modelo"}))
        for path in ["/../private.html", "/%2E%2E/private.html", "/%5Cprivate.html",
                     "/secret.bin", "/sample", "/%00.js", "/dist/"]:
            with self.subTest(path=path):
                self.assertEqual(self.call("GET", path)[0], 404)

    def test_host_origin_and_size(self):
        self.assertEqual(self.call("GET", "/", headers={"Host": "otro.invalid"})[0], 403)
        for origin in [None, "null", "https://otro.invalid", self.origin + "0"]:
            headers = {} if origin is None else {"Origin": origin}
            self.assertEqual(self.call("POST", "/api/chat", b"{}", headers)[0], 403)
        headers = {"Origin": self.origin}
        self.assertEqual(self.call("POST", "/api/chat", b"{}", headers)[0], 415)
        headers["Content-Type"] = "application/json"
        self.assertEqual(self.call("POST", "/api/chat", b"{", headers)[0], 400)
        headers["Content-Length"] = str(MAX_BODY + 1)
        self.assertEqual(self.call("POST", "/api/chat", b"", headers)[0], 413)

    def test_invalid_requests(self):
        for invalid in [[], {}, {"messages": [1]}, question(""), question("\0"), question("\udfff"),
                        {"messages": [{"role": "assistant", "content": "Sí"}]},
                        {"messages": [{"role": "other", "content": "Sí"}]},
                        question(max_tokens=True), question(max_tokens=-1), question(max_tokens=513),
                        question(temperature=float("nan")), question(temperature=2.1),
                        question(temperature=False), question(temperature="1")]:
            with self.subTest(payload=repr(invalid)):
                self.assertEqual(self.post(invalid)[0], 400)
        self.assertEqual(self.post(question("a" * 16001))[0], 413)

    def test_multiline_and_unknown_char(self):
        payload = question('Hola ☀\n¿qué? --seed "9" ; echo TEST', max_tokens=22, temperature=0)
        payload["messages"].insert(0, {"role": "assistant", "content": "Antes"})
        status, body = self.post(payload)
        self.assertEqual((status, body["text"], body["model"]), (200, "una línea\ny otra.", "Mi modelo"))
        sent = json.loads(Path("args.json").read_text())
        self.assertEqual(sent["--tokens"], "22")
        self.assertEqual(float(sent["--temperature"]), 1e-6)
        self.assertEqual(sent["--prompt"],
                         'Auralis: Antes<|fin|>\nUsuario: Hola ☀\n¿qué? --seed "9" ; echo TEST\nAuralis: ')

    def test_errors_do_not_echo_the_prompt(self):
        for text in ["ERROR", "INVALID"]:
            status, body = self.post(question(text))
            self.assertEqual(status, 502)
            self.assertNotIn(text, body["error"])
        with self.model.busy:
            self.assertEqual(self.post(question())[0], 429)
        timeout = self.model.timeout
        try:
            self.model.timeout = 0.1
            self.assertEqual(self.post(question("TIMEOUT"))[0], 504)
        finally:
            self.model.timeout = timeout
        self.assertEqual(self.post(question())[0], 200)

    def test_reload_after_training_saves(self):
        sidecar = Path(str(self.path) + ".architecture")
        sidecar.write_text("block=32")
        try:
            server.SETTLE_SECONDS = 60
            # Recién escrito: puede estar a medio guardar.
            self.assertFalse(self.call("GET", "/api/status")[1]["ready"])
            self.assertEqual(self.post(question())[0], 503)
            server.SETTLE_SECONDS = 0
            self.assertTrue(self.call("GET", "/api/status")[1]["ready"])
            self.assertEqual(self.post(question())[0], 200)
        finally:
            server.SETTLE_SECONDS = 0
            sidecar.unlink()

    def test_completion_mode(self):
        status, body = self.post({"mode": "complete", "prompt": "Erase una vez\r\n",
                                  "max_tokens": 3, "temperature": 0.5})
        self.assertEqual(status, 200)
        self.assertEqual(body["text"], "una línea\ny otra.")
        self.assertEqual(json.loads(Path("args.json").read_text())["--prompt"], "Erase una vez\n")
        for invalid in [{"mode": "complete"}, {"mode": "complete", "prompt": " "},
                        {"mode": "otro", "prompt": "x"}]:
            self.assertEqual(self.post(invalid)[0], 400)

    def test_catalog_scans_training_folders(self):
        runs = Path("runs")
        for rel in ["ab/m4000/seed-1/model.bin", "ab/m4000/seed-1/dry/dry.bin",
                    "c1/c1.bin", "sin-arquitectura/x.bin"]:
            path = runs / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint(path)
            if "sin-arquitectura" not in rel:
                Path(str(path) + ".architecture").write_text(
                    "n_embd=16\nembeddings=tied\noutput_scale=inv_sqrt_d\n")
        folder = runs / "ab/m4000/seed-1"
        (folder / "curve.tsv").write_text(
            "steps\tvalidation_loss\tvalidation_bits_per_char\n10\t4\t2.5\n20\t3.9\t2.25\n")
        (folder / "total_steps").write_text("40\n")
        Path(str(folder / "model.bin") + ".manifest").write_text("global_step=20\nseed=1\n")
        catalog = Catalog(sys.executable, [], [runs])
        listing = catalog.listing()
        names = sorted(m["id"] for m in listing["models"])
        self.assertEqual(names, ["ab/m4000/seed-1", "c1/c1"])
        info = next(m for m in listing["models"] if m["id"] == "ab/m4000/seed-1")
        self.assertEqual((info["validation_bits_per_char"], info["validation_step"],
                          info["global_step"], info["total_steps"], info["finished"],
                          info["embeddings"], info["output_scale"], info["block"]),
                         (2.25, 20, 20, 40, False, "tied", "inv_sqrt_d", 32))
        # Un modelo nuevo aparece sin reiniciar y se puede elegir por nombre.
        late = runs / "c2/model.bin"
        late.parent.mkdir()
        checkpoint(late)
        Path(str(late) + ".architecture").write_text("n_embd=16\n")
        with LocalServer(0, catalog, Path("dist")) as app:
            thread = threading.Thread(target=app.serve_forever, daemon=True)
            thread.start()
            try:
                origin = f"http://127.0.0.1:{app.server_port}"
                client = http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=5)
                client.request("GET", "/api/models")
                self.assertIn("c2", [m["id"] for m in json.load(client.getresponse())["models"]])
                headers = {"Content-Type": "application/json", "Origin": origin}
                client.request("POST", "/api/chat", json.dumps({**question(), "model": "c2"}), headers)
                reply = client.getresponse()
                self.assertEqual((reply.status, json.load(reply)["model"]), (200, "c2"))
                self.assertEqual(Path("used.txt").read_text(), str(late.resolve()))
                client.request("POST", "/api/chat", json.dumps({**question(), "model": "../x"}), headers)
                reply = client.getresponse()
                reply.read()
                self.assertEqual(reply.status, 404)
                client.close()
            finally:
                app.shutdown()
                thread.join(timeout=5)

    def test_alphabet_and_memory(self):
        file = Path("char.bin")
        checkpoint(file, char_only=True)
        self.assertEqual(read_alphabet(file), (set(ALPHABET), ""))
        file.write_bytes(b"AURLIS03")
        with self.assertRaises(ValueError):
            read_alphabet(file)
        prompt, tokens, temperature = chat_input(question("a" * 405))
        self.assertEqual((prompt, tokens, temperature), ("a" * 399 + "\nAuralis: ", 96, 0.7))


if __name__ == "__main__":
    unittest.main()
