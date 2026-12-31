"""Pruebas de scripts/make_sft_from_corpus.py con un corpus pequeño, sin red.

python3 -m unittest scripts/test_make_sft_from_corpus.py
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("corpus", HERE / "make_sft_from_corpus.py")
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)

PARA = "La ciudad fue fundada en 1492 por un grupo de colonos que venían del norte y se instalaron junto al río."
DOC = "\n".join([
    "Villanueva es una ciudad de la provincia de Ejemplo, situada a orillas del río Claro y conocida por su puente.",
    "Historia",
    PARA,
    "En 1810 se construyó el puente de piedra, que sigue en pie y es hoy el símbolo de la ciudad y de toda su comarca.",
    "Geografía",
    "El término municipal ocupa una llanura fértil regada por el río, con huertas, olivares y algunos bosques de ribera.",
])


class CorpusTest(unittest.TestCase):
    def test_tasks_come_from_the_text(self):
        for k in range(8):
            c = corpus.task_for(DOC, k)
            if c is None:
                continue
            user, reply = c["messages"][0]["content"], c["messages"][1]["content"]
            self.assertIn("Texto:\n", user)
            if "apartados" in user:
                self.assertEqual(reply, "Historia\nGeografía")
            if "Enumera los años" in user:
                self.assertEqual(reply, "1492\n1810")
            if "menciona el año" in user:
                self.assertIn(reply, DOC)
            if "primera frase" in user:
                self.assertTrue(DOC.startswith(reply))
            if "Cuántos párrafos" in user:
                self.assertEqual(reply, "4")
        self.assertEqual(corpus.years_in("En 1990, 2001 y 1990; no 12345 ni 3,1415."), ["1990", "2001"])
        self.assertFalse(corpus.is_heading("Masterización: Gabriel Lucena"))
        self.assertTrue(corpus.is_heading("Historia"))

    def test_the_output_is_deterministic_and_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "c2").mkdir()
            docs = [DOC.replace("Villanueva", f"Villa{i}").replace("1492", str(1400 + i)) for i in range(400)]
            (root / "c2" / "0000.txt").write_text("\n\n".join(docs) + "\n\n", encoding="utf-8")
            (root / "c2" / "0063.txt").write_text("\n\n".join(d.replace("Villa", "Fuera") for d in docs), encoding="utf-8")
            run = lambda out: subprocess.run([sys.executable, str(HERE / "make_sft_from_corpus.py"), "--corpus", str(root / "c2"),
                                              "--out", str(out), "--every", "1"], check=True, capture_output=True, text=True)
            run(root / "a.jsonl")
            run(root / "b.jsonl")
            a = (root / "a.jsonl").read_bytes()
            self.assertEqual(a, (root / "b.jsonl").read_bytes())
            rows = [json.loads(l) for l in a.decode().splitlines()]
            self.assertGreater(len(rows), 50)
            # Shard 63 (validation and test of C2) is never read.
            self.assertFalse(any("Fuera" in json.dumps(r, ensure_ascii=False) for r in rows))


if __name__ == "__main__":
    unittest.main()
