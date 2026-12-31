"""Pruebas de scripts/fetch_sft_es.py con ficheros sintéticos, sin red.

python3 -m unittest scripts/test_fetch_sft_es.py  (se omite sin pyarrow)

Si existe target/release/auralis, comprueba además que `auralis sft` acepta
todas las conversaciones que escribe el script.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fetch_sft", HERE / "fetch_sft_es.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None


def m(role, content):
    return {"role": role, "content": content}


@unittest.skipIf(pa is None, "pyarrow no está instalado")
class FetchSftTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        names = ("DATA", "OUT_DIR", "OUT", "OUT_MULTI", "SOURCES_TSV", "REPORT", "CACHE", "EVAL_ES", "EVAL_C3A", "resolve", "download")
        self.saved = {k: getattr(fetch, k) for k in names}
        fetch.DATA = root / "data"
        fetch.OUT_DIR = fetch.DATA / "sft"
        fetch.OUT = fetch.OUT_DIR / "c3a-es.jsonl"
        fetch.OUT_MULTI = fetch.OUT_DIR / "c3a-multi.jsonl"
        fetch.SOURCES_TSV = fetch.OUT_DIR / "c3a-es-sources.tsv"
        fetch.REPORT = fetch.OUT_DIR / "c3a-es.txt"
        fetch.CACHE = root / "cache"
        fetch.EVAL_ES = root / "eval.tsv"
        fetch.EVAL_C3A = root / "c3a.jsonl"
        fetch.EVAL_C3A.write_text(json.dumps({"id": "x", "prompt": "¿Qué es un volcán? Explícalo bien."}, ensure_ascii=False) + "\n", encoding="utf-8")
        fetch.EVAL_ES.write_text(
            "# eval\nconcordancia-000\tconcordancia\tLa mesa de mi barrio es muy antigua y\t a ||| b\t1\n", encoding="utf-8")
        oasst = [
            [m("user", "Hola, ¿qué tal?"), m("assistant", "Muy bien, ¿y tú?")],
            [m("user", "hola,   ¿qué tal?"), m("assistant", "muy bien, ¿y tú?")],  # repetida
            [m("system", "Sé breve."), m("user", "Capital de Italia"), m("assistant", "Roma."),
             m("user", "¿Y de Francia?"), m("assistant", "París.\r\nEs grande.")],
            [m("user", "¿Quién eres?"), m("assistant", "Soy Open Assistant, un asistente.")],  # otro nombre
            [m("user", "Solo pregunto")],  # sin respuesta
            [m("user", "Completa: La mesa de mi barrio es muy antigua y"), m("assistant", "vieja.")],  # eval-es
            [m("user", "x" * 50), m("assistant", "y" * 60)],  # larga con --max-chars 100
        ]
        self.parquet = root / "oasst.parquet"
        pq.write_table(pa.table({"instruction": oasst, "lang": ["es"] * len(oasst)}), self.parquet)
        self.mentor = root / "mentor.jsonl"
        self.mentor.write_text(
            json.dumps({"category": "open_qa", "instruction": "¿Qué es un volcán?", "context": "", "response": "Una abertura de la corteza por la que sale magma."}, ensure_ascii=False) + "\n"
            + json.dumps({"category": "summarization", "instruction": "Resume el texto.", "context": "El gato duerme.\nLuego come.", "response": "El gato duerme y come."}, ensure_ascii=False) + "\n"
            + json.dumps({"category": "open_qa", "instruction": "", "context": "", "response": "Nada"}) + "\n",
            encoding="utf-8")
        import gzip
        tree = [
            {"message_id": "r1", "parent_id": None, "role": "prompter", "lang": "gl", "text": "Ola, que tal?"},
            {"message_id": "a1", "parent_id": "r1", "role": "assistant", "lang": "gl", "text": "Ben, grazas.", "rank": 1},
            {"message_id": "a2", "parent_id": "r1", "role": "assistant", "lang": "gl", "text": "Moi ben, e ti?", "rank": 0},
            {"message_id": "p2", "parent_id": "a2", "role": "prompter", "lang": "gl", "text": "Tamén ben."},
            {"message_id": "r2", "parent_id": None, "role": "prompter", "lang": "ru", "text": "Привет"},
            {"message_id": "a3", "parent_id": "r2", "role": "assistant", "lang": "ru", "text": "Привет!", "rank": 0},
            {"message_id": "r3", "parent_id": None, "role": "prompter", "lang": "pt-BR", "text": "Bom dia"},
            {"message_id": "a4", "parent_id": "r3", "role": "assistant", "lang": "pt-BR", "text": "Bom dia!", "rank": 0, "deleted": True},
        ]
        self.gz = root / "oasst2.jsonl.gz"
        with gzip.open(self.gz, "wt", encoding="utf-8") as f:
            for row in tree:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.aya = root / "aya.parquet"
        pq.write_table(pa.table({"inputs": ["¿Qué es la lluvia?", "O que é a chuva?", "What is rain?", "Что такое дождь?"],
                                 "targets": ["Agua que cae de las nubes.", "Água que cai das nuvens.", "Water falling from clouds.", "Вода."],
                                 "language_code": ["spa", "por", "eng", "rus"]}), self.aya)
        self.dolly = root / "dolly.parquet"
        pq.write_table(pa.table({"instruction": ["Resume el texto.", ""], "context": ["El sol calienta.", ""], "response": ["Calor del sol.", "x"]}), self.dolly)
        files = {"aya": [("CohereForAI/aya_dataset", "r4", "data/train-00000-of-00001.parquet#aya", 1, "")],
                 "aya-multi": [("CohereForAI/aya_dataset", "r4", "data/train-00000-of-00001.parquet#aya", 1, "")],
                 "dolly-es": [("argilla/dolly", "r5", "dolly-es", 1, "")],
                 "dolly-fr": [("argilla/dolly", "r5", "dolly-fr", 1, "")],
                 "oasst2-multi": [("OpenAssistant/oasst2", "r3", "2023-11-05_oasst2_ready.messages.jsonl.gz", 1, "")],
                 "oasst2": [("bertin-project/oasst2_es_instruct_hf", "r1", "data/train-00000-of-00001.parquet", 1, "")],
                 "mentor": [("projecte-aina/MentorES", "r2", "train.jsonl", 1, ""), ("projecte-aina/MentorES", "r2", "validation.jsonl", 1, "")]}
        local = {"data/train-00000-of-00001.parquet#aya": self.aya, "dolly-es": self.dolly, "dolly-fr": self.dolly,
                 "2023-11-05_oasst2_ready.messages.jsonl.gz": self.gz, "data/train-00000-of-00001.parquet": self.parquet, "train.jsonl": self.mentor, "validation.jsonl": root / "empty.jsonl"}
        (root / "empty.jsonl").write_text("", encoding="utf-8")
        fetch.resolve = lambda source, pins, refresh: files[source]
        fetch.download = lambda repo, revision, path, size, sha: local[path]

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(fetch, k, v)
        self.tmp.cleanup()

    def run_build(self):
        return fetch.build(argparse.Namespace(refresh=False, max_chars=100))

    def test_filters_and_writes_the_sft_format(self):
        rows, stats = self.run_build()
        self.assertEqual(stats["oasst2"], {"read": 7, "kept": 2, "invalid": 1, "long": 1, "dup": 1, "eval": 1, "identity": 1})
        self.assertEqual(stats["mentor"]["kept"], 2)
        convs = [json.loads(r)["messages"] for r in rows]
        self.assertEqual(convs[1][-1]["content"], "París.\nEs grande.")
        self.assertEqual(convs[3][0]["content"], "Resume el texto.\n\nContexto: El gato duerme.\nLuego come.")
        self.assertEqual(stats["aya"]["kept"], 1)
        self.assertEqual(stats["aya-multi"]["kept"], 2)
        self.assertEqual(stats["dolly-es"]["kept"], 1)
        self.assertIn("c3a-es.jsonl\tconversations=6", fetch.REPORT.read_text(encoding="utf-8"))
        self.assertEqual(len(fetch.SOURCES_TSV.read_text(encoding="utf-8").splitlines()), 9)
        # oasst2 trees: Galician, best ranked reply, ends on the assistant;
        # Russian is not a language of C3 and the Portuguese reply was deleted.
        multi = [json.loads(l)["messages"] for l in fetch.OUT_MULTI.read_text(encoding="utf-8").splitlines()]
        self.assertIn([m("user", "Ola, que tal?"), m("assistant", "Moi ben, e ti?")], multi)
        self.assertIn([m("user", "O que é a chuva?"), m("assistant", "Água que cai das nuvens.")], multi)
        self.assertEqual(len(multi), 4)  # aya pt + en, dolly fr, oasst gl
        self.assertEqual(stats["oasst2-multi"]["kept"], 1)

    def test_is_deterministic(self):
        self.run_build()
        first = fetch.OUT.read_bytes()
        self.run_build()
        self.assertEqual(first, fetch.OUT.read_bytes())

    @unittest.skipUnless((HERE.parent / "target/release/auralis").exists(), "sin target/release/auralis")
    def test_auralis_sft_accepts_every_conversation(self):
        self.run_build()
        bin_path = HERE.parent / "target/release/auralis"
        work = Path(self.tmp.name)
        env = dict(os.environ, AURALIS_TOKEN_CACHE="0")
        subprocess.run([str(bin_path), "train-fresh", "5", "base.bin"], cwd=work, env=env, check=True, capture_output=True)
        out = subprocess.run([str(bin_path), "sft", "base.bin", str(fetch.OUT), "--out", "a.bin", "--steps", "2", "--eval-fraction", "0"],
                             cwd=work, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("conversations=6", out.stdout)


if __name__ == "__main__":
    unittest.main()
