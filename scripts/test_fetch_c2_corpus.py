"""Pruebas de scripts/fetch_c2_corpus.py con parquet sintéticos, sin red.

python3 -m unittest scripts/test_fetch_c2_corpus.py  (se omite sin pyarrow)
"""

import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fetch_c2", HERE / "fetch_c2_corpus.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None

PARA = ("La ciudad se despertaba despacio entre el humo de las chimeneas y el ruido "
        "de los carros que bajaban hacia el mercado con fruta y verdura fresca. ")


@unittest.skipIf(pa is None, "pyarrow no está instalado")
class FetchC2Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.saved = {k: getattr(fetch, k) for k in
                      ("DATA", "OUT", "SOURCES_TSV", "SHARDS_TSV", "MANIFEST", "CACHE",
                       "fetch_json", "list_files", "download", "SHARD_COUNT")}
        fetch.DATA = root / "data"
        fetch.DATA.mkdir()
        fetch.OUT = fetch.DATA / "c2"
        fetch.SOURCES_TSV = fetch.DATA / "c2-sources.tsv"
        fetch.SHARDS_TSV = fetch.DATA / "c2-shards.tsv"
        fetch.MANIFEST = fetch.DATA / "c2-es.dataset"
        fetch.CACHE = fetch.DATA / "c2-parquet"
        fetch.SHARD_COUNT = 4
        remote = root / "remote"
        remote.mkdir()
        wiki = [f"Artículo {i}\n{PARA * 4}\nReferencias\nLibro {i}, página 3." for i in range(30)]
        web = ([f"{PARA * 3} Número {i}." for i in range(40)]
               + [wiki[0].split("\nReferencias")[0]]          # duplicado de Wikipedia
               + ["menú\n" * 20 + PARA * 3]                   # líneas repetidas
               + ["corto"])
        files = {
            ("wikimedia/wikipedia", "20231101.es/train-00000-of-00001.parquet"):
                pa.table({"id": [str(i) for i in range(30)], "text": wiki}),
            ("HuggingFaceFW/fineweb-2", "data/spa_Latn/train/000_00000.parquet"):
                pa.table({"text": web[:22], "language_score": [0.95] * 21 + [0.5]}),
            ("HuggingFaceFW/fineweb-2", "data/spa_Latn/train/000_00001.parquet"):
                pa.table({"text": web[22:], "language_score": [0.95] * len(web[22:])}),
        }
        self.remote = {}
        for (repo, path), table in files.items():
            local = remote / hashlib.md5(path.encode()).hexdigest()
            pq.write_table(table, local)
            self.remote[(repo, path)] = local
        self.revision = {"wikimedia/wikipedia": "a" * 40, "HuggingFaceFW/fineweb-2": "b" * 40}

        def fetch_json(url):
            repo = "/".join(url.split("/datasets/")[1].split("/")[:2])
            return {"sha": self.revision[repo]}

        def list_files(repo, folder, revision):
            self.assertEqual(revision, self.revision[repo])
            out = []
            for (r, path), local in sorted(self.remote.items()):
                if r == repo and path.startswith(folder):
                    out.append((path, local.stat().st_size, fetch.sha256_file(local)))
            return out

        def download(repo, revision, path, size, sha):
            local = self.remote[(repo, path)]
            self.assertEqual(fetch.sha256_file(local), sha)
            copy = fetch.CACHE / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(local.read_bytes())
            return copy

        fetch.fetch_json, fetch.list_files, fetch.download = fetch_json, list_files, download

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(fetch, k, v)
        self.tmp.cleanup()

    def run_fetch(self, **kw):
        args = argparse.Namespace(chars_wiki=1e9, chars_web=1e9, files_wiki=13, files_web=4,
                                  bpe_merges=50, bin="",
                                  keep_parquet=False, refresh=False, manifest_only=False)
        for k, v in kw.items():
            setattr(args, k, v)
        return fetch.process(args)

    def shards(self):
        return "".join((fetch.OUT / f"{i:04d}.txt").read_text(encoding="utf-8")
                       for i in range(fetch.SHARD_COUNT))

    def test_filters_dedup_and_reproducible(self):
        stats = self.run_fetch()
        self.assertEqual(stats["wiki"][1], 30)
        # 40 válidos; fuera: score bajo (1), duplicado (1), menú (1), corto (1).
        self.assertEqual(stats["web"][1:], (39, 3, 1))
        text = self.shards()
        self.assertNotIn("Referencias", text)
        self.assertNotIn("menú", text)
        self.assertEqual(text.count("Artículo 0\n"), 1)
        self.assertTrue(all(doc and "\n\n" not in doc for doc in text.split("\n\n")[:-1]))
        first = fetch.SHARDS_TSV.read_text()
        pins = fetch.SOURCES_TSV.read_text()
        # Con la tabla fijada sale lo mismo; si un shard cambia, falla.
        self.run_fetch()
        self.assertEqual(fetch.SHARDS_TSV.read_text(), first)
        self.assertEqual(fetch.SOURCES_TSV.read_text(), pins)
        lines = first.splitlines()
        lines[1] = lines[1].rsplit("\t", 1)[0] + "\t" + "0" * 64
        fetch.SHARDS_TSV.write_text("\n".join(lines) + "\n")
        with self.assertRaises(SystemExit):
            self.run_fetch()

    def test_char_limit_is_pinned(self):
        stats = self.run_fetch(chars_wiki=2000, chars_web=1500, files_wiki=1, files_web=1)
        self.assertGreaterEqual(stats["wiki"][0], 2000)
        self.assertLess(stats["wiki"][1], 30)
        pins = fetch.SOURCES_TSV.read_text()
        self.assertEqual(sum(1 for l in pins.splitlines() if l.startswith("web")), 1)
        before = self.shards()
        # Con la misma configuración se repite; con otra hay que pedir --refresh.
        self.run_fetch(chars_wiki=2000, chars_web=1500, files_wiki=1, files_web=1)
        self.assertEqual(self.shards(), before)
        with self.assertRaises(SystemExit):
            self.run_fetch(chars_wiki=1e9, chars_web=1500, files_wiki=1, files_web=1)

    def test_target_is_spread_over_files(self):
        stats = self.run_fetch(chars_web=3000, files_web=2)
        rows = [l.split("\t") for l in fetch.SOURCES_TSV.read_text().splitlines() if l.startswith("web")]
        self.assertEqual(len(rows), 2)
        # Unos 1 500 caracteres de cada fichero, no todo del primero.
        self.assertTrue(all(0 < int(r[-1]) < 15 for r in rows), rows)
        self.assertGreaterEqual(stats["web"][0], 3000)

    def test_pins_from_another_configuration_are_refused(self):
        self.run_fetch(files_wiki=1, files_web=1)
        with self.assertRaises(SystemExit):
            self.run_fetch(files_wiki=1, files_web=2)
        self.run_fetch(files_wiki=1, files_web=2, refresh=True)
        self.assertEqual(sum(1 for l in fetch.SOURCES_TSV.read_text().splitlines() if l.startswith("web")), 2)

    def test_manifest_with_auralis(self):
        binary = os.environ.get("AURALIS_TEST_BIN")
        if not binary:
            self.skipTest("AURALIS_TEST_BIN no definido")
        stats = self.run_fetch()
        args = argparse.Namespace(bin=binary, bpe_merges=50, bpe_fit_chars=2000)
        fetch.build_manifest(args, stats)
        manifest = fetch.MANIFEST.read_text()
        self.assertIn("name=c2-es", manifest)
        self.assertIn("ODC-By", manifest)
        self.assertIn("fit_on=train_prefix:2000", manifest)
        subprocess.run([binary, "dataset", "verify", str(fetch.MANIFEST)], check=True,
                       stdout=subprocess.DEVNULL)
        # The same shards with the 32k BPE over bytes of C3: a second manifest,
        # c2-es untouched, the same content id.
        before = fetch.MANIFEST.read_text()
        args = argparse.Namespace(bin=binary, bpe_merges=60, bpe_fit_chars=2000, name="c2-es-32k", tokenizer="bytebpe")
        fetch.build_manifest(args, stats)
        other = (fetch.DATA / "c2-es-32k.dataset").read_text()
        self.assertIn("name=c2-es-32k", other)
        self.assertIn("preprocess=bytebpe merges=60", other)
        self.assertEqual(fetch.MANIFEST.read_text(), before)
        content = lambda text: next(l for l in text.splitlines() if l.startswith("content_fingerprint="))
        self.assertEqual(content(other), content(before))
        subprocess.run([binary, "dataset", "verify", str(fetch.DATA / "c2-es-32k.dataset")], check=True,
                       stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    unittest.main()
