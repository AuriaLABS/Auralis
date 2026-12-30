"""Pruebas de scripts/fetch_c2m_corpus.py con parquet sintéticos, sin red.

python3 -m unittest scripts/test_fetch_c2m_corpus.py  (se omite sin pyarrow)
"""

import argparse
import hashlib
import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fetch_c2m", HERE / "fetch_c2m_corpus.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)
base = fetch.base

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None

TEXT = {
    "es": "La ciudad se despertaba despacio entre el humo de las chimeneas y el ruido de los carros. ",
    "en": "The town woke up slowly among the smoke of the chimneys and the noise of the carts. ",
    "gl": "A cidade espertaba amodo entre o fume das chemineas e o ruído dos carros que baixaban. ",
}
TAIL = {"es": "Referencias", "en": "References", "gl": "Véxase tamén"}


@unittest.skipIf(pa is None, "pyarrow no está instalado")
class FetchC2mTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.saved = {k: getattr(fetch, k) for k in
                      ("DATA", "OUT", "SOURCES_TSV", "SHARDS_TSV", "MANIFEST", "CACHE",
                       "SHARD_COUNT", "PLAN")}
        self.saved_base = {k: getattr(base, k) for k in ("fetch_json", "list_files", "download", "CACHE")}
        fetch.DATA = root / "data"
        fetch.DATA.mkdir()
        fetch.OUT = fetch.DATA / "c2m"
        fetch.SOURCES_TSV = fetch.DATA / "c2m-sources.tsv"
        fetch.SHARDS_TSV = fetch.DATA / "c2m-shards.tsv"
        fetch.MANIFEST = fetch.DATA / "c2-multi.dataset"
        fetch.CACHE = fetch.DATA / "c2-parquet"
        fetch.SHARD_COUNT = 4
        lic = fetch.WIKI_LICENSE
        fetch.PLAN = [
            (lang, "wiki", "wikimedia/wikipedia", f"20231101.{lang}", lic, 1e9, 1, 500, None)
            for lang in ("es", "en", "gl")
        ] + [
            ("es", "web", "HuggingFaceFW/fineweb-2", "data/spa_Latn/train", lic, 1e9, 1, 300, 0.9),
            ("en", "web", "HuggingFaceFW/fineweb", "sample/10BT", lic, 1e9, 1, 300, 0.9),
            ("gl", "web", "HuggingFaceFW/fineweb-2", "data/glg_Latn/train", lic, 1e9, 1, 300, 0.9),
        ]
        remote = root / "remote"
        remote.mkdir()
        files = {}
        self.wiki = {}
        for lang, para in TEXT.items():
            n = 20 if lang == "es" else 6
            wiki = [f"Art {lang} {i}\n{para * 7}\n{TAIL[lang]}\nLibro {i}." for i in range(n)]
            self.wiki[lang] = wiki
            files[("wikimedia/wikipedia", f"20231101.{lang}/train-00000-of-00001.parquet")] = \
                pa.table({"id": [str(i) for i in range(n)], "text": wiki})
            web = [f"{para * 5} Web {lang} {i}." for i in range(n)]
            web.append(wiki[0].split(f"\n{TAIL[lang]}")[0])  # duplicado de Wikipedia
            folder = {"es": "data/spa_Latn/train", "en": "sample/10BT", "gl": "data/glg_Latn/train"}[lang]
            repo = "HuggingFaceFW/fineweb" if lang == "en" else "HuggingFaceFW/fineweb-2"
            files[(repo, f"{folder}/000_00000.parquet")] = \
                pa.table({"text": web, "language_score": [0.95] * len(web)})
        self.remote = {}
        for (repo, path), table in files.items():
            local = remote / hashlib.md5((repo + path).encode()).hexdigest()
            pq.write_table(table, local)
            self.remote[(repo, path)] = local
        self.revision = {"wikimedia/wikipedia": "a" * 40, "HuggingFaceFW/fineweb-2": "b" * 40,
                         "HuggingFaceFW/fineweb": "c" * 40}
        self.revision_calls = 0

        def fetch_json(url):
            self.revision_calls += 1
            repo = "/".join(url.split("/datasets/")[1].split("/")[:2])
            return {"sha": self.revision[repo]}

        def list_files(repo, folder, revision):
            self.assertEqual(revision, self.revision[repo])
            return [(p, l.stat().st_size, base.sha256_file(l))
                    for (r, p), l in sorted(self.remote.items()) if r == repo and p.startswith(folder)]

        def download(repo, revision, path, size, sha):
            local = self.remote[(repo, path)]
            self.assertEqual(base.sha256_file(local), sha)
            copy = base.CACHE / repo.replace("/", "__") / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(local.read_bytes())
            return copy

        base.fetch_json, base.list_files, base.download = fetch_json, list_files, download

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(fetch, k, v)
        for k, v in self.saved_base.items():
            setattr(base, k, v)
        self.tmp.cleanup()

    def run_fetch(self, **kw):
        args = argparse.Namespace(scale=1.0, only="", keep_parquet=False, refresh=False)
        for k, v in kw.items():
            setattr(args, k, v)
        return fetch.process(args)

    def shards(self):
        return "".join((fetch.OUT / f"{i:04d}.txt").read_text(encoding="utf-8")
                       for i in range(fetch.SHARD_COUNT))

    def test_languages_tails_dedup_and_reproducible(self):
        stats = self.run_fetch()
        self.assertEqual({k: v[1] for k, v in stats.items()},
                         {"wiki-es": 20, "wiki-en": 6, "wiki-gl": 6,
                          "web-es": 20, "web-en": 6, "web-gl": 6})
        self.assertEqual({k: v[3] for k, v in stats.items() if k.startswith("web")},
                         {"web-es": 1, "web-en": 1, "web-gl": 1})
        text = self.shards()
        for tail in TAIL.values():
            self.assertNotIn(tail, text)
        self.assertIn("Web gl 3.", text)
        # Una revisión por repositorio, aunque lo usen varias lenguas.
        self.assertEqual(self.revision_calls, 3)
        by_lang = fetch.summary(stats)
        self.assertGreater(by_lang["es"], 0.5 * sum(by_lang.values()))
        first, pins = fetch.SHARDS_TSV.read_text(), fetch.SOURCES_TSV.read_text()
        self.assertTrue(first.splitlines()[1].startswith("c2m/0000.txt\t"))
        self.run_fetch()
        self.assertEqual(fetch.SHARDS_TSV.read_text(), first)
        self.assertEqual(fetch.SOURCES_TSV.read_text(), pins)

    def test_scale_changes_config_and_needs_refresh(self):
        self.run_fetch(scale=1e-6)
        with self.assertRaises(SystemExit):
            self.run_fetch()
        self.run_fetch(refresh=True)

    def test_only_some_languages(self):
        stats = self.run_fetch(only="gl")
        self.assertEqual(sorted(stats), ["web-gl", "wiki-gl"])

    def test_does_not_touch_c2_es_paths(self):
        self.run_fetch()
        names = sorted(p.name for p in fetch.DATA.iterdir())
        self.assertEqual(names, ["c2-parquet", "c2m", "c2m-shards.tsv", "c2m-sources.tsv"])

    def test_manifest_with_auralis(self):
        binary = os.environ.get("AURALIS_TEST_BIN")
        if not binary:
            self.skipTest("AURALIS_TEST_BIN no definido")
        by_lang = fetch.summary(self.run_fetch())
        args = argparse.Namespace(bin=binary, bpe_merges=50, bpe_fit_chars=2000)
        fetch.build_manifest(args, by_lang)
        manifest = fetch.MANIFEST.read_text()
        self.assertIn("name=c2-multi", manifest)
        self.assertIn("FineWeb", manifest)
        subprocess.run([binary, "dataset", "verify", str(fetch.MANIFEST)], check=True,
                       stdout=subprocess.DEVNULL, cwd=fetch.DATA.parent)
        # A second manifest over the same shards with the BPE over bytes of C3
        # keeps c2-multi's characters per language and leaves c2-multi alone.
        before = fetch.MANIFEST.read_text()
        args = argparse.Namespace(bin=binary, bpe_merges=60, bpe_fit_chars=2000, name="c2-multi-32k", tokenizer="bytebpe")
        fetch.build_manifest(args, {})
        other = (fetch.DATA / "c2-multi-32k.dataset").read_text()
        self.assertIn("name=c2-multi-32k", other)
        self.assertIn("preprocess=bytebpe merges=60", other)
        self.assertIn(before.split("caracteres:", 1)[1].split("\n", 1)[0], other)
        self.assertEqual(fetch.MANIFEST.read_text(), before)
        subprocess.run([binary, "dataset", "verify", str(fetch.DATA / "c2-multi-32k.dataset")], check=True,
                       stdout=subprocess.DEVNULL, cwd=fetch.DATA.parent)


if __name__ == "__main__":
    unittest.main()
