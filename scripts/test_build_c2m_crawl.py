"""Pruebas de scripts/build_c2m_crawl.py sin Auralis-Crawl ni red: selección
de sitios terminados, limpieza del directorio de batch, shards y orden del
manifest.

python3 -m unittest scripts/test_build_c2m_crawl.py
"""

import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("build_c2m_crawl", HERE / "build_c2m_crawl.py")
crawl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crawl)

PROSE = ("La ciudad se despertaba despacio entre el humo de las chimeneas y el ruido "
         "de los carros que bajaban hacia el mercado del puerto. ") * 4


class BuildC2mCrawlTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_finished_sites_with_pages(self):
        r = self.root / "rastreo"
        r.mkdir()
        marks = {"a.es": "ok 12 pdf", "b.org": "ok 3", "c.es": None, "d.es": "vacío",
                 "e.es": "ok 0", "f.es": "sin-acceso", "es.g.org": "ok 5"}
        for host, mark in marks.items():
            (r / f"{host}-00000.warc.gz").write_bytes(b"x")
            if mark is not None:
                (r / f"{host}.fin").write_text(mark, encoding="utf-8")
        (r / "a.es-00001.warc.gz").write_bytes(b"x")
        (r / "g.org-00000.warc.gz").write_bytes(b"x")  # sin .fin: no lo arrastra es.g.org
        self.assertEqual(crawl.select_warcs(r), [
            "a.es-00000.warc.gz", "a.es-00001.warc.gz", "b.org-00000.warc.gz", "es.g.org-00000.warc.gz"])

    def test_batch_dir_keeps_only_listed_unchanged_warcs(self):
        work = self.root / "work" / "batch"
        work.mkdir(parents=True)
        for stem in ["a.es-00000", "b.org-00000", "viejo-00000"]:
            for ext in ["jsonl", "sig", "done"]:
                (work / f"{stem}.{ext}").write_text("x")
        (work / "a.es-00000.sig.tmp").write_text("x")
        (work / "otra-cosa.txt").write_text("x")
        (work.parent / "batch-warcs.tsv").write_text(
            "a.es-00000.warc.gz\taaa\nb.org-00000.warc.gz\tbbb\nviejo-00000.warc.gz\tvvv\n")
        crawl.prepare_batch_dir(work, ["a.es-00000.warc.gz", "b.org-00000.warc.gz"],
                                {"a.es-00000.warc.gz": "aaa", "b.org-00000.warc.gz": "cambiado"})
        self.assertEqual(sorted(p.name for p in work.iterdir()),
                         ["a.es-00000.done", "a.es-00000.jsonl", "a.es-00000.sig", "a.es-00000.sig.tmp"])
        self.assertIn("b.org-00000.warc.gz\tcambiado",
                      (work.parent / "batch-warcs.tsv").read_text())

    def test_shards_clean_dedup_and_count_by_language(self):
        kept = self.root / "kept.jsonl.gz"
        docs = [
            {"lang": "es", "text": PROSE + "Uno.\r\n\r\n  Dos   párrafos.  "},
            {"lang": "es", "text": PROSE.upper() + "UNO. DOS PÁRRAFOS."},  # igual sin mayúsculas
            {"lang": "gl", "text": "Curto."},
            {"lang": "en", "text": "The harbour was quiet that morning and nobody spoke. " * 8},
        ]
        with gzip.open(kept, "wt", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps(d) + "\n")
        out = self.root / "c2m-crawl"
        by_lang, dropped, dups = crawl.write_shards(kept, out)
        self.assertEqual((dropped, dups), (1, 1))
        self.assertEqual(sorted(by_lang), ["en", "es"])
        text = "".join((out / f"{i:04d}.txt").read_text(encoding="utf-8") for i in range(crawl.SHARD_COUNT))
        self.assertIn("Uno.\nDos párrafos.\n\n", text)
        self.assertNotIn("\r", text)
        self.assertEqual(len(list(out.glob("*.txt"))), crawl.SHARD_COUNT)
        self.assertEqual(sum(c for c, _ in by_lang.values()), len(text))

    def test_english_cut_keeps_spanish_above_the_share(self):
        c2m = {"es": 3900e6, "en": 1500e6, "pt": 600e6, "fr": 600e6, "it": 450e6, "ca": 400e6, "gl": 250e6}
        cr = {"en": 1064e6, "es": 786e6, "ca": 125e6, "fr": 98e6, "gl": 81e6, "it": 62e6, "pt": 52e6}
        frac = crawl.english_keep(c2m, cr, 0.51)
        total = sum(c2m.values()) + sum(cr.values()) - (1 - frac) * cr["en"]
        self.assertAlmostEqual((c2m["es"] + cr["es"]) / total, 0.51, places=6)
        self.assertTrue(0 < frac < 1)
        self.assertEqual(crawl.english_keep(c2m, {"es": 100e6}, 0.51), 1.0)
        self.assertEqual(crawl.english_keep(c2m, cr, 0), 1.0)

    def test_sample_is_by_hash_and_proportional(self):
        keys = [crawl.base.doc_key(f"documento {i}") for i in range(20000)]
        kept = sum(crawl.keep_doc(k, 0.3) for k in keys)
        self.assertTrue(5700 < kept < 6300, kept)
        self.assertTrue(all(crawl.keep_doc(k, 1.0) for k in keys[:50]))
        self.assertFalse(any(crawl.keep_doc(k, 0.0) for k in keys[:50]))

    def test_shards_drop_sampled_language_only(self):
        kept = self.root / "kept.jsonl.gz"
        with gzip.open(kept, "wt", encoding="utf-8") as f:
            for i in range(40):
                f.write(json.dumps({"lang": "en", "text": f"Report {i}. " + "The harbour was quiet that morning and nobody spoke. " * 8}) + "\n")
                f.write(json.dumps({"lang": "es", "text": f"Informe {i}. " + PROSE}) + "\n")
        by_lang, _, _ = crawl.write_shards(kept, self.root / "out", {"en": 0.0})
        self.assertEqual(sorted(by_lang), ["es"])
        self.assertEqual(by_lang["es"][1], 40)

    def test_manifest_interleaves_both_parts(self):
        c2m = [crawl.DATA / "c2m" / f"{i:04d}.txt" for i in range(3)]
        self.assertEqual(crawl.interleaved(c2m), [
            "c2m/0000.txt", "c2m-crawl/0000.txt", "c2m/0001.txt", "c2m-crawl/0001.txt",
            "c2m/0002.txt", "c2m-crawl/0002.txt"])


if __name__ == "__main__":
    unittest.main()
