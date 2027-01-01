"""Audit the frozen pilot records with no singer checkout or audio decoder."""
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parents[1] / "benchmarks/urhasa/voice/recovery"


def load(name):
    return json.loads((HERE / (name + ".json")).read_text())


class VoiceRecoveryTest(unittest.TestCase):
    def test_discovery_splits(self):
        more = load("support")
        for panel, result in load("discovery").items():
            expected = 5 if panel == "original" else 6
            self.assertEqual(len(set(result["groups"])), expected)
            self.assertTrue(set(result["order"]).isdisjoint(r["name"] for r in result["held"]))
            self.assertEqual(result["hits"], len(result["held"]))
            self.assertTrue(more[panel]["partition_correct"])
            self.assertGreater(max(t["count"] for t in more[panel]["curve"]), expected)
            self.assertLess(max(result["unpaired_counts"]), expected)
            self.assertEqual(max(result["noise_counts"]), 1)

    def test_failed_set_and_rollback(self):
        original = load("../results")["trials"]["compound"]
        renders = load("renders")
        self.assertEqual(len(renders), len(original))
        first = load("decisions")["decisions"]
        self.assertEqual(len(first), 40)
        retries = {r["id"] for r in load("motion")}
        self.assertEqual(len(retries), 7)
        for idx, (old, row, decision) in enumerate(zip(original, renders, first, strict=True)):
            self.assertEqual(idx, row["id"])
            self.assertEqual(row["group"], old["group"])
            self.assertEqual(row["target"], old["expected"][1])
            self.assertEqual(row["steps"]*100, old["expected"][0])
            self.assertEqual(row["old"]["passed"], old["both_release"])
            name = decision["selected"]
            self.assertEqual(name == "old", old["both_release"])
            self.assertEqual(name == "original", idx in retries)
            if name == "original":
                self.assertEqual(decision["sha"], row["original_sha"])
            else:
                self.assertTrue(row[name]["passed"])
                self.assertEqual(decision["sha"], row[name]["sha"])

    def test_unselected_pitch_probes(self):
        rows = load("transfer")
        self.assertEqual(len(rows), 40)
        self.assertEqual({r["step"] for r in rows}, {-2, 2})
        self.assertEqual(sum(r["old"]["passed"] for r in rows), 20)
        self.assertEqual(sum(r["project8"]["passed"] for r in rows), 40)

    def test_motion_export_integrity(self):
        from benchmarks.urhasa.voice.recovery.finalize import verify_motion
        for stored in load("motion"):
            measured = stored.copy()
            i = measured.pop('id')
            verify_motion(i, measured, stored)
            for key, change in (('id', i+1), ('sha', 'changed'), ('n', -1),
                                ('cents', 100), ('labels', []), ('passed', not stored['passed'])):
                with self.assertRaises(AssertionError):
                    verify_motion(i, measured, {**stored, key: change})
