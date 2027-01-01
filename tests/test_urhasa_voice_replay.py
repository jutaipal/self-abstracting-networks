"""Freeze the voice observations and verify the portable replay without audio dependencies."""
import json
from pathlib import Path
import unittest

from benchmarks.urhasa.voice.replay import run


class VoiceReplayTest(unittest.TestCase):
    def test_replay_and_blind_control(self):
        directory = Path(__file__).resolve().parents[1] / "benchmarks/urhasa/voice"
        data = json.loads((directory / "effects.json").read_text())
        expected = json.loads((directory / "results.json").read_text())
        result = run(data)
        self.assertEqual(json.loads(json.dumps(result)), expected)
        self.assertEqual(result["missing_vowel"]["maps"], 120)
        self.assertEqual(result["both_release"], 19)
        self.assertEqual(sum(t["separate_release"] for t in result["trials"]["compound"]),
                         result["alternate"]["separate_templates"]["changed_correct"])
        # Destroy the scoring key. Fitting and acoustic decisions cannot use it.
        data["key"] = dict.fromkeys(data["key"], "decoy")
        control = run(data)
        self.assertEqual(control["translation"], result["translation"])
        self.assertEqual(control["both_release"], result["both_release"])
        self.assertEqual(control["summary"]["compound"]["key_match"], 0)
