import unittest
from san.hasa import DetailPacket, backtrack_perceptual


class PerceptualTest(unittest.TestCase):
    raw = b"abcdef"
    ladder = (DetailPacket("large", b"abcd", b"ef"),
              DetailPacket("small", b"ab", b"cdef"))

    def run_gate(self, ladder=None, listen=lambda x: True, **kwargs):
        return backtrack_perceptual(
            self.raw, self.ladder if ladder is None else ladder,
            listen=listen, restore=bytes.__add__, **kwargs)

    def test_stop_at_first_loss_and_restore(self):
        def stream():
            yield from self.ladder
            raise AssertionError("walked past a veto")
        seen = []
        def judge(data):
            seen.append(data)
            return len(data) >= 4
        result = self.run_gate(stream(), judge)
        self.assertEqual(seen, [b"abcd", b"ab"])
        self.assertEqual(result.selected, self.ladder[0])
        self.assertEqual(result.selected.payload + result.selected.detail, self.raw)
        self.assertEqual(result.trace[-1].outcome, "failed perception")

    def test_fail_closed(self):
        self.assertIsNone(self.run_gate([]).selected)
        self.assertIsNone(self.run_gate(listen=lambda x: False).selected)
        self.assertEqual(self.run_gate(listen=lambda x: None).trace[0].outcome,
                         "missing perception")
        self.assertEqual(self.run_gate(invariants={"pitch": lambda x: False}).trace[0].outcome,
                         "failed pitch")
        with self.assertRaises(TypeError):
            self.run_gate(listen=lambda x: float("nan"))
        with self.assertRaises(RuntimeError):
            self.run_gate(listen=lambda x: self.raise_error())

    @staticmethod
    def raise_error():
        raise RuntimeError("listener unavailable")

    def test_costs_and_integrity_precede_listening(self):
        for packet, reason in [(DetailPacket("same", self.raw, b""), "no reduction"),
                               (DetailPacket("broken", b"abc", b"x"), "restoration mismatch")]:
            result = self.run_gate([packet], lambda x: self.fail())
            self.assertIsNone(result.selected)
            self.assertEqual(result.trace[0].outcome, reason)
        self.assertIsNone(self.run_gate(max_archive_bytes=5).selected)
        result = self.run_gate(max_archive_bytes=6)
        self.assertEqual(result.selected, self.ladder[-1])
        self.assertEqual(result.trace[-1].archive_bytes, 6)
        self.assertEqual(result.trace[-1].live_bytes, 2)
        with self.assertRaises(ValueError):
            self.run_gate([self.ladder[0]]*2)
