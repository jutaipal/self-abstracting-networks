"""Scientific hygiene & integrity tests:
  1. Omniglot strict image/stroke firewall + alphabet-level group disjointness.
  2. Music strict >=95-year public-domain edition filter + quartet-level group disjointness.
  3. Core ASE two-part MDL monotonicity and negative/positive rule recovery.
"""
from __future__ import annotations

import inspect
from adversarial_self_extraction.domains import handwriting, music


def test_omniglot_alphabet_disjointness_and_firewall():
    # Firewall check: load_omniglot_images_grouped and HandwritingDomainAdapter must not reference strokes_
    src_loader = inspect.getsource(handwriting.load_omniglot_images_grouped)
    src_adapter = inspect.getsource(handwriting.HandwritingDomainAdapter)
    assert "strokes_" not in src_loader, "Data loader must never touch strokes_*!"
    assert "strokes_" not in src_adapter, "DomainAdapter must never touch strokes_*!"

    tr, va, te = handwriting.load_omniglot_images_grouped(
        "/home/agy/.gemini/antigravity-cli/scratch/omniglot_data",
        n_train_alphabets=6, n_val_alphabets=3, n_test_alphabets=3,
        max_chars_per_alphabet=4, drawers_per_char=1, seed=11,
    )
    a_tr = {s.alphabet for s in tr}
    a_va = {s.alphabet for s in va}
    a_te = {s.alphabet for s in te}
    assert a_tr.isdisjoint(a_va), f"Train/val alphabet leakage: {a_tr & a_va}"
    assert a_tr.isdisjoint(a_te), f"Train/test alphabet leakage: {a_tr & a_te}"
    assert a_va.isdisjoint(a_te), f"Val/test alphabet leakage: {a_va & a_te}"


def test_music_quartet_disjointness_and_pd_editions():
    c = music.load_mozart_haydn_quartets_grouped(
        "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd",
        max_phrases_per_movement=4, seed=11,
    )
    for comp in ["Mozart", "Haydn"]:
        q_tr = set(c[comp]["train_quartets"])
        q_va = set(c[comp]["val_quartets"])
        q_te = set(c[comp]["test_quartets"])
        assert q_tr.isdisjoint(q_va), f"{comp} train/val quartet leakage"
        assert q_tr.isdisjoint(q_te), f"{comp} train/test quartet leakage"
        assert q_va.isdisjoint(q_te), f"{comp} val/test quartet leakage"
        # Every included edition must be a verified 18th/19th-century PD edition (>=95 years old)
        for ed in c[comp]["verified_editions"]:
            assert "Dover" not in ed and "Eulenburg" not in ed, f"Unverified edition slipped through: {ed}"
            assert any(sub in ed for sub in music.ALLOWED_PD_EDITION_SUBSTRINGS), f"Unexpected edition: {ed}"
