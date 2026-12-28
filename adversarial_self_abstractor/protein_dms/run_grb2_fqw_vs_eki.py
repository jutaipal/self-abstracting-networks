"""Head-to-head benchmark on REAL human GRB2 C-SH3 DMS (Faure et al. / ProteinGym + 2VWF.pdb)
comparing all four proposer modes on the exact same zero-leakage mutational-order split:
  1. SIMPLE only             : ("simple",)
  2. FQW-JTH only (zero-prior): ("simple", "fqw_jth", "fqw_jth") in both `fast` and `standard` tiers
  3. EKI only (previous oracle): ("simple", "eki", "eki") using previous GRB2-SH3 Round 2/3 findings + decoy test
  4. MIXED (Discovery-first)  : ("simple", "fqw_jth", "eki", "fqw_jth")
  5. MIXED (EKI-first)        : ("simple", "eki", "fqw_jth")

Saves reproducible JSON to `adversarial_self_abstractor/runs/protein_dms_grb2_fqw_vs_eki/summary.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.eki import EKIPrior
from adversarial_self_abstractor.fqw_engine import FQWSkeleton
from adversarial_self_abstractor.models_e2e import pearson_r
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction
from adversarial_self_abstractor.protein_dms.encoding import (
    AA_ALPHABET,
    AA_TO_IDX,
    load_pdb_distance_matrix,
    split_dms_mutational_order,
)
from adversarial_self_abstractor.protein_dms.run_real_grb2_sh3 import load_grb2_sh3_domain


def encode_wt_delta_onehot(seqs: list[str], wt_seq: str, device) -> torch.Tensor:
    """Encode protein variants as (N, 20, L) WT-delta one-hot tensor (WT = all zeros)."""
    N, L = len(seqs), len(wt_seq)
    arr = np.zeros((N, 20, L), dtype=np.float32)
    for r, s in enumerate(seqs):
        for j, (ch, wch) in enumerate(zip(s, wt_seq)):
            if ch != wch:
                arr[r, AA_TO_IDX[ch], j] = 1.0
    return torch.from_numpy(arr).to(device)


class DeltaProteinCNN(nn.Module):
    """Differentiable black-box 1D Dilated CNN operating directly on (B, 20, L) WT-delta tensors."""

    def __init__(self, C: int = 20, L: int = 56, hidden: int = 48):
        super().__init__()
        self.stem = nn.Conv1d(C, hidden, kernel_size=5, padding=2)
        self.c1 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.c2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2)
        self.pos_fc = nn.Linear(hidden * L, 64)
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.stem(x))
        h = h + F.gelu(self.c1(h))
        h = h + F.gelu(self.c2(h))
        h = F.gelu(self.pos_fc(h.flatten(1)))
        return self.head(h).squeeze(-1)


def train_delta_cnn(X_tr, y_tr, X_va, y_va, epochs: int = 35, batch_size: int = 128, seed: int = 42):
    torch.manual_seed(seed)
    dev = X_tr.device
    model = DeltaProteinCNN(C=X_tr.shape[1], L=X_tr.shape[2], hidden=48).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    best_mse = float("inf")
    best_state = None
    N = X_tr.shape[0]
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(N)).to(dev)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vmse = float(F.mse_loss(model(X_va), y_va).item())
            if vmse < best_mse:
                best_mse = vmse
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


class EKIThreeStateFoldBindDelta(nn.Module):
    """Previous GRB2-SH3 oracle mechanism (`H3_three_state_fold_bind`) wrapped as a clean EKI module:
        y = y_lo + y_span * sigmoid(-dG_f) * sigmoid(-dG_b)
    with WT-delta additive energies + hierarchical physical-property pooling."""

    def __init__(self, C: int = 20, L: int = 56):
        super().__init__()
        self.ddg_f = nn.Parameter(torch.zeros(C, L))
        self.ddg_b = nn.Parameter(torch.zeros(C, L))
        self.dg_f0 = nn.Parameter(torch.tensor(-1.5))
        self.dg_b0 = nn.Parameter(torch.tensor(-1.0))
        self.y_lo = nn.Parameter(torch.tensor(-1.0))
        self.y_span = nn.Parameter(torch.tensor(1.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dg_f = torch.clamp(self.dg_f0 + (x * self.ddg_f[None]).sum(dim=(1, 2)), -10.0, 10.0)
        dg_b = torch.clamp(self.dg_b0 + (x * self.ddg_b[None]).sum(dim=(1, 2)), -10.0, 10.0)
        p_fb = torch.sigmoid(-dg_f) * torch.sigmoid(-dg_b)
        return self.y_lo + self.y_span * p_fb


class EKITwoStateBoltzmannDelta(nn.Module):
    """Previous GRB2-SH3 oracle mechanism (`H2_two_state_boltzmann`) as a clean EKI module."""

    def __init__(self, C: int = 20, L: int = 56):
        super().__init__()
        self.ddg = nn.Parameter(torch.zeros(C, L))
        self.dg0 = nn.Parameter(torch.tensor(-1.5))
        self.y_lo = nn.Parameter(torch.tensor(-1.0))
        self.y_span = nn.Parameter(torch.tensor(1.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dg = torch.clamp(self.dg0 + (x * self.ddg[None]).sum(dim=(1, 2)), -10.0, 10.0)
        return self.y_lo + self.y_span * torch.sigmoid(-dg)


def eval_test_metrics(model, X_te: torch.Tensor, y_te_np: np.ndarray, k_eff: int, n_train: int) -> dict:
    with torch.no_grad():
        pred = model(X_te).squeeze(-1).cpu().numpy()
    mse = float(np.mean((y_te_np - pred) ** 2))
    r2 = 1.0 - mse / max(float(np.var(y_te_np)), 1e-8)
    r = pearson_r(y_te_np, pred)
    nll = 0.5 * math.log2(2.0 * math.pi * math.e * max(mse, 1e-6))
    pbits = (0.25 * k_eff) / float(n_train)
    return {
        "test_r": round(float(r), 4),
        "test_r2": round(float(r2), 4),
        "test_mse": round(mse, 5),
        "test_nll_bits": round(nll, 4),
        "test_mdl_bits": round(nll + pbits, 4),
        "k_eff": int(k_eff),
    }


def main():
    csv_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/DMS_ProteinGym_substitutions/GRB2_HUMAN_Faure_2021.csv")
    pdb_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/2VWF.pdb")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_dms_grb2_fqw_vs_eki"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    singles, doubles, wt_seq = load_grb2_sh3_domain(csv_path)
    dist_mat = load_pdb_distance_matrix(pdb_path, chain="A")

    # Exact same split as Track 2A `run_real_grb2_sh3.py`!
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(doubles))
    main_d = [doubles[int(i)] for i in perm[:8000]]
    seqs_main = [s for s, _ in singles] + [s for s, _ in main_d]
    y_main = np.array([v for _, v in singles] + [v for _, v in main_d], dtype=np.float64)
    splits = split_dms_mutational_order(seqs_main, y_main, wt_seq, double_train_frac=0.55, double_val_frac=0.15, seed=seed)

    tr_seqs, tr_y, _ = splits["train"]
    va_seqs, va_y, _ = splits["val"]
    te_seqs, te_y, _ = splits["test"]
    print(f"GRB2-SH3 (L={len(wt_seq)}) on {dev}: train={len(tr_seqs)}, val={len(va_seqs)}, test_unseen_doubles={len(te_seqs)}")

    X_tr = encode_wt_delta_onehot(tr_seqs, wt_seq, dev)
    X_va = encode_wt_delta_onehot(va_seqs, wt_seq, dev)
    X_te = encode_wt_delta_onehot(te_seqs, wt_seq, dev)
    y_tr_t = torch.from_numpy(tr_y.astype(np.float32)).to(dev)
    y_va_t = torch.from_numpy(va_y.astype(np.float32)).to(dev)

    # Train differentiable black box f_BB1 on WT-delta tensors
    t0 = time.perf_counter()
    bb_cnn = train_delta_cnn(X_tr, y_tr_t, X_va, y_va_t, epochs=35, batch_size=128, seed=seed)
    bb_time = round(time.perf_counter() - t0, 2)
    bb_params = int(sum(p.numel() for p in bb_cnn.parameters()))
    bb_test = eval_test_metrics(bb_cnn, X_te, te_y, k_eff=bb_params, n_train=len(tr_seqs))
    print(f"[Black Box DeltaProteinCNN] test_r={bb_test['test_r']}, test_r2={bb_test['test_r2']}, nll={bb_test['test_nll_bits']} ({bb_time}s)")

    # Build EKI priors from previous GRB2-SH3 Round 2/3 oracle results (+ 1 cross-domain DNA decoy!)
    oracle_contacts = [(16, 44), (4, 21), (4, 18), (4, 20), (1, 24), (35, 48), (2, 35), (4, 37)]
    eki_priors = [
        EKIPrior(
            name="Oracle_H2_TwoStateBoltzmann",
            kind="custom_module",
            payload=lambda C, L: EKITwoStateBoltzmannDelta(C, L),
            source="EKI:oracle_prev_dms",
            rationale="2-state Boltzmann folding sigmoid from previous GRB2-SH3 Round 2/3",
            citation="Faure et al. 2022 (MoCHI); previous GRB2-SH3 H2",
        ),
        EKIPrior(
            name="Oracle_H3_ThreeStateFoldBind",
            kind="custom_module",
            payload=lambda C, L: EKIThreeStateFoldBindDelta(C, L),
            source="EKI:oracle_prev_dms",
            rationale="3-state folding+binding biophysical law from previous GRB2-SH3 Round 2/3",
            citation="Faure et al. 2022; previous GRB2-SH3 H3",
        ),
        EKIPrior(
            name="Oracle_Top8_3D_HydrophobicContacts",
            kind="contact_pairs",
            payload=oracle_contacts,
            source="EKI:oracle_prev_dms",
            rationale="Top 8 hydrophobic-core 3D contact pairs (3.88-7.47 A in 2VWF) from Round 2 r_BB",
            citation="2VWF.pdb; previous GRB2-SH3 Round 2",
        ),
        EKIPrior(
            name="Decoy_ShiftFlip_LocalMotif",
            kind="skeleton_hint",
            payload=FQWSkeleton("shift_flip", "local_w", "boltzmann_lse", "identity"),
            source="EKI:decoy_wrong_domain",
            rationale="Deliberately mismatched DNA-style shift+RC local motif prior on fixed-frame protein DMS",
            metadata={"local_w": 8, "n_restarts": 2},
        ),
    ]

    modes = [
        ("1_SIMPLE_only", ("simple",), "fast", False, None),
        ("2a_FQW_JTH_fast", ("simple", "fqw_jth", "fqw_jth"), "fast", False, None),
        ("2b_FQW_JTH_standard", ("simple", "fqw_jth", "fqw_jth"), "standard", False, None),
        ("3_EKI_only_oracle", ("simple", "eki", "eki"), "fast", False, eki_priors),
        ("4a_MIXED_fqw_then_eki", ("simple", "fqw_jth", "eki", "fqw_jth"), "fast", False, eki_priors),
        ("4b_MIXED_eki_then_fqw", ("simple", "eki", "fqw_jth"), "standard", False, eki_priors),
    ]

    results = {
        "dataset": "GRB2_HUMAN_Faure_2021 (L=56, C=20, locked mutational-order split)",
        "split_sizes": {"train": len(tr_seqs), "val": len(va_seqs), "test_unseen_doubles": len(te_seqs)},
        "black_box_delta_cnn": {"elapsed_s": bb_time, **bb_test},
        "modes": {},
    }

    for mode_name, sched, tier, esc, priors in modes:
        print(f"\n--- Running {mode_name} | schedule={sched} | fqw_tier={tier} ---")
        out = run_mixed_self_abstraction(
            lambda x: bb_cnn(x),
            X_tr, y_tr_t, X_va, y_va_t,
            eki_priors=priors,
            schedule=sched,
            fqw_tier=tier,
            escalate_fqw_to_expanded=esc,
            local_w=6,
            min_mdl_gain_bits=0.01,
            max_round_seconds=45.0,
            compress_at_end=True,
            seed=seed,
        )
        t_met = eval_test_metrics(out["model"], X_te, te_y, out["final_stats"]["k_eff"], len(tr_seqs))
        # Inspect any Hessian-discovered pairs in FQW rounds and check 3D contact distances in 2VWF.pdb!
        fqw_pairs_3d = []
        for h in out["history"]:
            if "fqw_meta" in h:
                hp = h["fqw_meta"]["geometry_profile"].get("top_hessian_pairs", [])
                for (i, j) in hp:
                    fqw_pairs_3d.append({"round": h["round"], "pair": [i, j], "dist_A": round(float(dist_mat[i, j]), 2)})

        entry = {
            "schedule": list(sched),
            "fqw_tier": tier,
            "elapsed_s": out["total_elapsed_s"],
            "val_stats": out["final_stats"],
            "test_stats": t_met,
            "n_accepted_terms": out["n_accepted_terms"],
            "pruned_terms": out["pruned_terms"],
            "term_provenance": out["term_provenance"],
            "fqw_hessian_pairs_3d": fqw_pairs_3d,
            "history": out["history"],
        }
        results["modes"][mode_name] = entry
        print(
            f"  => test_r={t_met['test_r']} | test_r2={t_met['test_r2']} | test_nll={t_met['test_nll_bits']} | "
            f"test_mdl={t_met['test_mdl_bits']} | k_eff={t_met['k_eff']} | time={out['total_elapsed_s']}s"
        )
        print(f"  => accepted terms: {[(m['source'], m['name'], m['k_eff']) for m in out['term_provenance']]}")
        if fqw_pairs_3d:
            n_ct = sum(1 for p in fqw_pairs_3d if p["dist_A"] <= 8.5)
            print(f"  => FQW Hessian pairs in 3D (<=8.5 A): {n_ct}/{len(fqw_pairs_3d)} -> {fqw_pairs_3d[:8]}")

    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
