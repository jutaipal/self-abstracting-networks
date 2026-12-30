"""Unified domain-agnostic Adversarial Self-Extraction (ASE) Engine.

Executes the closed-loop discovery algorithm on ANY domain implementing DomainAdapter:
  Cycle t = 1..T:
    1. Generate synthetic observations from current interpretable model M_{t-1}.
    2. Train unrestricted neural discriminator D_t on train (Real vs M_{t-1});
       evaluate on val + Real-vs-Real negative control + historical critic regression bank.
    3. If D_t approaches chance on val, escalate/invent a stronger discriminator
       architecture from the ladder before concluding convergence.
    4. Extract two-sided bounded residual weights (w_pos, w_neg) and localized
       neural site attributions a_w(x; site).
    5. Propose candidate interpretable rules (overrepresented & underrepresented),
       rank by exponential-family Rao MDL gain + discriminator log-odds covariance.
    6. Execute lifecycle moves gated strictly by held-out Two-Part MDL at natural
       frequencies:
         - EMERGE (single + bounded 2-step pair-emerge for reachability traps)
         - FRAGMENT / SPECIALISE (split/refine rules with bimodal discriminator residuals)
         - MERGE & DISAPPEAR (downward compression / refactoring pass)
    7. Maintain a version space of near-tied competing hypotheses (within delta_equiv bits)
       for observational-equivalence detection and EIG intervention proposals.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from .discriminators import (
    DISCRIMINATOR_LADDER_1D,
    DISCRIMINATOR_LADDER_2D,
    EnsembleDiscriminator,
    TrainedDiscriminator,
    train_multi_adversary_ensemble,
    train_neural_discriminator,
)
from .interfaces import CandidateProposal, DomainAdapter, GenerativeModel, Rule
from .lifecycle import (
    GateDecision,
    effective_candidate_rank,
    evaluate_proposal_mdl_gate,
    run_compression_pass,
)
from .priors import (
    PriorController,
    SearchSchedule,
    StructurePrior,
    rank_proposals_with_prior,
    resolve_ase_config,
    resolve_stage_and_warp,
)
from .residuals import (
    ResidualBundle,
    build_residual_bundle,
    detect_bimodal_rules,
    score_candidate_rule,
)


@dataclass
class ASEConfig:
    max_cycles: int = 8
    start_disc_level: int = 1
    max_disc_level: int = 4
    disc_epochs: int = 22
    disc_escalate_auc_thresh: float = 0.54
    disc_stop_auc_thresh: float = 0.525
    top_k_emerge_test: int = 8
    max_rules_added_per_cycle: int = 3
    selection_margin_bits: float = 1.0
    gate_mode: str = "fixed"              # "fixed" (default bit-for-bit) | "kraft" | "kraft_meff" (Wall 5 / Phase 6 effective-rank Kraft)
    kraft_alpha: float = 0.05             # Anytime FWER budget for gate_mode in ("kraft", "kraft_meff")
    enable_two_sided: bool = True         # ablation switch: negative/underrepresented rules
    enable_compression: bool = True       # ablation switch: merge & disappear moves
    enable_fragment: bool = True          # ablation switch: fragment & specialise moves
    enable_escalation: bool = True        # ablation switch: invent stronger discriminators
    enable_pair_escape: bool = True       # bounded 2-step expand move when greedy stalls
    enable_replace_swap: bool = True      # bounded 1-out/1-in Hamming-2 wormhole swap when greedy stalls
    keep_version_space: bool = True
    version_space_tol_bits: float = 6.0
    prefer_gpu: bool = True
    seed: int = 42
    verbose: bool = True
    # Optional soft structural prior, ping-pong dial & search-stage/warp controls
    # (None / "auto" => bit-for-bit untouched default!)
    prior: Optional[Union[StructurePrior, str, Dict[str, Any]]] = None
    ping_pong: Union[str, int] = "auto"
    stage: str = "auto"                      # "auto" | "bootstrap" | "mid_search" | "polish" | "escape" (alias: "warp")
    warp: Union[str, int] = "auto"           # "auto" | 0..10 (monotone) | 11 (destructive basin tunneling!)
    warp_type: str = "jump"                  # "jump" (move through) | "landscape" (homotopy deform F) | "both"
    warp_gate: str = "fixed"                 # "fixed" (default bit-for-bit) | "kraft" (Law 2 zero-val-peeking anytime Kraft guard)
    warp_kraft_alpha: float = 0.05           # Anytime FWER budget for warp_gate="kraft"
    adversary_levels: Optional[Tuple[int, ...]] = None  # None => single ladder critic; e.g. (0, 1, 2) => multi-adversary ensemble!


def kraft_warp_margin_bits(k_out: int, warp_idx: int, alpha_warp: float = 0.05) -> float:
    """Law 2 anytime telescoping Kraft threshold for unwarped validation gating:
        tau(K_out, k; alpha) = log2(2 * K_out / (alpha * u_k)),  u_k = 1 / (k * (k + 1)).
    Valid whenever validation samples are NOT peeked at during warp recruitment.
    """
    k = max(1, int(warp_idx))
    k_eff = max(1, int(k_out))
    alpha = max(1e-9, min(0.999999, float(alpha_warp)))
    return float(math.log2(2.0 * k_eff * k * (k + 1) / alpha))


@dataclass
class CycleRecord:
    cycle: int
    disc_name: str
    disc_level: int
    disc_val_auc: float
    disc_val_acc: float
    disc_val_brier: float
    disc_neg_ctrl_auc: float
    historical_max_auc: float
    escalated_to: Optional[str]
    n_candidates_proposed: int
    accepted_ops: List[Dict[str, Any]]
    n_rules_after: int
    model_bits_after: float
    val_nll_bits_after: float
    val_mdl_bits_after: float
    wall_seconds: float
    rules_snapshot: List[Dict[str, Any]] = field(default_factory=list)
    prior_strength_after: Optional[float] = None
    prior_relaxed: bool = False
    per_adversary_auc: Optional[Dict[str, float]] = None


@dataclass
class ASEResult:
    final_model: GenerativeModel
    initial_model: GenerativeModel
    history: List[CycleRecord]
    version_space: List[GenerativeModel]
    total_wall_seconds: float
    stop_reason: str
    lifecycle_counts: Dict[str, int]
    prior_relaxation_events: List[Dict[str, Any]] = field(default_factory=list)
    warp_events: List[Dict[str, Any]] = field(default_factory=list)
    pre_warp_checkpoint: Optional[GenerativeModel] = None


class AdversarialSelfExtractor:
    """Domain-agnostic Adversarial Self-Extraction engine."""

    def __init__(self, adapter: DomainAdapter, config: Optional[ASEConfig] = None):
        self.adapter = adapter
        self.cfg = config or ASEConfig()

    def run(
        self,
        train_samples: Sequence[Any],
        val_samples: Sequence[Any],
        initial_model: Optional[GenerativeModel] = None,
    ) -> ASEResult:
        t0_all = time.perf_counter()
        resolved_prior = StructurePrior.from_spec(self.cfg.prior)
        prior_ctrl = PriorController(resolved_prior)
        run_cfg = resolve_ase_config(
            self.cfg, resolved_prior, len(train_samples), len(val_samples), ping_pong=self.cfg.ping_pong
        )
        run_cfg, sched = resolve_stage_and_warp(
            run_cfg, stage=self.cfg.stage, warp=self.cfg.warp, warp_type=self.cfg.warp_type
        )
        rng = np.random.default_rng(run_cfg.seed)

        model = initial_model if initial_model is not None else self.adapter.initial_model(train_samples, rng)
        init_model = model
        pre_warp_checkpoint: Optional[GenerativeModel] = (
            model if (sched.destructive_shatter or sched.enable_landscape_warp) else None
        )
        warp_events: List[Dict[str, Any]] = []
        shattered_once = False
        warp_excursion_idx = 0
        gate_round_step = 0
        if run_cfg.gate_mode not in ("fixed", "kraft", "kraft_meff"):
            raise ValueError(f"gate_mode must be 'fixed', 'kraft', or 'kraft_meff', got {run_cfg.gate_mode!r}")
        if not (0.0 < float(run_cfg.kraft_alpha) < 1.0):
            raise ValueError(f"kraft_alpha must be in (0, 1), got {run_cfg.kraft_alpha!r}")
        if run_cfg.warp_gate not in ("fixed", "kraft"):
            raise ValueError(f"warp_gate must be 'fixed' or 'kraft', got {run_cfg.warp_gate!r}")
        if not (0.0 < float(run_cfg.warp_kraft_alpha) < 1.0):
            raise ValueError(f"warp_kraft_alpha must be in (0, 1), got {run_cfg.warp_kraft_alpha!r}")
        version_space: List[GenerativeModel] = [model]

        X_real_tr = self.adapter.to_tensor(train_samples)
        X_real_val = self.adapter.to_tensor(val_samples)
        max_ladder = (len(DISCRIMINATOR_LADDER_1D) if self.adapter.tensor_ndim == 2 else len(DISCRIMINATOR_LADDER_2D)) - 1
        max_lvl = min(run_cfg.max_disc_level, max_ladder)

        disc_level = min(run_cfg.start_disc_level, max_lvl)
        historical_critics: List[TrainedDiscriminator] = []
        history: List[CycleRecord] = []
        lifecycle_counts = {
            "emerge": 0, "emerge_neg": 0, "fragment": 0, "specialise": 0,
            "merge": 0, "disappear": 0, "pair_emerge": 0, "replace_swap": 0,
        }
        stop_reason = "max_cycles"

        if run_cfg.verbose:
            prior_tag = f" | prior={resolved_prior.prior_mode}(s={prior_ctrl.active_strength:.2f})" if prior_ctrl.active else ""
            warp_tag = f" | stage={sched.stage} warp={sched.warp}({sched.warp_type})" if not sched.is_default else ""
            if sched.destructive_shatter:
                print(
                    f"[ASE:{self.adapter.name}] [WARP 11: DESTRUCTIVE BASIN TUNNELING ACTIVE] "
                    f"pre_warp_checkpoint saved (rules={len(model.get_rules())}, val_MDL={model.total_mdl_bits(val_samples):.1f}b)",
                    flush=True,
                )
            print(
                f"[ASE:{self.adapter.name}] Init | rules={len(model.get_rules())} "
                f"L(M)={model.model_bits():.1f}b val_NLL={model.mean_nll_bits(val_samples):.3f}b "
                f"val_MDL={model.total_mdl_bits(val_samples):.1f}b{prior_tag}{warp_tag}",
                flush=True,
            )

        for cycle in range(1, run_cfg.max_cycles + 1):
            tc0 = time.perf_counter()
            n_tr = len(train_samples)
            n_val = len(val_samples)

            gen_tr = model.sample(n_tr, rng)
            gen_val = model.sample(n_val, rng)
            X_gen_tr = self.adapter.to_tensor(gen_tr)
            X_gen_val = self.adapter.to_tensor(gen_val)

            # 1. Train current neural discriminator (or parallel Multi-Adversary Ensemble when adversary_levels is set!)
            use_ensemble = run_cfg.adversary_levels is not None and len(run_cfg.adversary_levels) >= 2
            if use_ensemble:
                disc = train_multi_adversary_ensemble(
                    X_real_tr, X_gen_tr, X_real_val, X_gen_val,
                    levels=run_cfg.adversary_levels,
                    epochs=run_cfg.disc_epochs,
                    seed=run_cfg.seed + 100 * cycle,
                    prefer_gpu=run_cfg.prefer_gpu,
                    check_neg_control=True,
                )
            else:
                disc = train_neural_discriminator(
                    X_real_tr, X_gen_tr, X_real_val, X_gen_val,
                    level=disc_level,
                    epochs=run_cfg.disc_epochs,
                    seed=run_cfg.seed + 100 * cycle + disc_level,
                    prefer_gpu=run_cfg.prefer_gpu,
                    check_neg_control=True,
                )

            # 2. Check automatic discriminator escalation when current critic approaches chance
            escalated_to: Optional[str] = None
            if (not use_ensemble) and run_cfg.enable_escalation and disc.val_auc < run_cfg.disc_escalate_auc_thresh and disc_level < max_lvl:
                best_disc = disc
                for next_lvl in range(disc_level + 1, max_lvl + 1):
                    cand_disc = train_neural_discriminator(
                        X_real_tr, X_gen_tr, X_real_val, X_gen_val,
                        level=next_lvl,
                        epochs=run_cfg.disc_epochs + 4,
                        seed=run_cfg.seed + 100 * cycle + 30 + next_lvl,
                        prefer_gpu=run_cfg.prefer_gpu,
                        check_neg_control=True,
                    )
                    if cand_disc.val_auc > best_disc.val_auc + 0.015:
                        best_disc = cand_disc
                        disc_level = next_lvl
                        escalated_to = cand_disc.name
                        if best_disc.val_auc >= run_cfg.disc_escalate_auc_thresh + 0.03:
                            break
                disc = best_disc

            # 3. Historical critic regression bank evaluation
            hist_max_auc = disc.val_auc
            if historical_critics:
                X_va_cat = np.concatenate([X_real_val, X_gen_val], axis=0)
                y_va_cat = np.concatenate([np.ones(len(X_real_val)), np.zeros(len(X_gen_val))])
                from sklearn.metrics import roc_auc_score
                for hc in historical_critics:
                    p_hc = hc.predict_proba(X_va_cat)
                    auc_hc = float(roc_auc_score(y_va_cat, p_hc))
                    hist_max_auc = max(hist_max_auc, auc_hc)
            if disc.val_auc >= 0.56:
                historical_critics.append(disc)
                if len(historical_critics) > 6:
                    historical_critics = historical_critics[-6:]

            # 4. Extract two-sided bounded residuals & per-site neural attributions
            logits_r = disc.predict_logits(X_real_tr)
            logits_g = disc.predict_logits(X_gen_tr)
            attr_r = disc.compute_site_attributions(X_real_tr, use_integrated_steps=1)
            attr_g = disc.compute_site_attributions(X_gen_tr, use_integrated_steps=1)
            bundle = build_residual_bundle(
                logits_r, logits_g, attr_r, attr_g,
                use_two_sided=run_cfg.enable_two_sided,
            )

            # 5. Propose candidate interpretable rules from discriminative evidence
            raw_cands = self.adapter.propose_emerge_candidates(
                real_samples=train_samples,
                gen_samples=gen_tr,
                w_pos=bundle.w_pos,
                w_neg=bundle.w_neg,
                site_attr_pos=bundle.site_attr_pos,
                site_attr_neg=bundle.site_attr_neg,
                current_rules=model.get_rules(),
                cycle=cycle,
                rng=rng,
            )
            if not run_cfg.enable_two_sided:
                raw_cands = [r for r in raw_cands if r.polarity >= 0]

            # Deduplicate against existing rules
            existing_ids = {r.rule_id for r in model.get_rules()}
            unique_cands: Dict[str, Rule] = {}
            for r in raw_cands:
                if r.rule_id not in existing_ids and r.rule_id not in unique_cands:
                    unique_cands[r.rule_id] = r

            # Score all candidates with domain-agnostic Rao MDL gain + discriminator covariance
            scored_props: List[CandidateProposal] = []
            for r in unique_cands.values():
                sc = score_candidate_rule(self.adapter, r, train_samples, gen_tr, bundle)
                pol = r.polarity if r.polarity != 0 else sc["suggested_polarity"]
                if not run_cfg.enable_two_sided and pol < 0:
                    continue
                r_signed = r.clone(polarity=pol)
                scored_props.append(
                    CandidateProposal(
                        op="emerge",
                        add_rules=[r_signed],
                        score=sc["combined_score"],
                        rao_bits=sc["rao_net_bits"],
                        disc_cov=sc["disc_corr"],
                        reason=f"emerge({'+' if pol > 0 else '-'}) {r_signed.description} "
                               f"[rao={sc['rao_net_bits']:+.1f}b, d_corr={sc['disc_corr']:+.3f}]",
                    )
                )
            scored_props.sort(key=lambda p: p.score, reverse=True)
            if prior_ctrl.active:
                scored_props = rank_proposals_with_prior(scored_props, prior_ctrl.prior, prior_ctrl.active_strength)

            # 6. Execute lifecycle edits gated by Two-Part MDL at natural frequencies
            accepted_ops: List[Dict[str, Any]] = []
            added_this_cycle = 0
            tested_near_ties: List[Tuple[float, GenerativeModel]] = []
            curr_mdl_ref = model.total_mdl_bits(val_samples)
            tunnel_margin = run_cfg.selection_margin_bits
            m_screened: float = float(max(1, len(scored_props)))
            if run_cfg.gate_mode == "kraft_meff" and len(scored_props) > 1:
                try:
                    cols = [
                        self.adapter.evaluate_rule(p.add_rules[0], train_samples)
                        for p in scored_props[: min(40, len(scored_props))]
                    ]
                    m_screened = effective_candidate_rank(np.column_stack(cols))
                except Exception:
                    m_screened = float(max(1, len(scored_props)))
            gate_round_step += 1

            # First try standard 1-step MDL-monotone moves so Warp 11 never damages an unstuck model!
            for prop in scored_props[: run_cfg.top_k_emerge_test]:
                if added_this_cycle >= run_cfg.max_rules_added_per_cycle:
                    break
                dec = evaluate_proposal_mdl_gate(
                    self.adapter, model, prop, train_samples, val_samples,
                    rng=rng, selection_margin_bits=tunnel_margin,
                    gate_mode=run_cfg.gate_mode,
                    n_candidates_screened=m_screened,
                    round_step=gate_round_step,
                    kraft_alpha=run_cfg.kraft_alpha,
                )
                if dec.accepted and dec.new_model is not None:
                    model = dec.new_model
                    added_this_cycle += 1
                    pol = prop.add_rules[0].polarity
                    lifecycle_counts["emerge_neg" if pol < 0 else "emerge"] += 1
                    accepted_ops.append({
                        "op": "emerge_neg" if pol < 0 else "emerge",
                        "rule_id": prop.add_rules[0].rule_id,
                        "description": dec.description,
                        "delta_mdl_bits": dec.delta_mdl_bits,
                    })
                    curr_mdl_ref = dec.new_mdl_bits
                elif run_cfg.keep_version_space and abs(dec.new_mdl_bits - curr_mdl_ref) <= run_cfg.version_space_tol_bits:
                    # Keep plausible competing model for observational equivalence detection
                    cand_m = self.adapter.fit_model(
                        [r.clone() for r in model.get_rules()] + [r.clone() for r in prop.add_rules],
                        train_samples, rng=rng, base_model=model,
                    )
                    tested_near_ties.append((dec.new_mdl_bits, cand_m))

            # 6a-swap. Bounded 1-out/1-in Hamming-2 Wormhole Swap when single-rule emerge stalls
            # (Escapes coarse-vs-fine MDL barriers where keeping both rules pays 2x code cost.)
            if (
                run_cfg.enable_replace_swap
                and added_this_cycle == 0
                and disc.val_auc > run_cfg.disc_stop_auc_thresh + 0.02
                and len(scored_props) >= 1
                and len(model.get_rules()) >= 1
            ):
                cur_rules_swap = model.get_rules()
                swap_cands = scored_props[:4]
                for prop_in in swap_cands:
                    r_in = prop_in.add_rules[0]
                    in_tgt = r_in.spec.get("nxt", r_in.spec.get("dst"))
                    scored_out = []
                    for r_old in cur_rules_swap:
                        old_tgt = r_old.spec.get("nxt", r_old.spec.get("dst"))
                        ov = 0.0
                        if in_tgt is not None and old_tgt == in_tgt:
                            ov += 3.0
                        if r_old.kind == r_in.kind:
                            ov += 2.0
                        ov += 1.0 / (1.0 + abs(float(r_old.weight)))
                        scored_out.append((ov, r_old))
                    scored_out.sort(key=lambda t: t[0], reverse=True)
                    for _ov, r_out in scored_out[:2]:
                        swap_prop = CandidateProposal(
                            op="replace_swap",
                            add_rules=[r_in],
                            remove_rule_ids=[r_out.rule_id],
                            reason=f"wormhole replace_swap: -{r_out.rule_id} +{r_in.rule_id}",
                        )
                        dec = evaluate_proposal_mdl_gate(
                            self.adapter, model, swap_prop, train_samples, val_samples,
                            rng=rng,
                            selection_margin_bits=tunnel_margin,
                            gate_mode=run_cfg.gate_mode,
                            n_candidates_screened=min(m_screened, float(len(swap_cands) * 2)),
                            round_step=gate_round_step,
                            kraft_alpha=run_cfg.kraft_alpha,
                        )
                        if dec.accepted and dec.new_model is not None:
                            model = dec.new_model
                            added_this_cycle += 1
                            lifecycle_counts["replace_swap"] += 1
                            accepted_ops.append({
                                "op": "replace_swap",
                                "rule_id": r_in.rule_id,
                                "removed_rule_id": r_out.rule_id,
                                "description": dec.description,
                                "delta_mdl_bits": dec.delta_mdl_bits,
                            })
                            curr_mdl_ref = dec.new_mdl_bits
                            break
                    if added_this_cycle >= run_cfg.max_rules_added_per_cycle:
                        break

            # Signal check that works BOTH for global gaps AND ultra-rare tails (<5% where oracle AUC ~ 0.52!)
            has_global_signal = disc.val_auc > run_cfg.disc_stop_auc_thresh + 0.02
            has_rare_tail_signal = (
                (not sched.is_default)
                and isinstance(sched.warp, int)
                and sched.warp >= 7
                and disc.val_auc > max(0.505, disc.neg_ctrl_auc + 0.02)
            )
            has_warp_signal = has_global_signal or has_rare_tail_signal

            # WARP 11 DESTRUCTIVE BASIN SHATTER: evict entrenched error-correlated rules ONLY when genuinely trapped
            # (requires strong global critic separation so Warp 11 never shatters an already-converged model!)
            should_shatter = (
                sched.destructive_shatter
                and not shattered_once
                and len(model.get_rules()) >= 2
                and disc.val_auc > run_cfg.disc_stop_auc_thresh + 0.04
                and (added_this_cycle == 0 or (cycle == 1 and len(init_model.get_rules()) >= 3))
            )
            if should_shatter:
                cur_rules = model.get_rules()
                mdl_before_shatter = curr_mdl_ref
                scored_evict = []
                lr_c = bundle.logits_real - float(np.mean(bundle.logits_real))
                lr_std = float(np.std(lr_c)) + 1e-8
                for r_act in cur_rules:
                    phi = np.asarray(self.adapter.evaluate_rule(r_act, train_samples), dtype=np.float64)
                    p_std = float(np.std(phi)) + 1e-8
                    err_corr = abs(float(np.mean((phi - float(np.mean(phi))) * lr_c)) / (p_std * lr_std))
                    weakness = 1.0 / (1.0 + abs(float(r_act.weight)))
                    scored_evict.append((err_corr + 0.5 * weakness, r_act))
                scored_evict.sort(key=lambda t: t[0], reverse=True)
                n_evict = max(1, int(math.ceil(sched.shatter_fraction * len(cur_rules))))
                evicted_ids = {r.rule_id for _, r in scored_evict[:n_evict]}
                surviving = [r.clone() for r in cur_rules if r.rule_id not in evicted_ids]
                shattered_model = self.adapter.fit_model(surviving, train_samples, rng=rng)
                mdl_after_shatter = shattered_model.total_mdl_bits(val_samples)
                model = shattered_model
                curr_mdl_ref = mdl_after_shatter
                shattered_once = True
                tunnel_margin = -float(sched.tunnel_budget_bits)
                ev_rec = {
                    "cycle": cycle,
                    "op": "warp11_shatter",
                    "evicted_rule_ids": sorted(evicted_ids),
                    "n_evicted": len(evicted_ids),
                    "n_surviving": len(surviving),
                    "mdl_before_bits": float(mdl_before_shatter),
                    "mdl_after_shatter_bits": float(mdl_after_shatter),
                    "damage_delta_mdl_bits": float(mdl_after_shatter - mdl_before_shatter),
                }
                warp_events.append(ev_rec)
                lifecycle_counts["warp11_shatter"] = lifecycle_counts.get("warp11_shatter", 0) + 1
                accepted_ops.append({
                    "op": "warp11_shatter",
                    "rule_id": ",".join(sorted(evicted_ids)),
                    "description": f"WARP 11 shattered {len(evicted_ids)} entrenched rule(s): {sorted(evicted_ids)}",
                    "delta_mdl_bits": float(mdl_before_shatter - mdl_after_shatter),
                })

            # 6b. Bounded 2-step pair-emerge wormhole escape (widened by `warp` 1..11!)
            should_run_pairs = (
                run_cfg.enable_pair_escape
                and sched.pair_pool >= 2
                and (added_this_cycle == 0 or (sched.proactive_pair_search and shattered_once))
                and has_warp_signal
                and len(scored_props) >= 2
            )
            if should_run_pairs:
                pair_cands = scored_props[: sched.pair_pool]
                pair_idx_list = [(i, j) for i in range(len(pair_cands)) for j in range(i + 1, len(pair_cands))]
                if sched.cross_polarity_pairs:
                    # Prioritize cross-polarity (MAX + MIN) compound jumps first when warp >= 4
                    pair_idx_list.sort(
                        key=lambda ij: (
                            0 if (pair_cands[ij[0]].add_rules[0].polarity * pair_cands[ij[1]].add_rules[0].polarity < 0) else 1,
                            ij[0] + ij[1],
                        )
                    )
                pair_eval_list = pair_idx_list[: (28 if sched.pair_pool >= 10 else 12)]
                eff_pair_margin = tunnel_margin
                if run_cfg.warp_gate == "kraft":
                    warp_excursion_idx += 1
                    if tunnel_margin >= 0.0:
                        eff_pair_margin = max(
                            tunnel_margin,
                            kraft_warp_margin_bits(len(pair_eval_list), warp_excursion_idx, run_cfg.warp_kraft_alpha),
                        )
                for i, j in pair_eval_list:
                    r1 = pair_cands[i].add_rules[0]
                    r2 = pair_cands[j].add_rules[0]
                    pair_prop = CandidateProposal(
                        op="pair_emerge",
                        add_rules=[r1, r2],
                        reason=f"2-step pair_emerge(warp={sched.warp}): {r1.rule_id} + {r2.rule_id}",
                    )
                    dec = evaluate_proposal_mdl_gate(
                        self.adapter, model, pair_prop, train_samples, val_samples,
                        rng=rng, selection_margin_bits=eff_pair_margin,
                    )
                    if dec.accepted and dec.new_model is not None:
                        model = dec.new_model
                        added_this_cycle += 2
                        lifecycle_counts["pair_emerge"] += 1
                        accepted_ops.append({
                            "op": "pair_emerge",
                            "rule_id": f"{r1.rule_id}+{r2.rule_id}",
                            "description": dec.description,
                            "delta_mdl_bits": dec.delta_mdl_bits,
                        })
                        if not sched.is_default:
                            ev_pair = {
                                "cycle": cycle,
                                "op": "wormhole_pair_emerge",
                                "warp": sched.warp,
                                "warp_type": sched.warp_type,
                                "rules": [r1.rule_id, r2.rule_id],
                                "delta_mdl_bits": float(dec.delta_mdl_bits),
                            }
                            if run_cfg.warp_gate == "kraft":
                                ev_pair["warp_gate"] = "kraft"
                                ev_pair["kraft_threshold_bits"] = float(eff_pair_margin)
                                ev_pair["warp_excursion_idx"] = warp_excursion_idx
                            warp_events.append(ev_pair)
                        break

            # 6b-ii. TYPE 2 WARP — HOMOTOPY LANDSCAPE WARPING (deform F(M) = lambda*L(M) + E_{q_beta}[NLL],
            #        recruit rules downhill in warped funnel, then unwarp to natural frequency + Sleep compress
            #        and gate STRICTLY on unwarped held-out predictive MDL!)
            should_run_landscape = (
                sched.enable_landscape_warp
                and sched.landscape_recruit_k >= 1
                and (added_this_cycle == 0 or sched.landscape_proactive)
                and has_warp_signal
                and len(scored_props) >= 1
            )
            if should_run_landscape:
                unwarped_mdl_0 = model.total_mdl_bits(val_samples)
                unwarped_nll_0 = model.mean_nll_bits(val_samples)

                if run_cfg.warp_gate == "kraft":
                    # Law 2 Zero-Val-Peeking Landscape Warp:
                    # Recruitment & internal Sleep compression use ONLY train_samples (internal 80/20 split),
                    # NEVER touching val_samples until the single unwound crystallized endpoint (K_out=1)
                    # is evaluated once under the anytime telescoping Kraft threshold!
                    warp_excursion_idx += 1
                    n_tr_all = len(train_samples)
                    n_in_val = max(10, int(0.20 * n_tr_all)) if n_tr_all >= 25 else max(2, n_tr_all // 4)
                    n_in_fit = max(2, n_tr_all - n_in_val)
                    tr_in_fit = train_samples[:n_in_fit]
                    tr_in_val = train_samples[n_in_fit:] if n_in_fit < n_tr_all else train_samples

                    r_tr_all = np.abs(np.asarray(bundle.logits_real, dtype=np.float64))
                    r_scale = max(float(np.std(r_tr_all)), 1e-6)
                    z_fit = np.clip(r_tr_all[:n_in_fit] / r_scale, 0.0, 3.0)
                    q_fit = np.exp(sched.landscape_beta_tilt * z_fit)
                    q_fit /= float(np.sum(q_fit))

                    r_iv = r_tr_all[n_in_fit:] if n_in_fit < n_tr_all else r_tr_all
                    z_iv = np.clip(r_iv / r_scale, 0.0, 3.0)
                    q_iv = np.exp(sched.landscape_beta_tilt * z_iv)
                    q_iv /= float(np.sum(q_iv))

                    tilted_idx = rng.choice(len(tr_in_fit), size=len(tr_in_fit), replace=True, p=q_fit)
                    tilted_tr = [tr_in_fit[int(ix)] for ix in tilted_idx]

                    def _warped_obj_kraft(m_cand: GenerativeModel) -> float:
                        nll_iv = np.asarray(m_cand.log_prob_bits(tr_in_val), dtype=np.float64)
                        return float(sched.landscape_lambda_mdl * m_cand.model_bits() + len(tr_in_val) * float(np.sum(q_iv * nll_iv)))

                    warped_rules = [r.clone() for r in model.get_rules()]
                    warped_ids = {r.rule_id for r in warped_rules}
                    warped_m = self.adapter.fit_model(warped_rules, tilted_tr, rng=rng, base_model=model)
                    cur_warped_obj = _warped_obj_kraft(warped_m)
                    recruited_ids: List[str] = []

                    for prop in scored_props[: run_cfg.top_k_emerge_test]:
                        if len(recruited_ids) >= sched.landscape_recruit_k:
                            break
                        r_cand = prop.add_rules[0]
                        if r_cand.rule_id in warped_ids:
                            continue
                        trial_rules = [r.clone() for r in warped_rules] + [r_cand.clone()]
                        trial_m = self.adapter.fit_model(trial_rules, tilted_tr, rng=rng, base_model=warped_m)
                        trial_obj = _warped_obj_kraft(trial_m)
                        if trial_obj < cur_warped_obj - 0.5:
                            warped_rules = trial_rules
                            warped_ids.add(r_cand.rule_id)
                            warped_m = trial_m
                            cur_warped_obj = trial_obj
                            recruited_ids.append(r_cand.rule_id)

                    if recruited_ids:
                        # Adiabatic unwarp + Sleep compression strictly on internal train split (zero val peeking!)
                        unwound_in = self.adapter.fit_model(warped_rules, tr_in_fit, rng=rng)
                        unwound_in, _comp_ev = run_compression_pass(
                            self.adapter, unwound_in, tr_in_fit, tr_in_val, cycle=cycle, rng=rng
                        )
                        surviving_rules = [r.clone() for r in unwound_in.get_rules()]
                        unwound_m = self.adapter.fit_model(surviving_rules, train_samples, rng=rng)
                        unwarped_mdl_after = unwound_m.total_mdl_bits(val_samples)
                        unwarped_nll_after = unwound_m.mean_nll_bits(val_samples)
                        delta_mdl = float(unwarped_mdl_0 - unwarped_mdl_after)
                        delta_nll = float(unwarped_nll_0 - unwarped_nll_after)
                        surviving_ids = [r.rule_id for r in unwound_m.get_rules()]
                        kraft_thresh = max(
                            run_cfg.selection_margin_bits,
                            kraft_warp_margin_bits(1, warp_excursion_idx, run_cfg.warp_kraft_alpha),
                        )
                        accepted_lw = bool(delta_mdl > kraft_thresh)
                        lw_event = {
                            "cycle": cycle,
                            "op": "warp_landscape_homotopy",
                            "warp": sched.warp,
                            "lambda_mdl": float(sched.landscape_lambda_mdl),
                            "beta_tilt": float(sched.landscape_beta_tilt),
                            "recruited_rule_ids": recruited_ids,
                            "surviving_rule_ids": surviving_ids,
                            "unwarped_delta_mdl_bits": delta_mdl,
                            "unwarped_delta_nll_bits": delta_nll,
                            "accepted": accepted_lw,
                            "warp_gate": "kraft",
                            "zero_val_peeking": True,
                            "kraft_threshold_bits": float(kraft_thresh),
                            "warp_excursion_idx": warp_excursion_idx,
                        }
                        warp_events.append(lw_event)
                        if accepted_lw:
                            model = unwound_m
                            added_this_cycle += max(1, len(recruited_ids))
                            lifecycle_counts["warp_landscape"] = lifecycle_counts.get("warp_landscape", 0) + 1
                            accepted_ops.append({
                                "op": "warp_landscape",
                                "rule_id": ",".join(recruited_ids),
                                "description": (
                                    f"Landscape warp[kraft] (λ={sched.landscape_lambda_mdl:.2f}, β={sched.landscape_beta_tilt:.2f}) "
                                    f"recruited {recruited_ids} -> unwound ΔMDL={delta_mdl:+.1f}b (thr={kraft_thresh:.1f}b)"
                                ),
                                "delta_mdl_bits": delta_mdl,
                            })
                else:
                    # Default fixed-margin landscape warp (bit-for-bit preserved!)
                    # Tilt both training and validation empirical measures by critic residual magnitude
                    r_tr = np.abs(np.asarray(bundle.logits_real, dtype=np.float64))
                    r_va = np.abs(np.asarray(disc.predict_logits(X_real_val), dtype=np.float64))
                    r_scale = max(float(np.std(r_tr)), 1e-6)
                    z_tr = np.clip(r_tr / r_scale, 0.0, 3.0)
                    z_va = np.clip(r_va / r_scale, 0.0, 3.0)
                    q_tr = np.exp(sched.landscape_beta_tilt * z_tr)
                    q_tr /= float(np.sum(q_tr))
                    q_va = np.exp(sched.landscape_beta_tilt * z_va)
                    q_va /= float(np.sum(q_va))

                    # Resample tilted training set from q_tr so rare/epistatic tail dominates curvature
                    tilted_idx = rng.choice(len(train_samples), size=len(train_samples), replace=True, p=q_tr)
                    tilted_tr = [train_samples[int(ix)] for ix in tilted_idx]

                    def _warped_obj(m_cand: GenerativeModel) -> float:
                        nll_v = np.asarray(m_cand.log_prob_bits(val_samples), dtype=np.float64)
                        return float(sched.landscape_lambda_mdl * m_cand.model_bits() + len(val_samples) * float(np.sum(q_va * nll_v)))

                    # Recruit candidate rules downhill in the warped (lambda, q_beta) landscape!
                    warped_rules = [r.clone() for r in model.get_rules()]
                    warped_ids = {r.rule_id for r in warped_rules}
                    warped_m = self.adapter.fit_model(warped_rules, tilted_tr, rng=rng, base_model=model)
                    cur_warped_obj = _warped_obj(warped_m)
                    recruited_ids: List[str] = []

                    for prop in scored_props[: run_cfg.top_k_emerge_test]:
                        if len(recruited_ids) >= sched.landscape_recruit_k:
                            break
                        r_cand = prop.add_rules[0]
                        if r_cand.rule_id in warped_ids:
                            continue
                        trial_rules = [r.clone() for r in warped_rules] + [r_cand.clone()]
                        trial_m = self.adapter.fit_model(trial_rules, tilted_tr, rng=rng, base_model=warped_m)
                        trial_obj = _warped_obj(trial_m)
                        if trial_obj < cur_warped_obj - 0.5:
                            warped_rules = trial_rules
                            warped_ids.add(r_cand.rule_id)
                            warped_m = trial_m
                            cur_warped_obj = trial_obj
                            recruited_ids.append(r_cand.rule_id)

                    if recruited_ids:
                        # ADIABATIC UNWARP (beta -> 0, lambda -> 1.0): refit at exact natural frequencies on UNWARPED train_samples
                        # and run downward Sleep compression at full lambda=1.0 on UNWARPED val_samples!
                        unwound_m = self.adapter.fit_model(warped_rules, train_samples, rng=rng)
                        unwound_m, _comp_ev = run_compression_pass(
                            self.adapter, unwound_m, train_samples, val_samples, cycle=cycle, rng=rng
                        )
                        unwarped_mdl_after = unwound_m.total_mdl_bits(val_samples)
                        unwarped_nll_after = unwound_m.mean_nll_bits(val_samples)
                        delta_mdl = float(unwarped_mdl_0 - unwarped_mdl_after)
                        delta_nll = float(unwarped_nll_0 - unwarped_nll_after)
                        surviving_ids = [r.rule_id for r in unwound_m.get_rules()]
                        # Sacred Predictive Gate: accept ONLY on true unwarped held-out predictive improvement!
                        accepted_lw = bool(delta_mdl > run_cfg.selection_margin_bits)
                        lw_event = {
                            "cycle": cycle,
                            "op": "warp_landscape_homotopy",
                            "warp": sched.warp,
                            "lambda_mdl": float(sched.landscape_lambda_mdl),
                            "beta_tilt": float(sched.landscape_beta_tilt),
                            "recruited_rule_ids": recruited_ids,
                            "surviving_rule_ids": surviving_ids,
                            "unwarped_delta_mdl_bits": delta_mdl,
                            "unwarped_delta_nll_bits": delta_nll,
                            "accepted": accepted_lw,
                        }
                        warp_events.append(lw_event)
                        if accepted_lw:
                            model = unwound_m
                            added_this_cycle += max(1, len(recruited_ids))
                            lifecycle_counts["warp_landscape"] = lifecycle_counts.get("warp_landscape", 0) + 1
                            accepted_ops.append({
                                "op": "warp_landscape",
                                "rule_id": ",".join(recruited_ids),
                                "description": (
                                    f"Landscape warp (λ={sched.landscape_lambda_mdl:.2f}, β={sched.landscape_beta_tilt:.2f}) "
                                    f"recruited {recruited_ids} -> unwound ΔMDL={delta_mdl:+.1f}b"
                                ),
                                "delta_mdl_bits": delta_mdl,
                            })

            # 6c. FRAGMENT / SPECIALISE rules with bimodal discriminator residuals
            if run_cfg.enable_fragment and model.get_rules():
                bimodal = detect_bimodal_rules(self.adapter, model.get_rules(), train_samples, bundle)
                for rule_b, _bscore in bimodal[:6]:
                    frag_props = self.adapter.propose_fragment_candidates(
                        rule_b, train_samples, gen_tr, bundle.logits_real, bundle.logits_gen,
                        cycle=cycle, rng=rng,
                    )
                    for fprop in frag_props[:3]:
                        dec = evaluate_proposal_mdl_gate(
                            self.adapter, model, fprop, train_samples, val_samples,
                            rng=rng, selection_margin_bits=run_cfg.selection_margin_bits,
                        )
                        if dec.accepted and dec.new_model is not None:
                            model = dec.new_model
                            op_key = "specialise" if fprop.op == "specialise" else "fragment"
                            lifecycle_counts[op_key] += 1
                            accepted_ops.append({
                                "op": op_key,
                                "rule_id": ",".join(r.rule_id for r in fprop.add_rules),
                                "description": dec.description,
                                "delta_mdl_bits": dec.delta_mdl_bits,
                            })
                            break

            # 6d. Downward Compression / Refactoring pass (MERGE & DISAPPEAR)
            if run_cfg.enable_compression and len(model.get_rules()) >= 1:
                model, comp_events = run_compression_pass(
                    self.adapter, model, train_samples, val_samples, cycle=cycle, rng=rng,
                )
                for ce in comp_events:
                    lifecycle_counts[ce.op] = lifecycle_counts.get(ce.op, 0) + 1
                    accepted_ops.append({
                        "op": ce.op,
                        "rule_id": "",
                        "description": ce.description,
                        "delta_mdl_bits": ce.delta_mdl_bits,
                    })

            # Update version space
            if run_cfg.keep_version_space:
                best_mdl_now = model.total_mdl_bits(val_samples)
                vs_cands = [(best_mdl_now, model)] + [
                    (m.total_mdl_bits(val_samples), m) for m in version_space
                ] + tested_near_ties
                # Deduplicate by sorted rule IDs
                seen_keys = set()
                pruned_vs = []
                for mdl_v, mv in sorted(vs_cands, key=lambda t: t[0]):
                    key = tuple(sorted(r.rule_id for r in mv.get_rules()))
                    if key not in seen_keys and mdl_v <= best_mdl_now + run_cfg.version_space_tol_bits:
                        seen_keys.add(key)
                        pruned_vs.append(mv)
                version_space = pruned_vs[:6]

            # Hook C: Soft-prior automatic relaxation on stall (self-healing back to blind default!)
            prior_relaxed = False
            if not accepted_ops and disc.val_auc > run_cfg.disc_stop_auc_thresh and prior_ctrl.active:
                prior_relaxed = prior_ctrl.relax_on_stall(cycle=cycle, disc_val_auc=disc.val_auc)

            wall_c = time.perf_counter() - tc0
            val_nll_after = model.mean_nll_bits(val_samples)
            val_mdl_after = model.total_mdl_bits(val_samples)
            rec = CycleRecord(
                cycle=cycle,
                disc_name=disc.name,
                disc_level=disc.level,
                disc_val_auc=disc.val_auc,
                disc_val_acc=disc.val_acc,
                disc_val_brier=disc.val_brier,
                disc_neg_ctrl_auc=disc.neg_ctrl_auc,
                historical_max_auc=hist_max_auc,
                escalated_to=escalated_to,
                n_candidates_proposed=len(scored_props),
                accepted_ops=accepted_ops,
                n_rules_after=len(model.get_rules()),
                model_bits_after=model.model_bits(),
                val_nll_bits_after=val_nll_after,
                val_mdl_bits_after=val_mdl_after,
                wall_seconds=wall_c,
                rules_snapshot=[r.to_dict() for r in model.get_rules()],
                prior_strength_after=(prior_ctrl.active_strength if resolved_prior is not None else None),
                prior_relaxed=prior_relaxed,
                per_adversary_auc=(dict(disc.per_adversary_auc) if isinstance(disc, EnsembleDiscriminator) else None),
            )
            history.append(rec)

            if run_cfg.verbose:
                ops_str = "; ".join(a["op"] for a in accepted_ops) if accepted_ops else "none"
                esc_str = f" [ESCALATED->{escalated_to}]" if escalated_to else ""
                rel_str = f" [PRIOR_RELAXED->{prior_ctrl.active_strength:.2f}]" if prior_relaxed else ""
                print(
                    f"[ASE:{self.adapter.name}] Cycle {cycle}/{run_cfg.max_cycles} | "
                    f"{disc.name} val_AUC={disc.val_auc:.3f} (nc={disc.neg_ctrl_auc:.3f}){esc_str}{rel_str} | "
                    f"ops=[{ops_str}] | rules={rec.n_rules_after} L(M)={rec.model_bits_after:.1f}b "
                    f"val_NLL={val_nll_after:.3f}b MDL={val_mdl_after:.1f}b ({wall_c:.1f}s)",
                    flush=True,
                )

            # Stopping criteria: only stop if BOTH no edits accepted AND (disc near chance at max level OR 2 consecutive empty cycles without prior relaxation)
            if not accepted_ops and not prior_relaxed:
                if disc.val_auc <= run_cfg.disc_stop_auc_thresh and (not run_cfg.enable_escalation or disc_level >= max_lvl):
                    stop_reason = "adversary_emptied_at_max_level"
                    break
                if disc_level < max_lvl and run_cfg.enable_escalation:
                    disc_level += 1  # force stronger discriminator next round!
                elif len(history) >= 2 and not history[-2].accepted_ops:
                    stop_reason = "no_mdl_improving_edits_remaining"
                    break

        # Under warp_gate='kraft', enforce anytime Kraft improvement after destructive Warp-11 shatter
        # (rollback to pre_warp_checkpoint if rebuilt basin fails to beat checkpoint by Kraft margin!)
        if shattered_once and pre_warp_checkpoint is not None and run_cfg.warp_gate == "kraft":
            cp_mdl = pre_warp_checkpoint.total_mdl_bits(val_samples)
            cur_mdl = model.total_mdl_bits(val_samples)
            shatter_gain = float(cp_mdl - cur_mdl)
            warp_excursion_idx += 1
            shatter_thr = kraft_warp_margin_bits(1, warp_excursion_idx, run_cfg.warp_kraft_alpha)
            if shatter_gain <= shatter_thr:
                model = pre_warp_checkpoint
                warp_events.append({
                    "op": "warp11_kraft_rollback",
                    "shatter_delta_mdl_bits": shatter_gain,
                    "kraft_threshold_bits": float(shatter_thr),
                    "warp_excursion_idx": warp_excursion_idx,
                })

        # Always preserve pre_warp_checkpoint inside version_space for Warp-11 rollback audit!
        if pre_warp_checkpoint is not None:
            cp_key = tuple(sorted(r.rule_id for r in pre_warp_checkpoint.get_rules()))
            if all(tuple(sorted(r.rule_id for r in m.get_rules())) != cp_key for m in version_space):
                version_space.append(pre_warp_checkpoint)

        return ASEResult(
            final_model=model,
            initial_model=init_model,
            history=history,
            version_space=version_space,
            total_wall_seconds=time.perf_counter() - t0_all,
            stop_reason=stop_reason,
            lifecycle_counts=lifecycle_counts,
            prior_relaxation_events=prior_ctrl.relaxation_events,
            warp_events=warp_events,
            pre_warp_checkpoint=pre_warp_checkpoint,
        )


# ==============================================================================
# ACTIVE INTERVENTION / OBSERVATIONAL EQUIVALENCE EIG SELECTOR
# ==============================================================================
def select_most_informative_intervention(
    competing_models: Sequence[GenerativeModel],
    candidate_interventions: Sequence[Dict[str, Any]],
    conditional_outcome_fn: Callable[[GenerativeModel, Dict[str, Any]], np.ndarray],
    model_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Identify structural uncertainty across observationally equivalent models and
    select the intervention maximizing Expected Information Gain (JSD across models):

        EIG(int) = H(sum_h w_h P_h(Y | do(int))) - sum_h w_h H(P_h(Y | do(int)))
    """
    H = len(competing_models)
    if H <= 1 or not candidate_interventions:
        return {
            "n_competing_models": H,
            "uncertain": False,
            "best_intervention": None,
            "best_eig_bits": 0.0,
            "ranked_interventions": [],
        }

    w = np.ones(H, dtype=np.float64) / float(H) if model_weights is None else np.asarray(model_weights, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-12)

    def _entropy_bits(p: np.ndarray) -> float:
        pc = np.clip(p, 1e-12, 1.0)
        pc = pc / np.sum(pc)
        return float(-np.sum(pc * np.log2(pc)))

    scored = []
    for iv in candidate_interventions:
        dists = [np.asarray(conditional_outcome_fn(m, iv), dtype=np.float64) for m in competing_models]
        dists = [d / max(float(np.sum(d)), 1e-12) for d in dists]
        mix = sum(w[h] * dists[h] for h in range(H))
        eig = max(0.0, _entropy_bits(mix) - sum(w[h] * _entropy_bits(dists[h]) for h in range(H)))
        scored.append({
            "intervention": iv,
            "eig_bits": float(eig),
            "model_predictions": [d.tolist() for d in dists],
        })
    scored.sort(key=lambda x: x["eig_bits"], reverse=True)
    best = scored[0]
    return {
        "n_competing_models": H,
        "uncertain": bool(best["eig_bits"] > 1e-3),
        "best_intervention": best["intervention"],
        "best_eig_bits": float(best["eig_bits"]),
        "ranked_interventions": scored[:10],
    }
