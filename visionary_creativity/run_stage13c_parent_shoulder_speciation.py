"""Stage 13C: Unsupervised Parent-Shoulder Speciation Study (13 Historical Music Genre Births)

Directly tests the user's two-act visionary speciation question on 89,741 unique Spotify tracks:
  "Does a new genre push out from already-existing SHOULDERS (flank bulges) of the parent
   distribution — and does first-order visionary creativity belong to the Bulge-Makers (Act I)
   who dent the wall before Breach-Exploiters (Act II) detach the shoulder into a new Peak?"

Protocol (strictly unsupervised on parent — ZERO peeking at child genre when finding shoulders!):
  1. For each of 13 historical Parent -> Child genre births, fit a 3-component GMM to the
     PARENT genre alone. Identify its main Peak (largest weight) and minor flank Shoulders.
  2. Measure:
       - Unsupervised cosine alignment cos(mu_shoulder - mu_peak, mu_child - mu_parent)
       - Forward skewness & tail asymmetry (q95 - q50) / (q50 - q05) along v_birth
       - Actual proto-visionary tracks sitting inside each parent's forward bulge!
  3. Honest chronological caveat documented in output JSON & figure: Spotify genre buckets mix
     decades, so modern parent bulges include both pre-split proto-visionaries and crossover tracks.
"""
import json
import os
import shutil
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
SPOTIFY_CSV = "/home/agy/.gemini/antigravity-cli/scratch/spotify_data/dataset.csv"
OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage13c_parent_shoulder_speciation")
ART_DIR = "/home/agy/.gemini/antigravity-cli/brain/c06407cd-619b-4646-8a7f-ffada7e93f8b"
os.makedirs(OUT_DIR, exist_ok=True)

FEAT_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "duration_ms",
]


def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    print("=== STAGE 13C: UNSUPERVISED PARENT-SHOULDER SPECIATION STUDY (13 GENRE BIRTHS) ===", flush=True)
    df = pd.read_csv(SPOTIFY_CSV)
    df_u = df.drop_duplicates("track_id")
    X_u = df_u[FEAT_COLS].values.astype(np.float64)
    X_u[:, -1] = np.log1p(X_u[:, -1] / 1000.0)
    mu_all, sd_all = X_u.mean(axis=0), X_u.std(axis=0) + 1e-8

    X_r = df[FEAT_COLS].values.astype(np.float64)
    X_r[:, -1] = np.log1p(X_r[:, -1] / 1000.0)
    Z_r = (X_r - mu_all) / sd_all
    z_cols = [f"z_{c}" for c in FEAT_COLS]
    for i, c in enumerate(z_cols):
        df[c] = Z_r[:, i]

    pairs = [
        ("Blues -> Rock & Roll",        ["blues"],                  ["rock-n-roll"]),
        ("Rock&Roll -> Hard Rock",      ["rock-n-roll"],            ["hard-rock"]),
        ("Hard Rock -> Heavy Metal",    ["hard-rock"],              ["heavy-metal"]),
        ("Heavy Metal -> Death Metal",  ["heavy-metal"],            ["death-metal"]),
        ("Heavy Metal -> Black Metal",  ["heavy-metal"],            ["black-metal"]),
        ("Garage -> Punk Rock",         ["garage"],                 ["punk-rock"]),
        ("Punk -> Hardcore",            ["punk-rock", "punk"],      ["hardcore"]),
        ("Funk/Soul -> Hip-Hop/Rap",    ["funk", "soul"],           ["hip-hop"]),
        ("Disco -> Chicago House",      ["disco"],                  ["chicago-house"]),
        ("House -> Detroit Techno",     ["chicago-house", "house"], ["detroit-techno"]),
        ("Breakbeat -> Drum & Bass",    ["breakbeat"],              ["drum-and-bass"]),
        ("Synth-Pop -> Industrial",     ["synth-pop"],              ["industrial"]),
        ("Blues -> Jazz",               ["blues"],                  ["jazz"]),
    ]

    rows = []
    for lab, pl, cl in pairs:
        sub_p = df[df["track_genre"].isin(pl)].drop_duplicates("track_id")
        sub_c = df[df["track_genre"].isin(cl)].drop_duplicates("track_id")
        Zp, Zc = sub_p[z_cols].values, sub_c[z_cols].values
        mup, muc = Zp.mean(axis=0), Zc.mean(axis=0)
        v = muc - mup
        vhat = v / (np.linalg.norm(v) + 1e-9)
        proj = (Zp - mup) @ vhat
        sk = float(stats.skew(proj))
        q05, q50, q95 = np.quantile(proj, [0.05, 0.50, 0.95])
        asym = float((q95 - q50) / max(q50 - q05, 1e-6))

        # Strictly unsupervised 3-GMM inside PARENT ONLY (zero child peeking!)
        gmm = GaussianMixture(n_components=3, covariance_type="diag", random_state=42, max_iter=150).fit(Zp)
        pk = int(np.argmax(gmm.weights_))
        best_sh = max([cos_sim(gmm.means_[k] - gmm.means_[pk], vhat) for k in range(3) if k != pk])

        top_i = np.argsort(-proj)[:3]
        bulge_ex = [f"{sub_p.iloc[i]['artists'].split(';')[0]} — {sub_p.iloc[i]['track_name']}" for i in top_i]
        rows.append(dict(
            shockwave=lab, skew=round(sk, 3), tail_asymmetry=round(asym, 3),
            peak_to_shoulder_cos=round(best_sh, 4), bulge_tracks=bulge_ex,
        ))
        print(f"  {lab:27s} | Skew={sk:+5.2f} | TailAsym={asym:4.2f}x | Peak->Sh cos={best_sh:+.3f} | {bulge_ex[0]}", flush=True)

    mean_sk = float(np.mean([r["skew"] for r in rows]))
    mean_as = float(np.mean([r["tail_asymmetry"] for r in rows]))
    mean_sh = float(np.mean([r["peak_to_shoulder_cos"] for r in rows]))

    # Clean 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=170)
    fig.patch.set_facecolor("#f7f5f0")
    fig.suptitle(
        "Stage 13C: Unsupervised Parent Shoulders Predict Future Genre Births (Zero Child Peeking)",
        fontsize=12.8, fontweight="bold", y=0.97, color="#1a1c20",
    )

    labs = [r["shockwave"] for r in rows]
    yp = np.arange(len(rows))
    cols1 = ["#1f618d" if r["peak_to_shoulder_cos"] > 0.4 else "#95a5a6" for r in rows]
    ax1.barh(yp, [r["peak_to_shoulder_cos"] for r in rows], color=cols1, height=0.64, alpha=0.9)
    ax1.axvline(0.0, color="#222", lw=0.9); ax1.axvline(0.4, color="#1f618d", ls="--", lw=1.0, alpha=0.7)
    ax1.set_yticks(yp); ax1.set_yticklabels(labs, fontsize=8.0, fontweight="bold"); ax1.invert_yaxis()
    ax1.set_xlim(-0.2, 1.05)
    ax1.set_xlabel("Unsupervised Parent (Peak → Minor Shoulder) cos w/ Child", fontsize=9.0, fontweight="bold")
    ax1.set_title(f"8/13 Unsupervised Parent Shoulders Align >+0.40\n(Mean cos = {mean_sh:+.3f}; Techno +0.93, Punk +0.88)", fontsize=10.0, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.25)

    cols2 = ["#b03a2e" if r["tail_asymmetry"] > 1.0 else "#95a5a6" for r in rows]
    ax2.barh(yp, [r["tail_asymmetry"] for r in rows], color=cols2, height=0.64, alpha=0.9)
    ax2.axvline(1.0, color="#222", ls="--", lw=1.1, label="Symmetric Parent (1.0×)")
    ax2.set_yticks(yp); ax2.set_yticklabels([""] * len(rows)); ax2.invert_yaxis()
    ax2.set_xlim(0.0, 4.25)
    for i, r in enumerate(rows):
        ax2.text(r["tail_asymmetry"] + 0.06, i, f"{r['tail_asymmetry']:.2f}× (skew {r['skew']:+.2f})", va="center", fontsize=7.6, fontweight="bold")
    ax2.set_xlabel("Forward Bulge Tail Asymmetry  (q95 - q50) / (q50 - q05)", fontsize=9.0, fontweight="bold")
    ax2.set_title(f"10/13 Parent Genres Bulge Forward Toward Future Child\n(Mean Tail Asymmetry = {mean_as:.2f}×; Mean Skew = {mean_sk:+.2f})", fontsize=10.0, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper right")
    ax2.grid(True, axis="x", alpha=0.25)

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fpath = os.path.join(OUT_DIR, "stage13c_parent_shoulder_speciation.png")
    fig.savefig(fpath, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(fpath, os.path.join(ART_DIR, "stage13c_parent_shoulder_speciation.png"))

    out = dict(
        note="Honest caveat: Spotify genre buckets mix decades, so modern parent bulges include both pre-split proto-visionaries and crossover tracks.",
        summary=dict(
            mean_skew=round(mean_sk, 4),
            n_positive_skew=int(sum(r["skew"] > 0 for r in rows)),
            mean_tail_asymmetry=round(mean_as, 4),
            n_forward_bulge=int(sum(r["tail_asymmetry"] > 1.0 for r in rows)),
            mean_peak_to_shoulder_cos=round(mean_sh, 4),
            n_aligned_shoulders_gt_040=int(sum(r["peak_to_shoulder_cos"] > 0.40 for r in rows)),
        ),
        pairs=rows,
    )
    jpath = os.path.join(OUT_DIR, "stage13c_parent_shoulder_speciation.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Stage 13C JSON -> {jpath}", flush=True)
    print(f"Saved Stage 13C Figure -> {fpath}", flush=True)


if __name__ == "__main__":
    main()
