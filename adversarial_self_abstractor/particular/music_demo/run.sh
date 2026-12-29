#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

bash proofs/verify_lean.sh
python3 common.py
python3 exp1_feature_lattice.py
python3 exp2_motif_dictionary.py
python3 exp3_relations_ambiguity.py
python3 exp4_spring_collapse.py
python3 exp5a_lattice_wormholes.py
python3 exp5b_compositional_dictionary_wormhole.py
python3 exp5c_gapped_kmer_wormhole.py
python3 exp6_music_ur_autoseed_dyadic.py
python3 exp7a_music_layer_cake.py
python3 exp7b_vision_layer_cake_cmi.py
python3 exp8_music_full_floor_layer_cake.py
python3 exp_feature_keeper_cases.py
python3 exp_auto_abstraction_gate.py
python3 make_figures.py
python3 make_wormhole_figure.py
python3 make_exp6_figure.py
python3 make_exp7_figure.py
echo "All music_demo experiments and figures reproduced successfully."
