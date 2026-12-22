2026-12-22 Codex effort unspecified
feature-keeping 6c9cd884f362913016da579abe03892542cb9a6c through 2cec73f158a1199fbdb8d13694b7905e8b6754f8

OK, but we need to rework the benchmark. we need rare but high effect size features also, these are more important than common but weakly affecting. Both should exist, and scale roughly like power law. You can look at the feature-kept and raw Sahu and yeast DREAM for guidance. We probably should add those also into the benchmark. What do you think?

OK lets revise. also clearly state on the feature keeping branch that the point is to generate ground truth that as far as possible resembles actual raw data (but is now ground truth), or actual raw data placed on cleaner background. Maybe even on readme briefly, as people do not seem to get the point of the feature keep approach

confused now, please clarify that synthetic data is simple and ground truth is known, experimental data is the objective, but no ground truth. feature kept is the intermediate, where the ground truth is known and the distribution closely follows the real data, with the possibility of changing the background model

use "ground truth" it is the name of it