# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Section 4 of the report (KL=0 config vs verl #8403), from the j25.json / j100.json files in kl0/repro/data.

verl's numbers are public: https://github.com/verl-project/verl/pull/8403 (PR description, 25-step DeepSeek-V4.1 LoRA
run on 8 x GB200): whole-step mean 315.60 s over the 25 steps (evaluation not inside the step timer) and 37,951,531
response tokens over the 25 steps, i.e. 1,518,061 per step and 1,518,061 / 315.6 / 8 = 601.3 response tokens/s/card;
validation accuracy (mean@8 over its own 128 held-out prompts) 504 / 1024 = 49.22% at step 0 and 705 / 1024 = 68.85%
at step 25.

Ours, verl's convention: mean over steps 1-25 of timing_s/step minus that step's evaluation time (j25.py's
verl_convention_mean_s); response tokens/s/card = sum of response tokens / (8 x sum of step time excl. eval), steps 1-25.

  python3 -I verl_compare.py [data dir]
"""

import json
import statistics as st
import sys
from pathlib import Path

VERL_S = 315.6
VERL_RESP_TOKENS_25 = 37_951_531
VERL_VAL = (504 / 1024, 705 / 1024)
D = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent.parent / "data"
)


def resp_tps(steps):
    return sum(x["valid"] for x in steps) / (
        8 * sum(x["step_excl_eval_s"] for x in steps)
    )


def main():
    verl_tps = VERL_RESP_TOKENS_25 / 25 / VERL_S / 8
    k = [
        json.loads((D / "run25" / f"k25-{i}" / "j25.json").read_text())
        for i in (1, 2, 3)
    ]
    means = [r["summary"]["verl_convention_mean_s"] for r in k]
    tps = [resp_tps(r["steps"]) for r in k]
    for r, m, t in zip(k, means, tps):
        print(
            f"{r['run']}: {m:.2f} s/step (verl convention), x{VERL_S / m:.3f} vs verl; response tok/s/card {t:.1f}"
        )
    m = st.mean(means)
    print(
        f"KL=0 25-step runs (n=3): {m:.1f} s/step, range {min(means):.1f}-{max(means):.1f}; verl {VERL_S} s -> x{VERL_S / m:.2f}"
    )
    print(
        f"response tok/s/card: ours {st.mean(tps):.1f} vs verl {verl_tps:.1f} -> x{st.mean(tps) / verl_tps:.2f}"
    )
    r = json.loads((D / "run100" / "k100-1" / "j100.json").read_text())
    s25 = r["steps"][:25]
    m100 = st.mean(x["step_excl_eval_s"] for x in s25)
    print(
        f"first 25 steps of the 100-step run {r['run']}: {m100:.2f} s/step -> x{VERL_S / m100:.2f} vs verl; "
        f"response tokens/step {st.mean(x['valid'] for x in s25):.0f} (verl {VERL_RESP_TOKENS_25 / 25:.0f})"
    )
    print(
        f"verl validation {100 * VERL_VAL[0]:.2f}% -> {100 * VERL_VAL[1]:.2f}% (+{100 * (VERL_VAL[1] - VERL_VAL[0]):.2f} points)"
    )


if __name__ == "__main__":
    main()
