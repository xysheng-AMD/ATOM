# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Uninterrupted controls of the collapse study's T and F arms (report section 6): TPLAIN = the T arm (token-level IS,
cap 2) and FPLAIN = the F arm (PPO ratio pinned to 1), each run from step 0 to 100 without a resume, classified with the
rules the resumed runs were judged with (rep_tf.py, imported: its classify on the measured entropy for T, classify_f_proxy
on the entropy proxy for F). The report part of the pinned judge, unchanged in logic; its other variants (mechanism arms
not in the report), the joint reading, the first-3-steps switch gate and the self-test (which needs reference runs not in
this repository) are left out. Paths read kl0/repro/data/collapse; run names are the anonymized ones there.

  python3 -I rep_tm.py report <log> <tplain|fplain> <name>     one run: GATE / VALID / ENT / CLASS / VS_RESUMED / TIME / N3 /
                                                              VAL / TRACE / SAY lines

Gates (all must hold for VALID): G0 the variant passed the config-load check (data/collapse/cfgcheck-*.out); G1 steps 1..100
from one uninterrupted segment; G2 evaluations at 0, 10 .. 100 with n=1024; G3 lr 3e-5; G4 prompt statistics equal s100-1's
every step; G5 T: IS active (0 < rollout_is_mean <= 2) and pg_clipfrac > 0; F: ratio 1 (ppo_kl = 0 and pg_clipfrac = 0) and
no IS; a finite entropy every step except F (F skips the old-policy pass and logs no entropy); G6 mismatch metrics every
step; G7 last segment exit=0. VS_RESUMED (report only) puts the resumed runs' windows next to the uninterrupted one. READ-TMECH (READ §n), READ-T100,
READ-N2 and RESULT-final named in comments and output are the pre-registered reading notes and the study's summary (not in
this repository); their rules are the code here and in rep_tf.py."""
import math, re, statistics as st, sys
sys.dont_write_bytecode = True   # importing rep_tf.py must not write a .pyc
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent / "data" / "collapse"

STEPS = {"c10": 70, "low": 70, "noclip": 70, "sym": 70, "lr": 100, "c12": 70, "tplain": 100, "fplain": 100}
ARM = {"c10": "TC10", "low": "TLOW", "noclip": "TNOCLIP", "sym": "TSYM", "lr": "TLR", "c12": "TC12", "tplain": "TPLAIN", "fplain": "FPLAIN"}
PLAIN = ("tplain", "fplain")
_rt = None


def rt():
    """rep_tf.py, imported read-only for the control arms' READ-T100 / READ-N2 rules."""
    global _rt
    if _rt is None:
        import importlib.util
        sp = importlib.util.spec_from_file_location("rep_tf", HERE / "rep_tf.py"); _rt = importlib.util.module_from_spec(sp); sp.loader.exec_module(_rt)
    return _rt
LR = {"lr": 1.5e-05}
LR0 = 3e-05
CFGOUT = D                                # G0: data/collapse/cfgcheck-*.out
W70 = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70)]
W100 = W70 + [(71, 80), (81, 90), (91, 100)]
ENTK = ("actor/entropy", "entropy")
SYM_TOKEN = "algorithm.dapo.clip_ratio_high=0.2"


# ---------------------------------------------------------------- parsing (cmpc.parse + segment of each step, driver, trace)
def parse(text):
    segs, steps, sseg, evals, tb, drv, trc = [], {}, {}, {}, 0, [], []
    for ln in text.splitlines():
        if ln.startswith("## SEGMENT "):
            p = ln.split()
            segs.append(dict(name=p[2], exit=p[3] if len(p) > 3 else "exit=none"))
            continue
        if ln.startswith("## DRIVER "):
            drv.append((len(segs) - 1, ln[len("## DRIVER "):]))
            continue
        if ln.startswith("## TRACE "):
            p = ln.split()
            trc.append((p[2], int(p[3]) if len(p) > 3 and p[3].isdigit() else None))
            continue
        if ln.startswith("## ") or ln.startswith("DISTURBED_TOTAL "):
            continue
        if not segs:
            segs.append(dict(name="?", exit="exit=none"))
        if "trainer.callbacks: step=" in ln:
            kv = {}
            for tok in ln.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        kv[k] = float(v)
                    except ValueError:
                        pass
            if "step" in kv:
                steps[int(kv["step"])] = kv
                sseg[int(kv["step"])] = len(segs) - 1
        elif "[eval] step=" in ln:
            m = re.search(r"\[eval\] step=(\d+) acc=([0-9.]+).* n=(\d+)", ln)
            if m:
                evals[int(m.group(1))] = (float(m.group(2)), int(m.group(3)))
        if "Traceback" in ln or "] ERROR" in ln:
            tb += 1
    return dict(segs=segs, steps=steps, sseg=sseg, evals=evals, tb=tb, drv=drv, trc=trc)


def load(*paths):
    d = dict(segs=[], steps={}, sseg={}, evals={}, tb=0, drv=[], trc=[])
    for p in paths:
        x = parse(open(p, errors="replace").read())
        o = len(d["segs"])
        d["steps"].update(x["steps"]); d["sseg"].update({s: i + o for s, i in x["sseg"].items()})
        d["evals"].update(x["evals"]); d["segs"] += x["segs"]; d["tb"] += x["tb"]
        d["drv"] += [(i + o, t) for i, t in x["drv"]]; d["trc"] += x["trc"]
    return d


def ent_of(kv):
    for k in ENTK:
        if k in kv:
            return kv[k]
    return None


def ser(d, key):
    return {s: v[key] for s, v in d["steps"].items() if key in v}


def ent(d):
    return {s: e for s, e in ((s, ent_of(kv)) for s, kv in d["steps"].items()) if e is not None and math.isfinite(e)}


def wmean(x, lo, hi, f=st.mean, full=False):
    v = [x[s] for s in range(lo, hi + 1) if s in x]
    if full and len(v) < hi - lo + 1:
        return None
    return f(v) if v else None


def slope(x, lo, hi):
    pts = [(s, x[s]) for s in range(lo, hi + 1) if s in x]
    if len(pts) < hi - lo + 1:
        return None
    mx = st.mean(a for a, _ in pts); my = st.mean(b for _, b in pts)
    return sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)


def r6(v):
    return None if v is None else round(v, 6)

# ---------------------------------------------------------------- gates (READ §1)
def s100_prompts():
    d = load(D / "s100-1.log")
    return {s: tuple(kv.get(f"prompt_length/{k}") for k in ("mean", "max", "min")) for s, kv in d["steps"].items()}


def every(stp, f):
    return sorted(s for s, kv in stp.items() if not f(kv))


def g0(var, files=None):
    """READ §1 G0: the variant passed the kit's config-load DRY (dry/cfgcheck.py) in every dry/cfgcheck-*.out present."""
    files = sorted(CFGOUT.glob("cfgcheck-*.out")) if files is None else files
    if not files:
        return "G0 no dry/cfgcheck-*.out (config-load DRY not run)"
    for f in files:
        t = open(f, errors="replace").read()
        if "CFGCHECK_SUMMARY" not in t or f"CFG_OK {var} loads" not in t or re.search(rf"^CFG_BAD {var} ", t, re.M):
            return f"G0 {Path(f).name}: {var} not loaded / asserted cleanly"
    return None


def gates(d, var, ref=None, cfg=None):
    ref = s100_prompts() if ref is None else ref
    n = STEPS[var]
    bad, notes, stp = [], [], d["steps"]
    x = g0(var, cfg)
    if x:
        bad.append(x)
    if sorted(stp) != list(range(1, n + 1)):
        ks = sorted(stp); bad.append(f"G1 steps {ks[:1]}..{ks[-1:]} n={len(ks)} != 1..{n}")
    sg = sorted(set(d["sseg"].values()))
    if len(sg) > 1 or any("/r" in d["segs"][i]["name"] for i in sg if i < len(d["segs"])):
        bad.append(f"G1 not one uninterrupted run: steps come from segments {[d['segs'][i]['name'] for i in sg if i < len(d['segs'])]}")
    ev = [g for g in range(0, n + 1, 10) if d["evals"].get(g, (0, 0))[1] != 1024]
    if ev:
        bad.append(f"G2 evaluations missing / n != 1024 at {ev}")
    lr = LR.get(var, LR0)
    x = every(stp, lambda kv: abs(kv.get("actor/lr", -1) - lr) <= 1e-12)
    if x:
        bad.append(f"G3 actor/lr != {lr:g} at {x[:5]}")
    x = sorted(s for s, kv in stp.items() if s in ref and tuple(kv.get(f"prompt_length/{k}") for k in ("mean", "max", "min")) != ref[s])
    if x:
        bad.append(f"G4 prompt set differs from s100-1 at {x[:5]}")
    g = lambda k, dflt=None: (lambda kv: kv.get(k, dflt))
    ism, imax, imin = g("rollout_corr/rollout_is_mean", -1), g("rollout_corr/rollout_is_max"), g("rollout_corr/rollout_is_min")
    oob, cf, pk = g("rollout_corr/rollout_is_oob_ratio"), g("pg_clipfrac"), g("actor/ppo_kl", 0)

    def need(name, f):
        x = every(stp, f)
        if x:
            bad.append(f"G5 {name} fails at {x[:5]}{' (n=' + str(len(x)) + ')' if len(x) > 5 else ''}")

    def atleast(name, f, k=35):
        c = sum(1 for kv in stp.values() if f(kv))
        if c < k:
            bad.append(f"G5 {name} on {c} steps < {k}")
    cfpos = lambda kv: cf(kv) is not None and cf(kv) > 0
    if var == "c10":
        need("0 < rollout_is_mean <= 10", lambda kv: 0 < ism(kv) <= 10)
        need("rollout_is_max <= 10", lambda kv: imax(kv) is not None and imax(kv) <= 10)
        atleast("rollout_is_max > 2", lambda kv: imax(kv) is not None and imax(kv) > 2)
        need("pg_clipfrac > 0", cfpos)
    elif var == "low":
        need("rollout_corr/rollout_is_oob_ratio present", lambda kv: oob(kv) is not None)
        need("rollout_is_max <= 10", lambda kv: imax(kv) is not None and imax(kv) <= 10)
        atleast("oob_ratio > 0 and rollout_is_min = 0", lambda kv: (oob(kv) or 0) > 0 and imin(kv) == 0)
        atleast("rollout_is_max > 2", lambda kv: imax(kv) is not None and imax(kv) > 2)
        need("pg_clipfrac > 0", cfpos)
    elif var == "c12":
        need("rollout_is_max <= 1.2", lambda kv: imax(kv) is not None and imax(kv) <= 1.2)
        need("0 < rollout_is_mean <= 1.2", lambda kv: 0 < ism(kv) <= 1.2)
        need("pg_clipfrac > 0", cfpos)
    elif var == "noclip":
        need("pg_clipfrac = 0", lambda kv: cf(kv) == 0)
        atleast("actor/ppo_kl != 0", lambda kv: pk(kv) != 0)
        need("0 < rollout_is_mean <= 2", lambda kv: 0 < ism(kv) <= 2)
    elif var in ("sym", "tplain"):
        need("0 < rollout_is_mean <= 2", lambda kv: 0 < ism(kv) <= 2)
        need("pg_clipfrac > 0", cfpos)
        if var == "sym":   # READ §1: the switch value is evidenced by G0 (review 低8); the driver line is a note
            notes.append("G5 sym: clip_ratio_high=0.2 由 G0 的配置加载断言作证；driver 行" + ("含 " + SYM_TOKEN if any(SYM_TOKEN in t for _, t in d["drv"]) else "缺 " + SYM_TOKEN))
    elif var == "fplain":
        need("ratio 1 (actor/ppo_kl = 0 and pg_clipfrac = 0)", lambda kv: kv.get("actor/ppo_kl", 1) == 0 and cf(kv) == 0)
        need("no IS (rollout_is_mean absent)", lambda kv: "rollout_corr/rollout_is_mean" not in kv)
    if var != "fplain":  # F skips the old pass, so it logs no entropy (READ §8 reads it through the proxy)
        need("finite actor/entropy", lambda kv: ent_of(kv) is not None and math.isfinite(ent_of(kv)))
    x = every(stp, lambda kv: "mismatch/k3_kl" in kv and kv.get("mismatch/frac_abs_gt_0.1", 0) > 0)
    if x:
        bad.append(f"G6 mismatch metrics missing at {x[:5]}")
    last = d["segs"][-1]["exit"] if d["segs"] else "exit=none"
    if last != "exit=0":
        bad.append(f"G7 last segment {last}")
    return bad, notes

# ---------------------------------------------------------------- wording (READ §3, §6)
def fmt(v, n=4):
    return "-" if v is None else f"{v:.{n}f}"


def sg6(v):
    return "-" if v is None else f"{v:+.6f}"


# ---------------------------------------------------------------- one run
def kv_window(d, key, lo, hi, f=st.mean):
    return wmean(ser(d, key), lo, hi, f)


RESREF = {"tplain": (("T1+x", "T1", "T1-cont"), ("T2+x", "T2", "T2-cont")),
          "fplain": (("F1+x", "F1", "F1-cont"), ("F2+y", "F2", "F2-cont2"))}


def say_plain(var, cls, rising, info):
    """READ §8 table."""
    if var == "tplain":
        if cls == "NO_COLLAPSE_100" and rising:
            return ("不中断时 T 到第 100 步同样不塌且熵上涨：T 的终判类不依赖续跑段（n=1）"
                    f" [E91-100 = {fmt(info['E'], 3)}、S81-100 = {sg6(info['S'])}，续跑段 1.136 / 1.786、+0.0130 / +0.0554；幅度只报不判]")
        if cls in ("NO_COLLAPSE_100", "DELAYED_100"):
            return "不中断时 T 不塌但没有上涨（或在下降）：“熵失稳上涨”可能依赖续跑段（推断，n=1）；RESULT-final 的 T 终判要加注"
        if cls in ("PARTIAL_100", "COLLAPSE_100"):
            return "不中断时 T 到第 100 步塌或近塌：T 的“不塌”依赖续跑段（推断，n=1）；RESULT-final 的 T 终判要加注"
    else:
        if cls == "COLLAPSE_100":
            return "不中断时 F 到第 100 步也塌：“至少一条塌”不依赖续跑段（n=1）"
        if cls == "PARTIAL_100":
            return "与 F2+y 同类：F 的“不一致”维持（n=1）"
        if cls == "NO_COLLAPSE_100":
            return "不中断时 F 到第 100 步不塌：F 的“至少一条塌”可能依赖续跑段（推断，n=1；代理未校准，在 F 状态偏高约 0.08）"
    return f"{ARM[var]} {cls}：READ §8 无此行，报数"


def report_plain(name, d, var, out=print, ref=None, cfg=None):
    """Control arms TPLAIN / FPLAIN (READ §8): gates, the rule RESULT-final used (rep_tf.py), the wording, the resumed segments
    next to it (report only), the timing_s/gen ratio and the 1-70 sample."""
    g, notes = gates(d, var, ref, cfg)
    out(f"GATE {name} " + ("ok" if not g else "; ".join(g)) + ("" if not notes else " | " + "; ".join(notes)))
    out(f"VALID {name} {'VALID' if not g else 'INVALID'} tracebacks/errors={d['tb']} segments={[s['name'] + ':' + s['exit'] for s in d['segs']]}")
    r = rt()
    e = ent(d) if var == "tplain" else r.ent(d, proxy=True)
    lab = "measured entropy" if var == "tplain" else "proxy entropy (READ-N2: PA + PB x frac_abs_gt_0.1, not calibrated)"
    out(f"ENT {name} ({lab}) " + " ".join(f"{a}-{b}:{fmt(wmean(e, a, b))}" for a, b in W100))
    if var == "tplain":
        cls, fl, E, S = r.classify(e)
        rising = bool({"RISING_S", "HIGH"} & set(fl))
        out(f"CLASS {name} {cls}{''.join(' ' + f for f in fl)}{' RISING' if rising else ''} E91-100={fmt(E, 6)} S81-100={sg6(S)} (READ §8: READ-T100 §2 via rep_tf.py classify; RISING = S >= +0.0025 or E > 0.45)"
            + ("" if not g else " (INVALID run: class reported, not read)"))
    else:
        cls, E, S, k3 = r.classify_f_proxy(d)
        rising = False
        out(f"CLASS {name} {cls} proxyE91-100={fmt(E, 6)} proxyS81-100={sg6(S)} k3med91-100={fmt(k3, 4)} (READ §8: READ-N2 §1 proxy rule via rep_tf.py classify_f_proxy)"
            + ("" if not g else " (INVALID run: class reported, not read)"))
    for lab2, a, b in RESREF[var]:
        try:
            rd = load(D / f"{a}.log", D / f"{b}.log")
        except OSError as x:
            out(f"VS_RESUMED {name} {lab2}: unreadable ({x})"); continue
        re_ = ent(rd) if var == "tplain" else r.ent(rd, proxy=True)
        out(f"VS_RESUMED {name} vs {lab2} (steps 71-100 from the resumed segment {b}): " + " ".join(
            f"{x}-{y}: {fmt(wmean(e, x, y))} vs {fmt(wmean(re_, x, y))}" for x, y in ((61, 70), (71, 80), (81, 90), (91, 100))) + " (report only)")
    g6, g7 = kv_window(d, "timing_s/gen", 61, 70), kv_window(d, "timing_s/gen", 71, 100)
    ratio = None if not g6 or g7 is None else g7 / g6
    out(f"TIME {name} timing_s/gen 61-70={fmt(g6, 1)} 71-100={fmt(g7, 1)} s ratio={fmt(ratio, 2)} -> "
        + ("-" if ratio is None else ("不中断速度正常" if ratio <= 1.5 else "不中断也变慢（变慢与续跑无关，写进报告）")) + " (READ §8: <= 1.5 normal)")
    out(f"N3 {name} steps 1-70 as a third {'T' if var == 'tplain' else 'F'} sample: {'E' if var == 'tplain' else 'proxy'}61-70={fmt(wmean(e, 61, 70), 3)} (T 0.732 / 0.699; report only, RESULT-final's 70-step verdict unchanged)")
    v = d["evals"]
    out(f"VAL {name} " + " ".join(f"{s}:{v[s][0]:.4f}" for s in sorted(v)))
    out(f"TRACE {name} " + (" ".join(f"{a}:{b}" for a, b in d["trc"]) or "no ## TRACE line"))
    out(f"SAY {name} " + (f"该臂无效：{'; '.join(g)}；不解读" if g else say_plain(var, cls, rising, dict(E=E, S=S))))
    return dict(cls="INVALID" if g else cls, raw=cls, near=False, alt=[cls], valid=not g, disc=False, E=E, S=S)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "report" and len(a) == 4:
        assert a[2] in PLAIN, a
        print(f"# rep_tm.py report variant={a[2]} ({ARM[a[2]]}) run={a[3]} {a[1]}")
        report_plain(a[3], load(a[1]), a[2])
    else:
        print(__doc__); sys.exit(2)
