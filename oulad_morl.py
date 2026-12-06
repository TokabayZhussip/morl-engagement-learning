#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Көпкритерийлі марапат: тартылу мен оқу нәтижелері арасындағы баланс.
OULAD деректерінде нығайтпалы оқыту (Q-learning) эксперименті.

Іске қосу:
  python oulad_morl.py                           # нақты OULAD деректері (data/ қалтасы)
  python oulad_morl.py --demo                    # синтетикалық демо-деректер
Нәтижелер: ./natizheler/ қалтасында (CSV, PNG, қазақша қорытынды).
"""
import argparse
import os
import json
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Әрекеттер (геймификация элементтері) және күйлер
# ---------------------------------------------------------------------------
ACTIONS = [
    "Мазмұн + прогресс-квест",       # 0: oucontent, resource, page, url ...
    "Квиз + челлендж/ұпай",          # 1: quiz, externalquiz, questionnaire
    "Форум + әлеуметтік рейтинг",    # 2: forumng, ouwiki, oucollaborate ...
    "Аралас пакет",                  # 3: бір топ үлесі < 50 %
    "Пассив апта (белсенділік жоқ)", # 4: агент шешім қабылдамайды
]
N_ACT = 5
PASSIVE = 4
GROUP_OF_TYPE = {
    "quiz": 1, "externalquiz": 1, "questionnaire": 1,
    "forumng": 2, "ouwiki": 2, "oucollaborate": 2, "ouelluminate": 2,
}  # қалғандары -> 0 (мазмұн)
N_ENG, N_PERF, N_PHASE = 4, 4, 3
N_STATES = N_ENG * N_PERF * N_PHASE
OUTCOME_CODE = {"Distinction": 0, "Pass": 1, "Fail": 2, "Withdrawn": 3}
OUTCOME_LEARN = np.array([1.0, 0.7, -0.3, -0.6])  # соңғы нәтиже марапаты


def s_index(eng, perf, phase):
    return (eng * N_PERF + perf) * N_PHASE + phase


# ---------------------------------------------------------------------------
# 2. Деректерді жүктеу және апталық агрегаттау
# ---------------------------------------------------------------------------
def csv_path(data_dir, name):
    """name.csv немесе сығылған name.csv.gz файлын табады."""
    p = os.path.join(data_dir, name)
    return p if os.path.exists(p) else p + ".gz"


def ensure_data(data_dir):
    """CSV файлдары жоқ болса, data/ қалтасындағы OULAD zip-архивін автоматты түрде ашады."""
    if os.path.exists(csv_path(data_dir, "studentVle.csv")):
        return
    import zipfile, glob
    here = os.path.dirname(os.path.abspath(__file__))
    zips = sorted(glob.glob(os.path.join(here, "data", "*.zip")))
    if not zips:
        raise FileNotFoundError(
            f"{data_dir} ішінде CSV жоқ және data/ қалтасында zip-архив табылмады. "
            "OULAD-ты https://analyse.kmi.open.ac.uk/open_dataset сайтынан жүктеп, data/ қалтасына салыңыз.")
    print(f"[0] Архив ашылуда: {zips[0]} -> {data_dir}")
    os.makedirs(data_dir, exist_ok=True)
    with zipfile.ZipFile(zips[0]) as z:
        for m in z.infolist():
            name = os.path.basename(m.filename)
            if name.endswith(".csv"):            # ішкі қалталарды ескермей, CSV-ларды тікелей шығару
                with z.open(m) as src, open(os.path.join(data_dir, name), "wb") as dst:
                    dst.write(src.read())


def load_weekly(data_dir):
    ensure_data(data_dir)
    print("[1] Деректер жүктелуде:", data_dir)
    info = pd.read_csv(csv_path(data_dir, "studentInfo.csv"),
                       usecols=["code_module", "code_presentation", "id_student", "final_result"])
    vle = pd.read_csv(csv_path(data_dir, "vle.csv"), usecols=["id_site", "activity_type"])
    site_group = dict(zip(vle.id_site, vle.activity_type.map(lambda t: GROUP_OF_TYPE.get(t, 0))))
    sv = pd.read_csv(csv_path(data_dir, "studentVle.csv"),
                     usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
                     dtype={"code_module": "category", "code_presentation": "category",
                            "id_student": "int32", "id_site": "int32", "date": "int16", "sum_click": "int32"})
    sv = sv[sv.date >= 0]
    sv["week"] = (sv.date // 7).astype("int16")
    sv["g"] = sv.id_site.map(site_group).fillna(0).astype("int8")
    keys = ["code_module", "code_presentation", "id_student", "week"]
    wk = (sv.groupby(keys + ["g"], observed=True).sum_click.sum()
            .unstack("g", fill_value=0).reindex(columns=[0, 1, 2], fill_value=0))
    del sv
    wk.columns = ["c0", "c1", "c2"]
    wk = wk.reset_index()
    wk["clicks"] = wk[["c0", "c1", "c2"]].sum(axis=1)
    shares = wk[["c0", "c1", "c2"]].values / np.maximum(wk.clicks.values[:, None], 1)
    wk["action"] = np.where(shares.max(1) >= 0.5, shares.argmax(1), 3)

    ass = pd.read_csv(csv_path(data_dir, "assessments.csv"),
                      usecols=["code_module", "code_presentation", "id_assessment"])
    sa = pd.read_csv(csv_path(data_dir, "studentAssessment.csv"),
                     usecols=["id_assessment", "id_student", "date_submitted", "score"])
    sa = sa.dropna(subset=["score"]).merge(ass, on="id_assessment")
    sa["week"] = (sa.date_submitted.clip(lower=0) // 7).astype("int16")
    sc = sa.groupby(keys, observed=True).score.mean().reset_index()
    for c in ["code_module", "code_presentation"]:
        sc[c] = sc[c].astype(str)
        wk[c] = wk[c].astype(str)
    wk = wk.merge(sc, on=keys, how="outer")
    wk["clicks"] = wk.clicks.fillna(0)
    wk["action"] = wk.action.fillna(PASSIVE).astype(int)
    info["code_module"] = info.code_module.astype(str)
    info["code_presentation"] = info.code_presentation.astype(str)
    return wk, info


# ---------------------------------------------------------------------------
# 3. Эмпирикалық MDP: (s, a) -> [r_eng, r_learn, s', done, outcome]
# ---------------------------------------------------------------------------
def build_mdp(wk, info, min_n=20):
    print("[2] Апталық траекториялар мен MDP құрылуда ...")
    nz = wk.loc[wk.clicks > 0, "clicks"]
    q1, q2 = nz.quantile([1 / 3, 2 / 3]).values
    c95 = nz.quantile(0.95)
    course_len = wk.groupby(["code_module", "code_presentation"]).week.max().to_dict()
    outcome = {(r.code_module, r.code_presentation, r.id_student): OUTCOME_CODE[r.final_result]
               for r in info.itertuples()}

    def eng_level(c):
        return 0 if c <= 0 else (1 if c <= q1 else (2 if c <= q2 else 3))

    def perf_level(m):
        return 0 if np.isnan(m) else (1 if m < 60 else (2 if m < 80 else 3))

    trans = {}          # (s,a) -> list of tuples
    init_states = []
    for (mod, pres, sid), g in wk.groupby(["code_module", "code_presentation", "id_student"], sort=False):
        oc = outcome.get((mod, pres, sid))
        if oc is None:
            continue
        L = int(course_len[(mod, pres)])
        g = g.set_index("week")
        active_weeks = g.index[g.clicks > 0]
        if len(active_weeks) == 0:
            continue
        T = int(active_weeks.max()) if oc == 3 else L      # тастап кеткендер — соңғы белсенді апта
        clicks = g.clicks.reindex(range(T + 1), fill_value=0).values
        act = g.action.reindex(range(T + 1), fill_value=PASSIVE).values
        score = g.score.reindex(range(T + 1)).values if "score" in g else np.full(T + 1, np.nan)
        cum_sum, cum_n = 0.0, 0
        states = []
        for t in range(T + 1):
            if not np.isnan(score[t]):
                cum_sum += score[t]; cum_n += 1
            perf = perf_level(cum_sum / cum_n if cum_n else np.nan)
            phase = min(int(3 * t / max(L, 1)), 2)
            states.append(s_index(eng_level(clicks[t]), perf, phase))
        init_states.append(states[0])
        for t in range(T):
            a = int(act[t]) if clicks[t] > 0 else PASSIVE
            r_eng = min(np.log1p(clicks[t + 1]) / np.log1p(c95), 1.0)
            r_learn = 0.0 if np.isnan(score[t + 1]) else (score[t + 1] - 50.0) / 50.0
            done = (t + 1 == T)
            if done:
                r_learn += OUTCOME_LEARN[oc]
            trans.setdefault((states[t], a), []).append((r_eng, r_learn, states[t + 1], done, oc))
    T_arr = {k: np.array(v, dtype=float) for k, v in trans.items()}
    counts = np.zeros((N_STATES, N_ACT), int)
    for (s, a), v in T_arr.items():
        counts[s, a] = len(v)
    allowed = np.zeros_like(counts, bool)
    for s in range(N_STATES):
        eng = s // (N_PERF * N_PHASE)
        if eng == 0:
            allowed[s, PASSIVE] = counts[s, PASSIVE] > 0
        else:
            allowed[s, :4] = counts[s, :4] >= min_n
            if not allowed[s].any():
                allowed[s, :4] = counts[s, :4] > 0
        if not allowed[s].any():
            allowed[s] = counts[s] > 0
    # курс ұзақтығы (горизонт) және әр күйдегі соңғы нәтижелердің эмпирикалық үлестірімі
    H = int(max(course_len.values()))
    term = {}
    for (s_, a_), v in T_arr.items():
        d = v[v[:, 3] == 1]
        if len(d):
            term.setdefault(s_, []).extend(d[:, 4].astype(int).tolist())
    all_oc = np.concatenate([np.array(v) for v in term.values()])
    term = {k: np.array(v) for k, v in term.items()}
    all_r = np.vstack(list(T_arr.values()))
    scale = np.array([all_r[:, 0].std(), all_r[:, 1].std()]) + 1e-8
    print(f"    өтулер саны: {len(all_r):,}; бастапқы траекториялар: {len(init_states):,}")
    return dict(T=T_arr, counts=counts, allowed=allowed, init=np.array(init_states), scale=scale,
                H=H, term=term, all_oc=all_oc)


# ---------------------------------------------------------------------------
# 4. Симулятор, Q-learning және бағалау
# ---------------------------------------------------------------------------
def step(mdp, s, a, rng):
    arr = mdp["T"].get((s, a))
    if arr is None:       # деректер жоқ — кез келген бар әрекетке ауысу
        a = int(np.flatnonzero(mdp["counts"][s] > 0)[0]); arr = mdp["T"][(s, a)]
    r = arr[rng.integers(len(arr))]
    return r[0], r[1], int(r[2]), bool(r[3]), int(r[4])


def finish(mdp, s, rng):
    """Курс аяқталды (горизонт H): соңғы нәтиже осы күйдің эмпирикалық үлестірімінен алынады."""
    oc_arr = mdp["term"].get(s, mdp["all_oc"])
    return int(oc_arr[rng.integers(len(oc_arr))])


def weight_fn(kind, w):
    if kind == "adaptive":   # бейімделмелі: тартылу төмен болса — тартылуға басымдық
        table = {0: 0.8, 1: 0.8, 2: 0.5, 3: 0.3}
        return lambda s: table[s // (N_PERF * N_PHASE)]
    return lambda s: w


def q_learning(mdp, wf, episodes, gamma, rng):
    Q = np.zeros((N_STATES, N_ACT)); Q[~mdp["allowed"]] = -1e9
    n = np.zeros((N_STATES, N_ACT))
    sc = mdp["scale"]
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))
        s = int(rng.choice(mdp["init"]))
        for t in range(mdp["H"]):
            acts = np.flatnonzero(mdp["allowed"][s])
            a = int(rng.choice(acts)) if rng.random() < eps else int(acts[np.argmax(Q[s, acts])])
            re, rl, s2, done, _ = step(mdp, s, a, rng)
            if not done and t == mdp["H"] - 1:      # курс соңы — эпизод міндетті түрде аяқталады
                rl += OUTCOME_LEARN[finish(mdp, s2, rng)]; done = True
            w = wf(s)
            r = w * re / sc[0] + (1 - w) * rl / sc[1]
            n[s, a] += 1
            alpha = 1.0 / (1 + n[s, a]) ** 0.6
            target = r if done else r + gamma * Q[s2, mdp["allowed"][s2]].max()
            Q[s, a] += alpha * (target - Q[s, a])
            if done:
                break
            s = s2
    return Q


def evaluate(mdp, policy, rng, episodes=4000):
    """policy(s, rng) -> a. Қайтарады: орт. апталық тартылу, бағалау марапаты, табыс, тастау үлесі."""
    E, Lr, succ, wd = [], [], [], []
    for _ in range(episodes):
        s = int(rng.choice(mdp["init"])); es, ls, oc = [], 0.0, 3
        for t in range(mdp["H"]):
            re, rl, s2, done, o = step(mdp, s, policy(s, rng), rng)
            if not done and t == mdp["H"] - 1:      # курс соңы
                o = finish(mdp, s2, rng); rl += OUTCOME_LEARN[o]; done = True
            es.append(re); ls += rl
            if done:
                oc = o; break
            s = s2
        E.append(np.mean(es)); Lr.append(ls); succ.append(oc in (0, 1)); wd.append(oc == 3)
    E, Lr, succ, wd = map(np.array, (E, Lr, succ, wd))
    ci = lambda x: 1.96 * x.std() / np.sqrt(len(x))
    return dict(engagement=E.mean(), engagement_ci=ci(E), learning=Lr.mean(), learning_ci=ci(Lr),
                success=succ.mean(), success_ci=ci(succ.astype(float)), withdraw=wd.mean())


def greedy(Q, allowed):
    def pol(s, rng):
        acts = np.flatnonzero(allowed[s]); return int(acts[np.argmax(Q[s, acts])])
    return pol


def behavior(mdp):
    p = mdp["counts"] / np.maximum(mdp["counts"].sum(1, keepdims=True), 1)
    def pol(s, rng):
        return int(rng.choice(N_ACT, p=p[s])) if p[s].sum() > 0 else PASSIVE
    return pol


def random_pol(mdp):
    return lambda s, rng: int(rng.choice(np.flatnonzero(mdp["allowed"][s])))


def pareto_mask(x, y):
    m = np.ones(len(x), bool)
    for i in range(len(x)):
        m[i] = not np.any((x >= x[i]) & (y >= y[i]) & ((x > x[i]) | (y > y[i])))
    return m


# ---------------------------------------------------------------------------
# 5. Синтетикалық демо-деректер (OULAD сұлбасымен)
# ---------------------------------------------------------------------------
def make_demo(out_dir, n_students=1200, seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    types = [("oucontent", 0), ("resource", 0), ("quiz", 1), ("forumng", 2)]
    vle = pd.DataFrame({"id_site": range(len(types)), "code_module": "AAA",
                        "code_presentation": "2013J", "activity_type": [t for t, _ in types]})
    ass_weeks = [5, 10, 15, 20, 25, 32]
    ass = pd.DataFrame({"code_module": "AAA", "code_presentation": "2013J",
                        "id_assessment": range(len(ass_weeks)),
                        "assessment_type": ["TMA"] * 5 + ["Exam"], "date": [w * 7 for w in ass_weeks],
                        "weight": [10] * 5 + [100]})
    rows_v, rows_a, rows_i = [], [], []
    for sid in range(n_students):
        mot, abil = rng.normal(), rng.normal()
        pref = rng.dirichlet([2, 1, 1])
        quiz_cum, last_g, inactive, outcome = 0.0, 0, 0, None
        scores = []
        for wk in range(34):
            p_act = 1 / (1 + np.exp(-(1.2 + mot + (0.5 if last_g == 2 else 0) - 0.04 * wk)))
            if rng.random() < p_act:
                inactive = 0
                g = rng.choice(3, p=pref)
                c = rng.poisson(np.exp(3 + 0.4 * mot + (0.3 if g == 2 else 0)))
                rows_v.append(("AAA", "2013J", sid, [0, 2, 3][g], wk * 7 + 1, max(c, 1)))
                quiz_cum += (g == 1); last_g = g
            else:
                inactive += 1; last_g = -1
                if inactive >= 5:
                    outcome = "Withdrawn"; break
            if wk in ass_weeks:
                sc = np.clip(55 + 10 * abil + 4 * quiz_cum + rng.normal(0, 10), 0, 100)
                rows_a.append((ass_weeks.index(wk), sid, wk * 7 + 2, 0, round(sc)))
                scores.append(sc)
        if outcome is None:
            m = np.mean(scores) if scores else 0
            outcome = "Distinction" if m >= 80 else ("Pass" if m >= 50 else "Fail")
        rows_i.append(("AAA", "2013J", sid, outcome))
    vle.to_csv(os.path.join(out_dir, "vle.csv"), index=False)
    ass.to_csv(os.path.join(out_dir, "assessments.csv"), index=False)
    pd.DataFrame(rows_v, columns=["code_module", "code_presentation", "id_student", "id_site",
                                  "date", "sum_click"]).to_csv(os.path.join(out_dir, "studentVle.csv"), index=False)
    pd.DataFrame(rows_a, columns=["id_assessment", "id_student", "date_submitted", "is_banked",
                                  "score"]).to_csv(os.path.join(out_dir, "studentAssessment.csv"), index=False)
    pd.DataFrame(rows_i, columns=["code_module", "code_presentation", "id_student",
                                  "final_result"]).to_csv(os.path.join(out_dir, "studentInfo.csv"), index=False)
    print(f"[0] Демо-деректер жасалды: {out_dir}")


# ---------------------------------------------------------------------------
# 7. Суреттер (дайын CSV нәтижелерінен салынады)
# ---------------------------------------------------------------------------
def make_plots(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    df = pd.read_csv(os.path.join(out, "natizheler.csv"), encoding="utf-8-sig")
    lin = df[df.kind == "linear"].copy()
    lin["pareto"] = lin.pareto.astype(str).str.lower().isin(["true", "1"])
    BLUE, RED, GREEN, PURPLE, GREY = "#2E5A87", "#C44E52", "#55A868", "#8172B2", "#9AA5B1"

    # Сурет 1. Парето-шекара
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(lin.engagement, lin.learning, s=45, color=GREY, zorder=3, label="Сызықтық салмақ w (барлық нүктелер)")
    P = lin[lin.pareto].sort_values("engagement")
    ax.plot(P.engagement, P.learning, "-o", color=BLUE, lw=2, ms=7, zorder=4, label="Парето-шекара")
    for r in lin.itertuples():
        ax.annotate(f"w={r.w_eng:.1f}", (r.engagement, r.learning), textcoords="offset points",
                    xytext=(6, 5), fontsize=8, color="#333333")
    mk = {"Бейімделмелі w(s)": ("*", RED, 260), "Мінез-құлық саясаты (деректер)": ("s", GREEN, 110),
          "Кездейсоқ саясат": ("X", PURPLE, 120)}
    for name, (m, c, sz) in mk.items():
        r = df[df.policy == name].iloc[0]
        ax.scatter(r.engagement, r.learning, marker=m, s=sz, color=c, label=name, zorder=5)
    ax.set_xlabel("Орташа апталық тартылу (нормаланған)")
    ax.set_ylabel("Оқу нәтижесі марапаты (эпизодқа)")
    ax.set_title("1-сурет. Тартылу мен оқу нәтижелері арасындағы Парето-шекара")
    ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "pareto_shekara.png"), dpi=200); plt.close(fig)

    # Сурет 2. Саясаттарды салыстыру (95 % сенім аралығымен)
    knee = lin.assign(k=(lin.engagement - lin.engagement.min()) / (np.ptp(lin.engagement) + 1e-9)
                        + (lin.learning - lin.learning.min()) / (np.ptp(lin.learning) + 1e-9)).sort_values("k").iloc[-1]
    rows = [("Мінез-құлық\n(деректер)", "Мінез-құлық саясаты (деректер)", GREEN),
            ("Кездейсоқ", "Кездейсоқ саясат", PURPLE),
            ("Тек оқу\n(w=0)", "w_eng=0.0", GREY),
            ("Тек тартылу\n(w=1)", "w_eng=1.0", GREY),
            (f"Теңгерімді\n(w={knee.w_eng:.1f})", knee.policy, BLUE),
            ("Бейімделмелі\nw(s)", "Бейімделмелі w(s)", RED)]
    sel = [df[df.policy == p].iloc[0] for _, p, _ in rows]
    labels = [l for l, _, _ in rows]; colors = [c for _, _, c in rows]
    metrics = [("engagement", "engagement_ci", "Орташа апталық тартылу", 1),
               ("learning", "learning_ci", "Оқу нәтижесі марапаты", 1),
               ("success", "success_ci", "Курсты сәтті аяқтау, %", 100)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, (m, ci, title, k) in zip(axes, metrics):
        vals = [r[m] * k for r in sel]; errs = [r[ci] * k for r in sel]
        bars = ax.bar(range(len(sel)), vals, yerr=errs, color=colors, capsize=3, edgecolor="white")
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e, f"{v:.1f}" if k == 100 else (f"{v:.3f}" if m == "engagement" else f"{v:.2f}"),
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(range(len(sel))); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=.3)
        lo = min(vals) * 0.85 if m != "learning" else 0
        ax.set_ylim(lo, max(v + e for v, e in zip(vals, errs)) * 1.12)
    fig.suptitle("2-сурет. Марапат функциялары бойынша саясаттарды салыстыру (95 % сенім аралығы)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "salystyru.png"), dpi=200); plt.close(fig)

    # Сурет 3. Бейімделмелі саясат картасы
    pol = pd.read_csv(os.path.join(out, "beiimdelmeli_sayasat.csv"), encoding="utf-8-sig")
    pol = pol[pol["тартылу"] != "белсенді емес"]
    eng_n = ["төмен", "орташа", "жоғары"]; perf_n = ["бағасы жоқ", "<60", "60–80", "≥80"]
    ph_n = ["курс басы", "ортасы", "соңы"]
    act_n = ACTIONS[:4]; short = ["Мазмұн +\nпрогресс", "Квиз +\nчеллендж", "Форум +\nрейтинг", "Аралас\nпакет"]
    cmap = ListedColormap(["#8FB8DE", "#F2B880", "#9BD39B", "#D7B5E3"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, ph in zip(axes, ph_n):
        M = np.full((3, 4), np.nan)
        for r in pol[pol["кезең"] == ph].itertuples(index=False):
            if r[3] in act_n:
                M[eng_n.index(r[0]), perf_n.index(r[1])] = act_n.index(r[3])
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
        for i in range(3):
            for j in range(4):
                ax.text(j, i, "—" if np.isnan(M[i, j]) else short[int(M[i, j])],
                        ha="center", va="center", fontsize=7.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(perf_n, fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(eng_n, fontsize=8)
        ax.set_xlabel("Үлгерім (орташа балл)"); ax.set_title(f"Кезең: {ph}", fontsize=10)
    axes[0].set_ylabel("Тартылу деңгейі")
    fig.suptitle("3-сурет. Бейімделмелі саясат: күйге байланысты ұсынылатын геймификация элементі")
    fig.tight_layout(); fig.savefig(os.path.join(out, "sayasat_kartasy.png"), dpi=200); plt.close(fig)
    print(f"    Суреттер сақталды: pareto_shekara.png, salystyru.png, sayasat_kartasy.png")


# ---------------------------------------------------------------------------
# 6. Негізгі эксперимент
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--episodes", type=int, default=15000)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="./natizheler")
    ap.add_argument("--plots-only", action="store_true", help="тек суреттерді дайын CSV-дан қайта салу")
    args = ap.parse_args()
    if args.plots_only:
        make_plots(args.out); return
    if args.demo:
        args.data = "./demo_OULAD"; make_demo(args.data)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    wk, info = load_weekly(args.data)
    mdp = build_mdp(wk, info)

    print("[3] Q-learning: салмақтар торы w ∈ [0, 1] және бейімделмелі салмақ ...")
    results, policies = [], {}
    configs = [("linear", w) for w in np.round(np.linspace(0, 1, 11), 1)] + [("adaptive", None)]
    for kind, w in configs:
        name = f"w_eng={w}" if kind == "linear" else "Бейімделмелі w(s)"
        Q = q_learning(mdp, weight_fn(kind, w), args.episodes, args.gamma, rng)
        res = evaluate(mdp, greedy(Q, mdp["allowed"]), rng)
        res.update(policy=name, kind=kind, w_eng=w); results.append(res)
        policies[name] = Q
        print(f"    {name:20s} тартылу={res['engagement']:.3f}  оқу={res['learning']:.3f}  "
              f"табыс={res['success']:.3f}")
    for name, pol in [("Мінез-құлық саясаты (деректер)", behavior(mdp)), ("Кездейсоқ саясат", random_pol(mdp))]:
        res = evaluate(mdp, pol, rng); res.update(policy=name, kind="baseline", w_eng=None)
        results.append(res)
        print(f"    {name:20s} тартылу={res['engagement']:.3f}  оқу={res['learning']:.3f}  "
              f"табыс={res['success']:.3f}")
    df = pd.DataFrame(results)
    lin = df[df.kind == "linear"].copy()
    lin["pareto"] = pareto_mask(lin.engagement.values, lin.learning.values)
    df = df.merge(lin[["policy", "pareto"]], on="policy", how="left")
    df.to_csv(os.path.join(args.out, "natizheler.csv"), index=False, encoding="utf-8-sig")

    # Бейімделмелі саясат кестесі
    Qa = policies["Бейімделмелі w(s)"]
    rows = []
    eng_n = ["белсенді емес", "төмен", "орташа", "жоғары"]
    perf_n = ["бағасы жоқ", "<60", "60–80", "≥80"]
    ph_n = ["курс басы", "ортасы", "соңы"]
    for s in range(N_STATES):
        acts = np.flatnonzero(mdp["allowed"][s])
        if len(acts) == 0 or mdp["counts"][s].sum() == 0:
            continue
        e, rem = divmod(s, N_PERF * N_PHASE); p, ph = divmod(rem, N_PHASE)
        rows.append(dict(тартылу=eng_n[e], үлгерім=perf_n[p], кезең=ph_n[ph],
                         ұсынылатын_әрекет=ACTIONS[int(acts[np.argmax(Qa[s, acts])])]))
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "beiimdelmeli_sayasat.csv"), index=False, encoding="utf-8-sig")

    make_plots(args.out)

    # Қазақша қорытынды
    a = df[df.policy == "Бейімделмелі w(s)"].iloc[0]
    b = df[df.policy == "Мінез-құлық саясаты (деректер)"].iloc[0]
    e_only = df[df.policy == "w_eng=1.0"].iloc[0]; l_only = df[df.policy == "w_eng=0.0"].iloc[0]
    rng_e = lin.engagement.max() - lin.engagement.min() + 1e-9
    rng_l = lin.learning.max() - lin.learning.min() + 1e-9
    lin["knee"] = (lin.engagement - lin.engagement.min()) / rng_e + (lin.learning - lin.learning.min()) / rng_l
    knee = lin.loc[lin.knee.idxmax()]
    pct = lambda x, y: 100 * (x - y) / abs(y) if abs(y) > 1e-9 else float("nan")
    text = f"""ҚОРЫТЫНДЫ (OULAD негізіндегі эксперимент)
=================================================
Деректер: {args.data}; өтулер саны: {sum(len(v) for v in mdp['T'].values()):,};
Q-learning эпизодтары: {args.episodes}; γ = {args.gamma}.

1. Тек тартылуға бағытталған марапат (w_eng = 1.0) апталық тартылуды {e_only.engagement:.3f}
   деңгейіне жеткізді, бірақ оқу нәтижесі марапаты {e_only.learning:.3f} болды.
   Тек оқу нәтижесіне бағытталған марапат (w_eng = 0.0) кезінде оқу нәтижесі {l_only.learning:.3f},
   тартылу {l_only.engagement:.3f}.
   Демек, екі критерий арасында {'айқын бәсекелестік (trade-off) бар' if (e_only.engagement > l_only.engagement and l_only.learning > e_only.learning) else 'әлсіз бәсекелестік байқалады'}.

2. Салмақтар торы бойынша {int(lin.pareto.sum())} саясат Парето-оңтайлы болды.
   Ең теңгерімді нүкте («тізе» нүктесі): w_eng = {knee.w_eng}
   (тартылу = {knee.engagement:.3f}, оқу = {knee.learning:.3f}, табыс үлесі = {knee.success:.1%}).

3. Бейімделмелі көпкритерийлі марапат w(s) (тартылуы төмен білім алушыға тартылуға,
   жоғары тартылуы барға оқу нәтижесіне басымдық) деректердегі мінез-құлық саясатымен салыстырғанда:
   • тартылу: {a.engagement:.3f} ± {a.engagement_ci:.3f} vs {b.engagement:.3f} ({pct(a.engagement, b.engagement):+.1f} %);
   • оқу нәтижесі: {a.learning:.3f} ± {a.learning_ci:.3f} vs {b.learning:.3f} ({pct(a.learning, b.learning):+.1f} %);
   • курсты сәтті аяқтау үлесі: {a.success:.1%} vs {b.success:.1%} ({100 * (a.success - b.success):+.1f} п.п.);
   • курсты тастап кету үлесі: {a.withdraw:.1%} vs {b.withdraw:.1%}.

4. Тұжырым: бір критерийлі марапат геймификацияны «бос белсенділікке» немесе тек бағаға
   ығыстырады; көпкритерийлі және күйге бейімделетін марапат функциясы тартылу мен оқу
   нәтижелері арасындағы тепе-теңдікті басқаруға мүмкіндік береді.

5. Шектеулер: OULAD-та нақты геймификациялық интервенциялар жоқ, сондықтан әрекет ретінде
   белсенділік түрлері (мазмұн, квиз, форум) геймификация элементтерімен сәйкестендірілді;
   симулятор бақылау деректерінен құрылған (offline RL), себептік әсер бағалауы үшін
   IPS / Doubly Robust әдістерімен және нақты A/B экспериментпен тексеру қажет.
"""
    with open(os.path.join(args.out, "qorytyndy_kk.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"[4] Барлық нәтижелер сақталды: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
