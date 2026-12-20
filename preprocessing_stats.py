#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OULAD деректерін алдын ала өңдеу статистикасы (рецензент ескертуі №4).
Тіркелулер (registrations) мен бірегей студенттерді ажыратады және
oulad_morl.py қолданатын алып тастау критерийлерін санайды.

Іске қосу:  python preprocessing_stats.py            (деректер: ./data)
            python preprocessing_stats.py --data ./data
"""
import argparse
import os
import pandas as pd


def csv_path(d, name):
    p = os.path.join(d, name)
    return p if os.path.exists(p) else p + ".gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    a = ap.parse_args()
    key = ["code_module", "code_presentation", "id_student"]

    info = pd.read_csv(csv_path(a.data, "studentInfo.csv"), usecols=key + ["final_result"])
    sv = pd.read_csv(csv_path(a.data, "studentVle.csv"), usecols=key + ["date", "sum_click"])

    n_reg = len(info)
    n_uniq = info.id_student.nunique()
    n_multi = (info.groupby("id_student").size() > 1).sum()

    any_vle = sv[key].drop_duplicates()
    active = sv[(sv.date >= 0) & (sv.sum_click > 0)][key].drop_duplicates()

    info = info.merge(any_vle.assign(any_vle=True), on=key, how="left") \
               .merge(active.assign(active=True), on=key, how="left")
    info[["any_vle", "active"]] = info[["any_vle", "active"]].fillna(False).astype(bool)

    kept = info[info.active]
    no_vle = info[~info.any_vle]
    pre_only = info[info.any_vle & ~info.active]

    print("=" * 66)
    print("OULAD: тіркелулер мен студенттер / registrations vs. students")
    print("=" * 66)
    print(f"Тіркелулер (studentInfo жолдары) / registrations ........ {n_reg:,}")
    print(f"Бірегей студенттер / unique students ..................... {n_uniq:,}")
    print(f"Бірнеше курсқа тіркелген студенттер / multi-course ...... {n_multi:,}")
    print("-" * 66)
    print(f"Алынып тасталды / excluded ............................... {n_reg - len(kept):,}")
    print(f"  (a) VLE-де бірде-бір жазба жоқ / no VLE record ......... {len(no_vle):,}")
    print(f"  (b) тек курс басталғанға дейінгі басулар / only pre-start clicks (date < 0) .. {len(pre_only):,}")
    print(f"Қалды (траекториялар) / kept trajectories ................ {len(kept):,}")
    print(f"  ішінде бірегей студенттер / unique students among kept . {kept.id_student.nunique():,}")
    print("-" * 66)
    print("Алынып тасталғандардың қорытындысы / outcomes of excluded:")
    exc = info[~info.active].final_result.value_counts()
    for k, v in exc.items():
        print(f"  {k:<12} {v:>6,}  ({100 * v / exc.sum():.1f}%)")
    print("Қалғандардың қорытындысы / outcomes of kept:")
    kc = kept.final_result.value_counts()
    for k, v in kc.items():
        print(f"  {k:<12} {v:>6,}  ({100 * v / kc.sum():.1f}%)")
    print("=" * 66)


if __name__ == "__main__":
    main()
