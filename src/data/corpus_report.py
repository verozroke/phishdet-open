from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BORROW_WARN = 0.10
HOMEPAGE_TOL = 0.05
COVERAGE_MIN = 0.5
PLATFORM_MIN_BENIGN = 30
PLATFORM_TARGET, PLATFORM_TOL = 0.15, 0.03


@dataclass(frozen=True, slots=True)
class Check:

    code: str
    level: str
    text: str


def run_checks(manifest: dict[str, Any], artifacts: dict[str, Any]) -> list[Check]:
    monthly = manifest.get("monthly", [])
    checks: list[Check] = []
    short = [m for m in monthly if m.get("shortfall", 0) > 0]
    checks.append(Check("C1", "FAIL" if short else "PASS",
                        "нехватка benign: " + (", ".join(f"{m['month']}: {m['shortfall']}" for m in short)
                                              if short else "нет")))
    n_benign = sum(m.get("n_benign", 0) for m in monthly)
    borrowed = sum(m.get("n_borrowed", 0) for m in monthly)
    share = borrowed / n_benign if n_benign else 0.0
    checks.append(Check("C2", "WARN" if share > BORROW_WARN else "PASS",
                        f"заимствовано из соседних месяцев {borrowed} из {n_benign} ({share:.1%})"))
    checks += homepage_checks(monthly, manifest.get("platform_homepage"))
    plat = [m["platform_share_benign"] for m in monthly if m.get("platform_share_benign") is not None]
    bad_plat = [p for p in plat if abs(p - PLATFORM_TARGET) > PLATFORM_TOL]
    checks.append(Check("C4", "WARN" if bad_plat else "PASS",
                        f"доля platform в benign по месяцам: {min(plat):.3f}–{max(plat):.3f}" if plat else "нет данных"))
    alarms = list(artifacts.get("alarms", manifest.get("artifact_alarms", [])))
    checks.append(Check("C5", "FAIL" if alarms else "PASS",
                        "тревоги артефактов: " + (", ".join(alarms) if alarms else "нет")))
    return checks


def homepage_checks(monthly: list[dict[str, Any]],
                    platform_homepage: dict[str, dict[str, Any]] | None = None) -> list[Check]:
    def fmt(m: dict[str, Any], key: str, name: str) -> str:
        return f"{m['month']}{name} ({m[f'homepage_share_phishing{key}']:.3f} vs {m[f'homepage_share_benign{key}']:.3f})"

    def off(m: dict[str, Any], key: str) -> bool:
        ph, bn = m.get(f"homepage_share_phishing{key}"), m.get(f"homepage_share_benign{key}")
        return ph is not None and bn is not None and abs(bn - ph) > HOMEPAGE_TOL

    overall = [fmt(m, "", "") for m in monthly if off(m, "")]
    c3o = Check("C3o", "INFO", "общая доля главных вне ±5 п. п. (справочно, следствие D5): "
                + (", ".join(overall) if overall else "нет"))
    stratified = any("homepage_share_phishing_platform" in m for m in monthly)
    if platform_homepage is not None:
        bad = [fmt(m, "_nonplatform", " вне платф.") for m in monthly if off(m, "_nonplatform")]
        skipped = []
        for p, v in sorted(platform_homepage.items()):
            cov, n_bn = v.get("coverage"), v.get("n_benign") or 0
            if cov is None:
                continue
            if cov < COVERAGE_MIN or n_bn < PLATFORM_MIN_BENIGN:
                skipped.append(f"{p} (охват {cov:.2f}, benign {n_bn})")
                continue
            ph, bn = v.get("homepage_share_phishing"), v.get("homepage_share_benign")
            if ph is not None and bn is not None and abs(bn - ph) > HOMEPAGE_TOL:
                bad.append(f"{p} за окно ({ph:.3f} vs {bn:.3f})")
            mm = v.get("max_monthly_diff")
            if mm is not None and mm > HOMEPAGE_TOL:
                bad.append(f"{p} по месяцам (макс. {mm:.3f})")
        c3 = Check("C3", "FAIL" if bad else "PASS",
                   "доля главных вне ±5 п. п. (вне платформ по месяцам; по каждой платформе): "
                   + (", ".join(bad) if bad else "нет"))
        strat = [fmt(m, "_platform", " платф.") for m in monthly if off(m, "_platform")]
        c3s = Check("C3s", "INFO", "доля главных по страте platform в целом вне ±5 п. п. (справочно: "
                    "платформы без benign и вне списка): " + (", ".join(strat) if strat else "нет"))
        c3p = Check("C3p", "INFO", f"платформы вне проверки C3 (охват < {COVERAGE_MIN} или benign < "
                    f"{PLATFORM_MIN_BENIGN}; анализ чувствительности, вариант б): "
                    + (", ".join(skipped) if skipped else "нет"))
        return [c3, c3s, c3p, c3o]
    if stratified:
        bad = [fmt(m, f"_{st}", f" {name}") for m in monthly
               for st, name in (("platform", "платф."), ("nonplatform", "вне платф.")) if off(m, f"_{st}")]
        c3 = Check("C3", "FAIL" if bad else "PASS",
                   "доля главных по стратам вне ±5 п. п.: " + (", ".join(bad) if bad else "нет"))
    else:
        c3 = Check("C3", "FAIL" if overall else "PASS",
                   "нет долей по стратам (сборка до 05.10.2026) — проверена общая доля; вне ±5 п. п.: "
                   + (", ".join(overall) if overall else "нет"))
    return [c3, c3o]


def render(manifest: dict[str, Any], artifacts: dict[str, Any], checks: list[Check]) -> str:
    thr = artifacts.get("alarm_threshold", 0.75)
    lines = [f"# Отчёт о корпусе {manifest.get('name', '')}", "",
             f"Собран: {manifest.get('built_at', '?')}; код: {manifest.get('code_version', '?')}; "
             f"строк: {manifest.get('rows', '?')}; Tranco ID: {manifest.get('tranco_list_id', '?')}; "
             f"PSL: {manifest.get('psl_snapshot', '?')}.", "",
             f"SHA-256 корпуса: `{manifest.get('output_sha256', '?')}`", "",
             f"Отпечаток содержимого (без `corpus_version`): `{manifest.get('content_sha256', '—')}`", "",
             "## Проверки", ""]
    lines += [f"- **{c.code} {c.level}** — {c.text}" for c in checks]
    lines += ["", "## По месяцам", "",
              "| месяц | phishing | benign | нехватка | заимств. | главные ph | главные bn | platform bn |",
              "|---|---|---|---|---|---|---|---|"]
    for m in manifest.get("monthly", []):
        lines.append(f"| {m['month']} | {m['n_phishing']} | {m['n_benign']} | {m['shortfall']} | {m['n_borrowed']} | "
                     f"{m['homepage_share_phishing']} | {m.get('homepage_share_benign')} | "
                     f"{m.get('platform_share_benign')} |")
    if any("homepage_share_phishing_platform" in m for m in manifest.get("monthly", [])):
        lines += ["", "## Главные страницы по стратам (D4 внутри страт)", "",
                  "| месяц | ph платф. | bn платф. | ph вне платф. | bn вне платф. |", "|---|---|---|---|---|"]
        for m in manifest.get("monthly", []):
            lines.append(f"| {m['month']} | {m.get('homepage_share_phishing_platform')} | "
                         f"{m.get('homepage_share_benign_platform')} | {m.get('homepage_share_phishing_nonplatform')} | "
                         f"{m.get('homepage_share_benign_nonplatform')} |")
    plat = manifest.get("platform_homepage")
    if plat:
        lines += ["", "## Платформы (D4 по платформам, охват benign)", "",
                  "| платформа | phishing | benign | охват | главные ph | главные bn | макс. разница по месяцам |",
                  "|---|---|---|---|---|---|---|"]
        for p, v in sorted(plat.items(), key=lambda kv: -(kv[1].get("n_phishing") or 0)):
            lines.append(f"| {p} | {v.get('n_phishing')} | {v.get('n_benign')} | {v.get('coverage')} | "
                         f"{v.get('homepage_share_phishing')} | {v.get('homepage_share_benign')} | "
                         f"{v.get('max_monthly_diff')} |")
    within = artifacts.get("homepage_within_platform", {})
    if within:
        lines += ["", "## is_homepage внутри платформ (тревога: разделимость > 0.75)", "",
                  "| платформа | строк | ROC-AUC | разделимость |", "|---|---|---|---|"]
        for p, v in sorted(within.items(), key=lambda kv: -kv[1]["separability"]):
            lines.append(f"| {p} | {v['n']} | {v['auc']} | {v['separability']} |")
    lines += ["", f"## Признаки-зонды (тревога: разделимость > {thr})", "",
              "| признак | ROC-AUC | разделимость | |", "|---|---|---|---|"]
    feats = sorted(artifacts.get("features", {}).items(), key=lambda kv: -(kv[1].get("separability") or 0))
    for name, v in feats:
        flag = "⚠" if (v.get("separability") or 0) > thr else ""
        lines.append(f"| {name} | {v.get('auc')} | {v.get('separability')} | {flag} |")
    tlds = artifacts.get("tld_indicators", {})
    if tlds:
        lines += ["", "## TLD (20 самых частых)", "", "| TLD | доля в phishing | доля в benign | разделимость |",
                  "|---|---|---|---|"]
        for t, v in tlds.items():
            lines.append(f"| .{t} | {v['share_phishing']} | {v['share_benign']} | {v['separability']} |")
    shares = artifacts.get("class_shares", {})
    if shares:
        lines += ["", "## Доли по классам (0 = benign, 1 = phishing)", "", "```",
                  json.dumps(shares, indent=1, ensure_ascii=False), "```"]
    counts = manifest.get("counts", {})
    if counts:
        lines += ["", "## Счётчики очистки", "", "```", json.dumps(counts, indent=1, ensure_ascii=False), "```"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Human-readable corpus QA report.")
    ap.add_argument("--dir", type=Path, default=Path("data/corpus/corpus_v2"))
    args = ap.parse_args(argv)
    manifest = json.loads((args.dir / "manifest.json").read_text(encoding="utf-8"))
    art_path = args.dir / "artifact_report.json"
    artifacts = json.loads(art_path.read_text(encoding="utf-8")) if art_path.exists() else {}
    checks = run_checks(manifest, artifacts)
    md = render(manifest, artifacts, checks)
    (args.dir / "corpus_report.md").write_text(md, encoding="utf-8")
    for c in checks:
        print(f"{c.code} {c.level:4s} {c.text}")
    print(f"→ {args.dir / 'corpus_report.md'}")
    return 2 if any(c.level == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
