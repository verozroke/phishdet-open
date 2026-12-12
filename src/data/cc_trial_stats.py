from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.benign_cc import candidate_files
from src.data.build_corpus import Rejections, assign_stratum, canonicalize_frame, load_tranco_ranks
from src.data.config import CorpusConfig, load_config
from src.data.domains import as_frozenset


def stratum_table(cfg: CorpusConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    files = candidate_files(cfg.benign_cc.out_dir)
    if not files:
        raise FileNotFoundError(f"нет файлов кандидатов в {cfg.benign_cc.out_dir}")
    cands = pd.concat([pd.read_parquet(f).assign(_file=f.stem, _crawl=f.parent.name) for f in files],
                      ignore_index=True)
    if "sample" not in cands:
        cands["sample"] = "general"
    df = canonicalize_frame(cands.rename(columns={"url": "url_raw"}), "url_raw", "benign",
                            Rejections(), as_frozenset(cfg.extra_platform_domains))
    df["stratum"] = assign_stratum(df, cfg, load_tranco_ranks(cfg.tranco_path))
    tab = (df.groupby(["stratum", "is_homepage"]).size().unstack(fill_value=0)
             .reindex(columns=[False, True], fill_value=0)
             .rename(columns={False: "deep", True: "homepage"}))
    tab["total"] = tab.sum(axis=1)
    tab["share"] = (tab["total"] / tab["total"].sum()).round(3)
    return df, tab


ALPHABET = 36


def tenant_label(host: str, suffix: str) -> str | None:
    host, suffix = host.lower().strip("."), suffix.lower().strip(".")
    if not host.endswith("." + suffix):
        return None
    rest = host[: -len(suffix) - 1]
    return rest.rsplit(".", 1)[-1] or None


def platform_table(cands: pd.DataFrame, summ: dict[str, dict[str, object]]) -> pd.DataFrame:
    host_col = "url_host_name" if "url_host_name" in cands else "host"
    plat = cands[cands["sample"].astype(str).str.startswith("platform:")].copy()
    plat["suffix"] = plat["sample"].astype(str).str.split(":", n=1).str[1]
    plat["tenant"] = [tenant_label(h, s) for h, s in zip(plat[host_col].astype(str), plat["suffix"], strict=True)]
    target: dict[str, int] = {}
    need_home: dict[str, int] = {}
    rg_read: dict[str, int] = {}
    rg_avail: dict[str, int] = {}
    for sm in summ.values():
        for k, v in (((sm.get("target") or {}).get("platform")) or {}).items():  # type: ignore[union-attr]
            target[k] = target.get(k, 0) + int(v)
        for k, v in (sm.get("platform_row_groups") or {}).items():  # type: ignore[union-attr]
            rg_read[k] = rg_read.get(k, 0) + int(v.get("read") or 0)
            need_home[k] = need_home.get(k, 0) + int(v.get("need_home") or 0)
            rg_avail[k] = rg_avail.get(k, 0) + int(v.get("available") or 0)
    if "is_homepage" in plat:
        home: pd.Series | None = plat["is_homepage"].astype(bool)
    elif "url" in plat or "url_raw" in plat:
        home = plat["url" if "url" in plat else "url_raw"].astype(str).str.match(r"^https?://[^/?#]+/?$")
    else:
        home = None
    rows = []
    for suffix in sorted(set(plat["suffix"]) | set(target)):
        part = plat[plat["suffix"] == suffix]
        ten = part["tenant"].dropna()
        rows.append({
            "home_share": round(float(home[part.index].mean()), 3) if home is not None and len(part) else None,
            "home_target": round(need_home[suffix] / target[suffix], 3) if need_home.get(suffix) and target.get(suffix)
            else None,
            "platform": suffix,
            "target": target.get(suffix, 0),
            "candidates": len(part),
            "tenants": int(ten.nunique()),
            "first_chars": int(ten.str[0].nunique()) if len(ten) else 0,
            "tenant_range": f"{ten.min()[:2]}..{ten.max()[:2]}" if len(ten) else "",
            "rg_read": rg_read.get(suffix, 0),
            "rg_available": rg_avail.get(suffix, 0),
        })
    out = pd.DataFrame(rows).set_index("platform") if rows else pd.DataFrame()
    if len(out):
        out["share_pool"] = (out["candidates"] / max(out["candidates"].sum(), 1)).round(3)
        out["share_target"] = (out["target"] / max(out["target"].sum(), 1)).round(3)
        out["deficit"] = out["candidates"] < out["target"]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=None)
    ap.add_argument("--config", type=Path, default=Path("configs/corpus_v2.yaml"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    try:
        df, tab = stratum_table(cfg)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    print(f"файлов: {df['_file'].nunique()}, кандидатов после канонизации: {len(df)}")
    print(f"доля главных страниц среди всех: {df['is_homepage'].mean():.3f}")
    print(f"is_platform_hosted (любая платформа PSL): {df['is_platform_hosted'].mean():.3f}")
    print(tab.to_string())
    tld = df["host"].str.rsplit(".", n=1).str[-1]
    general = df[df["sample"] == "general"]
    first = general["etld1_icann"].str[0]
    print(f"\nразнообразие общей выборки: TLD {tld[df['sample'] == 'general'].nunique()}, "
          f"первых букв домена {first.nunique()}; топ-5 TLD:")
    print(tld[df["sample"] == "general"].value_counts(normalize=True).head(5).round(3).to_string())
    plat = df[df["stratum"] == "platform"]
    if len(plat):
        print("\nплатформы в страте platform (ключ: число URL):")
        print(plat["platform_key"].value_counts().to_string())
    print("\nпо краулам (страта × выборка):")
    print(df.groupby(["_crawl", "stratum"]).size().unstack(fill_value=0).to_string())
    meta_path = cfg.benign_cc.out_dir / "_meta.json"
    summ = json.loads(meta_path.read_text(encoding="utf-8")).get("crawl_summary", {}) if meta_path.exists() else {}
    ptab = platform_table(df, summ)
    if len(ptab):
        print(f"\nплатформенная выборка (first_chars — различных первых символов имени арендатора из {ALPHABET}; "
              "rg — row group прочитано/доступно, сумма по краулам; deficit — кандидатов меньше цели):")
        print(ptab.to_string())
        short = ptab.index[ptab["deficit"]].tolist()
        if short:
            print(f"ДЕФИЦИТ по платформам (кандидатов меньше суммы целей): {short} — "
                  "в build_corpus недостача покроется другими платформами, а доля этих платформ в benign будет "
                  "ниже, чем в фишинге (риск: платформа как признак класса)")
    if summ:
        print("\nцели месяца и запас общей выборки (из _meta.json):")
        for cid, sm in summ.items():
            t = sm.get("target") or {}
            print(f"  {cid} {sm.get('month')}: row groups {sm.get('general_row_groups')}/{sm.get('row_groups_total')}, "
                  f"supply {sm.get('general_supply')} vs target "
                  f"{ {k: t.get(k) for k in ('home', 'deep', 'popular')} }, enough={sm.get('general_enough')}, "
                  f"platforms {sum((sm.get('platform_supply') or {}).values())}/{sum((t.get('platform') or {}).values())}, "
                  f"{sm.get('seconds')} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
