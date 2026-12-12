from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import yaml

CACHE_DIR = "data/external/.tranco"


class ListNotPublishedError(RuntimeError):
    pass


_ID_LINE = re.compile(r'^(\s*tranco_list_id:\s*)(["\']?)[^"\'#\n]*\2(.*)$', re.MULTILINE)


def write_list(domains: Sequence[str], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{i},{d.strip().lower()}\n" for i, d in enumerate(domains, start=1))
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def current_list_id(config_text: str) -> str:
    m = _ID_LINE.search(config_text)
    if not m:
        return ""
    return config_text[m.start():m.end()].split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")


def set_list_id(config_text: str, list_id: str, *, force: bool = False) -> str:
    m = _ID_LINE.search(config_text)
    if not m:
        raise ValueError("tranco_list_id line not found in config")
    current = config_text[m.start():m.end()].split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
    if current not in ("", "FILL_ME", list_id) and not force:
        raise ValueError(f"config already has tranco_list_id={current!r}; use --force to replace")
    return config_text[:m.start()] + f'{m.group(1)}"{list_id}"{m.group(3)}' + config_text[m.end():]


def _default_client(cache_dir: str) -> Any:  # pragma: no cover — сеть
    from tranco import Tranco

    return Tranco(cache=True, cache_dir=cache_dir)


def fetch(day: date, configs: Sequence[Path], *, top_n: int = 1_000_000, force: bool = False,
          client_factory: Callable[[str], Any] = _default_client) -> dict[str, Any]:
    texts = [c.read_text(encoding="utf-8") for c in configs]
    for c, t in zip(configs, texts, strict=True):
        set_list_id(t, "probe", force=True)
        current = current_list_id(t)
        if current not in ("", "FILL_ME") and not force:
            raise ValueError(f"{c}: already has tranco_list_id={current!r}; use --force to replace")
        if yaml.safe_load(t)["inputs"]["tranco"] != yaml.safe_load(texts[0])["inputs"]["tranco"]:
            raise ValueError(f"{c}: inputs.tranco differs from {configs[0]}")
    out = Path(yaml.safe_load(texts[0])["inputs"]["tranco"])
    try:
        lst = client_factory(CACHE_DIR).list(date=day.isoformat())
    except AttributeError as exc:
        raise ListNotPublishedError(
            f"список Tranco на {day.isoformat()} ещё не опубликован (появляется после окончания "
            f"суток по UTC); конфиги не изменены — повторите позже"
        ) from exc
    domains = lst.top(top_n)
    list_id = str(lst.list_id)
    new_texts = [set_list_id(t, list_id, force=force) for t in texts]
    sha = write_list(domains, out)
    for c, t in zip(configs, new_texts, strict=True):
        c.write_text(t, encoding="utf-8")
    meta = {"date": day.isoformat(), "list_id": list_id, "n_domains": len(domains),
            "file": str(out), "sha256": sha, "permalink": f"https://tranco-list.eu/list/{list_id}",
            "configs": [str(c) for c in configs]}
    out.with_name("tranco_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def fetch_list_only(day: date, out: Path, *, top_n: int = 1_000_000,
                    client_factory: Callable[[str], Any] = _default_client) -> dict[str, Any]:
    if out.exists():
        raise FileExistsError(f"{out} already exists; remove it to download again")
    try:
        lst = client_factory(CACHE_DIR).list(date=day.isoformat())
    except AttributeError as exc:
        raise ListNotPublishedError(f"список Tranco на {day.isoformat()} недоступен") from exc
    domains = lst.top(top_n)
    sha = write_list(domains, out)
    meta = {"date": day.isoformat(), "list_id": str(lst.list_id), "n_domains": len(domains), "file": str(out),
            "sha256": sha, "permalink": f"https://tranco-list.eu/list/{lst.list_id}"}
    out.with_name(out.name + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download a dated Tranco list and pin its ID in the corpus config.")
    ap.add_argument("--date", type=date.fromisoformat, default=date(2026, 9, 28))
    ap.add_argument("--config", type=Path, nargs="+",
                    default=[Path("configs/corpus_v2.yaml"), Path("configs/corpus_v2_pre.yaml")])
    ap.add_argument("--top", type=int, default=1_000_000)
    ap.add_argument("--force", action="store_true", help="заменить уже вписанный другой list_id")
    ap.add_argument("--out", type=Path, default=None,
                    help="записать список в этот файл и не трогать конфиги (анализ раннего списка)")
    args = ap.parse_args(argv)
    try:
        if args.out is not None:
            meta = fetch_list_only(args.date, args.out, top_n=args.top)
        else:
            meta = fetch(args.date, args.config, top_n=args.top, force=args.force)
    except (ListNotPublishedError, ValueError, FileExistsError) as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"ошибка: не найден {exc.filename} — запускайте из корня проекта", file=sys.stderr)
        return 2
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
