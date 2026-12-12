from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BRANDS = ("paypal", "apple", "microsoft", "netflix", "amazon", "halyk", "kaspi", "dhl", "chase", "outlook")
PHISH_WORDS = ("secure", "login", "verify", "account", "update", "signin", "support", "billing", "auth", "confirm")
BENIGN_WORDS = ("news", "blog", "shop", "docs", "travel", "sport", "recipes", "music", "school", "garden",
                "photo", "health", "tech", "books", "city", "market", "forum", "wiki", "games", "weather")
TLDS_PHISH = ("com", "xyz", "top", "online", "info", "shop", "click", "live")
TLDS_BENIGN = ("com", "org", "net", "kz", "ru", "de", "io", "edu")
PLATFORMS = ("pages.dev", "vercel.app", "github.io", "netlify.app")


def _months(start: str = "2025-10", n: int = 12) -> list[str]:
    return [str(p) for p in pd.period_range(start, periods=n, freq="M")]


def make_corpus(*, n_months: int = 12, phish_per_month: int = 40, ratio: int = 2, seed: int = 42,
                start: str = "2025-10") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    months = _months(start, n_months)
    for mi, month in enumerate(months):
        drift = mi / max(n_months - 1, 1)
        n_ph = 0
        d = 0
        while n_ph < phish_per_month:
            brand = BRANDS[int(rng.integers(0, len(BRANDS) if drift > 0.5 else 5))]
            word = PHISH_WORDS[int(rng.integers(0, len(PHISH_WORDS)))]
            platform = rng.random() < 0.35
            camouflaged = rng.random() < 0.3
            if platform:
                suffix = PLATFORMS[int(rng.integers(0, len(PLATFORMS)))]
                host = f"{brand}-{word}-{mi}-{d}.{suffix}"
                icann = suffix
                private = host
            elif camouflaged:
                w = BENIGN_WORDS[int(rng.integers(0, len(BENIGN_WORDS)))]
                reg = f"{w}{int(rng.integers(1, 99))}p{mi}d{d}.com"
                host = f"www.{reg}" if rng.random() < 0.5 else reg
                icann = private = reg
            else:
                tld = TLDS_PHISH[int(rng.integers(0, len(TLDS_PHISH)))]
                reg = f"{word}-{brand}{int(rng.integers(10, 999))}m{mi}d{d}.{tld}"
                host = (f"{brand}.{reg}" if rng.random() < 0.5 else reg)
                icann = private = reg
            for _ in range(int(rng.integers(1, 5))):
                if n_ph >= phish_per_month:
                    break
                homepage = rng.random() < 0.3
                path = "/" if homepage else (f"/{word}/{brand}/index.php?id={int(rng.integers(1e5, 1e6))}"
                                             if drift < 0.5 else f"/{brand}-{word}/{int(rng.integers(1e3, 1e4))}/")
                rows.append({"url_canonical": f"https://{host}{path}", "label": 1, "month": month,
                             "host": host, "etld1_icann": icann, "etld1_private": private,
                             "is_homepage": homepage, "is_platform_hosted": platform, "benign_stratum": None})
                n_ph += 1
            d += 1
        n_bn = 0
        d = 0
        while n_bn < ratio * phish_per_month:
            platform = rng.random() < 0.15
            w1 = BENIGN_WORDS[int(rng.integers(0, len(BENIGN_WORDS)))]
            w2 = BENIGN_WORDS[int(rng.integers(0, len(BENIGN_WORDS)))]
            if platform:
                suffix = PLATFORMS[int(rng.integers(0, len(PLATFORMS)))]
                host = f"{w1}{w2}-{mi}-{d}.{suffix}"
                icann, private, stratum = suffix, host, "platform"
            else:
                tld = TLDS_BENIGN[int(rng.integers(0, len(TLDS_BENIGN)))]
                if rng.random() < 0.25:
                    reg = f"{w1}{w2}.{tld}"
                else:
                    reg = f"{w1}{w2}{int(rng.integers(1, 99))}m{mi}d{d}.{tld}"
                host = f"www.{reg}" if rng.random() < 0.6 else reg
                icann, private = reg, reg
                stratum = "popular" if rng.random() < 0.6 else "longtail"
            for _ in range(int(rng.integers(1, 5))):
                if n_bn >= ratio * phish_per_month:
                    break
                homepage = rng.random() < 0.3
                if homepage:
                    path = "/"
                elif rng.random() < 0.2:
                    word = PHISH_WORDS[int(rng.integers(0, len(PHISH_WORDS)))]
                    path = f"/{word}/{w1}?next=/{w2}"
                else:
                    path = f"/{w2}/{w1}-{int(rng.integers(1, 500))}.html"
                rows.append({"url_canonical": f"https://{host}{path}", "label": 0, "month": month,
                             "host": host, "etld1_icann": icann, "etld1_private": private,
                             "is_homepage": homepage, "is_platform_hosted": platform, "benign_stratum": stratum})
                n_bn += 1
            d += 1
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("int8")
    df["first_seen_ts"] = pd.to_datetime(df["month"] + "-15", utc=True)
    return df.drop_duplicates("url_canonical").reset_index(drop=True)


def write_corpus(path: Path, **kwargs: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    make_corpus(**kwargs).to_parquet(path, index=False)  # type: ignore[arg-type]
    return path
