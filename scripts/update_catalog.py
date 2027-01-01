#!/usr/bin/env python3
"""Multi-source safe catalog updater for Yarn Model Hub.

Runs unattended in GitHub Actions (or locally) using Python stdlib only:
1. Refreshes download counts and MoE flags for tracked models via Hugging Face API.
2. Discovers new safe weight quantizations (GGUF, Basalt, Strata, MLX, and abliterated/uncensored)
   from trusted organizations AND reputable community repos (>= 200 downloads or >= 10 likes).
   Strictly rejects executable pickle weights (.bin, .pt, .pkl) and custom code files.
3. Reads public leaderboards (LMArena, Epoch AI GPQA Diamond) for the scores.
4. Sanitizes impossible quantizations (< 1 bit/param) and runs Yarn's 162-config layout validator
   before atomically updating hub/seed_data.json.
"""

import argparse
import csv
import html
import io
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import hub_data  # noqa: E402

SEED_FILE = ROOT / "hub" / "seed_data.json"
USER_AGENT = "Yarn-CatalogUpdater/1.0"

# Trusted labs, quantizers, engine providers, and known uncensored/abliterated creators
TRUSTED_ORGS = {
    "unsloth", "bartowski", "mradermacher", "ggml-org", "mlx-community",
    "MaziyarPanahi", "Qwen", "ibm-granite", "LiquidAI", "RedHatAI",
    "openbmb", "arcee-ai", "nvidia", "meta-llama", "mistralai",
    "deepseek-ai", "google", "Xylolabs", "AtomicChat", "ornith-ai",
    "huihui-ai", "HauhauCS", "DavidAU", "mlabonne", "QuantFactory",
    "strata-engine", "jesdga", "hugging-quants", "casperhansen",
    "turboderp", "TechxGenus", "QuantTrio", "ISTA-DASLab",
}

# Pure weight formats only — never executable pickle (.bin, .pt, .pkl, .ckpt)
SAFE_WEIGHT_EXTS = (".gguf", ".basalt", ".strata", ".safetensors")
UNSAFE_EXTS = (".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".py")

MIN_COMMUNITY_DOWNLOADS = 200
MIN_COMMUNITY_LIKES = 10

QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_(?:XL|L|M|S|XS|XXS))?|0|1)|"
    r"NVFP4|MXFP4|MXFP8|FP8|BF16|FP16|F16|F32|AWQ|GPTQ|EXL[23]|INT4|INT8|[234568]bit(?:[-_]text)?|Q4|Q6|Q8))(?:[-_.]|$)",
    re.IGNORECASE,
)


def fetch_json(url, headers=None, timeout=20):
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    return json.loads(hub_data._fetch_bytes(url, req_headers, timeout).decode("utf-8"))


def normalize_name(text):
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def is_uncensored_repo(repo_id):
    low = str(repo_id or "").lower()
    return any(tok in low for tok in ("abliterat", "uncensor", "heretic", "obliterat", "unbound", "lexi"))


def classify_engine(filename, repo_id="", unc=False):
    low = filename.lower()
    rlow = str(repo_id or "").lower()
    owner = repo_id.split("/")[0] if "/" in repo_id else ""
    if low.endswith(".basalt"):
        return ("b", "Basalt")
    if low.endswith(".strata"):
        return ("b", "Strata")
    if low.endswith(".safetensors") and ("basalt" in rlow or "strata" in rlow):
        return (None, None)  # helper files of those engines, not a version of the model
    if low.endswith(".gguf"):
        return ("g", "GGUF · uncensored" if unc else "GGUF")
    if low.endswith(".safetensors"):
        if owner == "mlx-community" or "mlx" in rlow:
            return ("b", "MLX (Apple)")
        if owner == "RedHatAI":
            return ("b", "Red Hat")
        if "awq" in rlow:
            return ("b", "AWQ")
        if "gptq" in rlow:
            return ("b", "GPTQ")
        if "exl2" in rlow or "exl3" in rlow:
            return ("b", "EXL2")
        if owner in ("Qwen", "nvidia", "meta-llama", "mistralai", "deepseek-ai", "google", "ibm-granite", "LiquidAI", "openbmb", "arcee-ai"):
            return ("b", "Official")
        return ("b", "vLLM / SGLang")
    return (None, None)


def extract_quant(filename, repo_id=""):
    for text in (filename, repo_id.split("/")[-1]):
        m = QUANT_RE.search(text)
        if m:
            q = m.group(1)
            up = q.upper()
            if up.startswith("UD-"):
                return up[3:]
            if "bit" in q.lower():
                return q.lower()
            return up
    return None


def inspect_safe_repo(repo_id):
    """Return (quants, modules) for a safe repo, or ([], {}) if unsafe/untrusted."""
    try:
        info = fetch_json(f"https://huggingface.co/api/models/{repo_id}?blobs=true", timeout=15)
    except Exception:
        return [], {}

    owner = repo_id.split("/")[0] if "/" in repo_id else ""
    downloads = int(info.get("downloads") or 0)
    likes = int(info.get("likes") or 0)
    if owner not in TRUSTED_ORGS:
        if downloads < MIN_COMMUNITY_DOWNLOADS and likes < MIN_COMMUNITY_LIKES:
            return [], {}

    siblings = info.get("siblings") or []
    # Reject any community repo containing executable pickle or python files
    if owner not in TRUSTED_ORGS:
        for s in siblings:
            rname = str(s.get("rfilename") or "").lower()
            if rname.endswith(UNSAFE_EXTS):
                return [], {}

    # Group split shards (e.g. -00001-of-00003.gguf or model-00001-of-00004.safetensors)
    # by (quant, format) and capture MTP/DFlash/mmproj
    grouped = {}
    mods = {}
    unc = is_uncensored_repo(repo_id)
    for s in siblings:
        rname = str(s.get("rfilename") or "")
        low = rname.lower()
        if not low.endswith(SAFE_WEIGHT_EXTS):
            continue
        lfs = s.get("lfs") or {}
        size_bytes = int(s.get("size") or lfs.get("size") or 0)
        if "mmproj" in low:
            mods.setdefault("mmproj", {"rfilename": rname, "size": size_bytes, "repo": repo_id})
            continue
        if re.search(r"(^|[-_./])(d?mtp\d*)", low):
            mods.setdefault("mtp", {"rfilename": rname, "size": size_bytes, "repo": repo_id})
            continue
        if re.search(r"(^|[-_./])(ple|loop)([-_.]|$)", low):
            continue  # pieces Strata reads next to the model, not a version of it
        if re.search(r"(dflash|dfly)", low):
            mods.setdefault("dflash", {"rfilename": rname, "size": size_bytes, "repo": repo_id})
            continue
        code, fmt = classify_engine(rname, repo_id=repo_id, unc=unc)
        if not code:
            continue
        q = extract_quant(Path(rname).name, repo_id=repo_id)
        if low.endswith(".strata"):
            tier = re.search(r"(compact|balanced|ultra|maximum)(-v\d+)?", Path(rname).name, re.IGNORECASE)
            if tier:
                q = tier.group(1).capitalize() + (tier.group(2) or "").lower()
        if not q:
            if low.endswith(".safetensors"):
                q = "BF16"
            else:
                continue
        if size_bytes <= 0:
            continue
        stem = re.sub(r"[-_.]\d{5}-of-\d{5}(?=\.)", "", rname)
        if low.endswith(".safetensors"):
            stem = rname.rsplit("/", 1)[0] if "/" in rname else ""  # a folder is one model
        key = (q, code, fmt, stem)
        grouped[key] = grouped.get(key, 0) + size_bytes

    out = []
    smallest = {}
    for (q, code, fmt, _stem), total_bytes in grouped.items():
        smallest[(q, code, fmt)] = min(total_bytes, smallest.get((q, code, fmt), total_bytes))
    for (q, code, fmt), total_bytes in smallest.items():
        gb = round(total_bytes / 1e9, 1)
        if gb <= 0:
            continue
        out.append([q, gb, code, repo_id, fmt])
    return out, mods


# ---- New releases from the labs already in the catalog -------------------------------------------

CHAT_PIPELINES = {"text-generation", "image-text-to-text", "any-to-any"}
NOT_A_MODEL_RE = re.compile(
    r"gguf|awq|gptq|fp8|nvfp4|mxfp4|int[48]|[0-9]bit|mlx|onnx|qat|[-_.](base|draft|mtp|assistant|dflash|dspark|eagle3?)"
    r"([-_.]|$)|guard|embed|rerank|reward|merge|dspine|stage[0-9]|pretrain|ocr|[-_]pe[-_]|tiny-random",
    re.IGNORECASE,
)
RECENT_DAYS = 60
MAX_NEW_MODELS = 40
RECHECK_DAYS = 548  # the graph shows eighteen months of releases
PLAIN_REPOS = 6
UNCENSORED_REPOS = 10


def _days_before(date_text, days):
    stamp = time.mktime(time.strptime(date_text, "%Y-%m-%d")) - days * 86400
    return time.strftime("%Y-%m-%d", time.localtime(stamp))


def _list_models(params):
    return fetch_json("https://huggingface.co/api/models?" + urllib.parse.urlencode(params), timeout=20)


# Words a repository may add to a model's name and still publish that same model.
VARIANT_WORD = re.compile(
    r"^(gguf|basalt|strata|mlx|abliterated|uncensored|heretic|obliterated|unbound|i1|imatrix|ud|gsq|rco|apex|"
    r"qat|mtp|hauhaucs|aggressive|balanced|compact|ultra|v\d+|i?q\d+|k|xs|xxs|s|m|l|xl|nl|\d+bit|"
    r"int4|int8|nvfp4|mxfp4|mxfp8|fp8|awq|gptq|exl[23]|dflash\d*)$"
)


def same_model(repo_id, name):
    """True when `repo_id` is a version of the model called `name`, not a finetune or a merge of it."""
    slug, name = repo_id.split("/")[-1].lower(), name.lower()
    at = slug.find(name)
    if at < 0:
        return False
    before, after = slug[:at], slug[at + len(name):]
    if before and not re.fullmatch(r"(huihui|openai|qwen|google|mistralai|deepseek-ai|nvidia|zai-org)[-_]", before):
        return False
    if after and after[0] not in "-_.":
        return False
    return all(VARIANT_WORD.match(word) for word in re.split(r"[-_.]", after) if word)


def _quantizations(model):
    """Safe weights published for this model, by anyone: (entries, uncensored entries, modules, repos read)."""
    name = model["id"].split("/")[-1]
    found = _list_models({"search": name, "sort": "downloads", "direction": "-1", "limit": 200, "full": "true"})
    seen = dict(model.get("seen") or {})
    listed = {v[3] for v in (model.get("v") or []) + (model.get("vU") or []) if len(v) > 3}
    usable, known_now = [], {}
    for item in found:
        repo_id = item.get("id") or ""
        popular = (int(item.get("downloads") or 0) >= MIN_COMMUNITY_DOWNLOADS
                   or int(item.get("likes") or 0) >= MIN_COMMUNITY_LIKES)
        changed = str(item.get("lastModified") or "")
        if repo_id == model["id"] or not same_model(repo_id, name) or (repo_id in seen and seen[repo_id] == changed):
            continue
        if repo_id not in seen and repo_id in listed:
            known_now[repo_id] = changed  # already in the catalog
            continue
        if popular or repo_id.split("/")[0] in TRUSTED_ORGS:
            usable.append(repo_id)
            known_now[repo_id] = changed
    plain = [r for r in usable if not is_uncensored_repo(r)][:PLAIN_REPOS]
    unc = [r for r in usable if is_uncensored_repo(r)][:UNCENSORED_REPOS]
    out, out_unc, mods = [], [], {}
    for repo_id in plain + unc:
        entries, repo_mods = inspect_safe_repo(repo_id)
        for key, value in repo_mods.items():
            mods.setdefault(key, value)
        (out_unc if is_uncensored_repo(repo_id) else out).extend(entries)
    left_out = set(usable) - set(plain + unc)
    return out, out_unc, mods, {r: d for r, d in known_now.items() if r not in left_out}


def _add_quants(model, entries, unc_entries, mods, read=None):
    if read:
        model["seen"] = {**(model.get("seen") or {}), **read}
    added = 0
    B = model.get("B") or 0
    for key, new in (("v", entries), ("vU", unc_entries)):
        bucket = list(model.get(key) or [])
        pairs = {(v[0], v[4]) for v in bucket if len(v) >= 5}
        for entry in new:
            q, gb, fmt = entry[0], entry[1], entry[4]
            if B >= 1 and not 1.0 <= gb * 8.0 / B <= 20:
                continue  # no file of that size can be this model
            if (q, fmt) in pairs:
                # For Basalt and Strata, a lighter file of the same quantization takes the place.
                at = next(i for i, v in enumerate(bucket) if len(v) >= 5 and (v[0], v[4]) == (q, fmt))
                if fmt not in ("Basalt", "Strata") or gb >= bucket[at][1] * 0.97:
                    continue
                del bucket[at]
            bucket.append(entry)
            pairs.add((q, fmt))
            added += 1
        model[key] = sorted(bucket, key=lambda v: v[1])
    if mods:
        model["mods"] = {**mods, **(model.get("mods") or {})}
    model["unc"] = bool(model.get("vU"))
    if not model.get("base"):
        names = [v[0] for v in model["v"]]
        model["base"] = "Q4_K_M" if "Q4_K_M" in names else (names[len(names) // 2] if names else None)
    return added


def _new_entry(summary, lab):
    """Catalog entry for a release not seen before (no benchmark score: never invented)."""
    model_id = summary["id"]
    info = fetch_json(f"https://huggingface.co/api/models/{model_id}?blobs=true", timeout=15)
    total = (info.get("safetensors") or {}).get("total") or 0
    if total < 5e8:
        return None
    B = round(total / 1e9, 1)
    name = model_id.split("/")[-1]
    moe = hub_data._detect_moe_from_hf(model_id)
    active = re.search(r"(?:-|\dB)A(\d+(?:\.\d+)?)B(?:-|$)", name)
    A = float(active.group(1)) if active else B
    template = str((info.get("config") or {}).get("tokenizer_config") or "")
    entry = {
        "id": model_id, "n": name.replace("-", " "), "short": name.replace("-", " "),
        "fam": lab.get("fam") or model_id.split("/")[0], "logoKey": lab.get("logoKey") or "",
        "d": str(summary.get("createdAt") or "")[:10], "B": B, "A": A, "act": round(min(1.0, A / B), 4),
        "moe": bool(moe or active), "img": summary.get("pipeline_tag") != "text-generation",
        "tool": "tools" in template, "sc": None, "est": None, "ev": [], "champ": False, "h": 0,
        "base": None, "v": [], "vU": [], "unc": False, "dl": int(summary.get("downloads") or 0),
        "local": True,
        "from_base": next((t.split(":")[-1] for t in summary.get("tags") or []
                           if t.startswith("base_model:") and "/" in t.split(":")[-1]), None),
    }
    _add_quants(entry, *_quantizations(entry))
    return entry


def discover_releases(catalog, progress=lambda text: None):
    """Add recent releases and new quantizations to a catalog. Returns (catalog, counts)."""
    from concurrent.futures import ThreadPoolExecutor

    known = {}
    for key in ("ALLM", "NOF", "M"):
        for m in catalog.get(key, []):
            if m.get("id"):
                known[m["id"]] = dict(m)
    in_main = {m.get("id") for m in catalog.get("M", [])}
    labs = {}
    for m in sorted(known.values(), key=lambda m: m.get("d", "")):
        labs[m["id"].split("/")[0]] = {"fam": m.get("fam"), "logoKey": m.get("logoKey")}
    names = {normalize_name(m["id"].split("/")[-1]) for m in known.values()}
    newest = max((m.get("d", "") for m in known.values() if not m.get("local")), default="")
    since = _days_before(newest or time.strftime("%Y-%m-%d"), RECENT_DAYS)
    counts = {"new": 0, "quants": 0, "errors": 0}

    def attempt(job, *args):
        try:
            return job(*args)
        except urllib.error.HTTPError as err:
            if err.code not in (401, 403, 404):
                counts["errors"] += 1
        except Exception:
            counts["errors"] += 1

    with ThreadPoolExecutor(max_workers=6) as pool:
        progress(f"Looking for new releases from {len(labs)} labs on Hugging Face…")
        listings = pool.map(lambda org: attempt(_list_models, {
            "author": org, "sort": "createdAt", "direction": "-1", "limit": 25, "full": "true"}), sorted(labs))
        # Trending releases bring in labs the catalog does not know yet.
        trending = attempt(_list_models, {"sort": "trendingScore", "direction": "-1", "limit": 100, "full": "true"})
        fresh, seen = [], set()
        for items in [*listings, trending]:
            for x in items or []:
                model_id = x.get("id") or ""
                name = model_id.split("/")[-1]
                if (model_id in seen or model_id in known or normalize_name(name) in names or NOT_A_MODEL_RE.search(name)
                        or x.get("pipeline_tag") not in CHAT_PIPELINES
                        or str(x.get("createdAt") or "")[:10] < since
                        or (int(x.get("downloads") or 0) < 500 and int(x.get("likes") or 0) < 30)
                        or any(t.startswith("base_model:quantized:") for t in x.get("tags") or [])):
                    continue
                seen.add(model_id)
                fresh.append(x)
        fresh.sort(key=lambda x: x.get("createdAt") or "", reverse=True)
        fresh = fresh[:MAX_NEW_MODELS]

        progress(f"Reading {len(fresh)} new model(s)…")
        for entry in pool.map(lambda x: attempt(_new_entry, x, labs.get(x["id"].split("/")[0], {})), fresh):
            if entry:
                known[entry["id"]] = entry
                counts["new"] += 1
                counts["quants"] += len(entry["v"]) + len(entry["vU"])

        oldest = _days_before(time.strftime("%Y-%m-%d"), RECHECK_DAYS)
        just_read = {x["id"] for x in fresh}
        older = [m for m in known.values() if m["id"] not in just_read
                 and m.get("d", "") >= (oldest if m.get("sc") is not None else since)]
        older.sort(key=lambda m: m.get("d", ""), reverse=True)
        for done, (model, found) in enumerate(zip(older, pool.map(lambda m: attempt(_quantizations, m), older))):
            progress(f"Looking for versions of each model… {done + 1}/{len(older)}")
            if found:
                counts["quants"] += _add_quants(model, *found)

    out = dict(catalog)
    ranked = sorted(known.values(), key=lambda m: m.get("d", ""), reverse=True)
    out["M"] = [m for m in ranked if m["id"] in in_main or m.get("v")]
    out["NOF"] = [m for m in ranked if not (m["id"] in in_main or m.get("v"))]
    out["ALLM"] = ranked
    return out, counts


# ---- Benchmark scores ------------------------------------------------------------------------

BOARD_URLS = {
    "arena": "https://llmrun.dev/benchmark/lmarena-text",
    "gpqa": "https://epoch.ai/benchmarks/gpqa-diamond",
}
BOARD_NAMES = {"arena": "LMArena", "gpqa": "Epoch AI"}


def _score_name(text):
    return re.sub(r"[^a-z0-9.]+", "", str(text or "").lower())


def _fetch_text(url):
    return hub_data._fetch_bytes(url, {"User-Agent": USER_AGENT}, 60).decode("utf-8")


def _board_arena():
    out = {}
    for row in re.findall(r"<tr data-row-href=\"/model/[^>]*>(.*?)</tr>", _fetch_text(BOARD_URLS["arena"]), re.S):
        name = re.search(r'href="/model/[^"]*">([^<]+)</a>', row)
        rating = re.search(r'tabular-nums">([\d.]+)</span>', row.split("</a>", 1)[-1])
        if name and rating:
            label = html.unescape(name.group(1)).strip()
            out[_score_name(label)] = (label, float(rating.group(1)))
    return out


def _board_gpqa():
    out = {}
    rows = csv.DictReader(io.StringIO(_fetch_text("https://epoch.ai/data/benchmarks.csv")))
    for row in rows:
        if row.get("task") != "GPQA diamond" or not row.get("Best score (across scorers)"):
            continue
        key = _score_name(row.get("Model"))
        value = round(float(row["Best score (across scorers)"]) * 100, 2)
        if key and value > out.get(key, ("", 0))[1]:
            out[key] = (row["Model"], value)
    return out


def _converter(models, board):
    """Board value -> catalog score, read off the pairs the catalog already holds (never guessed)."""
    pairs = {}
    for m in models:
        for e in m.get("ev") or []:
            if e.get("board") == board and e.get("on_scale") is not None:
                pairs[e["value"]] = e["on_scale"]
    xs = sorted(pairs)
    ys, top = [], 0.0
    for x in xs:
        top = max(top, pairs[x])
        ys.append(top)

    def convert(value):
        if len(xs) < 2:
            return None
        if value <= xs[0]:
            return ys[0]
        for i in range(1, len(xs)):
            if value <= xs[i]:
                share = (value - xs[i - 1]) / (xs[i] - xs[i - 1])
                return round(ys[i - 1] + (ys[i] - ys[i - 1]) * share, 1)
        return ys[-1]

    return convert


def combine_score(by_board):
    if "arena" in by_board and "gpqa" in by_board:
        return round(0.6 * by_board["arena"] + 0.4 * by_board["gpqa"], 1)
    return by_board.get("arena", by_board.get("gpqa"))


def refresh_scores(catalog, progress=lambda text: None):
    """Read the public leaderboards again. Returns (number of scores changed, sources unreachable)."""
    models = catalog.get("ALLM", [])
    boards, down = {}, []
    for board, read in (("arena", _board_arena), ("gpqa", _board_gpqa)):
        progress(f"Reading scores from {BOARD_NAMES[board]}…")
        try:
            rows = read()
            if not rows:
                raise ValueError("empty leaderboard")
            boards[board] = (rows, _converter(models, board))
        except Exception:
            down.append(BOARD_NAMES[board])

    changed = {}
    for m in models:
        ev = [dict(e) for e in m.get("ev") or []]
        dirty = False
        for board, (rows, convert) in boards.items():
            old = next((e for e in ev if e.get("board") == board), None)
            # An entry chosen before keeps its name; otherwise only an exact model name counts.
            names = [old["name"]] if old else [m["id"].split("/")[-1], m.get("n")]
            found = next((rows[k] for k in map(_score_name, names) if k in rows), None)
            if not found or (old and abs(old["value"] - found[1]) < 0.05):
                continue
            score = convert(found[1])
            if score is None:
                continue
            new = {"board": board, "name": found[0], "value": found[1], "on_scale": score, "url": BOARD_URLS[board]}
            if old:
                ev[ev.index(old)] = new
            else:
                ev.append(new)
            dirty = True
        if not dirty:
            continue
        update = {"ev": [e for e in ev if e.get("board") != "sibling"]}
        score = combine_score({e["board"]: e["on_scale"] for e in update["ev"] if e.get("on_scale") is not None})
        if score is not None:
            update["sc"], update["est"] = score, "converted"
        changed[m["id"]] = update

    for key in ("M", "NOF", "ALLM"):
        catalog[key] = [{**m, **changed.get(m.get("id"), {})} for m in catalog.get(key, [])]
    return len(changed), down


def generation(model):
    """("Qwen", "qwen4") for Qwen4-35B-A3B: the family and the release line, sizes left out."""
    name = model["id"].split("/")[-1]
    name = re.sub(r"(?i)[-_ ]a?\d+(\.\d+)?[bm](a\d+b)?(?=[-_ ]|$)", "", name)
    line = re.match(r"^\D*?\d+(\.\d+)?", name)
    return model.get("fam"), (line.group(0) if line else name).lower().replace(" ", "-")


def size_exponent(tested):
    """How fast the score grows with size inside one generation, measured on the tested models."""
    slopes = [math.log(b["sc"] / a["sc"]) / math.log(b["B"] / a["B"])
              for a in tested for b in tested if b["B"] > a["B"] * 1.5 and generation(a) == generation(b)]
    return statistics.median(slopes) if slopes else 0.0


def estimate_scores(catalog):
    """A model no site has tested gets an estimate, marked as such, until a real score appears.

    A model built from a tested one takes its score. Otherwise: the nearest size of the same
    generation (Qwen4, Qwen3.5…), moved up or down by what size is worth on the tested models;
    failing that, of the same family, then of any family. A family's sizes stay in order.
    """
    models = catalog.get("ALLM", [])
    real = {m["id"]: m for m in models if m.get("sc") and m.get("B") and m.get("est") != "estimate"}
    if not real:
        return 0
    tested = list(real.values())
    exponent = size_exponent(tested)
    guesses = {}
    for m in models:
        if m["id"] in real or (m.get("sc") is not None and m.get("est") != "estimate"):
            continue
        size = max(m.get("B") or 1, 0.1)
        source = real.get(m.get("from_base"))
        score = source["sc"] if source else None
        if source is None:
            family = [r for r in tested if r.get("fam") == m.get("fam")]
            line = [r for r in family if generation(r) == generation(m)]
            source = min(line or family or tested,
                         key=lambda r: (abs(math.log(r["B"] / size)), -int(str(r.get("d") or "0").replace("-", "") or 0)))
            score = source["sc"] * (size / source["B"]) ** exponent
            score = round(min(score, 1.15 * max(r["sc"] for r in family or tested)), 1)
        guesses[m["id"]] = {"sc": score, "est": "estimate", "guess_from": source["id"]}
    for key in ("M", "NOF", "ALLM"):
        catalog[key] = [{**m, **guesses.get(m.get("id"), {})} for m in catalog.get(key, [])]
    return len(guesses)


def main():
    parser = argparse.ArgumentParser(description="Update Yarn Model Hub catalog safely.")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing seed_data.json")
    parser.add_argument("--limit", type=int, default=40, help="Max models/repos per discovery query")
    args = parser.parse_args()

    catalog = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    catalog, releases = discover_releases(catalog, progress=print)
    print(f"[catalog] releases: {releases}")
    print("[catalog] scores changed: %d, unreachable: %s" % refresh_scores(catalog, progress=print))
    print(f"[catalog] estimated scores: {estimate_scores(catalog)}")
    models = [dict(m) for m in catalog.get("M", [])]

    # 1. Refresh download counts & MoE status for newest/top tracked models
    tracked = sorted(models, key=lambda m: (m.get("d", ""), m.get("dl", 0)), reverse=True)[: args.limit]
    meta_updated = 0
    for m in tracked:
        rid = m.get("id")
        if not rid or "/" not in rid:
            continue
        try:
            info = fetch_json(f"https://huggingface.co/api/models/{rid}", timeout=10)
            if isinstance(info.get("downloads"), int):
                m["dl"] = max(int(m.get("dl") or 0), info["downloads"])
            if m.get("moe") is None:
                moe = hub_data._detect_moe_from_hf(rid)
                if moe is not None:
                    m["moe"] = moe
            meta_updated += 1
        except Exception:
            continue

    candidate = dict(catalog)
    candidate["M"] = hub_data._sanitize_models(models)
    fresh = {m["id"]: m for m in candidate["M"]}
    candidate["ALLM"] = [fresh.get(m["id"], m) for m in candidate.get("ALLM", [])]
    candidate["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    # 4. Validate across all 162 GPU x RAM x viewport configurations
    ok, report = hub_data.validate_layout_162(candidate)
    print(
        f"[catalog] meta_updated={meta_updated} "
        f"validation={ok} ({report})"
    )
    if not ok:
        print(f"[error] Validation failed: {report}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        print("[dry-run] Skipping write to seed_data.json.")
        return

    tmp = SEED_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(candidate, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, SEED_FILE)
    print(f"[catalog] Saved updated catalog to {SEED_FILE}")


if __name__ == "__main__":
    main()
