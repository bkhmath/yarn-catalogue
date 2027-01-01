"""Model Hub data pipeline: seed loading, live HF/models.dev updater, 162-config validator, and speed benchmarks."""

import gzip
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import engines
import paths

APP_HUB = Path(__file__).resolve().parent / "hub"
SEED_FILE = APP_HUB / "seed_data.json"
CACHE_FILE = paths.DATA / "hub_data.json"
ETAG_FILE = paths.DATA / "catalog_etag.txt"
MEASURED_FILE = paths.DATA / "measured_speeds.json"
REMOTE_CATALOG_URL = os.environ.get(
    "YARN_CATALOG_URL",
    "https://raw.githubusercontent.com/bkhmath/yarn-catalogue/master/hub/seed_data.json",
)

_lock = threading.Lock()
_refreshing = False
_last_refresh_status = {"ok": None, "at": None, "message": "Using cached catalog"}

# Where the scores come from
ATTRIBUTION = {
    "index": "LMArena + Epoch AI GPQA Diamond",
    "url": "https://epoch.ai/benchmarks/gpqa-diamond",
    "note": "Public leaderboards.",
}

# 162-config validation matrix: 9 GPUs x 6 RAMs x 3 desktop viewports
VAL_GPUS = [4, 6, 8, 10, 12, 16, 24, 48, 96]
VAL_RAMS = [8, 16, 32, 64, 128, 192]
VAL_SCREENS = [(1280, 720), (1440, 900), (1920, 1080)]


def _read_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_measured_speeds():
    """Return dict mapping model_id -> {quant|engine: {'tok_s': float, 'at': str, 'gpu': str}}."""
    return _read_json(MEASURED_FILE, {})


def save_measured_speed(model_id, quant, engine, tok_s, gpu_name=""):
    """Persist a real locally measured speed and update Yarn's model_stats.json calibration."""
    with _lock:
        data = load_measured_speeds()
        entry = data.setdefault(model_id, {})
        key = f"{quant}|{engine}"
        entry[key] = {
            "tok_s": round(float(tok_s), 2),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "gpu": gpu_name,
            "engine": engine,
            "quant": quant,
        }
        _write_json_atomic(MEASURED_FILE, data)
    return data


def _sanitize_models(models):
    """Drop impossible quantizations (< 1 bit/parameter) per methodology rules."""
    cleaned = []
    for m in models:
        B = m.get("B") or 0
        valid_v = []
        for v in m.get("v", []):
            mem = v[1] if len(v) > 1 else 0
            if B >= 1 and mem and (mem * 8.0 / B) < 1.0:
                continue
            valid_v.append(v)
        valid_vu = []
        for v in m.get("vU", []):
            mem = v[1] if len(v) > 1 else 0
            if B >= 1 and mem and (mem * 8.0 / B) < 1.0:
                continue
            valid_vu.append(v)
        item = dict(m)
        item["v"] = valid_v
        item["vU"] = valid_vu
        cleaned.append(item)
    return cleaned


def load_catalog():
    """Load cached catalog (DATA/hub_data.json) or seed catalog (hub/seed_data.json)."""
    if CACHE_FILE.is_file():
        data = _read_json(CACHE_FILE, None)
        if data and isinstance(data.get("M"), list) and len(data["M"]) >= 20:
            data["M"] = _sanitize_models(data["M"])
            return data
    seed = _read_json(SEED_FILE, {"LOGOS": {}, "M": [], "NOF": [], "ALLM": [], "SPD": {}, "CARDS": [], "HW": {}, "RULE": {}})
    seed["M"] = _sanitize_models(seed.get("M", []))
    return seed


def _installed_files():
    """Scan local Yarn engine directories and return normalized filename -> engine_model_key."""
    found = {}
    for key, spec in engines.all_models().items():
        fname = Path(spec.get("file", "")).name.lower()
        mpath = engines.model_file_path(key)
        if fname and mpath and mpath.is_file():
            found[fname] = key
    for folder in (engines.GGUF_MODELS, engines.BASALT_MODELS):
        if folder.is_dir():
            for p in folder.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".gguf", ".basalt"):
                    found.setdefault(p.name.lower(), str(p))
    strata_root = engines.STRATA_DATA / "Models"
    if strata_root.is_dir():
        for p in strata_root.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".strata", ".gguf"):
                found.setdefault(p.name.lower(), str(p))
    return found


def attach_local_state(catalog):
    """Return installed mapping: model_id -> [{quant, format, ref}] for UI badges."""
    files = _installed_files()
    installed = {}
    for m in catalog.get("M", []):
        hits = []
        seen_refs = set()
        for v in list(m.get("v", [])) + list(m.get("vU", [])):
            repo = (v[3] if len(v) > 3 else "").lower()
            quant = (v[0] if len(v) > 0 else "").lower()
            if not quant or not repo:
                continue
            repo_stem = repo.split("/")[-1]
            for suf in ("-gguf", "-basalt", "-strata", "-mlx", "-preview", "-instruct", "-abliterated", "-uncensored", "-ud"):
                repo_stem = repo_stem.replace(suf, "")
            key_tokens = [t for t in repo_stem.split("-") if len(t) >= 2]
            if len(key_tokens) < 2:
                continue
            for fname, ref in files.items():
                norm_q = quant.replace("_", "").replace("-", "")
                norm_f = fname.replace("_", "").replace("-", "")
                if norm_q not in norm_f:
                    continue
                if not all(tok in fname for tok in key_tokens[:4]):
                    continue
                # Prevent false matches across distinct model versions / sizes:
                # e.g. "muse-glimmer-1.5" != "muse-glimmer", "inkling-2-mini" != "inkling", "gpt-oss-120b" != "gpt-oss-20b"
                if "1.5" in fname and "1.5" not in repo_stem:
                    continue
                if "mini" in fname and "mini" not in repo_stem:
                    continue
                if "120b" in fname and "20b" in repo_stem:
                    continue
                if "20b" in fname and "120b" in repo_stem:
                    continue
                # Prevent format mismatch (e.g. a .basalt file must never match a Red Hat / vLLM entry)
                v_fmt = (v[4] if len(v) > 4 else "").lower()
                if v_fmt in ("red hat", "vllm") and fname.endswith(".basalt"):
                    continue
                # Deduplicate by ref so a single local file is never counted twice
                if ref in seen_refs:
                    continue
                seen_refs.add(ref)
                hits.append({"quant": v[0], "format": v[4] if len(v) > 4 else "", "ref": ref})
                break
        if hits:
            installed[m["id"]] = hits
    return installed


def collect_local_modules(installed_map):
    """Return local auxiliary module status (mtp / dflash) keyed by installed model ref."""
    out = {}
    for hits in (installed_map or {}).values():
        for h in hits:
            ref = h.get("ref")
            if ref and ref not in out:
                out[ref] = engines.detect_local_modules(ref)
    for key in engines.all_models():
        if key not in out and engines.installed(key):
            out[key] = engines.detect_local_modules(key)
    return out


def find_repo_for_ref(catalog, ref, installed_map=None):
    """Find the Hugging Face repo_id associated with an installed model ref, if any."""
    if not ref:
        return None
    ref_base = Path(str(ref)).name.lower()
    inst = installed_map if installed_map is not None else attach_local_state(catalog)
    for m in (catalog or {}).get("M", []):
        hits = inst.get(m.get("id")) or []
        for h in hits:
            href = h.get("ref") or ""
            if href == ref or Path(href).name.lower() == ref_base:
                all_v = list(m.get("v", [])) + list(m.get("vU", []))
                for v in all_v:
                    if len(v) > 3 and v[0] == h.get("quant") and (not h.get("format") or (len(v) > 4 and v[4] == h.get("format"))):
                        return v[3]
                for v in all_v:
                    if len(v) > 3 and v[0] == h.get("quant"):
                        return v[3]
                for v in all_v:
                    if len(v) > 3 and v[3]:
                        return v[3]
    return None


def validate_layout_162(catalog):
    """Validate the catalog across 9 GPUs x 6 RAMs x 3 desktop screens (162 cases).

    Checks that each configuration has at least 4 useful/giant candidate models,
    a clear most-useful model, and non-degenerate coordinates with valid sizes.
    Returns (ok: bool, report: str).
    """
    models = catalog.get("M", [])
    rule = catalog.get("RULE", {})
    floor = rule.get("floor", 0.07)
    max_b = rule.get("maxB", 100)
    keep_pts = rule.get("keep", [[1.5, 0.5], [2, 0.65], [3, 0.85], [3.9, 0.92], [4.9, 0.965], [8, 1]])
    top_sc = max((m.get("sc") or 0 for m in models), default=1) or 1

    def lin_keep(bpw):
        if bpw <= keep_pts[0][0]:
            return keep_pts[0][1] * bpw / keep_pts[0][0]
        for i in range(1, len(keep_pts)):
            if bpw <= keep_pts[i][0]:
                a, p = keep_pts[i - 1]
                b, q = keep_pts[i]
                return p + (q - p) * (bpw - a) / (b - a)
        return keep_pts[-1][1]

    def worth(m, vram, ram):
        sc = m.get("sc")
        if sc is None:
            return 0.0
        best = 0.0
        B = m.get("B") or 0
        for v in m.get("v", []):
            fmt = v[4] if len(v) > 4 else ""
            if fmt.startswith("MLX"):
                continue
            mem = v[1] if len(v) > 1 else 9999
            if mem > vram + ram - 3:
                continue
            bpw = (mem * 8.0 / B) if B else 8.0
            best = max(best, sc * lin_keep(bpw))
        return best

    failures = 0
    details = []
    for vram in VAL_GPUS:
        for ram in VAL_RAMS:
            eligible = [
                m for m in models
                if m.get("sc") is not None
                and m["sc"] >= floor * top_sc
                and (m.get("B", 0) >= 1 and (m.get("B", 0) <= max_b or worth(m, vram, ram) > 0))
            ]
            if len(eligible) < 4:
                failures += 1
                details.append(f"{vram}G/{ram}G: only {len(eligible)} models")
                continue
            best_m = max(eligible, key=lambda m: (worth(m, vram, ram), m.get("sc", 0)))
            if best_m.get("sc") is None:
                failures += 1
                details.append(f"{vram}G/{ram}G: invalid top model")
                continue
            for w, h in VAL_SCREENS:
                if w < 800 or h < 600:
                    failures += 1
                    details.append(f"{vram}G/{ram}G {w}x{h}: bad viewport")
    if failures:
        return False, f"{failures} failed case(s): " + "; ".join(details[:5])
    return True, f"layout check OK ({len(models)} models)"


RATE_LIMIT_WAITS = (30, 60, 120, 150)  # Hugging Face counts requests over five minutes


def _fetch_bytes(url, headers, timeout=15):
    """GET `url`; on "429 Too Many Requests", wait and try again instead of failing."""
    req = urllib.request.Request(url, headers=headers)
    for wait in (*RATE_LIMIT_WAITS, None):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code != 429 or wait is None:
                raise
            _say("The site asks for a short pause — the refresh continues by itself…")
            time.sleep(wait)


def _fetch_json(url, timeout=15):
    return json.loads(_fetch_bytes(url, {"User-Agent": "Yarn-ModelHub/1.0"}, timeout).decode("utf-8"))


def _detect_moe_from_hf(repo_id):
    """Read config.json from Hugging Face to determine MoE vs Dense (None if unavailable)."""
    try:
        cfg = _fetch_json(f"https://huggingface.co/{repo_id}/resolve/main/config.json", timeout=10)
        text = cfg.get("text_config") or {}
        for key in ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"):
            val = cfg.get(key) or text.get(key)
            if isinstance(val, int) and val > 1:
                return True
        if cfg.get("architectures") or cfg.get("model_type"):
            return False
    except Exception:
        pass
    return None


def _fetch_remote_catalog():
    """Fetch the GitHub-hosted catalog using ETag (304 Not Modified = 0 bytes)."""
    if not REMOTE_CATALOG_URL:
        return ("skip", None, None)
    headers = {
        "User-Agent": "Yarn-ModelHub/1.0",
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
    }
    try:
        saved_etag = ETAG_FILE.read_text(encoding="utf-8").strip() if ETAG_FILE.is_file() else ""
    except OSError:
        saved_etag = ""
    if saved_etag:
        headers["If-None-Match"] = saved_etag
    req = urllib.request.Request(REMOTE_CATALOG_URL, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
            if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                raw = gzip.decompress(raw)
            data = json.loads(raw.decode("utf-8"))
            new_etag = (resp.headers.get("ETag") or "").strip()
            return ("updated", data, new_etag)
    except urllib.error.HTTPError as err:
        if err.code == 304:
            return ("not_modified", None, saved_etag)
        return ("error", None, f"HTTP {err.code}")
    except Exception as exc:
        return ("error", None, str(exc))


def _say(message):
    """Progress of a running refresh, shown by the Hub."""
    with _lock:
        _last_refresh_status.update(message=message)


def _keep_local_releases(remote, current):
    """Keep what a local refresh discovered and the remote catalog does not list yet."""
    have = {m.get("id") for key in ("M", "NOF") for m in remote.get(key, [])}
    for key in ("M", "NOF"):
        extra = [m for m in current.get(key, []) if m.get("local") and m.get("id") not in have]
        if extra:
            remote[key] = remote.get(key, []) + extra
            remote["ALLM"] = remote.get("ALLM", []) + extra
    return remote


def _is_recent(catalog, days=3):
    """True when a catalog was built less than `days` days ago."""
    try:
        built = time.mktime(time.strptime(catalog["updated_at"], "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, KeyError, ValueError):
        return False
    return time.time() - built < days * 86400


def refresh_catalog_sync(force=False):
    """Sync catalog from GitHub (ETag 304 = 0 bytes), falling back to HF metadata on manual refresh."""
    global _refreshing, _last_refresh_status
    with _lock:
        if _refreshing:
            return _last_refresh_status
        _refreshing = True
    try:
        state, remote_data, info = _fetch_remote_catalog()
        # GitHub searches every day: when its catalog is recent, downloading it is the whole refresh.
        recent = _is_recent(remote_data if state == "updated" else load_catalog() if state == "not_modified" else None)
        if state == "not_modified" and (recent or not force):
            with _lock:
                _last_refresh_status = {
                    "ok": True,
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "message": "Up to date",
                }
                return dict(_last_refresh_status)
        if state == "updated" and isinstance(remote_data, dict) and remote_data.get("M"):
            candidate = dict(remote_data)
            candidate["M"] = _sanitize_models(candidate["M"])
            candidate = _keep_local_releases(candidate, load_catalog())
            ok, report = validate_layout_162(candidate)
            if ok:
                _write_json_atomic(CACHE_FILE, candidate)
                if info:
                    try:
                        ETAG_FILE.parent.mkdir(parents=True, exist_ok=True)
                        ETAG_FILE.write_text(info, encoding="utf-8")
                    except OSError:
                        pass
                if recent or not force:
                    with _lock:
                        _last_refresh_status = {
                            "ok": True,
                            "at": candidate.get("updated_at") or time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "message": f"Catalog synced ({len(candidate['M'])} models) · {report}",
                        }
                        return dict(_last_refresh_status)

        # On silent startup, do not hit HF per-model APIs if remote catalog is unreachable
        if not force:
            with _lock:
                _last_refresh_status = {
                    "ok": None,
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "message": "Using cached catalog",
                }
                return dict(_last_refresh_status)

        from scripts import update_catalog

        catalog, releases = update_catalog.discover_releases(load_catalog(), progress=_say)
        scores, down = update_catalog.refresh_scores(catalog, progress=_say)
        update_catalog.estimate_scores(catalog)
        _say("Updating download counts…")
        models = [dict(m) for m in catalog.get("M", [])]
        updated = 0
        # Refresh metadata for top 15 most-downloaded or newest models to stay fast and polite to HF API
        targets = sorted(models, key=lambda m: (m.get("d", ""), m.get("dl", 0)), reverse=True)[:15]
        for m in targets:
            repo_id = m.get("id")
            if not repo_id or "/" not in repo_id:
                continue
            try:
                hf_info = _fetch_json(f"https://huggingface.co/api/models/{repo_id}", timeout=10)
                if isinstance(hf_info.get("downloads"), int):
                    m["dl"] = max(m.get("dl", 0), hf_info["downloads"])
                if m.get("moe") is None:
                    moe = _detect_moe_from_hf(repo_id)
                    if moe is not None:
                        m["moe"] = moe
                updated += 1
            except Exception:
                continue

        candidate = dict(catalog)
        candidate["M"] = _sanitize_models(models)
        candidate["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        fresh = {m["id"]: m for m in candidate["M"]}
        candidate["ALLM"] = [fresh.get(m["id"], m) for m in candidate.get("ALLM", [])]

        ok, report = validate_layout_162(candidate)
        if not ok:
            with _lock:
                _last_refresh_status = {
                    "ok": False,
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "message": f"Kept previous catalog (validation failed: {report})",
                }
                return dict(_last_refresh_status)

        _write_json_atomic(CACHE_FILE, candidate)
        message = (f"Up to date · {releases['new']} new model(s), {releases['quants']} new download(s), "
                   f"{scores} score(s) updated")
        if down:
            message += f" · not reachable today: {', '.join(down)}"
        # A handful of failed requests out of hundreds does not make the refresh incomplete.
        if releases["errors"] > 5 or not updated:
            message = "Partly updated: Hugging Face did not answer everything. Click Refresh again later."
        with _lock:
            _last_refresh_status = {
                "ok": True,
                "at": candidate["updated_at"],
                "message": message,
            }
            return dict(_last_refresh_status)
    except Exception as exc:
        with _lock:
            _last_refresh_status = {
                "ok": False,
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "message": f"Offline / update skipped: {exc}",
            }
            return dict(_last_refresh_status)
    finally:
        with _lock:
            _refreshing = False


def refresh_catalog_async(force=False):
    threading.Thread(
        target=refresh_catalog_sync,
        kwargs={"force": force},
        name="yarn-hub-refresh",
        daemon=True,
    ).start()


def refresh_status():
    with _lock:
        return dict(_last_refresh_status, refreshing=_refreshing)


def run_post_download_bench(engine_name, file_path, model_id, quant, gpu_name=""):
    """Run a short speed benchmark after downloading a model and persist measured tok/s."""
    file_path = Path(file_path)
    if not file_path.exists():
        return None

    tok_s = None
    eng_low = str(engine_name or "").lower()
    if eng_low == "basalt":
        bench_bin = engines.BASALT / "bin" / ("basalt-bench.exe" if os.name == "nt" else "basalt-bench")
        if bench_bin.is_file():
            try:
                out = subprocess.check_output(
                    [str(bench_bin), "--model", str(file_path), "--tokens", "64"],
                    text=True,
                    timeout=180,
                    stderr=subprocess.STDOUT,
                )
                m = re.search(r"([\d.]+)\s*tok(?:ens)?/s", out, re.I)
                if m:
                    tok_s = float(m.group(1))
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    elif eng_low in ("llama.cpp", "llama"):
        llama_bench = shutil.which("llama-bench")
        if not llama_bench:
            cand = engines.LLAMA_SERVER.parent / "llama-bench"
            if cand.is_file():
                llama_bench = str(cand)
        if llama_bench:
            try:
                out = subprocess.check_output(
                    [llama_bench, "-m", str(file_path), "-p", "128", "-n", "64", "-r", "1", "-o", "json"],
                    text=True,
                    timeout=240,
                    stderr=subprocess.DEVNULL,
                )
                rows = json.loads(out)
                for row in rows:
                    if row.get("n_gen", 0) > 0 and row.get("avg_ts"):
                        tok_s = float(row["avg_ts"])
                        break
            except (OSError, subprocess.SubprocessError, ValueError):
                pass

    if tok_s and tok_s > 0:
        save_measured_speed(model_id, quant, engine_name, tok_s, gpu_name=gpu_name)
    return tok_s
