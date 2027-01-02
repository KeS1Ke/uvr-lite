"""GitHub Releases overlay updater for Inno-installed Windows bundles."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import __version__, _base_dir
from .download import sha256_of

GITHUB_REPO = "KeS1Ke/uvr-lite"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_PAGE_URL = f"https://github.com/{GITHUB_REPO}/releases/latest"
UPDATE_MODES = ("notify", "auto", "off")

_CHUNK_SIZE = 256 * 1024
_VERSION_RE = re.compile(r"^[vV]?(\d+(?:\.\d+)*)([^+]*)")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SHA_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+)$")
_CONTENT_RANGE_416_RE = re.compile(r"^bytes\s+\*/(\d+)$")


@dataclass(frozen=True)
class UpdateInfo:
    version: str
    tag: str
    release_url: str
    notes: str
    asset_name: str | None
    asset_url: str | None
    asset_size: int
    asset_sha256: str | None
    published_at: str


def _log():
    from .log import get_logger

    return get_logger("uvr_lite.updater")


def _split_version(text: str) -> tuple[tuple[int, ...], str]:
    m = _VERSION_RE.match(text.strip())
    if m is None:
        raise ValueError(f"Invalid version string: {text!r}")
    core = tuple(int(part) for part in m.group(1).split("."))
    pre = m.group(2).strip().lstrip("-._")
    return core, pre


def _pre_key(pre: str) -> tuple[tuple[int, int | str], ...]:
    tokens = re.findall(r"\d+|[a-zA-Z]+", pre.lower())
    return tuple((0, int(tok)) if tok.isdigit() else (1, tok) for tok in tokens)


def _parse_version(text: str) -> tuple[int, ...]:
    """Parse a version string (stripping leading 'v' and pre-release/build suffixes)."""
    return _split_version(text)[0]


def is_newer(remote: str, current: str) -> bool:
    """Return True if remote version is strictly newer than current."""
    r_core, r_pre = _split_version(remote)
    c_core, c_pre = _split_version(current)
    width = max(len(r_core), len(c_core))
    r_pad = r_core + (0,) * (width - len(r_core))
    c_pad = c_core + (0,) * (width - len(c_core))
    if r_pad != c_pad:
        return r_pad > c_pad
    if not r_pre and not c_pre:
        return False
    if not r_pre:
        return True
    if not c_pre:
        return False
    return _pre_key(r_pre) > _pre_key(c_pre)


def _extract_asset_sha256(asset: dict) -> str | None:
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.lower().startswith("sha256:"):
        hex_val = digest.split(":", 1)[1].strip()
        if _HEX64_RE.fullmatch(hex_val):
            return hex_val.lower()
    return None


def _parse_sha256sums(text: str, filename: str) -> str | None:
    target = filename.lower()
    for line in text.splitlines():
        m = _SHA_LINE_RE.match(line)
        if m and Path(m.group(2).strip()).name.lower() == target:
            return m.group(1).lower()
    return None


def _fetch_sha256_from_sums(
    assets: list[dict],
    asset_name: str,
    user_agent: str,
    timeout: float,
) -> str | None:
    sums_asset = next(
        (
            a
            for a in assets
            if isinstance(a, dict)
            and str(a.get("name") or "").lower() == "sha256sums.txt"
            and a.get("browser_download_url")
        ),
        None,
    )
    if sums_asset is None:
        return None
    req = urllib.request.Request(
        str(sums_asset["browser_download_url"]),
        headers={"User-Agent": user_agent},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content = resp.read(256 * 1024).decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        _log().warning("Failed to fetch SHA256SUMS.txt: %s", exc)
        return None
    return _parse_sha256sums(content, asset_name)


def _select_installer_asset(assets: list[dict], version: str) -> dict | None:
    candidates = [
        a
        for a in assets
        if isinstance(a, dict)
        and str(a.get("name") or "").lower().startswith("uvr-lite-setup")
        and str(a.get("name") or "").lower().endswith(".exe")
        and a.get("browser_download_url")
    ]
    if not candidates:
        return None
    exact = f"uvr-lite-setup_v{version}.exe".lower()
    for asset in candidates:
        if str(asset.get("name") or "").lower() == exact:
            return asset
    ver_lower = version.lower()
    for asset in candidates:
        if ver_lower in str(asset.get("name") or "").lower():
            return asset
    return candidates[0]


def check_for_update(
    current_version: str | None = None,
    *,
    timeout: float = 15.0,
) -> UpdateInfo | None:
    """Query GitHub Releases for a newer version; return None when up to date or no release."""
    current = (current_version or __version__).strip()
    user_agent = f"uvr-lite/{current}"
    req = urllib.request.Request(
        RELEASES_API_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": user_agent,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        if exc.code == 403 and exc.headers and exc.headers.get("X-RateLimit-Remaining") == "0":
            raise RuntimeError(
                "GitHub API rate limit exceeded; please try again later."
            ) from exc
        raise RuntimeError(f"GitHub release check failed (HTTP {exc.code}): {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"Failed to check for updates: {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError("Unexpected GitHub Releases response format.")

    tag = str(data.get("tag_name") or "").strip()
    if not tag:
        return None
    version = tag.lstrip("vV")
    try:
        newer = is_newer(version, current)
    except ValueError:
        return None
    if not newer:
        return None

    assets = data.get("assets") if isinstance(data.get("assets"), list) else []
    asset = _select_installer_asset(assets, version)
    asset_name: str | None = None
    asset_url: str | None = None
    asset_size = 0
    asset_sha256: str | None = None
    if asset is not None:
        asset_name = str(asset["name"])
        asset_url = str(asset["browser_download_url"])
        asset_size = int(asset.get("size") or 0)
        asset_sha256 = _extract_asset_sha256(asset) or _fetch_sha256_from_sums(
            assets, asset_name, user_agent, timeout
        )

    return UpdateInfo(
        version=version,
        tag=tag,
        release_url=str(data.get("html_url") or RELEASES_PAGE_URL),
        notes=str(data.get("body") or ""),
        asset_name=asset_name,
        asset_url=asset_url,
        asset_size=asset_size,
        asset_sha256=asset_sha256,
        published_at=str(data.get("published_at") or ""),
    )


def is_installed_app(base: Path | None = None) -> bool:
    """Return True only when running from an Inno-installed Windows bundle."""
    if sys.platform != "win32":
        return False
    try:
        root = Path(base) if base is not None else _base_dir()
    except RuntimeError:
        return False
    return (root / "python").is_dir() and (root / "app").is_dir()


def update_cache_dir() -> Path:
    """Return the local cache directory for downloaded update installers."""
    cache = Path(tempfile.gettempdir()) / "uvr-lite" / "updates"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _cached_is_valid(path: Path, info: UpdateInfo) -> bool:
    expected_sha = (info.asset_sha256 or "").strip().lower()
    if not _HEX64_RE.fullmatch(expected_sha):
        return False
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size <= 0:
        return False
    if info.asset_size > 0 and size != info.asset_size:
        return False
    return sha256_of(path) == expected_sha


def _stream_to_part(
    url: str,
    part: Path,
    expected_size: int,
    progress_callback: Callable[[int, int], bool] | None,
    timeout: float,
) -> None:
    existing = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and existing > expected_size:
        part.unlink(missing_ok=True)
        existing = 0

    headers = {"User-Agent": f"uvr-lite/{__version__}"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and existing > 0:
            cr = exc.headers.get("Content-Range", "") if exc.headers else ""
            m = _CONTENT_RANGE_416_RE.match(cr.strip())
            exc.close()
            if (m and int(m.group(1)) == existing) or (
                expected_size > 0 and existing == expected_size
            ):
                if progress_callback is not None and not progress_callback(existing, existing):
                    raise InterruptedError("Update download cancelled") from None
                return
            part.unlink(missing_ok=True)
            _stream_to_part(url, part, expected_size, progress_callback, timeout)
            return
        exc.close()
        raise

    with resp:
        resume = False
        total = expected_size
        if existing > 0 and resp.status == 206:
            cr = resp.headers.get("Content-Range", "") if resp.headers else ""
            m = _CONTENT_RANGE_RE.match(cr.strip())
            if m and int(m.group(1)) == existing:
                resume = True
                total = int(m.group(3))
            else:
                part.unlink(missing_ok=True)
                raise RuntimeError("Invalid Content-Range header while resuming download.")
        else:
            cl = resp.headers.get("Content-Length") if resp.headers else None
            if cl and cl.isdigit():
                total = int(cl)

        mode = "ab" if resume else "wb"
        done = existing if resume else 0
        if progress_callback is not None and not progress_callback(done, total):
            raise InterruptedError("Update download cancelled")

        with open(part, mode) as out:
            while chunk := resp.read(_CHUNK_SIZE):
                out.write(chunk)
                done += len(chunk)
                if progress_callback is not None and not progress_callback(done, total):
                    raise InterruptedError("Update download cancelled")

        if total > 0 and done != total:
            raise EOFError(f"Incomplete download: expected {total} bytes, got {done}.")


def download_update(
    info: UpdateInfo,
    progress_callback: Callable[[int, int], bool] | None = None,
    *,
    timeout: float = 30.0,
) -> Path:
    """Download and verify the update installer; reuse a valid cached copy when present."""
    if not info.asset_url or not info.asset_name:
        raise ValueError("UpdateInfo does not contain a downloadable installer asset.")
    expected_sha = (info.asset_sha256 or "").strip().lower()
    if not _HEX64_RE.fullmatch(expected_sha):
        raise ValueError(
            "UpdateInfo is missing a valid SHA-256 digest; refusing unverified installer download."
        )
    safe_name = Path(info.asset_name).name
    if safe_name != info.asset_name or safe_name in {"", ".", ".."}:
        raise ValueError(f"Unsafe installer filename: {info.asset_name!r}")

    dest = update_cache_dir() / safe_name
    if _cached_is_valid(dest, info):
        size = dest.stat().st_size
        if progress_callback is not None and not progress_callback(size, size):
            raise InterruptedError("Update download cancelled")
        return dest
    if dest.exists():
        dest.unlink(missing_ok=True)

    part = dest.with_name(dest.name + ".part")
    _stream_to_part(info.asset_url, part, info.asset_size, progress_callback, timeout)

    actual = sha256_of(part)
    if actual != expected_sha:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"Installer SHA-256 mismatch: expected {expected_sha}, got {actual}"
        )

    os.replace(part, dest)
    return dest


def launch_overlay_installer(installer_path: Path, install_dir: Path | None = None) -> None:
    """Launch Inno Setup silently to overlay the current installation after exit."""
    if sys.platform != "win32":
        raise RuntimeError("Overlay installer launch is only supported on Windows.")
    installer = Path(installer_path).resolve()
    if not installer.is_file():
        raise FileNotFoundError(f"Installer not found: {installer}")
    target = (Path(install_dir) if install_dir is not None else _base_dir()).resolve()
    cmd = [
        str(installer),
        "/SP-",
        "/SILENT",
        "/CLOSEAPPLICATIONS",
        "/RESTARTAPPLICATIONS",
        "/RESTART",
        f"/DIR={target}",
    ]
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    subprocess.Popen(cmd, close_fds=True, creationflags=flags)
