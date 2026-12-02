"""Bounded, privacy-minimized dependency resolver with official upstream adapters (/core/dependency_resolver.py)."""

from __future__ import annotations

from core.version import VERSION

import json
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

from core.dependency_manager import CapabilityRequirement, TrustedArtifactCandidate
from core.download_policy import DownloadPolicyConfig, safe_urlopen


class DependencyResolver:
    """Discovers & ranks compatible dependency candidates from official upstream APIs & approved release indexes."""

    OFFICIAL_GITHUB_REPOS: dict[str, tuple[str, str]] = {
        "ocr_lang_fas": ("tesseract-ocr", "tesseract-ocr/tessdata_fast"),
        "ocr_lang_eng": ("tesseract-ocr", "tesseract-ocr/tessdata_fast"),
        "ffmpeg": ("btbn-ffmpeg", "BtbN/FFmpeg-Builds"),
    }

    DEFAULT_RELEASE_INDEXES: tuple[str, ...] = ()

    def __init__(
        self,
        approved_domains: tuple[str, ...] = (
            "github.com",
            "api.github.com",
            "objects.githubusercontent.com",
            "release-assets.githubusercontent.com",
            "pypi.org",
            "files.pythonhosted.org",
            "tesseract-ocr.github.io",
            "127.0.0.1",
            "localhost",
        ),
        index_urls: Optional[list[str]] = None,
        search_fn: Optional[Callable[[str], list[dict[str, Any]]]] = None,
        download_policy: Optional[DownloadPolicyConfig] = None,
    ) -> None:
        self.approved_domains = approved_domains
        self.index_urls = list(index_urls if index_urls is not None else self.DEFAULT_RELEASE_INDEXES)
        self.search_fn = search_fn if search_fn is not None else self._default_official_search
        self._dl_policy = download_policy or DownloadPolicyConfig(approved_domains=approved_domains)

    def build_minimized_query(self, req: CapabilityRequirement) -> str:
        """Strictly minimize query to public technical capability tokens only (no user/file/path/secret data)."""
        parts = [req.capability_id, req.platform_os, req.arch]
        if req.min_version and req.min_version != "0.0.0":
            parts.append(f">={req.min_version}")
        if req.language:
            parts.append(f"lang:{req.language}")
        return " ".join(parts)

    def _is_approved_url(self, url: str) -> bool:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        return any(host == d or host.endswith(f".{d}") for d in self.approved_domains)

    def _default_official_search(self, query: str) -> list[dict[str, Any]]:
        """Built-in official GitHub API release search adapter (public technical tokens only)."""
        tokens = [t for t in query.split() if not t.startswith(">=") and not t.startswith("lang:")]
        cap_id = tokens[0] if tokens else ""
        if cap_id in self.OFFICIAL_GITHUB_REPOS:
            return []  # Handled directly by bound official repo resolver with higher authority
        if not cap_id:
            return []
        api_url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(cap_id)}&per_page=3"
        if not self._is_approved_url(api_url):
            return []
        try:
            greq = urllib.request.Request(
                api_url,
                headers={"Accept": "application/vnd.github+json", "User-Agent": f"Veltn-Core/{VERSION}"},
            )
            with safe_urlopen(greq, cfg=self._dl_policy, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out: list[dict[str, Any]] = []
            for repo in data.get("items", [])[:2]:
                owner = str(repo.get("owner", {}).get("login", ""))
                full_name = str(repo.get("full_name", ""))
                if owner and full_name:
                    out.append({"repo": full_name, "publisher": owner})
            return out
        except Exception:
            return []

    def _rank_candidates(
        self,
        candidates: list[TrustedArtifactCandidate],
        req: CapabilityRequirement,
    ) -> list[TrustedArtifactCandidate]:
        def _score(c: TrustedArtifactCandidate) -> tuple[int, int, int, int]:
            # 1. Exact OS + arch match over wildcard
            os_exact = 1 if c.platform_os.lower() == req.platform_os.lower() else 0
            arch_exact = 1 if c.arch.lower() == req.arch.lower() else 0
            # 2. Verification evidence present
            has_sha = 1 if len(c.expected_sha256) == 64 else 0
            # 3. Official GitHub/PyPI authority
            auth = 2 if ("Official" in c.reason) else 1
            return (has_sha, auth, os_exact + arch_exact, c.size_bytes > 0)

        return sorted(candidates, key=_score, reverse=True)

    def resolve(self, req: CapabilityRequirement, is_offline: bool = False) -> Optional[TrustedArtifactCandidate]:
        if is_offline:
            return None
        query = self.build_minimized_query(req)
        found: list[TrustedArtifactCandidate] = []

        # 1. Configured operator release index URLs
        for idx_url in self.index_urls:
            if not self._is_approved_url(idx_url):
                continue
            try:
                with safe_urlopen(idx_url, cfg=self._dl_policy, timeout=4.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                entries = data if isinstance(data, list) else data.get("candidates", [])
                for item in entries:
                    cand = self._parse_candidate(item, req)
                    if cand is not None:
                        found.append(cand)
            except Exception:
                continue

        # 2. Official PyPI JSON adapter for python_pkg:<name>
        if req.capability_id.startswith("python_pkg:"):
            pkg = req.capability_id.split(":", 1)[1]
            cand = self._resolve_pypi(pkg, req)
            if cand is not None:
                found.append(cand)

        # 3. Official GitHub Releases adapter for bound publisher/repo pairs (including ocr_lang_* dynamically)
        repo_pair = self.OFFICIAL_GITHUB_REPOS.get(req.capability_id)
        if repo_pair is None and req.capability_id.startswith("ocr_lang_"):
            repo_pair = ("tesseract-ocr", "tesseract-ocr/tessdata_fast")
        if repo_pair is not None:
            pub, repo = repo_pair
            cand = self._resolve_github_release(pub, repo, req)
            if cand is not None:
                found.append(cand)

        # 4. Configured or default search adapter fallback
        if not found and self.search_fn is not None:
            for item in self.search_fn(query):
                cand = self._parse_candidate(item, req)
                if cand is not None:
                    found.append(cand)

        if not found:
            return None
        return self._rank_candidates(found, req)[0]

    def _resolve_pypi(self, pkg_name: str, req: CapabilityRequirement) -> Optional[TrustedArtifactCandidate]:
        url = f"https://pypi.org/pypi/{urllib.parse.quote(pkg_name)}/json"
        if not self._is_approved_url(url):
            return None
        try:
            with safe_urlopen(url, cfg=self._dl_policy, timeout=4.0) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
            ver = str(meta["info"]["version"])
            for f in meta.get("urls", []):
                if f.get("packagetype") == "bdist_wheel":
                    dl_url = str(f["url"])
                    sha = str(f.get("digests", {}).get("sha256", ""))
                    if self._is_approved_url(dl_url) and len(sha) == 64:
                        return TrustedArtifactCandidate(
                            capability_id=req.capability_id,
                            publisher="python-psf",
                            version=ver,
                            platform_os="any",
                            arch="any",
                            url=dl_url,
                            expected_sha256=sha,
                            size_bytes=int(f.get("size", 0)),
                            filename=str(f.get("filename", f"{pkg_name}.whl")),
                            archive_type="zip",
                            source_url=url,
                            reason="Official PyPI JSON release metadata",
                        )
        except Exception:
            return None
        return None

    def _resolve_github_release(self, publisher: str, repo: str, req: CapabilityRequirement) -> Optional[TrustedArtifactCandidate]:
        api_url = f"https://api.github.com/repos/{repo}/releases/latest"
        if not self._is_approved_url(api_url):
            return None
        try:
            greq = urllib.request.Request(
                api_url,
                headers={"Accept": "application/vnd.github+json", "User-Agent": f"Veltn-Core/{VERSION}"},
            )
            with safe_urlopen(greq, cfg=self._dl_policy, timeout=4.0) as resp:
                rel = json.loads(resp.read().decode("utf-8"))
            tag = str(rel.get("tag_name", "latest"))
            if req.probe_kind == "ocr_lang" or req.capability_id.startswith("ocr_lang_"):
                lang = req.language or req.capability_id.replace("ocr_lang_", "") or "fas"
                for asset in rel.get("assets", []):
                    name = str(asset.get("name", ""))
                    dl_url = str(asset.get("browser_download_url", ""))
                    digest = str(asset.get("digest", "")).replace("sha256:", "")
                    if f"{lang}.traineddata" in name and self._is_approved_url(dl_url) and len(digest) == 64:
                        return TrustedArtifactCandidate(
                            capability_id=req.capability_id,
                            publisher=publisher,
                            version=tag,
                            platform_os="any",
                            arch="any",
                            url=dl_url,
                            expected_sha256=digest,
                            size_bytes=int(asset.get("size", 0)),
                            filename=name,
                            archive_type="raw",
                            source_url=str(rel.get("html_url", api_url)),
                            reason=f"Official GitHub release {repo}@{tag}",
                        )
            elif req.capability_id == "ffmpeg":
                os_token = "win64" if "win" in req.platform_os.lower() else ("linux64" if "linux" in req.platform_os.lower() else req.platform_os.lower())
                for asset in rel.get("assets", []):
                    name = str(asset.get("name", ""))
                    dl_url = str(asset.get("browser_download_url", ""))
                    digest = str(asset.get("digest", "")).replace("sha256:", "")
                    if os_token in name.lower() and (name.endswith(".tar.xz") or name.endswith(".tar.gz") or name.endswith(".zip")) and self._is_approved_url(dl_url) and len(digest) == 64:
                        atype = "zip" if name.endswith(".zip") else "tar.gz"
                        return TrustedArtifactCandidate(
                            capability_id=req.capability_id,
                            publisher=publisher,
                            version=tag,
                            platform_os=req.platform_os,
                            arch=req.arch,
                            url=dl_url,
                            expected_sha256=digest,
                            size_bytes=int(asset.get("size", 0)),
                            filename=name,
                            archive_type=atype,
                            source_url=str(rel.get("html_url", api_url)),
                            reason=f"Official GitHub release {repo}@{tag}",
                        )
        except Exception:
            return None
        return None

    def _parse_candidate(self, item: dict[str, Any], req: CapabilityRequirement) -> Optional[TrustedArtifactCandidate]:
        if str(item.get("capability_id", "")) != req.capability_id:
            return None
        url = str(item.get("url", ""))
        if not url or not self._is_approved_url(url):
            return None
        return TrustedArtifactCandidate(
            capability_id=req.capability_id,
            publisher=str(item.get("publisher", "")),
            version=str(item.get("version", "0.0.0")),
            platform_os=str(item.get("platform_os", "any")),
            arch=str(item.get("arch", "any")),
            url=url,
            expected_sha256=str(item.get("expected_sha256", "")),
            size_bytes=int(item.get("size_bytes", 0)),
            filename=str(item.get("filename", "artifact.bin")),
            archive_type=str(item.get("archive_type", "raw")),
            license_id=str(item.get("license_id", "Apache-2.0")),
            source_url=str(item.get("source_url", url)),
            reason=str(item.get("reason", "Discovered via approved release index")),
        )
