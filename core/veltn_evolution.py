"""Veltn Autonomous Self-Evolution Engine — Web Research -> Code Upgrade -> Native Binary Rebuild -> Hub Sync (/core/veltn_evolution.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional


class VeltnEvolutionEngine:
    """Orchestrates authorized autonomous research, code upgrades, native C binary rebuilds, and GitHub Hub publishing."""

    def __init__(self, veltn_engine: Any, hub: Any) -> None:
        self.veltn = veltn_engine
        self.hub = hub

    def evolve(
        self,
        objective: str,
        actor_username: str = "admin",
        allow_web_research: bool = True,
        allow_binary_rebuild: bool = True,
        allow_hub_push: bool = False,
        is_offline: bool = False,
        source_root: Optional[Path] = None,
    ) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []
        research_cards: list[dict[str, str]] = []

        # 1. Optional live web research to gather latest SOTA ideas
        enriched_objective = objective
        if allow_web_research and not is_offline:
            research_cards = self.veltn.run_live_web_search(objective, max_results=4)
            steps.append({"step": "web_research", "ok": True, "sources_found": len(research_cards)})
            if research_cards:
                refs = "\n".join(f"- {c['title']} ({c['url']}): {c['snippet']}" for c in research_cards)
                enriched_objective = f"{objective}\n\nLatest Web Research Findings:\n{refs}"

        # 2. Autonomous verified code upgrade (with .bak backup + automatic rollback on failure)
        upgrade_res = self.veltn.autonomous_self_upgrade(
            objective=enriched_objective,
            actor_username=actor_username,
            is_offline=is_offline,
            source_root=source_root,
        )
        steps.append({"step": "code_upgrade", "ok": bool(upgrade_res.get("ok")), "file": upgrade_res.get("file"), "rolled_back": upgrade_res.get("rolled_back", False)})

        # 3. Rebuild native C binary if requested or if native/veltn_core.c was updated
        rebuild_res: Optional[dict[str, Any]] = None
        if allow_binary_rebuild or str(upgrade_res.get("file", "")).endswith(".c"):
            rebuild_res = self.veltn.native.rebuild_native_binary()
            steps.append({"step": "native_binary_rebuild", "ok": bool(rebuild_res.get("ok")), "abi_version": rebuild_res.get("abi_version", 0)})

        # 4. Optional central GitHub Hub publish (when configured)
        hub_res: Optional[dict[str, Any]] = None
        if allow_hub_push:
            hub_res = self.hub.push_to_hub(engine_status=self.veltn.status(), notes=f"Self-evolution: {objective[:80]}")
            steps.append({"step": "github_hub_push", "ok": bool(hub_res.get("ok"))})

        return {
            "ok": bool(upgrade_res.get("ok")) or bool(rebuild_res and rebuild_res.get("ok")),
            "objective": objective,
            "steps": steps,
            "research_cards": research_cards,
            "code_upgrade": upgrade_res,
            "binary_rebuild": rebuild_res,
            "hub_sync": hub_res,
        }
