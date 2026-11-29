"""The MCP server, end to end: started over stdio and driven by the MCP client,
as Claude Code drives it. The solver tools are only checked to answer cleanly;
they need Docker.

    python -m pytest -q tests/test_mcp_server.py
"""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
import anyio                                                   # noqa: E402
from mcp import ClientSession, StdioServerParameters           # noqa: E402
from mcp.client.stdio import stdio_client                      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOOLS = {"check_design", "preview_design", "list_samples", "export_cut_files", "buckle",
         "start_simulation", "job_status", "wait_for_job", "cancel_job", "list_jobs",
         "list_runs", "show_run", "find_runs", "import_cut_file", "export_mesh", "read_guide"}
STORED = {"list_samples", "list_runs", "find_runs"}           # left out by --blind
PAGES = {"notation-short", "notation", "spec-format", "design-guide"}


def call(fn, *flags):
    """Start the server with flags, run fn(session) and also return the server's instructions."""
    async def main():
        params = StdioServerParameters(command=sys.executable, cwd=str(ROOT),
                                       args=[str(ROOT / "mcp_server" / "server.py"), *flags])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                call.instructions = init.instructions or ""
                return await fn(session)
    return anyio.run(main)


def text(result):
    return "".join(c.text for c in result.content if c.type == "text")


def test_the_server_lists_its_tools_and_resources():
    async def go(s):
        tools = await s.list_tools()
        resources = await s.list_resources()
        doc = await s.read_resource("kirismiles://notation")
        return tools, resources, doc
    tools, resources, doc = call(go)
    assert {t.name for t in tools.tools} == TOOLS
    assert {str(r.uri) for r in resources.resources} == {f"kirismiles://{p}" for p in PAGES - {"design-guide"}}
    assert "KiriSMILES" in doc.contents[0].text
    assert "notation-short" in call.instructions and "design-guide" not in call.instructions
    assert "find_runs" in call.instructions


@pytest.mark.parametrize("level, pages", [("none", set()),
                                          ("notation", {"notation-short", "notation", "spec-format"}),
                                          ("guide", PAGES)])
def test_the_knowledge_level_sets_the_pages(level, pages):
    async def go(s):
        tools = {t.name for t in (await s.list_tools()).tools}
        uris = {str(r.uri) for r in (await s.list_resources()).resources}
        read = (await s.call_tool("read_guide", {"page": "design-guide"})) if "read_guide" in tools else None
        return tools, uris, read
    tools, uris, read = call(go, "--knowledge", level)
    assert uris == {f"kirismiles://{p}" for p in pages}
    assert ("read_guide" in tools) == bool(pages) and tools - {"read_guide"} == TOOLS - {"read_guide"}
    assert ("design-guide" in call.instructions) == (level == "guide")
    assert ("notation-short" in call.instructions) == (level != "none")
    if level == "guide":
        assert "Kirigami design guide" in text(read)
    elif level == "notation":
        assert "no page 'design-guide'" in text(read)


def test_blind_leaves_out_stored_results():
    async def go(s):
        tools = {t.name for t in (await s.list_tools()).tools}
        jobs = await s.call_tool("list_jobs", {})
        status = await s.call_tool("job_status", {"job_id": "00000000"})
        shown = await s.call_tool("show_run", {"name": "tutorial_staggered"})
        return tools, jobs, status, shown
    tools, jobs, status, shown = call(go, "--blind")
    assert tools == TOOLS - STORED
    assert jobs.content == [] or text(jobs) == "[]"                      # none of its own yet
    assert json.loads(text(status)) == {"error": "no such job"}
    assert text(shown) == "no run named 'tutorial_staggered'"           # it exists, but is hidden
    assert "find_runs" not in call.instructions and "Stored results are not available" in call.instructions


def test_an_unknown_knowledge_level_is_rejected():
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "mcp_server" / "server.py"), "--knowledge", "all"],
                       capture_output=True, text=True, cwd=str(ROOT), timeout=60)
    assert r.returncode == 2 and "invalid choice" in r.stderr


def test_design_tools():
    async def go(s):
        return (await s.call_tool("check_design", {"code": "P5x40S1/2O0[V36@0,0]N20E4"}),
                await s.call_tool("check_design", {"code": "V30@0,0;H30@0,0"}),
                await s.call_tool("check_design", {"code": "R3024@0,0"}),
                await s.call_tool("preview_design", {"code": "(V40@6,0){mx}"}),
                await s.call_tool("list_samples", {}))
    ok, crossing, bad, preview, samples = call(go)
    r = json.loads(text(ok))
    assert r["valid"] and r["geometry_key"] == "7acc55b51e60" and r["counts"]["cuts"] == 50
    r = json.loads(text(crossing))
    assert not r["valid"] and "cross" in r["problems"][0]
    r = json.loads(text(bad))
    assert not r["valid"] and "R<deg>:<length>" in r["problems"][0]
    kinds = [c.type for c in preview.content]
    assert kinds == ["text", "image"] and preview.content[1].mime_type == "image/png"
    assert "alternating" in text(samples)


def test_solver_tools_reject_bad_input_before_the_solver():
    """Every call here fails its checks, so no solve is queued whatever the state of Docker
    (the queue itself is tested with a fake solver in tests/test_jobs.py)."""
    async def go(s):
        return [await s.call_tool(name, args) for name, args in (
            ("start_simulation", {"code": "V40@0,0", "max_stretch": 0.9}),
            ("start_simulation", {"code": "V40@0,0", "steps": 0}),
            ("start_simulation", {"code": "V40@0,0", "pre_steps": 0}),
            ("start_simulation", {"code": "V40@0,0", "thickness_mm": -0.1}),
            ("buckle", {"code": "V40@0,0", "thickness_mm": 0}),          # 0 used to mean "default"
            ("check_design", {"code": "V40@0,0", "L": 0}),
            ("job_status", {"job_id": "00000000"}),
            ("wait_for_job", {"job_id": "00000000", "timeout_s": -5}),
        )]
    stretch, steps, pre, thick, buckle0, sheet, missing, wait = [json.loads(text(r)) for r in call(go)]
    assert not stretch["ok"] and "max_stretch" in stretch["errors"][0]
    assert not steps["ok"] and "steps" in steps["errors"][0]
    assert not pre["ok"] and "pre_steps" in pre["errors"][0]
    assert not thick["ok"] and "h > 0" in thick["errors"][0]
    assert not buckle0["ok"] and "h > 0" in buckle0["errors"][0]
    assert not sheet["valid"] and "L > 0" in sheet["problems"][0]
    assert missing == wait == {"error": "no such job"}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
