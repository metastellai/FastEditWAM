#!/usr/bin/env python3
"""Build a local HTML gallery for FastWAM eval videos."""

from __future__ import annotations

import argparse
import json
import re
from html import escape
from pathlib import Path


VIDEO_RE = re.compile(r"step_(?P<step>\d+)_rank_(?P<rank>\d+)\.mp4$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Run directory containing an eval/ folder.")
    parser.add_argument("--output", default=None, help="Output HTML path. Defaults to RUN_DIR/eval_gallery.html.")
    parser.add_argument("--title", default=None, help="Page title. Defaults to the run directory name.")
    return parser.parse_args()


def relpath(path: Path, start: Path) -> str:
    return path.resolve().relative_to(start.resolve()).as_posix()


def collect_videos(run_dir: Path) -> dict[str, list[dict[str, object]]]:
    eval_dir = run_dir / "eval"
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Missing eval directory: {eval_dir}")

    by_step: dict[str, list[dict[str, object]]] = {}
    for video in sorted(eval_dir.glob("*.mp4")):
        match = VIDEO_RE.match(video.name)
        if match is None:
            continue
        step = str(int(match.group("step")))
        by_step.setdefault(step, []).append(
            {
                "rank": int(match.group("rank")),
                "path": relpath(video, run_dir),
                "name": video.name,
            }
        )

    for rows in by_step.values():
        rows.sort(key=lambda item: int(item["rank"]))
    return dict(sorted(by_step.items(), key=lambda item: int(item[0])))


def build_html(title: str, videos: dict[str, list[dict[str, object]]]) -> str:
    if not videos:
        raise ValueError("No eval videos matching step_XXXXXX_rank_XXX.mp4 were found.")

    data = json.dumps(videos, indent=2)
    steps = list(videos)
    latest = steps[-1]
    escaped_title = escape(title)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escaped_title} eval gallery</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --text: #18202b;
      --muted: #5d6978;
      --line: #d8dee8;
      --accent: #1463ff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      border-bottom: 1px solid var(--line);
      background: rgba(246, 247, 249, 0.94);
      backdrop-filter: blur(10px);
    }}
    .bar {{
      display: grid;
      grid-template-columns: minmax(180px, 1fr) auto;
      gap: 16px;
      align-items: center;
      max-width: 1480px;
      margin: 0 auto;
      padding: 14px 18px;
    }}
    h1 {{
      margin: 0;
      font-size: 18px;
      font-weight: 650;
      letter-spacing: 0;
    }}
    .meta {{
      margin-top: 3px;
      color: var(--muted);
      font-size: 13px;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      justify-content: flex-end;
      gap: 8px;
    }}
    button, select {{
      min-height: 34px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel);
      color: var(--text);
      font: inherit;
      font-size: 14px;
    }}
    button {{
      padding: 0 11px;
      cursor: pointer;
    }}
    button.primary {{
      border-color: var(--accent);
      background: var(--accent);
      color: white;
    }}
    select {{
      padding: 0 32px 0 10px;
    }}
    main {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 18px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
      align-items: start;
    }}
    .tile {{
      overflow: hidden;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
    }}
    .tile-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 10px;
      border-bottom: 1px solid var(--line);
      font-size: 13px;
    }}
    .rank {{
      font-weight: 650;
    }}
    .file {{
      overflow: hidden;
      color: var(--muted);
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    video {{
      display: block;
      width: 100%;
      max-height: 78vh;
      background: #111;
    }}
    .empty {{
      padding: 28px;
      color: var(--muted);
      border: 1px dashed var(--line);
      border-radius: 8px;
      background: var(--panel);
    }}
    @media (max-width: 760px) {{
      .bar {{
        grid-template-columns: 1fr;
      }}
      .controls {{
        justify-content: flex-start;
      }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="bar">
      <div>
        <h1>{escaped_title}</h1>
        <div class="meta"><span id="stepMeta"></span></div>
      </div>
      <div class="controls">
        <button id="prevStep" type="button">Prev</button>
        <select id="stepSelect" aria-label="Step"></select>
        <button id="nextStep" type="button">Next</button>
        <button id="latestStep" class="primary" type="button">Latest</button>
      </div>
    </div>
  </header>
  <main>
    <div id="grid" class="grid"></div>
  </main>
  <script>
    const videos = {data};
    const steps = Object.keys(videos).sort((a, b) => Number(a) - Number(b));
    const latest = "{latest}";
    const select = document.getElementById("stepSelect");
    const grid = document.getElementById("grid");
    const stepMeta = document.getElementById("stepMeta");

    for (const step of steps) {{
      const option = document.createElement("option");
      option.value = step;
      option.textContent = `step ${{Number(step).toLocaleString()}}`;
      select.appendChild(option);
    }}

    function stepFromUrl() {{
      const params = new URLSearchParams(window.location.search);
      const step = params.get("step");
      return step && videos[step] ? step : latest;
    }}

    function updateUrl(step) {{
      const url = new URL(window.location.href);
      url.searchParams.set("step", step);
      window.history.replaceState(null, "", url);
    }}

    function render(step) {{
      select.value = step;
      updateUrl(step);
      const rows = videos[step] || [];
      stepMeta.textContent = `${{rows.length}} videos at step ${{Number(step).toLocaleString()}} · ${{steps.length}} eval steps total`;
      grid.innerHTML = "";
      if (!rows.length) {{
        grid.innerHTML = '<div class="empty">No videos for this step.</div>';
        return;
      }}
      for (const item of rows) {{
        const tile = document.createElement("section");
        tile.className = "tile";
        tile.innerHTML = `
          <div class="tile-head">
            <span class="rank">rank ${{String(item.rank).padStart(3, "0")}}</span>
            <span class="file" title="${{item.name}}">${{item.name}}</span>
          </div>
          <video src="${{item.path}}" controls loop muted preload="metadata"></video>
        `;
        grid.appendChild(tile);
      }}
    }}

    function move(delta) {{
      const idx = steps.indexOf(select.value);
      const next = Math.min(Math.max(idx + delta, 0), steps.length - 1);
      render(steps[next]);
    }}

    select.addEventListener("change", () => render(select.value));
    document.getElementById("prevStep").addEventListener("click", () => move(-1));
    document.getElementById("nextStep").addEventListener("click", () => move(1));
    document.getElementById("latestStep").addEventListener("click", () => render(latest));
    window.addEventListener("keydown", (event) => {{
      if (event.key === "ArrowLeft") move(-1);
      if (event.key === "ArrowRight") move(1);
    }});

    render(stepFromUrl());
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    output = Path(args.output) if args.output else run_dir / "eval_gallery.html"
    if not output.is_absolute():
        output = Path.cwd() / output

    videos = collect_videos(run_dir)
    title = args.title or run_dir.name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_html(title, videos), encoding="utf-8")
    print(f"Saved {output}")
    print(f"Indexed {sum(len(rows) for rows in videos.values())} videos across {len(videos)} steps.")


if __name__ == "__main__":
    main()
