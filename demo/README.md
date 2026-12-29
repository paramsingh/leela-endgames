# Doomer Leela demo

Static page at https://leela.param.codes. It replays precomputed games of Leela pushed along the
"loss minus win" direction at layer 9 (PRs 20, 21), next to norm-matched random pushes.

- `data/games.json` comes from `src/demo_games.py` (branch `claude/doomer-data`).
- No build step: `index.html`, `style.css`, `app.js`. Serve the folder with any static server, e.g.
  `python -m http.server -d demo`.
- Hosted with GitHub Pages from the `gh-pages` branch, which holds a copy of this folder.
