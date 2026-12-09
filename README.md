# Adam Trusts the Axes

Interactive blog post for the POSTECH Deep Learning course (Fall 2026).

It looks at when Adam's per-coordinate (diagonal) preconditioning fails on a rotated
ill-conditioned quadratic, and at how Shampoo approximates a full-matrix preconditioner.

## Files
- `index.html` — the post
- `style.css` — styling
- `playground.js` — interactive demo (GD vs. Adam vs. full-matrix Adam on a rotated quadratic)
- `assets/` — figures from the parser experiment
- `tools/wordcount.py` — checks the 1,200-word limit (references excluded)

## Run locally
```bash
python -m http.server 8000
# open http://localhost:8000
```

Author: Taehoon Kim
