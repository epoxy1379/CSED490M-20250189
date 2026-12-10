// playground.js — "Adam trusts the axes" interactive demo
// Minimises a rotated 2D quadratic  L(phi) = 1/2 phi^T H phi,
//   H = R(theta) diag(1, 1/kappa) R(theta)^T
// with three full-batch optimizers:
//   GD          : rotation-equivariant, no preconditioning
//   Adam        : diagonal preconditioner  diag(v)^(-1/2)
//   Full-matrix : full preconditioner (EMA of g g^T)^(-1/2)  — what Shampoo approximates
// The start point is rotated together with the problem, so for every theta the
// problem is *the same problem* seen in a different coordinate system.

// ---------------------------------------------------------------- math core
const START_EIG = [-1.6, 0.9]; // start point written in the eigenbasis

function rot(t) {
  const c = Math.cos(t), s = Math.sin(t);
  return [[c, -s], [s, c]];
}
function matVec(A, x) {
  return [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]];
}

function makeProblem(thetaDeg, kappa) {
  const t = (thetaDeg * Math.PI) / 180;
  const R = rot(t);
  const l1 = 1.0, l2 = 1.0 / kappa;
  const c = Math.cos(t), s = Math.sin(t);
  // H = R diag(l1,l2) R^T
  const H = [
    [l1 * c * c + l2 * s * s, (l1 - l2) * c * s],
    [(l1 - l2) * c * s, l1 * s * s + l2 * c * c],
  ];
  return { H, R, lmax: l1, start: matVec(R, START_EIG) };
}
const lossOf = (H, p) => 0.5 * (p[0] * (H[0][0] * p[0] + H[0][1] * p[1]) + p[1] * (H[1][0] * p[0] + H[1][1] * p[1]));
const gradOf = (H, p) => matVec(H, p);

// apply scalar function f to the eigenvalues of a symmetric 2x2 matrix
function symFn(M, f) {
  const a = M[0][0], b = M[0][1], d = M[1][1];
  const mid = (a + d) / 2, disc = Math.sqrt(((a - d) / 2) ** 2 + b * b);
  const e1 = mid + disc, e2 = mid - disc;
  let u;
  if (Math.abs(b) > 1e-15) {
    u = [e1 - d, b];
  } else {
    u = a >= d ? [1, 0] : [0, 1];
  }
  const n = Math.hypot(u[0], u[1]);
  u = [u[0] / n, u[1] / n];
  const w = [-u[1], u[0]];
  const f1 = f(Math.max(e1, 0)), f2 = f(Math.max(e2, 0));
  return [
    [f1 * u[0] * u[0] + f2 * w[0] * w[0], f1 * u[0] * u[1] + f2 * w[0] * w[1]],
    [f1 * u[1] * u[0] + f2 * w[1] * w[0], f1 * u[1] * u[1] + f2 * w[1] * w[1]],
  ];
}

// --------------------------------------------------------------- optimizers
// each factory returns step(p, g, t) -> new p   (t starts at 1)
const OPTIMIZERS = {
  gd: {
    label: "Gradient descent",
    color: "#FF7F9F",
    make: (hp) => (p, g) => [p[0] - hp.gdLr * g[0], p[1] - hp.gdLr * g[1]],
  },
  adam: {
    label: "Adam (diagonal)",
    color: "#8DE1F5",
    make: (hp) => {
      const { lr, b1, b2, eps } = hp;
      let m = [0, 0], v = [0, 0];
      return (p, g, t) => {
        const out = [0, 0];
        for (let i = 0; i < 2; i++) {
          m[i] = b1 * m[i] + (1 - b1) * g[i];
          v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
          const mh = m[i] / (1 - b1 ** t), vh = v[i] / (1 - b2 ** t);
          out[i] = p[i] - (lr * mh) / (Math.sqrt(vh) + eps);
        }
        return out;
      };
    },
  },
  full: {
    label: "Full-matrix Adam",
    color: "#9D5CE6",
    make: (hp) => {
      const { lr, b1, b2, eps } = hp;
      let m = [0, 0], V = [[0, 0], [0, 0]];
      return (p, g, t) => {
        m = [b1 * m[0] + (1 - b1) * g[0], b1 * m[1] + (1 - b1) * g[1]];
        for (let i = 0; i < 2; i++)
          for (let j = 0; j < 2; j++) V[i][j] = b2 * V[i][j] + (1 - b2) * g[i] * g[j];
        const c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
        const mh = [m[0] / c1, m[1] / c1];
        const Vh = [[V[0][0] / c2, V[0][1] / c2], [V[1][0] / c2, V[1][1] / c2]];
        const P = symFn(Vh, (e) => 1 / (Math.sqrt(e) + eps)); // (Vh^{1/2} + eps I)^{-1}
        const d = matVec(P, mh);
        return [p[0] - lr * d[0], p[1] - lr * d[1]];
      };
    },
  },
};

function run(problem, key, hp, steps) {
  const step = OPTIMIZERS[key].make(hp);
  let p = problem.start.slice();
  const path = [p], losses = [lossOf(problem.H, p)];
  for (let t = 1; t <= steps; t++) {
    p = step(p, gradOf(problem.H, p), t);
    if (!isFinite(p[0]) || !isFinite(p[1]) || Math.abs(p[0]) > 1e6) break;
    path.push(p);
    losses.push(lossOf(problem.H, p));
  }
  return { path, losses };
}

function stepsToReach(losses, tol) {
  const i = losses.findIndex((l) => l < tol);
  return i < 0 ? null : i;
}

// ------------------------------------------------------------------ UI / DOM
// Every <figure class="playground"> on the page becomes an independent demo.
// Options (data attributes on the figure):
//   data-theta="30"        initial rotation in degrees
//   data-kappa="2"         initial log10(kappa)
// Initial slider values (real units): data-theta="45" data-kappa="100" data-lr="0.05"
//   data-gdlr="1" (× 1/λmax) data-step="100". Every slider has a reset button that returns it
//   to this initial value. Figures with the same data-sync="name" share κ, α, GD α and step.
//   data-lock-theta        hide the θ slider (θ stays fixed)
//   data-opts="gd,adam"    optimizers that get a toggle (default: gd,adam,full)
//   data-on="gd,adam"      optimizers switched on at load (default: all of data-opts)
//   data-sweep="0"         hide the "loss at step t vs θ" chart
//   data-step="0"          initial value of the step slider
// No animation: everything drawn is a function of the sliders only.
if (typeof document !== "undefined") {
  const VIEW = 2.3; // canvas shows [-VIEW, VIEW]^2 (Adam overshoots to ~2.1 at small θ)
  const TOL = 1e-4;
  const SHORT = { gd: "GD", adam: "Adam", full: "Full-matrix" };
  const MAX_STEPS = 600; // runs are computed once to this horizon; the step slider only selects what is shown
  const num = (v, dflt) => (v === undefined || v === "" || isNaN(+v) ? dflt : +v);
  const log10 = (x) => Math.round(Math.log10(x) * 100) / 100;

  // one slider row: name, current value, reset button, range input (data-init = initial value)
  function slider(key, label, min, max, step, value) {
    const plain = label.replace(/<[^>]+>/g, "");
    return `<div class="ctl">
        <div class="ctl-head"><span class="ctl-name">${label}</span><output data-k="${key}-out"></output>
          <button type="button" class="reset" data-reset="${key}" title="Reset ${plain}" aria-label="Reset ${plain}">↺</button></div>
        <input data-k="${key}" type="range" min="${min}" max="${max}" step="${step}" value="${value}" data-init="${value}" aria-label="${plain}">
      </div>`;
  }
  // show a slider's reset button only while its value differs from the initial one
  function refreshResets(fig) {
    fig.querySelectorAll("[data-reset]").forEach((b) => {
      const inp = fig.querySelector(`[data-k="${b.dataset.reset}"]`);
      b.hidden = +inp.value === +inp.dataset.init;
    });
  }
  function wireResets(fig) {
    fig.querySelectorAll("[data-reset]").forEach((b) => b.addEventListener("click", () => {
      const inp = fig.querySelector(`[data-k="${b.dataset.reset}"]`);
      inp.value = inp.dataset.init;
      inp.dispatchEvent(new Event("input"));
    }));
  }

  // slider sync between figures with the same data-sync
  const SYNC_KEYS = ["kappa", "lr", "gdlr", "steps"];
  const groups = {};

  function buildMarkup(fig) {
    const d = fig.dataset;
    const opts = (d.opts || "gd,adam,full").split(",");
    const on = (d.on || opts.join(",")).split(",");
    const sweep = d.sweep !== "0";
    const thetaCtl = d.lockTheta !== undefined
      ? `<input data-k="theta" type="hidden" value="${d.theta || 0}">
         <p class="fixed">Rotation θ fixed at ${d.theta || 0}°, valley aligned with the axes</p>`
      : slider("theta", "Rotation θ", 0, 90, 1, num(d.theta, 30));
    const toggles = opts.map((k) =>
      `<label><input type="checkbox" data-k="show-${k}" ${on.includes(k) ? "checked" : ""}>
        <span class="sw ${k}"></span>${SHORT[k]}</label>`).join("");
    const caption = fig.querySelector("figcaption");
    fig.innerHTML = `
      <div class="pg-grid">
        <canvas data-k="landscape" width="420" height="420" aria-label="Loss landscape with optimizer trajectories"></canvas>
        <div class="controls">
          ${thetaCtl}
          ${slider("kappa", "Condition number κ", 0, 3, 0.05, log10(num(d.kappa, 100)))}
          ${slider("lr", "Adam learning rate α", -3, -0.3, 0.05, log10(num(d.lr, 0.05)))}
          ${slider("gdlr", "GD learning rate (× 1/λ<sub>max</sub>)", 0.05, 1.95, 0.05, num(d.gdlr, 1))}
          ${slider("steps", "Step t", 0, MAX_STEPS, 1, num(d.step, 0))}
          <div class="toggles">${toggles}</div>
          <div class="readout-head">Loss at step t</div>
          <div data-k="readout" class="readout" aria-live="polite"></div>
        </div>
      </div>
      <div class="charts">
        <div><h4>Loss over steps</h4><canvas data-k="loss-chart" width="380" height="200"></canvas></div>
        ${sweep ? `<div><h4>Loss at step t, for every rotation θ</h4><canvas data-k="sweep-chart" width="380" height="200"></canvas></div>` : ""}
      </div>`;
    if (caption) fig.appendChild(caption);
    return { opts, sweep };
  }

  // ---- contour background: navy colormap, low loss = dark, plus thin log-spaced level lines
  const STOPS = [ // [position, r, g, b]: deep navy at the minimum, pale blue far away
    [0.0, 3, 8, 26],
    [0.3, 14, 32, 78],
    [0.6, 48, 88, 160],
    [0.85, 140, 172, 220],
    [1.0, 226, 234, 246],
  ];
  function cmap(u) {
    u = Math.max(0, Math.min(1, u));
    for (let i = 1; i < STOPS.length; i++) {
      if (u <= STOPS[i][0]) {
        const [p0, r0, g0, b0] = STOPS[i - 1], [p1, r1, g1, b1] = STOPS[i];
        const f = (u - p0) / (p1 - p0);
        return [r0 + f * (r1 - r0), g0 + f * (g1 - g0), b0 + f * (b1 - b0)];
      }
    }
    return STOPS[STOPS.length - 1].slice(1);
  }

  function drawBackground(ctx, problem) {
    const W = ctx.canvas.width, Hh = ctx.canvas.height;
    const LO = -4, HI = Math.log10(lossOf(problem.H, [VIEW, VIEW]) + lossOf(problem.H, [VIEW, -VIEW]));
    const level = new Float32Array(W * Hh);
    for (let py = 0; py < Hh; py++) {
      for (let px = 0; px < W; px++) {
        const x = ((px + 0.5) / W) * 2 * VIEW - VIEW;
        const y = VIEW - ((py + 0.5) / Hh) * 2 * VIEW;
        level[py * W + px] = Math.log10(lossOf(problem.H, [x, y]) + 1e-12);
      }
    }
    const img = ctx.createImageData(W, Hh);
    const band = (l) => Math.floor(l * 2); // a level line every half decade of loss
    for (let py = 0; py < Hh; py++) {
      for (let px = 0; px < W; px++) {
        const i = py * W + px, l = level[i];
        let [r, g, b] = cmap((l - LO) / (HI - LO));
        const bi = band(l);
        const edge = (px + 1 < W && band(level[i + 1]) !== bi) || (py + 1 < Hh && band(level[i + W]) !== bi);
        if (edge && l > LO - 1) {
          const lum = (0.3 * r + 0.59 * g + 0.11 * b) / 255;
          const t = lum < 0.45 ? 0.28 : -0.18; // light lines on dark, dark lines on light
          const tgt = t > 0 ? 255 : 10;
          r += Math.abs(t) * (tgt - r); g += Math.abs(t) * (tgt - g); b += Math.abs(t) * (tgt - b);
        }
        const k = i * 4;
        img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    // principal axes of H (dashed): shows how the valley is rotated
    const toPx = (p) => [((p[0] + VIEW) / (2 * VIEW)) * W, ((VIEW - p[1]) / (2 * VIEW)) * Hh];
    ctx.save();
    ctx.setLineDash([3, 5]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(255,255,255,0.45)";
    for (const e of [[1, 0], [0, 1]]) {
      const d = matVec(problem.R, e);
      const a = toPx([-4 * d[0], -4 * d[1]]), b = toPx([4 * d[0], 4 * d[1]]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    ctx.restore();
    return toPx;
  }

  function drawPaths(ctx, toPx, results, keys, upto) {
    for (const key of keys) {
      const path = results[key].path;
      const n = Math.min(upto, path.length);
      ctx.strokeStyle = OPTIMIZERS[key].color;
      ctx.fillStyle = OPTIMIZERS[key].color;
      ctx.lineWidth = 2.25;
      ctx.lineJoin = "round";
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const [x, y] = toPx(path[i]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
      if (n > 0) {
        const [x, y] = toPx(path[n - 1]);
        ctx.beginPath(); ctx.arc(x, y, 5, 0, 2 * Math.PI); ctx.fill();
        ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.5; ctx.stroke();
      }
    }
    // start and minimum markers
    const s = toPx(results.start);
    ctx.fillStyle = "#FFFFFF"; ctx.strokeStyle = "#0B1430"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(s[0], s[1], 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    const o = toPx([0, 0]); // minimum: small white cross
    ctx.fillRect(o[0] - 6, o[1] - 1, 12, 2); ctx.fillRect(o[0] - 1, o[1] - 6, 2, 12);
  }

  const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  const sup = (n) => String(n).split("").map((c) => SUP[c]).join("");

  // ---- simple line chart helper (log10 y-axis)
  function lineChart(canvas, series, opts) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, Hh = canvas.height, pad = { l: 44, r: 12, t: 12, b: 38 };
    ctx.clearRect(0, 0, W, Hh);
    const ymin = opts.ymin, ymax = opts.ymax, xmax = opts.xmax;
    const X = (x) => pad.l + (x / xmax) * (W - pad.l - pad.r);
    const Y = (y) => pad.t + ((ymax - y) / (ymax - ymin)) * (Hh - pad.t - pad.b);
    ctx.strokeStyle = "#ECECEC"; ctx.fillStyle = "#777";
    ctx.font = "11px 'Instrument Sans', system-ui, sans-serif"; ctx.lineWidth = 1;
    for (let y = Math.ceil(ymin); y <= ymax; y += 2) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(W - pad.r, Y(y)); ctx.stroke();
      ctx.fillText("10" + sup(y), 8, Y(y) + 4);
    }
    ctx.textAlign = "center";
    for (const xt of opts.xticks) ctx.fillText(xt.label, X(xt.x), Hh - pad.b + 16);
    ctx.fillText(opts.xlabel, pad.l + (W - pad.l - pad.r) / 2, Hh - 5);
    ctx.textAlign = "left";
    for (const s of series) {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
      s.points.forEach(([x, y], i) => {
        const yy = Math.max(ymin, Math.min(ymax, y));
        i === 0 ? ctx.moveTo(X(x), Y(yy)) : ctx.lineTo(X(x), Y(yy));
      });
      ctx.stroke();
    }
    if (opts.marker !== undefined) {
      ctx.setLineDash([3, 3]); ctx.strokeStyle = "#B5B5B5"; ctx.lineWidth = 1; ctx.beginPath();
      ctx.moveTo(X(opts.marker), pad.t); ctx.lineTo(X(opts.marker), Hh - pad.b); ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  function setup(fig) {
    const { opts, sweep } = buildMarkup(fig);
    const $ = (k) => fig.querySelector(`[data-k="${k}"]`);
    let cache = null; // runs + background for the current (θ, κ, α, GD lr); the step slider reuses it

    function readParams() {
      const theta = +$("theta").value;
      const kappa = 10 ** +$("kappa").value;
      const step = +$("steps").value;
      const hp = { lr: 10 ** +$("lr").value, gdLr: +$("gdlr").value, b1: 0.9, b2: 0.999, eps: 1e-8 };
      if ($("theta-out")) $("theta-out").textContent = theta + "°";
      $("kappa-out").textContent = kappa.toFixed(kappa < 10 ? 1 : 0);
      $("lr-out").textContent = hp.lr.toPrecision(2);
      $("gdlr-out").textContent = hp.gdLr.toFixed(2);
      $("steps-out").textContent = step;
      return { theta, kappa, step, hp, key: [theta, kappa, hp.lr, hp.gdLr].join("|") };
    }

    const fmt = (x) => { const [m, e] = x.toExponential(1).split("e"); return `${m}×10<sup>${(+e).toString().replace("-", "−")}</sup>`; };
    // loss after `step` steps (a run that diverged counts as 1e3)
    const lossAt = (r, step) => (step < r.losses.length ? r.losses[step] : 1e3);

    function recompute(P) {
      const problem = makeProblem(P.theta, P.kappa);
      const results = { start: problem.start };
      for (const k of opts) results[k] = run(problem, k, P.hp, MAX_STEPS);
      const sweepRuns = [];
      if (sweep) {
        for (let th = 0; th <= 90; th += 2) {
          const pr = makeProblem(th, P.kappa), rs = {};
          for (const k of opts) rs[k] = run(pr, k, P.hp, MAX_STEPS);
          sweepRuns.push([th, rs]);
        }
      }
      const ctx = $("landscape").getContext("2d");
      drawBackground(ctx, problem);
      const bg = ctx.getImageData(0, 0, ctx.canvas.width, ctx.canvas.height);
      cache = { key: P.key, problem, results, sweepRuns, bg };
    }

    function draw() {
      refreshResets(fig);
      const P = readParams();
      if (!cache || cache.key !== P.key) recompute(P);
      const { problem, results, sweepRuns, bg } = cache;
      const keys = opts.filter((k) => $("show-" + k).checked);

      // landscape: trajectories up to step t
      const ctx = $("landscape").getContext("2d");
      ctx.putImageData(bg, 0, 0);
      const W = ctx.canvas.width, Hh = ctx.canvas.height;
      const toPx = (p) => [((p[0] + VIEW) / (2 * VIEW)) * W, ((VIEW - p[1]) / (2 * VIEW)) * Hh];
      drawPaths(ctx, toPx, results, keys, P.step + 1);

      // readout at step t
      $("readout").innerHTML = opts.map((k) => {
        const r = results[k];
        const n = stepsToReach(r.losses.slice(0, P.step + 1), TOL);
        return `<div class="row"><span class="dot" style="background:${OPTIMIZERS[k].color}"></span>` +
          `<span class="name">${OPTIMIZERS[k].label}</span><span class="val">${fmt(lossAt(r, P.step))}</span>` +
          `<span class="hit">${n === null ? "" : `hit 10<sup>−4</sup> at step ${n}`}</span></div>`;
      }).join("");

      // loss vs step, drawn up to t (x-axis fixed so curves don't rescale)
      lineChart($("loss-chart"), keys.map((k) => ({
        color: OPTIMIZERS[k].color,
        points: results[k].losses.slice(0, P.step + 1).map((l, i) => [i, Math.log10(l + 1e-16)]),
      })), { ymin: -12, ymax: 1, xmax: MAX_STEPS, xlabel: "step", marker: P.step,
        xticks: [0, 0.5, 1].map((f) => ({ x: f * MAX_STEPS, label: String(Math.round(f * MAX_STEPS)) })) });

      // loss at step t for every θ
      if (sweep) {
        lineChart($("sweep-chart"), keys.map((k) => ({
          color: OPTIMIZERS[k].color,
          points: sweepRuns.map(([th, rs]) => [th, Math.log10(lossAt(rs[k], P.step) + 1e-16)]),
        })), { ymin: -12, ymax: 1, xmax: 90, xlabel: "rotation θ (deg)", marker: P.theta,
          xticks: [0, 45, 90].map((x) => ({ x, label: x + "°" })) });
      }
    }

    const sync = fig.dataset.sync;
    const me = { fig, $, draw };
    if (sync) {
      groups[sync] = groups[sync] || [];
      const first = groups[sync][0];
      if (first) for (const k of SYNC_KEYS) $(k).value = first.$(k).value; // start in agreement
      groups[sync].push(me);
    }
    fig.querySelectorAll("input").forEach((el) => el.addEventListener("input", () => {
      draw();
      const k = el.dataset.k;
      if (sync && SYNC_KEYS.includes(k)) {
        for (const other of groups[sync]) {
          if (other === me) continue;
          other.$(k).value = el.value;
          other.draw();
        }
      }
    }));
    wireResets(fig);
    draw();
  }

  // ---------------------------------------------------------------- SGD-only demo
  // <figure class="sgd-demo" data-kappa="2"> : axis-aligned valley, one GD trajectory, and the
  // rate curve rho(alpha) = max(|1 - alpha*lmax|, |1 - alpha*lmin|) with the optimum marked.
  function setupSGD(fig) {
    const d = fig.dataset;
    const caption = fig.querySelector("figcaption");
    fig.innerHTML = `
      <div class="pg-grid">
        <canvas data-k="landscape" width="420" height="420" aria-label="Gradient descent on an axis-aligned valley"></canvas>
        <div class="controls">
          ${slider("kappa", "Condition number κ", 0, 3, 0.05, log10(num(d.kappa, 10)))}
          ${slider("a", "Learning rate α (× 1/λ<sub>max</sub>)", 0.05, 2.05, 0.01, num(d.a, 1))}
          ${slider("t", "Step t", 0, 200, 1, num(d.step, 30))}
          <button type="button" data-k="best">Set α = 2/(λ<sub>max</sub>+λ<sub>min</sub>)</button>
          <div class="readout-head">Gradient descent</div>
          <div data-k="readout" class="readout" aria-live="polite"></div>
        </div>
      </div>
      <div class="charts">
        <div><h4>Rate per step ρ(α) = max<sub>i</sub> |1 − αλ<sub>i</sub>|</h4><canvas data-k="rate" width="380" height="220"></canvas></div>
        <div><h4>Loss over steps</h4><canvas data-k="loss" width="380" height="220"></canvas></div>
      </div>`;
    if (caption) fig.appendChild(caption);
    const $ = (k) => fig.querySelector(`[data-k="${k}"]`);
    const COL = OPTIMIZERS.gd.color, MAXT = 200, LONG = 100000;
    let cache = null;

    function rateChart(canvas, kappa, a) {
      const ctx = canvas.getContext("2d"), W = canvas.width, Hh = canvas.height;
      const pad = { l: 40, r: 12, t: 12, b: 38 }, X = (x) => pad.l + (x / 2.05) * (W - pad.l - pad.r);
      const Y = (y) => pad.t + (1 - Math.min(y, 1.2) / 1.2) * (Hh - pad.t - pad.b);
      ctx.clearRect(0, 0, W, Hh);
      ctx.font = "11px 'Instrument Sans', system-ui, sans-serif"; ctx.lineWidth = 1;
      ctx.strokeStyle = "#ECECEC"; ctx.fillStyle = "#777";
      for (const y of [0, 0.5, 1]) {
        ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(W - pad.r, Y(y)); ctx.stroke();
        ctx.fillText(y.toFixed(1), 10, Y(y) + 4);
      }
      ctx.textAlign = "center";
      for (const [x, lab] of [[0, "0"], [1, "1/λmax"], [2, "2/λmax"]]) ctx.fillText(lab, X(x), Hh - pad.b + 16);
      ctx.fillText("learning rate α", pad.l + (W - pad.l - pad.r) / 2, Hh - 5);
      ctx.textAlign = "left";
      const lmin = 1 / kappa, N = 300;
      const curve = (f, style, width, dash) => {
        ctx.strokeStyle = style; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath();
        for (let i = 0; i <= N; i++) { const x = (2.05 * i) / N; const y = f(x); i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)); }
        ctx.stroke(); ctx.setLineDash([]);
      };
      curve((x) => Math.abs(1 - x), "#B9B9B9", 1.25, [4, 3]);          // steep direction
      curve((x) => Math.abs(1 - x * lmin), "#B9B9B9", 1.25, [1, 3]);   // flat direction
      curve((x) => Math.max(Math.abs(1 - x), Math.abs(1 - x * lmin)), COL, 2.25, []);
      ctx.fillStyle = "#8A8A8A";
      ctx.fillText("|1 − αλmax|", X(0.47), Y(0.6));
      ctx.fillText("|1 − αλmin|", X(0.12), Y(1.0) - 6);
      // optimum and current alpha
      const aStar = 2 / (1 + lmin), rStar = (kappa - 1) / (kappa + 1);
      ctx.strokeStyle = "#B5B5B5"; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(X(aStar), pad.t); ctx.lineTo(X(aStar), Hh - pad.b); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#1F1F1F";
      ctx.beginPath(); ctx.arc(X(aStar), Y(rStar), 3.5, 0, 2 * Math.PI); ctx.fill();
      const r = Math.max(Math.abs(1 - a), Math.abs(1 - a * lmin));
      ctx.fillStyle = COL; ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(X(a), Y(r), 5.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }

    function draw() {
      refreshResets(fig);
      const kappa = 10 ** +$("kappa").value, a = +$("a").value, t = +$("t").value;
      $("kappa-out").textContent = kappa.toFixed(kappa < 10 ? 1 : 0);
      $("a-out").textContent = a.toFixed(2);
      $("t-out").textContent = t;
      const key = kappa + "|" + a;
      if (!cache || cache.key !== key) {
        const problem = makeProblem(0, kappa);
        const hp = { lr: 0.05, gdLr: a, b1: 0.9, b2: 0.999, eps: 1e-8 };
        const r = run(problem, "gd", hp, MAXT);
        const ctx = $("landscape").getContext("2d");
        drawBackground(ctx, problem);
        // steps to 1e-4: closed form per eigen-direction (avoids simulating 10^5 steps)
        const L0 = [START_EIG[0] ** 2 / 2, START_EIG[1] ** 2 / (2 * kappa)];
        const rate = [Math.abs(1 - a), Math.abs(1 - a / kappa)];
        let hit = null;
        if (Math.max(...rate) < 1) {
          for (let n = 0; n <= LONG; n++) {
            if (L0[0] * rate[0] ** (2 * n) + L0[1] * rate[1] ** (2 * n) < TOL) { hit = n; break; }
          }
        }
        cache = { key, problem, r, bg: ctx.getImageData(0, 0, ctx.canvas.width, ctx.canvas.height), hit, rho: Math.max(...rate) };
      }
      const { r, bg, hit, rho } = cache;
      const ctx = $("landscape").getContext("2d");
      ctx.putImageData(bg, 0, 0);
      const W = ctx.canvas.width, Hh = ctx.canvas.height;
      const toPx = (p) => [((p[0] + VIEW) / (2 * VIEW)) * W, ((VIEW - p[1]) / (2 * VIEW)) * Hh];
      drawPaths(ctx, toPx, { start: r.path[0], gd: r }, ["gd"], t + 1);
      const lossT = t < r.losses.length ? r.losses[t] : Infinity;
      const f = (x) => { if (!isFinite(x)) return "diverged"; const [m, e] = x.toExponential(1).split("e"); return `${m}×10<sup>${(+e).toString().replace("-", "−")}</sup>`; };
      $("readout").innerHTML =
        `<div class="row"><span class="dot" style="background:${COL}"></span><span class="name">rate ρ</span><span class="val">${rho.toFixed(3)}</span></div>` +
        `<div class="row"><span class="dot"></span><span class="name">loss at step t</span><span class="val">${f(lossT)}</span></div>` +
        `<div class="row"><span class="dot"></span><span class="name">steps to reach 10<sup>−4</sup></span><span class="val">${rho >= 1 ? "never" : hit === null ? "&gt; 10<sup>5</sup>" : hit}</span></div>`;
      rateChart($("rate"), kappa, a);
      lineChart($("loss"), [{ color: COL, points: r.losses.slice(0, t + 1).map((l, i) => [i, Math.log10(l + 1e-16)]) }],
        { ymin: -12, ymax: 1, xmax: MAXT, xlabel: "step", marker: t,
          xticks: [0, 100, 200].map((x) => ({ x, label: String(x) })) });
    }

    fig.querySelectorAll("input").forEach((el) => el.addEventListener("input", draw));
    wireResets(fig);
    $("best").addEventListener("click", () => {
      const kappa = 10 ** +$("kappa").value;
      $("a").value = (2 / (1 + 1 / kappa)).toFixed(2);
      draw();
    });
    draw();
  }

  // side notes: place the box just below the last line of the underlined phrase,
  // aligned with the left edge of the paragraph, so it never runs off the column
  function placeNote(note) {
    const body = note.querySelector(".note-body"), p = note.closest("p");
    if (!body || !p) return;
    const rects = note.getClientRects(), last = rects[rects.length - 1], pr = p.getBoundingClientRect();
    body.style.left = "0px";
    body.style.top = `${last.bottom - pr.top + 8}px`;
  }

  window.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".note").forEach((n) => {
      n.addEventListener("mouseenter", () => placeNote(n));
      n.addEventListener("focus", () => placeNote(n));
    });
    document.querySelectorAll("figure.playground").forEach(setup);
    document.querySelectorAll("figure.sgd-demo").forEach(setupSGD);
  });
}

if (typeof module !== "undefined") module.exports = { makeProblem, run, stepsToReach, symFn, OPTIMIZERS };