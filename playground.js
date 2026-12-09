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
    color: "#4C78A8",
    make: (hp) => (p, g) => [p[0] - hp.gdLr * g[0], p[1] - hp.gdLr * g[1]],
  },
  adam: {
    label: "Adam (diagonal)",
    color: "#E45756",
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
    color: "#8E6CC7",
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
if (typeof document !== "undefined") {
  const $ = (id) => document.getElementById(id);
  const KEYS = ["gd", "adam", "full"];
  const VIEW = 2.0; // canvas shows [-VIEW, VIEW]^2
  const TOL = 1e-4;

  function readParams() {
    const theta = +$("theta").value;
    const kappa = 10 ** +$("kappa").value;
    const steps = +$("steps").value;
    const hp = {
      lr: 10 ** +$("lr").value,
      gdLr: +$("gdlr").value, // multiplied by 1/lambda_max = 1
      b1: 0.9,
      b2: 0.999,
      eps: 1e-8,
    };
    $("theta-out").textContent = theta + "°";
    $("kappa-out").textContent = kappa.toFixed(kappa < 10 ? 1 : 0);
    $("lr-out").textContent = hp.lr.toPrecision(2);
    $("gdlr-out").textContent = hp.gdLr.toFixed(2);
    $("steps-out").textContent = steps;
    return { theta, kappa, steps, hp };
  }

  // ---- contour background
  function drawBackground(ctx, problem) {
    const W = ctx.canvas.width, Hh = ctx.canvas.height;
    const img = ctx.createImageData(W, Hh);
    for (let py = 0; py < Hh; py++) {
      for (let px = 0; px < W; px++) {
        const x = ((px + 0.5) / W) * 2 * VIEW - VIEW;
        const y = VIEW - ((py + 0.5) / Hh) * 2 * VIEW;
        const L = lossOf(problem.H, [x, y]);
        const band = Math.floor(Math.log(L + 1e-6) * 2.2); // log-spaced bands
        const shade = 0.55 + 0.45 * Math.tanh(Math.log(L + 1e-3) / 3 + 0.4);
        const edge = band % 2 === 0 ? 1.0 : 0.94;
        const k = (py * W + px) * 4;
        img.data[k] = 255 * edge * (0.98 - 0.25 * (1 - shade));
        img.data[k + 1] = 255 * edge * (0.97 - 0.35 * (1 - shade));
        img.data[k + 2] = 255 * edge * (0.95 - 0.45 * (1 - shade));
        img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    // principal axes of H (dashed): shows how the valley is rotated
    const toPx = (p) => [((p[0] + VIEW) / (2 * VIEW)) * W, ((VIEW - p[1]) / (2 * VIEW)) * Hh];
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(0,0,0,0.25)";
    for (const e of [[1, 0], [0, 1]]) {
      const d = matVec(problem.R, e);
      const a = toPx([-3 * d[0], -3 * d[1]]), b = toPx([3 * d[0], 3 * d[1]]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    ctx.restore();
    return toPx;
  }

  function drawPaths(ctx, toPx, results, upto) {
    for (const key of KEYS) {
      if (!$("show-" + key).checked) continue;
      const path = results[key].path;
      const n = Math.min(upto, path.length);
      ctx.strokeStyle = OPTIMIZERS[key].color;
      ctx.fillStyle = OPTIMIZERS[key].color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const [x, y] = toPx(path[i]);
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      }
      ctx.stroke();
      if (n > 0) {
        const [x, y] = toPx(path[n - 1]);
        ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fill();
      }
    }
    // start and minimum markers
    ctx.fillStyle = "#222";
    const s = toPx(results.gd.path[0]);
    ctx.beginPath(); ctx.arc(s[0], s[1], 4, 0, 2 * Math.PI); ctx.fill();
    const o = toPx([0, 0]);
    ctx.font = "16px sans-serif"; ctx.fillText("★", o[0] - 6, o[1] + 6);
  }

  // ---- simple line chart helper (log10 y-axis)
  function lineChart(canvas, series, opts) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, Hh = canvas.height, pad = { l: 46, r: 10, t: 10, b: 30 };
    ctx.clearRect(0, 0, W, Hh);
    const ymin = opts.ymin, ymax = opts.ymax, xmax = opts.xmax;
    const X = (x) => pad.l + (x / xmax) * (W - pad.l - pad.r);
    const Y = (y) => pad.t + ((ymax - y) / (ymax - ymin)) * (Hh - pad.t - pad.b);
    ctx.strokeStyle = "#ddd"; ctx.fillStyle = "#666"; ctx.font = "11px sans-serif";
    for (let y = Math.ceil(ymin); y <= ymax; y += 2) {
      ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(W - pad.r, Y(y)); ctx.stroke();
      ctx.fillText("1e" + y, 6, Y(y) + 4);
    }
    for (const xt of opts.xticks) ctx.fillText(xt.label, X(xt.x) - 8, Hh - 10);
    ctx.fillText(opts.xlabel, W / 2 - 20, Hh - 0);
    for (const s of series) {
      ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
      s.points.forEach(([x, y], i) => {
        const yy = Math.max(ymin, Math.min(ymax, y));
        i === 0 ? ctx.moveTo(X(x), Y(yy)) : ctx.lineTo(X(x), Y(yy));
      });
      ctx.stroke();
      if (opts.marker !== undefined) {
        ctx.setLineDash([3, 3]); ctx.strokeStyle = "#999"; ctx.beginPath();
        ctx.moveTo(X(opts.marker), pad.t); ctx.lineTo(X(opts.marker), Hh - pad.b); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  let anim = null, state = null;

  function compute() {
    const P = readParams();
    const problem = makeProblem(P.theta, P.kappa);
    const results = {};
    for (const k of KEYS) results[k] = run(problem, k, P.hp, P.steps);
    state = { P, problem, results };

    // readout
    $("readout").innerHTML = KEYS.map((k) => {
      const n = stepsToReach(results[k].losses, TOL);
      return `<span style="color:${OPTIMIZERS[k].color}">●</span> ${OPTIMIZERS[k].label}: ` +
        (n === null ? `not below 1e-4 in ${P.steps} steps` : `<b>${n}</b> steps to loss &lt; 1e-4`);
    }).join("<br>");

    // loss-vs-step chart
    lineChart($("loss-chart"), KEYS.filter((k) => $("show-" + k).checked).map((k) => ({
      color: OPTIMIZERS[k].color,
      points: results[k].losses.map((l, i) => [i, Math.log10(l + 1e-16)]),
    })), { ymin: -12, ymax: 1, xmax: P.steps, xlabel: "step",
      xticks: [0, 0.5, 1].map((f) => ({ x: f * P.steps, label: String(Math.round(f * P.steps)) })) });

    // sweep chart: final loss vs theta (same kappa, lr, steps)
    const sweep = {};
    for (const k of KEYS) sweep[k] = [];
    for (let th = 0; th <= 90; th += 2) {
      const pr = makeProblem(th, P.kappa);
      for (const k of KEYS) {
        const r = run(pr, k, P.hp, P.steps);
        const last = r.losses.length - 1 < P.steps ? 1e3 : r.losses[r.losses.length - 1];
        sweep[k].push([th, Math.log10(last + 1e-16)]);
      }
    }
    lineChart($("sweep-chart"), KEYS.filter((k) => $("show-" + k).checked).map((k) => ({
      color: OPTIMIZERS[k].color, points: sweep[k],
    })), { ymin: -12, ymax: 1, xmax: 90, xlabel: "rotation θ (deg)", marker: P.theta,
      xticks: [0, 45, 90].map((x) => ({ x, label: x + "°" })) });

    animate();
  }

  function animate() {
    if (anim) cancelAnimationFrame(anim);
    const ctx = $("landscape").getContext("2d");
    let i = 1;
    const total = state.P.steps + 1;
    const perFrame = Math.max(1, Math.round(total / 120));
    const frame = () => {
      const toPx = drawBackground(ctx, state.problem);
      drawPaths(ctx, toPx, state.results, i);
      i += perFrame;
      if (i <= total) anim = requestAnimationFrame(frame);
    };
    frame();
  }

  window.addEventListener("DOMContentLoaded", () => {
    for (const id of ["theta", "kappa", "lr", "gdlr", "steps", "show-gd", "show-adam", "show-full"])
      $(id).addEventListener("input", compute);
    $("replay").addEventListener("click", animate);
    compute();
  });
}

if (typeof module !== "undefined") module.exports = { makeProblem, run, stepsToReach, symFn, OPTIMIZERS };
