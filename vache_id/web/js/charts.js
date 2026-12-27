const NS = "http://www.w3.org/2000/svg";

export function s(tag, attributes = {}, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) if (value != null) node.setAttribute(key, value);
  node.append(...children.flat().filter((child) => child != null));
  return node;
}

const WIDTH = 640;
const PAD = { top: 12, right: 12, bottom: 24, left: 40 };

export function lineChart({ series, height = 200, yDomain, xLabel = (x) => x, yFormat = (y) => y.toFixed(2) }) {
  const points = series.flatMap((line) => line.values);
  const svg = s("svg", { viewBox: `0 0 ${WIDTH} ${height}`, class: "chart", role: "img" });
  if (!points.length) return svg;
  const xs = points.map((point) => point.x);
  const ys = points.map((point) => point.y);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs, Math.min(...xs) + 1)];
  let [y0, y1] = yDomain ?? [Math.min(...ys), Math.max(...ys)];
  if (y1 - y0 < 1e-6) { y0 -= 0.5; y1 += 0.5; }
  const x = (value) => PAD.left + ((value - x0) / (x1 - x0)) * (WIDTH - PAD.left - PAD.right);
  const y = (value) => height - PAD.bottom - ((value - y0) / (y1 - y0)) * (height - PAD.top - PAD.bottom);
  for (const tick of [0, 0.5, 1]) {
    const value = y0 + tick * (y1 - y0);
    svg.append(
      s("line", { x1: PAD.left, x2: WIDTH - PAD.right, y1: y(value), y2: y(value), class: "grid" }),
      s("text", { x: PAD.left - 8, y: y(value) + 4, "text-anchor": "end", class: "axis" }, yFormat(value)),
    );
  }
  svg.append(
    s("text", { x: PAD.left, y: height - 6, class: "axis" }, xLabel(x0)),
    s("text", { x: WIDTH - PAD.right, y: height - 6, "text-anchor": "end", class: "axis" }, xLabel(x1)),
  );
  for (const line of series) {
    if (!line.values.length) continue;
    const path = line.values.map((point, index) => `${index ? "L" : "M"}${x(point.x).toFixed(1)},${y(point.y).toFixed(1)}`).join("");
    svg.append(s("path", { d: path, fill: "none", stroke: line.color, "stroke-width": line.width ?? 2,
      "stroke-dasharray": line.dashed ? "4 4" : null, "stroke-linejoin": "round", "stroke-linecap": "round", opacity: line.opacity ?? 1 }));
    if (line.dots) {
      for (const point of line.values) {
        svg.append(s("circle", { cx: x(point.x), cy: y(point.y), r: 3.5, fill: "#fff", stroke: line.color, "stroke-width": 2 },
          s("title", {}, `${line.label} · ${xLabel(point.x)}: ${yFormat(point.y)}`)));
      }
    }
  }
  return svg;
}

export function histogram({ genuine, impostor, height = 200 }) {
  const all = [...genuine, ...impostor];
  const low = Math.max(-1, Math.floor(Math.min(...all) * 20) / 20);
  const high = Math.min(1, Math.ceil(Math.max(...all) * 20) / 20 + 0.0001);
  const bins = 40;
  const width = (high - low) / bins;
  const count = (values) => {
    const counts = new Array(bins).fill(0);
    for (const value of values) counts[Math.min(bins - 1, Math.max(0, Math.floor((value - low) / width)))] += 1;
    return counts.map((n) => n / Math.max(values.length, 1));
  };
  const [own, other] = [count(genuine), count(impostor)];
  const peak = Math.max(...own, ...other, 0.01);
  const svg = s("svg", { viewBox: `0 0 ${WIDTH} ${height}`, class: "chart", role: "img" });
  const x = (value) => PAD.left + ((value - low) / (high - low)) * (WIDTH - PAD.left - PAD.right);
  const y = (share) => height - PAD.bottom - (share / peak) * (height - PAD.top - PAD.bottom);
  svg.append(s("line", { x1: PAD.left, x2: WIDTH - PAD.right, y1: y(0), y2: y(0), class: "grid" }));
  for (const [counts, color] of [[other, "var(--orange)"], [own, "var(--blue)"]]) {
    counts.forEach((share, index) => {
      if (!share) return;
      const left = x(low + index * width);
      svg.append(s("rect", { x: left + 0.5, y: y(share), width: Math.max(1, x(low + (index + 1) * width) - left - 1),
        height: y(0) - y(share), rx: 2, fill: color, opacity: 0.55 }));
    });
  }
  for (const tick of [low, (low + high) / 2, high]) {
    svg.append(s("text", { x: x(tick), y: height - 6, "text-anchor": "middle", class: "axis" }, tick.toFixed(2)));
  }
  const marker = s("g", { class: "threshold-marker" },
    s("line", { y1: PAD.top - 4, y2: y(0), stroke: "var(--text)", "stroke-width": 1.5 }),
    s("text", { y: PAD.top + 6, class: "axis strong" }, ""));
  svg.append(marker);
  svg.setThreshold = (value) => {
    const position = Math.min(WIDTH - PAD.right, Math.max(PAD.left, x(value)));
    marker.setAttribute("transform", `translate(${position} 0)`);
    marker.lastChild.textContent = value.toFixed(2);
    marker.lastChild.setAttribute("x", position > WIDTH - 80 ? -6 : 6);
    marker.lastChild.setAttribute("text-anchor", position > WIDTH - 80 ? "end" : "start");
  };
  return svg;
}

export function scatter({ points, height = 300 }) {
  const svg = s("svg", { viewBox: `0 0 ${WIDTH} ${height}`, class: "chart map", role: "img" });
  if (!points.length) return svg;
  const reach = (axis) => Math.max(0.05, ...points.map((point) => Math.abs(point[axis]))) * 1.05;
  const scale = Math.min((WIDTH / 2 - 16) / reach("x"), (height / 2 - 16) / reach("y"));
  const x = (value) => WIDTH / 2 + value * scale;
  const y = (value) => height / 2 - value * scale;
  for (const point of points) {
    svg.append(s("circle", {
      cx: x(point.x), cy: y(point.y), r: point.r ?? 4.5, fill: point.fill ?? "none",
      stroke: point.stroke ?? "none", "stroke-width": point.strokeWidth ?? 2, class: point.class,
    }, s("title", {}, point.title)));
  }
  return svg;
}

export function fingerprint(canvas, rows) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 600;
  const rowHeight = 22;
  const gap = 10;
  canvas.width = width * ratio;
  canvas.height = (rows.length * (rowHeight + gap) - gap) * ratio;
  canvas.style.height = `${rows.length * (rowHeight + gap) - gap}px`;
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  rows.forEach((values, row) => {
    if (!values) return;
    const peak = Math.max(...values.map(Math.abs), 1e-6);
    const cell = width / values.length;
    values.forEach((value, index) => {
      const strength = Math.min(1, Math.abs(value) / peak) ** 0.7;
      context.fillStyle = value >= 0 ? `rgba(0, 113, 227, ${strength})` : `rgba(255, 149, 0, ${strength})`;
      context.fillRect(index * cell, row * (rowHeight + gap), Math.max(cell, 1), rowHeight);
    });
  });
}
