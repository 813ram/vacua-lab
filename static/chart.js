/* Optional, dependency-free predicted versus computed |W₀| chart. */
(() => {
  "use strict";
  const ns = "http://www.w3.org/2000/svg";
  const states = new WeakMap();
  const ink = "#314c3f", soft = "#617569", green = "#25614b", ochre = "#9b6221";

  function svgNode(name, attrs, text) {
    const node = document.createElementNS(ns, name);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    if (text != null) node.textContent = text;
    return node;
  }

  function isMagnitude(value) {
    return typeof value === "number" && Number.isFinite(value) && value >= 0;
  }

  function readWindow(value) {
    if (!value) return null;
    const a = Array.isArray(value) ? value[0] : value.min ?? value.lo ?? value.lower;
    const b = Array.isArray(value) ? value[1] : value.max ?? value.hi ?? value.upper;
    return isMagnitude(a) && isMagnitude(b) && b >= a ? [a, b] : null;
  }

  function scaleFor(points, count) {
    let lo = Infinity, hi = 0;
    for (const p of points) {
      lo = Math.min(lo, p.predicted_w0, p.measured_w0);
      hi = Math.max(hi, p.predicted_w0, p.measured_w0);
    }
    if (lo > 0 && Math.log10(hi) - Math.log10(lo) >= 3) {
      const start = Math.floor(Math.log10(lo)), end = Math.ceil(Math.log10(hi));
      const stride = Math.max(1, Math.ceil((end - start) / (count - 1)));
      const ticks = [];
      for (let e = start; e <= end; e += stride) {
        const value = 10 ** e;
        if (Number.isFinite(value) && value > 0) ticks.push({ value, label: "1e" + e });
      }
      return { ticks, log: true, unit: "", position: v => (Math.log10(v) - start) / (end - start) };
    }
    // Work in scaled coordinates before padding and finding a common set of ticks.
    const exp = hi > 0 ? Math.floor(Math.log10(hi)) : 0;
    const scientific = exp <= -3 || exp >= 4;
    const factor = scientific ? (10 ** exp || Number.MIN_VALUE) : 1;
    const min = lo / factor, max = hi / factor;
    const extent = max - min || max * .16 || 1;
    const start = Math.max(0, min - extent * .075), end = max + extent * .075;
    const aim = (end - start) / (count - 1), power = 10 ** Math.floor(Math.log10(aim));
    const step = ([1, 2, 2.5, 5, 10].find(n => n * power >= aim) || 10) * power;
    const ticks = [];
    const first = Math.ceil(start / step - 1e-10);
    const last = Math.floor(end / step + 1e-10);
    for (let i = first; i <= last && ticks.length < 12; i++) {
      const scaled = i * step;
      const digits = Math.max(0, Math.min(15, 1 - Math.floor(Math.log10(step))));
      ticks.push({ value: scaled * factor, label: String(Number(scaled.toFixed(digits))) });
      if (i + 1 === i) break;
    }
    const exponent = String(exp).replace(/[-0-9]/g, c => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]);
    return { ticks, log: false, unit: scientific ? " (×10" + exponent + ")" : "",
             position: v => (v / factor - start) / (end - start) };
  }

  function render(element, candidates, targetWindow, onSelect) {
    const previous = states.get(element);
    if (previous?.observer) previous.observer.disconnect();
    element.replaceChildren();
    const points = (Array.isArray(candidates) ? candidates : [])
      .filter(p => p && isMagnitude(p.predicted_w0) && isMagnitude(p.measured_w0))
      .sort((a, b) => a.predicted_w0 - b.predicted_w0 || a.measured_w0 - b.measured_w0);
    const range = readWindow(targetWindow);
    const root = document.createElement("div");
    root.className = "vacua-chart";
    const style = document.createElement("style");
    style.textContent = [
      ".vacua-chart{position:relative;width:100%;min-width:0;background:#fafbf6;color:#314c3f;font-family:inherit;box-sizing:border-box}",
      ".vacua-chart svg{display:block;width:100%;overflow:visible;font-family:inherit}",
      ".vacua-chart .wc-key{display:flex;flex-wrap:wrap;align-items:center;gap:4px 15px;padding:7px 9px 10px 12px;font-size:11px;line-height:1.4;color:#52685a}",
      ".vacua-chart .wc-key span{display:inline-flex;gap:6px;align-items:center;white-space:nowrap}",
      ".vacua-chart .wc-swatch{display:inline-block;box-sizing:border-box;width:8px;height:8px;border-radius:50%;flex:none}",
      ".vacua-chart .wc-mark{cursor:pointer;outline:none}",
      ".vacua-chart .wc-mark .wc-halo{opacity:0;pointer-events:none}",
      ".vacua-chart .wc-mark:hover .wc-halo,.vacua-chart .wc-mark:focus-visible .wc-halo{opacity:1}",
      ".vacua-chart .wc-tip{position:absolute;z-index:2;box-sizing:border-box;width:max-content;max-width:calc(100% - 12px);padding:8px 10px;background:#203d2f;color:#f8faf4;border-radius:4px;pointer-events:none;box-shadow:0 2px 7px #10281b26;font:500 11px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}",
      ".vacua-chart .wc-tip strong{display:block;font-size:11px;max-width:225px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}",
      ".vacua-chart .wc-empty{margin:0;padding:36px 14px;text-align:center;color:#617569;font-size:13px}"
    ].join("\n");
    root.append(style);
    element.append(root);
    const state = { width: -1, active: 0 };
    states.set(element, state);
    if (!points.length) {
      const text = document.createElement("p");
      text.className = "wc-empty";
      text.textContent = "No paired predictions and computed values yet.";
      root.append(text);
      return;
    }

    const svg = svgNode("svg", { role: "group", "aria-label":
      "Predicted and computed flux superpotential magnitudes. Use the arrow keys to inspect points and Enter to select." });
    const key = document.createElement("div"), tip = document.createElement("div");
    key.className = "wc-key"; tip.className = "wc-tip"; tip.hidden = true;
    root.append(svg, key, tip);

    function draw() {
      const width = Math.max(220, Math.round(element.getBoundingClientRect().width) || 400);
      if (state.width === width) return;
      const restoreFocus = svg.contains(document.activeElement);
      state.width = width;
      tip.hidden = true;
      const height = Math.min(296, Math.max(218, Math.round(width * .44 + 66)));
      const x0 = width < 410 ? 54 : 62, x1 = width - 21, y0 = 18, y1 = height - 43;
      const scale = scaleFor(points, width < 410 ? 5 : 7);
      const x = v => x0 + scale.position(v) * (x1 - x0);
      const y = v => y1 - scale.position(v) * (y1 - y0);
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.replaceChildren();
      function add(name, attrs, text) { svg.append(svgNode(name, attrs, text)); }
      function line(a, b, c, d, stroke, extras = {}) {
        add("line", { x1: a, y1: b, x2: c, y2: d, stroke, ...extras });
      }

      let showBand = false;
      if (range) {
        const top = Math.max(y0, y(range[1])), bottom = Math.min(y1, y(range[0]));
        if (bottom > top) {
          showBand = true;
          add("rect", { x: x0, y: top, width: x1-x0, height: bottom-top, fill: "#e8efdf" });
        }
      }
      for (const tick of scale.ticks) {
        const xp = x(tick.value), yp = y(tick.value);
        line(xp, y0, xp, y1, "#d8e0d4", { "stroke-width": .75 });
        line(x0, yp, x1, yp, "#d8e0d4", { "stroke-width": .75 });
        add("text", { x: xp, y: y1+16, "text-anchor": "middle", fill: soft, "font-size": 10 }, tick.label);
        add("text", { x: x0-7, y: yp+3.5, "text-anchor": "end", fill: soft, "font-size": 10 }, tick.label);
      }
      line(x0, y1, x1, y0, "#647969", { "stroke-width": 1, "stroke-dasharray": "5 4" });
      line(x0, y0, x0, y1, "#a4b2a6");
      line(x0, y1, x1, y1, "#a4b2a6");
      const units = scale.log ? " (log scale)" : scale.unit;
      const mid = (y0+y1)/2;
      add("text", { x: (x0+x1)/2, y: height-5, "text-anchor": "middle", fill: ink, "font-size": 12 }, "Predicted |W₀|" + units);
      add("text", { x: 15, y: mid, transform: `rotate(-90 15 ${mid})`, "text-anchor": "middle", fill: ink, "font-size": 12 }, "Computed |W₀|" + units);

      key.replaceChildren();
      function legend(label, css) {
        const part = document.createElement("span"), symbol = document.createElement("i");
        symbol.className = "wc-swatch"; symbol.style.cssText = css;
        part.append(symbol, document.createTextNode(label)); key.append(part);
      }
      legend("Qualified", "background:"+green);
      legend("Outside or failed", "border:1.6px solid "+ochre);
      legend("Equality", "width:14px;height:0;border-radius:0;border-top:1px dashed #647969");
      if (showBand) legend("Computed target", "width:11px;height:8px;border-radius:0;background:#e8efdf;border:1px solid #c6d4ba");

      const marks = [];
      const format = value => value.toLocaleString("en-US", { maximumSignificantDigits: 7, useGrouping: false });
      function show(p, xp, yp) {
        const title = document.createElement("strong");
        title.textContent = String(p.id ?? "Candidate");
        const details = document.createElement("div");
        details.textContent = `Predicted ${format(p.predicted_w0)}  ·  Computed ${format(p.measured_w0)}`;
        tip.replaceChildren(title, details);
        tip.hidden = false;
        const tipWidth = tip.offsetWidth, tipHeight = tip.offsetHeight;
        tip.style.left = Math.max(5, Math.min(width-tipWidth-5, xp+9)) + "px";
        tip.style.top = (yp > tipHeight+10 ? yp-tipHeight-8 : yp+10) + "px";
      }
      function activate(i) {
        marks[state.active]?.setAttribute("tabindex", "-1");
        state.active = i; marks[i].setAttribute("tabindex", "0");
      }
      points.forEach((p, i) => {
        const xp = x(p.predicted_w0), yp = y(p.measured_w0), qualified = p.passed === true;
        const g = svgNode("g", { class: "wc-mark", role: "button", tabindex: i === state.active ? 0 : -1,
          transform: `translate(${xp} ${yp})`, "aria-label":
          `${p.id ?? "Candidate"}. Predicted ${format(p.predicted_w0)}, computed ${format(p.measured_w0)}. ${qualified ? "Qualified" : "Outside or failed"}.` });
        // Extra hit radius helps pointer selection; arrow keys reach coincident points.
        g.append(svgNode("circle", { r: 6.5, fill: "transparent" }),
          svgNode("circle", { r: 6, fill: "none", stroke: ink, "stroke-width": 1.2, class: "wc-halo" }),
          svgNode("circle", { r: qualified ? 3.2 : 3.7, fill: qualified ? green : "#fafbf6",
            stroke: qualified ? "#fafbf6" : ochre, "stroke-width": qualified ? .7 : 1.6 }));
        marks.push(g); svg.append(g);
        g.addEventListener("pointerenter", () => show(p, xp, yp));
        g.addEventListener("pointerleave", () => { if (document.activeElement !== g) tip.hidden = true; });
        g.addEventListener("focus", () => { activate(i); show(p, xp, yp); });
        g.addEventListener("blur", () => { tip.hidden = true; });
        const select = () => { activate(i); if (typeof onSelect === "function") onSelect(p.id, p); };
        g.addEventListener("click", select);
        g.addEventListener("keydown", event => {
          if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(); return; }
          if (event.key === "Escape") { tip.hidden = true; return; }
          const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
          let next;
          if (step) next = (i+step+marks.length) % marks.length;
          else if (event.key === "Home") next = 0;
          else if (event.key === "End") next = marks.length-1;
          else return;
          event.preventDefault(); marks[next].focus();
        });
      });
      if (restoreFocus) marks[state.active].focus();
    }
    draw();
    if (typeof ResizeObserver !== "undefined") {
      state.observer = new ResizeObserver(draw);
      state.observer.observe(element);
    }
  }

  window.VacuaChart = { render };
})();
