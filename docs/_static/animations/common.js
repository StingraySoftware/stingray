/*
 * Functions shared by all the animations of the documentation. Load this file before the script of the
 * animation.
 */
(function () {
  "use strict";

  // Random numbers between 0 and 1, always the same for a given seed ("mulberry32" generator).
  function randomGenerator(seed) {
    return function () {
      seed = (seed + 0x6d2b79f5) | 0;
      let z = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z;
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
  }

  function svg(tag, attributes, parent, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const key in attributes) element.setAttribute(key, attributes[key]);
    if (text) element.textContent = text;
    if (parent) parent.appendChild(element);
    return element;
  }

  const path = (points) =>
    points.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join("");

  const line = (x1, y1, x2, y2, stroke, parent) =>
    svg("line", { x1, y1, x2, y2, stroke, "stroke-width": 1 }, parent);

  // An x axis from 0 to max, with its numbers and title. Returns the function from data to position.
  function xAxis(parent, x0, x1, y, max, title) {
    const scale = (v) => x0 + ((x1 - x0) * v) / max;
    line(x0, y, x1, y, "var(--muted)", parent);
    for (let v = 0; v <= max; v++) {
      line(scale(v), y, scale(v), y + 4, "var(--muted)", parent);
      svg("text", { x: scale(v), y: y + 18, "text-anchor": "middle" }, parent, String(v));
    }
    svg("text", { x: (x0 + x1) / 2, y: y + 36, "text-anchor": "middle" }, parent, title);
    return scale;
  }

  const common = { randomGenerator, svg, path, line, xAxis };
  if (typeof module !== "undefined") module.exports = common;
  else window.stingrayAnimations = common;
})();
