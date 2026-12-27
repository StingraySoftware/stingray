/*
 * Shared by the animations on the cross spectrum and on the coherence: simulated segments of a light curve in
 * two energy bands, "soft" and "hard", and the two plots that show them. Load it after common.js.
 */
(function () {
  "use strict";

  const common = typeof module !== "undefined" ? require("./common.js") : window.stingrayAnimations;
  const { svg, path, line, xAxis } = common;

  /* ---------------------------------- Calculations ---------------------------------- */

  const DT = 1 / 32; // Bin time, s
  const SEGMENT = 4; // Length of each segment, s
  const N = SEGMENT / DT;
  const DF = 1 / SEGMENT; // Distance between the Fourier frequencies, Hz
  const MEAN = 25; // Mean flux
  const N_FREQ = 16; // Number of frequencies in the plots

  // Cosine and sine of the angle 2 pi f t, for the frequency i DF and the time (k + 1/2) DT. There are only
  // 2 N different angles: we calculate them once.
  const ANGLES = Array.from({ length: 2 * N }, (_, j) =>
    [Math.cos((Math.PI * j) / N), Math.sin((Math.PI * j) / N)]);
  const cosSin = (i, k) => ANGLES[(i * (2 * k + 1)) % (2 * N)];

  // From uniform random numbers to a Gaussian distribution (Box-Muller method)
  const gaussianGenerator = (random) => () =>
    Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

  // Amplitude of the waves of the signal: their power decreases as 1 / f
  const waveAmplitude = (i) => 2 * Math.sqrt(16 / (N * i * DF));

  // Adds a cos(x - y) + b sin(x - y) to the flux, where x = 2 pi f t and y = 2 pi f late
  function addWave(flux, i, [a, b], late) {
    const y = 2 * Math.PI * i * DF * late;
    const [c, s] = [Math.cos(y), Math.sin(y)];
    const [p, q] = [a * c - b * s, a * s + b * c];
    for (let k = 0; k < N; k++) {
      const [cos, sin] = cosSin(i, k);
      flux[k] += p * cos + q * sin;
    }
  }

  // Fourier transform at the frequencies 0, DF, 2 DF... N_FREQ DF. Each value is [real, imaginary].
  function transform(flux) {
    return Array.from({ length: N_FREQ + 1 }, (_, i) => {
      let [re, im] = [0, 0];
      flux.forEach((x, k) => {
        const [cos, sin] = cosSin(i, k);
        re += x * cos;
        im -= x * sin;
      });
      return [re, im];
    });
  }

  // H* S
  const crossProduct = (H, S) => [H[0] * S[0] + H[1] * S[1], H[0] * S[1] - H[1] * S[0]];

  /* ------------------------------------- Drawing ------------------------------------- */

  // The light curves of a segment, and below them their waves at the frequency i DF.
  // The plot is 400 x 290.
  function makeBandsPlot(parent) {
    const WAVE_Y = 205;
    const BANDS = [["soft", "var(--signal)"], ["hard", "#4a3aa7"]];
    const shift = svg("rect", { y: WAVE_Y - 32, height: 64, fill: "#e4e4e4" }, parent);
    const toX = xAxis(parent, 28, 390, 243, SEGMENT, "Time (s)");
    svg("text", { x: 14, y: 85, "text-anchor": "middle", transform: "rotate(-90 14 85)" }, parent, "Flux");
    line(28, WAVE_Y, 390, WAVE_Y, "var(--grid)", parent);
    const waveTitle = svg("text", { x: 28, y: 164 }, parent);
    const curves = {};
    const waves = {};
    BANDS.forEach(([band, stroke], i) => {
      line(250 + 75 * i, 8, 268 + 75 * i, 8, stroke, parent).setAttribute("stroke-width", 3);
      svg("text", { x: 273 + 75 * i, y: 12 }, parent, band);
      curves[band] = svg("path", { fill: "none", stroke, "stroke-width": 1.5 }, parent);
      waves[band] = svg("path", { fill: "none", stroke, "stroke-width": 2 }, parent);
    });

    // flux: the light curves of the two bands. transforms: their Fourier transforms at this frequency.
    return function draw(flux, transforms, i) {
      const all = [...flux.soft, ...flux.hard];
      const [low, high] = [Math.min(...all), Math.max(...all)];
      const y = (v) => 145 - (125 * (v - low)) / (high - low);
      const { hard, soft } = transforms;
      const scale = 28 / Math.max(Math.hypot(...hard), Math.hypot(...soft));
      for (const [band] of BANDS) {
        curves[band].setAttribute("d", path(flux[band].map((v, k) => [toX((k + 0.5) * DT), y(v)])));
        const [re, im] = transforms[band];
        waves[band].setAttribute("d", path(Array.from({ length: 401 }, (_, k) => {
          const angle = (2 * Math.PI * i * k) / 400;
          return [toX((k / 400) * SEGMENT),
            WAVE_Y - scale * (re * Math.cos(angle) - im * Math.sin(angle))];
        })));
      }
      waveTitle.textContent = `The part that varies at ${i * DF} Hz:`;

      // The grey band goes from a peak of the soft band to the closest peak of the hard band
      const period = 1 / (i * DF);
      const [re, im] = crossProduct(hard, soft);
      const lag = (Math.atan2(im, re) / (2 * Math.PI)) * period;
      let peak = ((-Math.atan2(soft[1], soft[0]) / (2 * Math.PI)) * period + period) % period;
      while (peak + period < SEGMENT * 0.6 || peak + lag < 0) peak += period;
      const x0 = toX(Math.min(peak, peak + lag));
      const x1 = Math.min(390, toX(Math.max(peak, peak + lag)));
      shift.setAttribute("x", x0);
      shift.setAttribute("width", Math.max(0, x1 - x0));
    };
  }

  // One arrow per segment, one after the other, and their sum. The plot is 400 x 290.
  function makeArrowPlot(parent, circleTitle) {
    const [CX, CY, RADIUS] = [200, 143, 118];
    line(CX - RADIUS, CY, CX + RADIUS, CY, "var(--grid)", parent);
    line(CX, CY - RADIUS, CX, CY + RADIUS, "var(--grid)", parent);
    svg("circle", { cx: CX, cy: CY, r: RADIUS, fill: "none", stroke: "var(--muted)",
      "stroke-dasharray": "4 4" }, parent);
    svg("text", { x: CX, y: CY - RADIUS - 8, "text-anchor": "middle" }, parent, circleTitle);
    svg("text", { x: CX + RADIUS + 6, y: CY + 4 }, parent, "0°");
    const sumArrow = svg("line",
      { stroke: "var(--result)", "stroke-opacity": 0.4, "stroke-width": 9, x1: CX, y1: CY }, parent);
    const arrows = svg("path", { fill: "none", stroke: "var(--ink)", "stroke-width": 1.2 }, parent);
    const joints = svg("g", { fill: "var(--ink)" }, parent);
    const sumPoint = svg("circle",
      { r: 6, fill: "var(--result)", stroke: "#ffffff", "stroke-width": 2 }, parent);
    const summary = svg("text", { x: CX, y: 285, "text-anchor": "middle" }, parent);

    // products: the arrows. total: the length that corresponds to the radius of the circle.
    return function draw(products, total, text) {
      const scale = RADIUS / total;
      let [x, y] = [CX, CY];
      const points = [[x, y], ...products.map(([re, im]) => [(x += scale * re), (y -= scale * im)])];
      arrows.setAttribute("d", path(points));
      joints.replaceChildren();
      if (products.length <= 100) points.forEach(([cx, cy]) => svg("circle", { cx, cy, r: 1.8 }, joints));
      sumArrow.setAttribute("x2", x);
      sumArrow.setAttribute("y2", y);
      sumPoint.setAttribute("cx", x);
      sumPoint.setAttribute("cy", y);
      summary.textContent = text;
    };
  }

  const twoBands = { DT, SEGMENT, N, DF, MEAN, N_FREQ, gaussianGenerator, waveAmplitude, addWave, transform,
    crossProduct, makeBandsPlot, makeArrowPlot };
  if (typeof module !== "undefined") module.exports = twoBands;
  else Object.assign(common, twoBands);
})();
