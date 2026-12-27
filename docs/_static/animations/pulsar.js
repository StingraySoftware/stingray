/*
 * Animation: what is a pulsar?
 *
 * A star rotates, and shines from its two magnetic poles, on opposite sides. The magnetic axis makes an
 * angle "tilt" with the rotation axis, that makes an angle VIEW with the direction of the Earth. When the
 * star has made the fraction phi of a turn, the angle psi between the first beam and the Earth is
 *
 *     cos(psi) = cos(VIEW) cos(tilt) + sin(VIEW) sin(tilt) cos(2 pi (phi - 1/2))
 *
 * and the angle of the second beam is pi - psi. The brightness of each beam decreases with the angle as
 * exp((cos(psi) - 1) / WIDTH^2), close to a Gaussian of standard deviation WIDTH. This is a simple
 * lighthouse: a real neutron star also bends the light with its gravity.
 *
 * The photons arrive at random, with a mean rate proportional to the brightness, plus a constant
 * background. The pulse profile is the number of photons in each interval of phase, as calculated by
 * stingray.pulse.pulsar.fold_events(times, 1 / foldingPeriod, nbin=N_BINS).
 *
 * No external library is needed, only common.js. The functions that do the calculations are at the top,
 * and can be used without a browser: const { makePhotons, fold } = require("./pulsar.js").
 */
(function () {
  "use strict";

  const common = typeof module !== "undefined" ? require("./common.js") : window.stingrayAnimations;
  const { randomGenerator, svg, path, line, xAxis } = common;

  /* ---------------------------------- Calculations ---------------------------------- */

  const PERIOD = 2; // Rotation period, s
  const VIEW = (65 * Math.PI) / 180; // Angle between the rotation axis and the Earth
  const WIDTH = 0.35; // Width of the beams, radians
  const BACKGROUND = 1; // Photons per second
  const BEAM_RATE = 8; // Photons per second when a beam points at the Earth
  const N_BINS = 16; // Bins of the pulse profile

  // Cosine of the angle between the first beam and the Earth
  const cosBeam = (tilt, phase) =>
    Math.cos(VIEW) * Math.cos(tilt) +
    Math.sin(VIEW) * Math.sin(tilt) * Math.cos(2 * Math.PI * (phase - 0.5));

  // Brightness towards the Earth, from 0 to about 1
  function brightness(tilt, phase) {
    const c = cosBeam(tilt, phase);
    return Math.exp((c - 1) / WIDTH ** 2) + Math.exp((-c - 1) / WIDTH ** 2);
  }

  const rate = (tilt, time) => BACKGROUND + BEAM_RATE * brightness(tilt, time / PERIOD);

  // A source of photons. Each call to until(time) returns all the photons arrived before that time.
  // We extract photons at a constant rate, higher than the real one, and keep each of them with a
  // probability rate / maxRate.
  function makePhotons(tilt) {
    const random = randomGenerator(3);
    const maxRate = BACKGROUND + 1.1 * BEAM_RATE;
    const wait = () => -Math.log(1 - random()) / maxRate;
    const photons = [];
    let next = wait();
    return function until(time) {
      for (; next < time; next += wait()) {
        if (random() * maxRate < rate(tilt, next)) photons.push(next);
      }
      return photons;
    };
  }

  function fold(photons, period) {
    const profile = new Array(N_BINS).fill(0);
    for (const time of photons) {
      const phase = (time / period) % 1;
      profile[Math.floor(phase * N_BINS)]++;
    }
    return profile;
  }

  if (typeof module !== "undefined") {
    module.exports = { PERIOD, N_BINS, rate, brightness, makePhotons, fold };
  }
  if (typeof document === "undefined") return;

  /* ------------------------------------- Drawing ------------------------------------- */

  const START_TIME = 20.8; // There is already some data at the start
  const MAX_TIME = 1000;
  const WINDOW = 8; // Seconds shown in the panel of the photons

  const TEMPLATE = `
    <div class="controls">
      <button type="button" class="play"></button>
      <button type="button" class="more">Add 100 seconds</button>
      <button type="button" class="restart">Start again</button>
      <label class="slider">Tilt of the beams:
        <input type="range" class="tilt" min="0" max="90" step="1" value="65">
        <output></output>
      </label>
      <label class="slider">Folding period:
        <input type="range" class="folding" min="1.9" max="2.1" step="0.002" value="${PERIOD}">
        <output></output>
      </label>
      <button type="button" class="real">Use the real period</button>
    </div>
    <div class="panels">
      <div class="panel"><h4>1. The pulsar</h4>
        <svg viewBox="0 0 320 300" role="img"
             aria-label="A rotating star with two opposite beams, seen from the side"></svg></div>
      <div class="panel"><h4>2. The photons that arrive (simulated)</h4>
        <svg viewBox="0 0 480 300" role="img"
             aria-label="Brightness and arrival times of the photons in the last seconds"></svg></div>
      <div class="panel wide"><h4>3. The pulse profile: all the photons, folded</h4>
        <svg viewBox="0 0 800 212" role="img"
             aria-label="Number of photons as a function of the phase"></svg></div>
    </div>
    <p class="message" aria-live="polite"></p>`;

  function start(root) {
    root.innerHTML = TEMPLATE;
    const find = (selector) => root.querySelector(selector);
    const [playButton, moreButton, restartButton, realButton, message] =
      [".play", ".more", ".restart", ".real", ".message"].map(find);
    const [tiltSlider, foldingSlider] = [".tilt", ".folding"].map(find);
    const [starPlot, photonPlot, profilePlot] = root.querySelectorAll("svg");

    // 1. The star. The Earth is on the right. Everything behind the star is drawn before it.
    const [CX, CY, R, BEAM] = [125, 150, 26, 105];
    // Position on the page (and depth, positive if in front of the star) of a point at an angle "tilt"
    // from the rotation axis, after a fraction "phase" of a turn.
    function direction(tilt, phase) {
      const turn = 2 * Math.PI * (phase - 0.5);
      const [a, b] = [Math.cos(tilt), Math.sin(tilt) * Math.cos(turn)];
      return {
        x: a * Math.cos(VIEW) + b * Math.sin(VIEW),
        y: a * Math.sin(VIEW) - b * Math.cos(VIEW),
        depth: Math.sin(tilt) * Math.sin(turn),
      };
    }
    const [ax, ay] = [Math.cos(VIEW), Math.sin(VIEW)];
    const axis = line(CX - 140 * ax, CY + 140 * ay, CX + 140 * ax, CY - 140 * ay, "var(--muted)", starPlot);
    axis.setAttribute("stroke-dasharray", "5 4");
    svg("text", { x: CX + 140 * ax - 8, y: CY - 140 * ay + 6, "text-anchor": "end" }, starPlot,
      "rotation axis");
    const sweep = svg("path", { fill: "none", stroke: "var(--grid)" }, starPlot);
    const behind = svg("g", {}, starPlot);
    svg("circle", { cx: CX, cy: CY, r: R, fill: "#555555" }, starPlot);
    const front = svg("g", {}, starPlot);
    const beams = [0, 1].map(() => {
      const group = svg("g", { fill: "var(--signal)", "fill-opacity": 0.4 });
      return { group, cone: svg("path", {}, group), cap: svg("ellipse", {}, group) };
    });
    line(268, CY, 300, CY, "var(--ink)", starPlot);
    svg("path", { d: `M300 ${CY - 5}L310 ${CY}L300 ${CY + 5}Z`, fill: "var(--ink)" }, starPlot);
    svg("text", { x: 310, y: CY - 12, "text-anchor": "end" }, starPlot, "to the Earth");
    const flash = svg("circle", { cx: 289, cy: CY + 24, r: 12, fill: "var(--signal)" }, starPlot);
    svg("circle", { cx: 289, cy: CY + 24, r: 12, fill: "none", stroke: "var(--muted)" }, starPlot);
    svg("text", { x: 310, y: CY + 54, "text-anchor": "end" }, starPlot, "brightness");
    svg("text", { x: 310, y: 287, "text-anchor": "end" }, starPlot,
      `rotation period: ${PERIOD.toFixed(3)} s`);

    // 2. The brightness and the photons
    const [PX0, PX1] = [25, 470];
    svg("text", { x: 12, y: 95, "text-anchor": "middle", transform: "rotate(-90 12 95)" }, photonPlot,
      "Brightness");
    line(PX0, 165, PX1, 165, "var(--grid)", photonPlot);
    const lightCurve = svg("path", { fill: "none", stroke: "#a0a0a0", "stroke-width": 2 }, photonPlot);
    svg("text", { x: PX0, y: 190 }, photonPlot, "Photons");
    const ticks = svg("path", { fill: "none", stroke: "var(--signal)", "stroke-width": 2 }, photonPlot);
    line(PX0, 255, PX1, 255, "var(--muted)", photonPlot);
    const timeLabels = svg("g", {}, photonPlot);
    svg("text", { x: (PX0 + PX1) / 2, y: 291, "text-anchor": "middle" }, photonPlot, "Time (s)");

    // 3. The pulse profile, drawn twice, for two turns
    const phaseX = xAxis(profilePlot, 45, 790, 170, 2, "Phase (number of turns)");
    svg("text", { x: 14, y: 90, "text-anchor": "middle", transform: "rotate(-90 14 90)" }, profilePlot,
      "Photons per bin");
    const profileFill = svg("path", { fill: "var(--result)", "fill-opacity": 0.15 }, profilePlot);
    const expectedCurve = svg("path", { fill: "none", stroke: "#a0a0a0", "stroke-width": 2 }, profilePlot);
    const profileCurve = svg("path", { fill: "none", stroke: "var(--result)", "stroke-width": 2 },
      profilePlot);
    const summary = svg("text", { x: 790, y: 10, "text-anchor": "end" }, profilePlot);

    let tilt, photonsUntil;
    let time = START_TIME;
    let playing = false;
    let last = 0;

    function setTilt() {
      tilt = (tiltSlider.value * Math.PI) / 180;
      photonsUntil = makePhotons(tilt);
      const tip = (phase, sign) => {
        const d = direction(tilt, phase);
        return [CX + sign * BEAM * d.x, CY - sign * BEAM * d.y];
      };
      const turn = Array.from({ length: 61 }, (_, i) => i / 60);
      sweep.setAttribute("d", [1, -1].map((sign) => path(turn.map((p) => tip(p, sign)))).join(""));
    }

    function drawStar() {
      const phase = time / PERIOD;
      const d = direction(tilt, phase);
      const length = Math.hypot(d.x, d.y);
      const angle = Math.atan2(-d.y, d.x);
      const radius = BEAM * Math.tan(0.22); // Of the far end of the cone
      beams.forEach(({ group, cone, cap }, i) => {
        const sign = i ? -1 : 1;
        // Drawn along the x axis, then rotated. The far end is a circle, seen at an angle.
        const x = sign * BEAM * length;
        const pole = sign * R * length;
        cone.setAttribute("d", `M${pole.toFixed(1)} 0L${x.toFixed(1)} ${radius}V${-radius}Z`);
        cap.setAttribute("cx", x);
        cap.setAttribute("rx", radius * Math.abs(d.depth));
        cap.setAttribute("ry", radius);
        group.setAttribute("transform", `translate(${CX} ${CY}) rotate(${(angle * 180) / Math.PI})`);
        (sign * d.depth >= 0 ? front : behind).appendChild(group);
      });
      flash.setAttribute("fill-opacity", Math.min(1, brightness(tilt, phase)));
    }

    function drawPhotons(photons) {
      const first = Math.max(0, time - WINDOW);
      const x = (t) => PX0 + ((PX1 - PX0) * (t - first)) / WINDOW;
      const curve = [];
      for (let i = 0; i <= 400; i++) {
        const t = first + (i / 400) * Math.min(WINDOW, time);
        curve.push([x(t), 165 - 150 * Math.min(1, brightness(tilt, t / PERIOD))]);
      }
      lightCurve.setAttribute("d", path(curve));
      let d = "";
      for (let i = photons.length - 1; i >= 0 && photons[i] >= first; i--) {
        if (photons[i] <= time) d += `M${x(photons[i]).toFixed(1)} 200V245`;
      }
      ticks.setAttribute("d", d);
      timeLabels.replaceChildren();
      for (let t = Math.ceil(first); t <= first + WINDOW; t++) {
        line(x(t), 255, x(t), 259, "var(--muted)", timeLabels);
        if (t % 2 === 0) {
          svg("text", { x: x(t), y: 273, "text-anchor": "middle" }, timeLabels, String(t));
        }
      }
    }

    function drawProfile(photons) {
      const profile = fold(photons, Number(foldingSlider.value));
      // The mean number of photons per bin, if the folding period were right
      const expected = Array.from({ length: 201 }, (_, i) =>
        (rate(tilt, (i / 100) * PERIOD) * time) / N_BINS);
      const y = (n) => 170 - (145 * n) / Math.max(...profile, ...expected);
      const steps = [];
      for (let i = 0; i < 2 * N_BINS; i++) {
        const height = y(profile[i % N_BINS]);
        steps.push([phaseX(i / N_BINS), height], [phaseX((i + 1) / N_BINS), height]);
      }
      profileCurve.setAttribute("d", path(steps));
      profileFill.setAttribute("d", path([[phaseX(0), 170], ...steps, [phaseX(2), 170]]) + "Z");
      expectedCurve.setAttribute("d", path(expected.map((n, i) => [phaseX(i / 100), y(n)])));
      summary.textContent = `${photons.length} photons in ${Math.floor(time)} s`;
    }

    function draw() {
      const photons = photonsUntil(time);
      drawStar();
      drawPhotons(photons);
      drawProfile(photons);
    }

    function explain() {
      // By how many turns the phase is wrong at the end of the observation
      const drift = Math.abs(time / foldingSlider.value - time / PERIOD);
      if (drift > 0.6) {
        message.textContent =
          `The folding period is wrong, the real one is ${PERIOD.toFixed(3)} s: from one turn to the next, ` +
          `the pulse arrives at a slightly different phase. After ${Math.floor(time)} s the error is ` +
          `${drift.toFixed(1)} turns, and the pulses fall in all the bins and disappear.`;
      } else if (drift > 0.12) {
        message.textContent =
          `The folding period is not exact, the real one is ${PERIOD.toFixed(3)} s: the pulses do not fall ` +
          "exactly on top of each other, and the profile is wider than expected. The longer the " +
          "observation, the better we need to know the period.";
      } else if (tiltSlider.value <= 10) {
        message.textContent =
          "The beams are almost aligned with the rotation axis: the star rotates, but its brightness " +
          "hardly changes. From the Earth, we see (almost) no pulses.";
      } else if (tiltSlider.value >= 80) {
        message.textContent =
          "The beams are almost perpendicular to the rotation axis: both of them point close to the Earth, " +
          "one after the other, and we see two pulses per turn.";
      } else {
        message.textContent =
          "Once per turn, a beam points close to the Earth and the star is brighter. We only detect a few " +
          "photons in each turn: the shape of the pulse appears when we fold many turns on top of each " +
          "other. The grey lines show what we would see without the random fluctuations of the photons.";
      }
    }

    function update() {
      playButton.textContent = playing ? "■ Stop" : "▶ Rotate";
      moreButton.disabled = playButton.disabled = time >= MAX_TIME;
      tiltSlider.nextElementSibling.textContent = tiltSlider.value + "°";
      foldingSlider.nextElementSibling.textContent = Number(foldingSlider.value).toFixed(3) + " s";
      draw();
      explain();
    }

    function frame(now) {
      if (!playing) return;
      // The browser stops calling us when the page is hidden: do not jump ahead after that.
      time = Math.min(MAX_TIME, time + Math.min(now - last, 100) / 1000);
      last = now;
      if (time >= MAX_TIME) {
        playing = false;
        update();
        return;
      }
      draw();
      requestAnimationFrame(frame);
    }

    playButton.addEventListener("click", () => {
      playing = !playing;
      update();
      if (playing) {
        last = performance.now();
        requestAnimationFrame(frame);
      }
    });
    moreButton.addEventListener("click", () => {
      time = Math.min(MAX_TIME, time + 100);
      if (time >= MAX_TIME) playing = false;
      update();
    });
    restartButton.addEventListener("click", () => {
      time = START_TIME;
      setTilt();
      update();
    });
    tiltSlider.addEventListener("input", () => {
      setTilt();
      update();
    });
    foldingSlider.addEventListener("input", update);
    realButton.addEventListener("click", () => {
      foldingSlider.value = PERIOD;
      update();
    });

    setTilt();
    update();
  }

  document.querySelectorAll('[data-animation="pulsar"]').forEach(start);
})();
