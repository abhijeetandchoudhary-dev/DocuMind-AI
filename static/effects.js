/**
 * DocuMindFX — Spring-Physics 3D Z-Depth Evidence Flythrough
 */
window.DocuMindFX = (() => {
  let flyIndex = 0;
  let flyCurrent = 0;
  let flyTarget = 0;
  let flyVelocity = 0;
  let flyRafId = 0;
  let flyLastTime = 0;
  let wheelSnapTimer = 0;
  let flyCards = [];
  let onJumpToPage = null;
  let onActiveChange = null;

  const prefersReducedMotion = () =>
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function disintegrateElement(el) {
    if (!el || prefersReducedMotion()) return;
    el.animate([{ opacity: 1 }, { opacity: 0.25 }], { duration: 160 });
  }

  function escapeHtml(s) {
    return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderFlythrough(sources, jumpCallback, activeChangeCallback) {
    const stage = document.getElementById("fly-stage");
    const slider = document.getElementById("fly-slider");
    const counter = document.getElementById("fly-counter");
    const depthReadout = document.getElementById("fly-depth-readout");
    onJumpToPage = jumpCallback;
    onActiveChange = activeChangeCallback;
    flyCards = sources || [];
    flyIndex = 0;
    flyCurrent = 0;
    flyTarget = 0;
    flyVelocity = 0;

    if (!flyCards.length) {
      stage.innerHTML = `<div class="reader-empty"><span class="mono-label">NO PASSAGES</span><p>No source chunks cleared the current evidence floor. Try lowering the Evidence Floor in Index Vault.</p></div>`;
      slider.max = "0";
      slider.value = "0";
      counter.textContent = "0 / 0";
      if (depthReadout) depthReadout.textContent = "INDEX 0";
      if (onActiveChange) onActiveChange(null);
      return;
    }

    slider.max = String(flyCards.length - 1);
    slider.step = "0.01";
    slider.value = "0";
    stage.innerHTML = "";

    flyCards.forEach((src, i) => {
      const card = document.createElement("article");
      card.className = "fly-card";
      const sec = src.section ? `<div class="fly-card-section">§ ${escapeHtml(src.section)}</div>` : "";
      card.innerHTML = `
        <div class="fly-card-top">
          <span class="mono-tag emerald">[${i + 1}] ${escapeHtml(src.doc)} &bull; p.${src.page || 1}</span>
          <span class="mono-label">SCORE ${(src.score || 0).toFixed(2)}</span>
        </div>
        ${sec}
        <div class="fly-card-text">${escapeHtml(src.text)}</div>
      `;
      card.addEventListener("click", () => {
        setFlyIndex(i);
        if (onJumpToPage) onJumpToPage(src.doc, src.page || 1, src.text);
      });
      stage.appendChild(card);
    });

    applyFlyTransforms();
  }

  function startFlyLoop() {
    if (flyRafId) return;
    flyLastTime = performance.now();
    flyRafId = requestAnimationFrame(stepFlyAnimation);
  }

  function stepFlyAnimation(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - flyLastTime) / 1000));
    flyLastTime = now;

    if (prefersReducedMotion()) {
      flyCurrent = flyTarget;
      flyVelocity = 0;
    } else {
      const stiffness = 160;
      const damping = 22;
      const force = (flyTarget - flyCurrent) * stiffness;
      flyVelocity = (flyVelocity + force * dt) * Math.exp(-damping * dt);
      flyCurrent += flyVelocity * dt;
    }

    applyFlyTransforms();

    if (Math.abs(flyTarget - flyCurrent) > 0.0008 || Math.abs(flyVelocity) > 0.001) {
      flyRafId = requestAnimationFrame(stepFlyAnimation);
    } else {
      flyCurrent = flyTarget;
      flyVelocity = 0;
      applyFlyTransforms();
      flyRafId = 0;
    }
  }

  function setFlyTarget(val, syncSlider = true) {
    if (!flyCards.length) return;
    flyTarget = Math.max(0, Math.min(flyCards.length - 1, val));
    flyIndex = Math.round(flyTarget);
    if (syncSlider) {
      const slider = document.getElementById("fly-slider");
      if (slider) slider.value = String(flyTarget);
    }
    startFlyLoop();
  }

  function setFlyIndex(idx) {
    setFlyTarget(Math.round(idx), true);
  }

  function getActiveSource() {
    if (!flyCards.length) return null;
    const rounded = Math.max(0, Math.min(flyCards.length - 1, Math.round(flyCurrent)));
    return flyCards[rounded] || null;
  }

  function applyFlyTransforms() {
    const stage = document.getElementById("fly-stage");
    const counter = document.getElementById("fly-counter");
    const depthReadout = document.getElementById("fly-depth-readout");
    if (!stage || !flyCards.length) return;

    const rounded = Math.max(0, Math.min(flyCards.length - 1, Math.round(flyCurrent)));
    if (counter) counter.textContent = `${rounded + 1} / ${flyCards.length}`;
    if (depthReadout) depthReadout.textContent = `PASSAGE #${rounded + 1}`;
    if (onActiveChange) onActiveChange(flyCards[rounded]);

    const nodes = stage.querySelectorAll(".fly-card");
    nodes.forEach((node, i) => {
      const rel = i - flyCurrent;
      node.classList.toggle("active", i === rounded);
      if (rel < -0.02) {
        const pass = -rel;
        const y = -pass * 155;
        const z = pass * 225;
        const scale = 1 + pass * 0.12;
        const tilt = Math.max(-14, -pass * 11);
        const opacity = Math.max(0, 1 - pass * 1.25);
        node.style.transform = `translate3d(0, ${y.toFixed(1)}px, ${z.toFixed(1)}px) rotateX(${tilt.toFixed(2)}deg) scale(${scale.toFixed(4)})`;
        node.style.opacity = opacity.toFixed(3);
        node.style.zIndex = String(110 + Math.round(pass * 10));
        node.style.pointerEvents = opacity > 0.18 ? "auto" : "none";
      } else {
        const clampedRel = Math.max(0, rel);
        const z = -clampedRel * 130;
        const y = clampedRel * 24;
        const scale = Math.max(0.65, 1 - clampedRel * 0.08);
        const tilt = Math.min(8, clampedRel * 2.1);
        const opacity = Math.max(0.08, 1 - clampedRel * 0.25);
        node.style.transform = `translate3d(0, ${y.toFixed(1)}px, ${z.toFixed(1)}px) rotateX(${tilt.toFixed(2)}deg) scale(${scale.toFixed(4)})`;
        node.style.opacity = opacity.toFixed(3);
        node.style.zIndex = String(100 - Math.round(clampedRel));
        node.style.pointerEvents = "auto";
      }
    });
  }

  function initFlyControls() {
    const vp = document.getElementById("fly-viewport");
    const slider = document.getElementById("fly-slider");
    document.getElementById("fly-prev")?.addEventListener("click", () => setFlyIndex(flyIndex - 1));
    document.getElementById("fly-next")?.addEventListener("click", () => setFlyIndex(flyIndex + 1));
    slider?.addEventListener("input", () => setFlyTarget(parseFloat(slider.value), false));
    slider?.addEventListener("change", () => setFlyIndex(parseFloat(slider.value)));

    vp?.addEventListener(
      "wheel",
      (e) => {
        if (!flyCards.length) return;
        e.preventDefault();
        const step = Math.max(-0.55, Math.min(0.55, e.deltaY * 0.004));
        setFlyTarget(flyTarget + step, true);
        clearTimeout(wheelSnapTimer);
        wheelSnapTimer = window.setTimeout(() => setFlyIndex(flyTarget), 150);
      },
      { passive: false }
    );
  }

  function init() {
    initFlyControls();
  }

  function destroy() {
    if (flyRafId) cancelAnimationFrame(flyRafId);
  }

  return {
    init,
    destroy,
    disintegrateElement,
    renderFlythrough,
    setFlyIndex,
    getActiveSource,
  };
})();

window.ChatPDFFX = window.DocuMindFX;
