/**
 * CoachAvatarWidget — Lightweight 3D Matte-Grunge Coach Avatar Widget
 * - Renders static transparent poster immediately (zero LCP penalty).
 * - Lazily initializes Three.js + .glb via GLTFLoader after mount.
 * - Gracefully animates 4-bone TRELLIS.2 skeletal rig (BaseBone -> ChestBone -> NeckBone -> HeadBone)
 *   OR legacy Empty rig nodes (TorsoRig, HeadRig, EyeL/R, EyelidL/R, BrowL/R, HandR, HeadbandTails).
 * - Pauses rendering when tab/widget is hidden, handles webglcontextlost, respects prefers-reduced-motion.
 */

const VALID_STATES = new Set(["idle", "listening", "thinking", "guiding", "confirmed", "error"]);

const STATE_LABELS = {
  idle: "Готов помочь с экипировкой",
  listening: "Слушаю ваш вопрос...",
  thinking: "Подбираю по каталогу...",
  guiding: "Показываю нужный раздел",
  confirmed: "Отлично, зафиксировал!",
  error: "Не удалось связаться с сервером",
};

const STATE_TARGETS = {
  idle: {
    headYaw: 0.0,
    headPitch: 0.0,
    headRoll: 0.0,
    torsoZ: 0.0,
    browY: 0.0,
    browRoll: 0.0,
    handPos: { x: 0.0, y: -0.04, z: 0.0 },
    handRot: { x: 0.35, y: 0.0, z: 0.0 },
  },
  listening: {
    headYaw: 0.06,
    headPitch: -0.04,
    headRoll: -0.06,
    torsoZ: 0.02,
    browY: 0.004,
    browRoll: 0.05,
    handPos: { x: 0.0, y: -0.02, z: 0.01 },
    handRot: { x: 0.22, y: 0.0, z: -0.04 },
  },
  thinking: {
    headYaw: -0.16,
    headPitch: -0.08,
    headRoll: 0.07,
    torsoZ: 0.0,
    browY: -0.002,
    browRoll: -0.12,
    handPos: { x: 0.08, y: 0.14, z: 0.02 },
    handRot: { x: -0.58, y: 0.18, z: -0.22 },
  },
  guiding: {
    headYaw: -0.22,
    headPitch: 0.03,
    headRoll: -0.04,
    torsoZ: 0.015,
    browY: 0.005,
    browRoll: 0.06,
    handPos: { x: -0.04, y: 0.08, z: 0.06 },
    handRot: { x: -0.68, y: 0.38, z: 0.08 },
  },
  confirmed: {
    headYaw: 0.02,
    headPitch: 0.06,
    headRoll: 0.03,
    torsoZ: 0.01,
    browY: 0.006,
    browRoll: 0.08,
    handPos: { x: 0.02, y: 0.12, z: 0.04 },
    handRot: { x: -0.72, y: 0.08, z: 0.06 },
  },
  error: {
    headYaw: 0.0,
    headPitch: 0.04,
    headRoll: 0.09,
    torsoZ: 0.0,
    browY: -0.003,
    browRoll: -0.09,
    handPos: { x: 0.0, y: -0.04, z: 0.0 },
    handRot: { x: 0.35, y: 0.0, z: 0.0 },
  },
};

export class CoachAvatarWidget {
  constructor(options = {}) {
    this.root = options.root;
    this.glbUrl = options.glbUrl || "./coach-avatar.glb";
    this.posterUrl = options.posterUrl || "./coach-avatar-poster.png";
    this.onUiAction = options.onUiAction || (() => {});
    this.endpointProvider = options.endpointProvider || (() => "");

    this.state = "idle";
    this.renderPreference = "3d"; // '3d' | 'poster'
    this.is3dReady = false;
    this.isVisible = true;
    this.isDestroyed = false;
    this.reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;

    this.pointer = { x: 0, y: 0 };
    this.blink = { timer: 2.2, progress: 0, active: false };
    this.confirmTimer = null;

    this.rigNodes = {};
    this.baseTransforms = new Map();
    this.currentPose = {
      headYaw: 0,
      headPitch: 0,
      headRoll: 0,
      torsoZ: 0,
      browY: 0,
      browRoll: 0,
      handPos: { x: 0, y: -0.04, z: 0 },
      handRot: { x: 0.35, y: 0, z: 0 },
    };

    this._buildDom();
    this._bindEvents();
    this._schedule3dInit();
  }

  _buildDom() {
    this.root.className = "hp-avatar-widget";
    this.root.dataset.state = this.state;
    this.root.dataset.renderActive = "poster";

    this.root.innerHTML = `
      <div class="hp-chat-drawer" role="dialog" aria-label="Консультант Iron-Dojo">
        <div class="hp-chat-head">
          <div class="hp-chat-title">
            <b>Iron-Dojo Гид по экипировке</b>
            <span class="hp-chat-subtitle">${STATE_LABELS.idle}</span>
          </div>
          <button type="button" class="hp-chat-close" aria-label="Свернуть чат">×</button>
        </div>
        <div class="hp-chat-messages">
          <div class="hp-msg is-bot">
            Привет! Помогу подобрать перчатки, защиту голени, бинты и размерную сетку. Что ищем для тренировок?
          </div>
        </div>
        <div class="hp-quick-chips">
          <button type="button" class="hp-chip" data-prompt="Подбери перчатки под вес 78 кг для спаррингов">Перчатки под 78 кг</button>
          <button type="button" class="hp-chip" data-prompt="Покажи защиту голени для ММА">Защита голени</button>
          <button type="button" class="hp-chip" data-prompt="Какие бинты лучше взять новичку?">Бинты новичку</button>
        </div>
        <form class="hp-chat-form">
          <input type="text" class="hp-chat-input" placeholder="Спросить про размер или товар..." autocomplete="off" />
          <button type="submit" class="hp-chat-send">Отправить</button>
        </form>
      </div>

      <div class="hp-dock-row">
        <div class="hp-status-pill" role="button" tabindex="0">
          <strong>Dojo AI:</strong> <span class="hp-pill-text">${STATE_LABELS.idle}</span>
        </div>
        <button type="button" class="hp-avatar-button" aria-label="Открыть помощника Iron-Dojo">
          <svg class="hp-grunge-ring" viewBox="0 0 120 120" aria-hidden="true">
            <circle cx="60" cy="60" r="56" fill="none" stroke="#18181B" stroke-width="3.5" stroke-dasharray="14 3 9 2 22 4" />
            <circle cx="60" cy="60" r="53" fill="none" stroke="#D91E2A" stroke-width="2" stroke-dasharray="28 5 11 4" opacity="0.88" />
            <circle class="hp-status-arc" cx="60" cy="60" r="56" fill="none" stroke="#D91E2A" stroke-width="5" stroke-linecap="round" stroke-dasharray="70 280" />
          </svg>
          <div class="hp-viewport">
            <img class="hp-poster" src="${this.posterUrl}" alt="Консультант Iron-Dojo" />
            <canvas class="hp-canvas" aria-hidden="true"></canvas>
          </div>
          <span class="hp-confirm-badge" aria-hidden="true">✓</span>
          <span class="hp-mode-tag">POSTER</span>
        </button>
      </div>
    `;

    this.els = {
      drawer: this.root.querySelector(".hp-chat-drawer"),
      subtitle: this.root.querySelector(".hp-chat-subtitle"),
      pill: this.root.querySelector(".hp-status-pill"),
      pillText: this.root.querySelector(".hp-pill-text"),
      avatarBtn: this.root.querySelector(".hp-avatar-button"),
      closeBtn: this.root.querySelector(".hp-chat-close"),
      messages: this.root.querySelector(".hp-chat-messages"),
      form: this.root.querySelector(".hp-chat-form"),
      input: this.root.querySelector(".hp-chat-input"),
      canvas: this.root.querySelector(".hp-canvas"),
      modeTag: this.root.querySelector(".hp-mode-tag"),
      chips: this.root.querySelectorAll(".hp-chip"),
    };
  }

  _bindEvents() {
    const toggleOpen = () => {
      this.root.classList.toggle("is-open");
      if (this.root.classList.contains("is-open")) {
        this.els.input.focus();
      }
    };

    this.els.avatarBtn.addEventListener("click", toggleOpen);
    this.els.pill.addEventListener("click", toggleOpen);
    this.els.pill.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleOpen();
      }
    });
    this.els.closeBtn.addEventListener("click", () => this.root.classList.remove("is-open"));

    this.els.input.addEventListener("focus", () => {
      if (this.state === "idle") this.setState("listening");
    });
    this.els.input.addEventListener("input", () => {
      if (this.els.input.value.trim().length > 0) {
        this.setState("listening");
      } else if (this.state === "listening") {
        this.setState("idle");
      }
    });
    this.els.input.addEventListener("blur", () => {
      if (this.state === "listening") this.setState("idle");
    });

    this.els.chips.forEach((chip) => {
      chip.addEventListener("click", () => {
        const prompt = chip.dataset.prompt || chip.textContent;
        this.sendUserMessage(prompt);
      });
    });

    this.els.form.addEventListener("submit", (e) => {
      e.preventDefault();
      const text = this.els.input.value.trim();
      if (!text) return;
      this.els.input.value = "";
      this.sendUserMessage(text);
    });

    this._onPointerMove = (e) => {
      const rect = this.els.avatarBtn.getBoundingClientRect();
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.5;
      const nx = Math.max(-1, Math.min(1, (e.clientX - cx) / Math.max(window.innerWidth * 0.45, 220)));
      const ny = Math.max(-1, Math.min(1, (e.clientY - cy) / Math.max(window.innerHeight * 0.45, 220)));
      this.pointer.x = nx;
      this.pointer.y = ny;
    };
    window.addEventListener("pointermove", this._onPointerMove, { passive: true });

    this._onVisibilityChange = () => {
      this.isVisible = !document.hidden;
    };
    document.addEventListener("visibilitychange", this._onVisibilityChange);

    if ("IntersectionObserver" in window) {
      this._io = new IntersectionObserver(
        (entries) => {
          this.isVisible = entries.some((entry) => entry.isIntersecting) && !document.hidden;
        },
        { threshold: 0.05 }
      );
      this._io.observe(this.els.avatarBtn);
    }

    this.els.canvas.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      this._syncRenderMode("poster");
    });
    this.els.canvas.addEventListener("webglcontextrestored", () => {
      if (this.renderPreference === "3d" && this.is3dReady) {
        this._syncRenderMode("3d");
      }
    });
  }

  _schedule3dInit() {
    if (this.reducedMotion) {
      this.els.modeTag.textContent = "REDUCED";
      return;
    }
    const start = () => {
      if (!this.isDestroyed) this._initThree();
    };
    if ("requestIdleCallback" in window) {
      window.requestIdleCallback(start, { timeout: 900 });
    } else {
      window.setTimeout(start, 150);
    }
  }

  async _initThree() {
    try {
      const THREE = await import("three");
      const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
      if (this.isDestroyed) return;

      const renderer = new THREE.WebGLRenderer({
        canvas: this.els.canvas,
        alpha: true,
        antialias: true,
        powerPreference: "low-power",
      });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.02;

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 20);
      camera.position.set(0.14, 0.53, 1.70);
      camera.lookAt(0, 0.50, 0);

      const updateSize = () => {
        const rect = this.els.avatarBtn.getBoundingClientRect();
        const s = Math.max(80, Math.round(rect.width));
        renderer.setSize(s, s, false);
      };
      updateSize();
      this._ro = new ResizeObserver(updateSize);
      this._ro.observe(this.els.avatarBtn);

      // Soft warm matte studio rig
      const amb = new THREE.AmbientLight(0xfffaf4, 1.25);
      const key = new THREE.DirectionalLight(0xfff8f0, 1.65);
      key.position.set(-1.3, 1.5, 2.0);
      const fill = new THREE.DirectionalLight(0xf2f4ff, 0.72);
      fill.position.set(1.6, 0.7, 1.7);
      const rim = new THREE.DirectionalLight(0xffecec, 0.85);
      rim.position.set(0.1, 1.8, -1.6);
      scene.add(amb, key, fill, rim);

      const loader = new GLTFLoader();
      const gltf = await loader.loadAsync(this.glbUrl);
      if (this.isDestroyed) return;

      const modelRoot = gltf.scene;
      scene.add(modelRoot);

      // Capture named rig nodes & skeletal bones cleanly (works with TRELLIS skeletal rig AND legacy pivots)
      const tracked = [
        "AvatarRoot",
        "BaseBone",
        "ChestBone",
        "NeckBone",
        "HeadBone",
        "TorsoRig",
        "HeadRig",
        "EyeL",
        "EyeR",
        "EyelidL",
        "EyelidR",
        "BrowL",
        "BrowR",
        "HandR",
        "HeadbandTails",
      ];
      modelRoot.traverse((obj) => {
        if (obj.isMesh || obj.isSkinnedMesh) {
          obj.frustumCulled = false;
        }
        if (tracked.includes(obj.name)) {
          this.rigNodes[obj.name] = obj;
          this.baseTransforms.set(obj.name, {
            pos: obj.position.clone(),
            rot: obj.rotation.clone(),
            scale: obj.scale.clone(),
          });
        }
      });

      this.three = { THREE, renderer, scene, camera, clock: new THREE.Clock() };
      this.is3dReady = true;
      this._syncRenderMode(this.renderPreference);
      this._animate();
    } catch (err) {
      console.warn("[CoachAvatarWidget] 3D fallback to poster:", err);
      this.is3dReady = false;
      this._syncRenderMode("poster");
    }
  }

  _syncRenderMode(mode) {
    const active = mode === "3d" && this.is3dReady && !this.reducedMotion ? "3d" : "poster";
    this.root.dataset.renderActive = active;
    this.els.modeTag.textContent = active === "3d" ? "3D GLB" : "POSTER";
  }

  setRenderMode(mode) {
    this.renderPreference = mode === "poster" ? "poster" : "3d";
    this._syncRenderMode(this.renderPreference);
  }

  setState(nextState, customLabel = null) {
    const state = VALID_STATES.has(nextState) ? nextState : "idle";
    this.state = state;
    this.root.dataset.state = state;

    const label = customLabel || STATE_LABELS[state];
    this.els.subtitle.textContent = label;
    this.els.pillText.textContent = label;

    if (this.confirmTimer) {
      clearTimeout(this.confirmTimer);
      this.confirmTimer = null;
    }
    if (state === "confirmed") {
      this.confirmTimer = window.setTimeout(() => {
        if (this.state === "confirmed") this.setState("idle");
      }, 3200);
    }
  }

  appendMessage(role, text) {
    const el = document.createElement("div");
    el.className = `hp-msg ${role === "user" ? "is-user" : "is-bot"}`;
    el.textContent = text;
    this.els.messages.appendChild(el);
    this.els.messages.scrollTop = this.els.messages.scrollHeight;
  }

  async sendUserMessage(text) {
    this.root.classList.add("is-open");
    this.appendMessage("user", text);
    this.setState("thinking");

    try {
      const endpoint = (this.endpointProvider() || "").trim();
      let payload;
      if (endpoint) {
        payload = await this._queryLiveEndpoint(endpoint, text);
      } else {
        payload = await this._queryMockAssistant(text);
      }
      this.applyAssistantPayload(payload);
    } catch (err) {
      console.error("[CoachAvatarWidget] Assistant error:", err);
      this.appendMessage("bot", "Не получилось связаться с сервером ассистента. Попробуйте ещё раз.");
      this.setState("error");
    }
  }

  async _queryLiveEndpoint(endpoint, userText) {
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: userText,
        store: "iron-dojo-demo",
        response_schema: {
          reply: "string (Russian helpful answer)",
          avatar_state: "idle | listening | thinking | guiding | confirmed | error",
          ui_action: {
            type: "open_size_chart | filter_category | scroll_to | highlight | none",
            target: "CSS selector or category slug",
          },
        },
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (typeof data === "string") {
      return { reply: data, avatar_state: "idle" };
    }
    if (data.reply) return data;
    const rawContent = data.choices?.[0]?.message?.content;
    if (rawContent) {
      try {
        return JSON.parse(rawContent);
      } catch {
        return { reply: rawContent, avatar_state: "guiding" };
      }
    }
    return { reply: "Готово, проверьте выбранный раздел.", avatar_state: "confirmed" };
  }

  async _queryMockAssistant(text) {
    await new Promise((r) => setTimeout(r, 750));
    const q = text.toLowerCase();
    if (q.includes("78") || q.includes("перчат") || q.includes("размер") || q.includes("унц")) {
      return {
        reply:
          "Для веса 78 кг на спарринги берите 14–16 oz, на мешок хватит 12 oz. Открыл размерную сетку и подсветил модель Pro-Sparring.",
        avatar_state: "guiding",
        ui_action: { type: "open_size_chart", target: "#gloves-size-modal", highlight: "#prod-gloves" },
      };
    }
    if (q.includes("голен") || q.includes("мма") || q.includes("щитк")) {
      return {
        reply:
          "Отфильтровал защиту голени и подсветил надёжные чулки Dojo Shin Guard с двойной липучкой — не съезжают в клинче.",
        avatar_state: "guiding",
        ui_action: { type: "filter_category", target: "protection", highlight: "#prod-shin" },
      };
    }
    if (q.includes("бинт")) {
      return {
        reply:
          "Новичку лучше эластичные бинты 4.5 м — они лучше фиксируют кисть и подходят под любые перчатки.",
        avatar_state: "confirmed",
        ui_action: { type: "filter_category", target: "wraps", highlight: "#prod-wraps" },
      };
    }
    return {
      reply:
        "Подсказать по весу перчаток, защите голени или бинтам? Напишите ваш вес и формат тренировок.",
      avatar_state: "idle",
      ui_action: { type: "filter_category", target: "all" },
    };
  }

  applyAssistantPayload(payload) {
    if (!payload) return;
    if (payload.reply) {
      this.appendMessage("bot", payload.reply);
    }
    if (payload.avatar_state) {
      this.setState(payload.avatar_state);
    }
    if (payload.ui_action) {
      this.onUiAction(payload.ui_action);
    }
  }

  _animate() {
    if (this.isDestroyed) return;
    requestAnimationFrame(() => this._animate());

    if (!this.isVisible || this.root.dataset.renderActive !== "3d" || !this.three) {
      return;
    }

    const { renderer, scene, camera, clock } = this.three;
    const dt = Math.min(0.05, clock.getDelta());
    const t = clock.getElapsedTime();
    const smooth = 1 - Math.exp(-7.5 * dt);

    const target = STATE_TARGETS[this.state] || STATE_TARGETS.idle;
    const p = this.currentPose;

    // Combine state target + subtle cursor look
    const cursorWeight = this.state === "thinking" ? 0.25 : 1.0;
    const targetYaw = target.headYaw + this.pointer.x * 0.26 * cursorWeight;
    const targetPitch = target.headPitch + this.pointer.y * 0.14 * cursorWeight;

    p.headYaw += (targetYaw - p.headYaw) * smooth;
    p.headPitch += (targetPitch - p.headPitch) * smooth;
    p.headRoll += (target.headRoll - p.headRoll) * smooth;
    p.torsoZ += (target.torsoZ - p.torsoZ) * smooth;
    p.browY += (target.browY - p.browY) * smooth;
    p.browRoll += (target.browRoll - p.browRoll) * smooth;

    p.handPos.x += (target.handPos.x - p.handPos.x) * smooth;
    p.handPos.y += (target.handPos.y - p.handPos.y) * smooth;
    p.handPos.z += (target.handPos.z - p.handPos.z) * smooth;
    p.handRot.x += (target.handRot.x - p.handRot.x) * smooth;
    p.handRot.y += (target.handRot.y - p.handRot.y) * smooth;
    p.handRot.z += (target.handRot.z - p.handRot.z) * smooth;

    // Organic random blink every 3.5 - 6s
    this.blink.timer -= dt;
    if (this.blink.timer <= 0 && !this.blink.active) {
      this.blink.active = true;
      this.blink.progress = 0;
    }
    let blinkFactor = 0;
    if (this.blink.active) {
      this.blink.progress += dt * 7.5;
      if (this.blink.progress >= 1) {
        this.blink.active = false;
        this.blink.timer = 3.2 + Math.random() * 2.8;
      } else {
        blinkFactor = Math.sin(this.blink.progress * Math.PI);
      }
    }

    // Confirmed double nod boost
    const nodPulse = this.state === "confirmed" ? Math.sin(t * 9.5) * 0.08 : 0;

    // 1. Skeletal TRELLIS/Hunyuan rig path (ChestBone -> NeckBone -> HeadBone, pedestal planted on BaseBone)
    const chestBone = this.rigNodes.ChestBone;
    const neckBone = this.rigNodes.NeckBone;
    const headBone = this.rigNodes.HeadBone;

    if (headBone && neckBone) {
      if (chestBone) {
        const bChest = this.baseTransforms.get("ChestBone");
        // In Blender bone space (Y along bone up-axis, X right, Z depth):
        chestBone.position.y = bChest.pos.y + Math.sin(t * 1.9) * 0.005;
        chestBone.rotation.y = bChest.rot.y + p.headYaw * 0.18;
        chestBone.rotation.x = bChest.rot.x + p.torsoZ * 1.5;
      }
      const bNeck = this.baseTransforms.get("NeckBone");
      neckBone.rotation.y = bNeck.rot.y + p.headYaw * 0.36;
      neckBone.rotation.x = bNeck.rot.x + (p.headPitch + nodPulse) * 0.35;
      neckBone.rotation.z = bNeck.rot.z + p.headRoll * 0.35;

      const bHead = this.baseTransforms.get("HeadBone");
      headBone.rotation.y = bHead.rot.y + p.headYaw * 0.68;
      headBone.rotation.x = bHead.rot.x + (p.headPitch + nodPulse) * 0.72;
      headBone.rotation.z = bHead.rot.z + p.headRoll * 0.70;
    }

    // 2. Legacy Empty-node rig path (TorsoRig -> HeadRig)
    const torso = this.rigNodes.TorsoRig;
    if (torso) {
      const base = this.baseTransforms.get("TorsoRig");
      torso.position.y = base.pos.y + Math.sin(t * 1.9) * 0.007;
      torso.position.z = base.pos.z + p.torsoZ;
      torso.rotation.y = base.rot.y + p.headYaw * 0.28;
    }

    const head = this.rigNodes.HeadRig;
    if (head) {
      const base = this.baseTransforms.get("HeadRig");
      head.rotation.y = base.rot.y + p.headYaw;
      head.rotation.x = base.rot.x + p.headPitch + nodPulse;
      head.rotation.z = base.rot.z + p.headRoll;
    }

    for (const eyeName of ["EyeL", "EyeR"]) {
      const eye = this.rigNodes[eyeName];
      if (!eye) continue;
      const base = this.baseTransforms.get(eyeName);
      const lookX = this.state === "thinking" ? -0.14 : this.pointer.x * 0.16;
      const lookY = this.state === "thinking" ? -0.12 : this.pointer.y * 0.10;
      eye.rotation.y = base.rot.y + lookX;
      eye.rotation.x = base.rot.x + lookY;
    }

    for (const lidName of ["EyelidL", "EyelidR"]) {
      const lid = this.rigNodes[lidName];
      if (!lid) continue;
      const base = this.baseTransforms.get(lidName);
      const happySquint = this.state === "confirmed" ? 0.16 : 0;
      lid.rotation.x = base.rot.x + (blinkFactor * 0.85 + happySquint);
    }

    const browL = this.rigNodes.BrowL;
    const browR = this.rigNodes.BrowR;
    if (browL && browR) {
      const baseL = this.baseTransforms.get("BrowL");
      const baseR = this.baseTransforms.get("BrowR");
      browL.position.y = baseL.pos.y + p.browY;
      browR.position.y = baseR.pos.y + p.browY;
      browL.rotation.z = baseL.rot.z + p.browRoll;
      browR.rotation.z = baseR.rot.z - p.browRoll;
    }

    const hand = this.rigNodes.HandR;
    if (hand) {
      const base = this.baseTransforms.get("HandR");
      const wave = this.state === "guiding" ? Math.sin(t * 4.5) * 0.05 : 0;
      hand.position.set(base.pos.x + p.handPos.x, base.pos.y + p.handPos.y, base.pos.z + p.handPos.z);
      hand.rotation.set(
        base.rot.x + p.handRot.x + wave,
        base.rot.y + p.handRot.y,
        base.rot.z + p.handRot.z
      );
    }

    const tails = this.rigNodes.HeadbandTails;
    if (tails) {
      const base = this.baseTransforms.get("HeadbandTails");
      tails.rotation.z = base.rot.z + Math.sin(t * 2.4) * 0.05;
      tails.rotation.x = base.rot.x + Math.cos(t * 1.9) * 0.04;
    }

    // Gentle fallback sway only when external .glb has neither skeletal bones nor Empty pivots
    if (!head && !torso && !headBone) {
      scene.rotation.y = p.headYaw;
      scene.rotation.x = p.headPitch * 0.5;
    }

    renderer.render(scene, camera);
  }
}
