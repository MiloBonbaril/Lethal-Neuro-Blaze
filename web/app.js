"use strict";

/* ╔══════════════════════════════════════════════════════════════════════════╗
   ║  ADAPTATEUR SERVEUR — le SEUL endroit qui connaît l'API.                 ║
   ║  GET  /state    instantané complet (historique compris)                  ║
   ║  POST /control  {command, value?} → {ok, error?}                         ║
   ║  Commandes : pause resume save load training speed epsilon end           ║
   ║              evaluate ({model,matches,label} | null)  view ou seat       ║
   ║  GET  /portrait/<personnage>.png   200 image/png ou 404                  ║
   ╚══════════════════════════════════════════════════════════════════════════╝ */
const ADAPTER = (() => {
  const config = {
    stateUrl: "/state",
    controlUrl: "/control",
    pollMs: 125,
    timeoutMs: 2500,
    commandTimeoutMs: 15000,
    backoffMaxMs: 8000,
    portraitBase: "/portrait/",
    // Sous ce nombre de décisions, main.py envoie dormant=[] pour « pas encore mesuré ».
    dormantMinWindow: 1000,
    // metrics.py : une séquence verticale n'est un blocage qu'à partir d'une seconde.
    blockSeconds: 1,
    characters: ["kid", "robot", "candy", "boom", "croc", "pong", "boss", "cop", "electro", "skate", "graf", "bag"],
  };
  // Aucune URL n'est construite pour un personnage hors de la liste connue.
  const portraitUrl = key => config.characters.includes(key) ? config.portraitBase + key + ".png" : null;

  const num = v => (typeof v === "number" && Number.isFinite(v)) ? v : null;
  const int = v => { const n = num(v); return n === null ? null : Math.trunc(n); };
  const text = (v, max = 160) => typeof v === "string" && v.trim() ? v.slice(0, max) : null;
  const bool = v => typeof v === "boolean" ? v : null;
  const obj = v => v && typeof v === "object" && !Array.isArray(v) ? v : {};
  const list = (v, max) => Array.isArray(v) ? v.slice(-max) : [];
  const oneOf = (v, values) => values.includes(v) ? v : null;
  const RESULTS = ["win", "loss", "timeout", "unknown"];
  // Seules les images PNG intégrées sont acceptées : aucune URL n'est jamais chargée.
  const png = v => typeof v === "string" && /^data:image\/png;base64,[A-Za-z0-9+/=]+$/.test(v) ? v : null;

  const place = v => { const n = int(v); return n !== null && n >= 1 && n <= 4 ? n : null; };
  const hex = v => typeof v === "string" && /^#[0-9a-f]{6}$/i.test(v) ? v : "";
  const FIGEES = ["ancienne", "meilleure", "evaluee", "observatrice"];
  function players(value) {
    const seats = [];
    for (const item of list(value, 8)) {
      const p = obj(item), index = int(p.index);
      if (index === null || index < 0 || index > 3 || seats[index]) continue;
      const hp = num(p.hp);
      seats[index] = {
        index,
        color: hex(p.color),
        move: text(p.move, 24),
        label: text(p.label, 24) ?? "J" + (index + 1),
        kind: oneOf(p.kind, ["ale", "cpu", "human"]),
        character: oneOf(p.character, config.characters),
        characterName: text(p.character_name, 40),
        hp: hp === null ? null : Math.min(1, Math.max(0, hp)),
        lives: int(p.lives),
        kills: int(p.kills),
        alive: bool(p.alive),
        target: p.target === true,
        owner: p.owner === true,
        idle: p.idle && typeof p.idle === "object" ? { seconds: positive(p.idle.seconds), active: p.idle.active === true } : null,
      };
    }
    return seats.filter(Boolean);
  }

  const floats = v => Array.isArray(v) && v.length ? v.slice(0, 2048).map(num) : null;

  // Les groupes doivent couvrir exactement les entrées reçues, sinon ils sont ignorés.
  function groups(value, total) {
    if (!Array.isArray(value) || !total) return null;
    const out = [];
    let sum = 0;
    for (const item of value.slice(0, 64)) {
      if (!Array.isArray(item)) return null;
      const size = int(item[1]);
      if (size === null || size < 1) return null;
      out.push([text(item[0], 40) ?? "Sans nom", size]);
      sum += size;
    }
    return sum === total ? out : null;
  }

  function layers(value) {
    if (!Array.isArray(value)) return null;
    const out = [];
    value.slice(0, 8).forEach((item, i) => {
      const l = obj(item), values = floats(l.values);
      let size = int(l.size);
      if (size === null || size < 1 || size > 2048) size = values?.length ?? 0;
      if (!size) return;
      const skip = int(l.skip), scale = num(l.scale);
      out.push({
        name: text(l.name, 40) ?? "Couche " + (i + 1),
        size,
        skip: skip !== null && skip >= 0 && skip <= 1024 ? skip : null,
        values: values ? Array.from({ length: size }, (_, k) => values[k] ?? null) : null,
        dormant: Array.isArray(l.dormant) ? Array.from({ length: size }, (_, k) => bool(l.dormant[k])) : null,
        note: text(l.note, 80),
        scale: scale !== null && scale > 0 ? scale : null,
      });
    });
    return out.length ? out : null;
  }

  function contributions(value) {
    const c = obj(value);
    if (!Array.isArray(c.items)) return null;
    const items = c.items.slice(0, 2048)
      .map(item => { item = obj(item); return { source: text(item.source, 40), index: int(item.index), value: num(item.value) }; })
      .filter(item => item.source !== null && item.value !== null);
    return { action: text(c.action, 80) ?? int(c.action), total: num(c.total), items };
  }

  /* Forme « brain » de main.py : ramenée aux mêmes champs que la forme à plat. */
  function fromBrain(value) {
    const b = obj(value), recall = obj(b.recall), inputs = obj(b.inputs);
    const window = int(b.window), skip = int(recall.size);
    const rows = Array.isArray(b.layers) ? b.layers.slice(0, 8).map(obj) : [];
    const layers = rows.map((l, i) => {
      const size = int(l.size) ?? 0, asleep = Array.isArray(l.dormant) ? l.dormant : null;
      const known = asleep !== null && (asleep.length > 0 || (window !== null && window >= config.dormantMinWindow));
      const set = new Set(asleep ?? []);
      return {
        name: l.name, size, values: l.values, scale: l.scale,
        skip: i === 0 ? 0 : i === rows.length - 1 ? skip : 0,
        dormant: known && size > 0 && size <= 2048 ? Array.from({ length: size }, (_, k) => set.has(k)) : null,
        note: known || window === null ? null : `fenêtre ${window} / ${config.dormantMinWindow} décisions`,
      };
    });

    const total = int(inputs.size), list = Array.isArray(inputs.groups) ? inputs.groups.slice(0, 64).map(obj) : [];
    let values = floats(inputs.values);
    if (!values && total > 0 && total <= 2048) {
      // Seules les entrées rappelées sont publiées : les autres restent inconnues.
      const first = Array.isArray(recall.values) ? recall.values : [];
      values = Array.from({ length: total }, (_, k) => num(first[k]));
    }
    let at = 0;
    const groups = list.map(g => {
      const from = int(g.start), to = int(g.stop);
      if (from !== at || to === null) return null;
      at = to;
      return [g.name, to - from];
    });

    const items = list.map(g => ({ source: g.name, index: null, value: num(g.contribution) }));
    if (num(inputs.bias) !== null) items.push({ source: "Biais du réseau", index: null, value: inputs.bias });
    const decision = obj(b.decision);
    return {
      layers, inputs: values, input_groups: groups.length && groups.every(Boolean) ? groups : null,
      contributions: items.some(i => num(i.value) !== null) ? { action: decision.action, total: decision.advantage, items } : null,
      seat: b.seat,
    };
  }

  function evaluationRows(value) {
    if (!Array.isArray(value)) return null;
    return value.slice(-5).reverse().map(row => {
      const r = obj(row);
      return { model: text(r.model, 80), label: text(r.label, 80), matches: int(r.matches), wins: int(r.wins), score: num(r.score), ko: num(r.ko_balance), complete: bool(r.complete) };
    });
  }
  function evaluationLive(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    return { model: text(value.model, 80), label: text(value.label, 80), done: int(value.done), target: int(value.target), waiting: value.waiting === true, reason: text(value.reason, 200), metrics: metricRow(value.metrics) };
  }
  function leagueState(value) {
    const l = obj(value);
    if (!Array.isArray(l.seats)) return null;
    return {
      match: int(l.match),
      seats: l.seats.slice(0, 4).map(item => { const x = obj(item); return { index: int(x.index), role: roleName(x.role), model: text(x.model, 80), fallback: text(x.fallback, 240) }; }),
    };
  }

  /* ───── Jeu et récompense (state.metrics, state.evaluation.metrics, state.origin) ───── */
  // Durées, comptes, distances et vitesses ne sont jamais négatifs ; une part vaut entre 0 et 1.
  const positive = v => { const n = num(v); return n !== null && n >= 0 ? n : null; };
  const share = v => { const n = positive(v); return n !== null && n <= 1.001 ? Math.min(1, n) : null; };
  const tally = v => { const n = positive(v); return n === null ? null : Math.trunc(n); };
  // Noms fixés par arena.py, dans l'ordre d'affichage. Un nom inconnu reste affiché tel quel.
  // [libellé de la régie, libellé court de l'overlay].
  const PART_NAMES = {
    degats_infliges: ["Dégâts infligés", "Infligés"], degats_subis: ["Dégâts subis", "Subis"], ko: ["KO", "KO"], mort: ["Mort", "Mort"],
    contact: ["Bonus offensif", "Bonus"], danger: ["Frappe dangereuse", "Dangereuse"], potentiel: ["Guidage horizontal", "Guidage"], inactivite: ["Malus d'inactivité", "Inactivité"],
  };
  const ROLE_NAMES = { evaluee: "évaluée", reference: "référence" };
  const roleName = v => { const role = text(v, 40); return role !== null && Object.hasOwn(ROLE_NAMES, role) ? ROLE_NAMES[role] : role; };

  function rewardParts(value) {
    const parts = obj(value);
    const known = Object.keys(PART_NAMES).filter(k => Object.hasOwn(parts, k));
    const others = Object.keys(parts).filter(k => !Object.hasOwn(PART_NAMES, k)).slice(0, 18);
    return [...known, ...others].map(k => {
      const standard = Object.hasOwn(PART_NAMES, k);
      const [label, short] = standard ? PART_NAMES[k] : [k.slice(0, 60) || "sans nom", k.slice(0, 60) || "sans nom"];
      return { id: k.slice(0, 60), label, short, known: standard, value: num(parts[k]) };
    });
  }

  // Inactivité en coin : null avant le premier pas et sur les anciennes lignes. Le malus n'est jamais positif.
  function idleRow(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    const malus = num(value.malus);
    return {
      seconds: positive(value.seconds), share: share(value.share), longest: positive(value.longest),
      malus: malus !== null && malus <= 0 ? malus : null, current: positive(value.current), active: value.active === true,
    };
  }

  function metricRow(value) {
    const r = obj(value), seat = int(r.seat);
    if (seat === null || seat < 0 || seat > 3) return null;
    const corner = obj(r.corner), vertical = obj(r.vertical), hits = obj(r.hits), ball = obj(r.ball), reward = obj(r.reward);
    return {
      seat,
      label: text(r.label, 24) ?? "Ale " + (seat + 1),
      role: roleName(r.role),
      model: text(r.model, 80),
      seconds: positive(r.seconds),
      corner: { seconds: positive(corner.seconds), share: share(corner.share) },
      vertical: { seconds: positive(vertical.seconds), share: share(vertical.share), count: tally(vertical.count), longest: positive(vertical.longest), current: positive(vertical.current) },
      idle: idleRow(r.idle),
      distance: positive(r.distance),
      distanceX: positive(r.distance_x),
      hits: {
        count: tally(hits.count), perMinute: positive(hits.per_minute),
        // « since » présent mais null : aucune frappe encore. Absent : la valeur n'est pas publiée.
        since: positive(hits.since), never: hits.since === null,
        offensive: tally(hits.offensive), offensivePerMinute: positive(hits.offensive_per_minute),
      },
      ball: { mean: positive(ball.speed_mean), max: positive(ball.speed_max) },
      reward: { total: num(reward.total), events: num(reward.events), parts: rewardParts(reward.parts) },
    };
  }

  function metricsState(value) {
    const m = obj(value);
    if (!Array.isArray(m.seats)) return null;
    const rows = [];
    for (const item of m.seats.slice(0, 8)) {
      const row = metricRow(item);
      if (row && !rows[row.seat]) rows[row.seat] = row;
    }
    const seats = rows.filter(Boolean);
    return seats.length ? { scope: oneOf(m.scope, ["match", "evaluation", "mesure"]), seats } : null;
  }

  function originState(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    return { source: text(value.source, 120), digest: text(value.digest, 128), seen: tally(value.seen), exploration: share(value.exploration) };
  }

  /* ReDo de l'apprenante, jamais de la place au focus. Absent (serveur précédent) : null, rien n'est montré. */
  function redoState(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    const whole = v => { const n = int(v); return n !== null && n >= 0 ? n : null; };
    const last = value.last && typeof value.last === "object" ? value.last : null, update = whole(last?.update);
    const r = {
      enabled: bool(value.enabled), active: bool(value.active),
      threshold: positive(value.threshold), period: whole(value.period), sample: whole(value.sample),
      updates: whole(value.updates), next: whole(value.next), checks: whole(value.checks), total: whole(value.total),
      last: update === null ? null : {
        update, sample: whole(last.sample), recycled: whole(last.recycled),
        layers: list(last.layers, 8).map(obj).map(l => ({ size: whole(l.size), before: whole(l.before), after: whole(l.after), recycled: whole(l.recycled) })),
      },
    };
    return r.enabled === null && r.threshold === null && r.last === null ? null : r;
  }

  /* ───── V3.4 : liaison, enregistrement, stabilité, mesures fixes, réglages ─────
     Clé absente (serveur précédent) ou valeur qui n'est pas un objet : undefined, rien n'est montré.
     null : sans objet dans ce mode, et la page le dit. */
  const isObj = v => !!v && typeof v === "object" && !Array.isArray(v);
  const part = (raw, key, read) => !(key in raw) ? undefined : raw[key] === null ? null : isObj(raw[key]) ? read(raw[key]) : undefined;
  const times = v => { const t = obj(v); return { p50: positive(t.p50), p95: positive(t.p95), p99: positive(t.p99), max: positive(t.max) }; };
  const LINK_COUNTS = ["packets", "answered", "late", "missing", "holes", "silences", "invalid", "cuts", "bridged", "window"];
  const linkState = l => ({
    ...Object.fromEntries(LINK_COUNTS.map(k => [k, tally(l[k])])),
    deadline: positive(l.deadline_ms), game: positive(l.game_ms),
    latency: times(l.latency), wait: times(l.wait), learn: times(l.learn),
  });
  const savingState = s => ({ active: bool(s.active), seconds: positive(s.seconds), age: positive(s.age), error: text(s.error, 200) });

  const stabilityRow = v => {
    if (!isObj(v)) return null;
    const r = { episode: tally(v.episode), updates: tally(v.updates), agreement: share(v.agreement), reference: share(v.reference), margin: positive(v.margin) };
    return Object.values(r).every(x => x === null) ? null : r;
  };
  const stabilityState = s => ({
    ready: bool(s.ready), samples: tally(s.samples), last: stabilityRow(s.last),
    history: list(s.history, 50).map(stabilityRow).filter(Boolean),
  });

  // Une ligne : résumé d'évaluation (evaluation.summary) avec updates, seen et reference.
  const examRow = v => {
    if (!isObj(v)) return null;
    const metrics = obj(v.metrics);
    const r = {
      updates: tally(v.updates), seen: tally(v.seen), cuts: tally(v.cuts), reference: text(v.reference, 128),
      matches: tally(v.matches), wins: tally(v.wins), winRate: share(v.win_rate),
      placement: positive(v.placement) >= 1 && v.placement <= 4 ? v.placement : null, score: share(v.score), ko: num(v.ko_balance),
      complete: bool(v.complete), time: text(v.time, 40),
      hits: positive(obj(metrics.hits).per_minute), vertical: share(obj(metrics.vertical).share), corner: share(obj(metrics.corner).share),
    };
    return [r.updates, r.matches, r.wins, r.score, r.placement].every(x => x === null) ? null : r;
  };
  const examState = e => ({
    every: tally(e.every), active: bool(e.active), next: tally(e.next), count: tally(e.count), last: examRow(e.last),
    history: list(e.history, 50).map(examRow).filter(Boolean),
  });

  const optionState = o => ({
    folder: text(o.folder, 120), lr: positive(o.lr), memory: tally(o.memory) ?? tally(o.capacity),
    mirror: bool(o.mirror), approach: bool(o.approach), danger: bool(o.danger), redo: bool(o.redo), examEvery: tally(o.exam_every),
  });

  /** JSON de /state → modèle de vue. Toute valeur absente ou invalide vaut null (ou []). */
  function normalise(raw) {
    raw = obj(raw);
    const seen = obj(raw.brain);
    const brain = raw.brain && typeof raw.brain === "object" && !Array.isArray(raw.brain) ? fromBrain(raw.brain) : null;
    const net = brain ?? raw;
    const q = Array.isArray(raw.q) && raw.q.length ? raw.q.slice(0, 64).map(num) : null;
    const names = Array.isArray(raw.actions) ? raw.actions.slice(0, 64) : [];
    const count = Math.max(q ? q.length : 0, names.length);
    let action = int(raw.action);
    if (action !== null && (action < 0 || action >= count)) action = null;
    const neurons = floats(raw.neurons);
    const inputs = floats(net.inputs);
    // Le siège affiché est celui du cerveau publié. view_seat n'est qu'une demande de la régie.
    const seat = int("brain" in raw ? brain?.seat : raw.seat), asked = int(raw.view_seat);
    const history = list(raw.history, 20000)
      .map(e => {
        e = obj(e);
        return { episode: int(e.episode), reward: num(e.reward), events: num(e.events), steps: int(e.steps), result: oneOf(e.result, RESULTS) ?? "unknown", training: bool(e.training) };
      })
      .filter(e => e.episode !== null && (e.reward !== null || e.events !== null));
    return {
      mode: oneOf(raw.mode, ["lab", "live"]),
      selfplay: raw.selfplay === true,
      rate: num(raw.rate),
      observe: raw.observe === true,
      status: oneOf(raw.status, ["running", "paused", "waiting", "error"]),
      message: text(raw.message, 300),
      episode: int(raw.episode),
      step: int(raw.step),
      reward: num(raw.reward),
      rewardEvents: num(raw.reward_events),
      metrics: metricsState(raw.metrics),
      origin: originState(raw.origin),
      epsilon: num(raw.epsilon),
      loss: num(raw.loss),
      fps: num(raw.fps),
      actions: count ? Array.from({ length: count }, (_, i) => text(names[i], 80) ?? "Action " + i) : null,
      q,
      action,
      explored: bool(raw.explored),
      updates: int(raw.updates),
      transitions: int(raw.transitions),
      neurons,
      inputs,
      inputGroups: groups(net.input_groups, inputs?.length ?? 0),
      layers: layers(net.layers),
      contributions: contributions(net.contributions),
      seat: seat !== null && seat >= 0 && seat <= 3 ? seat : null,
      seatAsked: asked !== null && asked >= 0 && asked <= 3 ? asked : null,
      // Publiés avec la décision depuis la V3.2 corrigée ; un serveur plus ancien ne donne que le rôle.
      brain: { color: hex(seen.color), epsilon: share(seen.epsilon), frozen: typeof seen.frozen === "boolean" ? seen.frozen : FIGEES.includes(seen.role) },
      seatCommand: "view_seat" in raw ? "view" : int(raw.seat) !== null ? "seat" : null,
      modeLabel: text(raw.mode_label, 24),
      updatesRate: num(raw.updates_rate),
      evaluables: Array.isArray(raw.evaluables) ? raw.evaluables.slice(0, 200).filter(c => typeof c === "string" && c !== "") : null,
      evalKnown: "evaluation" in raw,
      evaluation: evaluationLive(raw.evaluation),
      evaluations: evaluationRows(raw.evaluations),
      leagueKnown: "league" in raw,
      league: leagueState(raw.league),
      samples: Array.isArray(raw.samples) && raw.samples.length === 4 && raw.samples.every(x => int(x) !== null) ? raw.samples.map(int) : null,
      vision: png(raw.vision),
      history,
      training: bool(raw.training),
      speed: int(raw.speed),
      checkpoints: list(raw.checkpoints, 500).filter(c => typeof c === "string" && c !== ""),
      lives: int(raw.lives),
      otherLives: int(raw.other_lives),
      matches: list(raw.matches, 500).map(m => {
        m = obj(m);
        return { episode: int(m.episode), result: text(m.result, 40), training: bool(m.training), placement: place(m.placement), players: place(m.players) };
      }).filter(m => m.result !== null),
      players: players(raw.players).map(p => raw.observe === true && p.index === 0 ? { ...p, kind: "human", label: "J1" } : p),
      placement: place(raw.placement),
      redo: redoState(raw.redo),
      // « link » désigne déjà l'état de la connexion de la page : ici, la liaison du serveur avec le jeu.
      gameLink: part(raw, "link", linkState),
      saving: part(raw, "saving", savingState),
      stability: part(raw, "stability", stabilityState),
      exam: part(raw, "exam", examState),
      options: part(raw, "options", optionState),
    };
  }

  /** Envoie une commande. Résout {ok, message} ; ne rejette jamais. */
  async function sendCommand(command, value) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), config.commandTimeoutMs);
    try {
      const res = await fetch(config.controlUrl, {
        method: "POST", cache: "no-store", signal: ctl.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(value === undefined ? { command } : { command, value }),
      });
      let body = {};
      try { body = obj(await res.json()); } catch { /* réponse sans JSON */ }
      const ok = res.ok && body.ok === true;
      return { ok, message: ok ? null : text(body.error, 300) ?? (res.ok ? "refusé par le serveur" : "erreur HTTP " + res.status) };
    } catch (e) {
      return { ok: false, message: e.name === "AbortError" ? "délai dépassé, effet inconnu" : "serveur injoignable" };
    } finally {
      clearTimeout(t);
    }
  }

  return { config, normalise, sendCommand, portraitUrl };
})();

/* ═════════════════════ à partir d'ici : aucun champ serveur ═════════════════ */

const OVERLAY = /\/overlay(\.html)?\/?$/.test(location.pathname) || new URLSearchParams(location.search).get("overlay") === "1";
const HAUT = new URLSearchParams(location.search).get("position") === "haut";
const $ = id => document.getElementById(id);
const all = key => document.querySelectorAll(`[data-v="${key}"]`);
const make = (tag, props) => Object.assign(document.createElement(tag), props);

/* ───── Formats français ───── */
const nf = d => new Intl.NumberFormat("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const F = [nf(0), nf(1), nf(2), nf(3), nf(4)];
const fmt = (v, d = 0) => {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  if (Math.abs(v) >= 1e9) return v.toExponential(1).replace(".", ",");
  return F[d].format(Math.abs(v) < .5 * 10 ** -d ? 0 : v);
};
const pct = v => v === null ? "—" : fmt(v * 100, v > 0 && v < .1 ? 1 : 0) + " %";

/* Vocabulaire : un épisode terminé est un « KO » en live, une « interception » en labo. */
const word = mode => mode === "live" ? "KO" : mode === "lab" ? "Interception" : "Épisode";
const RESULT_FR = {
  lab: { win: "réussie", loss: "manquée", timeout: "temps écoulé", unknown: "résultat inconnu" },
  live: { win: "gagné", loss: "perdu", timeout: "temps écoulé", unknown: "résultat inconnu" },
};
const resultName = (mode, r) => RESULT_FR[mode === "live" ? "live" : "lab"][r];
const natureName = t => t === true ? "Entraînement" : t === false ? "Évaluation" : null;

/* ───── Glyphes d'affichage : une police anguleuse dessinée ici, sans fichier ───── */
const O = "M1 0H3L4 1V5L3 6H1L0 5V1Z";
const GLYPHS = {
  "0": O, "1": "M.6 1.5L2.4 0V6M.8 6H3.8", "2": "M0 1L1 0H3L4 1V2L0 6H4", "3": "M0 0H3L4 1V2L3 3H1M3 3L4 4V5L3 6H0",
  "4": "M3 6V0L0 4H4", "5": "M4 0H0V3H3L4 4V5L3 6H0", "6": "M3.6 0H1L0 1V5L1 6H3L4 5V4L3 3H0", "7": "M0 0H4L1.4 6",
  "8": "M1 0H3L4 1V2L3 3H1L0 2V1ZM1 3L0 4V5L1 6H3L4 5V4L3 3", "9": "M.4 6H3L4 5V1L3 0H1L0 1V2L1 3H4",
  "-": "M.6 3H3.4", "—": "M.4 3H3.6", "+": "M.4 3H3.6M2 1.4V4.6", ",": "M1 5.2L.3 7", "/": "M3.2 -.2L.6 6.2",
  L: "M0 0V6H4", E: "M4 0H0V6H4M0 3H3", T: "M0 0H4M2 0V6", H: "M0 0V6M4 0V6M0 3H4", A: "M0 6V1.4L1.4 0H2.6L4 1.4V6M0 3.8H4",
  N: "M0 6V0L4 6V0", U: "M0 0V5L1 6H3L4 5V0", R: "M0 6V0H3L4 1V2L3 3H0M2 3L4 6", O,
  B: "M0 0H3L4 1V2L3 3H0M3 3L4 4V5L3 6H0V0", Z: "M0 0H4L0 6H4",
};
const WIDTH = { ",": 2.6, " ": 2.2, "\u00a0": 2.2, "\u202f": 2.2 };
function glyphs(el, str) {
  if (el._t === str) return;
  el._t = str;
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  const g = document.createElementNS(NS, "g");
  g.setAttribute("transform", "skewX(-9)");
  let x = 0;
  for (const c of str) {
    if (GLYPHS[c]) {
      const p = document.createElementNS(NS, "path");
      p.setAttribute("d", GLYPHS[c]);
      p.setAttribute("transform", `translate(${x} 0)`);
      if (c === "/") p.setAttribute("class", "accent");
      g.append(p);
    }
    x += WIDTH[c] ?? 6;
  }
  const w = Math.max(x, 4) + .6;
  svg.setAttribute("viewBox", `-1.3 -.7 ${w} 7.4`);
  svg.setAttribute("preserveAspectRatio", "xMinYMid meet");
  svg.setAttribute("aria-hidden", "true");
  svg.style.aspectRatio = `${w} / 7.4`;
  svg.append(g);
  const nodes = [svg];
  if (!el.hasAttribute("aria-hidden")) nodes.push(make("span", { className: "sr", textContent: str === "—" ? "en attente" : str }));
  el.replaceChildren(...nodes);
}

const setText = (key, value) => { for (const el of all(key)) if (el.textContent !== value) el.textContent = value; };
const setGlyphs = (key, value) => { for (const el of all(key)) glyphs(el, value); };

/* ───── Joueurs : emblèmes originaux, abstraits, dessinés ici ; portraits du serveur ───── */
const EMBLEMS = {
  kid: "M10 20L24 8L38 20M10 30L24 18L38 30M10 40L24 28L38 40",
  robot: "M8 8H40V40H8ZM24 14L34 24L24 34L14 24Z",
  candy: "M24 5a8 8 0 1 0 0 16a8 8 0 1 0 0-16M24 27a8 8 0 1 0 0 16a8 8 0 1 0 0-16M13 16a8 8 0 1 0 0 16a8 8 0 1 0 0-16M35 16a8 8 0 1 0 0 16a8 8 0 1 0 0-16",
  boom: "M24 5L41 14.5V33.5L24 43L7 33.5V14.5ZM24 15L32 30H16Z",
  croc: "M5 19L13 10L21 19L29 10L37 19L43 13M5 37L13 28L21 37L29 28L37 37L43 31",
  pong: "M8 8H22V22H8ZM26 26H40V40H26ZM27 9L39 21M9 27L21 39",
  boss: "M24 9a15 15 0 1 0 0 30a15 15 0 1 0 0-30M24 3V17M24 31V45M3 24H17M31 24H45",
  cop: "M8 8H40V40H8ZM8 24L24 8M8 40L40 8M24 40L40 24",
  electro: "M10 8H38L10 40H38Z",
  skate: "M6 34a18 18 0 0 1 36 0M14 34a10 10 0 0 1 20 0M6 42H42",
  graf: "M25 27H22V21H31V33H15V14H39V41H8V6H43",
  bag: "M9 9h5v5H9zM22 9h5v5h-5zM35 9h5v5h-5zM9 22h5v5H9zM22 22h5v5h-5zM35 22h5v5h-5zM9 35h5v5H9zM22 35h5v5h-5zM35 35h5v5h-5z",
  neutre: "M24 8L40 24L24 40L8 24ZM20 24H28",
  aletheia: "M3 24Q24 2 45 24Q24 46 3 24ZM24 16L32 24L24 32L16 24ZM24 2V8M24 40V46",
};
const KIND_FR = { ale: "IA", cpu: "CPU", human: "Humain" };
const ordinal = n => n === 1 ? "1re" : n + "e";

/* Une requête par personnage et par chargement de page : le PNG est gardé en data URL,
   un échec (404 compris) reste mémorisé et l'emblème reste en place. */
const portraits = new Map();
let portraitVersion = 0;
function portrait(key) {
  if (!key) return null;
  if (!portraits.has(key)) { portraits.set(key, null); loadPortrait(key); }
  return portraits.get(key);
}
async function loadPortrait(key) {
  const url = ADAPTER.portraitUrl(key);
  if (!url) return;
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(8000) });
    if (!res.ok) return;
    const blob = await res.blob();
    if (blob.type !== "image/png") return;
    const data = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
    const probe = new Image();
    probe.src = data;
    await probe.decode();
    portraits.set(key, data);
    portraitVersion++;
    invalidate("players");
  } catch { /* image illisible ou serveur parti : l'emblème reste */ }
}

function emblem(name, cls) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 48 48");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", cls);
  const path = document.createElementNS(NS, "path");
  path.setAttribute("d", EMBLEMS[name]);
  svg.append(path);
  return { svg, path };
}
const seats = [];
function buildSeats(container) {
  for (let i = 0; i < 4; i++) {
    const root = make(OVERLAY ? "div" : "li", { className: "joueur p" + i, hidden: true });
    const avatar = make("div", { className: "avatar" });
    const mark = emblem("neutre", "embleme");
    const img = make("img", { alt: "", hidden: true });
    const seal = emblem("aletheia", "sceau");
    const move = make("span", { className: "j-move", hidden: true });
    const idle = make("span", { className: "j-inactif", hidden: true }), idleTime = make("span", {});
    idle.append("Inactive ", idleTime);
    avatar.append(mark.svg, img, seal.svg, move, idle);
    const infos = make("div", { className: "j-infos" });
    const head = make("p", { className: "j-tete" });
    const label = make("b", { className: "j-label" });
    const kind = make("span", { className: "j-kind" });
    const name = make("span", { className: "j-perso" });
    head.append(label, kind, name);
    const bar = make("div", { className: "j-pv" });
    bar.setAttribute("role", "img");
    const fill = make("i", {});
    bar.append(fill);
    const numbers = make("p", { className: "j-chiffres" });
    const hp = make("span", { className: "j-pct" }), lives = make("span", {}), kills = make("span", {});
    numbers.append(hp, lives, kills);
    const flags = make("p", { className: "j-marques" });
    const out = make("span", { className: "elim", textContent: "Éliminé" });
    const target = make("span", { className: "cible", textContent: "◎ Cible" });
    const owner = make("span", { className: "frappe", textContent: OVERLAY ? "● A frappé" : "● Dernière frappe" });
    flags.append(out, target, owner);
    infos.append(head, bar, numbers, flags);
    root.append(avatar, infos);
    container.append(root);
    seats.push({ root, avatar, idle, idleTime, mark, move, img, seal: seal.svg, label, kind, name, bar, fill, hp, lives, kills, out, target, owner });
  }
}

/* ───── Qui est à l'écran ─────
   « suivi » : le siège dont le réseau vient d'être publié, avec sa couleur dans le jeu.
   Sans cerveau, personne n'est nommé. Le bilan des épisodes reste celui d'Ale 1. */
const NEUTRE = "#f4f0e4";
const seatColor = (v, seat) => v.players.find(p => p.index === seat)?.color || NEUTRE;
const inkOn = color => {
  const [r, g, b] = [1, 3, 5].map(i => parseInt(color.slice(i, i + 2), 16) / 255).map(c => c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4);
  return .2126 * r + .7152 * g + .0722 * b > .17 ? "#05070b" : "#ffffff";
};
let lastSeat = null;
/* Une place choisie mais hors jeu est relayée. Si elle joue, son affichage arrive à la décision
   suivante : ce simple délai n'annonce rien. */
function relayed(v) {
  if (v.seatAsked === null || v.seat === null || v.seatAsked === v.seat) return false;
  const asked = v.players.find(p => p.index === v.seatAsked);
  return !!asked && (asked.alive === false || asked.move === null);
}
function followed(v) {
  if (v.mode === "lab") return { seat: null, name: "Labo", note: "", color: NEUTRE };
  if (v.seat === null) return { seat: null, name: v.selfplay ? "Aucune Ale" : "En attente", note: "", color: NEUTRE };
  const past = v.status !== null && v.status !== "running" ? "dernière décision" : "";
  const note = past || (relayed(v) ? `Relais · Ale ${v.seatAsked + 1} hors jeu` : v.brain.frozen ? "poids figés" : "");
  // En observation, l'humain joue : Ale ne fait que proposer depuis son siège.
  return { seat: v.seat, name: v.observe ? "J1" : "Ale " + (v.seat + 1), note: v.observe ? "suggestion d'Ale" : note, color: v.brain.color || seatColor(v, v.seat) };
}
function renderFollowed() {
  const v = app.view, f = followed(v), style = document.body.style;
  if (f.seat !== null) lastSeat = f.seat;
  const own = v.mode === "live" && !v.observe, first = own ? seatColor(v, 0) : NEUTRE;
  for (const [key, value] of [["--suivi", f.color], ["--suivi-encre", inkOn(f.color)], ["--ale1", first], ["--ale1-encre", inkOn(first)]])
    if (style.getPropertyValue(key) !== value) style.setProperty(key, value);
  setText("suiviNom", f.name);
  setText("suiviVue", f.note ? (relayed(v) ? "" : "Réseau · ") + f.note : "Vision et réseau");
  setText("suiviChoix", f.note || "Décision");
  // En observation, l'historique est celui de l'entraînement passé, pas de la partie en cours.
  setText("bilanTitre", own ? "Ale 1 · épisode" : v.mode === "lab" ? "Labo · épisode" : v.observe ? "Passé · épisode" : "Épisode");
  setText("bilanDe", own ? " · Ale 1" : v.observe ? " · entraînement passé" : "");
  for (const el of all("siege")) {
    el.hidden = v.mode !== "live";
    write(el, f.name + (f.note ? " · " + f.note : f.seat === null ? "" : " à l'écran"));
  }
}

let seatsKey = "";
const write = (el, value) => { if (el.textContent !== value) el.textContent = value; };
function renderPlayers() {
  const list = app.view.players;
  const shown = followed(app.view).seat;
  const key = portraitVersion + "|" + shown + JSON.stringify(list);
  if (key === seatsKey) return;
  seatsKey = key;
  if (!OVERLAY) $("joueurs-bloc").hidden = !list.length;
  seats.forEach((s, i) => {
    const p = list.find(x => x.index === i);
    s.root.hidden = !p;
    if (!p) return;
    s.root.style.setProperty("--j", p.color);
    s.root.classList.toggle("suivie", i === shown);
    const ale = p.kind === "ale" || (p.kind === null && i === 0);
    const art = portrait(p.character);
    const shape = ale ? "aletheia" : p.character ?? "neutre";
    if (s.mark.path.getAttribute("d") !== EMBLEMS[shape]) s.mark.path.setAttribute("d", EMBLEMS[shape]);
    s.mark.svg.dataset.embleme = shape;
    s.mark.svg.style.display = art ? "none" : "";
    s.move.hidden = !p.move || !OVERLAY;
    write(s.move, p.move ?? "");
    s.seal.style.display = art && ale && !app.view.selfplay ? "" : "none";
    s.img.hidden = !art;
    if (!art) s.img.removeAttribute("src");
    else if (s.img.getAttribute("src") !== art) s.img.src = art;
    write(s.label, p.label); s.label.title = p.label;
    write(s.kind, KIND_FR[p.kind] ?? ""); s.kind.hidden = !p.kind;
    write(s.name, p.characterName ?? ""); s.name.title = p.characterName ?? "";
    s.fill.style.transform = `scaleX(${p.hp ?? 0})`;
    s.bar.classList.toggle("inconnu", p.hp === null);
    s.bar.setAttribute("aria-label", p.hp === null ? "Points de vie inconnus" : `Points de vie : ${pct(p.hp)}`);
    write(s.hp, app.view.selfplay && p.move ? p.move : p.hp === null ? "PV —" : `PV ${fmt(p.hp * 100)} %`);
    write(s.lives, p.lives === null ? "Vies —" : `Vies ${fmt(p.lives)}`);
    write(s.kills, p.kills === null ? "KO —" : `KO ${fmt(p.kills)}`);
    // « alive » absent : on n'affirme rien sur l'élimination.
    s.root.classList.toggle("elimine", p.alive === false);
    s.out.hidden = p.alive !== false;
    // Alerte d'inactivité : bordure et texte, sans animation ni annonce. Un éliminé n'est jamais en alerte.
    const alerted = p.idle?.active === true && p.alive !== false;
    s.avatar.classList.toggle("inactif", alerted);
    s.idle.hidden = !alerted;
    if (alerted) write(s.idleTime, p.idle.seconds === null ? "" : brief(p.idle.seconds));
    s.target.hidden = !p.target;
    s.owner.hidden = !p.owner;
  });
}

/* ───── État de l'application ───── */
const app = { view: ADAPTER.normalise({}), link: "connecting", lastOk: 0, pending: false };

/* Historique dérivé : recalculé seulement quand il change. L'évaluation n'entre ni dans
   la moyenne mobile ni dans le record. */
const HIST = { WINDOW: 50, points: [], sig: "", recent: [], mean: null, trained: 0, best: null, bestEp: null, evalMean: null, evals: 0, events: false, old: 0 };
/* « events » : la récompense hors guidage existe. Les anciens épisodes qui ne l'ont pas gardent
   leur total brut, sont marqués « old » et restent hors moyenne et record : ce n'est pas la même échelle. */
function updateHistory(history, mode, live) {
  // « unknown » : épisode coupé (fin de match, arrêt), ni résultat ni record.
  history = history.filter(e => e.result !== "unknown");
  const events = live || history.some(e => e.events !== null);
  let sum = 0, gain = 0, evals = 0, bare = 0;
  for (const e of history) { sum += e.reward ?? 0; gain += e.events ?? 0; if (e.training === false) evals++; if (e.events === null) bare++; }
  const last = history[history.length - 1];
  const sig = [mode, events, history.length, sum, gain, bare, evals, history[0]?.episode, last?.episode, last?.result].join("|");
  if (sig === HIST.sig) return false;
  const window = [];
  let running = 0;
  const points = [...history].sort((a, b) => a.episode - b.episode).map(e => {
    const old = events && e.events === null;
    const value = events && !old ? e.events : e.reward;
    if (!old && e.training !== false) {
      window.push(value); running += value;
      if (window.length > HIST.WINDOW) running -= window.shift();
    }
    return { e: e.episode, r: value, old, steps: e.steps, res: e.result, tr: e.training, m: !old && window.length ? running / window.length : null };
  });
  let best = null, bestEp = null, trained = 0;
  const evalRewards = [];
  for (const p of points) {
    if (p.old) continue;
    if (p.tr === false) { evalRewards.push(p.r); continue; }
    trained++;
    if (best === null || p.r > best) { best = p.r; bestEp = p.e; }
  }
  const lastEvals = evalRewards.slice(-HIST.WINDOW);
  Object.assign(HIST, {
    sig, points, best, bestEp, trained, recent: points.slice(-30), events, old: points.filter(p => p.old).length,
    mean: window.length ? running / window.length : null,
    evals: lastEvals.length,
    evalMean: lastEvals.length ? lastEvals.reduce((a, b) => a + b, 0) / lastEvals.length : null,
  });
  return true;
}

/* ───── Rendu : un seul requestAnimationFrame, seulement quand quelque chose change ───── */
const dirty = new Set();
let frame = 0;
function invalidate(...parts) {
  parts.forEach(p => dirty.add(p));
  if (!frame) frame = requestAnimationFrame(render);
}
function render() {
  frame = 0;
  const todo = new Set(dirty);
  dirty.clear();
  if (todo.has("link") || todo.has("state")) renderStatus();
  if (todo.has("state")) { renderFollowed(); renderStats(); renderRedo(); renderHealth(); renderExam(); renderDecision(); renderVision(); renderNetwork(); renderContributions(); renderScore(); renderControls(); renderGame(); }
  if (todo.has("state") || todo.has("players")) renderPlayers();
  if (todo.has("history")) { renderStats(); OVERLAY ? drawSpark() : (renderRecent(), drawChart()); }
  if (todo.has("chart") && !OVERLAY) { drawChart(); drawStability(); }
  if (todo.has("net") && !todo.has("state")) renderNetwork();
}

const STATUS_FR = { running: "En cours", paused: "En pause", waiting: "En attente", error: "Erreur" };
function renderStatus() {
  const v = app.view, online = app.link === "online";
  document.body.dataset.lien = app.link;
  const age = app.lastOk ? Math.max(0, Math.round((Date.now() - app.lastOk) / 1000)) : null;
  if (OVERLAY) {
    const alert = $("o-alerte");
    let msg = "";
    if (!online) msg = age === null ? "En attente du cerveau" : `Hors ligne · figé depuis ${fmt(age)} s`;
    else if (v.status && v.status !== "running") msg = STATUS_FR[v.status];
    alert.hidden = !msg;
    alert.textContent = msg;
    return;
  }
  $("t-lien").textContent = online ? "En ligne" : app.link === "offline" ? "Hors ligne" : "Connexion…";
  $("p-lien").dataset.ton = online ? "ok" : app.link === "offline" ? "ko" : "";
  const stale = age === null
    ? "Serveur injoignable. Aucune donnée reçue pour l'instant ; nouvelle tentative automatique."
    : `Hors ligne — valeurs figées, dernière réception il y a ${fmt(age)} s. Reconnexion automatique.`;
  if ($("figee").textContent !== stale) $("figee").textContent = stale;
  $("p-etat").dataset.ton = { running: "ok", paused: "pause", error: "ko" }[v.status] ?? "";
  $("t-etat").textContent = v.status ? STATUS_FR[v.status] : "En attente";
  $("p-nature").dataset.ton = v.training === false ? "pause" : v.training ? "ok" : "";
  $("t-nature").textContent = v.observe ? "Observation" : v.exam?.active ? "Mesure" : natureName(v.training) ?? "En attente";
  $("t-mode").textContent = v.modeLabel === "ligue" ? "Ligue ×4" : v.selfplay ? "Autojeu ×4" : v.mode === "live" ? "Live" : v.mode === "lab" ? "Laboratoire" : "En attente";
  const box = $("message");
  box.hidden = !v.message;
  box.dataset.ton = v.status === "error" ? "ko" : "";
  if (box.textContent !== (v.message ?? "")) box.textContent = v.message ?? "";
}

/* Ce que le total brut contient en plus des événements. La frappe dangereuse n'est dite que si le serveur la publie. */
const rawMix = rows => rows?.some(r => r.reward.parts.some(p => p.id === "danger")) ? "guidage, frappe dangereuse et malus" : "guidage et malus";

function renderStats() {
  const v = app.view, one = word(v.mode);
  // main.py --evaluate n'a pas d'apprenante : ses compteurs sont absents, pas « en attente ».
  const still = v.modeLabel === "evaluation" && v.updates === null && v.transitions === null;
  setGlyphs("episode", fmt(v.episode));
  setText("pas", v.step === null ? "en attente" : `${fmt(v.step)} pas au total`);
  // En observation, rien n'est compté pour Ale : un tiret plutôt qu'un zéro.
  const gain = v.observe ? null : HIST.events ? v.rewardEvents : v.reward;
  setText("recompenseTitre", HIST.events ? "Événements (dégâts, KO, bonus)" : "Récompense");
  const whose = v.mode === "live" && !v.observe ? " Ale 1" : "";
  setText("recompenseCourt", (HIST.events ? "Événements" : "Récompense") + whose);
  setText("recordCourt", "Record" + whose);
  setText("progression", "Progression" + whose);
  // Un bonus vaut 0,15 : deux décimales sous 10, sinon il s'afficherait 0,2.
  setGlyphs("recompense", fmt(gain, HIST.events && gain !== null && Math.abs(gain) < 10 ? 2 : 1));
  setText("recompenseNote", [v.observe ? "non compté en observation" : gain === null ? "en attente" : "cumul de l'épisode",
    HIST.events && v.reward !== null && !v.observe ? `total d'apprentissage brut, ${rawMix(v.metrics?.seats)} compris : ${fmt(v.reward, 1)}` : null].filter(Boolean).join(" · "));
  setGlyphs("moyenne", fmt(HIST.mean, 1));
  setText("fenetre", String(HIST.WINDOW));
  let trend = HIST.trained ? `entraînement, sur ${fmt(Math.min(HIST.trained, HIST.WINDOW))}` : "en attente";
  if (HIST.evals) trend = `éval. : ${fmt(HIST.evalMean, 1)} (sur ${fmt(HIST.evals)})`;
  setText("tendance", trend);
  setGlyphs("record", fmt(HIST.best, 1));
  setText("recordEp", HIST.best === null ? "en attente" : `${one.toLowerCase() === "ko" ? "KO" : one.toLowerCase()} n° ${fmt(HIST.bestEp)}`);
  setGlyphs("fps", fmt(v.fps));
  setText("vitesse", v.selfplay ? "total des quatre Ale" : v.mode === "lab" && v.speed !== null ? `vitesse ×${fmt(v.speed)}` : v.fps === null ? "en attente" : "décisions par seconde");
  setGlyphs("perte", fmt(v.loss, v.loss !== null && Math.abs(v.loss) >= 100 ? 0 : 3));
  setText("perteNote", still ? "évaluation, rien n'apprend" : v.updates ? "dernier lot appris" : `${fmt(v.transitions)} / 500 transitions`);
  setGlyphs("epsilon", fmt(v.epsilon, 3));
  setText("epsilonNote", v.epsilon === null ? "en attente" : `${pct(v.epsilon)} de hasard visé${v.modeLabel === "ligue" ? " · Ale 1 et 2" : ""}`);
  setGlyphs("rate", fmt(v.rate, 1));
  setText("rateNote", v.rate === null ? NA : v.selfplay && v.samples ? "par siège : " + v.samples.map(n => fmt(n)).join(" · ") : "apprentissage");
  setGlyphs("maj", fmt(v.updates));
  setText("majNote", still ? "évaluation, rien n'apprend" : v.updates === null ? NA : [v.updatesRate === null ? null : fmt(v.updatesRate, 1) + " / s", v.transitions === null ? null : fmt(v.transitions) + " transitions"].filter(Boolean).join(" · ") || "du réseau");
  for (const [key, value, digits] of [["fpsT", v.fps, 0], ["rateT", v.rate, 1], ["majT", v.updates, 0]]) {
    const none = still && key === "majT";
    setText(key, none ? "—" : value === null ? NA : fmt(value, digits));
    for (const el of all(key)) el.classList.toggle("absent", value === null && !none);
  }
}

/* Le recyclage concerne le cerveau qui apprend : couleurs neutres, aucun numéro d'Ale. */
const REDO = { seen: null, at: null, until: 0, timer: 0 };
const REDO_MS = 8000;
/* Une sauvegarde chargée apporte son propre dernier contrôle, qui n'est pas un événement. On exige donc
   un ReDo actif et une suite sans saut depuis la lecture précédente : compteur, contrôles et total. */
function recycledNow(before, now) {
  if (now?.enabled !== true || now.active !== true || before?.enabled !== true || !now.last || !(now.last.recycled > 0)) return false;
  if ([before.updates, now.updates, before.checks, now.checks, before.total, now.total].includes(null)) return false;
  const steps = now.updates - before.updates;
  return steps > 0 && steps <= (now.period ?? 1000) / 2
    && now.last.update > before.updates && now.last.update <= now.updates
    && now.checks === before.checks + 1 && now.total === before.total + now.last.recycled;
}
function renderRedo() {
  const r = app.view.redo;
  if (OVERLAY) {
    // Signal bref, uniquement si le recyclage vient d'avoir lieu sous nos yeux.
    if (app.link === "online" && r !== REDO.seen) {
      if (recycledNow(REDO.seen, r)) {
        REDO.at = r.last.update;
        REDO.until = Date.now() + REDO_MS;
        clearTimeout(REDO.timer);
        REDO.timer = setTimeout(() => invalidate("state"), REDO_MS + 50);
      }
      REDO.seen = r;
    }
    // Une sauvegarde chargée pendant le signal change le dernier contrôle : le signal s'arrête.
    const on = Date.now() < REDO.until && r?.enabled === true && r.last?.update === REDO.at;
    $("o-maj").classList.toggle("redo", on);
    setText("majTitre", on ? "Cerveau apprenant · ReDo" : "Global · mises à jour");
    if (on) setText("majT", count(r.last.recycled, "recyclé", "recyclés"));
    return;
  }
  $("bloc-redo").hidden = !r;
  if (!r) return;
  const off = r.enabled === false, sum = r.last?.recycled ?? null;
  const update = n => "mise à jour n° " + fmt(n);
  setText("redoEtat", off ? "désactivé au lancement" : r.active === false ? "suspendu, rien n'apprend en ce moment" : r.active ? "actif" : NA);
  setText("redoSeuil", r.threshold === null ? NA : "≤ " + r.threshold.toLocaleString("fr-FR", { maximumFractionDigits: 4 }) + " fois la moyenne de sa couche");
  setText("redoPeriode", r.period === null ? NA : `toutes les ${fmt(r.period)} mises à jour`);
  const left = r.next !== null && r.updates !== null ? Math.max(0, r.next - r.updates) : null;
  setText("redoProchain", off ? "aucun" : r.next === null ? NA : update(r.next) + (left === null ? "" : `, encore ${fmt(left)} à faire`));
  setText("redoDernier", r.last === null ? "aucun contrôle" : update(r.last.update) + (r.last.sample === null ? "" : `, sur ${fmt(r.last.sample)} situations`));
  setText("redoRecycles", r.last === null ? "—" : sum === null ? NA : count(sum, "neurone recyclé", "neurones recyclés"));
  setText("redoTotal", r.total === null ? NA : count(r.total, "recyclage", "recyclages") + (r.checks === null ? "" : ` en ${count(r.checks, "contrôle", "contrôles")}`));
  const body = $("redo-couches"), rows = r.last?.layers ?? [], key = JSON.stringify(rows);
  $("redo-table").hidden = !rows.length;
  if (body.dataset.key === key) return;
  body.dataset.key = key;
  body.replaceChildren(...rows.map((l, i) => {
    const row = make("tr", {}), head = make("th", { scope: "row", textContent: `Couche ${i + 1}` + (l.size === null ? "" : ` (${fmt(l.size)})`) });
    row.append(head, ...[l.before, l.recycled, l.after].map(n => make("td", { textContent: n === null ? "—" : fmt(n) })));
    return row;
  }));
}

/* ───── Stabilité, liaison, réglages : le cerveau qui apprend et le serveur, couleurs neutres ───── */
const ms = v => v === null ? "—" : fmt(v, v < 100 ? 1 : 0) + " ms";
const whole = v => v === null ? "—" : fmt(v);
const onOff = v => v === null ? "—" : v ? "activé" : "désactivé";
const spread = t => t.p50 === null && t.p95 === null && t.p99 === null && t.max === null ? "—"
  : `la moitié sous ${ms(t.p50)} · 95 % sous ${ms(t.p95)} · 99 % sous ${ms(t.p99)} · au pire ${ms(t.max)}`;
const note = (el, value) => { el.hidden = !value; write(el, value); };

function stabilityWait(s, v) {
  if (s === null) return "Pas de mesure de stabilité dans ce mode.";
  if (s.last) return s.last.agreement === null ? "Première génération mesurée. La comparaison d'une génération à l'autre commencera à la suivante." : "";
  if (v.observe || v.modeLabel === "evaluation") return "Rien n'apprend dans cette session : aucune génération à comparer.";
  if (s.ready === false) return "En attente des situations de référence. Elles sont tirées de la mémoire quand elle contient assez d'expériences, au moment d'une archive.";
  return s.ready ? "Situations de référence prêtes. En attente de la prochaine archive pour comparer." : "En attente de la première mesure.";
}

function drawStability() {
  const s = app.view.stability;
  if (OVERLAY || !s) return;
  const canvas = $("stab-courbe"), values = s.history.map(r => r.agreement).filter(x => x !== null);
  canvas.hidden = values.length < 2;
  // Plancher arrondi à la dizaine : la courbe reste lisible sans exagérer un écart d'un point.
  const low = Math.min(.9, Math.floor(Math.min(1, ...values) * 10) / 10);
  const text = canvas.hidden ? "La courbe apparaît à partir de deux comparaisons."
    : `Courbe des ${fmt(values.length)} dernières comparaisons, de ${pct(low)} en bas à 100 % en haut.`;
  setText("stabCourbe", text);
  canvas.setAttribute("aria-label", text + (values.length ? " Dernière valeur : " + pct(values[values.length - 1]) : ""));
  if (canvas.hidden) return;
  const p = prepare(canvas);
  if (!p) return;
  const { ctx, w, h } = p;
  const X = i => 4 + i / (values.length - 1) * (w - 8), Y = v => h - 5 - (v - low) / (1 - low) * (h - 10);
  ctx.beginPath();
  values.forEach((v, i) => i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)));
  ctx.strokeStyle = NEUTRE; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
  ctx.fillStyle = NEUTRE;
  ctx.fillRect(X(values.length - 1) - 3, Y(values[values.length - 1]) - 3, 6, 6);
}

function renderHealth() {
  if (OVERLAY) return;
  const v = app.view, s = v.stability, l = v.gameLink, w = v.saving, o = v.options;
  $("bloc-sante").hidden = s === undefined && l === undefined && !w && !o;
  if ($("bloc-sante").hidden) return;

  $("stab").hidden = s === undefined;
  if (s !== undefined) {
    const last = s?.last ?? null;
    note($("stab-attente"), stabilityWait(s, v));
    setText("stabAccord", pct(last?.agreement ?? null));
    $("stab-details").hidden = !s;
    setText("stabReference", pct(last?.reference ?? null));
    setText("stabMarge", last && last.margin !== null ? fmt(last.margin, 3) : "—");
    setText("stabEchantillon", s?.ready === false ? "pas encore réunies" : whole(s?.samples ?? null));
    setText("stabDerniere", [last && last.updates !== null ? "mise à jour n° " + fmt(last.updates) : null, last && last.episode !== null ? "épisode " + fmt(last.episode) : null].filter(Boolean).join(" · ") || "—");
    if (!s) { $("stab-courbe").hidden = true; setText("stabCourbe", ""); }
    else drawStability();
  }

  $("liaison").hidden = l === undefined;
  if (l !== undefined) {
    note($("liaison-attente"), l === null ? "La liaison avec le jeu n'est mesurée qu'en live." : "");
    $("liaison-details").hidden = $("liaison-temps").hidden = !l;
    if (l) {
      setText("lPaquets", whole(l.packets));
      setText("lReponses", whole(l.answered));
      setText("lRetard", whole(l.late));
      setText("lManquantes", whole(l.missing) + (l.holes === null ? "" : ` en ${count(l.holes, "trou", "trous")}`));
      setText("lSilences", whole(l.silences));
      setText("lInvalides", whole(l.invalid));
      setText("lMicro", whole(l.bridged));
      setText("lCoupures", whole(l.cuts));
      setText("lLatence", spread(l.latency));
      setText("lAttente", spread(l.wait));
      setText("lTravail", spread(l.learn));
    }
    setText("lNote", !l ? "" : [
      l.game === null ? null : `Le jeu attend au plus ${fmt(l.game)} ms.`,
      l.deadline === null ? null : `Une réponse prête après ${fmt(l.deadline)} ms ou plus n'est pas envoyée.`,
      "Une coupure courte garde la colonne et l'inactivité en cours, sans rien apprendre à travers le trou.",
      l.window === null ? null : `Les temps portent sur ${count(l.window, "réponse récente", "réponses récentes")}, les compteurs sur tout le lancement.`,
    ].filter(Boolean).join(" "));
  }

  $("sauvegarde").hidden = !w;
  if (w) {
    setText("sEtat", w.error !== null ? "le dernier essai a échoué" : w.active === null ? "—" : w.active ? "en cours" : "au repos");
    setText("sDuree", w.seconds === null ? "—" : seconds(w.seconds));
    setText("sAge", w.age === null ? "—" : seconds(w.age));
    setText("sErreur", w.error ?? "aucune");
  }

  $("reglages").hidden = !o;
  if (o) {
    setText("oDossier", o.folder ?? "—");
    setText("oLr", o.lr === null ? "—" : o.lr.toLocaleString("fr-FR", { maximumSignificantDigits: 3 }));
    setText("oMemoire", o.memory === null ? "—" : count(o.memory, "expérience", "expériences"));
    setText("oMiroir", onOff(o.mirror));
    setText("oApproche", onOff(o.approach));
    setText("oDanger", onOff(o.danger));
    setText("oRedo", onOff(o.redo));
    setText("oMesure", o.examEvery === null ? "—" : o.examEvery === 0 ? "jamais" : o.examEvery === 1 ? "après chaque match" : `tous les ${fmt(o.examEvery)} matchs`);
  }
}

/* ───── Mesures contre adversaires fixes ───── */
const hour = t => /T\d\d:\d\d/.test(t ?? "") ? "à " + t.slice(t.indexOf("T") + 1, t.indexOf("T") + 6) : null;
const winsText = r => r.wins === null ? pct(r.winRate) : fmt(r.wins) + (r.matches === null ? "" : ` sur ${fmt(r.matches)}`) + (r.winRate === null ? "" : ` (${pct(r.winRate)})`);
const examLine = r => [
  r.updates === null ? "mise à jour inconnue" : "mise à jour n° " + fmt(r.updates), hour(r.time),
  r.wins === null && r.winRate === null ? null : "victoires " + winsText(r),
  r.score === null ? null : "score " + pct(r.score),
  r.ko === null ? null : "bilan KO " + signed(r.ko, 1),
  r.complete === false ? "incomplète" : null,
].filter(Boolean).join(" · ");

function renderExam() {
  if (OVERLAY) return;
  const e = app.view.exam;
  $("mesure-bandeau").hidden = e?.active !== true;
  $("bloc-mesures").hidden = e === undefined;
  if (e === undefined) return;
  note($("mesure-attente"), e === null ? "Les mesures automatiques n'ont lieu qu'en autojeu ou en ligue." : "");
  $("mesure-details").hidden = !e;
  if (!e) return;
  const off = e.every === 0, stopped = !e.active && !off && app.view.training === false;
  $("mesure-pause").hidden = !e.active;
  setText("mEtat", e.active ? "mesure en cours, rien n'est appris" : off ? "désactivée au lancement" : stopped ? "suspendue" : e.active === false ? "en attente" : "—");
  setText("mProchaine", e.active ? "en ce moment" : off ? "aucune" : stopped ? "pas tant que l'entraînement est coupé"
    : e.next === null ? "—" : e.next > 0 ? "dans " + count(e.next, "match", "matchs") : "au prochain nouveau match");
  setText("mFrequence", e.every === null ? "—" : off ? "jamais" : e.every === 1 ? "après chaque match" : `tous les ${fmt(e.every)} matchs`);
  setText("mNombre", whole(e.count));
  const r = e.last;
  $("mesure-aucune").hidden = !!r;
  $("mesure-dernier").hidden = !r;
  if (r) {
    setText("mMaj", [r.updates === null ? null : "mise à jour n° " + fmt(r.updates), r.seen === null ? null : count(r.seen, "expérience vue", "expériences vues"), hour(r.time), r.complete === false ? "mesure incomplète" : null].filter(Boolean).join(" · ") || "—");
    setText("mMatchs", whole(r.matches));
    setText("mVictoires", winsText(r));
    setText("mPlace", r.placement === null ? "—" : fmt(r.placement, 2));
    setText("mScore", pct(r.score));
    setText("mKo", r.ko === null ? "—" : signed(r.ko, 1));
    setText("mFrappes", r.hits === null ? "—" : fmt(r.hits, 1));
    setText("mVerticale", pct(r.vertical));
    setText("mCoins", pct(r.corner));
    setText("mCoupures", whole(r.cuts));
    setText("mReference", r.reference === null ? "—" : r.reference.slice(0, 12));
  }
  rowsInto($("mesure-historique"), e.history.length ? e.history.slice(-6).reverse().map(examLine) : ["Aucune mesure dans l'historique."]);
}

function renderScore() {
  const v = app.view;
  const live = v.mode === "live", seated = v.players.length;
  const box = $(OVERLAY ? "o-vies" : "score");
  const record = matches => {
    const wins = matches.filter(m => m.result === "win").length;
    const losses = matches.filter(m => m.result === "loss").length;
    const others = matches.length - wins - losses;
    return `${fmt(wins)} – ${fmt(losses)}` + (others ? ` · ${fmt(others)} autre${others > 1 ? "s" : ""}` : "");
  };
  const parts = [];
  if (live || seated) {
    // Les vies globales ne servent que si le serveur ne détaille pas les joueurs.
    if (!seated && v.lives !== null) parts.push(["Vies Ale", fmt(v.lives)]);
    if (!seated && v.otherLives !== null) parts.push(["Vies adversaire", fmt(v.otherLives)]);
    if (v.matches.length) parts.push([v.selfplay ? "Ale 1 · V – D" : "Matchs V – D", record(v.matches)]);
    if (v.placement !== null) parts.push([v.selfplay ? "Place Ale 1" : "Place d'Ale", ordinal(v.placement) + (seated >= v.placement ? ` sur ${seated}` : "")]);
    if (!OVERLAY) {
      const evals = v.matches.filter(m => m.training === false);
      if (evals.length) parts.push(["dont évaluation", record(evals)]);
      const places = v.matches.filter(m => m.placement !== null).slice(-5);
      if (places.length) parts.push(["Dernières places", places.map(m => ordinal(m.placement) + (m.players ? "/" + m.players : "")).join(" · ")]);
    }
  }
  box.hidden = !parts.length;
  if (!parts.length) return;
  const key = JSON.stringify(parts);
  if (box._k === key) return;
  box._k = key;
  box.replaceChildren(...parts.map(([label, value]) => {
    const d = make("div", {});
    d.append(make("span", { textContent: label }), make("b", { textContent: value }));
    return d;
  }));
}

let qRows = [], qKey = null, outCells = [];
function renderDecision() {
  const v = app.view, names = v.actions, q = v.q;
  const n = names ? names.length : 0;
  const key = JSON.stringify(names);
  if (key !== qKey) {
    qKey = key;
    qRows = []; outCells = [];
    // La régie a la liste détaillée, l'overlay la liste compacte sur deux colonnes.
    const list = $("qlist"), out = $("sorties");
    list?.replaceChildren(); out?.replaceChildren();
    if (out) out.style.gridTemplateRows = `repeat(${Math.max(1, Math.ceil(n / 2))}, auto)`;
    for (let i = 0; i < n; i++) {
      const li = make("li", { className: "q" });
      const nom = make("span", { className: "nom", textContent: names[i], title: names[i] });
      const piste = make("span", { className: "piste" });
      const barre = make("span", { className: "barre" });
      const zero = make("span", { className: "zero" });
      const val = make("span", { className: "val" });
      piste.append(barre, zero);
      li.append(nom, piste, val);
      list?.append(li);
      qRows.push({ li, barre, zero, val });
      const cell = make("div", { className: "sortie" }), b = make("i", {});
      cell.append(b, make("span", { textContent: names[i] })); out?.append(cell);
      outCells.push({ el: cell, b });
    }
    if (!n) {
      list?.append(make("li", { className: "note", textContent: "Sorties : pas encore disponibles." }));
      out?.append(make("p", { textContent: "Sorties : pas encore disponibles" }));
    }
  }
  setText("nbActions", n ? `${n} sorties` : "Sorties");
  const known = q ? q.filter(x => x !== null) : [];
  const max = known.length ? Math.max(...known) : 0, min = known.length ? Math.min(...known) : 0;
  const lo = Math.min(0, min), hi = Math.max(0, max), span = hi - lo || 1;
  const best = known.length ? q.indexOf(max) : -1;
  const zero = (0 - lo) / span * 100;
  for (let i = 0; i < n; i++) {
    const val = q ? q[i] ?? null : null;
    const row = qRows[i];
    const a = val === null ? zero : (val - lo) / span * 100;
    row.barre.style.left = Math.min(zero, a) + "%";
    row.barre.style.width = Math.abs(a - zero) + "%";
    row.zero.style.left = zero + "%";
    row.val.textContent = fmt(val, 2);
    row.li.classList.toggle("choisie", i === v.action);
    row.li.classList.toggle("meilleur", i === best);
    if (i === v.action) row.li.setAttribute("aria-current", "true"); else row.li.removeAttribute("aria-current");
    row.li.classList.toggle("exploree", i === v.action && v.explored === true);
    // Overlay : échelle min→max pour que l'écart reste lisible à l'écran.
    outCells[i].b.style.width = (val === null ? 0 : 6 + 94 * (max === min ? .5 : (val - min) / (max - min))) + "%";
    outCells[i].el.classList.toggle("choisie", i === v.action);
    outCells[i].el.classList.toggle("exploree", i === v.action && v.explored === true);
  }

  const name = v.action === null ? null : names[v.action];
  for (const el of all("action")) {
    el.textContent = name ?? "En attente du cerveau";
    el.title = name ?? "";
    el.classList.toggle("attente", name === null);
  }
  const chosen = v.action === null || !q ? null : q[v.action] ?? null;
  const match = chosen === null ? "" : chosen >= max ? "max" : "autre";
  for (const el of all("accord")) {
    el.dataset.mode = v.explored === true ? "autre" : v.explored === false ? "max" : match;
    el.textContent = v.observe ? "Suggestion" : v.explored === true ? "Exploration" : v.explored === false ? "Réseau" : match === "max" ? (OVERLAY ? "= Q max" : "Meilleure valeur Q")
      : match === "autre" ? (OVERLAY ? "≠ Q max" : "Pas la meilleure valeur Q")
      : v.action === null ? "En attente" : "Q absent";
  }
  for (const el of all("nature")) {
    el.hidden = v.training === null;
    el.dataset.n = v.training === false ? "eval" : "train";
    const trial = v.evaluation && v.evaluation.done !== null && v.evaluation.target !== null ? ` ${v.evaluation.done}/${v.evaluation.target}` : "";
    el.textContent = v.observe ? "Observation" : v.exam?.active ? "Mesure" : v.modeLabel === "ligue" ? "Ligue ×4" : v.selfplay ? "Autojeu ×4" : v.training === false ? "Évaluation" + trial : natureName(v.training) ?? "";
  }
  document.body.classList.toggle("hors-max", match === "autre");
  setText("qChoisi", fmt(chosen, 2));
  // Un siège figé joue sans hasard, quel que soit l'epsilon des apprenantes.
  setText("epsCourt", v.action === null ? "—" : v.brain.frozen ? "0 % · figée" : pct(v.brain.epsilon ?? v.epsilon));
}

function renderVision() {
  const v = app.view;
  const img = $(OVERLAY ? "o-vision-img" : "vision-img");
  const empty = $(OVERLAY ? "o-vision-vide" : "vision-vide");
  img.hidden = v.vision === null;
  empty.hidden = v.vision !== null;
  if (v.vision === null) img.removeAttribute("src");
  else if (img.getAttribute("src") !== v.vision) img.src = v.vision;
}

/* Prépare un canvas net à la taille CSS courante. */
function prepare(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return null;
  const r = OVERLAY ? Math.max(1, overlayScale * devicePixelRatio) : Math.min(devicePixelRatio || 1, 2);
  const pw = Math.round(w * r), ph = Math.round(h * r);
  if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(r, 0, 0, r, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

const FONT = px => `700 ${px}px "Bahnschrift","Roboto Condensed","Nimbus Sans Narrow","DejaVu Sans Condensed",sans-serif`;

/* ───── Réseau : entrées, couches, rappel, contributions ─────
   La structure n'est reconstruite que si les noms ou les tailles changent ;
   à chaque état, seuls les canvas sont redessinés. */
const LAYER_HUES = ["#d6ff0a", "#ff4fd8", "#ffb020", "#9d8cff", "#35f0a0"];
const PER_CELL = OVERLAY ? 2 : 1;
const NA = "pas encore disponible";
const count = (n, one, many) => `${fmt(n)} ${n > 1 ? many : one}`;

const net = { key: null, groups: [], layers: [], flat: null };

function inputGroups(v) {
  if (v.inputGroups) return v.inputGroups;
  return v.inputs ? [["Groupes : " + NA, v.inputs.length]] : null;
}

function block(cls, title, hue) {
  const box = make("div", { className: cls });
  const head = make("p", { className: "r-tete" });
  if (hue) {
    const swatch = make("i", { className: "r-teinte" });
    swatch.style.background = hue;
    head.append(swatch);
  }
  const name = make("b", { textContent: title }), info = make("span", {});
  head.append(name, info);
  const canvas = make("canvas", {});
  canvas.setAttribute("role", "img");
  box.append(head, canvas);
  return { box, head, info, canvas };
}

function buildNetwork(v, root) {
  net.groups = [];
  net.layers = [];
  net.flat = null;
  const nodes = [];

  const groups = inputGroups(v);
  const band = make("div", { className: "r-entrees" });
  const title = make("p", { className: "r-tete" });
  title.append(make("b", { textContent: "Entrées" }), make("span", { textContent: groups ? "" : NA }));
  band.append(title);
  if (groups) {
    const wrap = make("div", { className: "r-groupes" });
    let start = 0;
    for (const [name, size] of groups) {
      const fig = make("figure", { className: "r-groupe" });
      fig.style.flexGrow = size;
      fig.style.flexBasis = Math.min(100, Math.max(OVERLAY ? 22 : 18, size / v.inputs.length * 100)) + "%";
      const canvas = make("canvas", {});
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", `Entrées ${name}, ${size} valeurs`);
      fig.append(make("figcaption", { textContent: `${name} · ${fmt(size)}` }), canvas);
      wrap.append(fig);
      net.groups.push({ canvas, start, size });
      start += size;
    }
    band.append(wrap);
  }
  nodes.push(band);

  if (v.layers) {
    v.layers.forEach((layer, i) => {
      const hue = LAYER_HUES[i % LAYER_HUES.length];
      let recall = null;
      if (layer.skip) {
        recall = block("r-rappel", `Rappel ${fmt(layer.skip)} → ${layer.name}`);
        recall.info.textContent = OVERLAY ? "entrées copiées, pas des neurones" : `copie des entrées 1 à ${fmt(layer.skip)} · ce ne sont pas des neurones`;
        recall.canvas.setAttribute("aria-label", recall.info.textContent);
        nodes.push(recall.box);
      }
      const b = block("r-couche", `${layer.name} · ${OVERLAY ? fmt(layer.size) : count(layer.size, "neurone", "neurones")}`, hue);
      b.box.style.setProperty("--teinte", hue);
      nodes.push(b.box);
      net.layers.push({ ...b, hue, recall });
    });
  } else {
    const b = block("r-couche", "Détail par couche : " + NA);
    nodes.push(b.box);
    net.flat = b;
  }
  root.replaceChildren(...nodes);
}

/* Valeurs signées : la position (dessus ou dessous du trait) dit le signe, la couleur le double. */
function drawSigned(canvas, values, from, size) {
  const p = prepare(canvas);
  if (!p) return;
  const { ctx, w, h } = p;
  const mid = h / 2, step = w / size, bw = Math.max(1, step - (step > 4 ? 1 : 0));
  ctx.fillStyle = "#0b0d13"; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#4a5367"; ctx.fillRect(0, mid - .5, w, 1);
  for (let i = 0; i < size; i++) {
    const x = i * step, value = values ? values[from + i] ?? null : null;
    if (value === null) { ctx.fillStyle = "#a7adbb"; ctx.fillRect(x + bw / 2 - 1, mid - 1, 2, 2); continue; }
    const len = Math.min(1, Math.abs(value)) * (mid - 1);
    if (!len) continue;
    ctx.fillStyle = value > 0 ? "#12d8ff" : "#ff5526";
    ctx.fillRect(x, value > 0 ? mid - Math.max(1, len) : mid, bw, Math.max(1, len));
  }
  canvas.dataset.barres = size;
}

/* cells[i] = { level: 0..1 ou null si inconnu, asleep: 0 aucun | 1 en partie | 2 tous, over } */
function drawGrid(canvas, cells, hue) {
  const width = canvas.clientWidth;
  if (!width) return;
  const n = cells.length;
  const cols = Math.min(n, OVERLAY ? 16 : width >= 560 ? 32 : width >= 250 ? 16 : 8);
  const rows = Math.ceil(n / cols);
  const cw = width / cols, ch = OVERLAY ? 17 : Math.min(cw, 20);
  const height = Math.round(rows * ch) + "px";
  if (canvas.style.height !== height) canvas.style.height = height;
  const p = prepare(canvas);
  if (!p) return;
  const { ctx } = p;
  const line = (x0, y0, x1, y1) => {
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
    ctx.strokeStyle = "#05060a"; ctx.lineWidth = 3.5; ctx.stroke();
    ctx.strokeStyle = "#e9e6da"; ctx.lineWidth = 1.4; ctx.stroke();
  };
  cells.forEach((cell, i) => {
    const x = (i % cols) * cw + 1, y = Math.floor(i / cols) * ch + 1;
    const bw = Math.max(1, cw - 2), bh = Math.max(1, ch - 2);
    ctx.fillStyle = "#222835"; ctx.fillRect(x, y, bw, bh);
    if (cell.level === null) {
      ctx.fillStyle = "#a7adbb"; ctx.fillRect(x + bw / 2 - 1.5, y + bh / 2 - 1.5, 3, 3);
    } else if (cell.level > 0) {
      ctx.globalAlpha = cell.level; ctx.fillStyle = hue; ctx.fillRect(x, y, bw, bh); ctx.globalAlpha = 1;
    }
    if (cell.asleep) {
      line(x + 2, y + bh - 2, x + bw - 2, y + 2);
      if (cell.asleep === 2) {
        line(x + 2, y + 2, x + bw - 2, y + bh - 2);
        ctx.strokeStyle = "#e9e6da"; ctx.lineWidth = 1; ctx.strokeRect(x + .5, y + .5, bw - 1, bh - 1);
      }
    }
    if (cell.over) {
      ctx.fillStyle = "#fff"; ctx.beginPath();
      ctx.moveTo(x + bw - 6, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + 6); ctx.fill();
    }
  });
  canvas.dataset.cases = n;
  canvas.dataset.dormantes = cells.filter(c => c.asleep === 2).length;
  canvas.dataset.partielles = cells.filter(c => c.asleep === 1).length;
}

/* Régie : une case par neurone. Overlay : une case pour deux, la plus forte des deux. */
function layerCells(layer) {
  return Array.from({ length: Math.ceil(layer.size / PER_CELL) }, (_, i) => {
    const from = i * PER_CELL, to = Math.min(layer.size, from + PER_CELL);
    let peak = null, asleep = 0;
    for (let k = from; k < to; k++) {
      const value = layer.values?.[k] ?? null;
      if (value !== null) peak = Math.max(peak ?? 0, Math.abs(value));
      if (layer.dormant?.[k] === true) asleep++;
    }
    const known = peak !== null && layer.scale !== null;
    return {
      level: known ? Math.min(1, peak / layer.scale) : null,
      over: known && peak > layer.scale * 1.000001,
      asleep: asleep === 0 ? 0 : asleep === to - from ? 2 : 1,
    };
  });
}

function renderNetwork() {
  const v = app.view;
  const root = $(OVERLAY ? "o-reseau" : "reseau");
  const key = JSON.stringify([inputGroups(v), v.layers?.map(l => [l.name, l.size, l.skip]) ?? null]);
  if (key !== net.key) { net.key = key; buildNetwork(v, root); }

  for (const g of net.groups) drawSigned(g.canvas, v.inputs, g.start, g.size);
  if (v.inputs) {
    const known = v.inputs.filter(x => x !== null).length, total = v.inputs.length;
    write(root.querySelector(".r-entrees .r-tete span"), known === total ? count(total, "valeur signée", "valeurs signées") : OVERLAY ? `${fmt(known)} reçues sur ${fmt(total)}` : `${fmt(known)} valeurs sur ${fmt(total)} reçues · le reste ${NA}`);
  }

  net.layers.forEach((ui, i) => {
    const layer = v.layers[i];
    if (ui.recall) drawSigned(ui.recall.canvas, v.inputs, 0, layer.skip);
    const known = layer.dormant && layer.dormant.every(d => d !== null);
    const asleep = known ? layer.dormant.filter(Boolean).length : null;
    const info = [asleep === null ? "très peu actifs : " + NA + (layer.note && !OVERLAY ? ` (${layer.note})` : "") : count(asleep, OVERLAY ? "peu actif" : "très peu actif", OVERLAY ? "peu actifs" : "très peu actifs") + (OVERLAY || !v.selfplay ? "" : " · cumul du rôle")];
    if (!layer.values) info.push("activations : " + NA);
    if (layer.scale === null) info.push("échelle : " + NA);
    else if (!OVERLAY) info.push("échelle de la couche " + fmt(layer.scale, 2));
    if (layer.skip === null && i > 0) info.push("rappel : " + NA);
    // Overlay : la place est comptée, les manques sont réunis en une seule mention.
    const missing = info.filter(x => x.endsWith(" : " + NA)).map(x => x.slice(0, -NA.length - 3));
    write(ui.info, OVERLAY && missing.length
      ? [...info.filter(x => !x.endsWith(" : " + NA)), `${missing.join(", ")} : ${NA}`].join(" · ")
      : info.join(" · "));
    drawGrid(ui.canvas, layerCells(layer), ui.hue);
    ui.canvas.setAttribute("aria-label", `${layer.name}, ${layer.size} neurones, ${info.join(", ")}`);
  });

  // Ancien format : activations à plat, sans échelle fournie, donc seulement actif ou inactif.
  if (net.flat) {
    const values = v.neurons;
    net.flat.canvas.hidden = !values;
    write(net.flat.info, values ? `${count(values.length, "activation", "activations")} à plat · actif ou inactif` : "aucune activation reçue");
    if (values) {
      drawGrid(net.flat.canvas, Array.from({ length: Math.ceil(values.length / PER_CELL) }, (_, i) => {
        const part = values.slice(i * PER_CELL, (i + 1) * PER_CELL).filter(x => x !== null);
        return { level: part.length ? (part.some(x => x !== 0) ? 1 : 0) : null, asleep: 0, over: false };
      }), "#a7adbb");
      net.flat.canvas.setAttribute("aria-label", net.flat.info.textContent);
    }
  }
}

/* Nom d'une source de contribution, à partir de ce que le serveur dit, sans rien deviner. */
function sourceName(item) {
  const i = item.index;
  if (/^(inputs?|entr[ée]es?)$/i.test(item.source) && i !== null) {
    let start = 0;
    for (const [name, size] of app.view.inputGroups ?? []) {
      if (i >= start && i < start + size) return `${name} #${i - start}`;
      start += size;
    }
  }
  return i === null ? item.source : `${item.source} #${i}`;
}

const contribRows = [];
function renderContributions() {
  const v = app.view, c = v.contributions;
  const box = $(OVERLAY ? "o-contrib" : "contrib");
  const max = OVERLAY ? 4 : 12;
  if (!box._title) {
    box._title = make("p", { className: "r-tete" });
    box._title.append(make("b", {}), make("span", {}));
    box.append(box._title);
    for (let i = 0; i < max; i++) {
      const row = make("div", { className: "c-ligne", hidden: true });
      const name = make("span", { className: "c-nom" }), track = make("span", { className: "c-piste" });
      const bar = make("i", {}), val = make("span", { className: "c-val" });
      track.append(bar);
      row.append(name, track, val);
      box.append(row);
      contribRows.push({ row, name, bar, val });
    }
  }
  const items = c ? [...c.items].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)) : [];
  const shown = items.slice(0, max);
  // Overlay : rien si le serveur n'envoie rien. Régie : le manque est dit.
  if (OVERLAY) box.hidden = !shown.length;
  const [title, note] = box._title.children;
  const target = c === null ? null : typeof c.action === "string" ? c.action : c.action === null ? null : v.actions?.[c.action] ?? null;
  write(title, target ? `Contributions vers « ${target} »` : "Contributions vers l'action choisie");
  const advantage = c && c.total !== null ? `avantage sur la moyenne des Q : ${c.total < 0 ? "−" : "+"}${fmt(Math.abs(c.total), 3)} · ` : "";
  write(note, !c ? NA : !shown.length ? "aucune" : OVERLAY ? "" : `${advantage}${shown.length < items.length ? `${shown.length} plus fortes sur ${items.length} · ` : ""}barres relatives à la plus forte · à gauche −, à droite +`);
  const peak = shown.length ? Math.abs(shown[0].value) || 1 : 1;
  contribRows.forEach((r, i) => {
    const item = shown[i];
    r.row.hidden = !item;
    if (!item) return;
    const sign = item.value > 0 ? "+" : item.value < 0 ? "−" : "";
    write(r.name, sourceName(item));
    write(r.val, sign + fmt(Math.abs(item.value), 3));
    r.row.dataset.signe = sign === "−" ? "moins" : "plus";
    r.bar.style.width = Math.abs(item.value) / peak * 50 + "%";
  });
}

/* Pourquoi l'évaluation ne peut pas être lancée ou arrêtée ; "" si elle le peut. */
function evalBlock(v) {
  if (app.link !== "online") return "serveur hors ligne";
  if (v.exam?.active) return "mesure en cours";
  if (!v.evalKnown || v.evaluables === null) return "le serveur ne propose pas encore l'évaluation";
  if (v.observe) return "observation seule";
  if (v.selfplay) return "réservée au Versus contre CPU, pas à l'autojeu ni à la ligue";
  if (v.mode !== "live") return "réservée au mode live";
  return "";
}

const rowsInto = (box, lines) => {
  const key = JSON.stringify(lines);
  if (box._k === key) return;
  box._k = key;
  box.replaceChildren(...lines.map(line => make("li", { textContent: line })));
};

let evalKey = null;
function renderModes() {
  const v = app.view;
  const current = v.modeLabel === "ligue" || v.league ? "league" : v.selfplay ? "selfplay" : v.observe ? "observe" : v.mode;
  for (const b of document.querySelectorAll("[data-repere]")) b.setAttribute("aria-pressed", String(b.dataset.repere === current));
  setText("evalEtat", v.observe ? "sans objet en observation" : v.training === false ? "en cours · sans apprentissage" : v.training ? "non · l'agent apprend" : NA);

  const trial = v.evaluation;
  setText("evaluation", !v.evalKnown ? NA : !trial ? "aucune en cours"
    : [trial.model ?? "modèle " + NA, trial.label, trial.done === null || trial.target === null ? null : `${trial.done} / ${trial.target} matchs comptés`, trial.waiting ? "en attente d'un nouveau match" : null, trial.reason].filter(Boolean).join(" · "));
  rowsInto($("eval-resultats"), v.evaluations === null ? ["Résultats d'évaluation : " + NA] : !v.evaluations.length ? ["Aucun résultat enregistré pour l'instant."]
    : v.evaluations.map(r => [r.model ?? "modèle inconnu", r.label,
      r.wins === null || r.matches === null ? null : `${r.wins} victoire${r.wins > 1 ? "s" : ""} sur ${r.matches}`,
      r.score === null ? null : "score " + fmt(r.score, 2), r.ko === null ? null : "bilan KO " + fmt(r.ko, 1),
      r.complete === false ? "incomplète" : null].filter(Boolean).join(" · ")));

  setText("ligue", !v.leagueKnown ? NA : v.league ? (v.league.match === null ? "active" : `match ${fmt(v.league.match)}`) : "inactive (se lance avec main.py --league)");
  rowsInto($("ligue-sieges"), v.league ? v.league.seats.map(x => [x.index === null ? null : "Ale " + (x.index + 1), x.role, x.model, x.fallback].filter(Boolean).join(" · ")) : []);

  const select = $("eval-modele");
  const key = JSON.stringify(v.evaluables);
  if (key !== evalKey) {
    evalKey = key;
    const keep = select.value;
    const names = v.evaluables ?? [];
    select.replaceChildren(...(names.length ? names.map(c => make("option", { value: c, textContent: c })) : [make("option", { value: "", textContent: "Aucun modèle" })]));
    if (names.includes(keep)) select.value = keep;
  }
  const block = evalBlock(v), running = !!trial, frozen = v.modeLabel === "evaluation";
  const noStart = block || (running ? "une évaluation est déjà en cours" : !v.evaluables?.length ? "aucun modèle à évaluer" : "");
  const noStop = block || (running ? "" : "aucune évaluation en cours");
  for (const id of ["eval-modele", "eval-matchs", "eval-label", "eval-lancer"]) $(id).disabled = app.pending || noStart !== "";
  $("eval-arreter").disabled = app.pending || noStop !== "";
  $("eval-lancer").title = noStart && "Indisponible : " + noStart;
  $("eval-arreter").title = noStop && "Indisponible : " + noStop;
  write($("eval-raison"), block ? "Évaluation indisponible : " + block + "." : running ? "Lancement indisponible : une évaluation est déjà en cours."
    : noStart ? "Lancement indisponible : " + noStart + "." : frozen ? "Poids figés par ce processus." : "Arrêt indisponible : aucune évaluation en cours.");
}

/* ───── Courbe d'apprentissage ───── */
let cursor = null, geometry = null;
function niceStep(span, count) {
  const raw = span / count, pow = 10 ** Math.floor(Math.log10(raw));
  const k = raw / pow;
  return (k <= 1 ? 1 : k <= 2 ? 2 : k <= 5 ? 5 : 10) * pow;
}
const SYMBOL = { win: "▲", loss: "▼", timeout: "■", unknown: "?" };
function renderRecent() {
  const mode = app.view.mode;
  setText("recentTitre", mode === "live" ? "Derniers KO" : mode === "lab" ? "Dernières interceptions" : "Derniers épisodes");
  $("recents").replaceChildren(...HIST.recent.map(p => {
    const label = `${word(mode)} ${fmt(p.e)} : ${resultName(mode, p.res)}${p.tr === false ? " (évaluation)" : ""}`;
    const li = make("li", { title: label });
    li.dataset.r = p.res;
    li.dataset.t = p.tr === false ? "eval" : "train";
    li.append(make("span", { textContent: SYMBOL[p.res], ariaHidden: "true" }), make("span", { className: "sr", textContent: label }));
    return li;
  }));
}

function drawChart() {
  const pts = HIST.points, mode = app.view.mode;
  const series = HIST.events ? "événements" : "récompense";
  const note = $("courbe-note");
  note.hidden = !HIST.events;
  write(note, "Courbe, moyenne et record : événements (dégâts, KO, bonus), sans le guidage ni le malus d'inactivité."
    + (HIST.old ? ` ${fmt(HIST.old)} ancien${HIST.old > 1 ? "s" : ""} épisode${HIST.old > 1 ? "s" : ""} sans cette mesure : croix grises (total brut, autre échelle), hors moyenne et record.` : ""));
  $("leg-vieux").hidden = !HIST.old;
  $("courbe-vide").hidden = pts.length > 0;
  const canvas = $("courbe");
  const p = prepare(canvas);
  geometry = null;
  if (!p || !pts.length) { $("lecture").textContent = ""; return; }
  const { ctx, w, h } = p;
  const L = 54, R = 10, T = 8, B = 36;
  let lo = Infinity, hi = -Infinity;
  for (const pt of pts) { lo = Math.min(lo, pt.r, pt.m ?? pt.r); hi = Math.max(hi, pt.r, pt.m ?? pt.r); }
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const step = niceStep(hi - lo, Math.max(2, Math.floor((h - T - B) / 48)));
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
  const e0 = pts[0].e, e1 = pts[pts.length - 1].e;
  const X = e => e1 === e0 ? (L + w - R) / 2 : L + (e - e0) / (e1 - e0) * (w - L - R);
  const Y = r => T + (hi - r) / (hi - lo) * (h - T - B);
  geometry = { X };

  ctx.font = FONT(12.5);
  ctx.lineWidth = 1;
  ctx.textBaseline = "middle"; ctx.textAlign = "right";
  const digits = step >= 1 ? 0 : step >= .1 ? 1 : 2;
  for (let i = 0; i <= Math.min(40, Math.round((hi - lo) / step)); i++) {
    const t = lo + i * step;
    ctx.strokeStyle = Math.abs(t) < step / 2 ? "#6d768a" : "#2a3040";
    ctx.beginPath(); ctx.moveTo(L, Math.round(Y(t)) + .5); ctx.lineTo(w - R, Math.round(Y(t)) + .5); ctx.stroke();
    ctx.fillStyle = "#a7adbb"; ctx.fillText(fmt(t, digits), L - 8, Y(t), L - 8);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  const xs = Math.max(1, niceStep(Math.max(1, e1 - e0), Math.max(2, Math.floor((w - L - R) / 90))));
  for (let e = Math.ceil(e0 / xs) * xs; e <= e1; e += xs) ctx.fillText(fmt(e), Math.min(X(e), w - R - 18), h - B + 7);
  ctx.textAlign = "right"; ctx.fillText(word(mode).toUpperCase(), w - R, h - 14);
  ctx.textAlign = "left"; ctx.fillText(series.toUpperCase(), 0, h - 14);

  // Récompense brute : enveloppe min/max par colonne de pixels, entraînement et évaluation à part.
  const columns = keep => {
    const cols = new Map();
    for (const pt of pts) {
      if (!keep(pt)) continue;
      const k = Math.round(X(pt.e)), c = cols.get(k);
      if (c) { c.lo = Math.min(c.lo, pt.r); c.hi = Math.max(c.hi, pt.r); c.r = pt.r; }
      else cols.set(k, { lo: pt.r, hi: pt.r, r: pt.r });
    }
    return cols;
  };
  const train = columns(pt => pt.tr !== false && !pt.old);
  const dense = train.size > (w - L - R) / 5;
  ctx.globalAlpha = .5; ctx.strokeStyle = ctx.fillStyle = "#12d8ff"; ctx.lineWidth = dense ? 1.5 : 1;
  ctx.beginPath();
  let first = true;
  for (const [x, c] of train) {
    if (dense) { ctx.moveTo(x, Y(c.hi)); ctx.lineTo(x, Y(c.lo) + 1); }
    else if (first) ctx.moveTo(x, Y(c.r)); else ctx.lineTo(x, Y(c.r));
    first = false;
  }
  ctx.stroke();
  if (!dense) { ctx.globalAlpha = .9; for (const [x, c] of train) ctx.fillRect(x - 2, Y(c.r) - 2, 4, 4); }
  ctx.globalAlpha = 1;

  ctx.strokeStyle = "#d6ff0a"; ctx.lineWidth = 3; ctx.lineJoin = "round";
  ctx.beginPath();
  let pen = false;
  for (const pt of pts) {
    if (pt.m === null) continue;
    if (pen) ctx.lineTo(X(pt.e), Y(pt.m)); else ctx.moveTo(X(pt.e), Y(pt.m));
    pen = true;
  }
  ctx.stroke();

  // Évaluation : losanges creux, par-dessus.
  ctx.strokeStyle = "#f4f0e4"; ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (const [x, c] of columns(pt => pt.tr === false && !pt.old)) {
    for (const y of c.lo === c.hi ? [Y(c.lo)] : [Y(c.lo), Y(c.hi)]) {
      ctx.moveTo(x, y - 4.5); ctx.lineTo(x + 4.5, y); ctx.lineTo(x, y + 4.5); ctx.lineTo(x - 4.5, y); ctx.lineTo(x, y - 4.5);
    }
  }
  ctx.stroke();

  // Anciens épisodes : des croix, la forme les distingue autant que la couleur.
  ctx.strokeStyle = "#a7adbb";
  ctx.beginPath();
  for (const [x, c] of columns(pt => pt.old)) {
    for (const y of c.lo === c.hi ? [Y(c.lo)] : [Y(c.lo), Y(c.hi)]) {
      ctx.moveTo(x - 3.5, y - 3.5); ctx.lineTo(x + 3.5, y + 3.5); ctx.moveTo(x + 3.5, y - 3.5); ctx.lineTo(x - 3.5, y + 3.5);
    }
  }
  ctx.stroke();

  const i = cursor === null ? pts.length - 1 : Math.min(cursor, pts.length - 1);
  const pt = pts[i];
  if (cursor !== null) {
    ctx.strokeStyle = "#f4f0e4"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(pt.e), T); ctx.lineTo(X(pt.e), h - B); ctx.stroke();
  }
  for (const [y, color] of [[pt.r, pt.old ? "#a7adbb" : pt.tr === false ? "#f4f0e4" : "#12d8ff"], [pt.m, "#d6ff0a"]]) {
    if (y === null) continue;
    ctx.fillStyle = color; ctx.strokeStyle = "#090b10"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.rect(X(pt.e) - 4.5, Y(y) - 4.5, 9, 9); ctx.fill(); ctx.stroke();
  }
  const read = [
    `${cursor === null ? "Dernier · " : ""}${word(mode)} ${fmt(pt.e)}`,
    resultName(mode, pt.res),
    pt.old ? `ancien épisode, total brut ${fmt(pt.r, 1)} (autre échelle)` : `${series} ${fmt(pt.r, 1)}`,
    pt.steps === null ? null : `${fmt(pt.steps)} pas`,
    pt.tr === null ? null : natureName(pt.tr).toLowerCase(),
    pt.m === null ? null : `moyenne mobile ${fmt(pt.m, 1)}`,
  ].filter(Boolean).join(" · ");
  $("lecture").textContent = read;
  canvas.setAttribute("aria-label", `Courbe d'apprentissage, ${fmt(pts.length)} épisodes. ${read}. Flèches gauche et droite pour parcourir.`);
}

function drawSpark() {
  const p = prepare($("o-courbe"));
  if (!p) return;
  const { ctx, w, h } = p;
  const pts = HIST.points.filter(pt => pt.m !== null);
  if (pts.length < 2) {
    ctx.fillStyle = "#a7adbb"; ctx.font = FONT(22); ctx.textBaseline = "middle";
    ctx.fillText("EN ATTENTE", 0, h / 2);
    return;
  }
  let lo = Infinity, hi = -Infinity;
  for (const pt of pts) { lo = Math.min(lo, pt.m); hi = Math.max(hi, pt.m); }
  const every = Math.max(1, Math.floor(pts.length / w));
  const X = i => i / (pts.length - 1) * (w - 10) + 2;
  const Y = v => h - 6 - (v - lo) / (hi - lo || 1) * (h - 12);
  ctx.beginPath();
  ctx.moveTo(X(0), Y(pts[0].m));
  for (let i = every; i < pts.length; i += every) ctx.lineTo(X(i), Y(pts[i].m));
  const end = pts[pts.length - 1].m;
  ctx.lineTo(X(pts.length - 1), Y(end));
  ctx.strokeStyle = document.body.style.getPropertyValue("--ale1") || NEUTRE; ctx.lineWidth = 5; ctx.lineJoin = "round"; ctx.stroke();
  ctx.fillStyle = "#f4f0e4";
  ctx.fillRect(X(pts.length - 1) - 6, Y(end) - 6, 12, 12);
}

/* ───── Jeu et récompense : cartes en régie, bandeau sur l'overlay ─────
   La structure n'est reconstruite que si les places ou les noms de parts changent. */
const NM = "pas encore mesuré";
const known = (v, format, none = NM) => v === null ? none : format(v);
const seconds = v => v < 100 ? fmt(v, 1) + " s" : v < 3600 ? `${fmt(Math.floor(v / 60))} min ${String(Math.floor(v % 60)).padStart(2, "0")} s` : `${fmt(Math.floor(v / 3600))} h ${String(Math.floor(v % 3600 / 60)).padStart(2, "0")} min`;
/* Overlay : la place est comptée, une seule unité et moins de décimales à partir de 100. */
const brief = v => v < 100 ? fmt(v, 1) + " s" : v < 3600 ? fmt(Math.floor(v / 60)) + " min" : fmt(Math.floor(v / 3600)) + " h";
const compact = v => fmt(v, Math.abs(v) < 100 ? 1 : 0);
const speed = v => fmt(v, 1) + " px/image";
const speedShort = v => compact(v) + " px/im";
/* Signe écrit, jamais porté par la couleur seule. */
const signed = (v, d = 2) => { const t = fmt(Math.abs(v), d); return (t === fmt(0, d) ? fmt(0, 2) : (v > 0 ? "+" : "−") + t); };
const signedShort = v => signed(v, Math.abs(v) < 100 ? 2 : 0);
const hitsText = (n, rate) => n === null ? NM : `${fmt(n)} · ${rate === null ? "— " : fmt(rate, 1)} / min`;
/* Valeurs courantes : non publiées pour l'agrégat d'évaluation ni entre deux matchs, d'où le tiret. */
const sinceText = (hits, none, time = seconds) => hits.since !== null ? "il y a " + time(hits.since) : hits.never ? none : "—";
const blockText = (current, time = seconds) => current === null ? "—" : current >= ADAPTER.config.blockSeconds ? time(current) : "aucun";
/* Un pas de malus vaut 0,001 : trois décimales tant que le cumul reste sous 0,1. */
const fine = format => v => Math.abs(v) < .1 ? signed(v, 3) : format(v);
const partFormat = (part, format) => part.id === "inactivite" ? fine(format) : format;
/* « idle » absent ou null : tiret. */
const idling = format => r => r.idle ? format(r.idle) : "—";
const idleNow = i => i.current === null ? "—" : i.current === 0 ? "aucune" : seconds(i.current) + (i.active ? " · pénalisée" : "");

/* [libellé, valeur] ; une chaîne seule est un titre de groupe. */
const GAME_ROWS = [
  "Frappes",
  ["Frappes réussies (toutes directions)", r => hitsText(r.hits.count, r.hits.perMinute)],
  ["Frappes offensives (bonus +0,15)", r => hitsText(r.hits.offensive, r.hits.offensivePerMinute)],
  ["Depuis la dernière frappe (jeu actif)", r => sinceText(r.hits, "aucune frappe")],
  "Placement",
  ["Temps dans les coins", r => known(r.corner.share, s => `${known(r.corner.seconds, seconds, "—")} · ${pct(s)}`)],
  ["Balle verticale", r => known(r.vertical.share, s => `${known(r.vertical.seconds, seconds, "—")} · ${pct(s)}`)],
  ["Blocages verticaux (au moins 1 s)", r => known(r.vertical.count, fmt)],
  ["Blocage en cours", r => blockText(r.vertical.current)],
  ["Plus long blocage vertical", r => known(r.vertical.longest, seconds)],
  "Inactivité",
  ["Temps inactif dans un coin", idling(i => known(i.share, s => `${known(i.seconds, seconds, "—")} · ${pct(s)}`))],
  ["Plus longue inactivité", idling(i => known(i.longest, seconds))],
  ["Malus d'inactivité cumulé", idling(i => known(i.malus, fine(signed)))],
  ["Inactivité en cours", idling(idleNow)],
  "Balle",
  ["Distance moyenne à la balle (directe)", r => known(r.distance, pct)],
  ["Écart horizontal moyen (celui du guidage)", r => known(r.distanceX, pct)],
  ["Vitesse moyenne de la balle", r => known(r.ball.mean, speed)],
  ["Vitesse maximale de la balle", r => known(r.ball.max, speed)],
];

function gameCard(card) {
  const table = make("table", { className: "carte" + (card.aggregate ? " cumul" : "") });
  table.dataset.carte = card.id;
  const caption = make("caption", {});
  const title = make("b", {}), sub = make("span", {}), active = make("span", {});
  caption.append(title, sub, active);
  const cols = make("colgroup", {});
  cols.append(make("col", { className: "c-lib" }), make("col", {}));
  const body = make("tbody", {});
  const line = (label, cls) => {
    const tr = make("tr", { className: cls ?? "" });
    const th = make("th", { scope: "row", textContent: label }), td = make("td", {});
    tr.append(th, td);
    body.append(tr);
    return td;
  };
  const group = label => {
    const tr = make("tr", { className: "groupe-t" });
    tr.append(make("th", { colSpan: 2, textContent: label }));
    body.append(tr);
  };
  group("Récompense");
  const events = line("Événements (dégâts, KO, bonus)", "evenements");
  const parts = card.row.reward.parts.map(p => {
    const td = line(p.label, "part");
    const track = make("span", { className: "r-piste", ariaHidden: "true" }), bar = make("i", {}), val = make("span", { className: "r-val" });
    track.append(bar);
    const holder = make("div", {});
    holder.append(track, val);
    td.append(holder);
    return { td, bar, val };
  });
  const total = line(`Total d'apprentissage brut, ${rawMix([card.row])} compris`, "brut");
  const cells = [];
  for (const spec of GAME_ROWS) {
    if (typeof spec === "string") group(spec);
    else cells.push([line(spec[0]), spec[1]]);
  }
  table.append(caption, cols, body);
  return { table, title, sub, active, events, parts, total, cells };
}

let gameKey = "", gameCards = [];
function renderGame() {
  if (OVERLAY) { renderGameOverlay(); return; }
  const v = app.view, m = v.metrics;
  const origin = $("origine"), o = v.origin;
  origin.hidden = !o;
  if (o) write(origin, [
    !o.source ? "Départ : aucune source de poids indiquée" : o.source.startsWith("live-v3.1/") ? "Départ : poids V3.1" : "Départ : poids V3",
    o.source ? "source " + o.source : null,
    o.digest ? "empreinte " + o.digest.slice(0, 12) : null,
    o.seen === null ? null : `${fmt(o.seen)} expériences vues par la source`,
    o.exploration === null ? null : "exploration de départ " + pct(o.exploration),
  ].filter(Boolean).join(" · "));

  $("bloc-jeu").hidden = !m;
  if (!m) return;
  const cards = m.seats.map(row => ({ id: "place-" + row.seat, row, aggregate: false }));
  const total = v.evaluation?.metrics;
  if (total) cards.push({ id: "cumul", row: total, aggregate: true });
  write($("jeu-portee"), "Portée : " + (m.scope === "evaluation" ? "Évaluation" : m.scope === "match" ? "Match" : m.scope === "mesure" ? "Mesure contre adversaires fixes" : "—"));
  $("jeu-danger").hidden = !m.seats.some(r => r.reward.parts.some(p => p.id === "danger"));

  const key = JSON.stringify(cards.map(c => [c.id, c.row.reward.parts.map(p => [p.id, p.label])]));
  if (key !== gameKey) {
    gameCards = cards.map(gameCard);
    gameKey = key;
    $("jeu-cartes").replaceChildren(...gameCards.map(c => c.table));
  }
  const scale = Math.max(0, ...cards.flatMap(c => c.row.reward.parts.map(p => Math.abs(p.value ?? 0))));
  write($("jeu-echelle"), scale ? `Barres : une seule échelle pour toutes les cartes, zéro au milieu, bord = ±${fmt(scale, 2)}.` : "");
  cards.forEach((card, i) => {
    const ui = gameCards[i], row = card.row;
    const shown = !card.aggregate && row.seat === followed(v).seat;
    ui.table.classList.toggle("suivie", shown);
    if (!card.aggregate) ui.table.style.setProperty("--j", seatColor(v, row.seat));
    write(ui.title, card.aggregate ? "Évaluation · matchs comptés" : row.label + (shown ? " · à l'écran" : ""));
    write(ui.sub, [card.aggregate ? null : row.role, row.model].filter(Boolean).join(" · "));
    write(ui.active, "Jeu actif : " + known(row.seconds, seconds));
    write(ui.events, known(row.reward.events, v => signed(v)));
    write(ui.total, known(row.reward.total, v => signed(v)));
    row.reward.parts.forEach((p, k) => {
      const part = ui.parts[k];
      write(part.val, known(p.value, partFormat(p, v => signed(v))));
      part.td.dataset.signe = p.value < 0 ? "moins" : "plus";
      part.bar.style.width = (p.value === null || !scale ? 0 : Math.abs(p.value) / scale * 50) + "%";
    });
    for (const [td, get] of ui.cells) write(td, get(row));
  });
}

function renderGameOverlay() {
  const v = app.view, m = v.metrics, box = $("o-jeu");
  box.hidden = !m;
  if (!m) return;
  // Sans cerveau publié, le bandeau garde la dernière Ale suivie, sous son propre nom.
  const row = m.seats.find(r => r.seat === (v.seat ?? lastSeat)) ?? m.seats[0], color = seatColor(v, row.seat);
  box.style.setProperty("--suivi", color);
  box.style.setProperty("--suivi-encre", inkOn(color));
  const dash = "—";
  setText("jeuNom", row.label);
  // Les valeurs courantes n'existent qu'en direct : sans elles, le match est terminé.
  setText("jeuTitre", m.scope === "mesure" || v.exam?.active ? "mesure" : m.scope === "evaluation" ? "évaluation" : row.vertical.current === null ? "dernier match" : "match");
  setText("jCoins", pct(row.corner.share));
  setText("jVerticale", pct(row.vertical.share));
  setText("jBlocage", blockText(row.vertical.current, brief));
  setText("jInactivite", row.idle ? `${pct(row.idle.share)} · ${known(row.idle.longest, brief, dash)}` : dash);
  setText("jFrappes", known(row.hits.perMinute, compact, dash));
  setText("jOffensives", known(row.hits.offensivePerMinute, compact, dash));
  setText("jDepuis", sinceText(row.hits, "aucune", brief));
  setText("jDistance", pct(row.distance));
  setText("jEcart", pct(row.distanceX));
  setText("jVitesse", known(row.ball.mean, speedShort, dash));
  setText("jVitesseMax", known(row.ball.max, speedShort, dash));
  setText("jEvenements", known(row.reward.events, signedShort, dash));
  setText("jTotal", known(row.reward.total, signedShort, dash));
  // Sept cases pour les parts connues, une huitième pour les autres : le bandeau garde sa taille.
  const parts = row.reward.parts.filter(p => p.known), others = row.reward.parts.filter(p => !p.known);
  // Huit parts connues et des inconnues : la frappe dangereuse rejoint les autres, pour qu'aucune somme ne disparaisse.
  if (others.length && parts.length >= 8) others.unshift(...parts.splice(parts.findIndex(p => p.id === "danger"), 1));
  if (others.length) parts.push({
    short: others.length === 1 ? others[0].short : `Autres (${others.length})`,
    value: others.every(p => p.value === null) ? null : others.reduce((a, p) => a + (p.value ?? 0), 0),
  });
  [...$("o-parts").children].forEach((slot, i) => {
    const p = parts[i];
    slot.hidden = !p;
    if (!p) return;
    write(slot.firstElementChild, p.short);
    write(slot.lastElementChild, known(p.value, partFormat(p, signedShort), dash));
  });
}

/* ───── Commandes ───── */
let epsDirty = false, ckptKey = null;
function renderControls() {
  if (OVERLAY) return;
  renderModes();
  const v = app.view;
  const usable = app.link === "online" && !app.pending;

  const select = $("ckpt");
  const key = JSON.stringify(v.checkpoints);
  if (key !== ckptKey) {
    ckptKey = key;
    const keep = select.value;
    select.replaceChildren(...(v.checkpoints.length
      ? v.checkpoints.map(c => make("option", { value: c, textContent: c }))
      : [make("option", { value: "", textContent: "Aucune sauvegarde" })]));
    select.value = v.checkpoints.includes(keep) ? keep : (v.checkpoints[v.checkpoints.length - 1] ?? "");
  }
  select.disabled = !v.checkpoints.length;

  $("g-siege").hidden = !v.selfplay;
  write($("l-siege"), "Siège affiché : " + (v.seat === null ? "aucun" : "Ale " + (v.seat + 1))
    + (v.seatCommand !== "view" ? "" : v.seatAsked === null ? " · choix automatique" : relayed(v) ? ` · relais, Ale ${v.seatAsked + 1} hors jeu` : ` · Ale ${v.seatAsked + 1} choisie`));
  const offline = app.link !== "online";
  const why = new Set();
  if (offline) why.add("Commandes désactivées : serveur hors ligne.");
  else if (v.observe) why.add("Observation seule : seules Pause, Reprendre et Charger restent actives.");
  const reason = cmd => {
    if (offline) return "serveur hors ligne";
    if (v.observe && !["pause", "resume", "load"].includes(cmd)) return "observation seule";
    if (v.exam?.active && !["pause", "resume", "seat"].includes(cmd)) { why.add("Mesure en cours : seules Pause, Reprendre et le choix du siège affiché restent actifs."); return "mesure en cours"; }
    if ((v.evaluation || v.modeLabel === "evaluation") && !["pause", "resume"].includes(cmd)) { why.add("Évaluation en cours : poids figés, seules Pause, Reprendre et Arrêter restent actives."); return "évaluation en cours, poids figés"; }
    if (cmd === "pause" && v.status === "paused") return "déjà en pause";
    if (cmd === "resume" && v.status === "running") return "déjà en cours";
    if (cmd === "load" && !v.checkpoints.length) { why.add("Charger : aucune sauvegarde pour l'instant."); return "aucune sauvegarde"; }
    if (cmd === "speed" && v.mode !== "lab") { if (!v.observe) why.add("Vitesse : réservée au mode laboratoire."); return "réservée au mode laboratoire"; }
    if (cmd === "seat" && v.selfplay && v.seatCommand === null) { why.add("Siège affiché : le serveur ne propose pas encore ce réglage."); return "réglage pas encore disponible"; }
    return "";
  };
  for (const b of document.querySelectorAll("[data-cmd]")) {
    const cmd = b.dataset.cmd;
    const no = reason(cmd);
    b.disabled = !usable || no !== "";
    b.title = no && "Indisponible : " + no;
    if (cmd === "seat") b.setAttribute("aria-pressed", String((v.seatCommand === "view" ? v.seatAsked : v.seat) === Number(b.dataset.value)));
    if (cmd === "training") b.setAttribute("aria-pressed", String(v.training === (b.dataset.value === "true")));
    if (cmd === "speed") b.setAttribute("aria-pressed", String(v.speed === Number(b.dataset.value)));
  }
  for (const id of ["eps-envoi", "eps-curseur", "eps-nombre"]) $(id).disabled = !usable || v.observe || !!v.evaluation || v.modeLabel === "evaluation" || !!v.exam?.active;
  write($("raisons"), [...why].join(" "));
  $("raisons").hidden = !why.size;
  if (!epsDirty && v.epsilon !== null) {
    $("eps-curseur").value = v.epsilon;
    $("eps-nombre").value = Number(v.epsilon.toFixed(3));
  }
}
function feedback(message, tone) {
  const el = $("retour");
  el.textContent = message;
  el.dataset.ton = tone;
}
async function run(command, value, label, button) {
  if (app.pending) return;
  app.pending = true;
  button.setAttribute("aria-busy", "true");
  feedback(`${label} : envoi…`, "attente");
  renderControls();
  const res = await ADAPTER.sendCommand(command, value);
  app.pending = false;
  button.removeAttribute("aria-busy");
  if (res.ok && command === "epsilon") epsDirty = false;
  feedback(res.ok ? `${label} : accepté.` : `${label} : échec — ${res.message}.`, res.ok ? "ok" : "ko");
  renderControls();
  poke();
}
function confirmAction(title, message) {
  const d = $("confirme");
  $("c-titre").textContent = title + " ?";
  $("c-texte").textContent = message;
  d.returnValue = "non";
  d.showModal();
  return new Promise(resolve => d.addEventListener("close", () => resolve(d.returnValue === "oui"), { once: true }));
}
const CONFIRM = {
  load: name => `Le modèle en mémoire sera remplacé par « ${name} ». L'apprentissage non sauvegardé sera perdu.`,
  end: () => "L'épisode en cours est arrêté immédiatement, avant sa fin normale.",
  evaluate: name => `Évaluer « ${name} » : l'épisode en cours est clos et l'apprentissage suspendu jusqu'à la fin ou l'arrêt.`,
};
async function onCommand(button) {
  const command = button.dataset.cmd;
  let value, label = button.dataset.label ?? button.textContent;
  if (command === "training") value = button.dataset.value === "true";
  if (command === "speed" || command === "seat") value = Number(button.dataset.value);
  if (command === "load") { value = $("ckpt").value; if (!value) return; }
  if (CONFIRM[command] && !await confirmAction(label, CONFIRM[command](value))) return;
  run(command === "seat" ? app.view.seatCommand ?? command : command, value, label, button);
}

/* ───── Transport : interrogation, une seule requête à la fois ───── */
let timer = 0, busy = false, again = false, fails = 0, lastBody = null;

async function getState() {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), ADAPTER.config.timeoutMs);
  try {
    const res = await fetch(ADAPTER.config.stateUrl, { cache: "no-store", signal: ctl.signal, headers: { Accept: "application/json" } });
    if (!res.ok) throw new Error("HTTP " + res.status);
    return await res.text();
  } finally {
    clearTimeout(t);
  }
}
const suspended = () => !OVERLAY && document.hidden;

async function tick() {
  clearTimeout(timer);
  if (suspended()) return;
  if (busy) { again = true; return; }
  busy = true;
  const started = performance.now();
  let delay;
  try {
    const body = await getState();
    const parsed = body === lastBody ? null : JSON.parse(body);
    if (body !== lastBody && (!parsed || typeof parsed !== "object" || Array.isArray(parsed))) throw new Error("réponse invalide");
    fails = 0;
    app.lastOk = Date.now();
    if (parsed) {
      lastBody = body;
      app.view = ADAPTER.normalise(parsed);
      if (updateHistory(app.view.history, app.view.mode, app.view.rewardEvents !== null)) invalidate("history");
      invalidate("state");
    }
    if (app.link !== "online") { app.link = "online"; invalidate("link", "state"); }
    delay = Math.max(0, ADAPTER.config.pollMs - (performance.now() - started));
  } catch {
    fails++;
    // Deux échecs de suite avant de basculer : un simple hoquet ne fait pas clignoter le stream.
    if (fails >= 2 && app.link !== "offline") { app.link = "offline"; lastBody = null; invalidate("link", "state"); }
    delay = Math.min(ADAPTER.config.backoffMaxMs, ADAPTER.config.pollMs * 2 ** Math.min(fails, 8));
  }
  busy = false;
  if (again) { again = false; delay = 0; }
  clearTimeout(timer);
  timer = setTimeout(tick, delay);
}
const poke = () => { clearTimeout(timer); tick(); };

/* ───── Démarrage ───── */
let overlayScale = 1;
function fitOverlay() {
  overlayScale = Math.min(innerWidth / 1920, innerHeight / 1080) || 1;
  $("overlay").style.transform = `translate(${(innerWidth - 1920 * overlayScale) / 2}px,${(innerHeight - 1080 * overlayScale) / 2}px) scale(${overlayScale})`;
}

for (const el of document.querySelectorAll("[data-glyphes]")) glyphs(el, el.dataset.glyphes);

buildSeats($(OVERLAY ? "o-joueurs" : "joueurs"));

if (OVERLAY) {
  document.documentElement.classList.add("mode-overlay");
  document.body.className = "overlay";
  $("regie").remove();   // aucune commande dans la source OBS
  $("confirme").remove();
  $("overlay").hidden = false;
  if (HAUT) $("overlay").classList.add("haut");
  document.title = "Lethal Neuro Blaze — Overlay";
  fitOverlay();
  addEventListener("resize", () => { fitOverlay(); HIST.sig = ""; lastBody = null; invalidate("state", "history"); });
} else {
  document.body.className = "regie";
  $("overlay").remove();
  $("regie").hidden = false;
  for (const b of document.querySelectorAll("[data-cmd]")) b.addEventListener("click", () => onCommand(b));
  const range = $("eps-curseur"), number = $("eps-nombre");
  range.addEventListener("input", () => { epsDirty = true; number.value = range.value; });
  number.addEventListener("input", () => { epsDirty = true; if (number.value !== "") range.value = number.value; });
  $("f-eps").addEventListener("submit", e => {
    e.preventDefault();
    const v = Number(number.value);
    if (number.value === "" || !Number.isFinite(v) || v < 0 || v > 1) { feedback("Epsilon doit être compris entre 0 et 1.", "ko"); number.focus(); return; }
    run("epsilon", v, "Réglage d'epsilon", $("eps-envoi"));
  });

  $("f-eval").addEventListener("submit", async e => {
    e.preventDefault();
    const model = $("eval-modele").value, matches = Number($("eval-matchs").value), label = $("eval-label").value.trim();
    if (!model) return;
    if (!Number.isInteger(matches) || matches < 1 || matches > 100) { feedback("Le nombre de matchs va de 1 à 100.", "ko"); $("eval-matchs").focus(); return; }
    if (!await confirmAction("Lancer l'évaluation", CONFIRM.evaluate(model))) return;
    run("evaluate", { model, matches, label }, "Évaluation", $("eval-lancer"));
  });
  $("eval-arreter").addEventListener("click", () => run("evaluate", null, "Arrêt de l'évaluation", $("eval-arreter")));

  const canvas = $("courbe");
  const pick = x => {
    if (!geometry) return;
    let best = 0, dist = Infinity;
    HIST.points.forEach((pt, i) => { const d = Math.abs(geometry.X(pt.e) - x); if (d < dist) { dist = d; best = i; } });
    if (best !== cursor) { cursor = best; invalidate("chart"); }
  };
  canvas.addEventListener("pointermove", e => pick(e.clientX - canvas.getBoundingClientRect().left));
  canvas.addEventListener("pointerdown", e => pick(e.clientX - canvas.getBoundingClientRect().left));
  canvas.addEventListener("pointerleave", () => { if (document.activeElement !== canvas) { cursor = null; invalidate("chart"); } });
  canvas.addEventListener("blur", () => { cursor = null; invalidate("chart"); });
  canvas.addEventListener("keydown", e => {
    const n = HIST.points.length;
    if (!n) return;
    const at = cursor ?? n - 1, jump = e.shiftKey ? 10 : 1;
    const next = { ArrowLeft: at - jump, ArrowRight: at + jump, Home: 0, End: n - 1 }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    cursor = Math.max(0, Math.min(n - 1, next));
    invalidate("chart");
  });
  new ResizeObserver(() => invalidate("chart", "net")).observe($("regie"));
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { poke(); invalidate("state", "history", "link"); } });
}

// Âge des données figées : une mise à jour par seconde, seulement hors ligne.
setInterval(() => { if (app.link === "offline" && !suspended()) invalidate("link"); }, 1000);

invalidate("link", "state", "history");
tick();
