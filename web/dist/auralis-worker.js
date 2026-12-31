/*
 * Local Auralis inference. No fetch, external dependencies or persistence.
 * Matches src/{checkpoint,bpe,byte_bpe,model,attention}.rs: AURLIS02/03 checkpoints of
 * any size with dense multi-head attention and learned absolute positions,
 * LayerNorm or RMSNorm, and an untied or tied output projection. The
 * architecture sidecar is not embedded in the checkpoint: tied models need it
 * for output_scale, and with it the worker refuses options it cannot run.
 */
'use strict';
const f = Math.fround;
const MAX_PARAMETERS = 256 * 1024 * 1024;
const fail = message => { throw new Error(message); };
const invalid = () => fail('El archivo está incompleto o no es un checkpoint AURLIS02 o AURLIS03 de Auralis.');
const numerical = () => fail('El modelo produjo un valor numérico inválido. Comprueba los pesos.');

function parameterCount({V, D, L, B, F}, tied) {
  return V * (2 * D + 1) + D * (B + 2) + L * (4 * D * D + 5 * D + 2 * D * F + F) - (tied ? D * V : 0);
}

// Variable-length header: dimensions, tokenizer and parameter count.
function header(buffer) {
  const view = new DataView(buffer);
  const utf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
  let index = 0;
  function bytes(n) {
    if (index + n > view.byteLength) invalid();
    const start = index;
    index += n;
    return start;
  }
  const int = () => view.getUint32(bytes(4), true);
  function str(limit, n = int()) {
    if (n === 0 || n > limit) invalid();
    const start = bytes(n);
    try { return utf8.decode(new Uint8Array(buffer, start, n)); }
    catch { invalid(); }
  }
  const magic = str(8, 8);
  if (magic !== 'AURLIS02' && magic !== 'AURLIS03') invalid();
  const [V, D, H, L, B, F, kind] = Array.from({length: 7}, int);
  if (V < 2 || V > 65536 || !D || D > 8192 || !H || D % H || !L || L > 256 ||
      !B || B > 65536 || !F || F > 65536 || kind > 2) invalid();
  const tokens = [], ids = new Map(), merges = [];
  if (kind === 2) {
    // BPE over bytes (src/byte_bpe.rs): ids 0..255 are bytes, 256 + i merge i.
    const count = int();
    if (count + 256 !== V) invalid();
    const vocab = Array.from({length: 256}, (_, b) => Uint8Array.of(b));
    const ranks = new Map();
    for (let i = 0; i < count; i++) {
      const a = int(), b = int();
      if (a >= vocab.length || b >= vocab.length || ranks.has(a * 65536 + b)) invalid();
      ranks.set(a * 65536 + b, i);
      merges.push([a, b]);
      const v = new Uint8Array(vocab[a].length + vocab[b].length);
      v.set(vocab[a]); v.set(vocab[b], vocab[a].length);
      vocab.push(v);
    }
    const bytes = new TextEncoder();
    function piece(p) {
      let seq = Array.from(bytes.encode(p));
      for (;;) {
        let best = -1;
        for (let i = 0; i + 1 < seq.length; i++) {
          const r = ranks.get(seq[i] * 65536 + seq[i + 1]);
          if (r !== undefined && (best < 0 || r < best)) best = r;
        }
        if (best < 0) return seq;
        const [a, b] = merges[best], out = [];
        for (let i = 0; i < seq.length; i++) {
          if (seq[i] === a && seq[i + 1] === b) { out.push(256 + best); i++; } else out.push(seq[i]);
        }
        seq = out;
      }
    }
    return {cfg: {V, D, H, L, B, F, HD: D / H}, adam: magic === 'AURLIS03', vocab,
            encode: prompt => pieces(prompt).flatMap(piece), parameters: int(), size: index};
  }
  if (kind === 0) {
    for (const ch of str(4 * V)) { ids.set(ch, tokens.length); tokens.push(ch); }
    if (tokens.length !== V || ids.size !== V) invalid();
  } else {
    if (int() !== V) invalid();
    const formed = new Set();
    for (let id = 0; id < V; id++) {
      const s = str(16384);
      if (ids.has(s)) invalid();
      ids.set(s, id);
      tokens.push(s);
      if ([...s].length === 1 || s === '<|unk|>') formed.add(id);
    }
    const count = int();
    if (count > 65536) invalid();
    for (let i = 0; i < count; i++) {
      const a = str(16384), b = str(16384);
      const left = ids.get(a), right = ids.get(b), merged = ids.get(a + b);
      if (!formed.has(left) || !formed.has(right) || merged === undefined) invalid();
      formed.add(merged);
      merges.push([left, right, merged]);
    }
    if (formed.size !== V) invalid();
  }
  const unknown = ids.get('<|unk|>');
  function encode(prompt) {
    const seq = Array.from(prompt, ch => ids.get(ch) ?? -1);
    // Each learned pair is applied in rank order, left to right, without overlap.
    for (const [left, right, merged] of merges) {
      let out = 0;
      for (let i = 0; i < seq.length; i++) {
        if (seq[i] === left && seq[i + 1] === right) {
          seq[out++] = merged;
          i++;
        } else seq[out++] = seq[i];
      }
      seq.length = out;
    }
    // Unknown characters become <|unk|> with BPE and are dropped otherwise.
    return seq.map(x => x < 0 ? unknown ?? -1 : x).filter(x => x >= 0);
  }
  return {cfg: {V, D, H, L, B, F, HD: D / H}, adam: magic === 'AURLIS03',
          tokens, encode, parameters: int(), size: index};
}

// Pieces of src/byte_bpe.rs: line breaks; spaces (the last one joins what
// follows); an optional space, then letters, one digit or other symbols.
const NEWLINE = /[\n\r]/u, SPACE = /\p{White_Space}/u, LETTER = /\p{Alphabetic}/u, DIGIT = /\p{N}/u;
function charClass(c) {
  if (NEWLINE.test(c)) return 'n';
  if (SPACE.test(c)) return 's';
  if (LETTER.test(c)) return 'l';
  if (DIGIT.test(c)) return 'd';
  return 'o';
}
function pieces(text) {
  const cs = Array.from(text), cl = cs.map(charClass), out = [];
  const word = i => {
    if (cs[i] === ' ' && i + 1 < cs.length && cl[i + 1] !== 's' && cl[i + 1] !== 'n') i++;
    if (cl[i] === 'd') return i + 1;
    if (cl[i] === 'l' || cl[i] === 'o') { const c = cl[i]; while (i < cs.length && cl[i] === c) i++; return i; }
    return i + 1;
  };
  let i = 0;
  while (i < cs.length) {
    const start = i;
    if (cl[i] === 'n') { while (i < cs.length && cl[i] === 'n') i++; }
    else if (cl[i] === 's') {
      while (i < cs.length && cl[i] === 's') i++;
      if (i < cs.length && cl[i] !== 'n' && cs[i - 1] === ' ') {
        if (i - 1 > start) out.push(cs.slice(start, i - 1).join(''));
        const end = word(i - 1);
        out.push(cs.slice(i - 1, end).join(''));
        i = end;
        continue;
      }
    } else i = word(i);
    out.push(cs.slice(start, i).join(''));
  }
  return out;
}

// key=value sidecar written next to the checkpoint (auralis_architecture=5/6).
function architecture(text, cfg) {
  const out = {normalization: 'layernorm', tied: false, scale: 1};
  if (text == null) return out;
  const unsupported = what => fail('El navegador no admite ' + what + '. Usa el servidor local de Rust.');
  const values = new Map();
  for (const line of String(text).split(/\r?\n/)) {
    const at = line.indexOf('=');
    if (at > 0) values.set(line.slice(0, at).trim(), line.slice(at + 1).trim());
  }
  if (!values.has('auralis_architecture')) fail('El archivo de arquitectura no es de Auralis.');
  for (const [key, dim] of [['n_embd', 'D'], ['n_head', 'H'], ['n_layer', 'L'], ['block', 'B'], ['n_ff', 'F']])
    if (values.has(key) && +values.get(key) !== cfg[dim]) fail('La arquitectura no corresponde a este checkpoint.');
  if (values.has('n_kv_head') && +values.get('n_kv_head') !== cfg.H) unsupported('la atención con cabezas KV agrupadas');
  if (values.has('attention_window') && +values.get('attention_window') !== 0) unsupported('la atención con ventana');
  if (values.has('position') && values.get('position') !== 'learned_absolute') unsupported('las posiciones ' + values.get('position'));
  const norm = values.get('normalization') ?? 'layernorm';
  if (norm !== 'layernorm' && norm !== 'rmsnorm') unsupported('la normalización ' + norm);
  out.normalization = norm;
  out.tied = values.get('embeddings') === 'tied';
  if (values.has('output_scale')) {
    if (values.get('output_scale') !== 'inv_sqrt_d' || !out.tied) unsupported('esa escala de salida');
    out.scale = f(1 / f(Math.sqrt(cfg.D)));
  }
  return out;
}

async function load(file, architectureText) {
  if (!(file instanceof Blob) || new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) invalid();
  const read = async (start, length) => {
    const data = await file.slice(start, start + length).arrayBuffer();
    if (data.byteLength !== length) invalid();
    return data;
  };
  // The tokenizer is at most a few MB; never allocate from an unchecked size.
  const head = header(await read(0, Math.min(file.size, 16 * 1024 * 1024)));
  const {cfg, parameters: n} = head;
  const {V, D, L, B, F} = cfg;
  const arch = architecture(architectureText, cfg);
  const tied = n === parameterCount(cfg, true);
  if (!tied && n !== parameterCount(cfg, false)) invalid();
  if (n > MAX_PARAMETERS) fail('El modelo es demasiado grande para el navegador. Usa el servidor local de Rust.');
  if (tied && architectureText == null)
    fail('Este modelo comparte los embeddings de entrada y salida. Selecciona también su archivo .architecture.');
  if (architectureText != null && tied !== arch.tied) fail('La arquitectura no corresponde a este checkpoint.');
  const bytes = n * 4;
  if (file.size !== head.size + bytes + (head.adam ? 12 + 2 * bytes : 0)) invalid();
  if (head.adam) {
    const adam = new DataView(await read(head.size + bytes, 12));
    const lr = adam.getFloat32(0, true);
    if (!Number.isFinite(lr) || lr < 0 || adam.getInt32(4, true) < 0 || adam.getUint32(8, true) !== n) invalid();
    // Adam is validated in chunks and not retained. Only the weights remain.
    const base = head.size + bytes + 12;
    for (let i = 0; i < bytes * 2; i += 4 * 1024 * 1024) {
      const part = new Float32Array(await read(base + i, Math.min(4 * 1024 * 1024, bytes * 2 - i)));
      for (let j = 0; j < part.length; j++)
        if (!Number.isFinite(part[j]) || (i + j * 4 >= bytes && part[j] < 0)) invalid();
    }
  }
  const weights = new Float32Array(await read(head.size, bytes));
  for (let i = 0; i < weights.length; i++) if (!Number.isFinite(weights[i])) invalid();
  let index = 0;
  const take = k => weights.subarray(index, index += k);
  const tok = take(V * D), pos = take(B * D);
  const layers = Array.from({length: L}, () => ({
    g1: take(D), b1: take(D),
    wq: take(D * D), wk: take(D * D), wv: take(D * D), wo: take(D * D),
    g2: take(D), b2: take(D),
    up: take(D * F), upBias: take(F), down: take(F * D), downBias: take(D)
  }));
  const g = take(D), b = take(D);
  let out;
  if (tied) {
    // w_out[j][t] = scale · tok_emb[t][j], as refresh_tied_output in model.rs.
    out = new Float32Array(D * V);
    for (let t = 0; t < V; t++)
      for (let j = 0; j < D; j++) out[j * V + t] = arch.scale === 1 ? tok[t * D + j] : f(arch.scale * tok[t * D + j]);
  } else out = take(D * V);
  const bias = take(V);
  if (index !== n) invalid();
  return {cfg, rms: arch.normalization === 'rmsnorm', tied, parameters: n,
          tokens: head.tokens, vocab: head.vocab, encode: head.encode, tok, pos, layers, g, b, out, bias};
}

function rmsnorm(x, gain, y) {
  const D = x.length;
  let sum = 0;
  for (let i = 0; i < D; i++) sum = f(sum + f(x[i] * x[i]));
  if (!Number.isFinite(sum)) numerical();
  const inv = f(1 / f(Math.sqrt(f(f(sum / D) + f(1e-5)))));
  for (let i = 0; i < D; i++) y[i] = f(f(x[i] * inv) * gain[i]);
}

function norm(x, gain, bias, y) {
  const D = x.length;
  let mean = 0, variance = 0;
  for (let i = 0; i < D; i++) mean = f(mean + x[i]);
  mean /= D;
  for (let i = 0; i < D; i++) {
    const z = f(x[i] - mean);
    variance = f(variance + f(z * z));
  }
  if (!Number.isFinite(variance)) numerical();
  const inv = f(1 / f(Math.sqrt(f(variance / D + f(1e-5)))));
  for (let i = 0; i < D; i++) y[i] = f(f(f(x[i] - mean) * inv) * gain[i]) + bias[i];
}

// Row-major weights [input, output]. Float32Array rounds each accumulation.
function linear(x, weights, out) {
  out.fill(0);
  const width = out.length;
  for (let i = 0, k = 0; i < x.length; i++) {
    const a = x[i];
    for (let j = 0; j < width; j++) out[j] += f(a * weights[k++]);
  }
}
function attention(q, keys, values, n, scores, result, HD) {
  const D = q.length;
  const scale = f(1 / f(Math.sqrt(HD)));
  result.fill(0);
  for (let h = 0; h < D; h += HD) {
    let peak = -Infinity, total = 0;
    for (let t = 0; t < n; t++) {
      let dot = 0;
      for (let j = h; j < h + HD; j++) dot = f(dot + f(q[j] * keys[t * D + j]));
      scores[t] = dot * scale;
      peak = Math.max(peak, scores[t]);
    }
    for (let t = 0; t < n; t++) {
      scores[t] = Math.exp(f(scores[t] - peak));
      total = f(total + scores[t]);
    }
    const inv = f(1 / total);
    for (let t = 0; t < n; t++) {
      const p = f(scores[t] * inv);
      for (let j = h; j < h + HD; j++) result[j] += f(p * values[t * D + j]);
    }
  }
}

function decoder(model) {
  const {V, D, L, B, F, HD} = model.cfg;
  const normalize = model.rms ? (x, g, b, y) => rmsnorm(x, g, y) : norm;
  const array = (size = D) => new Float32Array(size);
  const x = array(), h = array(), q = array(), att = array(), projection = array();
  const scores = array(B), ff = array(F), logits = array(V);
  const cache = model.layers.map(() => ({k: array(D * B), v: array(D * B)}));
  return function step(id, t, project = true) {
    const offset = t * D;
    for (let j = 0; j < D; j++) x[j] = model.tok[id * D + j] + model.pos[offset + j];
    for (let i = 0; i < L; i++) {
      const layer = model.layers[i], {k, v} = cache[i];
      normalize(x, layer.g1, layer.b1, h);
      linear(h, layer.wq, q);
      linear(h, layer.wk, k.subarray(offset, offset + D));
      linear(h, layer.wv, v.subarray(offset, offset + D));
      attention(q, k, v, t + 1, scores, att, HD);
      linear(att, layer.wo, projection);
      for (let j = 0; j < D; j++) x[j] += projection[j];
      normalize(x, layer.g2, layer.b2, h);
      linear(h, layer.up, ff);
      for (let j = 0; j < F; j++) {
        const a = f(ff[j] + layer.upBias[j]);
        const cubic = f(f(f(f(0.044715) * a) * a) * a);
        const u = f(f(0.7978846) * f(a + cubic));
        ff[j] = 0.5 * a * f(1 + f(Math.tanh(u)));
      }
      linear(ff, layer.down, projection);
      for (let j = 0; j < D; j++) x[j] += f(projection[j] + layer.downBias[j]);
    }
    if (!project) return;
    normalize(x, model.g, model.b, h);
    linear(h, model.out, logits);
    for (let j = 0; j < V; j++) {
      logits[j] += model.bias[j];
      if (!Number.isFinite(logits[j])) numerical();
    }
    return logits;
  };
}

function sample(logits, temperature) {
  const V = logits.length;
  let best = 0;
  for (let i = 1; i < V; i++) if (logits[i] >= logits[best]) best = i;
  if (temperature <= 1e-6) return best;
  const peak = logits[best], scale = 1 / Math.max(1e-4, temperature);
  let total = 0;
  for (let i = 0; i < V; i++) total += (logits[i] = Math.exp((logits[i] - peak) * scale));
  let r = Math.random() * total;
  for (let i = 0; i < V; i++) if ((r -= logits[i]) <= 0) return i;
  return best;
}

function generate(model, {prompt, temperature = 0.7, maxTokens = 32, stop = []}) {
  const {B} = model.cfg;
  if (typeof prompt !== 'string' || !prompt.length || prompt.length > 8192)
    fail('El texto debe tener entre 1 y 8192 caracteres.');
  if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 512 ||
      !Number.isFinite(temperature) || temperature < 0 || temperature > 2)
    fail('Elige entre 1 y 512 tokens y una temperatura de 0 a 2.');
  const ids = model.encode(prompt).slice(-B);
  const step = decoder(model);
  let text = '', cached = 0;
  // Byte tokens can end inside a character: decode the stream of bytes.
  const utf8 = model.vocab ? new TextDecoder('utf-8') : null;
  for (let i = 0; i < maxTokens; i++) {
    // When the context shifts, all learned position indices change.
    if (ids.length > B) { ids.shift(); cached = 0; }
    while (cached < ids.length - 1) { step(ids[cached], cached, false); cached++; }
    const id = sample(step(ids[cached], cached), temperature);
    cached++;
    ids.push(id);
    text += utf8 ? utf8.decode(model.vocab[id], {stream: true}) : model.tokens[id];
    self.postMessage({type: 'progress', text});
    // The chat stops at the end of the reply (<|fin|> or the next turn).
    if (Array.isArray(stop) && stop.some(s => typeof s === 'string' && s && text.includes(s))) break;
  }
  if (utf8) text += utf8.decode();
  self.postMessage({type: 'done', text});
}

let active = null, loading = false;
self.onmessage = async ({data}) => {
  try {
    if (loading) fail('El checkpoint todavía se está leyendo.');
    if (data?.type === 'load') {
      active = null;
      loading = true;
      try { active = await load(data.file, data.architecture); } finally { loading = false; }
      const {V, D, H, L, B} = active.cfg;
      self.postMessage({type: 'ready', model: data.name || 'Auralis', parameters: active.parameters,
                        vocab: V, n_embd: D, n_head: H, n_layer: L, block: B, tied: active.tied});
    } else if (data?.type === 'generate') {
      if (!active) fail('Carga un checkpoint antes de generar.');
      generate(active, data);
    } else fail('Operación no reconocida.');
  } catch (e) {
    self.postMessage({type: 'error', message: e.message || 'No se pudo ejecutar el modelo.'});
  }
};
