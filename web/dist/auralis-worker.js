/*
 * Local Auralis C1 inference. No fetch, external dependencies or persistence.
 * Matches Auralis ce8e818d, src/{checkpoint,bpe,model,attention}.rs.
 * Only for reference C1: dense MHA, untied, learned absolute positions,
 * LayerNorm. The architecture sidecar is NOT embedded in AURLIS03.
 */
'use strict';
const V = 1293, D = 256, H = 8, L = 6, B = 128, F = 1024, HD = D / H;
const PARAMETERS = V * (2 * D + 1) + D * (B + 2) +
  L * (4 * D * D + 5 * D + 2 * D * F + F);
const BYTES = PARAMETERS * 4;
const f = Math.fround;
const fail = message => { throw new Error(message); };
const invalid = () => fail('El archivo está incompleto o no es un checkpoint AURLIS03 de Auralis C1.');
const numerical = () => fail('El modelo produjo un valor numérico inválido. Comprueba los pesos.');

function tokenizer(buffer) {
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
  function str(n = int()) {
    if (n === 0 || n > 4096) invalid();
    const start = bytes(n);
    try { return utf8.decode(new Uint8Array(buffer, start, n)); }
    catch { invalid(); }
  }
  if (str(8) !== 'AURLIS03') invalid();
  for (const n of [V, D, H, L, B, F, 1, V]) if (int() !== n) invalid();

  const tokens = [], ids = new Map(), formed = new Set(), merges = [];
  for (let id = 0; id < V; id++) {
    const s = str();
    if (ids.has(s)) invalid();
    ids.set(s, id);
    tokens.push(s);
    if ([...s].length === 1 || s === '<|unk|>') formed.add(id);
  }
  if (!ids.has('<|unk|>') || !ids.has(' ') || !ids.has('\n')) invalid();
  if (int() !== 1024) invalid();
  for (let i = 0; i < 1024; i++) {
    const a = str(), b = str();
    const left = ids.get(a), right = ids.get(b), merged = ids.get(a + b);
    if (!formed.has(left) || !formed.has(right) || merged === undefined) invalid();
    formed.add(merged);
    merges.push([left, right, merged]);
  }
  if (formed.size !== V || int() !== PARAMETERS || index !== buffer.byteLength) invalid();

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
    return seq.map(x => x < 0 ? ids.get('<|unk|>') : x);
  }
  return { tokens, encode };
}

async function load(file) {
  if (!(file instanceof Blob) || new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) invalid();
  // Size the variable-length header from the fixed C1 tensor and Adam layouts.
  // Never allocate a tensor from an unchecked dimension from the input.
  const header = file.size - 3 * BYTES - 12;
  if (header < 48 + 5 * V + 10 * 1024 || header > 2 * 1024 * 1024) invalid();
  const read = async (start, length) => {
    const data = await file.slice(start, start + length).arrayBuffer();
    if (data.byteLength !== length) invalid();
    return data;
  };
  const bpe = tokenizer(await read(0, header));
  const adam = new DataView(await read(header + BYTES, 12));
  const lr = adam.getFloat32(0, true);
  if (!Number.isFinite(lr) || lr < 0 || adam.getInt32(4, true) < 0 ||
      adam.getUint32(8, true) !== PARAMETERS) invalid();
  // Adam is validated in chunks and not retained. Only the weights remain.
  for (let i = 0; i < BYTES * 2; i += 1024 * 1024) {
    const part = new Float32Array(await read(header + BYTES + 12 + i, Math.min(1024 * 1024, BYTES * 2 - i)));
    for (let j = 0; j < part.length; j++)
      if (!Number.isFinite(part[j]) || (i + j * 4 >= BYTES && part[j] < 0)) invalid();
  }
  const weights = new Float32Array(await read(header, BYTES));
  for (let i = 0; i < weights.length; i++) if (!Number.isFinite(weights[i])) invalid();
  let index = 0;
  const take = n => weights.subarray(index, index += n);
  const tok = take(V * D), pos = take(B * D);
  const layers = Array.from({length: L}, () => ({
    g1: take(D), b1: take(D),
    wq: take(D * D), wk: take(D * D), wv: take(D * D), wo: take(D * D),
    g2: take(D), b2: take(D),
    up: take(D * F), upBias: take(F), down: take(F * D), downBias: take(D)
  }));
  const g = take(D), b = take(D), out = take(D * V), bias = take(V);
  if (index !== PARAMETERS) invalid();
  return { ...bpe, tok, pos, layers, g, b, out, bias };
}

function norm(x, gain, bias, y) {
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
function attention(q, keys, values, n, scores, result) {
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
  const array = (size = D) => new Float32Array(size);
  const x = array(), h = array(), q = array(), att = array(), projection = array();
  const scores = array(B), ff = array(F), logits = array(V);
  const cache = model.layers.map(() => ({k: array(D * B), v: array(D * B)}));
  return function step(id, t, project = true) {
    const offset = t * D;
    for (let j = 0; j < D; j++) x[j] = model.tok[id * D + j] + model.pos[offset + j];
    for (let i = 0; i < L; i++) {
      const layer = model.layers[i], {k, v} = cache[i];
      norm(x, layer.g1, layer.b1, h);
      linear(h, layer.wq, q);
      linear(h, layer.wk, k.subarray(offset, offset + D));
      linear(h, layer.wv, v.subarray(offset, offset + D));
      attention(q, k, v, t + 1, scores, att);
      linear(att, layer.wo, projection);
      for (let j = 0; j < D; j++) x[j] += projection[j];
      norm(x, layer.g2, layer.b2, h);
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
    norm(x, model.g, model.b, h);
    linear(h, model.out, logits);
    for (let j = 0; j < V; j++) {
      logits[j] += model.bias[j];
      if (!Number.isFinite(logits[j])) numerical();
    }
    return logits;
  };
}

function sample(logits, temperature) {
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

function generate(model, {prompt, temperature = 0.7, maxTokens = 32}) {
  if (typeof prompt !== 'string' || !prompt.length || prompt.length > 8192)
    fail('El texto debe tener entre 1 y 8192 caracteres.');
  if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > B ||
      !Number.isFinite(temperature) || temperature < 0 || temperature > 2)
    fail('Elige entre 1 y 128 tokens y una temperatura de 0 a 2.');
  const ids = model.encode(prompt).slice(-B);
  const step = decoder(model);
  let text = '', cached = 0;
  for (let i = 0; i < maxTokens; i++) {
    // When the context shifts, all learned position indices change.
    if (ids.length > B) { ids.shift(); cached = 0; }
    while (cached < ids.length - 1) { step(ids[cached], cached, false); cached++; }
    const id = sample(step(ids[cached], cached), temperature);
    cached++;
    ids.push(id);
    text += model.tokens[id];
    self.postMessage({type: 'progress', text});
  }
  self.postMessage({type: 'done', text});
}

let active = null, loading = false;
self.onmessage = async ({data}) => {
  try {
    if (loading) fail('El checkpoint todavía se está leyendo.');
    if (data?.type === 'load') {
      active = null;
      loading = true;
      try { active = await load(data.file); } finally { loading = false; }
      self.postMessage({type: 'ready', model: 'Auralis C1'});
    } else if (data?.type === 'generate') {
      if (!active) fail('Carga un checkpoint C1 antes de generar.');
      generate(active, data);
    } else fail('Operación no reconocida.');
  } catch (e) {
    self.postMessage({type: 'error', message: e.message || 'No se pudo ejecutar el modelo.'});
  }
};
