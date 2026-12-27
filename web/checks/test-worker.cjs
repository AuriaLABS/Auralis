'use strict';
// Run with Node >= 20. No network, external libraries, checkpoint or native build needed.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const fixture = require('./fixture.cjs');
const messages = [];
const self = { postMessage: m => messages.push(m) };
const source = fs.readFileSync(path.join(__dirname, '../dist/auralis-worker.js'), 'utf8');
const {decoder, model} = vm.runInThisContext(
  '(self => {\n' + source + '\nreturn {decoder, model: () => active}})')(self);
async function send(data) {
  messages.length = 0;
  await self.onmessage({data});
  return messages.at(-1);
}

async function main() {
  const {n,header,params,adam,moments} = fixture();
  const file = new Blob([header, params, adam, moments]);
  const prompt = 'abab cdé😀';
  const ask = {type:'generate', prompt, maxTokens:5, temperature:0};
  assert.equal((await send(ask)).type, 'error');
  console.time('Load');
  assert.deepEqual(await send({type:'load', file, name:'Auralis C1'}), {type:'ready', model:'Auralis C1',
    parameters:n, vocab:1293, n_embd:256, n_head:8, n_layer:6, block:128, tied:false});
  console.timeEnd('Load');
  const ids = model().encode(prompt);
  assert.deepEqual(ids, [267,267,1,335,1227,30]);
  const step = decoder(model());
  let logits;
  ids.forEach((v,i) => { logits = step(v,i); });
  // Independent NumPy reference outputs for all six layers, reference.py.
  const cases = [
    [0,-0.47932735], [5,0.3670640], [14,0.33256307],
    [1000,-0.62889534], [1292,0.02281320], [716,1.95276880]
  ];
  const delta = Math.max(...cases.map(([id,x]) => Math.abs(logits[id] - x)));
  console.log('Max absolute error, selected logits:', delta);
  assert.ok(delta < 0.00002);
  console.time('Generate');
  assert.deepEqual(await send(ask), {type:'done', text:'nvnvnvQQ'});
  console.timeEnd('Generate');
  assert.deepEqual(messages.filter(m => m.type === 'progress').map(m=>m.text),
    ['nv', 'nvnv', 'nvnvnv', 'nvnvnvQ', 'nvnvnvQQ']);
  console.time('Sliding context');
  assert.deepEqual(await send({...ask, prompt:' '.repeat(126)+'abcd', maxTokens:3}),
    {type:'done',text:'AyAyAy'});
  console.timeEnd('Sliding context');
  for (const extra of [{maxTokens:513},{maxTokens:0},{prompt:''},{prompt:'x'.repeat(8193)},
                        {temperature:NaN},{temperature:2.1}]) {
    assert.equal((await send({...ask,...extra})).type,'error');
  }
  const replacement = (i,buf) => new Blob([file.slice(0,i),buf,file.slice(i+buf.length)]);
  const u32 = x => {const b = Buffer.alloc(4); b.writeUInt32LE(x); return b;};
  for (const bad of [file.slice(0, 40), file.slice(0,file.size-1), new Blob([file, 'x']),
                     replacement(0, Buffer.from('AURLIS02')), replacement(8,u32(4294967295)),
                     replacement(32,u32(0)), replacement(40,u32(2147483648)),
                     replacement(header.length-4,u32(n-1)), replacement(header.length,u32(0x7f800000)),
                     replacement(header.length + 4*n + 8, u32(n+1)),
                     replacement(file.size-4,u32(0x7fc00000)), replacement(file.size-4,u32(0xbf800000))]) {
    assert.equal((await send({type:'load', file:bad})).type,'error');
    assert.equal(model(),null);
  }
  console.log('PASS: load, BPE, 6 logits, generation, streaming, sliding positions, 6 invalid requests, 12 malformed files');
}
main().catch(e=>{ console.error(e); process.exitCode = 1; });
