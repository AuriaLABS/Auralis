'use strict';
// Deterministic C1-shaped checkpoint. No trained data. Not for real inference.
const fs = require('node:fs');
module.exports = function fixture() {
  const n = 5429005, d = 256, V = 1293;
  const tokens = ['\n', ' ', '<|unk|>', ...Array.from({length: 266}, (_, i) => String.fromCodePoint(i + 33))];
  const alphabet = Array.from('abcdefghijklmnopqrstuvwxyzABCDEF'), pairs = [];
  for (const a of alphabet) for (const b of alphabet) { tokens.push(a + b); pairs.push(a, b); }
  tokens.sort();
  const integer = n => { const data = Buffer.alloc(4); data.writeUInt32LE(n); return data; };
  const string = s => [integer(Buffer.byteLength(s)), Buffer.from(s)];
  const header = Buffer.concat([Buffer.from('AURLIS03'), ...[V,d,8,6,128,1024,1,V].map(integer),
    ...tokens.flatMap(string),integer(1024),...pairs.flatMap(string),integer(n)]);
  const params = new Float32Array(n);
  let seed = 98491, index = 0;
  function tensor(size, gain = 0, scale = 0.06) {
    for (let j = 0; j < size; j++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      params[index++] = gain + scale * (seed / 2147483648 - 1);
    }
  }
  tensor(V*d); tensor(128*d);
  for (let i=0; i<6; i++) {
    tensor(d,1); tensor(d); tensor(d*d*4);
    tensor(d,1); tensor(d); tensor(d*1024); tensor(1024); tensor(1024*d,0,0.03); tensor(d);
  }
  tensor(d,1); tensor(d); tensor(d*V); tensor(V);
  if (index !== n) throw new Error('parameter count');
  const adam = Buffer.concat([Buffer.alloc(4),integer(100),integer(n)]);
  adam.writeFloatLE(0.001);
  return {tokens, n, header, params, adam, moments: Buffer.alloc(8*n)};
};
if (require.main === module) {
  const {header,params,adam,moments} = module.exports();
  for (const buf of [header,Buffer.from(params.buffer),adam,moments]) fs.writeFileSync(1,buf);
}
