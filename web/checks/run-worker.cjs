'use strict';
// node web/checks/run-worker.cjs MODEL.bin [MODEL.bin.architecture|-] PROMPT [TOKENS]
// Greedy continuation with the browser worker, printed as JSON, to compare
// with `auralis sample --temperature 0.000001`.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const [bin, arch, prompt, tokens = '20'] = process.argv.slice(2);
const messages = [];
const self = { postMessage: m => messages.push(m) };
vm.runInThisContext('(self => {\n' + fs.readFileSync(path.join(__dirname, '../dist/auralis-worker.js'), 'utf8') + '\n})')(self);
async function send(data) { messages.length = 0; await self.onmessage({data}); return messages.at(-1); }
(async () => {
  const architecture = arch && arch !== '-' ? fs.readFileSync(arch, 'utf8') : undefined;
  const ready = await send({type: 'load', file: new Blob([fs.readFileSync(bin)]), architecture});
  if (ready.type !== 'ready') throw new Error(ready.message);
  const done = await send({type: 'generate', prompt, maxTokens: +tokens, temperature: 0});
  if (done.type !== 'done') throw new Error(done.message);
  process.stdout.write(JSON.stringify(done.text));
})().catch(e => { console.error(e.message); process.exitCode = 1; });
