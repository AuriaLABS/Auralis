'use strict';
// node web/checks/encode-worker.cjs MODEL.bin TEXT
// Token ids of TEXT with the browser worker, as JSON, to compare with
// `auralis bytebpe encode MODEL.bin TEXT`.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const [bin, text] = process.argv.slice(2);
const self = { postMessage: () => {} };
const {header} = vm.runInThisContext(
  '(self => {\n' + fs.readFileSync(path.join(__dirname, '../dist/auralis-worker.js'), 'utf8') + '\nreturn {header}})')(self);
const data = fs.readFileSync(bin);
const head = header(data.buffer.slice(data.byteOffset, data.byteOffset + Math.min(data.length, 16 * 1024 * 1024)));
process.stdout.write(JSON.stringify(head.encode(text)));
