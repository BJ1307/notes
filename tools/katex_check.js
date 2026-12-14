// 用站里自带的 KaTeX 逐个编译页面里的公式，找出渲染会报错的公式。
// 用法：node tools/katex_check.js problems/<题>/index.qmd [...]   最后一行输出 "errors N"，必须是 0。
const path = require('path');
const fs = require('fs');
const katex = require(path.join(__dirname, '..', 'assets', 'katex', 'katex.min.js'));
let bad = 0;
for (const f of process.argv.slice(2)) {
  let t = fs.readFileSync(f, 'utf8');
  t = t.replace(/```[\s\S]*?```/g, '');
  const disp = [...t.matchAll(/\$\$([\s\S]*?)\$\$/g)].map(m => [m[1], true]);
  const rest = t.replace(/\$\$[\s\S]*?\$\$/g, '');
  const inl = [...rest.matchAll(/(?<![\\$])\$([^$\n]+?)\$/g)].map(m => [m[1], false]);
  for (const [src, d] of [...disp, ...inl]) {
    try { katex.renderToString(src, {displayMode: d, throwOnError: true, strict: 'ignore'}); }
    catch (e) { bad++; console.log(f.split('/').slice(-2)[0], '::', e.message.slice(0, 120), '::', src.trim().slice(0, 60)); }
  }
}
console.log('errors', bad);
