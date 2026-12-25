// The support page's own amount reader (site/js/support.js): cents, a minus or letters never become a larger payment.
// Usage: node tools/support_amount_check.mjs
import { readFileSync } from 'node:fs';
const js = readFileSync(new URL('../site/js/support.js', import.meta.url), 'utf8');
const source = js.match(/function parse\(text\) \{[\s\S]*?\n  \}/)[0];
const parse = new Function(`${source}; return parse;`)();
let failed = 0;
for (const [text, want] of [['7.50', NaN], ['$5.00', 5], ['25.0', 25], ['-20', NaN], ['7', 7], ['$1,500', 1500], ['', 0], ['7.', 7], ['ten', NaN]]) {
  const got = parse(text), ok = Object.is(got, want);
  if (!ok) failed += 1;
  console.log(`${ok ? 'ok  ' : 'FAIL'} "${text}" reads as ${got}${ok ? '' : `, expected ${want}`}`);
}
process.exit(failed ? 1 : 0);
