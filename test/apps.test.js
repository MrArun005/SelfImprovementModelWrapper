// The harder problem set: only APPS stdin/stdout problems are used, cases are capped and bounded, and the stdin/stdout
// judge passes only programs that print the expected tokens for every case (sandboxed like every other judge run).
import test from 'node:test';
import assert from 'node:assert/strict';
import { loadConfig } from '../src/config.js';
import { usableProblems } from '../src/tracks/apps.js';
import { runStdio, tokens } from '../src/judge/run-tests.js';

const cfg = loadConfig({ env: {} });
const opts = { difficulties: ['interview'], maxStatementChars: 100, maxCaseChars: 20, maxCases: 2, minCases: 1 };
const row = (id, io, extra = {}) => ({ id, difficulty: 'interview', question: 'Q', input_output: JSON.stringify(io), ...extra });

test('usableProblems keeps stdin/stdout problems only, caps and bounds the cases', () => {
  const rows = [
    row(1, { inputs: ['1\n', '2\n', '3\n'], outputs: ['1\n', '2\n', '3\n'] }),
    row(2, { fn_name: 'f', inputs: [[1]], outputs: [[1]] }),
    row(3, { inputs: ['1'], outputs: ['1'] }, { difficulty: 'competition' }),
    row(4, { inputs: ['x'.repeat(50)], outputs: ['1'] }),
    row(5, { inputs: ['1'], outputs: ['1'] }, { question: 'Q'.repeat(200) }),
    { id: 6, difficulty: 'interview', question: 'Q', input_output: 'not json' },
  ];
  const p = usableProblems(rows, opts);
  assert.deepEqual(p.map((x) => x.id), ['apps_1']);
  assert.equal(p[0].cases.length, 2);
});

test('runStdio: right tokens pass, wrong tokens fail, crashes error, loops time out, writes are blocked', async () => {
  const add = 'const s=require("fs").readFileSync(0,"utf8").trim().split(/\\s+/).map(Number);console.log(s[0]+s[1]);';
  assert.equal((await runStdio(add, [{ input: '2 3\n', output: '5\n' }, { input: '1 1', output: '  2 ' }], cfg.judge)).type, 'pass');
  assert.equal((await runStdio(add, [{ input: '2 3\n', output: '6' }], cfg.judge)).type, 'fail');
  assert.equal((await runStdio('throw new Error("x")', [{ input: '', output: '' }], cfg.judge)).type, 'error');
  assert.equal((await runStdio('require("fs").writeFileSync("/tmp/sic-should-not-exist","1")', [{ input: '', output: '' }], cfg.judge)).type, 'error');
  assert.equal((await runStdio('while(true){}', [{ input: '', output: '' }], { ...cfg.judge, timeoutMs: 500 })).type, 'timeout');
  assert.deepEqual(tokens(' a\n b  c\n'), ['a', 'b', 'c']);
});

test('profile rsi-7b-hard runs the loop on APPS with its own state, prompt and exam (no extra exam problems from train)', () => {
  const p = loadConfig({ env: { SIC_PROFILE: 'rsi-7b-hard' } });
  assert.equal(p.rsi.track, 'apps');
  assert.equal(p.rsi.evalExtraFromTrain, 0);
  assert.notEqual(p.rsi.stateDir, loadConfig({ env: { SIC_PROFILE: 'rsi-7b' } }).rsi.stateDir);
  assert.match(p.paths.seedPrompt, /stdio/);
});

test('APPS function problems: Codewars-style signatures only, JS-safe numbers, judged by a deep-equal test script', async () => {
  const { pythonSignature, fnTestSource } = await import('../src/tracks/apps.js');
  assert.deepEqual(pythonSignature('def f(a, b: int = 2, *rest):'), { name: 'f', params: ['a', 'b', 'rest'] });
  assert.deepEqual(pythonSignature('class Solution:\n    def g(self, x):'), { name: 'g', params: ['x'] });
  const fnRow = (id, starter, io) => ({ id, difficulty: 'interview', question: 'Q', starter_code: starter, input_output: JSON.stringify(io) });
  const p = usableProblems([
    fnRow(1, 'def f(a, b):', { fn_name: 'f', inputs: [[1, 2], [3, 4]], outputs: [[3], [7]] }),
    fnRow(2, 'class Solution:\n    def f(self, a):', { fn_name: 'f', inputs: [[1]], outputs: [[1]] }),
    fnRow(3, 'def f(a):', { fn_name: 'f', inputs: [[12345678901234567890]], outputs: [[1]] }),
    fnRow(4, 'def g(a):', { fn_name: 'f', inputs: [[1]], outputs: [[1]] }),
  ], { ...opts, maxCaseChars: 200, kinds: ['stdio', 'fn'] });
  assert.deepEqual(p.map((x) => x.id), ['apps_1']);
  assert.equal(p[0].kind, 'fn');
  const { runTests } = await import('../src/judge/run-tests.js');
  const tests = fnTestSource(p[0], 1e-6);
  assert.equal((await runTests('function f(a, b) { return a + b; }', tests, cfg.judge)).type, 'pass');
  assert.equal((await runTests('function f(a, b) { return [a + b]; }', tests, cfg.judge)).type, 'pass', 'wrapped result counts');
  assert.equal((await runTests('function f(a, b) { return a - b; }', tests, cfg.judge)).type, 'fail');
});
