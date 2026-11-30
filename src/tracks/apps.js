// APPS stdin/stdout problems (harder than HumanEval/MBPP: competition, interview and introductory tasks), answered as
// whole JavaScript programs and judged by the official input/output pairs (src/judge runStdio, sandboxed).
// The pinned file is downloaded once (SHA-256 checked) and the usable problems are cached in the dataset cache dir.
// Only problems with stdin/stdout tests are used (most APPS problems are Python function calls instead).
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { rootPath } from '../config.js';
import { makeSplit } from '../dataset/split.js';
import { runStdio, runTests } from '../judge/run-tests.js';
import { readJson, writeJson, log } from '../util.js';

const SIGNATURE = /def\s+(\w+)\s*\(([^)]*)\)/;

/** Parameter names of a Python `def name(a, b=1, *args)` line (annotations and defaults dropped, self removed). */
export function pythonSignature(starter) {
  const m = String(starter ?? '').match(SIGNATURE);
  if (!m) return null;
  const params = m[2].split(',').map((x) => x.trim().replace(/^\*+/, '').split(/[:=]/)[0].trim()).filter((x) => x && x !== 'self');
  return { name: m[1], params };
}

/**
 * Pure (tested): usable problems from APPS rows, cases capped and sizes bounded.
 *   stdio: whole programs judged on stdin/stdout pairs
 *   fn:    Codewars-style `def name(args)` problems, answered as a JavaScript function of the same name and judged on
 *          JSON arguments/results (LeetCode-style `class Solution` rows are left out: their recorded cases are malformed,
 *          e.g. strings with their quotes inside); cases whose numbers JavaScript cannot hold exactly are dropped
 */
export function usableProblems(rows, { difficulties, maxStatementChars, maxCaseChars, maxCases, minCases, kinds = ['stdio'] }) {
  const out = [];
  for (const r of rows) {
    if (!difficulties.includes(r.difficulty)) continue;
    let io;
    try { io = JSON.parse(r.input_output); } catch { continue; }
    if (!io) continue;
    if (String(r.question).length > maxStatementChars) continue;
    const ins = io.inputs ?? [];
    const outs = io.outputs ?? [];
    if (ins.length !== outs.length || ins.length < minCases) continue;
    if (io.fn_name) {
      if (!kinds.includes('fn') || /class\s+Solution/.test(r.starter_code ?? '')) continue;
      const sig = pythonSignature(r.starter_code);
      if (!sig || sig.name !== io.fn_name || !Array.isArray(ins[0])) continue;
      const cases = ins.map((args, i) => ({ args, output: outs[i] }))
        .filter((c) => Array.isArray(c.args) && c.args.length === sig.params.length)
        .filter((c) => { const j = JSON.stringify(c); return j.length <= maxCaseChars && !/\d{16,}/.test(j); })
        .slice(0, maxCases);
      if (cases.length < minCases) continue;
      out.push({ id: `apps_${r.id}`, kind: 'fn', difficulty: r.difficulty, prompt: String(r.question).trim(), entryPoint: sig.name, params: sig.params, cases });
      continue;
    }
    if (!kinds.includes('stdio')) continue;
    if (![...ins, ...outs].every((x) => typeof x === 'string')) continue;
    const cases = ins.map((input, i) => ({ input, output: outs[i] })).filter((c) => c.input.length + c.output.length <= maxCaseChars).slice(0, maxCases);
    if (cases.length < minCases) continue;
    out.push({ id: `apps_${r.id}`, kind: 'stdio', difficulty: r.difficulty, prompt: String(r.question).trim(), cases });
  }
  return out.sort((a, b) => a.id.localeCompare(b.id));
}

/**
 * Test script for a function problem: every case must return the recorded result (APPS stores most results wrapped
 * in a one-element list, so the unwrapped value counts too); numbers compare within a relative tolerance.
 */
export function fnTestSource(task, tolerance, { countAll = false } = {}) {
  if (countAll) return fnCountingSource(task, tolerance);
  return `const assert = require('node:assert');
const __tol = ${JSON.stringify(tolerance)};
const __eq = (a, b) => {
  if (typeof a === 'number' && typeof b === 'number') return a === b || Math.abs(a - b) <= __tol * Math.max(1, Math.abs(b));
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => __eq(x, b[i]));
  if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b)) {
    const ka = Object.keys(a).sort(); const kb = Object.keys(b).sort();
    return __eq(ka, kb) && ka.every((k) => __eq(a[k], b[k]));
  }
  return a === b;
};
for (const [args, exp] of ${JSON.stringify(task.cases.map((c) => [c.args, c.output]))}) {
  const got = ${task.entryPoint}(...structuredClone(args));
  assert.ok(__eq(got, exp) || (Array.isArray(exp) && exp.length === 1 && __eq(got, exp[0])),
    \`${task.entryPoint}(\${JSON.stringify(args).slice(1, -1)}) returned \${JSON.stringify(got)}, expected \${JSON.stringify(Array.isArray(exp) && exp.length === 1 ? exp[0] : exp)}\`);
}
`;
}

/** Partial-credit variant: every case runs, the count is printed (PARTIAL k/n), and any failure still fails the run. */
function fnCountingSource(task, tolerance) {
  const base = fnTestSource(task, tolerance);
  const head = base.slice(0, base.indexOf('for (const [args, exp]'));
  return `${head}let __ok = 0; let __first = null;
const __cases = ${JSON.stringify(task.cases.map((c) => [c.args, c.output]))};
for (const [args, exp] of __cases) {
  try {
    const got = ${task.entryPoint}(...structuredClone(args));
    if (__eq(got, exp) || (Array.isArray(exp) && exp.length === 1 && __eq(got, exp[0]))) __ok++;
    else __first ??= \`${task.entryPoint}(\${JSON.stringify(args).slice(1, -1)}) returned \${JSON.stringify(got)}\`;
  } catch (e) { __first ??= String(e && e.message || e); }
}
console.log('PARTIAL ' + __ok + '/' + __cases.length);
assert.ok(__ok === __cases.length, __first ?? 'a case failed');
`;
}

async function download(url, sha, file) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`APPS download failed: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const got = crypto.createHash('sha256').update(buf).digest('hex');
  if (got !== sha) throw new Error(`APPS file SHA-256 ${got} does not match the pinned ${sha}`);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, buf);
}

export async function loadApps(cfg) {
  const tc = cfg.tracks.apps;
  const cache = rootPath(cfg, cfg.dataset.cacheDir, tc.cacheFile);
  // the cache is valid only for the same file and the same selection settings
  const key = `${tc.revision}:${crypto.createHash('sha256').update(JSON.stringify([tc.difficulties, tc.kinds, tc.maxStatementChars, tc.maxCaseChars, tc.maxCases, tc.minCases])).digest('hex')}`;
  const cached = readJson(cache, null);
  if (cached?.key === key) return cached.problems;
  const raw = rootPath(cfg, cfg.dataset.cacheDir, tc.rawFile);
  if (!fs.existsSync(raw)) {
    log(`fetching APPS ${tc.revision}`);
    await download(tc.url.replace('{revision}', tc.revision), tc.sha256, raw);
  }
  const rows = fs.readFileSync(raw, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
  const problems = usableProblems(rows, tc);
  writeJson(cache, { key, revision: tc.revision, problems });
  log(`APPS: ${problems.length} usable problems cached (${problems.filter((p) => p.kind === 'fn').length} functions)`);
  return problems;
}

export async function createAppsTrack(cfg, deps = {}) {
  const tc = cfg.tracks.apps;
  const problems = deps.problems ?? (await loadApps(cfg));
  const tpl = rootPath(cfg, cfg.paths.templatesDir);
  const tasks = new Map(problems.map((p) => [p.id, { ...p, entryPoint: p.entryPoint ?? null,
    vars: { prompt: p.prompt, signature: p.kind === 'fn' ? `function ${p.entryPoint}(${p.params.join(', ')}) {` : '' }, keywordText: p.prompt.slice(0, tc.keywordChars) }]));
  const read = (f) => fs.readFileSync(path.join(tpl, f), 'utf8');
  const userTemplates = { stdio: read(tc.solveUserTemplate), fn: read(tc.fnUserTemplate) };
  const systemPrompts = { stdio: fs.readFileSync(rootPath(cfg, tc.stdioSystemPrompt), 'utf8'), fn: fs.readFileSync(rootPath(cfg, tc.fnSystemPrompt), 'utf8') };
  // the split is a pure function of the problem ids and the seed, so every job computes the same one
  const split = makeSplit([...tasks.keys()], tc.split);
  return {
    name: 'apps',
    templates: { solveUser: userTemplates.stdio, reflectUser: '' },
    // problems differ in kind (whole program vs function), so each gets its own instructions
    templateFor: (task) => userTemplates[task.kind],
    systemPromptFor: (task) => systemPrompts[task.kind],
    storeCode: true,
    tasks,
    train: split.train,
    holdout: split.holdout,
    nextTrainTask() { return null; },
    onTrainResult() { return null; },
    // a function problem: the fenced block that defines the function; a program: the first fenced block; else the reply
    extractCode: (reply, task) => {
      const blocks = [...String(reply).matchAll(/```[\w-]*[ \t]*\n([\s\S]*?)(?:```|$)/g)].map((m) => m[1]);
      const defines = (c) => task?.entryPoint && new RegExp(`function\\s+${task.entryPoint}\\s*\\(|(?:const|let|var)\\s+${task.entryPoint}\\s*=`).test(c);
      return `${(blocks.find(defines) ?? blocks[0] ?? String(reply)).trim()}\n`;
    },
    // opts.countAll: also report how many cases passed (passedCases / totalCases), for partial-credit rewards
    judge: async (code, task, opts = {}) => {
      if (task.kind !== 'fn') return runStdio(code, task.cases, cfg.judge, opts);
      const res = await runTests(code, fnTestSource(task, tc.floatTolerance, opts), cfg.judge);
      if (!opts.countAll) return res;
      const m = String(res.output).match(/PARTIAL (\d+)\/(\d+)/);
      return { ...res, passedCases: res.type === 'pass' ? task.cases.length : Number(m?.[1] ?? 0), totalCases: task.cases.length };
    },
  };
}
