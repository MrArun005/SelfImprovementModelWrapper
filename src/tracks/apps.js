// APPS stdin/stdout problems (harder than HumanEval/MBPP: competition, interview and introductory tasks), answered as
// whole JavaScript programs and judged by the official input/output pairs (src/judge runStdio, sandboxed).
// The pinned file is downloaded once (SHA-256 checked) and the usable problems are cached in the dataset cache dir.
// Only problems with stdin/stdout tests are used (most APPS problems are Python function calls instead).
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { rootPath } from '../config.js';
import { makeSplit } from '../dataset/split.js';
import { runStdio } from '../judge/run-tests.js';
import { readJson, writeJson, log } from '../util.js';

/** Pure (tested): usable stdin/stdout problems from APPS rows, with their cases capped and sizes bounded. */
export function usableProblems(rows, { difficulties, maxStatementChars, maxCaseChars, maxCases, minCases }) {
  const out = [];
  for (const r of rows) {
    if (!difficulties.includes(r.difficulty)) continue;
    let io;
    try { io = JSON.parse(r.input_output); } catch { continue; }
    if (!io || io.fn_name) continue;
    const ins = io.inputs ?? [];
    const outs = io.outputs ?? [];
    if (ins.length !== outs.length || ins.length < minCases) continue;
    if (![...ins, ...outs].every((x) => typeof x === 'string')) continue;
    if (String(r.question).length > maxStatementChars) continue;
    const cases = ins.map((input, i) => ({ input, output: outs[i] })).filter((c) => c.input.length + c.output.length <= maxCaseChars).slice(0, maxCases);
    if (cases.length < minCases) continue;
    out.push({ id: `apps_${r.id}`, difficulty: r.difficulty, prompt: String(r.question).trim(), cases });
  }
  return out.sort((a, b) => a.id.localeCompare(b.id));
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
  const cached = readJson(cache, null);
  if (cached?.revision === tc.revision) return cached.problems;
  const raw = rootPath(cfg, cfg.dataset.cacheDir, tc.rawFile);
  if (!fs.existsSync(raw)) {
    log(`fetching APPS ${tc.revision}`);
    await download(tc.url.replace('{revision}', tc.revision), tc.sha256, raw);
  }
  const rows = fs.readFileSync(raw, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
  const problems = usableProblems(rows, tc);
  writeJson(cache, { revision: tc.revision, problems });
  log(`APPS: ${problems.length} usable stdin/stdout problems cached`);
  return problems;
}

export async function createAppsTrack(cfg, deps = {}) {
  const tc = cfg.tracks.apps;
  const problems = deps.problems ?? (await loadApps(cfg));
  const tpl = rootPath(cfg, cfg.paths.templatesDir);
  const tasks = new Map(problems.map((p) => [p.id, { ...p, entryPoint: null, vars: { prompt: p.prompt }, keywordText: p.prompt.slice(0, tc.keywordChars) }]));
  // the split is a pure function of the problem ids and the seed, so every job computes the same one
  const split = makeSplit([...tasks.keys()], tc.split);
  return {
    name: 'apps',
    templates: { solveUser: fs.readFileSync(path.join(tpl, tc.solveUserTemplate), 'utf8'), reflectUser: '' },
    storeCode: true,
    tasks,
    train: split.train,
    holdout: split.holdout,
    nextTrainTask() { return null; },
    onTrainResult() { return null; },
    // the first fenced block (whole program), else the whole reply
    extractCode: (reply) => `${(String(reply).match(/```[\w-]*[ \t]*\n([\s\S]*?)(?:```|$)/)?.[1] ?? String(reply)).trim()}\n`,
    judge: (code, task) => runStdio(code, task.cases, cfg.judge),
  };
}
