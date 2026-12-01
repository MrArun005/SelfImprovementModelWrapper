// Recursive self-improvement rounds (see src/rsi/core.js and .github/workflows/rsi.yml). One subcommand per job:
//   node src/rsi/cli.js plan                                          -> GITHUB_OUTPUT lines for this round
//   node src/rsi/cli.js search  --round=r --shard=i --model=<served name> --out=<file>
//   node src/rsi/cli.js exam    --model-round=m --shard=i --model=<served name> --out=<file>
//   node src/rsi/cli.js prepare --round=r --search-dir=<dir> --out=<dir> --base-dir=<hf dir>
//   node src/rsi/cli.js record  --round=r --run-id=<id> --search-dir=<dir> --exam-dir=<dir> --train-dir=<dir>
// search and exam run model-written code in the sandbox (src/judge); they need no credentials.
import fs from 'node:fs';
import path from 'node:path';
import { loadConfig, rootPath } from '../config.js';
import { variantConfig } from '../variants.js';
import { createTrack } from '../tracks/index.js';
import { createLLM } from '../llm/index.js';
import { buildMessages } from '../agent/solve.js';
import { completionFor } from '../finetune/prepare.js';
import { argValue, hash32, log, writeJson, seededShuffle, MS_PER_MINUTE } from '../util.js';
import { rsiSplit, rsiShardOf, planRound, sampleSeed, selectTraining, passAt1, compareModels, rsiVerdict } from './core.js';
import { rsiReport } from './report.js';

const readJsonl = (f) => (fs.existsSync(f) ? fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []);
const writeJsonl = (f, rows) => { fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : '')); };
const jsonlIn = (dir) => (dir && fs.existsSync(dir) ? fs.readdirSync(dir, { recursive: true }).filter((f) => f.endsWith('.jsonl')).sort().flatMap((f) => readJsonl(path.join(dir, f))) : []);

export function rsiFiles(cfg) {
  const dir = rootPath(cfg, cfg.rsi.stateDir);
  const f = cfg.rsi.files;
  return { dir, rounds: path.join(dir, f.rounds), solutions: path.join(dir, f.solutions), search: path.join(dir, f.searchStats), exam: path.join(dir, f.exam), report: rootPath(cfg, cfg.rsi.reportFile) };
}

async function setup(cfg, model, deps = {}) {
  const vc = variantConfig(cfg, cfg.rsi.promptVariant);
  // rsi.track (optional) runs the loop on another problem set with the same prompt variant (e.g. APPS)
  const runCfg = { ...vc, track: cfg.rsi.track ?? vc.track, llm: { ...vc.llm, model } };
  const track = deps.track ?? (await createTrack(runCfg, deps));
  const split = rsiSplit(track.train, track.holdout, cfg.rsi);
  const llm = deps.llm ?? createLLM(runCfg, deps);
  const sys = fs.readFileSync(rootPath(cfg, cfg.paths.seedPrompt), 'utf8');
  // a track may give each problem its own instructions (e.g. APPS: whole programs vs functions)
  const messagesFor = (task) => buildMessages({ systemPrompt: track.systemPromptFor?.(task) ?? sys, userTemplate: track.templateFor?.(task) ?? track.templates.solveUser, problem: task, lessons: [], skills: [], cfg: vc });
  return { track, split, llm, messagesFor };
}

/**
 * A request that still fails after the client's retries (e.g. an answer that runs past the time limit on a slow CPU)
 * counts as an empty answer, i.e. a failed attempt, instead of ending the whole job. Counted in the job log.
 */
let lostRequests = 0;
async function chatOrEmpty(llm, messages, opts) {
  try {
    return await llm.chat(messages, opts);
  } catch (err) {
    lostRequests++;
    log(`request lost (${lostRequests} so far), counted as a failed attempt: ${String(err.message ?? err).split('\n')[0]}`);
    return '';
  }
}

/** k samples per problem of this shard of the search pool; every sample judged by the train problem's tests. */
export async function searchShard(cfg, { round, shard, model, out, deps = {} }) {
  const s = cfg.rsi.search;
  const { track, split, llm, messagesFor } = await setup(cfg, model, deps);
  // rsi.search.select: search only problems another loop recorded as sometimes solved (as GRPO's problem choice)
  let chosen = split.pool;
  if (s.select) {
    const stats = readJsonl(path.join(rootPath(cfg, s.select.from), cfg.rsi.files.searchStats));
    chosen = grpoProblems(split.pool, split.exam, stats, { ...s.select, seed: s.select.seed + round }).ids;
  }
  const ids = chosen.filter((id) => rsiShardOf(id, s.shards) === shard);
  const exam = new Set(split.exam);
  const deadline = (deps.now?.() ?? Date.now()) + s.maxMinutes * MS_PER_MINUTE;
  const rows = [];
  let samples = 0;
  for (const id of ids) {
    if ((deps.now?.() ?? Date.now()) > deadline) break;
    if (exam.has(id)) throw new Error(`exam problem ${id} selected for search`);
    const task = track.tasks.get(id);
    const passing = [];
    const failing = []; // kept only for preference training (rsi.search.keepFailures)
    for (let k = 0; k < s.samples; k++) {
      const reply = await chatOrEmpty(llm, messagesFor(task), { temperature: s.temperature, seed: sampleSeed(cfg.llm.seed, cfg.llm.trainSeedRange, 'rsi-search', id, k, round), meta: { kind: 'rsi-search', problemId: id } });
      samples++;
      const code = track.extractCode(reply, task);
      if ((await track.judge(code, task)).type === 'pass') passing.push(code);
      else if (s.keepFailures && failing.length < s.keepFailures) failing.push(code);
    }
    const passFraction = passing.length / s.samples;
    rows.push({ kind: 'stat', round, problemId: id, samples: s.samples, passed: passing.length, passFraction, model });
    for (const code of failing) rows.push({ kind: 'failure', round, problemId: id, result: 'fail', passFraction, code, model });
    const kept = new Set();
    for (const code of passing) {
      const norm = code.replace(/\s+/g, ' ').trim();
      if (kept.has(norm) || kept.size >= s.keepPerProblem) continue;
      kept.add(norm);
      rows.push({ kind: 'solution', round, problemId: id, result: 'pass', passFraction, code, model });
    }
    writeJsonl(out, rows); // after every problem: a job that hits its time limit keeps what it found
  }
  writeJsonl(out, rows);
  const stats = rows.filter((r) => r.kind === 'stat');
  const summary = { round, shard, problems: ids.length, searched: stats.length, samples, solved: stats.filter((r) => r.passed > 0).length };
  log(`rsi search ${JSON.stringify(summary)}`);
  return summary;
}

/** The exam: n independent single attempts per exam problem (no search, no tests shown), same seeds for every model. */
export async function examShard(cfg, { modelRound, shard, model, out, deps = {} }) {
  const e = cfg.rsi.eval;
  const { track, split, llm, messagesFor } = await setup(cfg, model, deps);
  const ids = split.exam.filter((id) => rsiShardOf(id, e.shards) === shard);
  const deadline = (deps.now?.() ?? Date.now()) + e.maxMinutes * MS_PER_MINUTE;
  const rows = [];
  for (const id of ids) {
    if ((deps.now?.() ?? Date.now()) > deadline) break;
    const task = track.tasks.get(id);
    let passed = 0;
    for (let k = 0; k < e.samples; k++) {
      const reply = await chatOrEmpty(llm, messagesFor(task), { temperature: e.temperature, seed: sampleSeed(cfg.llm.seed, cfg.llm.trainSeedRange, 'rsi-exam', id, k), meta: { kind: 'rsi-exam', problemId: id } });
      if ((await track.judge(track.extractCode(reply, task), task)).type === 'pass') passed++;
    }
    rows.push({ modelRound, problemId: id, samples: e.samples, passed, model });
    writeJsonl(out, rows);
  }
  writeJsonl(out, rows);
  log(`rsi exam model r${modelRound} shard ${shard}: ${rows.length}/${ids.length} problems, pass@1 ${(rows.reduce((a, r) => a + r.passed / r.samples, 0) / Math.max(1, rows.length)).toFixed(3)}`); // allow-number: display precision
  return rows;
}

/** Training set for round r: every verified search solution so far (committed rounds + this round's shards). */
export async function prepareRound(cfg, { round, searchDir, outDir, baseDir, deps = {} }) {
  const rsi = cfg.rsi;
  const ft = cfg.finetune;
  const { track, split, messagesFor } = await setup(cfg, cfg.llm.model, deps);
  if (rsi.trainer === 'awr') return prepareAwr(cfg, { round, outDir, baseDir, searchDir, split, track, messagesFor, initAdapterDir: deps.initAdapterDir });
  if (rsi.trainer === 'dpo') return prepareDpo(cfg, { round, outDir, baseDir, searchDir, split, track, messagesFor });
  if (rsi.trainer === 'grpo') return prepareGrpo(cfg, { round, outDir, baseDir, track, split, messagesFor, initAdapterDir: deps.initAdapterDir });
  const files = rsiFiles(cfg);
  const earlier = rsi.data.cumulative ? readJsonl(files.solutions).filter((r) => r.round < round) : [];
  const fresh = jsonlIn(searchDir).filter((r) => r.kind === 'solution').map((r) => ({ ...r, round }));
  const sel = selectTraining([...earlier, ...fresh], { pool: split.pool, exam: split.exam, ...rsi.data, seed: rsi.data.seed + round });
  if (sel.leaked) throw new Error(`${sel.leaked} exam-problem rows reached the training data`);
  const lines = sel.examples.map((x) => JSON.stringify({ problemId: x.problemId, messages: messagesFor(track.tasks.get(x.problemId)), completion: completionFor(x.code, ft.completionFence) }));
  fs.mkdirSync(outDir, { recursive: true });
  const datasetFile = path.join(outDir, ft.datasetFile);
  fs.writeFileSync(datasetFile, lines.length ? `${lines.join('\n')}\n` : '');
  const manifest = { round, examples: sel.examples.length, problems: sel.problems, hardProblems: sel.hardProblems, freshSolutions: fresh.length,
    earlierSolutions: earlier.length, examLeaks: sel.leaked, datasetHash: hash32(lines.join('\n')), baseModel: ft.baseModel, baseRevision: ft.baseRevision };
  writeJson(path.join(outDir, ft.settingsFile), {
    ...ft.train, ...rsi.train, seed: ft.seed + round, baseDir: path.resolve(baseDir), datasetFile: path.resolve(datasetFile),
    adapterDir: path.resolve(outDir, ft.adapterDir), metricsFile: path.resolve(outDir, ft.metricsFile),
    mergedDir: path.resolve(outDir, ft.mergedDir), mergedDtype: ft.mergedDtype, checkpointDir: path.resolve(outDir, ft.checkpointDir),
  });
  writeJson(path.join(outDir, ft.manifestFile), manifest);
  log(`rsi round ${round} training set: ${JSON.stringify(manifest)}`);
  return manifest;
}

/**
 * Reinforcement learning (GRPO) instead of imitation: the model samples answers to search-pool problems during
 * training and is rewarded when the problem's tests pass (tools/finetune/grpo.py; reward = `cli.js judge`).
 * Problems it sometimes solves (0 < pass rate < 1 in another loop's recorded search, rsi.grpo.problemsFrom) carry the
 * learning signal, so they are used when that record exists; exam problems are never used.
 */
export function grpoProblems(pool, exam, stats, { minPassFraction, maxPassFraction, maxProblems, seed }) {
  const examSet = new Set(exam);
  const latest = new Map();
  for (const r of [...stats].sort((a, b) => a.round - b.round)) latest.set(r.problemId, r.passFraction);
  const poolSet = new Set(pool.filter((id) => !examSet.has(id)));
  const informative = [...latest].filter(([id, pf]) => poolSet.has(id) && pf >= minPassFraction && pf <= maxPassFraction).map(([id]) => id).sort();
  const chosen = informative.length ? informative : [...poolSet].sort();
  return { ids: seededShuffle(chosen, seed).slice(0, maxProblems), fromRecord: informative.length > 0 };
}

/**
 * Preference pairs from one round of search (pure, tested): for every search-pool problem with at least one passing
 * and one failing sample, the passing code is "chosen" and a failing one "rejected" for the same prompt.
 */
export function preferencePairs(rows, { pool, exam, maxPairs, pairsPerProblem, seed }) {
  const poolSet = new Set(pool);
  const examSet = new Set(exam);
  const by = new Map();
  for (const r of rows) {
    if (examSet.has(r.problemId) || !poolSet.has(r.problemId) || typeof r.code !== 'string') continue;
    const e = by.get(r.problemId) ?? { pass: [], fail: [] };
    if (r.kind === 'solution') e.pass.push(r.code);
    if (r.kind === 'failure') e.fail.push(r.code);
    by.set(r.problemId, e);
  }
  const pairs = [];
  for (const [problemId, e] of [...by].sort((a, b) => a[0].localeCompare(b[0]))) {
    for (let k = 0; k < Math.min(pairsPerProblem, e.pass.length, e.fail.length); k++) pairs.push({ problemId, chosen: e.pass[k], rejected: e.fail[k] });
  }
  return seededShuffle(pairs, seed).slice(0, maxPairs);
}

/**
 * Policy-gradient samples from one round of search (pure, tested): each kept attempt gets the advantage
 * (reward - p) / sqrt(p (1 - p)) of its problem, where p is the problem's pass rate in that search; problems the model
 * always or never solved carry no signal and are skipped. Passing attempts come first, then the cap applies.
 */
export function advantageSamples(rows, { pool, exam, maxSamples, maxAdvantage, seed }) {
  const poolSet = new Set(pool);
  const examSet = new Set(exam);
  const rate = new Map(rows.filter((r) => r.kind === 'stat').map((r) => [r.problemId, r.passFraction]));
  const out = [];
  for (const r of rows) {
    if (r.kind !== 'solution' && r.kind !== 'failure') continue;
    if (examSet.has(r.problemId) || !poolSet.has(r.problemId) || typeof r.code !== 'string') continue;
    const p = rate.get(r.problemId);
    if (!(p > 0 && p < 1)) continue;
    const reward = r.kind === 'solution' ? 1 : 0;
    const a = (reward - p) / Math.sqrt(p * (1 - p));
    out.push({ problemId: r.problemId, code: r.code, advantage: Math.max(-maxAdvantage, Math.min(maxAdvantage, a)) });
  }
  return seededShuffle(out, seed).slice(0, maxSamples);
}

async function prepareAwr(cfg, { round, outDir, baseDir, searchDir, split, track, messagesFor, initAdapterDir }) {
  const ft = cfg.finetune;
  const w = cfg.rsi.awr;
  const samples = advantageSamples(jsonlIn(searchDir), { pool: split.pool, exam: split.exam, ...w, seed: w.seed + round });
  fs.mkdirSync(outDir, { recursive: true });
  const file = path.join(outDir, w.samplesFile);
  fs.writeFileSync(file, samples.map((x) => JSON.stringify({ problemId: x.problemId, messages: messagesFor(track.tasks.get(x.problemId)),
    completion: completionFor(x.code, ft.completionFence), advantage: x.advantage })).join('\n') + (samples.length ? '\n' : ''));
  const manifest = { round, trainer: 'awr', examples: samples.length, problems: new Set(samples.map((x) => x.problemId)).size,
    positive: samples.filter((x) => x.advantage > 0).length, hardProblems: 0, examLeaks: 0, continuedFromPreviousRound: Boolean(initAdapterDir),
    baseModel: ft.baseModel, baseRevision: ft.baseRevision };
  writeJson(path.join(outDir, ft.settingsFile), {
    ...w.train, seed: ft.seed + round, baseDir: path.resolve(baseDir), samplesFile: path.resolve(file), initAdapterDir: initAdapterDir ? path.resolve(initAdapterDir) : null,
    adapterDir: path.resolve(outDir, ft.adapterDir), metricsFile: path.resolve(outDir, ft.metricsFile),
    mergedDir: path.resolve(outDir, ft.mergedDir), mergedDtype: ft.mergedDtype, dtype: w.train.dtype,
  });
  writeJson(path.join(outDir, ft.manifestFile), manifest);
  log(`rsi round ${round} AWR samples: ${JSON.stringify(manifest)}`);
  return manifest;
}

async function prepareDpo(cfg, { round, outDir, baseDir, searchDir, split, track, messagesFor }) {
  const ft = cfg.finetune;
  const d = cfg.rsi.dpo;
  const rows = jsonlIn(searchDir);
  const pairs = preferencePairs(rows, { pool: split.pool, exam: split.exam, ...d, seed: d.seed + round });
  fs.mkdirSync(outDir, { recursive: true });
  const file = path.join(outDir, d.pairsFile);
  fs.writeFileSync(file, pairs.map((p) => JSON.stringify({ problemId: p.problemId, messages: messagesFor(track.tasks.get(p.problemId)),
    chosen: completionFor(p.chosen, ft.completionFence), rejected: completionFor(p.rejected, ft.completionFence) })).join('\n') + (pairs.length ? '\n' : ''));
  const manifest = { round, trainer: 'dpo', examples: pairs.length, problems: new Set(pairs.map((p) => p.problemId)).size, hardProblems: 0, examLeaks: 0,
    baseModel: ft.baseModel, baseRevision: ft.baseRevision };
  writeJson(path.join(outDir, ft.settingsFile), {
    ...ft.train, ...cfg.rsi.train, ...d.train, seed: ft.seed + round, baseDir: path.resolve(baseDir), pairsFile: path.resolve(file),
    adapterDir: path.resolve(outDir, ft.adapterDir), metricsFile: path.resolve(outDir, ft.metricsFile), outputDir: path.resolve(outDir, d.outputDir),
    mergedDir: path.resolve(outDir, ft.mergedDir), mergedDtype: ft.mergedDtype,
  });
  writeJson(path.join(outDir, ft.manifestFile), manifest);
  log(`rsi round ${round} DPO pairs: ${JSON.stringify(manifest)}`);
  return manifest;
}

async function prepareGrpo(cfg, { round, outDir, baseDir, split, track, messagesFor, initAdapterDir }) {
  const ft = cfg.finetune;
  const g = cfg.rsi.grpo;
  const statsFile = path.join(rootPath(cfg, g.problemsFrom), cfg.rsi.files.searchStats);
  let records = readJsonl(statsFile).map((r) => ({ ...r, round: 0 }));
  // adaptive curriculum: this loop's own per-problem pass rates from its earlier rounds override the starting record,
  // so each round trains where the CURRENT model is sometimes right
  if (g.adaptive) records = [...records, ...readJsonl(rsiFiles(cfg).search)];
  const { ids, fromRecord } = grpoProblems(split.pool, split.exam, records, { ...g, seed: g.seed + round });
  fs.mkdirSync(outDir, { recursive: true });
  const promptsFile = path.join(outDir, g.promptsFile);
  fs.writeFileSync(promptsFile, ids.map((id) => JSON.stringify({ problemId: id, messages: messagesFor(track.tasks.get(id)) })).join('\n') + (ids.length ? '\n' : ''));
  const manifest = { round, trainer: 'grpo', continuedFromPreviousRound: Boolean(initAdapterDir), examples: ids.length, problems: ids.length, hardProblems: fromRecord ? ids.length : 0, problemsFromRecord: fromRecord,
    examLeaks: 0, baseModel: ft.baseModel, baseRevision: ft.baseRevision };
  writeJson(path.join(outDir, ft.settingsFile), {
    ...g.train, seed: ft.seed + round, baseDir: path.resolve(baseDir), promptsFile: path.resolve(promptsFile), repoDir: rootPath(cfg),
    adapterDir: path.resolve(outDir, ft.adapterDir), metricsFile: path.resolve(outDir, ft.metricsFile), outputDir: path.resolve(outDir, g.outputDir),
    mergedDir: path.resolve(outDir, ft.mergedDir), mergedDtype: ft.mergedDtype, dtype: g.train.dtype,
    rewardMode: g.rewardMode ?? 'pass', partialScale: g.partialScale ?? 0, problemStatsFile: path.resolve(outDir, g.problemStatsFile ?? 'grpo-problem-stats.jsonl'),
    ...(initAdapterDir ? { initAdapterDir: path.resolve(initAdapterDir) } : {}),
  });
  writeJson(path.join(outDir, ft.manifestFile), manifest);
  log(`rsi round ${round} GRPO problems: ${JSON.stringify(manifest)}`);
  return manifest;
}

/** Judge model replies (one JSON line each: {problemId, reply}) with the track's own judge; prints one JSON line each. */
export async function judgeReplies(cfg, lines, deps = {}, { examOnly = false, partial = false } = {}) {
  const { track, split } = await setup(cfg, cfg.llm.model, deps);
  const exam = new Set(split.exam);
  const out = new Array(lines.length);
  let next = 0;
  const worker = async () => {
    while (next < lines.length) {
      const i = next++;
      const { problemId, reply } = lines[i];
      const task = track.tasks.get(problemId);
      // training rewards may never judge exam problems; an outside benchmark may judge ONLY exam problems
      const allowed = task && (examOnly ? exam.has(problemId) : !exam.has(problemId));
      if (!allowed) { out[i] = { problemId, pass: false, reason: !task ? 'unknown problem' : examOnly ? 'not an exam problem' : 'exam problem' }; continue; }
      const res = await track.judge(track.extractCode(reply, task), task, partial ? { countAll: true } : {});
      out[i] = { problemId, pass: res.type === 'pass', result: res.type,
        ...(partial ? { fraction: res.type === 'pass' ? 1 : (res.totalCases ? res.passedCases / res.totalCases : 0) } : {}) };
    }
  };
  await Promise.all(Array.from({ length: cfg.rsi.grpo?.judgeConcurrency ?? cfg.rsi.judgeConcurrency }, worker));
  return out;
}

const statsOpts = (cfg, salt) => ({ resamples: cfg.stats.bootstrapResamples, confidence: cfg.stats.confidence, seed: cfg.stats.seed + hash32(salt) % cfg.llm.trainSeedRange });

/** Pure-ish: fold one finished round into the recorded state; returns the new state (nothing written). */
export function foldRound(cfg, state, { round, runId, ts, searchModel, searchRows, examRows, manifest, metrics }) {
  const stats = searchRows.filter((r) => r.kind === 'stat').map((r) => ({ ...r, round }));
  const sols = searchRows.filter((r) => r.kind === 'solution').map((r) => ({ ...r, round }));
  const exam = [...state.exam.filter((r) => !examRows.some((x) => x.modelRound === r.modelRound)), ...examRows];
  const of = (m) => passAt1(exam.filter((r) => r.modelRound === m));
  const cur = of(round);
  const summary = {
    round, runId, ts, searchModel,
    search: { problems: stats.length, solved: stats.filter((r) => r.passed > 0).length, meanPassFraction: stats.length ? stats.reduce((a, r) => a + r.passFraction, 0) / stats.length : null, solutionsKept: sols.length },
    data: manifest ?? null,
    train: metrics ?? null,
    exam: { problems: cur.size, passAt1: cur.size ? [...cur.values()].reduce((a, b) => a + b, 0) / cur.size : null },
    vsBase: compareModels(of(0), cur, statsOpts(cfg, `rsi-base-${round}`)),
    vsPrevious: compareModels(of(round - 1), cur, statsOpts(cfg, `rsi-prev-${round}`)),
  };
  // extra paired comparisons declared in config (e.g. a pre-registered follow-up: round 3 vs round 1)
  for (const ref of cfg.rsi.compareAlsoTo ?? []) {
    if (ref < round) (summary.vsRound ??= {})[ref] = compareModels(of(ref), cur, statsOpts(cfg, `rsi-r${ref}-${round}`));
  }
  const base = of(0);
  return {
    rounds: [...state.rounds.filter((r) => r.round !== round), summary].sort((a, b) => a.round - b.round),
    solutions: [...state.solutions.filter((r) => r.round !== round), ...sols],
    search: [...state.search.filter((r) => r.round !== round), ...stats],
    exam,
    baseExam: { problems: base.size, passAt1: base.size ? [...base.values()].reduce((a, b) => a + b, 0) / base.size : null },
  };
}

async function main() {
  const cfg = loadConfig();
  const [cmd] = process.argv.slice(2);
  const arg = (k) => argValue(process.argv, k);
  const num = (k) => { const v = Number(arg(k)); if (!Number.isInteger(v)) throw new Error(`--${k}=<integer> required`); return v; };
  const files = rsiFiles(cfg);
  const rounds = fs.existsSync(files.rounds) ? JSON.parse(fs.readFileSync(files.rounds, 'utf8')) : [];
  if (cmd === 'plan') {
    const p = planRound(cfg.rsi, rounds, cfg.llm.model);
    const out = { ...p, trainer: cfg.rsi.trainer ?? 'sft', enabled: String(Boolean(cfg.rsi.enabled)), search_minutes: cfg.rsi.search.jobMinutes, exam_minutes: cfg.rsi.eval.jobMinutes, train_minutes: cfg.rsi.trainJobMinutes,
      artifact_prefix: cfg.rsi.artifactPrefix, retention_days: cfg.rsi.artifactRetentionDays, state_dir: cfg.rsi.stateDir, report_file: cfg.rsi.reportFile, max_parallel: cfg.rsi.maxParallel };
    for (const [k, v] of Object.entries(out)) {
      if (/[\r\n]/.test(String(v))) throw new Error(`value for ${k} contains a newline`);
      console.log(`${k}=${v}`);
    }
    return null;
  }
  // load (and cache) the problem set once, before parallel steps that would race writing the cache
  if (cmd === 'prefetch') { const { track, split } = await setup(cfg, cfg.llm.model); log(`${track.tasks.size} problems: ${split.pool.length} search pool, ${split.exam.length} exam`); return null; }
  if (cmd === 'search') return searchShard(cfg, { round: num('round'), shard: num('shard'), model: arg('model'), out: arg('out') });
  if (cmd === 'exam') return examShard(cfg, { modelRound: num('model-round'), shard: num('shard'), model: arg('model'), out: arg('out') });
  if (cmd === 'exam-prompts') {
    // the exam as plain prompts (for evaluating other models, e.g. a Kaggle benchmark); tests stay in the repo
    const { track, split, messagesFor } = await setup(cfg, cfg.llm.model);
    const rows = split.exam.map((id) => { const m = messagesFor(track.tasks.get(id)); return { problemId: id, system: m[0].content, user: m[1].content }; });
    writeJsonl(arg('out'), rows);
    log(`${rows.length} exam prompts written`);
    return null;
  }
  if (cmd === 'judge') {
    const res = await judgeReplies(cfg, readJsonl(arg('in')), {}, { examOnly: process.argv.includes('--exam'), partial: process.argv.includes('--partial') });
    for (const r of res) console.log(JSON.stringify(r));
    return null;
  }
  if (cmd === 'prepare') return prepareRound(cfg, { round: num('round'), searchDir: arg('search-dir'), outDir: arg('out'), baseDir: arg('base-dir'), deps: { initAdapterDir: arg('init-adapter') } });
  if (cmd === 'record') {
    const round = num('round');
    const trainDir = arg('train-dir');
    const readIf = (f) => (trainDir && fs.existsSync(path.join(trainDir, f)) ? JSON.parse(fs.readFileSync(path.join(trainDir, f), 'utf8')) : null);
    const searchRows = jsonlIn(arg('search-dir'));
    // GRPO rounds: per-problem pass rates seen during training count as this round's search record
    if (trainDir && fs.existsSync(path.join(trainDir, cfg.rsi.grpo?.problemStatsFile ?? 'grpo-problem-stats.jsonl'))) {
      searchRows.push(...readJsonl(path.join(trainDir, cfg.rsi.grpo?.problemStatsFile ?? 'grpo-problem-stats.jsonl')));
    }
    const state = { rounds, solutions: readJsonl(files.solutions), search: readJsonl(files.search), exam: readJsonl(files.exam) };
    // the untrained model's exam taken once by another loop (same problems, seeds and pipeline)
    if (cfg.rsi.baseExamFrom && !state.exam.some((r) => r.modelRound === 0)) {
      state.exam.push(...readJsonl(path.join(rootPath(cfg, cfg.rsi.baseExamFrom), cfg.rsi.files.exam)).filter((r) => r.modelRound === 0));
    }
    const next = foldRound(cfg, state, { round, runId: arg('run-id'), ts: new Date().toISOString(), searchModel: searchRows.find((r) => r.model)?.model ?? null,
      searchRows, examRows: jsonlIn(arg('exam-dir')), manifest: readIf(cfg.finetune.manifestFile), metrics: readIf(cfg.finetune.metricsFile) });
    fs.mkdirSync(files.dir, { recursive: true });
    fs.writeFileSync(files.rounds, `${JSON.stringify(next.rounds, null, 2)}\n`);
    writeJsonl(files.solutions, next.solutions);
    writeJsonl(files.search, next.search);
    writeJsonl(files.exam, next.exam);
    const plan = planRound(cfg.rsi, next.rounds, cfg.llm.model);
    const verdict = rsiVerdict(cfg.rsi.preregistered, next.rounds);
    const followUp = cfg.rsi.preregisteredFollowUp ? rsiVerdict(cfg.rsi.preregisteredFollowUp, next.rounds) : null;
    const followUp2 = cfg.rsi.preregisteredFollowUp2 ? rsiVerdict(cfg.rsi.preregisteredFollowUp2, next.rounds) : null;
    fs.writeFileSync(files.report, rsiReport(cfg, next, verdict, plan.stop, followUp, followUp2));
    const r = next.rounds.at(-1);
    log(`rsi round ${round}: exam pass@1 ${r.exam.passAt1}, vs base ${JSON.stringify(r.vsBase)}, vs previous ${JSON.stringify(r.vsPrevious)}`);
    const flag = `continue=${plan.stop ? 'false' : 'true'}`;
    if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, `${flag}\n`);
    log(flag);
    return null;
  }
  throw new Error('usage: cli.js plan|search|exam|prepare|record ...');
}

if (import.meta.url === `file://${process.argv[1]}`) await main();
