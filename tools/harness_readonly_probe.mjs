// One-shot, programmatic DSH plugin host. No chat, network listener or model provider.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const pin = '4b399c39a6d1479cd84ca591b4d7c88e24d38a96';
const args = process.argv.slice(2);
if (args.length < 5 || args.length > 6) {
  console.error('Usage: node harness_readonly_probe.mjs BUILT_UPSTREAM PROJECT REPORT PAPER_DB NEW_PRIVATE_JSON [FORECAST_REPORT]');
  process.exit(2);
}
const [upstream, project, report, db, output, forecast] = args.map(x => resolve(x));
const python = join(project, '.venv/bin/python');
const receipt = { started: new Date().toISOString(), host: 'isolated official Cordis/DSH plugins',
  upstream: pin, node: process.version, packages: {}, command: python, cwd: project,
  args: ['-B', '-m', 'fund_research.readonly_mcp', '--report', report, '--paper-db', db,
    ...(forecast ? ['--forecast-report', forecast] : [])], calls: [], ok: false };
const fibers = [];
try {
  const [major, minor, patch] = process.versions.node.split('.').map(Number);
  if (!(major === 24 && (minor > 22 || minor === 22 && patch >= 3) ||
        major === 26 && (minor > 13 || minor === 13 && patch >= 1) || major > 26))
    throw new Error('upstream requires Node ^24.22.3 or >=26.13.1');
  const git = (...params) => execFileSync('git', ['-C', upstream, ...params], {encoding: 'utf8'}).trim();
  if (git('rev-parse', 'HEAD') !== pin || git('status','--porcelain','--untracked-files=no'))
    throw new Error('wrong or modified upstream checkout');
  for (const p of [report, db, python, ...(forecast ? [forecast] : [])]) {
    if (!statSync(p).isFile()) throw new Error('required file missing: ' + p);
  }
  async function load(dir, version='0.2.3-alpha.2') {
    const root = join(upstream, dir);
    const pkg = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
    if (pkg.version !== version) throw new Error('unexpected ' + pkg.name + ' version');
    const entry = join(root, pkg.main);
    receipt.packages[pkg.name] = { version, entry_sha256: createHash('sha256').update(readFileSync(entry)).digest('hex') };
    return import(pathToFileURL(entry).href);
  }
  const {Context} = await load('vendor/cordis', '4.2.0-alpha.1');
  const ctx = new Context();
  const mount = async (p, config) => {
    const f = ctx.plugin(p.default ?? p, config);
    fibers.push(f);
    await f;
  };
  for (const pkg of ['packages/session/session-projection','packages/core/system-prompt',
                     'packages/core/tools','packages/core/tool-executor-native'])
    await mount(await load(pkg), {});
  await mount(await load('packages/mcp/mcp-client'), { serverName: 'fund_readonly', transport: 'stdio',
    cwd: project, command: python, args: receipt.args, startupTimeoutMs: 10000, toolCallTimeoutMs: 10000,
    closeTimeoutMs: 5000, failOnStartupError: true, reconnect: { enabled: false } });
  const names = ['predictions','orders','prediction_accuracy','ledger_audit'].map(n => 'mcp__fund_readonly__'+n);
  receipt.tools = ctx.tools.definitions().map(d => d.name).sort();
  if (JSON.stringify(receipt.tools) !== JSON.stringify([...names].sort())) throw new Error('unexpected tool set');
  for (const [i,name] of names.entries()) {
    const params = {fund_code:'FD003096'};
    const entry = {name, params, called: new Date().toISOString()};
    receipt.calls.push(entry);
    const id = 'fund-probe-' + (i+1);
    const batch = await ctx.tools.execute({calls:[{type:'tool-call',id,name,arguments:JSON.stringify(params)}],
      signal: AbortSignal.timeout(12000)});
    entry.response = batch.results[0]?.result;
    const data = entry.response?.value?.structuredContent;
    entry.ok = batch.results.length === 1 && batch.results[0].callId === id && !entry.response?.isError &&
      data?.fund_code === '003096' && Number.isFinite(Date.parse(data.data_time)) && /^[0-9a-f]{64}$/.test(data.source_sha256);
  }
  if (!receipt.calls.every(c => c.ok)) throw new Error('one or more Harness tool results invalid');
  receipt.ok = true;
} catch (e) {
  receipt.error = String(e); process.exitCode = 1;
} finally {
  for (const f of fibers.reverse()) {
    try { await f.dispose(); } catch(e) { receipt.ok=false; receipt.cleanup_error=String(e); process.exitCode=1; }
  }
  receipt.finished = new Date().toISOString();
  writeFileSync(output, JSON.stringify(receipt,null,2)+'\n', {flag:'wx',mode:0o600});
  console.error(receipt.ok ? 'four Harness calls verified' : 'probe failed; inspect private receipt');
}
