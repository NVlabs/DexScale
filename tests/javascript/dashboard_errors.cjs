const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync(0, 'utf8');
function loadFunction(name) {
  const start = html.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `Missing dashboard function: ${name}`);
  const end = html.indexOf('\nfunction ', start + 1);
  vm.runInThisContext(html.slice(start, end));
}

const cells = {};
global.document = {
  getElementById: id => cells[id] ||= {style: {}, children: [], appendChild(child) {this.children.push(child);}},
  createElement: () => ({style: {}}),
};
global.window = {};
global.localStorage = {getItem: () => null};
global._plLibrary = [];

async function main() {
  switch (process.argv[2]) {
    case 'player-setup-selection':
    case 'player-setup-empty':
    case 'player-setup-retry': {
      loadFunction('plInit');
      loadFunction('playFromLibrary');
      window.scrollTo = () => {};
      document.getElementById('nav-tab-evaluation').click = () => {};
      localStorage.getItem = () => 'previous.py';
      let resolveConfig;
      global.fetch = path => path === '/api/config'
        ? new Promise(resolve => {resolveConfig = value => resolve({json: async () => value});})
        : Promise.resolve({json: async () => ({policies: []})});
      const retry = process.argv[2] === 'player-setup-retry';
      const setup = process.argv[2] === 'player-setup-empty' ? '' : 'selected.py';
      if (retry) {
        plInit();
        resolveConfig({error: 'unavailable'});
        await new Promise(setImmediate);
        assert.equal(window._plInit, false);
        document.getElementById('pl-setup').value = setup;
        plInit();
      } else {
        playFromLibrary('selected.pth', 'SelectedTask', setup);
      }
      assert.equal(cells['pl-setup'].value, setup, 'initialization must preserve current selection');
      resolveConfig({recorder: null});
      await new Promise(setImmediate);
      assert.equal(cells['pl-setup'].value, setup, 'late config must not restore previous setup');
      assert.equal(window._plInit, true);
      break;
    }
    case 'player-recovery': {
      loadFunction('plInit');
      let unavailable = true;
      let loads = 0;
      global.loadRecorder = () => {loads++;};
      global.fetch = async path => ({json: async () => path === '/api/config'
        ? (unavailable ? {error: 'DEX_OSMO_URL_BASE required'} : {recorder: 'localhost:9000'})
        : {policies: []}});
      plInit();
      await new Promise(setImmediate);
      assert.equal(window._plInit, false, 'failed config must allow retry');
      assert.match(cells['pl-bound'].textContent, /DEX_OSMO_URL_BASE/);
      assert.equal(loads, 0);
      unavailable = false;
      plInit();
      await new Promise(setImmediate);
      assert.equal(window._plRecorder, 'localhost:9000');
      assert.equal(window._plInit, true);
      assert.equal(loads, 1);
      break;
    }
    case 'evaluation-error':
      loadFunction('renderEvaluations');
      assert.throws(() => renderEvaluations({error: 'DEX_OSMO_URL_BASE required'}), /DEX_OSMO_URL_BASE/);
      assert.equal(cells['eval-grid'].innerHTML, undefined, 'error must not masquerade as an empty evaluation list');
      break;
    case 'evaluation-links': {
      loadFunction('esc');
      loadFunction('renderEvaluations');
      global.evHeadline = () => ({value: null});
      global.sparkline = global.clipsHtml = global.fmtAgo = () => '';
      for (const url of ['javascript:alert(1)', 'https://wandb.example/run" onmouseover="alert(1)']) {
        renderEvaluations({runs: [{evaluation: {latest: {}}, servers: [], wandb_url: url}]});
        const card = cells['eval-grid'].children.at(-1).innerHTML;
        assert.ok(!card.includes('javascript:'), 'non-web links must not be rendered');
        assert.ok(!card.includes('" onmouseover="'), 'URL quotes must be escaped');
        if (url.startsWith('https:')) assert.ok(card.includes('&quot;'));
      }
      break;
    }
    default:
      throw new Error(`Unknown scenario: ${process.argv[2]}`);
  }
}
main().catch(error => {console.error(error); process.exitCode = 1;});
