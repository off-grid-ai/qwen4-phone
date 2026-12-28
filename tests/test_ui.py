"""Offline smoke test for the classic scripts served by nordchat (Node 18+)."""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHONE = ROOT / 'phone/chat'


class ChatUI(unittest.TestCase):
    def test_matching_assets(self):
        for name in ('index.html', 'tok.js'):
            with self.subTest(name=name):
                self.assertEqual((PHONE / name).read_bytes(), (ROOT / 'engine/chat' / name).read_bytes())

    def run_chat(self, scenario):
        result = subprocess.run(['node', '--input-type=module', '-e', CHAT + scenario], cwd=PHONE,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stop_while_waiting(self):
        self.run_chat('''
            ui.go.onclick();
            assert.equal(timers.size, 0, 'Stop must clear both retry and countdown');
            assert.equal(messages.at(-1).textContent, '(cancelled)');
            assert.equal(ui.go.textContent, 'Send');
        ''')

    def test_stop_during_retry(self):
        self.run_chat('''
            const [timer, retry] = [...timers].find(([, t]) => t.ms === 10000);
            timers.delete(timer);
            hold = true;
            retry.fn();
            assert.equal(posts.length, 2);
            assert.equal(posts[1].body, posts[0].body);
            assert.equal(messages.length, 2, 'Retry should reuse the original chat bubbles');
            ui.go.onclick();
            assert.ok(posts[1].signal.aborted, 'Stop must abort the in-flight retry');
            await new Promise(setImmediate);
            assert.equal(timers.size, 0);
            assert.equal(ui.go.textContent, 'Send');
        ''')


CHAT = r'''
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const html = readFileSync('index.html', 'utf8');
const ui = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(([, id]) => [id, {}]));
ui.q.addEventListener = (event, fn) => { ui.q[event] = fn; };
ui.max.value = '0';
const messages = [], posts = [], timers = new Map();
ui.log.appendChild = node => messages.push(node);
let loads = 0, id = 0, hold = false;
// Browser timers return numbers, not Node Timeout objects.
function schedule(fn, ms) { timers.set(++id, {fn, ms}); return id; }
const clear = id => timers.delete(id);
const page = vm.createContext({
    TextEncoder, TextDecoder, AbortController, performance,
    setInterval: schedule, setTimeout: schedule, clearInterval: clear, clearTimeout: clear,
    document: {
        getElementById: id => ui[id], querySelector: () => messages.at(-1),
        createElement: () => ({classList: {add() {}, remove() {}}}),
    },
    async fetch(url, options) {
        if (url === '/vocab.json') {
            loads++;
            return {json: () => ({t: ['hi'], m: [], special: []})};
        }
        posts.push({url, ...options});
        if (hold) return new Promise((_, reject) => options.signal.addEventListener('abort', reject));
        return new Response('data: B busy with another reply\n\ndata: X 3\n\n');
    },
});
page.window = page;
// Classic scripts share lexical bindings even across separate script tags.
for (const [, attrs, body] of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    const src = attrs.match(/\bsrc=["']([^"']+)["']/)?.[1];
    if (src) assert.equal(src, '/tok.js');
    vm.runInContext(src ? readFileSync('tok.js', 'utf8') : body, page);
}
await new Promise(setImmediate);
assert.equal(loads, 1);
assert.match(ui.status.textContent, /^ready/);
assert.equal(typeof ui.new.onclick, 'function');
assert.equal(typeof ui.q.keydown, 'function');
ui.q.value = 'hi';
ui.go.onclick();
await new Promise(setImmediate);
assert.equal(posts.length, 1);
assert.equal(posts[0].method, 'POST');
assert.match(posts[0].body, /^\d+( \d+)*$/);
assert.equal(posts[0].url, '/chat?max=0');
assert.equal(ui.go.textContent, 'Stop');
assert.match(messages.at(-1).textContent, /Retrying/);
'''
