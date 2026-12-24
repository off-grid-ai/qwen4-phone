#!/usr/bin/env python3
"""One command: any MoE GGUF (+ imatrix) -> one standard GGUF whose routed experts are NVQ2 (ggml type 142).

  python gguf_to_nvq2.py SRC.gguf OUT.gguf --imatrix IMAT.gguf [options]

Works for small and huge MoE models (Qwen3/Qwen4 MoE, DeepSeek-class, OLMoE, Mixtral, gpt-oss ...): anything whose
routed experts are blk.L.ffn_{gate,up,down}_exps.weight [K, M, n_expert]. Source tensors can be BF16/F16/F32/Q8_0
or any type gguf-py can dequantize (K-quants, legacy quants, MXFP4 ...). Shapes, layer and expert counts come from
the file. Loads in llama.cpp with the OGAI-E NVQ2 patch (llama.rn scripts/patches/llama.cpp/nvq2-*.patch).

Steps (each resumable: rerun the same command after a crash or Ctrl-C and it carries on):
  1. read SRC, plan sizes, check free disk for the work dir and OUT; refuse if they will not fit
  2. optional --trunk TYPE: requantize the non-expert tensors with llama-quantize (imatrix if given)
  3. wait for GPU room (shared-GPU rule: NEED + 20 GB stays free), encode experts into WORK/experts.nvq
     (per-tensor progress in experts.nvq.progress.json)
  4. write OUT: every tensor and every metadata key copied from SRC (or the trunk file), experts -> NVQ2 plus their
     codebooks as blk.L.ffn_X_exps.scale int8 [512, n_expert]
  5. delete the work files (keep them with --keep-work), print a summary (expert bpw, file size)

Options
  --imatrix F       llama-imatrix GGUF for SRC's model (strongly recommended; without it every column weighs the same)
  --trunk TYPE      requantize non-expert tensors to TYPE (q8_0, q6_k, q4_k ...). Default: leave them exactly as in
                    SRC. Uses llama-quantize from --quantize-bin (a stock build is fine: it never sees NVQ2).
                    Norms/1-D tensors and any --trunk-keep patterns stay as they are.
  --trunk-keep P    extra llama-quantize --tensor-type patterns kept at bf16, comma separated (e.g. "hc_,indexer\\.")
  --layers 0,1,..   encode only these layers (testing); other experts keep their source type
  --work DIR        work dir for the .nvq (default: next to OUT, OUT.work/)
  --gpu-budget-gb G GPU memory one expert tensor may use (default 24). Bigger tensors are encoded in expert slices.
  --no-gpu-wait     skip the shared-GPU wait
  --smoke           after writing, load OUT in the patched llama-cli and generate a few tokens

Env: NVQ_GGUF_PY (gguf-py dir, default ~/wednesday/oga-wt/ogai-e/llama.cpp-up/gguf-py),
     NVQ_LLAMA_BIN (patched build bin dir, default ~/wednesday/oga-wt/ogai-e/llama.cpp-up/build/bin).
"""
import os, sys, json, time, shutil, argparse, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nvq_convert as nc                       # sets up gguf-py on sys.path
from gguf import GGUFReader, GGMLQuantizationType as QT
from gguf.constants import GGML_QUANT_SIZES
import nvq_to_gguf, gguf_io

LLAMA_BIN = os.environ.get('NVQ_LLAMA_BIN', os.path.expanduser('~/wednesday/oga-wt/ogai-e/llama.cpp-up/build/bin'))
QUANT_BIN = '/home/admin1/ogad-action/llama-bin/llama-b12973/llama-b12973/llama-quantize'
GB = 1e9


def say(*a):
    print('[gguf_to_nvq2]', *a, flush=True)


def tbytes(qt, n):
    bs, ts = GGML_QUANT_SIZES[qt]
    return n // bs * ts


def plan(src, layers, trunk):
    rd = gguf_io.open_model(src)
    arch, n_layer, n_expert, exps = nc.model_info(rd)
    if not exps:
        raise SystemExit(f'{src}: no routed experts found (blk.L.ffn_{{gate,up,down}}_exps.weight). '
                         f'This pipeline is for MoE models.')
    sel = {n: v for n, v in exps.items() if (layers is None or v[0] in layers) and v[2] % 256 == 0}
    nvq_bytes = 16 + n_layer * 3 * 24
    out_bytes = len(gguf_io.kv_blob(rd)[1]) + 200 * (len(rd.tensors) + len(exps))   # metadata + tensor infos
    trunk_bytes = 0; n_exp_w = 0; exp_out = 0
    for t in rd.tensors:
        n = int(t.n_elements)
        if t.name in sel:
            L, ty, K, M, E, qt = sel[t.name]
            nvq_bytes += E * (512 + M * nc.nvq_row_bytes(K))
            b = E * M * (K // 256) * 70 + 512 * E
            out_bytes += b; exp_out += b; n_exp_w += n
            trunk_bytes += tbytes(QT.Q4_0, n) if trunk else 0         # placeholder experts in the trunk file
        else:
            b = int(t.n_bytes)
            if trunk and len(t.shape) >= 2 and t.name not in exps:
                b = max(b, tbytes(QT[trunk.upper()], n)) if n % GGML_QUANT_SIZES[QT[trunk.upper()]][0] == 0 else b
            out_bytes += b
            trunk_bytes += b if trunk else 0
    return dict(arch=arch, n_layer=n_layer, n_expert=n_expert, n_tensors=len(sel), n_exp_w=n_exp_w,
                exp_out=exp_out, nvq_bytes=nvq_bytes, out_bytes=out_bytes, trunk_bytes=trunk_bytes,
                n_all=sum(int(t.n_elements) for t in rd.tensors),
                src_bytes=rd.nbytes, skipped=sorted(set(exps) - set(sel)))


def free_bytes(path):
    d = path
    while not os.path.isdir(d):
        d = os.path.dirname(d) or '.'
    return shutil.disk_usage(d).free, os.stat(d).st_dev


def check_disk(needs, margin=2 * GB):
    """needs: [(path, bytes still to write)]; same filesystem -> summed."""
    per_dev = {}
    for p, b in needs:
        free, dev = free_bytes(p)
        cur = per_dev.setdefault(dev, [free, 0, []]); cur[1] += b; cur[2].append(p)
    bad = [v for v in per_dev.values() if v[1] + margin > v[0]]
    for free, need, ps in bad:
        say(f'NOT ENOUGH DISK: {", ".join(ps)} needs {need / GB:.1f} GB (+{margin / GB:.0f} GB margin), '
            f'only {free / GB:.1f} GB free on that filesystem.')
    if bad:
        raise SystemExit('refusing to start: free some space or point --work / OUT at a disk with room')


def gpu_wait(need_gb, label):
    while True:
        try:
            free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                               text=True).split()[0])
        except Exception as e:
            raise SystemExit(f'nvidia-smi failed ({e}); the encoder needs a CUDA GPU')
        if free >= (need_gb + 20) * 1024:
            say(f'gpu_wait {label}: {free} MiB free, needs {need_gb:.0f} GB + 20 GB reserve -> go'); return
        say(f'gpu_wait {label}: {free} MiB free < {need_gb + 20:.0f} GB -> waiting 30 s'); time.sleep(30)


def trunk_requant(src, dst, ttype, imatrix, keep):
    tag = f'{ttype.upper()} {imatrix} {keep}\n'
    if os.path.exists(dst) and os.path.exists(dst + '.ok') and open(dst + '.ok').read() == tag:
        say(f'trunk file already done: {dst}'); return
    cmd = [QUANT_BIN, '--allow-requantize']
    if imatrix:
        cmd += ['--imatrix', imatrix]
    cmd += ['--tensor-type', r'ffn_(gate|up|down)_exps=q4_0']      # placeholders, replaced by NVQ2 later
    for p in [x for x in (keep or '').split(',') if x]:
        cmd += ['--tensor-type', f'{p}=bf16']
    cmd += [src, dst, ttype.upper(), str(max(1, os.cpu_count() // 2))]
    say('trunk requant:', ' '.join(cmd))
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(QUANT_BIN))
    r = subprocess.run(cmd, env=env, stdout=open(dst + '.log', 'w'), stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f'llama-quantize failed (exit {r.returncode}); see {dst}.log')
    open(dst + '.ok', 'w').write(tag)


def smoke(out):
    cli = os.path.join(LLAMA_BIN, 'llama-cli')
    cmd = [cli, '-m', out, '-p', 'The capital of France is', '-n', '16', '-st', '--temp', '0', '-t', '8',
           '-c', '512', '-ngl', '0']                                 # CPU only: never touches the shared GPU
    say('smoke:', ' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL,
                       env=dict(os.environ, LD_LIBRARY_PATH=LLAMA_BIN))
    tail = (r.stdout + r.stderr)[-1500:]
    print(tail)
    if r.returncode:
        raise SystemExit(f'smoke test failed (exit {r.returncode})')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--imatrix'); ap.add_argument('--trunk'); ap.add_argument('--trunk-keep')
    ap.add_argument('--layers'); ap.add_argument('--work'); ap.add_argument('--keep-work', action='store_true')
    ap.add_argument('--gpu-budget-gb', type=float, default=24.0); ap.add_argument('--no-gpu-wait', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    src, out = os.path.abspath(a.src), os.path.abspath(a.out)
    layers = None if a.layers is None else [int(x) for x in a.layers.split(',')]
    work = os.path.abspath(a.work or out + '.work')
    nvq = os.path.join(work, 'experts.nvq'); trunk = os.path.join(work, 'trunk.gguf')
    if a.trunk and a.trunk.upper() not in QT.__members__:
        raise SystemExit(f'--trunk {a.trunk}: unknown ggml type')

    p = plan(src, layers, a.trunk)
    say(f'{os.path.basename(src)}: arch {p["arch"]}, {p["n_layer"]} layers, {p["n_expert"]} experts, '
        f'{p["n_tensors"]} expert tensors to encode ({p["n_exp_w"] / 1e9:.2f} B weights)')
    if p['skipped']:
        say(f'{len(p["skipped"])} expert tensors keep their source type (not selected or K % 256 != 0)')
    say(f'plan: experts.nvq {p["nvq_bytes"] / GB:.2f} GB, trunk {p["trunk_bytes"] / GB:.2f} GB, '
        f'OUT {p["out_bytes"] / GB:.2f} GB (source {p["src_bytes"] / GB:.2f} GB)')

    # disk: count only what is still to be written
    have_nvq = os.path.getsize(nvq) if os.path.exists(nvq) else 0
    need_trunk = 0 if (not a.trunk or os.path.exists(trunk + '.ok')) else p['trunk_bytes']
    check_disk([(nvq, max(0, p['nvq_bytes'] - have_nvq)), (trunk, need_trunk), (out, p['out_bytes'])])
    os.makedirs(work, exist_ok=True)

    base = src
    if a.trunk:
        trunk_requant(src, trunk, a.trunk, a.imatrix, a.trunk_keep); base = trunk

    done_flag = nvq + '.done'
    if not os.path.exists(done_flag):
        _, _, _, exps = nc.model_info(gguf_io.open_model(src))
        M, K, E = max(((v[3], v[2], v[4]) for v in exps.values()), key=lambda x: x[0] * x[1])
        need = min(a.gpu_budget_gb, nc.expert_chunk(E, M, K, a.gpu_budget_gb) * M * K * 4 * nc.MEM_FACTOR / 2**30) + 2
        if not a.no_gpu_wait:
            gpu_wait(need, 'nvq encode')
        summ = nc.convert(nvq, src, a.imatrix, layers, a.gpu_budget_gb, log=os.path.join(work, 'encode.jsonl'))
        json.dump(summ, open(done_flag, 'w'))
    summ = json.load(open(done_flag))

    tmp = out + '.partial'
    nvq_to_gguf.main(base, nvq, tmp, quiet=True)
    os.replace(tmp, out)
    size = os.path.getsize(out)
    if not a.keep_work:
        shutil.rmtree(work)
    n_all, n_nvq = p['n_all'], p['n_exp_w']        # gguf-py cannot read type 142, so no re-read of OUT
    res = dict(out=out, GB=round(size / GB, 3), GiB=round(size / 2**30, 3),
               expert_tensors_nvq2=summ['tensors'], expert_weights_B=round(n_nvq / 1e9, 3),
               expert_bpw_codes=round(summ['expert_bpw_excl_books'], 4),
               expert_bpw_with_books=round(p['exp_out'] * 8 / max(n_nvq, 1), 4),
               file_bpw=round(size * 8 / n_all, 3), trunk=a.trunk or 'as source',
               minutes=round((time.time() - t0) / 60, 1))
    say('done ' + json.dumps(res))
    if a.smoke:
        smoke(out)


if __name__ == '__main__':
    main()
