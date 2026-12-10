#!/usr/bin/env python3
"""Render a frame range on a rented Runpod GPU, copy the frames back, then delete the pod.

  python3 runpod_render.py 0 840 --out frames/cut1 [--samples 96] [--max-minutes 120] [--gpus "A,B"]

Frames are `render.py frames` output (one PNG per frame, named by frame number), copied into --out. The code (from
the committed HEAD, not the working tree) and the local asset cache (assets/: OSM data, Poly Haven textures,
Quaternius characters) are uploaded together, so the pod downloads nothing but Python packages. Needs runpodctl configured (`runpodctl doctor`). The pod is deleted when the
script ends, however it ends, after copying back whatever frames exist (rerun with the same range and --out to
resume: frames already present locally are skipped on the pod too). Check `runpodctl pod list` is empty if this
script was killed.
"""
import argparse, json, os, signal, subprocess, tarfile, tempfile, time

ROOT = os.path.dirname(os.path.abspath(__file__))
# a small, current image that hosts are likely to have cached: Blender only needs Python and the host's NVIDIA driver
# (mounted by the container runtime; OptiX needs every driver capability, hence NVIDIA_DRIVER_CAPABILITIES=all)
IMAGE = 'runpod/base:3.0.0-ubuntu2404'
ENV = '{"NVIDIA_DRIVER_CAPABILITIES": "all"}'
# tried in order until one is available: good ray-tracing performance per dollar first
GPUS = ['NVIDIA RTX PRO 4000 Blackwell', 'NVIDIA A40', 'NVIDIA GeForce RTX 4090', 'NVIDIA RTX PRO 4500 Blackwell',
        'NVIDIA GeForce RTX 5090', 'NVIDIA RTX A6000', 'NVIDIA L40S', 'NVIDIA RTX A5000', 'NVIDIA GeForce RTX 4080 SUPER']
KEY = os.path.expanduser('~/.runpod/ssh/runpodctl-ssh-key')
CODE = ['render.py', 'london2300']
SETUP = ('export LC_ALL=C.UTF-8 LANG=C.UTF-8; set -e; '
         'apt-get update -qq >/dev/null; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libxrender1 libxi6 '
         'libxkbcommon0 libsm6 libgl1 libegl1 libxxf86vm1 libxfixes3 curl >/dev/null; '
         'command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; }; '
         'export PATH=$HOME/.local/bin:$PATH; mkdir -p /root/l2300 && tar xzf /root/bundle.tgz -C /root/l2300 && cd /root/l2300 && '
         'uv venv -q -p 3.11 .venv && uv pip install -q -p .venv/bin/python bpy==5.0.1 numpy scipy pillow shapely '
         'pyproj requests && .venv/bin/python -c "import bpy; print(\'bpy\', bpy.app.version_string)"')


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, **kw)


def delete_strays(name):
    """Delete leftover pods named `name`, i.e. made by this run (a failed --wait keeps the pod, and it would keep
    billing). Each run has its own name, so parallel runs never delete each other's pods."""
    for p in list_pods():
        if p.get('name') == name:
            run(['runpodctl', 'pod', 'delete', p['id']], capture_output=True)
            print(f'deleted stray pod {p["id"]}', flush=True)


def bundle(skip_frames):
    """Code from the committed HEAD (so a render matches a commit, whatever is being edited), plus the local asset
    cache, which isn't in git."""
    tmp = tempfile.mkdtemp()
    code = os.path.join(tmp, 'code.tar')
    run(['git', '-C', ROOT, 'archive', '--format=tar', '-o', code, 'HEAD', *CODE])
    out = os.path.join(tmp, 'bundle.tgz')
    with tarfile.open(out, 'w:gz') as t, tarfile.open(code) as c:
        for m in c.getmembers():
            t.addfile(m, c.extractfile(m) if m.isfile() else None)
        t.add(os.path.join(ROOT, 'assets'), arcname='assets')
        # empty placeholder files for frames we already have, so --resume skips them on the pod
        for name in skip_frames:
            t.addfile(tarfile.TarInfo(f'out/{name}'))
    return out


def exit_on_signal(signum, _frame):
    raise SystemExit(f'terminated by signal {signum}')


def main():
    # make termination run the `finally` blocks that copy frames back and delete the pod
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, exit_on_signal)
    ap = argparse.ArgumentParser()
    ap.add_argument('f0', type=int); ap.add_argument('f1', type=int, help='end frame (exclusive)')
    ap.add_argument('--clip', type=str.upper, choices=['A', 'B', 'C'], help='walk clip to render')
    ap.add_argument('--out', required=True, help='local directory for the frames')
    ap.add_argument('--samples', type=int, default=96)
    ap.add_argument('--scale', type=int, default=100)
    ap.add_argument('--extra', default='', help='extra arguments for render.py frames')
    ap.add_argument('--max-minutes', type=float, default=120, help='stop rendering after this long, to cap spend')
    ap.add_argument('--gpus', default=','.join(GPUS), help='comma-separated GPU ids to try in order')
    a = ap.parse_args()
    dest = os.path.abspath(a.out); os.makedirs(dest, exist_ok=True)
    have = sorted(f for f in os.listdir(dest) if f.endswith('.png') and os.path.getsize(os.path.join(dest, f)))
    tgz = bundle(have)
    head = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], text=True, capture_output=True).stdout.strip()
    print(f'bundle {os.path.getsize(tgz) / 1e6:.0f} MB (code at {head}); {len(have)} frames already local', flush=True)

    pod_name = f'l2300-render-{os.getpid()}'
    started = time.time()
    pod_id, errors = None, []
    try:
        for gpu in a.gpus.split(','):
            out = subprocess.run(['runpodctl', 'pod', 'create', '--name', pod_name, '--image', IMAGE, '--gpu-id', gpu,
                                  '--container-disk-in-gb', '30', '--ports', '22/tcp', '--env', ENV, '--wait', '--wait-timeout',
                                  '10m'], text=True, capture_output=True)
            pods = [p for p in list_pods() if p.get('name') == pod_name]
            if out.returncode or not pods:
                errors.append(f'{gpu}: {(out.stdout + out.stderr).strip()[-200:]}')
                delete_strays(pod_name)
                continue
            pod_id = pods[0]['id']
            COST[0] = float(pods[0].get('costPerHr') or 0)
            try:
                created = json.loads(out.stdout[out.stdout.index('{'):])
            except ValueError:
                created = {}
            endpoint = wait_for_ssh(pod_id, created)
            if endpoint:
                print(f'pod {pod_id} ({gpu}, ${COST[0]}/h) at {endpoint[0]}:{endpoint[1]}', flush=True)
                render_on_pod(a, endpoint, tgz, dest, started)
                break
            # some hosts stall pulling the image: give up on this one and try the next GPU type
            errors.append(f'{gpu}: pod {pod_id} never became reachable over SSH')
            print(errors[-1], flush=True)
            delete_strays(pod_name)
            pod_id = None
        else:
            raise SystemExit('no GPU available:\n' + '\n'.join(errors))
    finally:
        delete_strays(pod_name)
        mins = (time.time() - started) / 60
        n = len([f for f in os.listdir(dest) if f.endswith('.png')])
        print(f'pods deleted after {mins:.1f} min (about ${COST[0] * mins / 60:.2f}); '
              f'{n} frames in {os.path.relpath(dest, ROOT)}', flush=True)

COST = [0.0]


def list_pods():
    return json.loads(subprocess.run(['runpodctl', 'pod', 'list'], text=True, capture_output=True, check=True).stdout)


def ssh_endpoint(d):
    """(ip, port) of a pod's public SSH port from `pod create`/`pod get` JSON, or None if it isn't published yet."""
    if not isinstance(d, dict):
        return None
    ssh = d.get('ssh') or {}
    if ssh.get('ip') and ssh.get('port'):
        return ssh['ip'], str(ssh['port'])
    ip, ports = d.get('publicIp'), d.get('portMappings') or {}
    if ip and ports.get('22'):
        return ip, str(ports['22'])
    return None


def wait_for_ssh(pod_id, created, timeout=480):
    """Return (ip, port) once we can log in to the pod over SSH, or None if that doesn't happen within `timeout`
    seconds. Readiness is only judged by a real login: Runpod's status fields can lag minutes behind a container
    that is already up."""
    deadline = time.time() + timeout
    info = created
    while time.time() < deadline:
        endpoint = ssh_endpoint(info)
        if endpoint:
            probe = subprocess.run(['ssh', '-i', KEY, '-p', endpoint[1], '-o', 'StrictHostKeyChecking=accept-new',
                                    '-o', 'ConnectTimeout=10', '-o', 'BatchMode=yes', f'root@{endpoint[0]}', 'true'],
                                   capture_output=True)
            if not probe.returncode:
                return endpoint
        time.sleep(10)
        r = subprocess.run(['runpodctl', 'pod', 'get', pod_id], text=True, capture_output=True)
        try:
            info = json.loads(r.stdout)
        except ValueError:
            info = {}
    print(f'pod {pod_id} last details: {json.dumps(info)[:600]}', flush=True)
    return None


def render_on_pod(a, endpoint, tgz, dest, started):
    ip, port = endpoint
    ssh = ['ssh', '-i', KEY, '-p', port, '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ServerAliveInterval=30',
           f'root@{ip}']
    try:
        run(['scp', '-i', KEY, '-P', port, '-o', 'StrictHostKeyChecking=accept-new', '-q', tgz,
             f'root@{ip}:/root/bundle.tgz'])
        run(ssh + [SETUP])
        budget = max(60, int(a.max_minutes * 60 - (time.time() - started)))
        print(f'rendering frames {a.f0}-{a.f1} (time cap {budget // 60} min)', flush=True)
        r = subprocess.run(ssh + [
            f'export LC_ALL=C.UTF-8; nvidia-smi -L; cd /root/l2300 && '
            f'timeout {budget} .venv/bin/python render.py frames {a.f0} {a.f1} {"--clip " + a.clip if a.clip else ""} '
            f'--samples {a.samples} '
            f'--scale {a.scale} --gpu OPTIX --out out --resume {a.extra} 2>&1 '
            f'| grep --line-buffered -E "rendering on|^frame|^clip|Rendered|Error|Traceback|s/frame"'], text=True)
        if r.returncode:
            print(f'render exited with {r.returncode} (124 means the time cap was hit)', flush=True)
    finally:
        with subprocess.Popen(ssh + ['cd /root/l2300/out 2>/dev/null && find . -name "*.png" -size +0 '
                                     '| tar cf - -T -'], stdout=subprocess.PIPE) as p:
            subprocess.run(['tar', 'xf', '-', '-C', dest], stdin=p.stdout)


if __name__ == '__main__':
    main()
