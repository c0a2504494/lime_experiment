import subprocess, os, time

# 1. pull latest code (expansion task registration)
r = subprocess.run(['bash', '-c', 'cd /content/lime_experiment && git pull 2>&1 | tail -2'],
                   capture_output=True, text=True)
print('[pull]', r.stdout[-200:], r.stderr[-200:] if r.returncode else '')
r = subprocess.run(['bash', '-c', 'cp /content/lime_experiment/rl/*.py /content/work/ && ls /content/work/env_lime_stack.py'],
                   capture_output=True, text=True)
print('[cp]', r.returncode, r.stdout[-100:], r.stderr[-150:] if r.returncode else '')
# verify expansion task present
r = subprocess.run(['bash', '-c', 'grep -c stack_strict_x /content/work/train_sac_her.py'],
                   capture_output=True, text=True)
print('[task-check]', r.stdout.strip())

# 2. demos already present from strict bootstrap?
print('[demos]', os.path.exists('/content/work/demos_stack_strict.npz'),
      os.path.getsize('/content/work/demos_stack_strict.npz') if os.path.exists('/content/work/demos_stack_strict.npz') else 0)

# 3. launch expansion training
env = dict(os.environ)
env['ARTIFACT_GIST'] = '00bb2a58aaf676765ca1f6cd1f193c69'
env['MUJOCO_GL'] = 'egl'
log = open('/content/work/train_x.log', 'w')
ps = subprocess.Popen(
    ['python', '-u', 'train_sac_her.py', '--task', 'stack_strict_x',
     '--steps', '250000', '--demos', '/content/work/demos_stack_strict.npz', '--resume'],
    stdout=log, stderr=subprocess.STDOUT, cwd='/content/work',
    env=env, start_new_session=True)
print('training launched pid', ps.pid)
time.sleep(25)
print(open('/content/work/train_x.log').read()[-500:])
