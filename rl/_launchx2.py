import subprocess, os, time

env = dict(os.environ)
env['ARTIFACT_GIST'] = '34466dc2682e2d03d83893cee29d81a7'
env['MUJOCO_GL'] = 'egl'
log = open('/content/work/train_x2.log', 'w')
ps = subprocess.Popen(
    ['python', '-u', 'train_sac_her.py', '--task', 'stack_strict_x',
     '--steps', '250000', '--demos', '/content/work/demos_stack_strict.npz', '--resume'],
    stdout=log, stderr=subprocess.STDOUT, cwd='/content/work',
    env=env, start_new_session=True)
print('training launched pid', ps.pid)
time.sleep(25)
print(open('/content/work/train_x2.log').read()[-500:])
