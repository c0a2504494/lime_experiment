# RL Cube Stacking — operational handoff notes (2025-12)

## Colab cloud runtime (colab-cloud MCP)
- Runtime: `runtimes/r-44f74e91-55cf-4f14-894b-546895ea1760` (CPU standard — T4 was unavailable, capacity issue)
- Session: `runtimes/r-44f74e91-55cf-4f14-894b-546895ea1760/sessions/s-629cf6d0-67f6-426f-abb5-21b8ddebf080`
- If dead: `list_runtimes` → reuse or `create_runtime` (T4) → `create_session(parent=...)`
- Work dir on Colab: `/content/work` (scene.xml, env_lime_cube.py, build_scene.py, stack_test2.py, stack_test.mp4)
- OAuth: colab-cloud already authenticated (google account with Colab Pro). Re-auth via `devin mcp login colab-cloud` if expired.

## File transfer protocol (PC → Colab) — IMPORTANT
- Single large base64 blob through execute_code LOSES 2-3 chars in transcription. Use chunked protocol:
  gzip compress → base64 → split 100-char chunks → send as `chunks[i]='...'` in ~25-chunk batches →
  Colab verifies len==100 per chunk → join → `gzip.decompress` (CRC validates). Store chunks in
  `/content/work/_transfer.json` between batches.
- Small patches (<1KB) can go directly as string replacements in execute_code.
- Images/mp4 Colab → PC: print base64 in stdout, recover full output from overflow file in
  `%LOCALAPPDATA%\Temp\devin.exe-overflows\*\content.txt`, parse nested JSON (`stdout` field), decode locally.
  PNGs should be saved with `optimize=True` to reduce size.

## Key findings (do not rediscover!)
- URDF joint frictionloss=1.0Nm / damping=0.7 makes position servos unable to move the arm.
  Fix applied in env `reset()`: frictionloss 0.02 (arm) / 0.01 (gripper), damping 0.1.
- Strict z-down gripper orientation drives joint5 to its 1.781 rad limit for HIGH/FAR targets,
  but z-down IS reachable exactly for low close targets (grasp height: zdown=-1.000, j5=1.54).
  Offline IK via scipy SLSQP works well: cost = 30*pos_err² + orient_err², chain waypoints by
  seeding each solve from previous solution. Orientation target Rdes=diag([-1,1,-1]).
- **world(table)×link2 penetration**: table geom extends under the arm base; link2 mesh dips 4.4mm
  into it at zero pose. Contact friction LOCKED joint1 completely (qfrc_constraint cancels actuator
  force exactly, phantom forces up to 43 million). FIX: `<exclude body1="world" body2="link2"/>`
  inside `<contact>` inserted into scene.xml post-generation. Bodies: no link1 exists (merged into
  world); moving chain is link2..link7 + gripper_left/right_link. After fix joint1 converges
  (err 0.003). TODO: bake the exclude into build_scene.py itself.
- **ee_site is NOT on gripper centerline**: end_effector_link is a side-mounted tool frame with
  ~6cm lateral offset from pad center — using it for IK meant the gripper closed on empty space
  6cm away from the cube. Pads sit ~4.4cm ABOVE ee_site (ee is near fingertip tips). DO NOT use
  ee_site for grasp positioning. Use pad-midpoint frame instead:
  padmid = (xpos[gripper_left_link] + xpos[gripper_right_link])/2, position cost on padmid +
  orientation cost on ee_site rotation (same rigid body rotation).
- Gripper fingers extend along local +z of ee frame; pads close along local y. Pad opening ~22-80mm.
- Kinematic chain: pitch joints j2/j3/j5 (y axes), yaw/roll j1/j4/j6 (z axes). Upper arm 124mm.
- Upstream URDF bug: duplicate inertial in link6 (removed placeholder, kept CAD value).

## Current state (validate2/3.py, 2025-12-16 session 2)
- Offline-IK waypoint solving in pad-midpoint frame + joint-space interpolated execution.
- Cube IS grasped and carried partway: lifted to z≈0.039, transported toward B, but SLIPS out
  during transport. Final xy err 9.6cm, no stack yet.
- Suspects for slip: (a) gripper squeeze force limited ±1N vs cube weight 0.9N — marginal with
  friction; (b) servo steady-state sag 2-3cm (joint forcerange ±3Nm binds at err>0.03 rad);
  (c) grip happens high on the cube edge (padmid z 0.0575 at close vs cube center 0.0285).
- validate3.py has forcerange patch (joints ±8, gripper ±4) but output was bit-identical —
  VERIFY the patch actually applied (string replace may have missed).
- Waypoints used (padmid frame): preA z0.12, graspA z0.048, lift z0.15, preB z0.15, place z0.108,
  cubes at (0.16,∓0.06). Solver residuals: graspA exact, high waypoints 4-6cm off (unreachable
  z-down high — fine for transit).
- NEXT: (1) verify/apply servo force strengthening, (2) render keyframes of close/lift to see
  exactly where contact happens, (3) consider lowering grasp target z or longer settle before
  close, (4) if slip persists increase gripper forcerange/friction or close harder (ctrl range).
- Session 3 conclusion (validate7-9 + mesh analysis + closeup image): **the 57mm cube is at the
  gripper's geometric limit and CANNOT be stably grasped in sim** — root cause is finger taper:
  - Finger inner-gap width varies with height: ~86mm near tips (z 0-0.02) → ~57mm at z 0.04-0.06.
    Tips flare outward. Contact on the 57mm cube concentrates at the TOP EDGE band (z 0.049-0.056)
    regardless of centering (xy err <0.5mm achieved), squeeze force (tested kp250/±4N ≈ 4N per
    finger — way above the 0.9N needed) or friction (geom friction 3.0 test).
  - Close-up render CONFIRMS: finger tips flare outward at the bottom; right finger clips the
    cube corner. Contacts are edge/point-like, cube rotates out during lift.
  - Fingertips DO reach the table at padmid z≈0.057 (mesh z min -0.009 world) — long fingers
    (mesh z span ~9cm) are not the blocker; the TAPER is.
  - xy closed-loop servo correction WORKS (servo_xy in validate9.py — iterative jacBody position
    correction in padmid frame, error <0.5mm). Reusable for RL env control.
  - Servo tuning applied in validate7-9: joints kp400/kv40/forcerange±8, gripper kp250/kv25/±4.
  - USER DECISION: verify on REAL robot whether 57mm cube can be grasped at all before further
    sim work. Sim development PAUSED pending result. If real grasp works, replicate its method
    (approach height/angle/grip width) in sim. If not: smaller cubes (30-40mm fit inside taper),
    rubber friction pads, or flattened finger collision geoms (sim-only) are the fallback options.
- Key validation scripts on Colab /content/work: validate9.py (full pipeline: offline IK waypoints
  + joint-interpolated execution + closed-loop xy servo + lift test), pf.py (inner-face profile),
  mm.py (mesh vertex measurement), vi.py (closeup render). Copy into repo if runtime dies.

## Env design decisions (fixed)
- Action 4D (EE dxyz×0.05m + gripper ±), 20Hz policy, frame_skip 25, physics 500Hz (ts 0.002).
- Sparse reward -1/0 + HER; desired_goal = cubeB pos + 57mm z; achieved = cubeA pos. max_steps 100.
- Domain randomization at reset: slide friction 0.3-1.0, mass 70-105g, cube xy x∈0.13-0.22/y∈±0.12,
  separation 5-12cm.
- success: xy dist < 2.5cm, z diff within 1.5cm of 57mm. Lenient first, stricter later.
- make_obs layout must stay identical for sim/real ROS2 porting.

## Remaining pipeline after grasp works
1. scripted stack success validated → 2. train_sac_her.py (SB3 SAC+HER: gamma .95, lr 3e-4,
   batch 256, buffer 1e6, n_sampled_goal 4, goal_selection future, max ep 100) with artifact
   callbacks (training curve PNGs, eval mp4 videos, checkpoints) → 3. artifact sync via base64 pull
   → 4. curriculum expansion (workspace size, parking positions, grasp quality levels L1-L4).
- Long-term: hierarchical parking-position selection + sim-to-real via ROS2/ros2_control.

## Session 3 update (2025-12) — rubber pad debugging IN PROGRESS

User direction: increase friction BUT central grasp is essential (摩擦を大きく、中央をつかむ).

### Approach being tested
Flat rubber pads added as box geoms to gripper fingers (real-world analog: gluing thick rubber blocks).
Implementation in `/content/work/scene_pad.xml` on Colab (NOT yet in git):
- finger mesh geoms set contype=0 conaffinity=0 (collision disabled)
- pad_l/pad_r box geoms: size [0.012, 0.004, 0.028], local pos [0, ±0.008, 0.032], friction="3 0.1 0.05"
- pad inner separation vs ctrl: ctrl 0.019 → 88mm, ctrl 0.010 → 70mm, ctrl 0.0 → 50mm
- cube is 57mm wide → contact occurs around ctrl ≈ +0.0035; full close target -0.010 = sep 30mm (way past cube)

### BREAKTHROUGH — contact solver compliance was the root cause (SOLVED)
Isolated test (no arm, no gravity, box-box): MuJoCo DEFAULT contacts allow **22mm penetration** under
kp1500 servo squeeze — the pads were passing through the cube in all earlier tests. This was NEVER a
geometry problem for the padded gripper — it was solver softness.

FIX (verified in isolated test): add to BOTH cube and pad geoms:
```
solref="0.002 1" solimp="0.99 0.999 0.001"
```
penetration drops to 0.9mm (0.2mm with solimp last param 0.0001). Applied in scene_pad.xml to pads+cubes.
CAREFUL: python string escaping wrote literal `\"` into the XML once — check for backslashes if XML parse error.

### State after fix (validate15.py run, grasp phase now CORRECT):
- pad inner sep 56.6mm vs cube 57mm — proper blocking, no penetration
- contacts at z 0.002-0.003 and 0.056 = corners of the contact patch (NORMAL for box-box: contact points
  are generated at patch corners only, this IS correct face-face contact)
- cube unrotated (quat identity), gripper z-axis exactly down, pad z centered 0.030 = cube mid-height
- xy centering error < 0.2mm — closed-loop servo works
- CENTRAL GRASP ACHIEVED geometrically — user's requirement satisfied

### LIFT BLOCKER — ROOT CAUSE IDENTIFIED: pads drag on the table
Diagnosed facts:
- lift IK for z 0.13 target reaches only z 0.101 (workspace limit, err 31mm) BUT still 4cm above grasp height — should visibly rise
- arm servos track fine under load (direct j3 test: err 0.008, pads move)
- THE REAL PROBLEM: pad half-height 0.028, pad center z ~0.030 at grasp → **pad bottom edge at z 0.002 = touching the table**. Friction 3.0 between pads and table anchors the whole arm — rigid chain arm→pads→table. This is why NOTHING moves during lift and why contacts cluster at z 0.002.
THE FIX (do this first next session):
1. Shorten pads: size z half 0.028 → 0.021 (span z 0.008-0.050 still covers cube mid), AND/OR
2. Raise descend target a few mm so pad bottom edge clears table by ≥5mm
3. Re-run validate15 — lift should now work; then verify full stack sequence
4. IMPORTANT: pads must still span cube mid-height (cube z 0-0.057, mid 0.0285) for the central grasp requirement
Secondary: lift IK reaching only z 0.101 is fine for validation but note workspace limits; consider lifting along a more vertical path or accepting lower lift height (z 0.09 is enough to transport).

### Minimal test warnings
- Mid-air placement tests fail trivially: cube falls before pads close (gravity race). Must start in contact or disable gravity.
- iso2.py/pt.py on Colab: isolated penetration test harnesses — reuse them for contact param tuning.

### validate script inheritance chain
validate_grasp.py (git) → validate9/11/13/14/15.py (Colab only). validate15 = current best.
Key params in validate15: gripper kp1500 kv15, arm kp400 kv40 forcerange ±8, gripper forcerange ±4,
descend target padmid z 0.068, close ctrl -0.010 for 500 steps, lift target z 0.13 over 800 steps.

### Colab runtime (current)
runtimes/r-44f74e91-55cf-4f14-894b-546895ea1760 / sessions/s-629cf6d0-67f6-426f-abb5-21b8ddebf080
Scripts: validate11-15.py (grasp validation iterations), mt.py/st.py/vi2.py (minimal tests), pad2.py, pm.py, pa.py

## Session 4 (2025-12) — GRASP SUCCESS! Friction-based lift achieved

User direction: reproduce official LimeSimulDemo grasping method in MuJoCo + take 10 photos.

### Official demo analysis (LimeSimulDemo, cloned at C:\Users\c0a2504494\Documents\dojo\lime\LimeSimulDemo)
- **Uses gazebo_grasp_plugin — grasping is FAKED** (object gets fixed-jointed to gripper), NOT friction physics
- Picks cola cans lightened to 39g (0.39→0.039kg — heavy objects can't be lifted even officially)
- Grasp style: HORIZONTAL pinch — pick pose joint=[dir,1.75,1.4,0,-1.6,0] has fingers horizontal (+x world),
  joint5 NEGATIVE (vs our z-down +1.781 approach). Base drives forward (shift 0.175) so object ends between fingers
- Pure horizontal pinch is KINEMATICALLY UNREACHABLE for our fixed elevated base (IK err 8cm at tilt 0-35°,
  6mm at tilt 65°, exact at tilt 80-90°) — official geometry depends on the mobile base's low mounting

### THE THREE FIXES that made friction grasping work (ALL required):
1. Flat pad box geoms + contact stiffening (session 3): solref="0.002 1" solimp="0.99 0.999 0.001" on pads AND cubes
2. **Equality/mimic constraint stiffening — THE missing piece**: under contact load the default soft equality
   let the right finger get pushed open (+0.0134 vs left -0.0065!) — cube squeezed out one-sidedly.
   Fix: same solref/solimp on the <equality><joint> element. Now both joints blocked at +0.0032 at cube contact.
   Free space test alone doesn't reveal this — MUST test under load. Now baked into make_pad_scene.py.
3. **Vertical grasp orientation (tilt 90)**: at tilt 65 the pads are tilted 25° from vertical → edge-only contact,
   lost instantly on lift. At tilt 90 pad faces vertical = full face contact with cube faces.
   ALSO: axis-aligned approach matters — closing direction must align with cube faces (cube A moved to (0.17, 0)).

### Verified results (validate_pinch.py in git, pinch90.py on Colab):
- closed gq +0.0032 = properly blocked at cube width (sep 56.5mm vs cube 57mm)
- normal force only ~0.93N total but friction 3.0 → capacity ~2.8N >> weight 0.88N
- **LIFT-OK: cube z 0.0631 airborne held (one run), 0.0455 another (workspace-limited lift height varies)**
- tilt 80 partially works (cube z 0.0376 then slips)
- Photos: rl_artifacts/pinch_success.jpg (10-frame grid showing straddle→close→airborne lift)

### STACK SUCCESS (validate_stack.py in git) — full pick-and-stack verified!
Result: xy err 8.6mm, zdiff exactly 0.057. Photos: rl_artifacts/stack_success.jpg (10-frame grid).
Method (details in validate_stack.py header comments):
1. Vertical pinch grasp at A=(0.17,0) → 2. home pose transition: cube CRADLED high (z 0.144 —
   beats the vertical-carry workspace ceiling z~0.064 which makes stacking impossible)
   → 3. B placed at measured carry radius, 45° away → PURE joint1 rotation swings cube over B
   (NO IK during transport — orientation constraints fight at rotated yaw and drop the cube!)
   → 4. descend by joint2 increments (+0.06rad/40steps, sign auto-detect, only 3 iterations needed)
   → 5. release: cube moves only 0.0856→0.0845 (gentle), retract.

### PRE-TRAINING STAGE COMPLETE (2025-12, commit 9fbe2d3) — ready to train!
1. scene.xml now INTEGRATES all validated physics: build_scene.py bakes servo gains
   (arm kp400 kv40 ±8, gripper kp1500 kv15 ±4), joint frictionloss 0.02/damping 0.1 (XML postproc),
   contact exclude; then chains make_pad_scene.py (pads + contact stiffening + equality stiffening).
   VALIDATED: st5.py stacking on integrated scene reproduced exactly (xy 8.6mm, zdiff 0.057).
2. env_lime_cube.py fixed: IK was broken (6x6 jacobian vs 3d err — crashed instantly! env had never
   run since position-only IK change) → now 3x6. compute_reward rewritten to match _is_success
   (xy+zdiff) — HER relabeling was inconsistent before.
   SMOKE TESTED: 5 seeds × 30 random steps stable, success teleport detected, rewards correct.
3. train_sac_her.py READY: SAC+HER frozen hyperparams (gamma .95, lr 3e-4, batch 256, buffer 1e6,
   n_sampled_goal 4, future). EvalCallback: success rate + mp4 videos every 25k, checkpoints 50k,
   curve.png. VERIFIED end-to-end with 600-step mini run (TRAINING-DONE, 299 updates).
4. Colab setup notes: pip install stable_baselines3 imageio imageio-ffmpeg; cv2 is BROKEN on colab
   (no .ocl) — train script patches it internally; MUJOCO_GL=egl needed for render (videos).
   Measured ~34 fps on cpu device → 300k steps ≈ 2.5h per run. MuJoCo physics is CPU-bound;
   consider --steps 300k for first real run.

### TASK DECOMPOSITION DESIGN (user decision 2026-11) — 2-task curriculum
User directive: split learning into two tasks instead of end-to-end.
Rationale: full stack needs 150-200 steps (gamma 0.95 effective horizon 20 can't propagate
final reward back to grasp actions); subtasks have short horizons where frozen gamma works.
Navigation/cube-discovery is the MOBILE BASE's job (real robot) — arm tasks may assume the
cube is already in the workspace. Base alignment means real-world spawn distribution is
EASIER than training DR — train wide, deploy easy.

- TASK 1 grasp (env_lime_grasp.py): cube A random on table, success = lift to spawn+8cm
  within 3cm tol. horizon 80 steps. desired_goal = spawn pos +8cm z (HER-compatible).
- TASK 2 stack (env_lime_stack.py): episode starts with cube A ALREADY GRASPED
  (canonical carry pose CARRY_POSE + joint noise ±0.05rad, cube teleported between pads,
  close gripper, settle 100 steps). horizon 100 steps. Success/reward = original env.
- train_sac_her.py --task {grasp,stack,full}; default grasp.
- KNOWN SIMPLIFICATION: stack init distribution is canonical+noise, not the true terminal
  distribution of the grasp policy. AFTER task 1 is trained: record terminal grasp states,
  use them as task-2 initial distribution (distribution matching — critical for chaining).
- Runtime chaining: state machine — grasp policy → success detect → stack policy (~10 lines).
- Order: train grasp first, then stack. Can run on separate colab runtimes in parallel if desired.

### NEW RUNTIME (2026-11-25, old ones all expired):
runtimes/r-a65415d6-e1f1-419c-b6d9-e510279f94f2 sessions/s-6e730616-6a8c-4d45-9dbb-3e10da3e9188
T4 standard. mujoco 4.0.1. NOTE: mujoco major version bumped (was 3.x) — watch for API diffs.
Bootstrap: pip install xacro mujoco scipy stable_baselines3 imageio imageio-ffmpeg;
clone turtlebot3_lime (humble-devel); transfer rl/*.py via push_gist.ps1 raw urls.

### NEXT (training phase):
1. Launch first real training run: `python train_sac_her.py --steps 300000` in BACKGROUND on colab
   (nohup, since MCP calls time out) — monitor via artifacts_test-style logs + curve.png
2. Expect: initial success rate 0 — sparse reward means HER is critical; watch for first nonzero evals.
   If still 0 at 100k+ steps, consider reward shaping or scripted-demo bootstrapping (BC init).
3. Known limitation: env uses position-only IK with home-tilt orientation — NOT the validated vertical
   grasp. RL must discover its own grasp within this constraint; if learning stalls, revisit orientation
   control or action space (joint-space actions alternative).
4. Remaining design Q: cube mass DR 70-105g vs official demo's 39g — keep as-is until evidence.

### Real-robot correspondence note
pads = physical rubber blocks glued inside fingers (hardware mod required!). Official demo lightened
cans to 39g even with fake grasping — real gripper torque is weak.

### OAuth token refresh procedure (recurring issue)
When colab-cloud MCP fails: token in C:\Users\c0a2504494\AppData\Roaming\devin\mcp\oauth\f0ebc51063be8558.json
expires hourly. Refresh: POST https://oauth2.googleapis.com/token with client_id/secret from
AppData\Roaming\devin\mcp_config.json + refresh_token from the json, update access_token+expires_at.

## LONG-TERM VISION (user decision 2026-11-25) — self-calibrating digital-twin manipulation stack

User's project goal: publish on GitHub a complete, reproducible system for TurtleBot3-class robots:
1. MEASUREMENT TOOLS: measure real-robot friction, mass, servo response curves, camera
   intrinsics/distortion. Re-runnable anytime = aging/wear adaptation (recalibration on degradation).
2. AUTO SIM CONSTRUCTION: bake measured parameters into MuJoCo scene automatically
   (build_scene.py is already parametric — extend it), run RL training automatically.
3. DIGITAL TWIN synchronized execution: run the sim in parallel with the real robot;
   fuse camera observations with physics-based prediction (particle-filter-like state estimation)
   so the system keeps estimating cube state even when camera loses it (occlusion, too close/blurry).
   NOTE: cubes-on-table are mostly-static targets — this is an EASY case for twin fusion.
4. BEHAVIOR STACK: rule-based navigation/discovery (mobile base) + RL grasp + RL stack = full autonomy.
5. PORTABILITY: works on any TurtleBot3-variant via URDF-driven scene generation; publish with
   README, reproduction steps, demo videos.

### KEY DESIGN DECISIONS from vision discussion (fixed unless user overrides)
- RL uses STATE observations, NOT raw camera pixels (same as OpenAI hide-and-seek / game AIs).
  End-to-end image RL costs 10-100x compute — rejected for now, maybe later as fine-tuning stage.
- Perception is a SEPARATE MODULE: camera + HSV color detection / ArUco markers -> same obs layout.
  Rubik's cube saturated colors are an ADVANTAGE for segmentation. OpenCV cannot distinguish sim
  renders from real images -> perception code develops in sim, ports unchanged to real robot.
- Perception-in-the-loop training (final form): render sim camera -> run REAL perception pipeline ->
  feed its output (noise/failures included) to policy. Agent never sees ground truth. Cost ~1.5-2x
  training time (not 10x like end-to-end CNN).
- OBSERVATION NOISE RANDOMIZATION: add noise to cube pose obs during training (pos +-5-10mm,
  orient few deg). Measured mean = DR center; measured spread = DR width. SysID and DR are
  complementary, not alternatives. Post-training noise-tolerance curve = perception spec sheet.
- Cube velocities unmeasurable on real robot: test zero-velocity robustness post-training;
  if degraded, retrain with cube vel/angvel zeroed (layout unchanged).
- Real-robot RL from scratch REJECTED (QT-Opt: 7 robots x months x 580k grasps for grasping alone;
  auto-reset problem unsolved; hardware wear). Path = sim pretrain -> real fine-tune (hundreds-thousands
  of real trials, feasible) -> continual learning with real-data sysid correction (real2sim2real).
- System identification measurements (real hardware, can start NOW):
  friction via incline-slip test, cube mass via scale, servo response fitting (MOST IMPORTANT),
  checkerboard camera calibration, drop-test for contact stiffness. Trajectory-matching auto-calib
  (real2sim optimization) is the advanced form.
- MuJoCo rigid-body approximation means residual gap NEVER zero -> real fine-tuning always needed,
  but small.

### PHASED ROADMAP (vertical slice first, generalize last)
- Phase 1 (NOW): complete 2-task RL in sim (grasp, stack) + chaining demo. Includes obs-noise option.
- Phase 2: measurement tools + first real-robot sysid; reflect into sim params.
- Phase 3: perception module dev in sim (color cube faces, render, color/ArUco detection);
  real-robot zero-shot eval + fine-tuning; perception-in-the-loop retraining.
- Phase 4: digital twin synchronized state estimation (physics prediction + observation fusion).
- Phase 5: portability, full automation, GitHub polish (docs, videos, repro instructions).
  GitHub repo currently PRIVATE github.com/c0a2504494/lime_experiment — decide when to go public.

### CLARIFIED MISCONCEPTIONS (user education — do not re-explain at length)
- RL here IS genuine trial-and-error RL; scripted validation was physics-proof only, never training data.
- "Ground truth observations" are standard practice (hide-and-seek/AlphaZero also use state, not pixels).
- Task decomposition is human curriculum design; each task is still learned purely by RL.

### IMMEDIATE NEXT ACTIONS (Phase 1 continuation)
1. Finish Colab bootstrap (interrupted mid-transfer): download rl files from gist 9a43eb4dbffcc5575f567e0fc109f1eb,
   run bootstrap_colab.py (urdf expand + scene build), verify mujoco 4.0.1 compatibility.
2. Smoke-test env_lime_grasp.py / env_lime_stack.py (esp. stack init: does cube stay grasped after settle?).
3. Decide with user: add obs-noise option BEFORE first training run or after baseline.
4. Train task=grasp 300k steps in background; monitor curve.png; decision gate at 100k (if success rate 0,
   analyze and consult user re: demos/shaping).
5. Record terminal grasp states -> use as task-2 init distribution (distribution matching).


## Session 6 progress (2026-11-25) — decomposition implementation COMPLETE, ready to train

### New runtime (old T4 r-a65415d6 dead; T4 capacity unavailable again)
runtimes/r-5bb32b41-13fa-4759-839d-657794e6f393 / sessions/s-34f59485-4b22-497e-9682-98e2228c72b2
CPU standard. mujoco 4.0.1 works fine (scene compiles, both envs run, SB3 trains).
gist transfer: push_gist.ps1 works but api.github.com sometimes 500s — fallback: gzip+base64
embed in execute_code with sha256 verify (small files transfer intact in one shot).

### Stack env init debugging — root causes found (do not rediscover!)
Direct teleport into cradle pose CANNOT work (0/5 held). Failure causes in order of discovery:
1. even +-0.02rad grasp-pose joint noise tilts fingers off vertical = edge contact, fails
2. kinematic padmid z (0.0535) vs gravity-sagged dynamic (0.0483): MUST settle arm 100 steps
   before measuring teleport position, else cube floats 4mm and gets ejected by the close
3. cube must teleport RESTING ON TABLE (z = half+0.2mm), never padmid-relative z
4. **ROOT CAUSE of remaining failures: random cube B landing within 45mm of the canonical
   grasp point (0.17, 0)** — B collides with A during close. Perfectly seed-correlated.
   Fix: resample B until > 7cm from grasp point. Result: 10/10 seeds held, z 0.10-0.144.
- extracted GRASP_POSE = [0, 0.4569, 1.2681, 0.0001, 1.4166, 0] (IK once on integrated scene)
- init costs ~570 physics steps/reset (~15% overhead vs 2500 steps/episode) — acceptable.
- random actions (even 0.3 scale) shake the cube out within ~10 steps — EXPECTED physics
  (cradle hold is quasi-static), not a bug. Watch SAC's gentler exploration instead.

### Verified working end-to-end
- bootstrap_colab.py fixed: runs build_scene.py main as subprocess + verifies 4 critical
  scene features (exclude, frictionloss, pads, solimp) — FAILS LOUD if missing.
- env_lime_grasp: 55D obs, goal = spawn+8cm, rewards correct.
- env_lime_stack: init reliable (10/10), TRAINING-DONE on 400-step mini run (299 updates).
- BOTH tasks pass mini training runs on mujoco 4.0.1 (rc=0, SAC updates flowing).

### PENDING USER DECISIONS (block training launch)
1. obs-noise randomization: implement before first real run (recommended) or after baseline?
2. launch --task grasp --steps 300000 (est. 2.5-3h CPU)? Colab budget consumption.
3. stack task learnability risk: harsh exploration (cube drops fast). Decision gate at 100k:
   if eval success still 0, consult user re: demos/shaping/curriculum.
4. remember: after grasp training, record terminal grasp states for stack init distribution.


### URGENT RESUME INSTRUCTIONS (2026-11-25 late) — training launch blocked by MCP outage

State: everything is READY. obs-noise (4mm std, position-only, goals stay true) implemented
in env_lime_cube.py as default obs_noise_pos=0.004. NOT yet transferred to Colab.
The colab-cloud MCP server died mid-session (token was refreshed OK but server process
unreachable — needs T3/devin restart). NOTHING was launched yet.

TO LAUNCH TRAINING (first thing next session, ~5 min):
1. verify colab-cloud MCP is back (list_runtimes); runtime r-5bb32b41-13fa-4759-839d-657794e6f393
   session s-34f59485-4b22-497e-9682-98e2228c72b2 (if dead: new CPU runtime + pip install xacro
   mujoco scipy stable_baselines3 imageio imageio-ffmpeg + clone turtlebot3_lime + gist files
   + python bootstrap_colab.py — full procedure earlier in this file)
2. transfer env_lime_cube.py (gzip+base64+sha256 method; hash in git or recompute locally)
3. smoke: noise diff ~mm scale, achieved_goal stays true
4. launch BOTH in background (nohup, MUJOCO_GL=egl):
   python train_sac_her.py --task grasp --steps 500000 --out /content/work/run_grasp
   python train_sac_her.py --task stack --steps 500000 --out /content/work/run_stack
   (~4-6h each on CPU; parallel on same runtime acceptable — compute is ~0.08 units/h, nearly free)
5. monitor: run_*/log.txt, curve.png, eval videos every 25k steps. Decision gate at 100k:
   eval success still 0 -> consult user re: demos/shaping before burning more compute.
6. Colab compute budget measured: CPU standard 0.07-0.08 units/h -> 100 units/month Pro
   quota is effectively unlimited for this project (~1300h). GPU unnecessary (physics CPU-bound).


## TRAINING RUNNING (2026-11-26) — first real SAC+HER runs launched

### Active runtimes (2 parallel, both CPU standard)
- grasp: runtimes/r-90332cf3-024a-47ef-9366-c77b0731043d sessions/s-ddf4b6f4-8d0c-47d5-9778-f4d70475de3d
  `python train_sac_her.py --task grasp --steps 500000` — measured 28.4 steps/s, ETA ~4.8h
  pid 1397, log /content/work/run_grasp/log.txt
- stack: runtimes/r-5fb8fdba-f31f-48f6-a90a-ee9f2f233609 sessions/s-700f1482-3bc6-405d-a2be-7df99e2f0e80
  `python train_sac_her.py --task stack --steps 500000` — measured 22.2 steps/s, ETA ~6.2h
  pid 736, log /content/work/run_stack/log.txt
- parallel on one runtime halves fps (2 vCPU); two separate runtimes = full speed each.
  Cost trivial: ~0.08 units/h/runtime (Pro quota 100/month).

### Training config active
- obs_noise_pos=0.004 default ON (env_lime_cube.py). achieved_goal stays TRUE
  (fixed bug: noise initially leaked into achieved_goal — HER credit assignment would
  have been corrupted; caught by assertion in pre-launch smoke test).
- checkpoints every 50k steps, eval success rate + mp4 every 25k, curve.png in run dir.

### MCP outage root cause found (do not rediscover!)
PowerShell Set-Content/Out-File -Encoding UTF8 writes a BOM (EF BB BF). The colab-cloud MCP
server CHOKES on the BOM in the oauth json and fails to start at all ("Failed to connect to
MCP server"). FIX: write with [IO.File]::WriteAllText + UTF8Encoding($false), then refresh
token as before. After BOM removal + token refresh the server came back immediately.

### Monitoring / next actions
1. check progress: parse `total_timesteps` from run_*/log.txt; eval success rate appears
   every 25k steps in log + curve.png
2. DECISION GATE at 100k: if eval success rate still 0 for grasp, consult user before
   burning more compute (options: scripted-demo bootstrapping, light shaping, action scale)
3. after grasp succeeds: record terminal grasp states -> replace canonical init in
   env_lime_stack (distribution matching) -> retrain stack
4. artifact pull: curve.png + eval mp4s via base64 in stdout (small files OK)
5. runtime death = total loss (ephemeral disk). Checkpoints are the only mitigation;
   if a runtime dies, restart training from scratch — compute is nearly free.

`n### LAUNCH LESSON (2026-11-26): Popen children of the Jupyter kernel DIE when the kernel/session cycles (proxy token expires hourly). First 500k runs died at ~25k steps. FIX: always launch with `start_new_session=True` AND `nohup` — verified relaunched OK. Checkpoint interval 50k means <50k progress is always lost on death; consider 25k checkpoints for long runs.
`n### CRITICAL FIX (2026-11-26 05:20 UTC): training died at exactly ~25k steps REPEATEDLY — NOT kernel death. dmesg showed SEGFAULT in libLLVM/libc = EGL software rendering (llvmpipe) crashing inside eval video rendering at first 25k eval. FIX: video=False default in EvalCallback (patch committed 076c656) — in-training rendering disabled, success-rate eval kept. Videos must be rendered POST-HOC from checkpoints in separate processes. BOTH runs relaunched with patch at ~05:20 UTC: grasp pid 42372 runtime1, stack pid 40903 runtime2. VERIFY: processes must survive PAST 25k steps (~15min after launch) = fix confirmed. File transfer note: large base64 through execute_code corrupts — use gist raw download + tiny string patches instead (gist 10eb2b8bdafee1879f16026244226771 raw URLs work unauthenticated).
`n### RELAUNCH ROUND 3 (2026-11-27) — artifact auto-sync implemented`nRound-2 training likely COMPLETED but artifacts were LOST when runtimes hit 24h expiry (never pulled off ephemeral disk). Fix: train_sac_her.py now auto-syncs eval_history/curve/latest checkpoint to per-task artifact gists every 25k eval + at training end (never raises on network failure). ARTIFACT GIST IDS: grasp=1220c89d6a9fb276dd878447f29166a1 stack=e5d40339e58af05e0ead16a3a237160f. Runtime needs: /content/work/.ghtok (github token, get locally via git credential fill) + env ARTIFACT_GIST=<id>. Source gist 10eb2b8bdafee1879f16026244226771 has ALL 7 current files incl video-fix+sync — bootstrap = download all raw files, pip install stable_baselines3 imageio imageio-ffmpeg, run bootstrap_colab.py (builds+verifies scene), write .ghtok, launch with ARTIFACT_GIST env + nohup + start_new_session. LOCAL PYTHON IS STUB (WindowsApps) — never trust local py_compile, compile-check on Colab. Token transfer: write .ghtok via execute_code directly (small string). NOTE: git push failed non-fast-forward — check git state locally first!

### ROUND-3 RUNNING (2026-11-27 09:45 UTC) — both trainings launched WITH artifact sync
Runtime1 grasp: runtimes/r-8ae8d89d-6c8f-42d7-b1e4-e3f344bb9378 sessions/s-458dcdeb-9d3b-46f5-a552-8787651af2a0 pid 1076
Runtime2 stack: runtimes/r-57279967-b2d8-4391-bae0-e1325802b024 sessions/s-338d5bfb-4b92-4287-ab7f-3e568e847e2d pid 1451
Both: scene verified, 500k steps, ETA ~5-6.5h (done ~15:00-16:30 UTC). Runtime 24h expiry ~09:30 UTC 11-28 — AFTER training ends, safe margin.
Artifact sync TEST-PASSED (gist PATCH 200 from runtime). Sync every 25k eval: eval_history.json, curve_png.b64, ckpt_latest_zip.b64 into artifact gists. VERIFY SYNC at first eval (~10:00 UTC): read gist 1220c89d6a9fb276dd878447f29166a1 — should contain eval_history.json with real data.
CRITICAL: 25k-step wall is the crash-test milestone (~15min after launch). If processes survive past 25k AND gist has data, both fixes confirmed.
If runtimes die before completion: artifacts survive in gists — can resume by loading ckpt_latest. Runtimes expire 24h after creation regardless.

### ROUND-4 RUNNING (2026-11-28 ~10:15 UTC) — demos + fixed sync
Runtime1 grasp+demos: runtimes/r-3f7c30db-49b1-403e-87b2-df65e820be86 sessions/s-30db3927-836f-42c9-a98b-b53fe1e1941a — 300k steps, 5302 demo transitions prefilled (101 successful scripted grasps), artifact gist 1220c89d6a9fb276dd878447f29166a1
Runtime2 stack: runtimes/r-6d18de1d-d257-4a2e-b67e-3482bc597140 sessions/s-eef4050b-8aba-43f2-9e77-54727035437a — 400k steps (reduced: round3 hit 100pct by 250k), no demos (self-learns), artifact gist e5d40339e58af05e0ead16a3a237160f
FIXED in train_sac_her.py: numeric ckpt sort, brute-force upload every sync, ckpt before eval ordering, 25k ckpt cadence, --resume flag (gist warm-start), --demos prefill (vectorized for HerReplayBuffer.add — needs [None] batch dims)
Demo generator: make_grasp_demos.py — padmid-servo phase machine through env actions, 67% scripted success, lift target +12cm margin (ceiling ~5.5cm real lift)
VERIFY at first eval (~15min after launch): gist ckpt_latest.txt must say sac_25000 (not sac_50000 stuck!) and eval_history must accumulate.
Runtime expiry ~10:05 UTC 11-29. Training ETAs: grasp ~3h (300k), stack ~4h (400k).

### RENDERING on Colab (hard-won, 2026-11-28): EGL segfaults natively on current colab runtime images (llvmpipe/libLLVM crash, no traceback, silent death — killed training 2x at 25k eval before video was disabled). FIX: MUJOCO_GL=osmesa + apt-get install libosmesa6 — VERIFIED WORKING for offscreen render. Use render_eval.py as separate process with -u (unbuffered). NEVER use egl for rendering on colab.

### MCP-independent direct colab channel (2026-11-28): colab-cloud MCP client layer breaks often (token hourly expiry + harness issues). WORKAROUND: rl/_colab.py — direct MCP-over-HTTP JSON-RPC client to colaboratory.googleapis.com/mcp using oauth json (auto-refreshes). Usage: uv run --no-project python _colab.py <session> <codefile.py> [timeout] or generic: _colab.py tool <toolname> <args.json> [timeout]. KEY FACTS: server is STATELESS (no session header needed); response is SSE, may not close — read until result appears; oauth json MUST NOT have BOM (powershell Set-Content -Encoding UTF8 adds BOM and breaks clients — rewrite with python). uv run python works on user win PC (python/py commands are broken stubs). NEVER render on training runtimes: train+render died simultaneously on BOTH runtimes at ~95-100k steps (OOM-killer signature: silent death, kernel survives, disk intact). Renders must use separate runtime or wait for training completion.

### VIDEO PIPELINE SOLVED (2026-11-28): torch and osmesa/EGL CANNOT coexist in one process (both LLVM-based — silent native crash, no traceback). Solution: 2-process pipeline — (1) rollout_dump.py: torch-only, no rendering, records data.qpos per step to traj.npz; (2) render_traj.py: mujoco-only (no torch), injects qpos + mj_forward + osmesa render to mp4. Scripts on render runtime /content/work. Dedicated render runtime: runtimes/r-cdd2b67b-d646-4c36-958c-4637c0c3d840. NEVER render on training runtimes. Direct colab client rl/_colab.py works (token auto-refresh).

## LOCAL RENDER PIPELINE (2026-11-29) — no Colab needed for videos anymore
- rl/.venv-render (uv venv) has mujoco/torch/sb3/imageio/xacro — pip is absent, use
  `uv pip install --python rl/.venv-render/Scripts/python.exe <pkg>`
- rl/bootstrap_local.py: builds scene.xml from external/turtlebot3_lime (xacro expand +
  link6 dedup + servo/pad/stiffening chain). Output rl/render_local/scene.xml, VERIFY-PASS.
- rl/rollout_local.py: torch+mujoco rollout, saves qpos trajectories to render_local/traj_*.npz
- rl/render_local.py: torch-free glfw render to mp4 (Windows glfw works, no osmesa needed;
  still keep torch out of the render process by habit)
- Full pipeline bootstrap→rollout→render takes ~5 MINUTES locally. ffmpeg/imageio prints
  "MemoryError/We had to kill ffmpeg" when reading whole mp4s into a list — iterate frames instead.
- scene built locally compiles identical nq22/nu7 and policies reproduce 3/3 success on both tasks.

## STRICT-PLACEMENT TRAINING (2026-11-29 early JST) — round 5
- Motivation measured (measure_release.py): lenient stack policy NEVER opens gripper in 7/10
  positional successes; forced release afterwards = 0/10 cubes stay. Lenient success is hollow.
- env_lime_stack_strict.py: strict success = position AND gripper open AND no pad contact AND
  velocity ~0 AND face-alignment upright (cube-aware: any face flat down counts, not z-axis!).
- Hybrid demo generator (make_stack_demos.py): lenient policy transports, scripted oracle does
  descend/release/retreat. 140/260 strict success, 3886 transitions in demos_stack_strict.npz.
- STRICT GIST: 96a81834af731445f624fea3ea205153 (seeded with lenient 400k ckpt for warm start,
  demos in demos_npz.b64)
- RUNTIME: runtimes/r-abae3f75-edb9-4f8a-88c5-f8a9a2318a85 sessions/s-739761c5-e01f-4ecd-a111-29b283262fe3
  training: train_sac_her.py --task stack_strict --steps 200000 --demos ... --resume, log train_strict.log
- Early signal: strict success_rate 0.25 at step 630 (warm+demos ignition works). fps 33 -> ~100min.
- create_runtime correct schema: {"runtime":{"runtimeSpec":{"variant":"VARIANT_CPU","accelerator":"NONE","shape":"SHAPE_STANDARD"}},"requestId":"<uuid4>"}
  — top-level accelerator/shape are REJECTED (unknown field); nested runtimeSpec required.
- SECURITY LESSON: bootstrap payload echoed git clone command with embedded token into boot.log
  (visible in transcript). NEVER echo commands containing tokens — scrub the echo in sh() or use
  git credential helper / extraheader instead of token-in-URL. Token in this session's transcript
  should be rotated after training completes (gist sync depends on it until then).

## Workspace expansion (2026-12, commit 3082de3) — polar sector + random yaw
- User decision: forward 120deg sector (theta +-60), radius = validated reach.
- env_lime_cube.py: spawn_mode="polar" (r uniform 0.13-0.26m, th +-60deg) + random_yaw=True
  (cube yaw uniform 0-360). Opt-in — rect default unchanged, running trainings unaffected.
- MEASURED (measure_grasp_grid.py/_yawtest.py): kinematic z-down reach OK everywhere in
  10-30cm x +-60 (target rot = IDENTITY for z-down, NOT diag(-1,1,-1) — past validations
  converged by luck via 180deg-ambiguous cost). Scripted grasp: center column 10-26cm ok,
  +-40-60deg fail (orientation drift in position-only-IK servo, not physics). Yaw 0-90deg
  ALL PASS at center — yaw is NOT a grasp blocker (rubber pads conform). So: random yaw
  is safe for demo generation; wide angles need learned-policy or yaw-aware scripting.
- Expansion training round (queued, after strict finishes): fine-tune strict policy with
  spawn_mode polar + random_yaw; demos can be scripted-generated (yaw-safe) in sub-region.

## STRICT STACK TRAINING — converged fast (2026-12): eval t=25k 60%, t=50k 100% (!),
## rollout success 0.76 @71k. Warm start lenient-400k + 3886 hybrid demo transitions worked.

## CRITICAL BUG FIXED (commit pending): spawn overlap explosion
- Cube separation was 5cm < cube width 5.7cm (and jitter applied AFTER the check!) —
  interpenetrating spawns exploded during settle, scattering cubes meters. Corrupted a
  fraction of ALL training episodes to date. Fixed to 7.5cm pre-jitter (min ~6.5cm post).
- Retry-chain evaluation (rollout_chain.py): chain mechanics work (fumble detect ->
  scripted joint-space RETURN home -> regrasp). First-try strict success 27/30 = 90%.
  The 3 failures were spawn explosions NOT policy fumbles — retry capability UNMEASURED.
- USER DESIGN DIRECTIVE: grasp must stay top-down vertical pinch; near-B regrasp requires
  gripper-yaw selection perpendicular to A-B line (pads descend beside A, not into B).
  Random-yaw training + close-proximity spawns should teach this jointly.

## EXPANSION ROUND RUNNING (2026-11-29) — stack_strict_x launched
- Gist: 00bb2a58aaf676765ca1f6cd1f193c69 (seeded strict-200k + strict demos 3886 transitions)
- Runtime: r-abae3f75-edb9-4f8a-88c5-f8a9a2318a85 session s-739761c5-e01f-4ecd-a111-29b283262fe3 (REUSED — no rebootstrap)
- Config: --task stack_strict_x --steps 250000 --resume (warm start confirmed 3709530 bytes)
- Task = strict criteria + spawn_mode polar (r13-26cm x fwd +-60deg) + random_yaw (both cubes,
  held cube A yawed in straddle) + diverse_init (3x carry-pose noise = chain handoff coverage)
- Chain postmortem data (16 seeds deterministic): clean 25%, retry-success 1/16 (seed 13 works!),
  fail 69% — root cause = handoff state out of distribution, NOT policy weakness.
  Grasp init requires HOME pose + OPEN gripper (strict-env pinch init silently breaks it).
  Demo video: Videos/eval_fullchain.mp4 (seed 4/13/12 — ep1 is the retry-success)
- Obs noise is scan-order dependent unless np.random seeded per episode (rollout reproducibility trap)

## ROUND-2 CONTINUATION RUNNING (2026-11-29) — placement precision focus
- User goal: increase FIRST-TRY chain success (was 31% clean / 44% with retries)
- Failure analysis: dominant failure = placement precision (release happens but misses strict
  criteria), NOT transport drops (diverse_init fixed those) — so continued stack training is the lever
- Runtime: r-4e75d7f5-6ce5-46b0-9428-a83848ba3b0b session s-c1ab5182-99d4-4c8f-965b-fae352ebf0cd
- Gist: 34466dc2682e2d03d83893cee29d81a7 (seeded strict_x-250k + strict demos)
- Config: --task stack_strict_x --steps 250000 --resume (warm start 3709539 bytes confirmed)
- Chain harness now has post-release VERIFYFAIL retry path (user design); scan with it: same 7/16
  but seed 9 revealed systematic-placement-failure mode (retry loop works, placement quality doesn't improve)
- TOKEN SCRUB reminder: boot payload echoes token into boot.log every bootstrap — scrubbed on-runtime
  but transcript exposure means ROTATE TOKEN after all training done (still pending!)

## ROUND-2 COMPLETE + GRASP_X LAUNCHED (2026-11-30)
- stack_strict_x round2 (250k cont.): chain test 16 seeds **10/16 eventual success, 9-10 first-try** (up from 7/16 & 5/16). Placement precision much improved (32-50 steps typical). Video: eval_chain_round2.mp4.
- eval curve round2: 0.6-0.8 stable, warm start effective immediately (25k=0.8).
- Remaining chain failures: 4 fumble-after-release (wide/far placement), 1 grasp-entry, retry machinery all functional.
- grasp_x task launched: polar+yaw expansion of grasp skill. Runtime r-b37edef4 session s-5fb1e0ce (in _cursess.txt), gist 0e8315dde9ff918273aa820fe27f67f2, 200k steps, warm lenient-grasp + 3488 polar/yaw demos (scripted success only 40% in expansion distribution — physics allows it, script doesn't).
- GOTCHA: gist API truncates files >1MB — must fetch raw_url with auth header (see patched _launchgx_remote.py). .ghtok written by boot was bad (401) — rewritten via _fixtok pattern fixed it; verify token on runtime before use.

## CARRY HANDOFF + GRASP_X_WIDE LAUNCHED (2026-11-30)
- Root cause of grasp_x chain drop (10/16 -> 6/16) diagnosed visually & numerically:
  1. Direct handoff at z=6cm left stack policy starting far outside its trained CARRY_POSE (z~14cm).
  2. Wide-angle edges (|theta|>35 deg) caused grasp_x to stretch/freeze or sweep cubes off table during retry.
  3. Test bug: rollout_fullchain.py hardcoded cube A quat=[1,0,0,0] even when random_yaw=True.
- Fix in rl/rollout_fullchain_x.py: synchronized CARRY handoff (0.2s grip seating at -0.010 + 0.8s joint-space linear interp to CARRY_POSE).
  - Same benchmark jumped **6/16 -> 11/16** (new best; carry_drops dropped 52 -> 1; failed seeds 0, 3, 4 all converted to wins). Video: eval_chain_carry.mp4.
  - Strict true both-cube random yaw (A+B 0-360): **6/16** (grasp1 15/16, first-try 2/16 + retry 4/16).
- Launched `grasp_x_wide` (polar_wide: outer +-30..60 deg weighted + center retained, both cubes random yaw 0-360):
  - Runtime: `runtimes/r-3d2ac3b3-5e8f-46cb-b00e-401f6f3d75e5`, session `s-9eab9acb-4ddd-4aff-a15e-d027dc281e1c` (in `_cursess.txt`), log `/content/work/train_gxw.log`.
  - Gist: `6c56c2188fc525eb989374d1887d2960`, 200k steps, warm-start from `ckpt_grasp_x.zip` + 3488 demos. Running at ~65 fps.

## GRASP_X_WIDE COMPLETE + PERCEPTION AUDIT (2026-11-30)
- `grasp_x_wide` completed 200k steps. Eval history: 25k:0.4, 50k:0.8, 75k:0.8, 100k:0.4, 125k:0.6, 150k:0.8, 175k:0.8, 200k:0.8 (rew -58.8 -> -37.0). Saved locally at `rl/artifacts_render/ckpt_grasp_x_wide.zip`.
- Single-task `polar_wide` + both-cube random yaw (10 eps): **9/10 total, 5/5 (100%) on wide angles |theta|>=30 deg** (+39.8, -41.2, -32.6, +44.5, -49.6 deg; 24-40 steps). Video: `eval_gxw_200k_single.mp4`.
- Full-chain strict both-cube random yaw (16 seeds): **5/16** (first-try 2/16, retry wins 3/16). Key shift: grasp policy now reliably regrasps 4-8 times in a row even at wide edges, so the remaining bottleneck is cleanly isolated to `stack_strict_x` placement accuracy. Videos: `eval_chain_gxw200k.mp4`, `eval_latest_overview.mp4`.
- Perception audit (read-only): existing `dojo/lime2/practice_ws/images/my_dtcs.py:d_cube` merges all colors into a single 2D centroid. Real-robot RL needs: (1) separate 2-cube tracking (A vs B), (2) depth+TF 3D center (+28.5mm offset), (3) table-plane segmentation + color/YOLO, (4) occlusion FK fallback while grasping/holding, and (5) **BUG FOUND (unfixed per user request)**: `rl/deploy/obs_builder.py` defaults cube quats to xyzw `[0,0,0,1]` while `env_lime_cube.py` trains on MuJoCo wxyz `[1,0,0,0]`.

## REAL-LIME SCENE (-12cm + CHASSIS/LIDAR/REALSENSE) & GRASP_REAL LAUNCHED (2026-11-30)
- User pointed out real TurtleBot3 Lime cubes sit **12cm below arm base** (URDF `base_footprint` -> `link1` is +13.0cm) and chassis/LiDAR collision risk. Legacy scene had table at z=0 with no chassis.
- Implemented `real_lime=True` in `rl/build_scene.py` (`table_z=-0.12`, URDF collision geoms `chassis_col`, `lidar_col`, `realsense_col`, `wheel_l_col`, `wheel_r_col`, plus onboard `realsense` camera). Preview verified in `rl/render_local/preview_lime_real.png` (IK err 0.0mm, zero robot collision at r=20cm).
- Implemented `table_z`, `collision_penalty=1.0`, and `spawn_mode="real_lime"` (r 16.5-24cm, theta +-45deg, >4.8cm chassis-box clearance, both cubes random yaw 0-360) in `rl/env_lime_cube.py`.
- Generated 48/160 clean collision-free scripted demos (`demos_grasp_real.npz`, 2760 transitions; 18 collisions cleanly caught & excluded).
- Launched `grasp_real` fresh training (250k steps) on Colab:
  - Runtime: `runtimes/r-36175ce8-3205-41f7-90c0-17dde6da9828`, session `s-f8a91fc8-57f9-4cf5-8c98-024d235b31d1` (in `_cursess.txt`), log `/content/work/train_greal.log`, PID 1885.
  - Gist: `68402ee7f6cd3f596b208aca06f97e49` (auto-sync every 25k).
  - Completed 250k: eval 150k:0% -> 175k:20% -> 200k:40% -> 225k:40% -> 250k:60% (rew -80 -> -57.4). 12-ep eval: **0/12 robot collisions**, 2/12 succ (still climbing fast). Saved at `rl/artifacts_render/ckpt_grasp_real.zip`. Video: `eval_grasp_real_250k.mp4`.

## STAGED REAL-LIME PIPELINE READY (2026-12-01)
- Implemented `stack_strict_real` in `rl/env_lime_stack.py` (`GRASP_POSE_REAL=[0, 1.1652, 1.1887, 0, 0.7877, 0]`, 5/5 held, 0/5 chassis/lidar collision) & `rl/train_sac_her.py`.
- Implemented pure scripted oracle `ScriptedPlacerReal` in `rl/make_stack_demos.py --real-lime` -> generated **93/180 (52%) clean collision-free strict stacking demos** (`demos_stack_real.npz`, 3993 transitions; 36 collisions caught & excluded).
- Uploaded `demos_stack_real.npz` to stack gist `3fefaa796a3fb7ff013970ccddfbf0ed`.
- Implemented unattended 3-stage pipeline `rl/run_staged_real.py` (Stage 1: `grasp_real` +250k resume on gist `68402ee7f6cd3f596b208aca06f97e49` -> Stage 2: `stack_strict_real` 250k on gist `3fefaa796a3fb7ff013970ccddfbf0ed` -> Stage 3: `stack_strict_real` +250k resume -> `pipeline_status.json` synced to stack gist). Ready to launch on Colab once OAuth refreshed.

## REAL-LIME STAGE 1+2 COMPLETE & FLOOR-PENETRATION GUARD (2026-12-01..02)
- Staged pipeline ran ~3.6h on Colab: Stage 1 (`grasp_real` 500k total) completed with **eval 225k:100%, 250k:100%** (single eval 9/12, **0/12 robot collisions**). Stage 2 (`stack_strict_real` 250k) completed with **eval 60%** (single eval 8/12, **0/12 robot collisions**). Stage 3 reached 75k before runtime timeout (Stage 2 250k adopted as best).
- Real-lime full chain (`rl/rollout_fullchain_real.py`, z=-12cm + chassis/lidar/realsense + both-cube random yaw + synchronized CARRY handoff): **9/16** all first-try (videos: `eval_real_lime_fullchain.mp4`, `eval_real_lime_mix.mp4`).
- User caught floor penetration from side-view video: gripper palm tips extend 11.1mm below `ee_site` (pad bottom 8.7mm below), so old `+10mm` clamp + soft table caused -11..-14mm penetration on successes and -55.2mm on failure.
- Fixed in `rl/make_pad_scene.py` (contact stiffening on `table` geom) & `rl/env_lime_cube.py` (`floor_clearance=0.022`, per-substep `_pad_min_z()` lookahead guard at +8mm, and arm-vs-table contact added to `_has_body_collision()`).
- Re-measured 16 seeds (zero retraining): worst penetration reduced **-55.2mm -> -3.6..-4.2mm** (seed 0 +7.7mm clear), full-chain score improved **9/16 -> 10/16** all first-try. Video: `eval_real_floorguard.mp4`.

## 2.0s GRIPPER + TOGGLE PENALTY + SHORTEST PATH LAUNCHED (2026-12-02)
- Floor-guard polish Stage 1 (`grasp_real` +150k -> 650k) completed at eval 80% steady; single eval 9/12 with worst pad penetration cut to **-1.8mm** (over half +2.9..+7.5mm clear). Video: `eval_grasp_fg650k.mp4`.
- User requested 3 realism/efficiency upgrades: (1) **2.0s** gripper open/close travel (`grip_open_sec=2.0`, `grip_close_sec=2.0`, 40 steps @ 20Hz), (2) wasted open/close chatter penalty (`grip_toggle_penalty=0.4`), (3) shortest smooth path penalty (`action_penalty=0.08` on `||a||^2 + 0.5||da||^2`). Horizons extended to 120 (grasp) / 140 (stack).
- Baseline measurement on 0.6s gripper confirmed old 650k policy chattered 3-5 toggles/ep in 5/8 episodes.
- Generated 2.0s clean demos: `demos_grasp_real_2s.npz` (21 eps / 1388 transitions distilled from fg650k) and `demos_stack_real_2s.npz` (49/140 eps / 3528 transitions via `ScriptedPlacerReal --grip-sec 2.0`).
- Launched fresh 2-stage auto pipeline on Colab:
  - Runtime: `runtimes/r-bb8a42d3-3e27-4474-b6a0-666b89024a52`, session `s-3c11e7ae-a9df-4f25-af90-67e0c41acd31` (in `_cursess_fast.txt`), log `/content/work/fast2s.log`.
  - Stage 1 (`grasp_real_fast` 200k warm-start from fg650k): gist `fb812e0b9d9ddd135d40e010d1b45bfb`.
  - Stage 2 (`stack_strict_real_fast` 250k warm-start from s2_250k): gist `dd312f073506f25517ef6fba704b6695` (also carries `pipeline_status.json`).

## 1.0s PROGRESSIVE CURRICULUM COMPLETE (2026-12-02..03)
- Direct jump to 2.0s gripper stalled at 0% (freeze trap from penalties + 40-step sparse exploration bottleneck). Fixed by: (1) penalizing only 2nd+ grip toggles (`self._grip_toggles >= 2`, `0.15`), light `action_penalty=0.01`, `gamma=0.98`, (2) progressive curriculum `rl/train_curriculum_grip.py` (`0.3s -> 0.6s -> 1.0s` per user target 1.0s) with entropy refresh (`min_ent=0.03`) and Auto-DAgger 1-toggle clean demo injection at each stage.
- **ALL 6 STAGES COMPLETED (`ALL_DONE`)** on Colab:
  - Grasp (`0.3s -> 0.6s early-grad -> 1.0s 150k`, gist `fb812e0b9d9ddd135d40e010d1b45bfb`): best checkpoint `curr_grasp_10ds_120000.zip` (`ckpt_curr1s_grasp_120k.zip`) hit **eval 100% (1.9s, 1.4 toggles)** and **10/12 (83.3%) single eval** (avg 2.09s, 2.2 toggles, half at exactly 1 toggle). Video: `eval_curr1s_grasp_best.mp4`.
  - Stack (`0.3s -> 0.6s early-grad 80%x2 -> 1.0s 150k`, gist `dd312f073506f25517ef6fba704b6695`): `ckpt_curr1s_stack_latest.zip` hit **eval 60%** steady and **6/12 single eval** (avg 1.95s, 2 eps at exactly 1 toggle).
  - Real-lime 1.0s full chain (`rl/eval_real_1s_chain.py`): **4/16** all first-try (3.7-3.9s for clean wins; video: `eval_real_1s_fullchain.mp4`). Main gap in 1.0s chain is `CARRYDROP` (6/16) during `GRASP->CARRY` transition because `CARRY` lifts before 1.0s gripper finishes firm seating.

## STACK 1.0s FINISH & TRUE TERMINAL-BANK MATCHING LAUNCHED (2026-12-03)
- `stack` 1.0s +250k finish (`ckpt_stack1s_fin250k.zip`) completed with **eval 100% x2** at 250k; single eval jumped **6/12 (50%) -> 9/12 (75%, avg 1.64s, 3 eps at 1 toggle)**. Video: `eval_stack1s_fin250k.mp4`.
- 55-dim obs diff diagnosed the chain gap: canonical stack `reset()` grips deep (`ca - ee = -1.7cm`), while real 1.0s grasp policy with floor guard grips near top edge (`ca - ee = +3.2cm`, 5cm shift) -> drops on `CARRY` flip or stack launch.
- Implemented true terminal-distribution matching (`rl/record_grasp_terminals.py`, `terminal_bank` in `rl/env_lime_stack.py`, `--terminal-bank` in `rl/train_curriculum_grip.py`):
  - Recorded **182/260 true 1.0s grasp terminal states** (`grasp_terminals_real1s.npz`) with NO `CARRY` flip needed.
  - Smoke test with `ScriptedPlacerReal`: **16/30 (53%) clean collision-free stacking** directly from true grasp terminals!
  - Launched 250k matched stack training on live Colab runtime `r-6c848f41` (session in `_cursess_s1s.txt`, log `/content/work/stack_matched_1s.log`), gist `3532e6f00c378724de6d0630e1c7c6ef`, warm-start from `fin250k` (`n_updates=760k`), `gamma=0.98`, Auto-DAgger from true terminal bank, ~48 fps.
  - **COMPLETED 250k (`ALL_DONE`)**: bank single eval **8/12 (66.7%)**; direct NO-CARRY 1.0s full chain jumped **1/16 -> 6/16 (all first-try, 0 CARRYDROP)** with fast 2.4-3.8s clean completions (seed 8: 2.4s, seed 9: 3.0s, seed 15: 3.1s, seed 2: 3.8s). Saved at `rl/artifacts_render/ckpt_stack_matched1s_250k.zip`. Video: `eval_matched1s_250k.mp4`.
