# PhysVLA in WeightSmith

PhysVLA adapts a VLA checkpoint without gradients. It records ordinary policy rollouts, asks the physics agent for bounded probes, and passes a physics report to a Python code-policy agent. A reference is eligible only after it completes the task in the simulator within the wrench limits. The WSP agent gets the report, executed reference, source code, the incumbent rollout, and statistics for the editable weights.

The editor runs WeightSmith's NumPy helpers against the incumbent. A candidate becomes the incumbent only after it improves paired validation success, meets the original-condition retention limit relative to the base, and stays within the validation wrench limits. The output is a WeightSmith edit against the original checkpoint. Held-out evaluation uses the selected VLA for both the base and frozen-edit arms.

## π₀ on ForceBench

Use the [task-trained π₀ release](https://huggingface.co/hanxuan2003/ForceBench-Pi0) with the [packaged π₀ OpenPI runtime](https://github.com/forcebench-platform/ForceBench/tree/31acf7353d2f723985e6576a5708f67a81707d61/baselines/pi0). For Faucet Direction, download the full `checkpoints/faucet_force_turn/9999` directory and use its `assets/coribench/faucet_force_turn_224_200_20260904/norm_stats.json`.

In the experiment configuration, set `model.factory` to `weightsmith.physvla.pi0:Pi0` and supply `python`, `forcebench_checkout`, `checkpoint`, and `norm_file` as model options. Set `execute_chunk` to 50 to match the released policy. π₀ consumes the two RGB views, TCP state and instruction. The simulator still records wrist wrench for PhysCaP and limit checks. WeightSmith exposes `state_proj` and `action_out_proj` tensors by default.

Use `"mode": "baseline"` to freeze the unedited checkpoint with zero patch attempts and tokens. Use `"mode": "full"` with an agent command to run the full adaptation.

## ForceBench run

Set up the [ForceBench simulator and assets](https://github.com/forcebench-platform/ForceBench#readme) and the [archived ForceVLA model environment](https://github.com/forcebench-platform/ForceBench/tree/main/baselines/forcevla) separately. Install WeightSmith in both Python environments, including the checkout containing this method. The model worker uses the archived ForceVLA numerical model and inference transforms with the task's original normalization. Its inputs are the two RGB views, 7D TCP state and 6D wrist wrench. The simulator and code policy share the 15 Hz, absolute 7D TCP action contract.

The [checkpoint release](https://huggingface.co/hanxuan2003/ForceBench-ForceVLA) includes `faucet_force_turn` and `nut_thread`. Preserve the complete `params/` tree and use the normalization from that same task checkpoint. Start with Faucet Direction and keep its benchmark checkpoint and instruction fixed across all arms.

### GX10 model runtime

On NVIDIA GB10 with JAX 0.5.3, set `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false` in the experiment shell. This resolves an XLA BF16 compilation failure encountered with the archived ForceVLA runtime. The setting is inherited by the model worker.

For the Isaac Sim 6.0.1.0 environment on GX10, use the CUDA 13.0 builds of PyTorch 2.11.0 and TorchVision 0.26.0. The CUDA 12.8 build fails to compile a control kernel for GB10's compute capability 12.1. On ARM64, scope `LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1` to the experiment launch. WeightSmith runs Kit in a separate process so that Kit shutdown leaves the experiment process and its output files available.

The released Faucet Direction checkpoint was restored on GX10 with its original normalization. A smoke test with synthetic RGB, TCP state and wrench produced finite `50 × 7` action chunks. Reversing the wrench changed the action chunk with the checkpoint and sampler seed held fixed. An edit to one BF16 parameter also changed the predicted chunk. Reloading the base weights recovered the original output exactly for the same inputs and sampler seed.

A native GX10 run with the base checkpoint completed 1,500 control steps and eight settling steps at seed 200. Both RTX cameras and the wrench trace produced valid inputs. The baseline did not meet the task success criterion on this seed. No sampled wrench exceeded the run's 40 N and 5 N·m limits.

### Experiment configuration

Example configuration for `physvla.json`. Replace the example paths and seed lists with your experiment inputs. The paths in adapter options are evaluated on the machine running the command.

```json
{
  "task": "faucet_force_turn",
  "instruction": "Use force feedback to identify the lower-resistance direction, rotate the faucet lever past the randomized detent, and leave the water on.",
  "environment": {
    "factory": "weightsmith.physvla.forcebench:ForceBenchEnv",
    "options": {"device": "cuda:0"}
  },
  "model": {
    "factory": "weightsmith.physvla.forcevla:ForceVLA",
    "options": {
      "python": "/experiments/forcevla/bin/python",
      "forcebench_checkout": "/experiments/ForceBench",
      "checkpoint": "/experiments/checkpoints/faucet_force_turn/9999",
      "norm_file": "/experiments/checkpoints/faucet_force_turn/9999/assets/coribench/faucet_force_turn_200_20260830/norm_stats.json"
    }
  },
  "mode": "full",
  "agent_command": ["/experiments/agents/bin/python", "/experiments/physvla_agent.py"],
  "adaptation": [200, 201],
  "validation": [230, 231],
  "retention_validation": [250, 251],
  "horizon": 1500,
  "execute_chunk": 50,
  "interaction_budget": 30000,
  "patch_attempts": 2,
  "token_budget": 100000,
  "max_force_n": 40.0,
  "max_torque_nm": 5.0,
  "max_force_violations": 0,
  "min_gain": 0.0,
  "max_retention_drop": 0.0,
  "max_changed_fraction": 0.0001,
  "max_abs_delta": 0.25
}
```

Use the checkpoint's actual model instruction and task-specific wrench limits. The sample seeds and limits are placeholders for setting up a run. Set aside original-condition and shifted configurations before adaptation. The native adapter uses ForceBench's seed-driven task distribution. Explicit shifts beyond that distribution require an environment factory that applies a prespecified configuration per seed. For Faucet Direction, include instances in which either rotation direction is correct.

```bash
weightsmith physvla run physvla.json --out runs/faucet-full
weightsmith physvla evaluate physvla.json runs/faucet-full --seeds heldout.json --out faucet-full-results.json
weightsmith edit info runs/faucet-full/final.safetensors
```

`heldout.json` contains separate `test` and `retention` seed lists, e.g. `{"test":[300,301],"retention":[500,501]}`. The evaluator rejects overlap with development seeds and verifies the frozen edit, configuration and checkpoint identity. Each evaluation group reports paired success statistics, per-episode wrench exceedances and inference latency. The adaptation audit records the agent source, physical evidence, patch decisions and interaction/token usage. A wrench exceedance is counted per sampled control tick, with force and torque norms checked in N and N·m.

Use `evaluate --candidate-only` when a previously published baseline supplies the reference. This runs the frozen candidate and reports its success count and rate. In this mode, the held-out file can omit the `retention` list.

The weight-editing arms are `vanilla`, `passive`, `physics`, `cap` and `full`. The `baseline` arm freezes the unedited checkpoint. Existing configurations can also use the `forcevla` name for this arm. Use the same inputs and budgets across weight-editing arms. Physics and CaP share the adaptation interaction budget with VLA and validation rollouts.

## Agent process contract

The configured trusted command reads one UTF-8 JSON request on stdin and writes one JSON response on stdout. It can route all stages to the same LLM. A request contains `stage`, `instructions`, `context` and `remaining_tokens`. Enforce the supplied ceiling when calling the model, then return `{"result":{...},"tokens":1234,"cost_usd":0.004}` with actual input and output tokens combined. Omit `cost_usd` when the provider cannot report it.

The `probe` result holds `probes`, `physics` holds `measurements`, and `cap` and `edit` each hold `source`. The request includes the exact stage instructions. A rotation probe may translate to follow a pivot, within the independent translation and rotation bounds. JSON traces contain state, wrench and executed actions, with initial RGB frames encoded as zlib-compressed RGB8 in base64. Decode the images in the agent command when using a vision model. CaP's `policy(observation, history, instruction, physics)` can use those measured inputs and return a single action or chunk. The WSP script can read `/work/context.json` and use the injected `load`, `base`, `save`, `stats`, `bf16` and `saved` helpers. The model adapter defaults to editing `force_in_proj` and `action_out_proj`. Set its `editable` regex to inspect or edit other verified tensor names such as `limoe`.

Agent-generated Python runs on the CPU in a Linux sandbox. The default backend uses bubblewrap like `owsp py`. If the host's namespace policy prevents bubblewrap from starting, set `sandbox_image` to a local Docker image containing Python 3 and NumPy. Docker runs this image offline with a read-only root and separate input and output mounts. Its accessible inputs are the current step and history for CaP, or the incumbent arrays and adaptation evidence for WSP. The trusted agent launcher is a separate operator-supplied process.

### Use Codex CLI as the agent

The built-in adapter defaults to `gpt-6.2-sol`. Use a Codex CLI build and signed-in account that can run that model. If several builds are installed, pass the executable explicitly with `--codex`; a desktop build can be newer than the executable on PATH.

```json
["python", "-m", "weightsmith.physvla.codex_agent", "local", "--model", "gpt-6.2-sol"]
```

With a separate GX10 simulator, run the relay on the computer that has the signed-in CLI. Use the same private random token file on both computers and keep it outside the run audit. Substitute the ports and GX10 SSH alias for your setup.

```bash
python -m weightsmith.physvla.codex_agent serve --port 47652 --token-file relay.token
ssh -NT -o ExitOnForwardFailure=yes -R 127.0.0.1:47652:127.0.0.1:47652 gx10
```

Set GX10's `agent_command` to `["python", "-m", "weightsmith.physvla.codex_agent", "request", "--port", "47652", "--token-file", "/path/to/relay.token"]`. The relay binds to loopback. It samples the observation traces, attaches RGB frames as images and records token counts reported by Codex CLI. WeightSmith checks the total token budget after each response. Codex CLI does not impose a hard token cap per request.
