# baby-agent benchmark

## Benchmark

We use Terminal-Bench 2.0, executed through the Harbor framework.

Terminal-Bench tasks run inside Docker containers. Each task contains a hidden test suite that checks the final state of
the container after the agent finishes. The tasks used here are scored all-or-nothing, so a trial either satisfies the
verifier or it does not.

Terminal-Bench 2.0 contains 89 tasks, but we use only eight:

* `fix-git`
* `openssl-selfsigned-cert`
* `merge-diff-arc-agi-task`
* `regex-log`
* `raman-fitting`
* `log-summary-date-ranges`
* `nginx-request-logging`
* `kv-store-grpc`

These were chosen from the tasks rated easy or medium, ranked by Terminal-Bench's own expert-time estimate, and filtered
to keep images small and runs quick. Tasks needing a long compile or a multi-gigabyte download at runtime were excluded
even where their images were small. The selection deliberately favours tasks a small model has a real chance of solving,
so that differences between harnesses are visible rather than everything scoring zero. Using a hand-picked subset means
these results are not directly comparable with published Terminal-Bench leaderboard numbers.

## Agents compared

The experiment compares three agents, all using `openai/gpt-5-nano`:

* `mini-swe-agent`, using Harbor's built-in integration.
* `terminus-2`, using Harbor's built-in integration.
* `baby-agent`, using the custom adapter in `bench/harbor_agent.py`.

## baby-agent adapter

`bench/harbor_agent.py` implements Harbor's `BaseInstalledAgent` interface.
An installed agent is placed directly inside the Docker task environment and then run there in headless mode.

During `install()`, the adapter builds a wheel from the current baby-agent working tree, copies that wheel into the task
container, creates an isolated virtual environment using a uv-managed Python, and installs the wheel into that
environment. We create our own isolated Python environment because:

- Some task images do not ship with Python at all.
- Installing baby-agent and its dependencies into a task's own Python environment could also perturb the software
  environment that the benchmark is supposed to test.

During `run()`, the adapter launches the installed package inside the task container with `AGENT_SANDBOX=contained`.
This mode skips baby-agent's normal command allowlist and path jail because the Docker container is already the security
boundary for the benchmark task. The agent is therefore free to work throughout the container without weakening
isolation from the host machine.

baby-agent writes its normal data directory (session entry logs and traces) into Harbor's mounted log directory.
Harbor automatically synchronizes that directory back to the host after the trial.
After the run, the adapter totals token counts, model-call count, and cost from the trial's trace files and reports
those values back through Harbor's `AgentContext`.

## Running the benchmark

Install Harbor and make sure Docker is running:

```bash
uv tool install harbor
```

Set the OpenAI API key used by all three agents:

```bash
export OPENAI_API_KEY="..."
```

Run an oracle trial to check that Harbor, Docker, the dataset, and the verifier are working
together correctly:

```bash
harbor run \
  -d terminal-bench@2.0 \
  --agent oracle \
  -i fix-git
```

The `oracle` agent runs the task's own reference solution and does not make model calls, so this check has no model
cost.

Put the tasks, each already prefixed with its `-i` flag, in a zsh array, so the three runs stay identical apart from
the agent:

```bash
TASKS=(
  -i fix-git
  -i openssl-selfsigned-cert
  -i merge-diff-arc-agi-task
  -i regex-log
  -i raman-fitting
  -i log-summary-date-ranges
  -i nginx-request-logging
  -i kv-store-grpc
)

harbor run \
  -d terminal-bench@2.0 \
  -a mini-swe-agent \
  -m openai/gpt-5-nano \
  $TASKS \
  -k 3 \
  -n 2 \
  --job-name tb2-mini-swe-agent-gpt-5-nano

harbor run \
  -d terminal-bench@2.0 \
  -a terminus-2 \
  -m openai/gpt-5-nano \
  $TASKS \
  -k 3 \
  -n 2 \
  --job-name tb2-terminus-2-gpt-5-nano

harbor run \
  -d terminal-bench@2.0 \
  -a bench.harbor_agent:BabyAgent \
  -m openai/gpt-5-nano \
  $TASKS \
  -k 3 \
  -n 2 \
  --job-name tb2-baby-agent-gpt-5-nano
```

Run the compare module after the jobs have completed to compare agent performance:

```bash
uv run python bench/compare.py \
  tb2-mini-swe-agent-gpt-5-nano \
  tb2-terminus-2-gpt-5-nano \
  tb2-baby-agent-gpt-5-nano
```

## Results

Run on Apple Silicon under amd64 emulation.

Solved counts per task (passes out of 3 trials):

| Task                    | baby-agent | mini-swe-agent | terminus-2 |
|-------------------------|------------|----------------|------------|
| fix-git                 | 2/3        | 1/3            | 0/3        |
| kv-store-grpc           | 0/3        | 0/3            | 0/3        |
| log-summary-date-ranges | 0/3        | 1/3            | 0/3        |
| merge-diff-arc-agi-task | 0/3        | 0/3            | 0/3        |
| nginx-request-logging   | 1/3        | 0/3            | 0/3        |
| openssl-selfsigned-cert | 1/3        | 2/3            | 3/3        |
| raman-fitting           | 0/3        | 0/3            | 0/3        |
| regex-log               | 0/3        | 2/3            | 1/3        |

Totals:

| Agent          | Solved | Cost    | Input tokens | Cached | Output tokens | Agent time | Timeouts |
|----------------|--------|---------|--------------|--------|---------------|------------|----------|
| baby-agent     | 4/24   | $0.2187 | 1,239,072    | 75.6%  | 497,342       | 4530s      | 0        |
| mini-swe-agent | 6/24   | $0.3455 | 3,906,702    | 84.8%  | 788,136       | 6958s      | 3        |
| terminus-2     | 4/24   | $0.6347 | 7,959,080    | 89.1%  | 1,389,567     | 13271s     | 11       |

Most common failures:

- `AgentTimeoutError`, where the agent exceeded its time budget (mini 3, terminus 11)
- Completed runs that failed the tests. This comprises 19/20 of baby-agent's failures: the `finish` tool was called
  while the work was still wrong.

The low pass rates across all three harnesses may suggest that `gpt-5-nano` is not capable enough for most of these
tasks.

## Notes

The baby-agent wheel is built from the current working tree rather than only from committed Git contents. This allows
the benchmark to measure the latest code being developed. Each baby-agent result records the current Git revision, with
a `-dirty` suffix when the working tree contains uncommitted changes.