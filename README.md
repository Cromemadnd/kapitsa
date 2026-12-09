# Kapitsa QSA second-setup checks

This bundle reproduces the prefill performance and output checks for [#1545](https://github.com/nace-ai/kapitsa/pull/1545) and [#1547](https://github.com/nace-ai/kapitsa/pull/1547). Both already ran on an M5 Max with 64 GB. A run on a different Apple GPU class can supply a second setup for both if the candidate dispatches and the outputs match.

## Requirements

Use an idle Apple Silicon Mac with macOS 15 or newer, Xcode Command Line Tools, CMake 3.24+, Python 3.8+, and enough unified memory for the same [Qwen4-35B-A3B MLX 4-bit pack](https://huggingface.co/nace-ai/Qwen4-35B-A3B-MLX-4bit). The pack uses about 20.5 GB of resident weights before the runtime adds working buffers. The runner compares the tokenizer and model index SHA-256 against the measured pack. Keep several GB of free disk space for the two logit dumps and logs.

## Build the pinned revisions

Run these commands in an empty working directory, with `MODEL` later set to the absolute path of the model directory.

```sh
git clone --single-branch --branch qsa-second-setup \
  https://github.com/Cromemadnd/kapitsa.git qsa-evidence
git init kapitsa-source
git -C kapitsa-source remote add origin https://github.com/nace-ai/kapitsa.git
git -C kapitsa-source fetch --depth=1 origin \
  c3e5420fe71fd19c206359e416cb85a631ecb529 \
  6708091daadac424981a1b04e0630d4c1b184e9b \
  bd365ca11b38ec0825e7ff0f541d84c869b34927
git -C kapitsa-source worktree add --detach ../base c3e5420f
git -C kapitsa-source worktree add --detach ../pr1545 6708091d
git -C kapitsa-source worktree add --detach ../pr1547 bd365ca1

for tree in base pr1545 pr1547; do
  cmake -S "$tree" -B "$tree/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$tree/build" -j --target ni_run logit_dump
done
```

If the host disallows fetching a PR head by SHA, fetch it as `refs/pull/1545/head` or `refs/pull/1547/head` and check that the fetched commit matches the pinned revision above.

## Run the checks

Run the two commands sequentially. Each output directory must be new.

```sh
python3 qsa-evidence/verify.py 1545 "$MODEL" base/build pr1545/build evidence-1545
python3 qsa-evidence/verify.py 1547 "$MODEL" base/build pr1547/build evidence-1547
```

The runner compares base and candidate in A B A B order with 2,048-token chunks and speculative decoding disabled. It keeps the raw timings, excludes the first prefill per process from the summary, and confirms that the intended kernel dispatched at 8K. It then compares 256 greedy token IDs and the same 245 FP32 logit rows. The timing inputs and logit windows come from the [repository's benchmark corpus](https://github.com/nace-ai/kapitsa/blob/c3e5420fe71fd19c206359e416cb85a631ecb529/bench/corpus.txt). The greedy input wraps a corpus span in a fixed chat prompt. Both commands use the Kapitsa GPU lock.

Please share the chip, RAM, macOS version, each A/B leg's throughput and the output check result on the relevant PR. `setup.json` and the per-size JSON files contain the hardware and timing data. A failure or an unavailable dispatch is useful to report. This runner uses `ni_run` for performance and does not run the model-backed HTTP or `kapitsa bench` suites.
