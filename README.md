# CipherLM

CipherLM tests whether a laptop can classify a movie review as positive or negative while keeping the text private from a GPU server. The client encrypts numbers that represent the text. The server does part of the calculation on those encrypted numbers, and the client decrypts intermediate results and finishes the prediction. See the [design](docs/SPEC.md) for how BERT-Tiny and CKKS work together.

<!-- current -->
> **Current default · P19 on RTX 4060 Laptop**
> 706/872 correct (80.963303%) on both paths, 872/872 matches, maximum logit error 1.49264e-10. Median local latency 2610.534 ms including embedding and classification. Device peak 8187.5 MiB.
> Setup 357,149,725 B once (357,148,547 B keys), then 10,496,890 B up + 2,633,070 B down = 13,129,960 B per inference. Cumulative payload covers setup at request 28. Source `results/raw/p19_memory.jsonl`.
> See [validation and setup accounting](docs/RESULTS_RETURN_5.md).
<!-- /current -->

## Threat model

- An honest-but-curious server follows the protocol.
- The client keeps the secret key, plaintext inputs, masks and decrypted intermediate values.
- The server gets public weights, evaluation material and serialized ciphertexts.
- Message sizes, shapes and round counts are observable.
- The local processes share an account. Malicious servers, host compromise, side channels and model secrecy are outside scope.

## Reproduce the tables

From the repository root in Ubuntu use `make reproduce`. Use WSL on Windows. Keep the tracked templates. Reproduction uses archived measurements and the literature ledger. Run with assertions enabled. The cost table alone is available via `python eval/cost_model.py`. The literature snapshot comes from `python scripts/comparison.py` and the reviewed ledger.

## Local build and tests

The verified environment uses a Windows RTX 4060 Laptop GPU and WSL Ubuntu-22.04. The following commands assume a configured CUDA toolchain under /usr/local/cuda, CMake, OpenFHE installed in $HOME/openfhe-install and FIDESlib installed in $HOME/fideslib-install. Vendor source and installations are external to git archive. Fresh installation on another host is unverified.

```powershell
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cmake -S fhe -B fhe/build && cmake --build fhe/build --target r1 -j4'
wsl.exe -d Ubuntu-22.04 -- bash -lc 'python3 fhe/p18_build.py'
python tests/test_numpy.py
```

The first build is historical. The second creates the current P19 executable using external third_party/FIDESlib source in a temporary copy. CPU tests import the existing model modules. The observed Windows environment had Python 3.10, PyTorch 2.6.0+cu124, NumPy 2.2.6, transformers 5.15.0, datasets 5.0.1 and huggingface_hub 1.33.0. The training and evaluation commands require cached prajjwal1/bert-tiny assets and nyu-mll/glue SST-2 data for offline use.

## Rerun inference

Use a separate working copy with a fresh output directory for new runs. Preserve the published logs. P4.3 validates and resumes its existing file, other measurements append. The report checks expect one complete sample per file. To rerun against a newly trained checkpoint, start with the original r1.jsonl selection in results/raw and keep the published P4 and P6 logs in the original copy. Training writes the local best checkpoint under fhe/build/p4. Its hash may differ across training runs.

```powershell
$env:HF_HUB_OFFLINE='1'
python model/t2_1_baseline.py --save-best --no-record
python model/pipeline.py --stdin
python model/pipeline.py --transport uploadmem
# Historical layouts follow
python model/pipeline.py --p42
python model/pipeline.py --p43
python model/pipeline.py --p44
python model/gpu_baseline.py
```

The stdin command accepts one sentence. Use public examples only. The harness writes intermediate plaintext locally, uses temporary files for bulk IPC and can consume substantial disk space. Session setup and measured local I/O are separate from modeled network delays. Sequence length is capped at 32. The full run validates functional agreement on development data. A vendor NTT case still fails on a different ring. See [failures](docs/BLOCKERS.md). H1 is a partial cost estimate. No server-only inference or cross-system speedup is claimed.

## License

CipherLM is available under the [MIT License](LICENSE). Third-party components retain their own licenses. FIDESlib is MIT. Perseus is BUSL 1.1 and is not used.
