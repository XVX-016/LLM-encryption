# CipherLM specification

## Scope and trust

Evaluate public prajjwal1/bert-tiny fine-tuned for SST-2 with at most 32 tokens. Use the laptop RTX 4060 and a CPU client. A capable client can run the open model locally. A potential motivation is offloading work from a weak client. The experiment must quantify that trade-off before recommending deployment.

The server follows the protocol but may inspect its inputs. It receives encrypted activations, context, public key and evaluation keys. Model parameters are public. The client alone holds the secret key and sees its own intermediates. Embeddings and the attention mask stay on the client. Shape, rounds and message sizes are observable. The local harness uses separate processes under one account and is not a host isolation boundary.

Non-goals include model confidentiality, malicious servers, side channels, hiding metadata, and bootstrapping in the implemented path. No rental or paid compute.

## Computation

Use the library HEStd_128_classic preset. The client uses OpenFHE through FIDESlib on CPU, plus PyTorch for embeddings, embedding LayerNorm, pooler with tanh and classifier. Each encoder layer executes the following rounds. The client decrypts each response and encrypts the next input with fresh randomness.

| Round | Encrypted GPU evaluation | Client operation |
|---|---|---|
| R1 | Biased Q, K and V projections, then both QK transpose products. Keep V encrypted on the GPU. | Restore units, scale by the square root of head dimension, mask padded keys and apply softmax. |
| R2 | Encrypted probabilities times retained V, followed by attention output projection. | Add the input residual and apply the first LayerNorm. |
| R3 | Expand 128 features to 512 with public weights and bias. | Apply exact GELU. |
| R4 | Contract 512 features to 128 with public weights and bias. | Add the post-attention residual and apply the second LayerNorm. |

Two layers require eight exchanges. V traverses three multiplication levels through the R2 projection. Integration reuses one depth-three context and split feed-forward packing. Standalone lower-depth benchmarks include a larger ring as a layout comparison. Keep integrated and standalone results separate.

## Acceptance criteria

- G1. With 100 fixed validation examples, require maximum absolute logit error at most 0.01 and at least 99% class agreement with paired PyTorch. Keep the stricter implementation checks.
- G2. Report both accuracies on all 872 validation examples, using identical tokenization and checkpoint. This is development accuracy because the validation split selects the checkpoint.
- G3. Measure per-round and total GPU evaluation, client CPU work, serialized bytes in each direction, peak device memory and host resident memory. Separate session setup and network modeling.
- G4. Distinguish implemented H0 from modeled H1 and the non-interactive bootstrap reference. Identify measured inputs and missing costs.
- G5. Regenerate tables from logged data using the repository reproduction command. Never turn modeled values into measured claims.

The numerical criteria are the proposals from the handoff. Round reference error must remain below 0.001. Log timed kernels over 20 trials after three warmups. Log integrated requests individually with identifiers, hardware telemetry and checkpoint identity.
