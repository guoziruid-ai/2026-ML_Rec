# Server selection for this project

## Workload size

- 800,193 training interactions and 200,016 test rows.
- 6,040 users; 3,667 items observed in the full training set; 18 genre labels.
- Default HybridNeuMF has 654,268 trainable parameters at embedding_dim=32 and hidden_dims=[128,64,32].
- The model is embedding/MLP based and has no large dense feature maps or sequence encoder.

## Recommended server

**Best balance:** 8 vCPU, 16 GB system RAM, one RTX 3090 24 GB or RTX A5000 24 GB. An L4 24 GB is also sufficient. Use 30–50 GB disk if you plan to keep multiple environments, checkpoints, and logs.

**Budget option:** 4–8 vCPU, 8–16 GB RAM, CPU only. This dataset/model is small enough to train on CPU. A GPU is not mandatory.

**Not recommended for this assignment:** A100/H100, multi-GPU, multi-node, or 80 GB VRAM. They are unnecessary for a 0.65M-parameter model and 0.8M rating records.

## Runtime estimate

A CPU smoke benchmark in the build environment (5 logical CPUs, CPU-only PyTorch, batch size 1,024, 640k fit rows, embedding dimension 32) measured about 21 seconds for one training epoch. At that observed rate, 20 epochs are about 7 minutes and 40 epochs about 14 minutes for the internal fit set, before validation and setup overhead. This is a local benchmark, not a guarantee for a different server.

On a single RTX 3090/A5000/L4 class GPU, expect the full run to be comfortably manageable. A conservative planning allowance is 5–20 minutes for a 20–40 epoch validation run, plus time for feature processing, final retraining, and repeated experiments. Benchmark the first 2–3 epochs on the rented machine before deciding whether to extend the rental.

## Renting advice

For this assignment alone, first consider a CPU instance if the goal is only to run the supplied baseline once. If you plan to run several embedding sizes, feature ablations, seeds, and the team's other models, rent a single 24 GB GPU instance with 8 vCPU and 16 GB RAM. Avoid paying for multi-GPU capacity.

Cloud prices and availability change frequently. Compare the provider's live quote, storage charges, and whether the instance is community/spot or secure/on-demand before starting a long session. Official pricing pages:

- RunPod: https://www.runpod.io/pricing
- Vast.ai: https://vast.ai/pricing
