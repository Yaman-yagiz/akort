# Test environments

[Türkçe](test-environments.tr.md)

Akort was built and tested on three machines. Measurements in this documentation (training
times, memory use, tokens per second, benchmark tables) come from one of them, and the
text says which. They show what the platform does on that hardware, not what it will do on
yours: a card with twice the memory bandwidth decodes roughly twice as fast, and a smaller
card may need 4-bit loading or a shorter sequence length.

| Machine | Hardware | Install profile | Used for |
|---|---|---|---|
| Linux workstation | x86_64, 16 CPU cores, 15 GB RAM, NVIDIA GeForce RTX 4060 (8 GB, Ada, compute capability 8.9) | `nvidia` | Container training on a small consumer card, the library benchmarks, GGUF export and quality measurement, inference sessions with vLLM and llama.cpp |
| NVIDIA DGX Spark | arm64, GB10 Grace Blackwell, 128 GB unified memory shared by CPU and GPU | `spark` | Larger models, unified-memory limits, the NGC-based images, several jobs side by side, serving the platform to an office network |
| MacBook Pro | Apple M5 Pro, 48 GB unified memory, macOS | `mac` | Training on the host with PyTorch MPS, the Apple Silicon install path, the demo profile and the documentation screenshots |

## Getting numbers for your hardware

- The **Hardware** page estimates training and inference memory for any model on any of
  23 hardware profiles, or on a profile you describe.
- The host agent (`make agent`) measures the CPU, RAM, disk and GPUs of the machine Akort
  runs on, so the memory preflight and the capacity calculator use real values.
- A run records the peak GPU memory it actually used, and the inference benchmark
  measures tokens per second on your machine.

When you report a performance problem, include the same details as the table above:
CPU architecture, RAM, the GPU and its memory, and the install profile.
