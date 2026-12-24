# depthwise-conv2d-cute

Depthwise conv2d kernels for PyTorch, written in [CuTe DSL](https://github.com/NVIDIA/cutlass). The forward pass and all gradients run on tensor cores.

## Requirements

- NVIDIA GPU with sm90 or newer (Hopper, Blackwell)
- Python 3.11+
- CUDA 13

## Limits

- `groups` must equal the channel count, with a weight of shape `(C, 1, KH, KW)`.
- Tensors must be `bfloat16` or `float16`. Accumulation is in fp32.
- Filters can be up to 15x15.
- Dilation is not supported.
- The input gradient supports horizontal strides up to 8.
- The output is channels_last. Inputs in other memory formats are converted first.

## Benchmark

Compare against cuDNN and PyTorch's native kernels on the depthwise layers of MobileNetV2, EfficientNet-B0 and ConvNeXt-T:

```sh
uv run python bench/bench.py --suite convnext --batch 64
```

Suites are `all`, `mobilenet`, `efficientnet` and `convnext`.

## License

[Apache-2.0](LICENSE)
