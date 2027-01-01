# nanovsr-oxide

Unofficial Rust implementation of [NanoVSR](https://github.com/filippawlicki/nanovsr)
(ECCV 2026), a small recurrent network for 4× video super-resolution.

> Not affiliated with or endorsed by the NanoVSR authors.

## Weights

The weights are not part of this repository. The NanoVSR authors publish them on
[Hugging Face](https://huggingface.co/filippawlicki/nanovsr) under the MIT License, in the
[safetensors](https://github.com/huggingface/safetensors) format. Download the file for the model
size you want:

| Model | Config | File |
| - | - | - |
| 226k | `NanoVsrConfig::nano_226k()` | `nanovsr_226k_deploy.safetensors` |
| 644k | `NanoVsrConfig::nano_644k()` | `nanovsr_644k_deploy.safetensors` |
| 1.7M | `NanoVsrConfig::nano_1_7m()` | `nanovsr_1.7m_deploy.safetensors` |
| 5.4M | `NanoVsrConfig::nano_5_4m()` | `nanovsr_5.4m_deploy.safetensors` |

For example, to get the smallest one:

```console
curl -L --create-dirs -o weights/nanovsr_226k_deploy.safetensors https://huggingface.co/filippawlicki/nanovsr/resolve/main/nanovsr_226k_deploy.safetensors
```

Then load it into the matching config:

```rust
let model = NanoVsrConfig::nano_226k()
    .init(&device)
    .load_safetensors("weights/nanovsr_226k_deploy.safetensors")?;
```

Only the `_deploy` files of these four models work. The `.pth` checkpoints hold the larger network
used for training, and the unidirectional model (`226k_oneway`) is not supported.

## License

[MIT](LICENSE). This project is based on NanoVSR, © 2026 Filip Pawlicki, Marcel Kańduła,
Marcin Pucek, Kamil Dobies, also under the MIT License.
See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## Citation

If you use this in research, please cite the original paper:

```bibtex
@InProceedings{pawlicki2026nanovsr,
      author    = {Pawlicki, Filip and Ka{\'n}du{\l}a, Marcel and Pucek, Marcin and Dobies, Kamil},
      title     = {NanoVSR: Towards Real-Time Video Super-Resolution on Edge Devices},
      booktitle = {Computer Vision -- ECCV 2026},
      year      = {2026},
      publisher = {Springer Nature Switzerland},
      address   = {Cham},
      pages     = {620--639},
      isbn      = {978-3-032-37356-4},
      doi       = {10.1007/978-3-032-37356-4_34},
      url       = {https://doi.org/10.1007/978-3-032-37356-4_34},
}
```
