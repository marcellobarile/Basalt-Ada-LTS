# About Basalt-Ada-LTS

Basalt-Ada-LTS is an independent, verification-gated adaptation of [Basalt](https://github.com/jesdga95/basalt) for NVIDIA Ada Lovelace GPUs (`sm_89`), originally derived from [FahadAlAlawi/Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40).

- Supported architecture: NVIDIA Ada Lovelace (`sm_89`) only.
- Release assurance: `sm_89` kernel parity tests, interleaved ABBA regression benchmarks (`tools/release_bench.py`), Windows Defender scanning, and Ed25519 `minisign` signed manifests.
- Source and releases: [marcellobarile/Basalt-Ada-LTS](https://github.com/marcellobarile/Basalt-Ada-LTS).
- Upstream project: [jesdga95/basalt](https://github.com/jesdga95/basalt).
- License: MIT.

Each model is one `.basalt` file; [models](models/index.md) lists the ones Basalt-Ada-LTS runs and what each supports. To start, see
[running](running.md) and [configuration](configuration/index.md).

## Who founded and builds Basalt

Basalt is a hobby project that Jesus Gulfo ([@jesdga95](https://github.com/jesdga95)) started and works on together with its
[contributors](https://github.com/jesdga95/basalt/graphs/contributors) and the community: people who send pull requests,
report issues, and share benchmark runs from their own cards ([community runs](community.md)).

It started from [Strata](https://github.com/Niko1221/Strata)'s code in October 2026, has since been almost entirely rewritten, and
adapts work from other open projects; the README's Credits and `THIRD_PARTY_LICENSES` name them.

## Where to find Basalt

- Code and releases of upstream Basalt: [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt)
- Website: [basaltllm.com](https://basaltllm.com)
- Discord: [discord.gg/HMakYWw9G6](https://discord.gg/HMakYWw9G6)
- Contributing: [CONTRIBUTING.md](https://github.com/jesdga95/basalt/blob/main/CONTRIBUTING.md)
- Tips: [GitHub Sponsors](https://github.com/sponsors/jesdga95), [Ko-fi](https://ko-fi.com/jesdga), [PayPal](https://paypal.me/jesdga)

Basalt is free and open source, under the MIT license.
