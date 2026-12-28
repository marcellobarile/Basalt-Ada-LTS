"""Flash-Next (and any architecture without its own entry)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from . import Arch, gguf_stem, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")
# Qwen's LICENSE file of Qwen/Qwen4-35B-A3B
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
QWEN4_35B_WIDTH = 2048   # embedding_length of Qwen4-35B-A3B, the Apache-2.0 model of this architecture

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}
PLE_TABLE = "per_layer_token_embd.weight"


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the vision encoder reads the projector's matrices as BF16/F32, llama.cpp writes them as F16 (pack_vision)
    vision_projector_types = True
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({PLE_TABLE})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (re.fullmatch(r"blk\.\d+\.ple_key\.weight", name) is not None and type_name in NATIVE_PLE_KEY)

    def check_tensors(self, tensors):
        # Same condition as engine_run.cpp. Don't spend tens of GiB writing a pack the loader will reject.
        if "blk.1.ple_key.weight" in tensors and PLE_TABLE not in tensors:
            from model_sections import ConvertError
            raise ConvertError(f"missing {PLE_TABLE}; for a detached Qwen4 table pass --ple-gguf FILE")

    @staticmethod
    def check_ple_cli(a, ap, source_architecture):
        """Validate --ple-gguf flag combinations and source overwrite protection before conversion or verify."""
        if a.ple_gguf is None:
            return
        if not a.gguf or len(a.gguf) != 1 or a.checkpoint or a.nvfp4 or a.exl3 or a.splice \
                or a.into or a.roll_back or a.undo_dir or a.requant_dense_q6k or a.dspark \
                or a.dfly or a.dmtp or a.dflash2 or a.drafter or a.vision_from:
            ap.error("--ple-gguf needs a single Qwen4-35B --gguf trunk")
        if a.out and Path(a.out).exists() and any(Path(p).is_file() and Path(a.out).samefile(p) for p in (a.gguf[0], a.ple_gguf)):
            ap.error("--out cannot overwrite the trunk or --ple-gguf")
        if Path(a.gguf[0]).is_file() and source_architecture(Path(a.gguf[0])) != "qwen4exp":
            ap.error("--ple-gguf needs a qwen4exp trunk")

    @staticmethod
    def check_ple_sidecar(trunk, table):
        """A stand-alone Qwen4-35B trunk plus an explicitly supplied n-gram table, not two shards of one export."""
        from model_sections import ConvertError
        kv = trunk.metadata
        names = {t.name for t in trunk.tensors}
        width = QWEN4_35B_WIDTH // 16
        if kv.get("general.architecture") != "qwen4exp" or kv.get("qwen4exp.embedding_length") != QWEN4_35B_WIDTH \
                or kv.get("qwen4exp.ple.layers") != [1] or "blk.1.ple_key.weight" not in names \
                or kv.get("qwen4exp.embedding_length_per_layer_input") != width \
                or kv.get("qwen4exp.ple.ngram_size", 3) != 3 or kv.get("qwen4exp.ple.heads_per_ngram", 8) != 8:
            raise ConvertError("--ple-gguf needs a Qwen4-35B trunk with one PLE layer at block 1")
        if PLE_TABLE in names:
            raise ConvertError(f"{trunk.path.name} already contains {PLE_TABLE}")
        if len(table.tensors) != 1 or table.tensors[0].name != PLE_TABLE:
            raise ConvertError(f"{table.path.name}: expected only {PLE_TABLE}")
        # A detached table can retain the donor's split.* keys. Never let them or any model's
        # tokenizer/architecture metadata override the trunk, nor accept unknown weight transforms.
        extra = table.metadata.keys() - {"split.no", "split.count", "split.tensors.count", "general.alignment"}
        if extra:
            raise ConvertError(f"{table.path.name}: unexpected table metadata: {sorted(extra)[0]}")
        sizes = kv.get("qwen4exp.ple.head_vocab_sizes")
        offsets = kv.get("qwen4exp.ple.head_offsets")
        mult = kv.get("qwen4exp.ple.layer_multipliers")
        if not isinstance(sizes, list) or len(sizes) != 16 or any(type(n) is not int or n <= 0 for n in sizes) \
                or offsets != [sum(sizes[:i]) for i in range(16)] or not isinstance(mult, list) or len(mult) != 3 \
                or any(type(n) is not int or not 0 < n < 2**64 for n in mult) or sum(sizes) > 2**32:
            raise ConvertError(f"{trunk.path.name}: invalid PLE head sizes, offsets or multipliers")
        t = table.tensors[0]
        rows = sum(sizes)
        # The 35B table has 160,003,086 addressable rows and is padded to a multiple of 512.
        if t.type_name != "Q8_0" or len(t.shape) != 2 or t.shape[0] != width or t.shape[1] not in (rows, (rows + 511) // 512 * 512):
            raise ConvertError(f"{table.path.name}: expected Q8_0 [{width}, {rows}] (optionally padded to 512 rows), "
                               f"got {t.type_name} {t.shape}")
        if t.offset != 0 or table.data_start + t.expected_bytes() > table.path.stat().st_size:
            raise ConvertError(f"{table.path.name}: invalid offset or truncated {PLE_TABLE}")

    def split_source(self, model, kv):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b) when the
        checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The pack
        keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged tensor, a view of the same bytes.
        A GGUF that carries the model's next-n (MTP) layers as its last blocks has them left out first (drop_nextn)."""
        kv = self.drop_nextn(model, kv)
        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            from model_sections import ConvertError
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + {parts[1][1]} rows "
                                   f"(check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)
        self._quantize_qsa_float_attn(model)

    @staticmethod
    def _quantize_qsa_float_attn(model):
        """A QSA layer's attn_q/k/v/output are served only as quantized tensors: its decode path reads their S-forms
        (`sform_of` / `plane_ptrs`) and the verify windows require their native bytes, so a GGUF that keeps them in a
        float type - the GSQ-RCO packs keep attn_k/attn_v BF16 - converts and then dies at the first window with
        "is not served natively". Each such tensor is rounded once to Q8_0 (ggml's reference rounding; ~1 MiB for a
        [2048, 512] matrix) into a side file that stands in for its source bytes, and the rounding is recorded for
        meta.conversions. Non-QSA layers keep their float form: the dense pool serves them."""
        import hashlib
        import tempfile
        import types
        import numpy as np
        import ggufq
        from model_sections import ConvertError, q8_0
        qsa = {m.group(1) for name in model.where if (m := re.fullmatch(r"(blk\.\d+)\.indexer\.q_proj\.weight", name))}
        names = [name for name in sorted(model.where)
                 if (m := re.fullmatch(r"(blk\.\d+)\.(attn_q|attn_k|attn_v|attn_output)\.weight", name))
                 and m.group(1) in qsa and model.where[name][1].type_name in ("BF16", "F16", "F32")
                 and int(model.where[name][1].shape[0]) % 32 == 0]
        if not names:
            return
        fd, side = tempfile.mkstemp(prefix="qwen4exp-qsa-attn-q8_0-", suffix=".bin")
        side = Path(side)
        g_side = types.SimpleNamespace(data_start=0, metadata={}, path=side)
        at, records, worn = 0, [], 0.0
        with open(fd, "wb") as out:
            for name in names:
                g, t, p = model.where[name]
                with open(p, "rb") as f:
                    f.seek(g.data_start + t.offset)
                    raw = f.read(t.expected_bytes())
                if t.type_name == "BF16":
                    vals = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
                elif t.type_name == "F16":
                    vals = np.frombuffer(raw, dtype="<f2").astype(np.float32)
                else:
                    vals = np.frombuffer(raw, dtype="<f4").astype(np.float32)
                data = q8_0(vals)
                nt = dataclasses.replace(t, type_id=8, type_name="Q8_0", offset=at)
                if nt.expected_bytes() != len(data):
                    raise ConvertError(f"{name}: Q8_0 holds {len(data)} B for [{', '.join(str(d) for d in t.shape)}], "
                                       f"the GGUF geometry says {nt.expected_bytes()}")
                back = ggufq.dequantize(np.frombuffer(data, dtype=np.uint8),
                                        ggufq.GGMLQuantizationType.Q8_0).astype(np.float32)
                err = float(np.max(np.abs(back.reshape(-1) - vals.reshape(-1)))) if vals.size else 0.0
                worn = max(worn, err)
                records.append({"name": name, "shard": side.name, "src_type": t.type_name, "dst_type": "Q8_0",
                                "method": "a QSA attention projection: round-to-nearest to Q8_0 (the engine serves the "
                                          "QSA layers only as quantized tensors)", "exact": False, "max_abs_err": err,
                                "source_sha256": hashlib.sha256(raw).hexdigest()})
                pad = (-at) % 32
                out.write(b"\0" * pad)
                at += pad
                model.where[name] = (g_side, nt, side)
                out.write(data)
                at += len(data)
        model.rounding_records.extend(records)
        print(f"note: {len(names)} float QSA attention projections rounded to Q8_0 (max |error| {worn:.4g}); "
              f"the pack serves them from its quantized section", flush=True)

    @staticmethod
    def drop_nextn(model, kv):
        """Some llama.cpp Qwen4 GGUFs (Unsloth's, bartowski's) store the next-n draft layer as the last `nextn_predict_layers`
        blocks (block_count 41 for Qwen4-35B-A3B, `blk.40.nextn.*` beside an ordinary block's tensors). The engine reads no
        drafter from a qwen4exp GGUF's blocks: kept, the layer would become one more main layer. So its tensors leave the source,
        and the metadata reads as the GGUF without them (llama.cpp's own split of the same model: block_count 40, no
        nextn_predict_layers, the per-layer arrays one entry shorter); the drafter comes from --sections-from or there is none.
        Returns the metadata as the rest of the conversion reads it."""
        k, n = int(kv.get("qwen4exp.nextn_predict_layers", 0) or 0), int(kv.get("qwen4exp.block_count", 0) or 0)
        from model_sections import ConvertError
        markers = {int(m[1]) for name in model.where if (m := re.match(r"blk\.(\d+)\.nextn\.", name))}
        for block in sorted(markers):
            if not n - k <= block < n:
                raise ConvertError(f"blk.{block} has next-n tensors outside the {k} declared draft blocks of {n}")
        if k <= 0:
            return kv
        if k >= n:
            raise ConvertError(f"qwen4exp.nextn_predict_layers {k} leaves no main layer of block_count {n}")
        drop = set(range(n - k, n))
        layer = lambda name: int(m.group(1)) if (m := re.match(r"blk\.(\d+)\.", name)) else None
        for L in sorted(drop):
            if L not in markers:
                raise ConvertError(f"blk.{L} is a next-n layer by qwen4exp.nextn_predict_layers but has no blk.{L}.nextn.* tensors")
        gone = [name for name in model.where if layer(name) in drop]
        for name in gone:
            del model.where[name]

        def trimmed(md):
            out = {}
            for key, v in md.items():
                if key == "qwen4exp.nextn_predict_layers":
                    continue
                if key == "qwen4exp.block_count":
                    v = n - k
                # PLE arrays index heads, n-gram positions or selected layers, never the block table.
                elif (key.startswith("qwen4exp.") and not key.startswith("qwen4exp.ple.")
                      and isinstance(v, list) and len(v) == n):
                    v = v[:n - k]
                out[key] = v
            return out
        # the shards' own metadata, which the tensor table and the pack's gguf_kv are read from
        for g in getattr(model, "files", ()):
            new = trimmed(g.metadata)
            g.metadata.clear()
            g.metadata.update(new)
        print(f"note: blocks {', '.join(f'blk.{L}' for L in sorted(drop))} are the GGUF's next-n draft layer ({len(gone)} tensors): "
              f"left out; the pack has {n - k} layers and takes its drafter from --sections-from, if given", flush=True)
        return trimmed(kv)

    def license(self, kv):
        """The model's license, with its full text (the license requires it in every copy)."""
        declared = str(kv.get("general.license", "")).lower()
        if declared == "apache-2.0" or (not declared and kv.get("qwen4exp.embedding_length") == QWEN4_35B_WIDTH):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        tag = re.search(r"flash-next[-.](.+)$", gguf_stem(first_gguf), re.I)
        # the quant comes from the file name; without a tag the name carries none rather than a guessed one
        return f"Qwen3.8-Flash-Next {tag.group(1)}" if tag else "Qwen3.8-Flash-Next"


register(Qwen4Exp())
