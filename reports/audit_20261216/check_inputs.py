"""CPU probes of the local input path and stored checkpoints. No model weights are updated."""

import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
import yaml
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.model import JevVLMContext
from src.data import resize_image_keep_aspect

cfg = yaml.safe_load((ROOT / "configs/baseline_koniq.yaml").read_text())
paths = cfg["paths"]
data = Path(paths["deqa_root"])
torch.set_num_threads(2)


def positions():
    path = paths["qwen25_vl_7b"]
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    tok = proc.tokenizer
    labels = list("ABCDE")
    ctx = JevVLMContext(
        "qwen2_5_vl",
        path,
        None,
        proc,
        tok,
        labels,
        [tok.encode(x, add_special_tokens=False)[0] for x in labels],
        config.image_token_id,
        proc.image_processor.merge_size,
        proc.image_processor.patch_size * proc.image_processor.merge_size,
        **cfg["vision"]
    )
    row = json.loads((data / cfg["datasets"]["eval"][0]["meta"]).read_text())[0]
    with Image.open(data / row["image"]) as image:
        batch, _, _ = ctx.encode_batch([image])
    # Exercise the installed implementation without allocating a 7B backbone.
    stub = SimpleNamespace(config=config, rope_deltas=None)
    for name in ("get_rope_index", "get_vision_position_ids"):
        setattr(stub, name, getattr(Qwen2_5_VLModel, name).__get__(stub))
    ids = batch["input_ids"]
    print(
        "transformers",
        transformers.__version__,
        row["image"],
        list(batch),
        batch["image_grid_thw"].tolist(),
    )
    for name, types in [
        ("as encoded", batch.get("mm_token_type_ids")),
        ("explicit", (ids == ctx.image_token_id).int()),
    ]:
        stub.rope_deltas = None
        pos = Qwen2_5_VLModel.compute_3d_position_ids(
            stub,
            video_grid_thw=None,
            input_ids=ids,
            image_grid_thw=batch["image_grid_thw"],
            attention_mask=batch["attention_mask"],
            inputs_embeds=None,
            cache=None,
            mm_token_type_ids=types,
        )
        print(
            name,
            "positions",
            None if pos is None else tuple(pos.shape),
            "last (after fallback)",
            [ids.shape[1] - 1] * 3 if pos is None else pos[:, 0, -1].tolist(),
        )


def merger():
    for p in sorted((ROOT / "outputs").glob("*/best_lora/extra_trainable.pt")):
        if p.parents[1].name.startswith("D3_S2"):
            continue
        base = Path(json.loads((p.parent / "train_meta.json").read_text())["model_path"])
        index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
        saved = torch.load(p, map_location="cpu", weights_only=True)
        total = changed = 0
        ms = magnitude = 0.0
        print(p.parents[1].name)
        for key, tensor in sorted(saved.items()):
            with safe_open(base / index[key], framework="pt", device="cpu") as f:
                original = f.get_tensor(key).float()
            delta = tensor.float() - original
            count = delta.count_nonzero().item()
            total += delta.numel()
            changed += count
            ms += delta.square().sum().item()
            magnitude += original.square().sum().item()
            print(key, tensor.dtype, count, "/", delta.numel())
        print("changed", changed, "/", total, changed / total, "relative L2", (ms / magnitude) ** 0.5)
        with safe_open(p.parent / "adapter_model.safetensors", framework="pt", device="cpu") as f:
            print(
                "LoRA B by (visual, rank, dtype)",
                Counter(
                    ("visual." in k, f.get_slice(k).get_shape()[1], f.get_slice(k).get_dtype())
                    for k in f.keys()
                    if "lora_B" in k
                ),
            )
            print(
                "squared norms",
                {
                    part: sum(
                        f.get_tensor(k).float().square().sum().item() for k in f.keys() if part in k
                    )
                    for part in ("lora_A", "lora_B")
                },
                "merger",
                ms,
            )


def resolutions():
    for spec in cfg["datasets"]["eval"]:
        sizes = Counter()
        for row in json.loads((data / spec["meta"]).read_text()):
            with Image.open(data / row["image"]) as im:
                sizes[im.size] += 1
        for size, count in sizes.most_common():
            src = Image.new("RGB", size)
            print(
                spec["name"],
                count,
                size,
                resize_image_keep_aspect(src, 32, **cfg["vision"]).size,
                resize_image_keep_aspect(src, 32, 65536, 1048576).size,
            )


if __name__ == "__main__":
    positions()
    merger()
    resolutions()
