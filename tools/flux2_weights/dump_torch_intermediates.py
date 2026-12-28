#!/usr/bin/env python3
"""Dump torch reference intermediates of one Flux2-klein transformer pass.
Run inside flux2-python container with /work mounted (weights + golden present).
"""
import sys, torch
from diffusers import Flux2Transformer2DModel

work = sys.argv[1] if len(sys.argv) > 1 else "/work"
gdir = f"{work}/tools/flux2_golden/flux2_golden"
out = f"{work}/dbg_torch"
import os; os.makedirs(out, exist_ok=True)

model = Flux2Transformer2DModel.from_pretrained(
    f"{work}/hf_klein/transformer", torch_dtype=torch.bfloat16)
model.eval()

acts, rope_calls = {}, []
def sh(name):
    def hook(m, i, o): acts[name] = o
    return hook
model.time_guidance_embed.register_forward_hook(sh("01_temb"))
model.time_guidance_embed.time_proj.register_forward_hook(sh("00_tproj"))
model.double_stream_modulation_img.register_forward_hook(sh("02_mod_img"))
model.double_stream_modulation_txt.register_forward_hook(sh("02_mod_txt"))
model.single_stream_modulation.register_forward_hook(sh("02_mod_single"))
model.x_embedder.register_forward_hook(sh("03_img0"))
model.context_embedder.register_forward_hook(sh("03_txt0"))
model.pos_embed.register_forward_hook(lambda m, i, o: rope_calls.append(o))
model.transformer_blocks[0].register_forward_hook(sh("05_blk0"))
model.single_transformer_blocks[0].register_forward_hook(sh("06_s0"))
model.norm_out.register_forward_hook(sh("07_norm_out"))

def rd(name, n, dtype):
    return torch.frombuffer(open(f"{gdir}/{name}.bin", "rb").read()[:n * dtype.itemsize],
                            dtype=dtype).clone()

latents = rd("latents_init_packed", 1024 * 128, torch.bfloat16).view(1, 1024, 128)
prompt = rd("prompt_embeds", 512 * 7680, torch.bfloat16).view(1, 512, 7680)
txt_ids = rd("txt_ids", 512 * 4, torch.int64).view(1, 512, 4)
img_ids = rd("img_ids", 1024 * 4, torch.int64).view(1, 1024, 4)
timesteps = rd("timesteps", 4, torch.float32)

t = timesteps[0].expand(1).to(torch.bfloat16) / 1000
with torch.no_grad():
    model(latents, prompt, t, img_ids, txt_ids)

def save(name, t):
    t.detach().float().contiguous().numpy().tofile(f"{out}/{name}.bin")

save("01_temb", acts["01_temb"])
save("00_tproj", acts["00_tproj"].to(torch.bfloat16))
save("02_mod_img", acts["02_mod_img"])
save("02_mod_txt", acts["02_mod_txt"])
save("02_mod_single", acts["02_mod_single"])
save("03_img0", acts["03_img0"])
save("03_txt0", acts["03_txt0"])
img_rope, txt_rope = rope_calls[0], rope_calls[1]  # forward: img first, then txt
save("04_rope_cos", torch.cat([txt_rope[0], img_rope[0]], dim=0))
save("04_rope_sin", torch.cat([txt_rope[1], img_rope[1]], dim=0))
enc0, hid0 = acts["05_blk0"]
save("05_txt_b0", enc0)
save("05_img_b0", hid0)
save("06_x_s0", acts["06_s0"])
save("07_img_norm_out", acts["07_norm_out"])
print("TORCH_DUMP_DONE")
