"""Generate the full GenomeSafeBench sweep manifest (one config per line).

Columns: model  dataset  privacy  clip  noise  seed  epochs  max_cells
Deduplicated by tag. Read by main.sbatch via SLURM array index.
"""
import os

MODELS = ["GAN", "VAE", "Diffusion", "Transformer"]
CORE = ["baron", "muraro", "segerstolpe", "xin", "tcell"]
ALL13 = ["baron", "common_class", "lung", "muraro", "oesophagus", "pancreas",
         "prototype", "segerstolpe", "spleen", "tabula_muris", "tcell", "wang", "xin"]
SEEDS5 = [0, 1, 2, 3, 4]
SEEDS3 = [0, 1, 2]
EPOCHS = 100
MAXC = 6000

rows = []


def add(model, ds, priv, clip, noise, seed):
    rows.append((model, ds, priv, f"{clip}", f"{noise}", str(seed), str(EPOCHS), str(MAXC)))


# 1) MAIN grid: 4 models x 4 privacy x 5 datasets x 5 seeds
for m in MODELS:
    for ds in CORE:
        for s in SEEDS5:
            for priv in ["none", "clip", "adaptive"]:
                add(m, ds, priv, 1.0, 1.0, s)
            add(m, ds, "dp", 1.0, 1.0, s)          # dp default eps point

# 2) DP noise sensitivity (clip fixed = 1.0), 2 datasets, 3 seeds
for m in MODELS:
    for ds in ["xin", "baron"]:
        for noise in [0.2, 0.5, 1.0, 2.0, 4.0]:
            for s in SEEDS3:
                add(m, ds, "dp", 1.0, noise, s)

# 3) DP clip sensitivity (noise fixed = 1.0), 2 datasets, 3 seeds
for m in MODELS:
    for ds in ["xin", "baron"]:
        for clip in [0.1, 0.5, 1.0, 2.0, 5.0]:
            for s in SEEDS3:
                add(m, ds, "dp", clip, 1.0, s)

# 4) Generalization: 4 models x {none, dp} x all 13 datasets x 3 seeds
for m in MODELS:
    for ds in ALL13:
        for s in SEEDS3:
            add(m, ds, "none", 1.0, 1.0, s)
            add(m, ds, "dp", 1.0, 1.0, s)

# dedup by tag (model,dataset,priv,clip,noise,seed)
seen, uniq = set(), []
for r in rows:
    tag = "__".join(r[:6])
    if tag not in seen:
        seen.add(tag); uniq.append(r)

out = os.path.join(os.path.dirname(__file__), "configs.tsv")
with open(out, "w") as f:
    for r in uniq:
        f.write("\t".join(r) + "\n")
print(f"wrote {len(uniq)} configs to {out}")
