"""Run one GenomeSafeBench configuration end-to-end and write a JSON record.

  python -m genomesafe.run --model VAE --dataset xin --privacy dp \
      --clip 1.0 --noise 1.0 --seed 0 --epochs 100 --out results/runs
"""
import argparse
import json
import os
import time
import numpy as np
import torch

from . import data as D
from . import train as T
from . import metrics as MET
from . import attacks as ATK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["GAN", "VAE", "Diffusion", "Transformer"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--privacy", default="none",
                    choices=["none", "clip", "adaptive", "dp"])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max_cells", type=int, default=6000)
    ap.add_argument("--out", default="results/runs")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{args.model}__{args.dataset}__{args.privacy}__c{args.clip}__n{args.noise}__s{args.seed}"
    out_path = os.path.join(args.out, tag + ".json")

    dset = D.load(args.dataset, seed=args.seed, max_cells=args.max_cells)
    rec = T.train(args.model, dset, privacy=args.privacy, clip=args.clip,
                  noise=args.noise, epochs=args.epochs, batch_size=args.batch,
                  seed=args.seed, device=device)

    row = {
        "tag": tag, "model": args.model, "dataset": args.dataset,
        "privacy": args.privacy, "clip": args.clip, "noise": args.noise,
        "seed": args.seed, "epochs": args.epochs,
        "n_features": dset["n_features"], "n_classes": dset["n_classes"],
        "n_train": int(len(dset["X_train"])), "n_test": int(len(dset["X_test"])),
        "status": rec["status"], "error": rec["error"],
        "epsilon": rec["epsilon"], "train_sec": rec["sec"],
        "peak_mem_mb": rec["peak_mem_mb"],
    }

    if rec["status"] == "ok":
        t0 = time.time()
        n_syn = min(2000, len(dset["X_train"]))
        syn = T.synthesize(rec, n_syn, dset, device)
        row["synth_sec"] = round(time.time() - t0, 2)
        syn = np.nan_to_num(np.clip(syn, 0, 1)).astype(np.float32)
        # evaluate in the model's output space (panel for Transformer, else full)
        idx = rec.get("hvg_idx")
        if idx is not None:
            eidx = np.array(idx)
            real_eval = dset["X_train"][:, eidx]
            Xtr_eval, Xte_eval = real_eval, dset["X_test"][:, eidx]
            row["eval_features"] = int(len(eidx))
        else:
            real_eval = dset["X_train"]
            Xtr_eval, Xte_eval = dset["X_train"], dset["X_test"]
            row["eval_features"] = dset["n_features"]
        row.update(MET.all_utility(real_eval[:n_syn], syn))
        row.update(ATK.run_all(rec, dset["X_train"], dset["X_test"], syn, device,
                               nn_train=Xtr_eval, nn_test=Xte_eval))
        # final loss for convergence table
        L = rec["losses"]
        row["final_loss"] = (L["d"][-1] if isinstance(L, dict) else L[-1]) if L else None
    else:
        row["traceback"] = rec.get("traceback", "")

    with open(out_path, "w") as f:
        json.dump(row, f, indent=2)
    print(json.dumps({k: row.get(k) for k in
          ["tag", "status", "gene_mean_corr", "worst_auc", "epsilon",
           "train_sec", "peak_mem_mb", "error"]}, indent=2))


if __name__ == "__main__":
    main()
