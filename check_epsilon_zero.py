from pathlib import Path
import torch

root = Path("/home/anne/scripts/IEEE_revisions")

conditions = [
    "undefended",
    "defended_30",
    "defended_60",
    "defended_haar",
    "defended_db2"
]

surrogates = ["fcn", "lstm"]
attacks = ["fgsm", "pgd"]

for condition in conditions:
    for surrogate in surrogates:

        clean_path = (
            root / "fgsm_new" / "surrogate_models"
            / condition / f"results_{surrogate}"
            / f"X_test_{surrogate}.pt"
        )

        if not clean_path.exists():
            print(f"MISSING CLEAN DATA: {clean_path}")
            continue

        X = torch.load(
            clean_path, map_location="cpu"
        ).float()

        for attack in attacks:

            adv_path = (
                root / f"{attack}_new" / "adv_sample_gen"
                / condition / f"results_{surrogate}"
                / f"adv_samples0_{surrogate}.pt"
            )

            name = f"{attack.upper()} | {surrogate.upper()} | {condition}"

            if not adv_path.exists():
                print(f"MISSING: {name}")
                continue

            X_adv = torch.load(
                adv_path, map_location="cpu"
            ).float()

            if X.shape != X_adv.shape:
                print(f"SHAPE MISMATCH: {name}")
                print(f"  Clean: {X.shape}")
                print(f"  Adv:   {X_adv.shape}")
                continue

            if not torch.isfinite(X).all() or not torch.isfinite(X_adv).all():
                print(f"NON-FINITE VALUES: {name}")
                continue

            if torch.equal(X, X_adv):
                print(f"PASS: {name}")

            else:
                delta = torch.abs(X - X_adv)

                print(f"FAIL: {name}")
                print(f"  Max difference: {delta.max().item():.8f}")
                print(f"  Mean difference: {delta.mean().item():.8f}")
                print(
                    f"  Identical values: "
                    f"{(X == X_adv).float().mean().item()*100:.2f}%"
                )

                if adv_path.stat().st_mtime < clean_path.stat().st_mtime:
                    print("  WARNING: Adversarial file older than clean file")