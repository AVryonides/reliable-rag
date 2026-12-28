"""Prepare the ID-only RGB manifest; run as a module from the project root."""
import json

from src.dataset import CONFIG, MANIFEST, build_manifest, config, load_rgb

if __name__ == "__main__":
    settings = config()
    review = json.loads(CONFIG.with_name("phase_02_review.json").read_text())
    manifest = build_manifest(settings, *load_rgb(settings), review)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("Eligible:", manifest["eligible"])
    print("Splits:", {name: len(ids) for name, ids in manifest["splits"].items()})
    if len(manifest["splits"]["fact_test"]) < settings["splits"]["fact_test"]:
        print("Counterfactual shortfall: strict eligibility retained.")
