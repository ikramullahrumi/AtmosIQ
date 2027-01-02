"""Register or independently verify one checksum-bound shadow package."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from atmosiq.feature_store import StoreFailure, _store_stage, hosted_project, quiet_sdk_output
from atmosiq.historical_store import HOST, PROJECT
from atmosiq.publication import digest
from atmosiq.shadow_training import OUTPUTS, load_shadow

FILES = ("model.json", "evaluation.json", "registry-metadata.json")
PACKAGE_LIMIT = 512 * 1024


def scope(package):
    files = {}
    remaining = PACKAGE_LIMIT
    for name in FILES:
        with (package / name).open("rb") as handle:
            data = handle.read(remaining + 1)
        if not 0 < len(data) <= remaining:
            raise ValueError("The shadow Registry package exceeds its bounds")
        remaining -= len(data)
        files[name] = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
    artifact_sha = files["model.json"]["sha256"]
    model = load_shadow((package / "model.json").read_bytes(), artifact_sha)
    metadata = json.loads((package / "registry-metadata.json").read_bytes())
    name = f"atmosiq_gfs_shadow_{artifact_sha[:12]}"
    if (
        model["scores_sha256"] != files["evaluation.json"]["sha256"]
        or model["dataset_sha256"] != metadata["dataset_sha256"]
        or metadata["artifact_sha256"] != artifact_sha
        or metadata["artifact_bytes"] != files["model.json"]["bytes"]
        or metadata["proposed_registry_name"] != name
        or metadata["proposed_version"] != 1
        or metadata["current_champion"] is not False
        or set(metadata["outputs"]) != set(OUTPUTS)
        or any(entry["current_champion"] is not False for entry in metadata["outputs"].values())
    ):
        raise ValueError("The shadow Registry metadata differs from the fitted package")
    return {
        "host": HOST,
        "project": PROJECT,
        "name": name,
        "version": 1,
        "current_champion": False,
        "training_window": model["training_window"],
        "package_bytes": PACKAGE_LIMIT - remaining,
        "files": files,
    }


def registry_round_trip(action, package, approved):
    with _store_stage("registry_lookup"):
        if (os.getenv("HOPSWORKS_HOST"), os.getenv("HOPSWORKS_PROJECT")) != (HOST, PROJECT) or (
            approved["host"],
            approved["project"],
            approved["version"],
            approved["current_champion"],
        ) != (HOST, PROJECT, 1, False):
            raise ValueError("Hopsworks host or project differs from the approved Registry scope")
        project = hosted_project()
        if project.name != approved["project"]:
            raise ValueError("Authenticated project differs from approved Registry scope")
        registry = project.get_model_registry()
        saved = registry.get_model(approved["name"], version=approved["version"])
    if action == "register" and saved is None:
        metadata = json.loads((package / "registry-metadata.json").read_bytes())
        metrics = {}
        for output, entry in metadata["outputs"].items():
            validation = entry["scores"]["validation"]["common"]["model"]["scores"]
            metrics[f"{output}_validation_rmse"] = validation["rmse"]["mean"]
        with TemporaryDirectory(prefix="atmosiq-shadow-package-") as folder:
            staging = Path(folder)
            for filename in FILES:
                (staging / filename).write_bytes((package / filename).read_bytes())
            if scope(staging) != approved:
                raise ValueError("Shadow package changed while staging")
            start, end = approved["training_window"]
            with _store_stage("registry_registration"):
                registry.python.create_model(
                    approved["name"],
                    version=approved["version"],
                    metrics=metrics,
                    description=(
                        "AtmosIQ Ridge shadow candidate. Current champion: false. "
                        f"Fit: {start} to {end}."
                    ),
                ).save(str(staging))
        return "registered_pending_independent_readback"
    if saved is None or (saved.name, saved.version) != (approved["name"], approved["version"]):
        raise ValueError("Approved shadow Registry entry is absent")
    with TemporaryDirectory(prefix="atmosiq-shadow-readback-") as folder:
        with _store_stage("registry_download"):
            downloaded = Path(saved.download(local_path=folder))
        if scope(downloaded) != approved:
            raise ValueError("Registry readback differs from the approved package")
    return "independent_readback_verified" if action == "verify" else "existing_package_verified"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "register", "verify"))
    parser.add_argument("package_or_scope", type=Path)
    parser.add_argument("--approved-scope")
    args = parser.parse_args()
    if args.action == "verify":
        approved = json.loads(args.package_or_scope.read_bytes())["registry_scope"]
    else:
        approved = scope(args.package_or_scope)
    scope_sha = digest(approved)
    status = "planned"
    if args.action != "plan":
        if args.approved_scope != scope_sha:
            parser.error("Registry package differs from the exact approved scope")
        try:
            with quiet_sdk_output(close_connection=True):
                status = registry_round_trip(args.action, args.package_or_scope, approved)
        except StoreFailure as error:
            parser.exit(1, f"{error}\n")
    print(json.dumps(approved | {"scope_sha256": scope_sha, "status": status}, indent=2))


if __name__ == "__main__":
    main()
