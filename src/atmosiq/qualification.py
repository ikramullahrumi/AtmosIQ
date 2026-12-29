"""The fixed, protected research evidence qualification scope."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from atmosiq.feature_store import StoreFailure, _store_stage, exception_context, quiet_sdk_output
from atmosiq.forecast import time_key
from atmosiq.ledger import Ledger, issue_from_row, issue_health
from atmosiq.ledger_checkpoint import restore_ledger
from atmosiq.pipeline_store import READBACK_SLOT
from atmosiq.prospective import (
    PILOT_DATASET,
    PILOT_HOST,
    PILOT_PROJECT,
    _connect,
    _dataset_metadata,
    _download,
)
from atmosiq.registry import frozen_comparison, model_files, probe_with_python, verify_package
from atmosiq.time import timestamp

CHECKPOINT = "c1e7fa1396e02d95065ec407e0e910801821852a68919c2b11b574d3bd7684f9"
CHECKPOINT_SIZE = 9338
PORTFOLIO = "de602a588e7408f5551a44009142dec691dab195c1a0b8dd7fc7345516a82322"
REGISTRY_BUNDLE = "686d4a3dd232d678133f6e2321fb3f2518ae54dd7a487bf8e54c272ec92951db"
REGISTRY_BUNDLE_SIZE = 119771
PACKAGE = "1584b08ba9d2e338d599f0a9ff5cb3ca3806c3b9b24d30fd049324b18d6fea7b"
FAMILY = "sarimax"
NAME = f"atmosiq_{FAMILY}_{PACKAGE[:16]}"
PACKAGE_SIZE = 26113
MODEL_PATH = f"Models/{NAME}/1/Files"
MODEL_DESCRIPTION = (
    f"AtmosIQ research_only {FAMILY} candidate {PACKAGE}. Operational champion: false."
)


def pinned_download(client, path, size, digest, *, stage="artifact"):
    with _store_stage(f"{stage}_metadata"):
        details = _dataset_metadata(client, path)
        if details is None or int(details["attributes"]["size"]) != size:
            raise ValueError("pinned object is missing or has a different size")
    with _store_stage(f"{stage}_download"):
        data = _download(client, path, details)
    with _store_stage(f"{stage}_checksum"):
        if sha256(data).hexdigest() != digest:
            raise ValueError("pinned object checksum mismatch")
    return data


def recover_checkpoint(data, scratch):
    if len(data) != CHECKPOINT_SIZE or sha256(data).hexdigest() != CHECKPOINT:
        raise ValueError("checkpoint identity mismatch")
    slot = timestamp(READBACK_SLOT)
    path = (scratch / "qualification.sqlite").resolve()
    restore_ledger(path, data, slot=slot)
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        (stored,) = db.execute("SELECT * FROM issues").fetchall()
        issue = issue_from_row(stored)
        forecasts = list(Ledger.rows(db, issue).values())
        activity = db.execute(
            "SELECT count(*) FROM activity WHERE location = ? AND issue = ?",
            (issue.location, time_key(slot)),
        ).fetchone()[0]
    result = {
        "slot": time_key(issue.issue),
        "portfolio": issue.portfolio_version,
        "state": stored["state"],
        "health": issue_health(stored["state"], forecasts),
        "expanded_bytes": path.stat().st_size,
        "forecast_keys": len(forecasts),
        "numeric_values": sum(record["value"] is not None for record in forecasts),
        "activity_records": activity,
    }
    if result != {
        "slot": time_key(slot),
        "portfolio": PORTFOLIO,
        "state": "completed",
        "health": "degraded",
        "expanded_bytes": 233472,
        "forecast_keys": 192,
        "numeric_values": 191,
        "activity_records": 4,
    }:
        raise ValueError("restored evidence differs from the approved issue")
    return {**result, "hosted_writes": 0, "sha256": CHECKPOINT, "compressed_bytes": len(data)}


def unpack_registry(data, root):
    if len(data) != REGISTRY_BUNDLE_SIZE or sha256(data).hexdigest() != REGISTRY_BUNDLE:
        raise ValueError("Registry bundle identity mismatch")
    comparison = root / "comparison"
    package = root / "model"
    allowed = {
        f"comparison/{name}": comparison / name
        for name in ("manifest.json", "comparison.json", "comparison.md")
    }
    files = (*model_files(FAMILY), "package.json")
    allowed.update({f"models/{FAMILY}/{PACKAGE}/{name}": package / name for name in files})
    with ZipFile(BytesIO(data)) as archive:
        entries = archive.infolist()
        if (
            sorted(entry.filename for entry in entries) != sorted(allowed)
            or sum(entry.file_size for entry in entries) > 2 * 1024**2
        ):
            raise ValueError("unexpected Registry bundle inventory")
        for entry in entries:
            path = allowed[entry.filename]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(entry))
    binding = frozen_comparison(comparison)["generations"][FAMILY]
    verified = verify_package(package, binding)
    size = sum((package / name).stat().st_size for name in files)
    if verified["id"] != PACKAGE or size != PACKAGE_SIZE:
        raise ValueError("unexpected research package identity or payload size")
    return package, comparison, binding, verified


def registry_settings(manifest):
    dates = manifest["training_provenance"]["splits"]["train"]
    outputs = [output for output, model in manifest["routing"]["routes"].items() if model == FAMILY]
    if not outputs:
        raise ValueError("research model has no assigned outputs")
    description = (
        f"{MODEL_DESCRIPTION} Outputs: {', '.join(outputs)}. "
        f"Training: {dates['start_utc']} to {dates['end_exclusive_utc']} exclusive."
    )
    scores = manifest["validation"][FAMILY]
    metrics = {
        f"{output}_{metric}": scores[output][metric]
        for output in outputs
        for metric in ("aggregate_primary", "plus24_primary")
        if scores[output][metric] is not None
    }
    return {"description": description, "metrics": metrics}


def verify_registry_metadata(model, settings):
    with _store_stage("registry_model_identity"):
        if (model.name, model.version, model.project_name) != (NAME, 1, PILOT_PROJECT):
            raise ValueError("existing Registry model identity differs")
    with _store_stage("registry_description"):
        if model.description != settings["description"]:
            raise ValueError("existing Registry model description differs")
    with _store_stage("registry_validation_metrics"):
        if model.training_metrics != settings["metrics"]:
            raise ValueError("existing Registry validation metrics differ")
    with _store_stage("registry_files_path"):
        if model.model_files_path != f"/Projects/{PILOT_PROJECT}/{MODEL_PATH}":
            raise ValueError("Registry returned an unexpected model artifact location")


def sdk_registry_settings(settings):
    from humps import decamelize

    # Model.from_response_json applies this conversion to nested metric names.
    # Compare the SDK's representation without loosening the exact value checks.
    with _store_stage("registry_validation_metrics"):
        metrics = decamelize(settings["metrics"])
        if len(metrics) != len(settings["metrics"]):
            raise ValueError("Registry metric names collide after SDK decoding")
        return {**settings, "metrics": metrics}


def registry_action(root, package, comparison, binding, manifest, forecast_python, *, register):
    settings = registry_settings(manifest)
    probe = partial(probe_with_python, agent_fixture=not register)
    with _store_stage("registry_local_fixture"):
        local = probe(forecast_python, FAMILY, package, comparison)
    with quiet_sdk_output(close_connection=True):
        _, client = _connect()
        # DatasetApi and the Registry use the exact same authenticated SDK session.
        import hopsworks

        with _store_stage("registry_version_lookup"):
            registry = hopsworks.get_current_project().get_model_registry()
            model = registry.get_model(NAME, version=1)
            if model is None and not register:
                raise ValueError("approved model version is absent")
        if model is None:
            with _store_stage("registry_registration"):
                registry.python.create_model(NAME, version=1, **settings).save(
                    str(package),
                    await_registration=120,
                    upload_configuration={"simultaneous_uploads": 1, "max_chunk_retries": 0},
                )
            return {
                "name": NAME,
                "version": 1,
                "package": PACKAGE,
                "model_bytes_uploaded": PACKAGE_SIZE,
                "registration_writes": 1,
                "mode": "research_only",
                "current_champion": False,
                "independent_readback": "pending",
            }
        verify_registry_metadata(model, sdk_registry_settings(settings))
        downloaded = root / "readback"
        downloaded.mkdir()
        for source in package.iterdir():
            content = source.read_bytes()
            (downloaded / source.name).write_bytes(
                pinned_download(
                    client,
                    f"{MODEL_PATH}/{source.name}",
                    len(content),
                    sha256(content).hexdigest(),
                    stage="registry_artifact",
                )
            )
    with _store_stage("registry_package_binding"):
        if verify_package(downloaded, binding) != manifest:
            raise ValueError("Registry package metadata differs after readback")
    with _store_stage("registry_prediction_parity"):
        if probe(forecast_python, FAMILY, downloaded, comparison) != local:
            raise ValueError("downloaded model predictions differ from the pinned fixture")
    return {
        "name": NAME,
        "version": 1,
        "package": PACKAGE,
        "model_bytes_downloaded": PACKAGE_SIZE,
        "registration_writes": 0,
        "mode": "research_only",
        "current_champion": False,
        "prediction_parity": True,
        "forecast_agent_fixture": not register,
        **settings,
    }


def admit():
    expected = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "ikramullahrumi/AtmosIQ",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_RUN_ATTEMPT": "1",
        "HOPSWORKS_HOST": PILOT_HOST,
        "HOPSWORKS_PROJECT": PILOT_PROJECT,
    }
    if any(os.getenv(name) != value for name, value in expected.items()):
        raise PermissionError("expected the reviewed protected manual run and pilot target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("recovery", "register", "registry-readback"))
    parser.add_argument("--owner-confirmed", action="store_true", required=True)
    parser.add_argument("--forecast-python", type=Path)
    args = parser.parse_args()
    stage = "qualification_admission"
    try:
        admit()
        with TemporaryDirectory(prefix="atmosiq-qualification-") as work:
            root = Path(work)
            stage = "artifact_readback"
            with quiet_sdk_output(close_connection=True):
                _, client = _connect()
                if args.operation == "recovery":
                    data = pinned_download(
                        client,
                        f"{PILOT_DATASET}/qualification-recovery/{CHECKPOINT[:16]}/ledger.sqlite.gz",
                        CHECKPOINT_SIZE,
                        CHECKPOINT,
                    )
                else:
                    data = pinned_download(
                        client,
                        f"{PILOT_DATASET}/qualification-registry/{REGISTRY_BUNDLE[:16]}/registry.zip",
                        REGISTRY_BUNDLE_SIZE,
                        REGISTRY_BUNDLE,
                    )
            if args.operation == "recovery":
                stage = "checkpoint_restore"
                result = recover_checkpoint(data, root)
            else:
                stage = "research_package_validation"
                package, comparison, binding, manifest = unpack_registry(data, root)
                if args.forecast_python is None:
                    raise ValueError("locked forecast runtime is required")
                stage = "registry_" + args.operation
                result = registry_action(
                    root,
                    package,
                    comparison,
                    binding,
                    manifest,
                    args.forecast_python,
                    register=args.operation == "register",
                )
        print(json.dumps(result, sort_keys=True))
    except StoreFailure as error:
        print(exception_context(error))
        return 1
    except Exception as error:
        print(f"stage={stage} {exception_context(error)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
