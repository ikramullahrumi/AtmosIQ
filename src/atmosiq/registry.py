"""Checksum-bound model packages, candidate registration and local routing controls."""

import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from atmosiq.benchmarks import LSTM_WEIGHTS, MODEL_FILES, stage_at
from atmosiq.final_evaluation import COMPARISON_ID, PORTFOLIO
from atmosiq.forecast import Routing
from atmosiq.ingestion.archive import checksum
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.model_selection import PINS, document_hash, load_generations, verify_comparison

FINAL_EVALUATION = "b939822641f6d945cc8d856976392ab2ca2ff8a2c1e19874f4bb271ecc23712f"
REGISTRY_BYTES = 40 * 1024**2


def routing():
    versions = {
        name: PINS["baselines" if name == "persistence" else name]
        for name in set(PORTFOLIO.values())
    }
    return Routing(PORTFOLIO, versions)


def model_files(family):
    return (MODEL_FILES[family], LSTM_WEIGHTS) if family == "lstm" else (MODEL_FILES[family],)


def frozen_comparison(path):
    metadata = verify_comparison(path)
    if metadata["id"] != COMPARISON_ID or metadata["final_test"] != "sealed":
        raise ValueError("expected pinned development-era comparison")
    return metadata


def verify_package(path, reference):
    manifest = json.loads((path / "package.json").read_bytes())
    identity = manifest.pop("id")
    family = manifest["family"]
    if family not in PINS:
        raise ValueError("unknown model package family")
    expected = {name: reference["files"][name] for name in model_files(family)}
    if (
        manifest["schema_version"] != 1
        or document_hash(manifest) != identity
        or reference["family"] != family
        or manifest["generation"] != reference["id"]
        or manifest["files"] != expected
        or manifest["validation_comparison"] != COMPARISON_ID
        or manifest["retrospective_reference"] != FINAL_EVALUATION
        or manifest["routing"] != routing().snapshot()
    ):
        raise ValueError("model package identity or verified-generation binding differs")
    if any(checksum(path / name) != digest for name, digest in expected.items()):
        raise ValueError("model package file checksum mismatch")
    return {"id": identity, **manifest}


def package_candidates(benchmarks, comparison, output):
    metadata = frozen_comparison(comparison)
    report = json.loads((comparison / "comparison.json").read_bytes())
    if output.resolve().is_relative_to(benchmarks.resolve()):
        raise ValueError("use a separate output directory for operational packages")
    bundles = load_generations(benchmarks)
    packages = {}
    for family, bundle in bundles.items():
        reference = metadata["generations"][family]
        files = {name: reference["files"][name] for name in model_files(family)}
        models = ("climatology", "persistence") if family == "baselines" else (family,)
        published = json.loads((bundle.path / "validation.json").read_bytes())
        record = {
            "schema_version": 1,
            "family": family,
            "generation": bundle.reference["id"],
            "feature_schema": bundle.manifest["feature_schema"],
            "output_schema": {"outputs": list(PORTFOLIO), "horizons": list(range(1, 25))},
            "training_provenance": {
                "archive": bundle.manifest["archive"],
                "splits": bundle.manifest["config"]["splits"],
                "parent": bundle.manifest["comparison"],
            },
            "dependencies": bundle.manifest["config"].get("dependencies", {}),
            "validation_comparison": COMPARISON_ID,
            "validation": {
                model: {
                    name: section["candidates"][model]
                    for name, section in report["decisions"].items()
                }
                for model in models
            },
            "saved_family": published["config"].get("family", "baselines"),
            "retrospective_reference": FINAL_EVALUATION,
            "routing": routing().snapshot(),
            "files": files,
        }
        package_id = document_hash(record)
        path = output / family / package_id
        if not path.is_dir():
            with stage_at(path.parent) as stage:
                for name in files:
                    copyfile(bundle.path / name, stage / name)
                write_snapshot(
                    stage / "package.json", {"id": package_id, **record}, overwrite=False
                )
                verify_package(stage, reference)
                stage.rename(path)
        packages[family] = path
        verify_package(path, reference)
    return packages


def read_packages(root, comparison, *, allow_missing=False):
    metadata = frozen_comparison(comparison)
    paths = {}
    for family, binding in metadata["generations"].items():
        options = sorted((root / family).glob("*/package.json"))
        if not options and allow_missing:
            continue
        if len(options) != 1:
            raise ValueError(f"expected one verified {family} package")
        path = options[0].parent
        manifest = verify_package(path, binding)
        if path.name != manifest["id"]:
            raise ValueError("model package directory differs from its identity")
        paths[family] = path
    return paths


def predictors(paths, manifest):
    from atmosiq.forecast_models import ADAPTERS, load_family

    adapters = {}
    for family, adapter in ADAPTERS.items():
        if family not in manifest.versions or family not in paths:
            continue
        saved = load_family(family, paths[family])

        def predict(output, records, *, model=saved, infer=adapter):
            return infer(model, output, records)

        adapters[family, manifest.versions[family]] = predict
    return adapters


def probe_with_python(python, family, path, comparison, *, agent_fixture=False):
    process = subprocess.run(
        [
            str(python),
            "-m",
            "atmosiq.operations",
            "--comparison",
            str(comparison),
            "probe",
            "--family",
            family,
            "--path",
            str(path),
            *(["--agent-fixture"] if agent_fixture else []),
        ],
        env={
            name: value for name, value in os.environ.items() if not name.startswith("HOPSWORKS_")
        },
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode:
        raise RuntimeError(f"forecast runtime probe failed for {family}")
    return json.loads(process.stdout)


def register_candidates(connect_registry, paths, comparison, probe):
    """Register one content-addressed candidate per family and verify a fresh download."""
    frozen = frozen_comparison(comparison)
    if set(paths) != set(PINS):
        raise ValueError("registration requires exactly the four pinned packages")
    size = sum(
        (path / filename).stat().st_size
        for family, path in paths.items()
        for filename in (*model_files(family), "package.json")
    )
    if size > REGISTRY_BYTES:
        raise ValueError("candidate upload exceeds the bounded registration budget")
    results = {}
    for family, path in paths.items():
        binding = frozen["generations"][family]
        manifest = verify_package(path, binding)
        local = probe(family, path, comparison)
        name = f"atmosiq_{family}_{manifest['id'][:16]}"
        try:
            registry = connect_registry()
            existing = registry.get_model(name, version=1)
            if existing is None:
                registry.python.create_model(
                    name, version=1, description=f"AtmosIQ candidate {manifest['id']}"
                ).save(str(path))
            saved = connect_registry().get_model(name, version=1)
            if saved is None:
                raise ValueError("registered candidate could not be read back")
            with TemporaryDirectory(prefix="registry-readback-") as scratch:
                local_path = Path(saved.download(local_path=scratch))
                remote_manifest = verify_package(local_path, binding)
                if remote_manifest != manifest or probe(family, local_path, comparison) != local:
                    raise ValueError("registry readback contents or prediction parity differ")
                version = saved.version
        except Exception as error:
            raise RuntimeError(
                f"registry round trip failed for {family} ({type(error).__name__})"
            ) from None
        results[family] = {
            "name": name,
            "version": version,
            "generation": binding["id"],
            "package": manifest["id"],
            "prediction_parity": True,
            "reused": existing is not None,
        }
    return results


def eligibility(incumbent, candidate, comparison):
    metadata = frozen_comparison(comparison)
    report = json.loads((comparison / "comparison.json").read_bytes())
    decisions = {}
    for output, proposed in candidate.routes.items():
        current = incumbent.routes[output]
        if proposed == current and candidate.versions[proposed] == incumbent.versions[current]:
            decisions[output] = "retain"
            continue
        a = report["decisions"][output]["candidates"][current]
        b = report["decisions"][output]["candidates"][proposed]
        pins = metadata["generations"]
        same_family = proposed == current
        valid = not same_family and all(
            route.versions[model] == pins["baselines" if model == "persistence" else model]["id"]
            for route, model in ((incumbent, current), (candidate, proposed))
        )
        score = (
            a["aggregate_primary"] is not None
            and b["aggregate_primary"] is not None
            and a["plus24_primary"] is not None
            and b["plus24_primary"] is not None
            and b["aggregate_primary"] < a["aggregate_primary"]
            and b["plus24_primary"] <= a["plus24_primary"]
        )
        if output == "precipitation":
            score = score and all(
                a[key] is not None and b[key] is not None and b[key] <= a[key]
                for key in ("wet_rmse", "plus24_wet_rmse")
            )
        if output == "rain_probability":
            score = score and b["paired_calibration_error"] is not None
        covered = (
            b["eligible"] == b["scored"]
            and not b["coverage_shortfall_horizons"]
            and not b["physical_violations"]
        )
        decisions[output] = "eligible" if valid and score and covered else "retain_incumbent"
    return decisions


class RoutingControl:
    """Local versioned pointer and history for authorized promotion and rollback."""

    def __init__(self, path, incumbent):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS routes (version TEXT PRIMARY KEY, record TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS route_history (
                    sequence INTEGER PRIMARY KEY, version TEXT NOT NULL, action TEXT NOT NULL
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            if self.read(db) is None:
                self.record(db, incumbent, "initial")

    def read(self, db):
        row = db.execute(
            "SELECT record FROM routes JOIN route_history USING(version) "
            "ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        return Routing.restore(json.loads(row[0])) if row else None

    def active(self):
        with closing(sqlite3.connect(self.path)) as db:
            return self.read(db)

    def record(self, db, route, action):
        db.execute(
            "INSERT OR IGNORE INTO routes VALUES (?, ?)",
            (route.version, json.dumps(route.snapshot())),
        )
        db.execute(
            "INSERT INTO route_history(version, action) VALUES (?, ?)", (route.version, action)
        )

    def promote(self, candidate, comparison, *, authorization=None, operationally_verified=False):
        if authorization != candidate.version or not operationally_verified:
            raise PermissionError(
                "promotion requires explicit version approval and operational evidence"
            )
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            incumbent = self.read(db)
            decisions = eligibility(incumbent, candidate, comparison)
            if "retain_incumbent" in decisions.values():
                raise ValueError("candidate fails validation safeguards; retain incumbent")
            if candidate.version != incumbent.version:
                self.record(db, candidate, "promotion")
        return decisions

    def rollback(self, version, *, authorization=None):
        if authorization != version:
            raise PermissionError("rollback requires explicit approval of a recorded version")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT record FROM routes WHERE version=?", (version,)).fetchone()
            if row is None:
                raise ValueError("rollback version has not been activated")
            route = Routing.restore(json.loads(row[0]))
            if route.version != self.read(db).version:
                self.record(db, route, "rollback")
        return route
