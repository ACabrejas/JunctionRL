"""Use a reviewed single junction in an ordinary, self-contained study."""
import json
from pathlib import Path

from .import_bundle import MAX_BUNDLE_BYTES, MAX_SOURCE_BYTES, make_bundle
from .import_catalog import list_imports, load_import, save_import


def starter_config(bundle):
    """Replace the demo network and demand without modifying the built-in preset."""
    from .experiments.config import normalize
    from .experiments.presets import get_preset

    config = get_preset("demo")
    config["environment"].update(scenario="imported", demand="imported", imported=bundle)
    return normalize(config)


def commands(parent):
    parser = parent.add_parser("junction", help="review, check and exchange a single SUMO junction",
                               allow_abbrev=False)
    actions = parser.add_subparsers(dest="operation", required=True)
    for name, description in (
        ("review", "inspect the source programme, movements and demand without launching SUMO"),
        ("save", "check compatibility in local SUMO and save a new immutable revision"),
        ("list", "list local revisions without launching SUMO"),
        ("config", "print a self-contained demo training configuration as JSON"),
        ("export", "write the selected revision to a new local JSON file"),
        ("import", "verify a portable bundle and check it before local installation"),
    ):
        action = actions.add_parser(name, help=description, allow_abbrev=False)
        if name != "review":
            action.add_argument("--workspace", required=True, type=Path)
        if name in ("review", "save"):
            action.add_argument("--network", required=True, type=Path, help="SUMO .net.xml")
            action.add_argument("--routes", type=Path, help="fixed schedule in .rou.xml")
            action.add_argument("--settings", type=Path, help="JSON with demand, timing or stage_indices")
        if name == "save":
            action.add_argument("--name", required=True)
        if name in ("config", "export"):
            action.add_argument("--sha256", required=True, help="full digest from junction list")
        if name == "export":
            action.add_argument("--output", required=True, type=Path)
        if name == "import":
            action.add_argument("--bundle", required=True, type=Path)
    return parser


def _read(path, limit):
    if not path.is_file():
        raise ValueError(f"Choose a regular local file for {path.name}.")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} exceeds {limit} bytes. Reduce the source before importing.")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"Save {path.name} in UTF-8.") from None


def _object(path):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError(f"Remove duplicate keys in {path.name}.")
        return data

    value = json.loads(_read(path, MAX_BUNDLE_BYTES * 2).removeprefix("\ufeff"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"Use a JSON object in {path.name}.")
    return value


def run(args):
    if args.operation in ("review", "save"):
        network = _read(args.network, MAX_SOURCE_BYTES)
        routes = _read(args.routes, MAX_SOURCE_BYTES) if args.routes else None
        settings = _object(args.settings) if args.settings else {}
        if args.operation == "review":
            from .import_sumo import review_import

            return review_import(network, routes, settings)
        return save_import(args.workspace, make_bundle(args.name, network, routes, settings))
    if args.operation == "list":
        return list_imports(args.workspace)
    if args.operation == "import":
        return save_import(args.workspace, _object(args.bundle))
    bundle = load_import(args.workspace, args.sha256)
    if args.operation == "config":
        return starter_config(bundle)
    with args.output.open("x", encoding="utf8") as output:
        json.dump(bundle, output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return {"sha256": bundle["sha256"], "name": bundle["name"]}
