"""Prepare a reviewed installation and render optional native service definitions."""

import argparse
import json
from pathlib import Path
import plistlib

from .config import Config
from .ledger import atomic_bytes, private_directory
from .trust import prepare_trusted, verify_trusted, seed_reference_history
from .codex_client import CodexClient
from .telemetry import Store

LABEL = "org.rustorch.autonomous"


def render_launchd(config, config_path, output):
    verify_trusted(config)
    logs = private_directory(config.automation_root / "service")
    for name in ("stdout.log", "stderr.log"):
        path = logs / name
        if not path.exists():
            atomic_bytes(path, b"")
    paths = [str(config.python.parent), str(config.codex.parent),
             str(Path.home()/".cargo/bin"), "/opt/homebrew/bin", "/usr/local/bin",
             "/usr/bin", "/bin", "/usr/sbin", "/sbin"]
    plist = {
        "Label": LABEL,
        "ProgramArguments": [str(config.python), "-m", "scripts.autonomous.scheduler",
                             "--config", str(Path(config_path).resolve()), "run"],
        "WorkingDirectory": str(config.trusted),
        "RunAtLoad": True, "KeepAlive": {"SuccessfulExit": False}, "ThrottleInterval": 30,
        "EnvironmentVariables": {"PATH": ":".join(paths), "PYTHONDONTWRITEBYTECODE": "1"},
        "StandardOutPath": str(logs/"stdout.log"), "StandardErrorPath": str(logs/"stderr.log"),
        "ProcessType": "Background",
    }
    atomic_bytes(output, plistlib.dumps(plist), replace=True)
    return plist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    sub.add_parser("validate")
    sub.add_parser("check")
    initial=sub.add_parser("publish-initial")
    initial.add_argument("--confirm",required=True,help="Exact reviewed checkpoint SHA; only an empty remote may be initialized")
    render = sub.add_parser("render-launchd")
    render.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = Config.load(args.config)
    if args.action == "prepare":
        result = prepare_trusted(config)
        seed_reference_history(config,Store(config.logs))
    elif args.action == "validate":
        result = verify_trusted(config)
    elif args.action == "check":
        store=Store(config.logs)
        with store.begin("bootstrap-environment-check",branch=config.branch,base_commit=config.trusted_commit) as cycle:
            commands=[
                ["git","--version"],["rustc","--version"],["cargo","--version"],
                [config.python,"-c","import sys,torch; assert sys.version_info[:2]==(3,12); assert torch.__version__.split('+',1)[0]=='2.9.1'; print(sys.version,torch.__version__)"],
                [config.python,"-m","pip","check"],[config.maturin,"--version"],
            ]
            try:
                for command in commands:
                    observed=cycle.run(command,cwd=config.repository,timeout=30,phase="preflight")
                    if observed["status"]!="PASS":
                        raise RuntimeError(f"Environment check failed: {command[0]}")
                result=CodexClient(config).inspect(cycle,config.repository)
                cycle.finish("PASS",result)
            except (ValueError,RuntimeError,OSError) as error:
                cycle.finish("BLOCKED",{"reason":str(error)})
                raise
    elif args.action == "publish-initial":
        from .initial_publish import publish_initial
        if not Path(__file__).resolve().is_relative_to(config.trusted.resolve()):
            parser.error("Execute initial publication from the reviewed trusted snapshot")
        result=publish_initial(config,args.confirm)
        if result["outcome"]!="PASS":
            raise SystemExit(1)
    else:
        result = render_launchd(config, args.config, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
