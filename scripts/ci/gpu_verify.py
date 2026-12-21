"""Explicit hardware gate. Empty native GPU registrations remain BLOCKED."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from scripts.ci.evidence import collect


def verify(backend, output):
    output.mkdir(parents=True,exist_ok=True)
    registry=tomllib.loads(Path("scripts/ci/gpu_cases.toml").read_text(encoding="utf-8"))
    tests=registry[backend]["tests"]
    result={"backend":backend,"status":"BLOCKED","reference_available":False,"registered_tests":len(tests),
            "reason":None,"gpu_compatibility_claim":False}
    try:
        import torch
        if sys.version_info[:2]!=(3,12) or torch.__version__.split("+",1)[0]!="2.9.1":
            raise ValueError("Pinned Python/PyTorch reference unavailable")
        from scripts.differential import reference_backends
        result["reference_available"]=reference_backends()[backend]
        result["torch_build"]=torch.__version__
        if not tests:
            raise ValueError("No implemented and reviewed native GPU differential tests are registered")
        if not result["reference_available"]:
            raise ValueError("Matching physical reference hardware/runtime is unavailable")
        if any(not isinstance(name,str) or not name.startswith(f"tests/gpu/{backend}/") or
               ".." in Path(name).parts or not Path(name).is_file() for name in tests):
            raise ValueError("Invalid GPU test registration")
        features=registry[backend]["features"]
        if not features or any(not isinstance(feature,str) or not feature for feature in features):
            raise ValueError("Native GPU build features must be explicitly registered")
        wheels=output/"wheels"
        subprocess.run([sys.executable,"-m","maturin","build","--release","--locked","--offline",
                        "--interpreter",sys.executable,"--features",",".join(features),"--out",str(wheels)],
                       check=True)
        built=list(wheels.glob("rustorch-*.whl"))
        if len(built)!=1:
            raise ValueError("Expected one fresh native GPU wheel from the reviewed checkout")
        subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--force-reinstall",str(built[0])],
                       check=True)
        parity=output/"raw-parity.jsonl"
        junit=output/"raw-pytest.xml"
        env={**os.environ,"RUSTORCH_PARITY_LOG":str(parity.resolve()),"PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"}
        test=subprocess.run([sys.executable,"-m","pytest","-vv",f"--junitxml={junit.resolve()}",*tests],env=env,check=False)
        evidence=collect(junit,parity,output/"sanitized",backend=backend,minimum=1)
        result["differential_count"]=evidence["differential_count"]
        if test.returncode or evidence["status"]!="PASS":
            result["status"]="FAIL"
            raise ValueError("Physical GPU verification failed")
        device="mps" if backend=="mps" else "cuda"
        for line in parity.read_text(encoding="utf-8").splitlines():
            row=json.loads(line)
            # A device tensor must be observed in both independent implementations.
            for side in ("reference","candidate"):
                observed=row[side].get("device","")
                if not isinstance(observed,str) or observed.split(":")[0]!=device:
                    raise ValueError(f"Missing actual {device} tensor evidence for {side}")
        result["status"]="PASS"
        result["gpu_compatibility_claim"]="Only the recorded physical device scenarios"
    except (ValueError,ImportError,KeyError,OSError,TypeError,subprocess.CalledProcessError) as error:
        result["reason"]=str(error)
    (output/"gpu-summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--backend",choices=["mps","cuda","rocm"],default=os.environ.get("RUSTORCH_GPU_BACKEND"),required="RUSTORCH_GPU_BACKEND" not in os.environ)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=verify(args.backend,args.output)
    print(json.dumps(result))
    raise SystemExit(result["status"]!="PASS")


if __name__=="__main__":
    main()
