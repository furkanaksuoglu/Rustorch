"""Produce bounded sanitized CI artifacts and independently check result identities."""

import argparse
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree

from scripts.autonomous.telemetry import Redactor, junit_summary
from scripts.parity_contract import accepted_scenario

MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
MAX_UPLOAD_BYTES = 1024 * 1024


def collect(junit, parity, output, *, backend="cpu", minimum=99):
    output.mkdir(parents=True,exist_ok=True)
    redactor=Redactor()
    summary={"status":"FAIL","backend":backend,"reference_version":"2.9.1","differential_count":0,
             "exact_differential_count":0,"known_difference_count":0,"test_count":0,"reason":None}
    try:
        if junit.exists():
            tests=junit_summary(junit)
            summary["test_count"]=tests["total"]
            xml=ElementTree.parse(junit)
            for node in xml.getroot().iter():
                for name,value in node.attrib.items():
                    node.set(name,redactor.text(value))
                if node.text:
                    node.text=redactor.text(node.text)
                if node.tail:
                    node.tail=redactor.text(node.tail)
            data=ElementTree.tostring(xml.getroot(),encoding="utf-8",xml_declaration=True)
            if len(data)>MAX_ARTIFACT_BYTES:
                raise ValueError("JUnit exceeds approved artifact bound")
            # JUnit is compressed like the parity log; the upload bound applies to both compressed files.
            junit_compressed=gzip.compress(data,mtime=0)
            (output/"pytest.xml.gz").write_bytes(junit_compressed)
        else:
            raise ValueError("JUnit evidence missing")
        if not parity.is_file() or parity.stat().st_size>MAX_ARTIFACT_BYTES:
            raise ValueError("Parity evidence missing or exceeds artifact bound")
        rows=[]
        with parity.open(encoding="utf-8") as source:
            for line in source:
                rows.append(json.loads(line))
        sanitized="".join(json.dumps(redactor.value(row),ensure_ascii=False,allow_nan=False)+"\n" for row in rows)
        compressed=gzip.compress(sanitized.encode(),mtime=0)
        if len(compressed)+len(junit_compressed)>MAX_UPLOAD_BYTES:
            raise ValueError("Combined CI artifact exceeds the approved 1 MiB upload bound")
        (output/"parity.jsonl.gz").write_bytes(compressed)
        identities={row["test_id"] for row in rows}
        summary["differential_count"]=len(rows)
        summary["exact_differential_count"]=sum(row.get("status")=="PASS" for row in rows)
        summary["known_difference_count"]=sum(row.get("status")=="KNOWN_DIFFERENCE" for row in rows)
        if tests["status"]!="PASS" or len(rows)<minimum or len(identities)!=len(rows):
            raise ValueError("Required tests failed, skipped, empty or duplicate evidence")
        for row in rows:
            if (row["purpose"]!="native_differential" or row["torch_version"]!="2.9.1"
                    or not accepted_scenario(row) or row["backend"]!=backend):
                raise ValueError("Invalid official differential evidence")
        summary["status"]="PASS"
    except (ValueError,TypeError,KeyError,OSError,ElementTree.ParseError) as error:
        summary["reason"]=redactor.text(str(error))[:500]
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--junit",type=Path,required=True)
    parser.add_argument("--parity",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--backend",default="cpu",choices=["cpu","mps","cuda","rocm"])
    parser.add_argument("--minimum",type=int,default=99)
    args=parser.parse_args()
    result=collect(args.junit,args.parity,args.output,backend=args.backend,minimum=args.minimum)
    print(json.dumps(result))
    raise SystemExit(result["status"]!="PASS")


if __name__=="__main__":
    main()
