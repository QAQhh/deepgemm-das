"""Run the existing paged-logits correctness, routing and HIP Graph tests.

The imported extension must match the wheel just built by this CI job.
Performance acceptance belongs on a controlled GPU, not a shared MR runner.
"""
import argparse
import hashlib
import importlib
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--arch", choices=("gfx936", "gfx938"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    suite = ET.Element("testsuite", name="paged_mqa_logits", failures="0", skipped="0")
    failed = False
    tests = prefill = None

    def run(name, function):
        nonlocal failed
        case = ET.SubElement(suite, "testcase", name=name)
        start = time.monotonic()
        print(f"RUN {name}", flush=True)
        try:
            function()
            print(f"PASS {name}", flush=True)
        except Exception:
            failed = True
            detail = traceback.format_exc()
            ET.SubElement(case, "failure", message=f"{name} failed").text = detail
            print(detail, flush=True)
            raise
        finally:
            case.set("time", str(time.monotonic() - start))

    def setup():
        nonlocal tests, prefill
        project = args.project.resolve()
        # Do not let the checkout shadow the wheel installed by this job.
        sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != project]
        import deepgemm
        extension = Path(deepgemm.op.__file__).resolve()
        assert not extension.is_relative_to(project), f"Loaded checkout instead of wheel: {extension}"
        actual = hashlib.sha256(extension.read_bytes()).hexdigest()
        with zipfile.ZipFile(args.wheel) as wheel:
            members = [n for n in wheel.namelist() if n.startswith("deepgemm/op.") and n.endswith(".so")]
            assert len(members) == 1, members
            expected = hashlib.sha256(wheel.read(members[0])).hexdigest()
        assert actual == expected, f"Extension differs from this job's wheel: {extension}"
        print(f"extension={extension} sha256={actual} wheel={args.wheel}", flush=True)
        sys.path.insert(0, str(project / "op_test"))
        tests = importlib.import_module("test_paged_mqa_logits")
        assert tests._arch() == args.arch, f"Expected {args.arch}, found {tests._arch()}"
        prefill = importlib.import_module("test_paged_mqa_logits_prefill")

    try:
        run("wheel_identity_and_arch", setup)
        run("matrix", lambda: tests.test_paged_mqa_logits(benchmark=False))
        run("graph", tests.test_paged_mqa_logits_graph)
        for clean in (True, False):
            run(f"api_clean_{clean}", lambda clean=clean: tests.test_paged_mqa_logits_api(clean))
        if args.arch == "gfx936":
            for name in ("test_paged_mqa_logits_prefill_shapes", "test_paged_mqa_logits_prefill_graph"):
                run(name, getattr(prefill, name))
            for chunk in (1, 2, 3, 4):
                run(f"prefill_chunk_{chunk}", lambda chunk=chunk:
                    prefill.test_paged_mqa_logits_prefill(chunk, benchmark=False))
        else:
            case = ET.SubElement(suite, "testcase", name="INT8_prefix_prefill")
            ET.SubElement(case, "skipped", message="Existing API supports gfx936 only")
            print("SKIP INT8_prefix_prefill: existing API supports gfx936 only", flush=True)
    except Exception:
        failed = True
    finally:
        suite.set("tests", str(len(suite)))
        suite.set("failures", str(len(suite.findall("testcase/failure"))))
        suite.set("skipped", str(len(suite.findall("testcase/skipped"))))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(suite).write(args.output, encoding="utf-8", xml_declaration=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
