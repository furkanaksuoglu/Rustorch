"""Build a versioned PyTorch API inventory from docs, wheel sources and runtime.

No application code from PyTorch is copied: only API identifiers, signatures,
export declarations, provenance and dispatcher schemas are included.
"""

import argparse
import ast
from collections import Counter, defaultdict
import gzip
import hashlib
import importlib
import importlib.util
import inspect
import json
import platform
from pathlib import Path
import re
import sys
import types
from urllib.parse import urljoin
import zlib

import torch

VERSION = "2.9.1"
DOC_RELEASE = "2.9"
DOC_URL = f"https://docs.pytorch.org/docs/{DOC_RELEASE}/"
DOC_PATTERN = re.compile(r"(.+?)\s+(py:\S+)\s+(-?\d+)\s+(\S+)\s+(.*)")
OPERATORS = {
    "__new__", "__init__", "__call__", "__repr__", "__str__", "__len__", "__iter__",
    "__next__", "__getitem__", "__setitem__", "__delitem__", "__contains__",
    "__bool__", "__int__", "__float__", "__complex__", "__index__", "__hash__",
    "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__neg__",
    "__pos__", "__abs__", "__invert__", "__round__", "__floor__", "__ceil__",
    "__trunc__", "__torch_function__", "__torch_dispatch__", "__array__", "__array_wrap__",
}
for operation in ("add", "sub", "mul", "matmul", "truediv", "floordiv", "mod", "pow",
                  "and", "or", "xor", "lshift", "rshift", "divmod"):
    OPERATORS.update(f"__{prefix}{operation}__" for prefix in ("", "r", "i"))


def jsonl_gzip(path, records):
    """Write deterministic compressed JSONL with no timestamp in the gzip header."""
    with path.open("xb") as output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
            for record in records:
                compressed.write((json.dumps(record, sort_keys=True, ensure_ascii=False)
                                  + "\n").encode())


def public_name(name):
    parts = name.split(".")
    return all(not part.startswith("_") or (index == len(parts) - 1 and part in OPERATORS)
               for index, part in enumerate(parts))


def static_module_name(package, path):
    relative = path.relative_to(package)
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(["torch", *parts])


def signature_from_ast(node):
    result = f"({ast.unparse(node.args)})"
    if node.returns is not None:
        result += f" -> {ast.unparse(node.returns)}"
    return result


def normalize_signature(signature):
    # Runtime defaults can contain process-specific object addresses. Retain
    # the default's representation and stabilize signature identity.
    return re.sub(r" at 0x[0-9a-fA-F]+(?=>)", " at <address>", signature.strip())


def statements(body):
    """Top-level and conditional declarations; never enter function bodies."""
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.TryStar, ast.With, ast.For, ast.While)):
            for field in ("body", "orelse", "finalbody"):
                yield from statements(getattr(node, field, []))
            for handler in getattr(node, "handlers", []):
                yield from statements(handler.body)


class Inventory:
    def __init__(self, package):
        self.package = package
        self.rows = {}
        self.static_files = []
        self.parse_errors = []
        self.import_attempts = {}
        self.module_paths = set()
        self.signature_cache = {}
        self.class_cache = {}

    def row(self, name):
        if name not in self.rows:
            self.rows[name] = {
                "api_id": name, "torch_version": VERSION, "kinds": set(),
                "sources": set(), "documentation": set(), "definitions": set(),
                "signatures": {}, "alias_targets": set(), "runtime_resolved": False,
                "explicit_export": False, "stability_evidence": set(),
                "dispatcher_schema_ids": set(),
            }
        return self.rows[name]

    def add(self, name, source, kind=None, *, definition=None, exported=False,
            alias=None, stability=(), signature=None, overload=False):
        row = self.row(name)
        row["sources"].add(source)
        if kind:
            row["kinds"].add(kind)
        if definition:
            row["definitions"].add(definition)
        if exported:
            row["explicit_export"] = True
        if alias and alias != name:
            row["alias_targets"].add(alias)
        row["stability_evidence"].update(stability)
        if signature:
            key = normalize_signature(signature)
            row["signatures"].setdefault(key, {"sources": set(), "overload": False})
            row["signatures"][key]["sources"].add(source)
            row["signatures"][key]["overload"] |= overload
        return row

    def load_docs(self, path):
        raw = path.read_bytes()
        header = raw.split(b"\n", 4)
        expected = ["# Sphinx inventory version 2", "# Project: PyTorch", "# Version: 2.9"]
        if [part.decode() for part in header[:3]] != expected:
            raise ValueError("Unexpected Sphinx inventory release")
        for line in zlib.decompress(header[4]).decode().splitlines():
            match = DOC_PATTERN.fullmatch(line)
            if not match:
                continue
            name, kind, _, uri, _ = match.groups()
            if uri.endswith("$"):
                uri = uri[:-1] + name
            row = self.add(name, "documentation", kind.removeprefix("py:"))
            row["documentation"].add(urljoin(DOC_URL, uri))
        return hashlib.sha256(raw).hexdigest()

    def static_members(self, module, prefix, body, relative, source, exported):
        for node in statements(body):
            line = f"{relative}:{node.lineno}"
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}.{node.name}"
                decorators = [ast.unparse(d) for d in node.decorator_list]
                over = any(d.split(".")[-1] == "overload" for d in decorators)
                prop = any(d.split(".")[-1] == "property" for d in decorators)
                stability = ["deprecated"] if any("deprecated" in d for d in decorators) else []
                row = self.add(name, source, "property" if prop else "function",
                               definition=line, exported=node.name in exported,
                               stability=stability, signature=signature_from_ast(node),
                               overload=over)
                if prefix != module:
                    row["kinds"].add("method")
                    if node.name == "__init__":
                        self.add(prefix, source, "class", definition=line,
                                 signature=signature_from_ast(node), overload=over)
            elif isinstance(node, ast.ClassDef):
                name = f"{prefix}.{node.name}"
                self.add(name, source, "class", definition=line, exported=node.name in exported)
                self.static_members(module, name, node.body, relative, source, set())
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        self.add(f"{prefix}.{target.id}", source, "attribute",
                                 definition=line, exported=target.id in exported)
            elif isinstance(node, (ast.ImportFrom, ast.Import)) and prefix == module:
                if isinstance(node, ast.ImportFrom):
                    package = module if relative.endswith(("/__init__.py", "/__init__.pyi")) or relative.startswith("__init__.") else module.rpartition(".")[0]
                    try:
                        origin = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                    except (ImportError, ValueError):
                        origin = node.module or ""
                else:
                    origin = None
                for alias in node.names:
                    if alias.name == "*":
                        # Dynamic wildcard exports are retained as unresolved evidence on the module.
                        self.row(module).setdefault("wildcard_imports", set()).add(origin or "")
                        continue
                    member = alias.asname or alias.name.split(".")[0]
                    target = f"{origin}.{alias.name}" if origin else alias.name
                    self.add(f"{module}.{member}", source, "import_alias",
                             definition=line, alias=target, exported=member in exported)

    def scan_static(self):
        for path in sorted(self.package.rglob("*")):
            if not path.is_file() or path.suffix not in (".py", ".pyi"):
                continue
            relative = path.relative_to(self.package).as_posix()
            module = static_module_name(self.package, path)
            source = "wheel_stub" if path.suffix == ".pyi" else "wheel_source"
            raw = path.read_bytes()
            self.static_files.append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                                      "size": len(raw)})
            self.module_paths.add(module)
            self.add(module, source, "module", definition=relative)
            try:
                tree = ast.parse(raw, filename=relative)
            except (SyntaxError, ValueError) as error:
                self.parse_errors.append({"path": relative, "error": type(error).__name__,
                                          "line": getattr(error, "lineno", None)})
                continue
            exported = set()
            for node in tree.body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                        try:
                            names = ast.literal_eval(node.value)
                            if isinstance(names, (list, tuple, set)):
                                exported.update(n for n in names if isinstance(n, str))
                        except (ValueError, TypeError):
                            self.row(module)["dynamic_all"] = True
            for name in sorted(exported):
                self.add(f"{module}.{name}", source, exported=True)
            self.static_members(module, module, tree.body, relative, source, exported)

    def runtime_signature(self, obj):
        key = id(obj)
        if key in self.signature_cache:
            return self.signature_cache[key]
        signatures = []
        try:
            if callable(obj):
                signatures.append(("runtime_signature", str(inspect.signature(obj, eval_str=False))))
        except Exception:
            pass
        # Official builtins often expose their Python signature only in documentation.
        try:
            doc = getattr(obj, "__doc__", None)
            if isinstance(doc, str):
                lines = doc.strip().splitlines()
                first = lines[0].strip() if lines else ""
                if re.match(r"^[\w.]+\s*\(", first):
                    text = first
                    for line in lines[1:12]:
                        if text.count("(") <= text.count(")"):
                            break
                        text += " " + line.strip()
                    if ")" in text:
                        signatures.append(("runtime_doc_signature", text[text.index("("):]))
                snippet = doc[:800].lower()
                stability = []
                if ".. deprecated::" in snippet or "is deprecated" in snippet:
                    stability.append("deprecated")
                if "experimental" in snippet or "prototype" in snippet:
                    stability.append("experimental")
            else:
                stability = []
        except Exception:
            stability = []
        self.signature_cache[key] = (signatures, stability)
        return signatures, stability

    def runtime_member(self, name, obj, exported=False):
        kind = ("module" if isinstance(obj, types.ModuleType) else "class" if inspect.isclass(obj)
                else "property" if isinstance(obj, property) or inspect.isdatadescriptor(obj)
                else "function" if callable(obj) else type(obj).__name__)
        try:
            origin = getattr(obj, "__module__", None)
            qualname = getattr(obj, "__qualname__", None)
        except Exception:
            origin = qualname = None
        alias = (f"{origin}.{qualname}" if isinstance(origin, str) and isinstance(qualname, str)
                 and "<locals>" not in qualname else None)
        if isinstance(obj, types.ModuleType):
            alias = obj.__name__
        row = self.add(name, "runtime_export", kind, exported=exported, alias=alias)
        row["runtime_resolved"] = True
        if kind == "module":
            return
        signatures, stability = self.runtime_signature(obj)
        row["stability_evidence"].update(stability)
        for source, signature in signatures:
            self.add(name, source, signature=signature)

    def class_members(self, name, cls):
        key = id(cls)
        if key not in self.class_cache:
            members = {}
            for base in reversed(inspect.getmro(cls)):
                members.update(vars(base))
            self.class_cache[key] = members
        for member, obj in sorted(self.class_cache[key].items()):
            self.runtime_member(f"{name}.{member}", obj)

    def scan_runtime(self):
        # Import documented top-level public namespaces, including namespaces
        # not eagerly loaded by import torch. Deeper optional modules are
        # inventoried from their wheel source/stubs without executing imports.
        names = sorted({name for name, row in self.rows.items()
                        if row["documentation"] and "module" in row["kinds"]
                        and name.startswith("torch.") and name.count(".") <= 2
                        and public_name(name)})
        for name in names:
            try:
                importlib.import_module(name)
            except Exception as error:
                self.import_attempts[name] = {"status": "BLOCKED", "error_type": type(error).__name__}
            else:
                self.import_attempts[name] = {"status": "RESOLVED"}
        loaded = {name: module for name, module in sys.modules.copy().items()
                  if isinstance(module, types.ModuleType)
                  and (name == "torch" or name.startswith("torch."))}
        for name, module in sorted(loaded.items()):
            self.runtime_member(name, module)
            namespace = vars(module)
            all_names = namespace.get("__all__", ())
            exported = {item for item in all_names if isinstance(item, str)} if isinstance(all_names, (tuple, list, set)) else set()
            for member in sorted(set(namespace) | exported):
                identifier = f"{name}.{member}"
                if member not in namespace:
                    self.add(identifier, "runtime_all", exported=True)
                    continue
                obj = namespace[member]
                self.runtime_member(identifier, obj, member in exported)
                if (inspect.isclass(obj) and str(getattr(obj, "__module__", "")).startswith("torch")
                        and (public_name(identifier) or self.rows[identifier]["documentation"])):
                    self.class_members(identifier, obj)
        # Tensor special methods and inherited native TensorBase methods must be
        # present even when they do not have individual Sphinx pages.
        self.class_members("torch.Tensor", torch.Tensor)
        return len(loaded)

    def project_stubs(self):
        # The C bindings' generated stubs describe the public torch functions
        # and native Tensor methods even though the stub modules are private.
        projections = (
            ("torch._C._VariableFunctions.", "torch."),
            ("torch._C.TensorBase.", "torch.Tensor."),
            ("torch._C._TensorBase.", "torch.Tensor."),
            ("torch._tensor.Tensor.", "torch.Tensor."),
        )
        for name, row in list(self.rows.items()):
            for prefix, target in projections:
                if not name.startswith(prefix):
                    continue
                projected = target + name[len(prefix):]
                if projected not in self.rows:
                    # Stub declarations without runtime/docs still constitute
                    # discoverable reference candidates.
                    self.add(projected, "public_stub_projection")
                destination = self.row(projected)
                destination["alias_targets"].add(name)
                for signature, evidence in row["signatures"].items():
                    if "wheel_stub" in evidence["sources"] or "wheel_source" in evidence["sources"]:
                        self.add(projected, "public_stub_projection", signature=signature,
                                 overload=evidence["overload"])
                destination["kinds"].update(row["kinds"])
                destination["definitions"].update(row["definitions"])
        # Propagate typed signatures from implementation aliases to the public
        # paths that reference them; keep provenance explicit.
        for name, row in list(self.rows.items()):
            if not public_name(name):
                continue
            for alias in sorted(row["alias_targets"]):
                target = self.rows.get(alias)
                if not target:
                    continue
                for signature, evidence in target["signatures"].items():
                    self.add(name, "alias_signature", signature=signature, overload=evidence["overload"])

    def link_schemas(self):
        schemas = []
        for schema in sorted(torch._C._jit_get_all_schemas(), key=str):
            base = schema.name.split("::", 1)[-1]
            namespace = schema.name.split("::", 1)[0]
            identifier = schema.name + (f".{schema.overload_name}" if schema.overload_name else "")
            stem = base.removesuffix("_")
            linked = []
            if namespace == "aten":
                for candidate in (f"torch.{base}", f"torch.Tensor.{base}",
                                  f"torch.{stem}", f"torch.Tensor.{stem}"):
                    if candidate in self.rows and candidate not in linked:
                        self.rows[candidate]["dispatcher_schema_ids"].add(identifier)
                        linked.append(candidate)
            schemas.append({
                "schema_id": identifier, "operator_name": schema.name,
                "overload_name": schema.overload_name, "torch_signature": str(schema),
                "torch_version": VERSION, "record_type": "dispatcher_schema",
                "python_name_candidates": linked,
                "link_kind": "name-derived candidate; overload applicability requires review",
                "stability": "dispatcher_internal", "inclusion_decision": "separate_dispatcher_denominator",
            })
        return schemas

    def final_rows(self):
        for name, row in sorted(self.rows.items()):
            public = public_name(name) or row["explicit_export"] and not any(
                part.startswith("_") for part in name.split(".")[:-1])
            source_kind = "documented" if row["documentation"] else (
                "explicit_export" if row["explicit_export"] else "discovered_candidate")
            stability = ("private" if not public else
                         "deprecated" if "deprecated" in row["stability_evidence"] else
                         "experimental" if "experimental" in row["stability_evidence"] else
                         "public" if source_kind != "discovered_candidate" else "public_candidate")
            if name != "torch" and not name.startswith("torch."):
                stability = "external_documented"
                public = False
            row["stability"] = stability
            row["inclusion_decision"] = "include_public_reference" if public else "track_separately"
            row["visibility_source"] = source_kind
            parts = name.split(".")
            row["feature_domain"] = (
                ".".join(parts[:2]) if len(parts) > 2 or "module" in row["kinds"]
                or name == "torch.Tensor" else parts[0]
            )
            if row["runtime_resolved"]:
                availability = "RESOLVED"
            else:
                parent = name
                while parent and parent not in self.import_attempts:
                    parent = parent.rpartition(".")[0]
                availability = ("BLOCKED_IMPORT" if parent and self.import_attempts[parent]["status"] == "BLOCKED"
                                else "STATIC_OR_DOCUMENTATION_ONLY")
            row["reference_availability"] = availability
            row["signature_evidence"] = [
                {"signature": signature, "sources": sorted(record["sources"]), "overload": record["overload"]}
                for signature, record in sorted(row.pop("signatures").items())
            ]
            for key, value in list(row.items()):
                if isinstance(value, set):
                    row[key] = sorted(value)
            yield row


def variants_for(row):
    evidence = row["signature_evidence"]
    # Explicit overloads are primary; otherwise typed wheel signatures, then
    # runtime/doc signatures, then a placeholder for unresolved/noncallable API.
    choices = [entry for entry in evidence if entry["overload"]]
    if not choices:
        choices = [entry for entry in evidence if set(entry["sources"]) &
                   {"wheel_stub", "public_stub_projection", "wheel_source"}]
    if not choices:
        choices = [entry for entry in evidence if "runtime_signature" in entry["sources"]]
    if not choices:
        choices = [entry for entry in evidence if "runtime_doc_signature" in entry["sources"]]
    if not choices:
        choices = [{"signature": None, "sources": [], "overload": False}]
    for entry in choices:
        signature = entry["signature"]
        token = hashlib.sha256((row["api_id"] + "\0" + str(signature)).encode()).hexdigest()[:20]
        yield {
            "variant_id": f"py:{token}", "api_id": row["api_id"],
            "torch_version": VERSION, "torch_signature": signature,
            "signature_sources": entry["sources"], "explicit_overload": entry["overload"],
            "variant_kind": "overload" if entry["overload"] else "signature" if signature else "unresolved_or_noncallable",
            "inclusion_decision": row["inclusion_decision"],
            "reference_availability": row["reference_availability"],
            "feature_domain": row["feature_domain"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("objects_inventory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    if torch.__version__.split("+", 1)[0] != VERSION:
        parser.error(f"expected PyTorch {VERSION}")
    args.output_directory.mkdir(parents=True, exist_ok=False)
    inventory = Inventory(Path(torch.__file__).parent)
    doc_hash = inventory.load_docs(args.objects_inventory)
    inventory.scan_static()
    initial_dispatcher_count = len(torch._C._jit_get_all_schemas())
    runtime_modules = inventory.scan_runtime()
    inventory.project_stubs()
    schemas = inventory.link_schemas()
    rows = list(inventory.final_rows())
    variants = [v for row in rows for v in variants_for(row)]
    public = [r for r in rows if r["inclusion_decision"] == "include_public_reference"]
    output = args.output_directory
    jsonl_gzip(output / "symbols.jsonl.gz", rows)
    jsonl_gzip(output / "variants.jsonl.gz", variants)
    jsonl_gzip(output / "dispatcher.jsonl.gz", schemas)
    jsonl_gzip(output / "wheel-files.jsonl.gz", inventory.static_files)
    summary = {
        "reference": {"torch_version": VERSION, "torch_build_version": torch.__version__, "git_version": torch.version.git_version,
                      "documentation_release": DOC_RELEASE, "documentation_url": DOC_URL + "objects.inv",
                      "documentation_sha256": doc_hash, "platform": platform.platform(),
                      "python": platform.python_version(), "build_config": torch.__config__.show()},
        "symbol_count": len(rows), "public_symbol_denominator": len(public),
        "private_or_external_symbol_count": len(rows)-len(public),
        "documented_symbols": sum(bool(r["documentation"]) for r in rows),
        "documented_public_symbols": sum(bool(r["documentation"]) for r in public),
        "python_signature_variant_count": len(variants),
        "public_python_variant_denominator": sum(v["inclusion_decision"] == "include_public_reference" for v in variants),
        "dispatcher_schema_count": len(schemas),
        "dispatcher_schema_count_before_namespace_imports": initial_dispatcher_count,
        "dispatcher_schemas_with_name_links": sum(bool(s["python_name_candidates"]) for s in schemas),
        "symbols_with_signatures": sum(bool(r["signature_evidence"]) for r in rows),
        "public_symbols_with_signatures": sum(bool(r["signature_evidence"]) for r in public),
        "runtime_resolved_symbols": sum(r["runtime_resolved"] for r in rows),
        "runtime_modules": runtime_modules, "wheel_python_files": len(inventory.static_files),
        "wheel_modules": len(inventory.module_paths), "parse_errors": inventory.parse_errors,
        "import_attempts": inventory.import_attempts,
        "stability_counts": dict(Counter(r["stability"] for r in rows)),
        "visibility_counts": dict(Counter(r["visibility_source"] for r in public)),
        "public_reference_availability": dict(Counter(r["reference_availability"] for r in public)),
        "public_variant_kinds": dict(Counter(v["variant_kind"] for v in variants if v["inclusion_decision"] == "include_public_reference")),
        "completeness": {
            "official_documentation_symbols": "all py:* records from pinned objects.inv",
            "wheel_sources_and_stubs": "all installed torch .py and .pyi files, static declarations and aliases",
            "runtime": "initially loaded plus documented public namespaces up to depth two; deeper modules statically enumerated",
            "dispatcher": "all installed JIT dispatcher schemas, separately enumerated",
            "limitations": ["dynamic/lazy exports and wildcard re-exports may require review",
                            "static candidates can include non-public imported aliases",
                            "optional modules unavailable on this platform are retained",
                            "signature union does not prove exhaustive semantic overload equivalence or input combinations"],
        },
    }
    (output / "reference-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in {"import_attempts","reference"}}, indent=2))


if __name__ == "__main__":
    main()
