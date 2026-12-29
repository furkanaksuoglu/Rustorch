# Security

## Report a problem

Please do not open a public issue for a security problem. Use
[Report a vulnerability](https://github.com/furkanaksuoglu/Rustorch/security/advisories/new) instead, which only the
maintainer can read. Tell us the version, the system, and the shortest code or file that shows the problem.

Rustorch is maintained by one person in their free time. We fix problems in the newest version only.

## What counts

- **Files:** `rustorch.load`, `rustorch.safetensors.load_file` and `load_safetensors` are meant to be safe with files
  from strangers. A file that runs code, reads or changes memory that it should not, or crashes the process is a
  security problem. So is a file of a few megabytes that needs many gigabytes of memory or minutes to load. `rustorch.load` never runs code
  from a file, also with `weights_only=False`.
- **Memory:** any use of the public functions, without `unsafe`, that reads or writes memory outside of a tensor.

These are not security problems:

- An operation that needs much memory or time because the program asks for a huge tensor.
- Python's own `pickle` module, which can run code from a file. Use `rustorch.load` instead.
- A wrong result of a calculation. Please open a normal issue.
