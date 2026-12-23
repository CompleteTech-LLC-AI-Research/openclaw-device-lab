# OpenClaw Device Lab

CompleteTech LLC · Innovation at Every Integration

This first local tree contains offline release controls only. It does not run a
lab, contact a service, issue grants or publish anything. A report is not a
passing decision. Candidate identity is separate from an activated release.

## Reproduce the tests

Use Python 3.13 (standard library), Git and an existing owner-only temporary
parent outside Git. Set `LAB_SCRATCH` to that absolute path. From the root:

```sh
python3.13 -BEs -m unittest discover -s release -p 'test_*.py' -v
```

Fixtures use synthetic metadata, independent local SQLite connections and
throwaway Git repositories. No credentials, model calls or signing required.
See [operator checks](release/OPERATIONS.md) for private evidence handling,
review boundaries and first-commit controls. Do not install the hooks here.
