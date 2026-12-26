# doctor

Shows what works on this computer, what is missing and how to get it. It downloads nothing and changes nothing.

```bash
stemsight doctor
stemsight doctor --json
```

It checks the bundled models, M4A and video support, deep analysis, speech recognition and every plugin. It also lists each model with
its size and license, and says whether you already have it.

The exit code is 0 when nothing is broken. Optional parts that are not installed are reported as `missing` and are not a failure.
