# Third-party notices

## Bundled in this repository

**three.js r160** (MIT License, Copyright © 2010-2023 three.js authors).
Two builds of the library are bundled so that one task's direct tests can load
a submitted web page without network access. Like every task file they are
stored encoded (see the README):

```text
tasks/task-software02-create-complete-modern-website-for/tests/vendor/three.module.js.enc
tasks/task-software02-create-complete-modern-website-for/tests/vendor/three.min.js.enc
tasks/task-software02-create-complete-modern-website-for/tests/vendor/LICENSE.enc
```

The license shipped with them reads:

```text
The MIT License

Copyright © 2010-2023 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

**UCI Bank Marketing dataset** (CC BY 4.0; S. Moro, P. Rita, and
P. Cortez; DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306)).
An immutable copy of `bank-full.csv` is bundled as the input to the campaign
performance analysis task:

```text
tasks/task-software03-analyze-engagement-discrepancy-content-data/environment/data/bank-full.csv
```

Its provenance, retrieval date, source URL, byte size, and SHA-256 checksum are
recorded beside it in `PROVENANCE.md`. The dataset is licensed under the
[Creative Commons Attribution 4.0 International
license](https://creativecommons.org/licenses/by/4.0/legalcode).

## Installed when a task image is built

These are downloaded by each task's `environment/Dockerfile`. They are not
redistributed in this repository and remain under their own licenses.

| Software | Version | License |
|---|---|---|
| Python base image (`python:3.12-slim`) | pinned by digest | PSF License; Debian packages under their own licenses |
| openai | 2.53.0 | Apache-2.0 |
| jsonschema | 4.26.0 | MIT |
| openpyxl | 3.1.5 | MIT |
| Pillow | 12.3.0 | MIT-CMU |
| playwright, with its Chromium build | 1.62.0 | Apache-2.0; Chromium under its own licenses |
| pypdf | 6.16.1 | BSD-3-Clause |
| OpenAI Codex CLI | 0.147.0 | Apache-2.0 |
| formulas, with its dependencies | 1.3.4 | EUPL 1.1+ |

## Used to run the benchmark

Harbor 0.24.0 (Apache-2.0) is installed as a dependency of this project.
