# Security

Report vulnerabilities privately through GitHub: **Security → Report a
vulnerability**. Please do not open a public issue.

Paratype reads keyboard events and injects text, so these are in scope and
especially welcome: keystroke or transcript leakage, command or CSS injection
through config or theme files, unintended network traffic, and memory safety in
the C++ core when loading model files.

Model files are parsed by native code. Only load models you trust;
`scripts/setup-models.sh` verifies checksums for the ones it downloads.

The cleanup-model loader (`core/bonsai`), the Whisper loader and the Parakeet
loader check header values, and the hostile-file tests run under sanitizers. They
are not full validators: ggml aborts the process on a tensor shape it does not
accept, so a crafted model can still crash it, and not every tensor's contents are
checked. A security scan read the code and found no further model-file overruns in
what it reached, but it did not follow every lead; see the changelog. Reports of
memory corruption from a model file are very welcome.
