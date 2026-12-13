# Security

Report vulnerabilities privately through GitHub: **Security → Report a
vulnerability**. Please do not open a public issue.

Paratype reads keyboard events and injects text, so these are in scope and
especially welcome: keystroke or transcript leakage, command or CSS injection
through config or theme files, unintended network traffic, and memory safety in
the C++ core when loading model files.

Model files are parsed by native code. Only load models you trust;
`scripts/setup-models.sh` verifies checksums for the ones it downloads.
