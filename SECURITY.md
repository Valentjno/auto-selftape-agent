# Security policy

## Reporting a vulnerability

Please **do not open a public issue** for a suspected security problem
(exploit details, unsafe deserialization paths, command-injection via
paths/prompts, etc.). Contact the repository owner directly (GitHub
profile of the repo owner) with a description and, if possible, a
minimal reproduction. You should get an acknowledgement within a few
days; fixes land as commits/changelog entries before any public detail.

## Threat model note

auto-selftape-agent is local-only software: it processes files you
point it at, on your machine, with no server and no network calls other
than the explicit model download. The main surfaces to review are
therefore local: checkpoint integrity (registry SHA-256 verification),
ffmpeg/ffprobe argument handling (paths are passed as argv, never
through a shell), and untrusted input video decoding (OpenCV/ffmpeg).
