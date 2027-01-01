# Security and privacy

Report suspected credential exposure or a security defect privately to the maintainer through GitHub private vulnerability reporting if available. If unavailable, request a private contact channel without posting sensitive details. Do not put credentials, private traces, individual examples or unredacted logs in public issues.

Run experiments in an isolated environment. Use the root downloader with its pinned checksums. The CIFAR archives contain serialized objects. The loader verifies their hashes before using a restricted unpickler. Do not bypass these checks or substitute arbitrary archives. The legacy scripts in v1 are preserved for review. The optional SVHN run uses Torchvision's dataset checks.

Keep datasets, prediction files and local run logs outside version control. The local scan is a precaution and cannot certify the absence of sensitive material. Check every new Git ref and all GitHub surfaces before changing visibility.
