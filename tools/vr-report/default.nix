# vr-report: summary of an XRT_METRICS_FILE recording; no global Python needed.
{ writers }:
writers.writePython3Bin "vr-report" { flakeIgnore = [ "E501" ]; } (builtins.readFile ./vr-report.py)
