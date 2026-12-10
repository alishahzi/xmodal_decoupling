# Developed by: Shahzad Ali
# Last modified: 2026-12-09

"""Run the figure scripts: all figures by default, or a selection, in one or more file formats at a chosen resolution.
Figures are written to outputs/<atlas>/figures/. Figures with brain surfaces need a volumetric atlas image and are
skipped for atlases without one (DK).

Examples (from the repository root):
    python Figure_scripts/run_figures.py                                  # all figures, PNG, 600 dpi
    python Figure_scripts/run_figures.py --figures fig2 fig4a             # selected figures
    python Figure_scripts/run_figures.py --formats png pdf tiff --dpi 300 # several formats, other resolution
    python Figure_scripts/run_figures.py --atlas dk                       # figures of the DK analysis
    python Figure_scripts/run_figures.py --list                           # show the available figures
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP_EXIT = 3   # exit code of a figure that cannot be drawn for the chosen atlas (xmodal.utils.SKIP_EXIT)
FORMATS = ("png", "pdf", "svg", "eps", "tiff", "jpg")

# key: (script, paper figure, aliases)
FIGURES = {
    "heldout_prediction": ("m01_fig_heldout_prediction.py", "Figure 2",  ("fig2",)),
    "interpretation":     ("m05_fig_interpretation.py",     "Figure 3",  ("fig3",)),
    "connectome_4a":      ("m05_fig_connectome_4a.py",      "Figure 4",  ("fig4", "fig4a")),
    "connectome_4b":      ("m05_fig_connectome_4b.py",      "Figure 4b*", ("fig4b",)),
    "beta_summary":       ("m01_fig_beta_summary.py",       "Figure A1", ("figa1",)),
}


def resolve(names: list[str]) -> list[str]:
    """Map figure names or aliases (case-insensitive) to figure keys, keeping the paper order for 'all'."""
    if any(n.lower() == "all" for n in names):
        return list(FIGURES)
    lookup = {k: k for k in FIGURES} | {a: k for k, (_, _, al) in FIGURES.items() for a in al}
    lookup |= {s.removesuffix(".py"): k for k, (s, _, _) in FIGURES.items()}
    keys = []
    for n in names:
        k = lookup.get(n.lower().removesuffix(".py"))
        if k is None:
            sys.exit(f"Unknown figure '{n}'. Use --list to see the available figures.")
        if k not in keys:
            keys.append(k)
    return keys


def main() -> None:
    p = argparse.ArgumentParser(description="Produce the paper figures.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--figures", nargs="+", default=["all"], metavar="NAME",
                   help="figures to produce, by name, alias (fig2, fig3, fig4a, fig4b, figA1) or script (default: all)")
    p.add_argument("--formats", nargs="+", default=["png"], metavar="FMT",
                   help=f"output formats: {', '.join(FORMATS)} (default: png)")
    p.add_argument("--dpi", type=int, default=600, help="resolution in dots per inch (default: 600)")
    p.add_argument("--atlas", default=None, help="parcellation passed to each script: aal2 or dk (default: config)")
    p.add_argument("--config", default=None, help="configuration file passed to each script")
    p.add_argument("--output-dir", default=None, help="root of module outputs passed to each script")
    p.add_argument("--list", action="store_true", help="list the available figures and exit")
    args = p.parse_args()

    if args.list:
        for k, (script, label, aliases) in FIGURES.items():
            print(f"{k:20s} {', '.join(aliases):12s} {label:10s} {script}")
        print("* alternative to Figure 4, not in the paper")
        return
    alias = {"tif": "tiff", "jpeg": "jpg"}
    formats = [alias.get(f.lower(), f.lower()) for f in args.formats]
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        sys.exit(f"Unsupported format(s): {', '.join(bad)}. Choose from {', '.join(FORMATS)}.")
    if args.dpi <= 0:
        sys.exit("--dpi must be positive.")

    env = os.environ | {"XMODAL_FIG_FORMATS": ",".join(dict.fromkeys(formats)), "XMODAL_FIG_DPI": str(args.dpi)}
    extra = ((["--atlas", args.atlas] if args.atlas else []) + (["--config", args.config] if args.config else [])
             + (["--output-dir", args.output_dir] if args.output_dir else []))
    keys = resolve(args.figures)
    print(f"Producing {len(keys)} figure(s) as {', '.join(dict.fromkeys(formats))} at {args.dpi} dpi")
    failed, skipped = [], []
    for k in keys:
        script, label, _ = FIGURES[k]
        t0 = time.time()
        print(f"  {label}: {script} ...", end=" ", flush=True)
        r = subprocess.run([sys.executable, str(HERE / script), *extra], env=env, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"done ({time.time() - t0:.0f} s)")
        elif r.returncode == SKIP_EXIT:
            print("skipped (" + r.stdout.strip().removeprefix("Skipped: ").rstrip(".") + ")")
            skipped.append(k)
        else:
            print("FAILED")
            print("\n".join("    " + line for line in r.stderr.strip().splitlines()[-15:]))
            failed.append(k)
    if failed:
        sys.exit(f"{len(failed)} figure(s) failed: {', '.join(failed)}")
    print("All figures done." if not skipped else f"Done; skipped for this atlas: {', '.join(skipped)}.")


if __name__ == "__main__":
    main()
