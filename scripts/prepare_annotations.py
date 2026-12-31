"""Write the clip lists the datasets read (data/<dataset>/annotations/{train,val}.csv).

The bundled LARP split lists in data/metadata/ use the following path mapping.

    data/ucf101/<cls>/<video>.avi   ->  ucf101-dataset/UCF-101/<cls>/<video>.avi
    data/k600/{train,val}/<id>.mp4  ->  kinetics-dataset/k600/{train,val}/<id>.mp4

Keep the rows and their order because the FVD clip sets depend on them.

    python scripts/prepare_annotations.py
    python scripts/prepare_annotations.py --larp_metadata_dir /path/to/LARP/data/metadata
"""
import argparse
from pathlib import Path

DEFAULT_METADATA_DIR = Path(__file__).resolve().parents[1] / "data" / "metadata"

FILES = {
    "ucf101_train.csv": ("ucf101-dataset/annotations/train.csv", "data/ucf101/", "ucf101-dataset/UCF-101/"),
    "ucf101_val.csv": ("ucf101-dataset/annotations/val.csv", "data/ucf101/", "ucf101-dataset/UCF-101/"),
    "k600_train.csv": ("kinetics-dataset/k600/annotations/train.csv", "data/k600/", "kinetics-dataset/k600/"),
    "k600_val.csv": ("kinetics-dataset/k600/annotations/val.csv", "data/k600/", "kinetics-dataset/k600/"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--larp_metadata_dir",
        default=DEFAULT_METADATA_DIR,
        type=Path,
        help="Directory containing the split CSVs (default: repository data/metadata/).",
    )
    ap.add_argument("--data_root", default="data", type=Path)
    args = ap.parse_args()
    for src_name, (dst_rel, old, new) in FILES.items():
        lines = (args.larp_metadata_dir / src_name).read_text().splitlines()
        out = [lines[0]] + [l.replace("," + old, "," + new, 1) for l in lines[1:]]
        assert all(("," + new) in l for l in out[1:]), f"{src_name}: unexpected path prefix"
        dst = args.data_root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(out) + "\n")
        print(f"{len(out) - 1:7d} clips -> {dst}")


if __name__ == "__main__":
    main()
