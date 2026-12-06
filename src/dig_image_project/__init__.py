"""Country-level image geolocation worldwide on OpenStreetView-5M, with the method of GeoSEAN
(arXiv:2607.12284): frozen CLIP ViT-L/14 features with zero-shot, LightGBM and MLP classifiers.

Adapted from https://github.com/0xRafie/geosean (MIT License, Copyright (c) 2026 GeoSEAN authors).
"""

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dig-image-project", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser(
        "predict", help="top-k countries for images, from a saved head"
    )
    predict.add_argument("images", nargs="+")
    predict.add_argument(
        "--probe",
        default="outputs/osv5m/clip_vitl14_mlp_tau1_probe.pt",
        help="saved head: an MLP .pt (ours or GeoSEAN's released probe) or lightgbm_head.pkl",
    )
    predict.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    # torch and transformers load only after parsing, so --help stays fast.
    from dig_image_project.model.encoder import image_features, load_clip
    from dig_image_project.model.probes import load_head

    probe, class_names, encoder = load_head(args.probe)
    model, processor = load_clip(encoder)
    for path, p in zip(
        args.images, probe.predict_proba(image_features(model, processor, args.images))
    ):
        top = p.argsort()[::-1][: args.top_k]
        print(f"{path}: " + ", ".join(f"{class_names[i]} {p[i]:.3f}" for i in top))
