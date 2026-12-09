"""Country-level image geolocation worldwide on OpenStreetView-5M, with the method of GeoSEAN
(arXiv:2607.12284): frozen CLIP ViT-L/14 features with zero-shot, linear and MLP probes.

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
        help="saved head: an MLP or linear probe .pt (ours or GeoSEAN's released probe)",
    )
    predict.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    # torch and transformers load only after parsing, so --help stays fast.
    import numpy as np

    from dig_image_project.model.encoder import image_features, load_clip
    from dig_image_project.model.probes import MLPClassifier
    from dig_image_project.model.segmentation import class_fractions

    probe, class_names, encoder = MLPClassifier.load(args.probe)
    # "<clip>", "<clip>+<seg>" (mlp_seg) or "<clip>+<seg>+cnn" (mlp_seg_cnn)
    clip_name, _, seg_name = encoder.partition("+")
    seg_name, _, kind = seg_name.partition("+")
    if kind == "cnn":
        parser.error("predict does not support mlp_seg_cnn heads yet")
    model, processor = load_clip(clip_name)
    X = image_features(model, processor, args.images)
    if seg_name:
        X = np.hstack([X, class_fractions(seg_name, args.images)])
    for path, p in zip(args.images, probe.predict_proba(X)):
        top = p.argsort()[::-1][: args.top_k]
        print(f"{path}: " + ", ".join(f"{class_names[i]} {p[i]:.3f}" for i in top))
