"""Country-level image geolocation for the 11 ASEAN countries, following GeoSEAN
(arXiv:2607.12284): frozen CLIP ViT-L/14 features with zero-shot, LightGBM and MLP classifiers.

Adapted from https://github.com/0xRafie/geosean (MIT License, Copyright (c) 2026 GeoSEAN authors).
"""

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dig-image-project", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser(
        "train",
        help="split the data, extract CLIP features, fit and score the classifiers",
    )
    train.add_argument("--config", default="config.yaml")
    predict = commands.add_parser(
        "predict", help="top-k countries for images, from a saved MLP probe"
    )
    predict.add_argument("images", nargs="+")
    predict.add_argument(
        "--probe",
        default="outputs/clip_vitl14_mlp_probe.pt",
        help="ours or GeoSEAN's released probe",
    )
    predict.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    # torch and transformers load only after parsing, so --help stays fast.
    if args.command == "train":
        from dig_image_project.config import load_config
        from dig_image_project.train import run

        run(load_config(args.config))
        return

    from dig_image_project.encoder import image_features, load_clip
    from dig_image_project.probes import MLPClassifier

    probe, class_names, encoder = MLPClassifier.load(args.probe)
    model, processor = load_clip(encoder)
    for path, p in zip(
        args.images, probe.predict_proba(image_features(model, processor, args.images))
    ):
        top = p.argsort()[::-1][: args.top_k]
        print(f"{path}: " + ", ".join(f"{class_names[i]} {p[i]:.3f}" for i in top))
