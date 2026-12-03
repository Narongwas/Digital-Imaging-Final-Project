"""Command-line entry points, registered under [project.scripts] in pyproject.toml."""

import argparse
import logging

import yaml

from dig_image_project.config import Config, load_config

logger = logging.getLogger(__name__)


def config_from_args(description: str, argv: list[str] | None = None) -> Config:
    """Parse --config and load it. If it cannot be loaded, log why and exit with code 1."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", default="config.yaml", help="settings file (default: config.yaml)"
    )
    args = parser.parse_args(argv)
    try:
        return load_config(args.config)
    # Missing/unreadable file, bad YAML, missing or unknown keys, unknown heads.
    except (OSError, yaml.YAMLError, TypeError, ValueError) as exc:
        logging.basicConfig(format="%(levelname)s: %(message)s")
        logger.error("Cannot load config '%s': %s", args.config, exc)
        raise SystemExit(1) from None
